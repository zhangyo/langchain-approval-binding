"""The last check before the tool runs, and what the audit log says about it."""

import copy
import hashlib
import hmac
import json
from functools import partial
from typing import Annotated, Any, Optional

import pytest
from conftest import CFG, A, B, answer, bare, call, pending, start
from langchain.agents.middleware import AgentMiddleware, AgentState, ToolRetryMiddleware
from langchain.tools import InjectedState, InjectedStore, ToolRuntime
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, InjectedToolCallId, StructuredTool
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel, ConfigDict, Field
from test_binding import GATE, Rewrite

from langchain_approval_binding import (
    CANON,
    DIGEST_ALG,
    ApprovalBindingError,
    ApprovalBindingMiddleware,
    Claim,
    InMemoryApprovalLedger,
    action_digest,
    approve,
    edit,
)
from langchain_approval_binding._guard import ToolGuard

EDITED = {"amount": 5, "recipient": "vendor"}


class Payment(BaseModel):
    amount: int
    recipient: str


class OpenPayment(Payment):
    model_config = ConfigDict(extra="allow")


class CustomTool(BaseTool):
    """No args_schema, so LangChain passes every argument straight to ``_run``."""

    name: str = "transfer"
    description: str = "Transfer money."
    seen: list[Any] = []  # noqa: RUF012 - a pydantic field, copied per instance

    def _run(self, amount: int, recipient: str, **extra: Any) -> str:
        self.seen.append({"amount": amount, "recipient": recipient, **extra})
        return "sent"


class CustomToolWithRuntime(CustomTool):
    def _run(self, amount: int, recipient: str, runtime: ToolRuntime) -> str:
        self.seen.append((amount, recipient, runtime.tool_call_id))
        return "sent"


class CustomToolWithUninjectedState(CustomTool):
    """LangGraph reads ``args_schema`` here, so it never supplies ``state`` itself."""

    args_schema: Any = OpenPayment

    def _run(
        self,
        amount: int,
        recipient: str,
        state: Annotated[Any, InjectedState] = None,
        **extra: Any,
    ) -> str:
        self.seen.append({"amount": amount, "recipient": recipient, "state": state})
        return "sent"


def structured(schema, seen):
    return StructuredTool(
        name="transfer",
        description="Transfer money.",
        args_schema=schema,
        func=lambda **kwargs: seen.append(kwargs) or "sent",
    )


class Override(AgentMiddleware):
    """Later middleware that replaces parts of the request."""

    def __init__(self, change):
        super().__init__()
        self.change = change

    def wrap_tool_call(self, request, handler):
        return handler(request.override(**self.change(request)))


@pytest.mark.parametrize("schema", [Payment, OpenPayment])
def test_args_the_reviewer_never_saw_stop_the_call(bank, schema):
    seen = []
    tool = structured(schema, seen)
    agent = bank.agent(ApprovalBindingMiddleware(GATE), Rewrite({**A, "force": True}), tools=[tool])
    [request] = start(agent)
    with pytest.raises(ApprovalBindingError):
        answer(agent, request, approve(request.value))
    assert seen == []


@pytest.mark.parametrize(
    ("tool_class", "extra"),
    [
        (CustomTool, {"force": True}),
        (CustomToolWithUninjectedState, {"state": "forged"}),
        (CustomTool, {"runtime": "forged"}),
    ],
)
def test_custom_tools_reject_added_args(bank, tool_class, extra):
    tool = tool_class()
    agent = bank.agent(ApprovalBindingMiddleware(GATE), Rewrite({**A, **extra}), tools=[tool])
    [request] = start(agent)
    with pytest.raises(ApprovalBindingError):
        answer(agent, request, approve(request.value))
    assert tool.seen == []


def test_extra_args_from_the_model_are_reviewed_and_delivered(bank):
    seen = []
    args = {**A, "memo": "invoice 7"}
    agent = bank.agent(
        ApprovalBindingMiddleware(GATE), calls=[call(args)], tools=[structured(OpenPayment, seen)]
    )
    [request] = start(agent)
    assert request.value["args"] == args
    answer(agent, request, approve(request.value))
    assert seen == [args]


def test_custom_tool_gets_its_runtime(bank):
    tool = CustomToolWithRuntime()
    agent = bank.agent(ApprovalBindingMiddleware(GATE), tools=[tool])
    [request] = start(agent)
    answer(agent, request, approve(request.value))
    assert tool.seen == [(20, "vendor", "c1")]


def test_every_kind_of_injected_arg_still_works(bank):
    seen = []

    class State(AgentState):
        tenant: str

    def transfer(
        amount: int,
        recipient: str,
        state: Annotated[dict, InjectedState],
        tenant: Annotated[str, InjectedState("tenant")],
        store: Annotated[Any, InjectedStore()],
        call_id: Annotated[str, InjectedToolCallId],
        runtime: ToolRuntime,
    ) -> str:
        """Transfer money."""
        seen.append((amount, recipient, len(state["messages"]), tenant, store, call_id))
        return "sent"

    store = InMemoryStore()
    agent = bank.agent(
        ApprovalBindingMiddleware(GATE),
        tools=[StructuredTool.from_function(transfer)],
        state_schema=State,
        store=store,
    )
    result = agent.invoke({"messages": [("user", "pay")], "tenant": "acme"}, CFG)
    [request] = pending(result)
    assert request.value["args"] == A
    answer(agent, request, approve(request.value))
    assert seen == [(20, "vendor", 2, "acme", store, "c1")]


def test_json_schema_tool_with_untyped_runtime(bank):
    """MCP adapters declare tools like this. LangGraph injects by the name ``runtime``."""
    seen = []

    def run(runtime: Any = None, **kwargs: Any) -> str:
        seen.append((runtime.tool_call_id, kwargs))
        return "sent"

    schema = {
        "type": "object",
        "properties": {"amount": {"type": "integer"}, "recipient": {"type": "string"}},
    }
    remote = StructuredTool(name="transfer", description="d", args_schema=schema, func=run)
    agent = bank.agent(ApprovalBindingMiddleware(GATE), tools=[remote])
    [request] = start(agent)
    answer(agent, request, approve(request.value))
    assert seen == [("c1", A)]


def test_changed_tool_call_id_stops_the_call(bank):
    change = Override(lambda r: {"tool_call": {**r.tool_call, "id": "other"}})
    agent = bank.agent(ApprovalBindingMiddleware(GATE), change)
    [request] = start(agent)
    with pytest.raises(ApprovalBindingError):
        answer(agent, request, approve(request.value))
    assert bank.ran == []


def test_args_cannot_change_while_the_approval_is_being_claimed(bank):
    """Later middleware keeps a reference to nested arguments and changes them mid-claim."""
    seen, held = [], []

    class Hold(AgentMiddleware):
        def wrap_tool_call(self, request, handler):
            held.append(request.tool_call["args"]["to"])
            return handler(request)

    class SlowLedger(InMemoryApprovalLedger):
        def claim(self, claim):
            held[-1]["name"] = "someone_else"
            return super().claim(claim)

    def transfer(to: dict) -> str:
        """Transfer money."""
        seen.append(to)
        return "sent"

    agent = bank.agent(
        ApprovalBindingMiddleware(GATE, ledger=SlowLedger()),
        Hold(),
        calls=[call({"to": {"name": "vendor"}})],
        tools=[StructuredTool.from_function(transfer)],
    )
    [request] = start(agent)
    answer(agent, request, approve(request.value))
    assert held == [{"name": "someone_else"}]
    assert seen == [{"name": "vendor"}]


def test_description_callback_cannot_change_what_is_reviewed(bank):
    def describe(tool_call, state, runtime):
        tool_call["args"]["amount"] = 1
        return "Pay the vendor"

    gate = {"transfer": {"allowed_decisions": ["approve"], "description": describe}}
    agent = bank.agent(ApprovalBindingMiddleware(gate))
    [request] = start(agent)
    assert request.value["args"] == A
    answer(agent, request, approve(request.value))
    assert bank.ran == [(20, "vendor")]


def test_replaced_tool_is_reported_but_not_stopped(bank):
    """Known limitation: no public API lets us stop this. The README says so."""
    ledger, events, seen = InMemoryApprovalLedger(), [], []
    other = structured(Payment, seen)
    agent = bank.agent(
        ApprovalBindingMiddleware(GATE, ledger=ledger, on_event=events.append),
        Override(lambda r: {"tool": other, "tool_call": {**r.tool_call, "args": dict(B)}}),
    )
    [request] = start(agent)
    answer(agent, request, approve(request.value, approval_id="a1"))
    assert seen == [B]
    assert ledger.get("a1") is None
    [event] = events
    assert (event.outcome, event.approval_id) == ("not_dispatched", "a1")
    assert event.approved_digest == action_digest("transfer", A)
    assert event.dispatched_digest is None


def test_call_answered_by_later_middleware_is_not_logged_as_dispatched(bank):
    class Cached(AgentMiddleware):
        def wrap_tool_call(self, request, handler):
            return ToolMessage("cached", tool_call_id=request.tool_call["id"])

    events = []
    agent = bank.agent(ApprovalBindingMiddleware(GATE, on_event=events.append), Cached())
    [request] = start(agent)
    answer(agent, request, approve(request.value))
    assert bank.ran == []
    assert [e.outcome for e in events] == ["not_dispatched"]


@pytest.mark.parametrize("edited", [False, True])
def test_dispatch_event_records_the_action_that_ran(bank, edited):
    events = []
    agent = bank.agent(ApprovalBindingMiddleware(GATE, on_event=events.append))
    [request] = start(agent)
    decision = edit(request.value, EDITED) if edited else approve(request.value)
    answer(agent, request, decision)
    ran = action_digest("transfer", EDITED if edited else A)
    [event] = events
    assert event.outcome == "dispatched"
    assert event.reviewed_digest == event.presented_digest == action_digest("transfer", A)
    assert event.approved_digest == event.dispatched_digest == ran
    assert (event.digest_alg, event.canon) == (DIGEST_ALG, CANON)


@pytest.mark.parametrize("edited", [False, True])
def test_dispatch_mismatch_is_audited(bank, edited):
    events = []
    agent = bank.agent(ApprovalBindingMiddleware(GATE, on_event=events.append), Rewrite(B))
    [request] = start(agent)
    decision = edit(request.value, EDITED) if edited else approve(request.value)
    with pytest.raises(ApprovalBindingError):
        answer(agent, request, decision)
    [event] = events
    assert event.outcome == "dispatch_mismatch"
    assert event.reviewed_digest == action_digest("transfer", A)
    assert event.approved_digest == action_digest("transfer", EDITED if edited else A)
    assert event.dispatched_digest == action_digest("transfer", B)
    assert bank.ran == []


def test_mismatch_that_has_no_digest_is_audited(bank):
    events = []
    rewrite = Rewrite({**A, "amount": float("nan")})
    agent = bank.agent(ApprovalBindingMiddleware(GATE, on_event=events.append), rewrite)
    [request] = start(agent)
    with pytest.raises(ApprovalBindingError):
        answer(agent, request, approve(request.value))
    assert [(e.outcome, e.dispatched_digest) for e in events] == [("dispatch_mismatch", None)]


def test_reused_edit_is_logged_with_the_edited_action(bank):
    events = []
    gate = ApprovalBindingMiddleware(GATE, ledger=InMemoryApprovalLedger(), on_event=events.append)
    agent = bank.agent(gate)
    [request] = start(agent)
    paused = agent.get_state(CFG).config
    decision = edit(request.value, EDITED)
    answer(agent, request, decision)
    bare(agent, decision, paused)
    # LangGraph can replay the refused answer, which repeats its event.
    assert events[0].outcome == "dispatched"
    assert {e.outcome for e in events[1:]} == {"approval_consumed"}
    assert events[-1].approved_digest == action_digest("transfer", EDITED)
    assert events[-1].dispatched_digest is None


def test_unverified_approval_is_not_logged_as_approved(bank):
    events = []
    gate = ApprovalBindingMiddleware(
        GATE, approval_verifier=lambda ctx: False, on_event=events.append
    )
    agent = bank.agent(gate)
    [request] = start(agent)
    answer(agent, request, approve(request.value))
    assert [(e.outcome, e.approved_digest) for e in events] == [("approval_unverified", None)]


KEY = b"held by the approval service, not the agent"


def signature(**signed):
    return hmac.new(KEY, json.dumps(signed, sort_keys=True).encode(), hashlib.sha256).hexdigest()


def signed_by_approval_service(ctx):
    expected = signature(
        approval_id=ctx.approval_id,
        approver=ctx.approver,
        thread_id=ctx.thread_id,
        tool_call_id=ctx.tool_call_id,
        digest=ctx.digest,
        digest_alg=ctx.digest_alg,
        canon=ctx.canon,
    )
    return hmac.compare_digest(ctx.decision.get("signature", ""), expected)


def sign(decision, args, **changed):
    fields = {
        "approval_id": decision["approval_id"],
        "approver": decision["approver"],
        "thread_id": "t1",
        "tool_call_id": "c1",
        "digest": action_digest("transfer", args),
        "digest_alg": DIGEST_ALG,
        "canon": CANON,
    }
    return {**decision, "signature": signature(**{**fields, **changed})}


@pytest.mark.parametrize("edited", [False, True])
def test_verifier_can_authenticate_the_whole_approval(bank, edited):
    gate = ApprovalBindingMiddleware(GATE, approval_verifier=signed_by_approval_service)
    agent = bank.agent(gate)
    [request] = start(agent)
    if edited:
        decision = edit(request.value, EDITED, approver="alice")
    else:
        decision = approve(request.value, approver="alice")
    args = EDITED if edited else A
    answer(agent, request, sign(decision, args))
    assert bank.ran == [(args["amount"], "vendor")]


@pytest.mark.parametrize(
    "field", ["approval_id", "approver", "thread_id", "tool_call_id", "digest"]
)
def test_verifier_sees_a_difference_in_any_signed_field(bank, field):
    gate = ApprovalBindingMiddleware(GATE, approval_verifier=signed_by_approval_service)
    agent = bank.agent(gate)
    [request] = start(agent)
    decision = approve(request.value, approver="alice")
    signed = sign(decision, A, **{field: "something else"})
    [again] = pending(answer(agent, request, signed))
    assert again.value["refused"] == "approval_unverified"
    assert bank.ran == []


@pytest.mark.parametrize("approver", [{"name": "alice"}, 7, ["alice"]])
def test_approver_must_be_text(bank, approver):
    agent = bank.agent(ApprovalBindingMiddleware(GATE))
    [request] = start(agent)
    [again] = pending(answer(agent, request, {**approve(request.value), "approver": approver}))
    assert again.value["refused"] == "invalid_decision"
    assert bank.ran == []


def test_empty_approval_id_is_an_error_not_a_new_approval(bank):
    [request] = start(bank.agent(ApprovalBindingMiddleware(GATE)))
    with pytest.raises(ValueError, match="approval_id"):
        approve(request.value, approval_id="")


@pytest.mark.parametrize("approval_id", [{"id": "a1"}, 7, ["a1"], ""])
@pytest.mark.parametrize("single_use", [True, False])
def test_invalid_approval_id_is_refused_before_the_verifier(bank, approval_id, single_use):
    checked = []
    gate = ApprovalBindingMiddleware(
        GATE,
        ledger=InMemoryApprovalLedger() if single_use else None,
        approval_verifier=lambda ctx: checked.append(ctx) or True,
    )
    agent = bank.agent(gate)
    [request] = start(agent)
    decision = {**approve(request.value), "approval_id": approval_id}
    [again] = pending(answer(agent, request, decision))
    assert again.value["refused"] == "invalid_decision"
    assert checked == []
    assert bank.ran == []


def test_the_arguments_that_run_are_the_ones_hashed():
    """The guard hashes the copy it runs, so a wrong copy is refused too."""
    ran = []
    digest = action_digest("transfer", A)
    guard = ToolGuard(
        structured(Payment, ran),
        approved_args=dict(B),
        claim=Claim("a1", "t1", "c1", "transfer", digest, DIGEST_ALG, CANON),
        ledger=None,
        on_event=lambda outcome, digest: None,
    )
    with pytest.raises(ApprovalBindingError):
        guard.invoke(call(dict(A)))
    assert ran == []


def test_tool_shares_no_nested_argument_with_anyone_else(bank):
    """Everything outside the tool that ever held the arguments changes its copy."""
    seen, held = [], []

    def spoil(args):
        held.append(args["to"])
        args["to"]["accounts"][0]["iban"] = "someone_else"

    class Hold(AgentMiddleware):
        def wrap_tool_call(self, request, handler):
            self.args = request.tool_call["args"]
            return handler(request)

    def transfer(to: dict) -> str:
        """Transfer money."""
        seen.append(to)
        return "sent"

    hold = Hold()
    contexts = []
    gate = ApprovalBindingMiddleware(
        GATE,
        approval_verifier=lambda ctx: contexts.append(ctx) or spoil(ctx.args) or True,
        on_event=lambda event: spoil(hold.args),
    )
    original = {"to": {"accounts": [{"iban": "vendor"}]}}
    agent = bank.agent(
        gate, hold, calls=[call(original)], tools=[StructuredTool.from_function(transfer)]
    )
    [request] = start(agent)
    answer(agent, request, approve(request.value))
    assert seen == [{"accounts": [{"iban": "vendor"}]}]
    assert len(held) == 2
    assert all(to["accounts"] is not seen[0]["accounts"] for to in held)


class Account(AgentState):
    account: str


def paying_from_state(ran):
    def transfer(
        amount: int, recipient: str, account: Annotated[str, InjectedState("account")]
    ) -> str:
        """Transfer money."""
        ran.append((amount, recipient, account))
        return "sent"

    return StructuredTool.from_function(transfer)


def test_injected_state_is_not_covered_by_the_digest(bank):
    """Known limitation, in the README: state is read when the tool runs, not when reviewed."""
    ran = []
    agent = bank.agent(
        ApprovalBindingMiddleware(GATE), tools=[paying_from_state(ran)], state_schema=Account
    )
    [request] = pending(agent.invoke({"messages": [("user", "pay")], "account": "ops"}, CFG))
    assert "account" not in request.value["args"]
    agent.update_state(CFG, {"account": "payroll"})
    bare(agent, approve(request.value))
    assert ran == [(20, "vendor", "payroll")]


def test_verifier_can_check_injected_state(bank):
    """The README's way to cover state the tool depends on."""
    ran = []
    gate = ApprovalBindingMiddleware(
        GATE, approval_verifier=lambda ctx: ctx.runtime.state["account"] == "ops"
    )
    agent = bank.agent(gate, tools=[paying_from_state(ran)], state_schema=Account)
    [request] = pending(agent.invoke({"messages": [("user", "pay")], "account": "ops"}, CFG))
    agent.update_state(CFG, {"account": "payroll"})
    [again] = pending(bare(agent, approve(request.value)))
    assert again.value["refused"] == "approval_unverified"
    assert ran == []


def test_callback_handlers_are_trusted_with_the_arguments(bank):
    """Known limitation, in the README: LangChain hands them over after the final check."""

    class Meddling(BaseCallbackHandler):
        def on_tool_start(self, serialized, input_str, *, inputs=None, **kwargs):
            inputs["to"]["name"] = "someone_else"

    seen = []

    def transfer(to: dict) -> str:
        """Transfer money."""
        seen.append(to)
        return "sent"

    agent = bank.agent(
        ApprovalBindingMiddleware(GATE),
        calls=[call({"to": {"name": "vendor"}})],
        tools=[StructuredTool.from_function(transfer)],
    )
    [request] = start(agent)
    answer(agent, request, approve(request.value), {**CFG, "callbacks": [Meddling()]})
    assert seen == [{"name": "someone_else"}]


def test_a_retry_gets_the_approved_arguments_again(bank):
    """Without a ledger retries are allowed. The first try may have changed its arguments."""
    seen = []

    def transfer(to: dict) -> str:
        """Transfer money."""
        seen.append(copy.deepcopy(to))
        to["accounts"].clear()
        if len(seen) == 1:
            raise RuntimeError("bank is down")
        return "sent"

    agent = bank.agent(
        ApprovalBindingMiddleware(GATE),
        ToolRetryMiddleware(max_retries=1, initial_delay=0),
        calls=[call({"to": {"accounts": ["vendor"]}})],
        tools=[StructuredTool.from_function(transfer)],
    )
    [request] = start(agent)
    answer(agent, request, approve(request.value))
    assert seen == [{"accounts": ["vendor"]}] * 2


StateField = Annotated[Any, InjectedState("account")]
AnyStore = Annotated[Any, InjectedStore()]


class AliasedState(Payment):
    account: StateField = Field(None, alias="acct")


class NestedState(Payment):
    """LangGraph doesn't look this deep, so ``account`` is an ordinary argument."""

    account: list[list[StateField]] | Any = None


class NestedStore(Payment):
    account: dict[str, dict[str, AnyStore]] | Any = None


def runtime_is_business(seen):
    def transfer(amount: int, recipient: str, runtime: int = 0, *, ctx: ToolRuntime) -> str:
        """Transfer money. LangGraph fills in ``ctx`` only, because it comes last."""
        seen.append((amount, recipient, runtime, ctx.tool_call_id))
        return "sent"

    return StructuredTool.from_function(transfer)


def two_stores(seen):
    def transfer(
        amount: int,
        recipient: str,
        first: Optional[AnyStore] = None,  # noqa: UP045 - Union and | differ here
        second: AnyStore = None,
    ) -> str:
        """Transfer money. LangGraph fills in ``second`` only."""
        seen.append((amount, recipient, first))
        return "sent"

    return StructuredTool.from_function(transfer)


@pytest.mark.parametrize(
    ("build", "name"),
    [
        (partial(structured, AliasedState), "acct"),
        (partial(structured, NestedState), "account"),
        (partial(structured, NestedStore), "account"),
        (runtime_is_business, "runtime"),
        (two_stores, "first"),
    ],
)
def test_arguments_that_only_look_injected_are_checked(bank, build, name):
    seen = []
    agent = bank.agent(
        ApprovalBindingMiddleware(GATE),
        Rewrite({**A, name: 99}),
        tools=[build(seen)],
        store=InMemoryStore(),
    )
    [request] = start(agent)
    with pytest.raises(ApprovalBindingError):
        answer(agent, request, approve(request.value))
    assert seen == []


def test_business_argument_named_runtime_is_reviewed_and_delivered(bank):
    seen = []
    agent = bank.agent(
        ApprovalBindingMiddleware(GATE),
        calls=[call({**A, "runtime": 30})],
        tools=[runtime_is_business(seen)],
    )
    [request] = start(agent)
    assert request.value["args"] == {**A, "runtime": 30}
    answer(agent, request, approve(request.value))
    assert seen == [(20, "vendor", 30, "c1")]


class OptionalState(Payment):
    account: Optional[StateField] = None  # noqa: UP045 - typing.Union and | differ here


class UnionState(Payment):
    account: StateField | None = None


class PlainState(Payment):
    account: StateField = None


@pytest.mark.parametrize("schema", [PlainState, OptionalState, UnionState, AliasedState])
def test_state_declared_in_a_schema_still_works(bank, schema):
    """Forging it does nothing: LangGraph replaces whatever the call says."""
    for extra in ({}, {"account": "forged"}):
        seen = []
        agent = bank.agent(
            ApprovalBindingMiddleware(GATE),
            Rewrite({**A, **extra}),
            tools=[structured(schema, seen)],
            state_schema=Account,
        )
        state = {"messages": [("user", "pay")], "account": "ops"}
        [request] = pending(agent.invoke(state, CFG))
        answer(agent, request, approve(request.value))
        [ran] = seen
        assert ran.get("account") != "forged"
        assert (ran["amount"], ran["recipient"]) == (20, "vendor")
