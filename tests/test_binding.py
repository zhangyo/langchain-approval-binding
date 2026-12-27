"""The call that runs is the call that was reviewed."""

import hashlib

import pytest
from conftest import CFG, A, B, answer, bare, call, pending, start, swap_args
from langchain.agents.middleware import AgentMiddleware
from langchain.tools import ToolRuntime
from langchain_core.tools import StructuredTool, tool
from langgraph.types import Command

from langchain_approval_binding import (
    ApprovalBindingError,
    ApprovalBindingMiddleware,
    CanonicalizationError,
    InMemoryApprovalLedger,
    action_digest,
    approve,
    edit,
    reject,
    respond,
)

GATE = {"transfer": True}


class Rewrite(AgentMiddleware):
    """Other middleware that changes tool arguments. ``args`` can change between runs."""

    def __init__(self, args):
        super().__init__()
        self.args = args

    def wrap_tool_call(self, request, handler):
        return handler(request.override(tool_call={**request.tool_call, "args": dict(self.args)}))


def test_approved_call_runs_once(bank):
    agent = bank.agent(ApprovalBindingMiddleware(GATE))
    [request] = start(agent)
    assert bank.ran == []
    assert request.value["args"] == A
    result = answer(agent, request, approve(request.value))
    assert bank.ran == [(20, "vendor")]
    assert result["messages"][-1].content == "done"


@pytest.mark.parametrize("as_node", [None, "model"])
@pytest.mark.parametrize("by_id", [True, False])
def test_swapped_args_are_sent_back_for_review(bank, as_node, by_id):
    agent = bank.agent(ApprovalBindingMiddleware(GATE))
    [request] = start(agent)
    swap_args(agent, B, as_node=as_node)
    decision = approve(request.value)
    result = answer(agent, request, decision) if by_id else bare(agent, decision)
    [again] = pending(result)
    assert bank.ran == []
    assert again.value["args"] == B


def test_stale_answer_to_a_newer_request_is_refused(bank):
    agent = bank.agent(ApprovalBindingMiddleware(GATE))
    [old] = start(agent)
    swap_args(agent, B)
    [new] = pending(agent.invoke(None, CFG))
    [again] = pending(answer(agent, new, approve(old.value)))
    assert bank.ran == []
    assert again.value["refused"] == "approval_mismatch"
    # Reviewing the call as it stands now does release it.
    answer(agent, again, approve(again.value))
    assert bank.ran == [(2000, "someone_else")]


def test_mismatch_does_not_spend_the_approval(bank):
    ledger = InMemoryApprovalLedger()
    agent = bank.agent(ApprovalBindingMiddleware(GATE, ledger=ledger))
    [old] = start(agent)
    swap_args(agent, B)
    [new] = pending(agent.invoke(None, CFG))
    answer(agent, new, approve(old.value, approval_id="a1"))
    assert ledger.get("a1") is None


def test_reviewer_sees_args_after_earlier_middleware(bank):
    agent = bank.agent(Rewrite(B), ApprovalBindingMiddleware(GATE))
    [request] = start(agent)
    assert request.value["args"] == B
    answer(agent, request, approve(request.value))
    assert bank.ran == [(2000, "someone_else")]


def test_earlier_middleware_changing_its_mind_is_caught(bank):
    rewrite = Rewrite(A)
    agent = bank.agent(rewrite, ApprovalBindingMiddleware(GATE))
    [request] = start(agent)
    rewrite.args = B
    [again] = pending(answer(agent, request, approve(request.value)))
    assert bank.ran == []
    assert again.value["refused"] == "approval_mismatch"


def test_later_middleware_cannot_change_an_approved_call(bank):
    ledger = InMemoryApprovalLedger()
    agent = bank.agent(ApprovalBindingMiddleware(GATE, ledger=ledger), Rewrite(B))
    [request] = start(agent)
    with pytest.raises(ApprovalBindingError, match="last"):
        answer(agent, request, approve(request.value, approval_id="a1"))
    assert bank.ran == []
    assert ledger.get("a1") is None


def test_edit_runs_the_edited_args(bank):
    agent = bank.agent(ApprovalBindingMiddleware(GATE))
    [request] = start(agent)
    answer(agent, request, edit(request.value, {"amount": 5, "recipient": "vendor"}))
    assert bank.ran == [(5, "vendor")]


def test_edit_is_bound_too(bank):
    agent = bank.agent(ApprovalBindingMiddleware(GATE), Rewrite(B))
    [request] = start(agent)
    with pytest.raises(ApprovalBindingError):
        answer(agent, request, edit(request.value, {"amount": 5, "recipient": "vendor"}))
    assert bank.ran == []


@pytest.mark.parametrize(
    "edited",
    [
        {"name": "transfer", "args": {"amount": "lots", "recipient": "vendor"}},
        {"name": "transfer", "args": {"amount": 5}},
        {"name": "other_tool", "args": A},
        {"name": "transfer"},
        None,
    ],
)
def test_bad_edits_are_sent_back(bank, edited):
    agent = bank.agent(ApprovalBindingMiddleware(GATE))
    [request] = start(agent)
    decision = {**edit(request.value, {}), "edited_action": edited}
    [again] = pending(answer(agent, request, decision))
    assert again.value["refused"] == "invalid_decision"
    assert bank.ran == []


def test_reject_and_respond_do_not_run_the_tool(bank):
    for build, text in ((reject, "too much"), (respond, "already paid")):
        agent = bank.agent(ApprovalBindingMiddleware(GATE))
        [request] = start(agent)
        result = answer(agent, request, build(request.value, text))
        assert text in result["messages"][-2].content
    assert bank.ran == []


@pytest.mark.parametrize(
    "decision",
    [
        "approve",
        None,
        {"type": "approve"},
        {"type": "yes"},
        {"type": ["approve"]},
        {"decisions": [{"type": "approve"}]},
        {"type": "approve", "binding": {}},
    ],
)
def test_answers_without_a_valid_binding_never_run_the_tool(bank, decision):
    agent = bank.agent(ApprovalBindingMiddleware(GATE))
    [request] = start(agent)
    [again] = pending(answer(agent, request, decision))
    assert again.value["refused"] in ("invalid_decision", "approval_mismatch")
    assert bank.ran == []


@pytest.mark.parametrize("field", ["tool_call_id", "digest", "digest_alg", "canon"])
def test_every_binding_field_counts(bank, field):
    agent = bank.agent(ApprovalBindingMiddleware(GATE))
    [request] = start(agent)
    decision = approve(request.value)
    decision["binding"] = {**decision["binding"], field: "x"}
    [again] = pending(answer(agent, request, decision))
    assert again.value["refused"] == "approval_mismatch"
    assert bank.ran == []


def test_disallowed_decision_is_refused(bank):
    gate = {"transfer": {"allowed_decisions": ["reject"]}}
    agent = bank.agent(ApprovalBindingMiddleware(gate))
    [request] = start(agent)
    [again] = pending(answer(agent, request, approve(request.value)))
    assert again.value["refused"] == "invalid_decision"
    assert bank.ran == []


def test_two_calls_cannot_trade_approvals(bank):
    agent = bank.agent(
        ApprovalBindingMiddleware(GATE), calls=[call(dict(A), "c1"), call(dict(B), "c2")]
    )
    first, second = start(agent)
    resume = {first.id: approve(second.value), second.id: approve(first.value)}
    again = pending(agent.invoke(Command(resume=resume), CFG))
    assert {i.value["refused"] for i in again} == {"approval_mismatch"}
    assert bank.ran == []


def test_ungated_and_when(bank):
    agent = bank.agent(ApprovalBindingMiddleware({"transfer": False}))
    assert start(agent) == []
    small = {
        "allowed_decisions": ["approve"],
        "when": lambda r: r.tool_call["args"]["amount"] > 100,
    }
    agent = bank.agent(ApprovalBindingMiddleware({"transfer": small}))
    assert start(agent) == []
    assert len(bank.ran) == 2


def test_injected_runtime_does_not_break_binding(bank):
    seen = []

    @tool
    def transfer(amount: int, recipient: str, runtime: ToolRuntime) -> str:
        """Transfer money."""
        seen.append((amount, recipient, runtime.tool_call_id))
        return "sent"

    agent = bank.agent(ApprovalBindingMiddleware(GATE), tools=[transfer])
    [request] = start(agent)
    assert set(request.value["args"]) == {"amount", "recipient"}
    answer(agent, request, approve(request.value))
    assert seen == [(20, "vendor", "c1")]


def test_json_schema_tools_reject_added_args(bank):
    seen = []
    remote = StructuredTool(
        name="transfer",
        description="Transfer money.",
        args_schema={
            "type": "object",
            "properties": {"amount": {"type": "integer"}, "recipient": {"type": "string"}},
        },
        func=lambda **kwargs: seen.append(kwargs) or "sent",
    )
    agent = bank.agent(ApprovalBindingMiddleware(GATE), tools=[remote])
    [request] = start(agent)
    answer(agent, request, approve(request.value))
    assert seen == [A]

    agent = bank.agent(
        ApprovalBindingMiddleware(GATE), Rewrite({**A, "force": True}), tools=[remote]
    )
    [request] = start(agent)
    with pytest.raises(ApprovalBindingError):
        answer(agent, request, approve(request.value))
    assert seen == [A]


@pytest.mark.parametrize("verdict", [False, None, "yes"])
def test_verifier_must_return_true(bank, verdict):
    agent = bank.agent(ApprovalBindingMiddleware(GATE, approval_verifier=lambda ctx: verdict))
    [request] = start(agent)
    [again] = pending(answer(agent, request, approve(request.value)))
    assert again.value["refused"] == "approval_unverified"
    assert bank.ran == []


def test_verifier_can_refuse_self_approval(bank):
    def not_requester(ctx):
        assert ctx.digest == action_digest("transfer", ctx.args)
        return ctx.approver not in (None, ctx.runtime.context["user"])

    agent = bank.agent(
        ApprovalBindingMiddleware(GATE, approval_verifier=not_requester), context_schema=dict
    )
    ctx = {"user": "alice"}
    [request] = agent.invoke({"messages": [("user", "pay")]}, CFG, context=ctx)["__interrupt__"]
    own = Command(resume={request.id: approve(request.value, approver="alice")})
    [again] = pending(agent.invoke(own, CFG, context=ctx))
    assert bank.ran == []
    other = Command(resume={again.id: approve(again.value, approver="bob")})
    agent.invoke(other, CFG, context=ctx)
    assert bank.ran == [(20, "vendor")]


def test_events_separate_a_human_no_from_drift(bank):
    events = []
    rewrite = Rewrite(A)
    agent = bank.agent(rewrite, ApprovalBindingMiddleware(GATE, on_event=events.append))
    [request] = start(agent)
    rewrite.args = B
    [again] = pending(answer(agent, request, approve(request.value, approver="bob")))
    drift = events[-1]
    assert (drift.outcome, drift.approver) == ("approval_mismatch", "bob")
    assert drift.presented_digest == action_digest("transfer", A)
    assert drift.digest == action_digest("transfer", B)
    answer(agent, again, reject(again.value))
    assert events[-1].outcome == "approval_denied"


def test_config_errors():
    for decisions in ([], ["aprove"]):
        with pytest.raises(ValueError, match="allowed_decisions"):
            ApprovalBindingMiddleware({"transfer": {"allowed_decisions": decisions}})


def test_digest_rules():
    d = action_digest
    assert d("t", {"a": 1, "b": 2}) == d("t", {"b": 2, "a": 1})
    assert d("t", {"a": 20}) == d("t", {"a": 20.0})
    assert d("t", {"a": 1}) != d("t", {"a": True})
    assert d("t", {"a": "10000"}) != d("t", {"a": 10000})
    assert d("t", {"a": 1}) != d("u", {"a": 1})
    # Pinned, so an accidental change to the byte format fails here.
    body = b'{"args":{"amount":20,"recipient":"vendor"},"name":"transfer"}'
    pinned = hashlib.sha256(b"langchain-approval-binding/action/v1\x00" + body).hexdigest()
    assert d("transfer", A) == pinned
    for bad in ({"a": float("nan")}, {"a": 2**60}, {"a": object()}, {1: "a"}):
        with pytest.raises(CanonicalizationError):
            d("t", bad)
