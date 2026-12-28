"""LangChain agent middleware that ties each approval to the call that runs."""

from __future__ import annotations

import asyncio
import copy
import hmac
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, cast, get_args

from langchain.agents.middleware import (
    AgentMiddleware,
    InterruptOnConfig,
    ToolCallRequest,
)
from langchain_core.messages import ToolCall, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ValidationError

from langchain_approval_binding._digest import CANON, DIGEST_ALG, action_digest
from langchain_approval_binding._guard import (
    AlreadySpentError,
    ApprovalBindingError,
    ToolGuard,
    logger,
)
from langchain_approval_binding._ledger import ApprovalLedger, Claim
from langchain_approval_binding._types import (
    ApprovalContext,
    ApprovalEvent,
    ApprovalRequest,
    Binding,
    DecisionType,
    RefusalReason,
)

ToolResult = ToolMessage | Command[Any]
ApprovalVerifier = Callable[[ApprovalContext], bool]


@dataclass(frozen=True)
class _Refused:
    reason: RefusalReason
    detail: str


@dataclass(frozen=True)
class _Approved:
    tool_call: ToolCall
    digest: str
    context: ApprovalContext


class _Pending:
    """One gated tool call, and the binding a reviewer's answer must match."""

    def __init__(self, request: ToolCallRequest, config: InterruptOnConfig) -> None:
        call = request.tool_call
        if not call.get("id"):
            msg = f"Tool call {call['name']!r} has no ID, so an approval can't be tied to it."
            raise ApprovalBindingError(msg)
        if request.tool is None:
            msg = f"Tool {call['name']!r} needs approval but isn't registered with the agent."
            raise ApprovalBindingError(msg)
        self.request = request
        self.config = config
        # Our own copy, so nothing else can change what was reviewed.
        self.call: ToolCall = {**call, "args": copy.deepcopy(call["args"])}
        self.tool: BaseTool = request.tool
        self.tool_call_id = cast("str", call["id"])
        self.digest = action_digest(call["name"], self.call["args"])
        self.thread_id = str(
            (request.runtime.config.get("configurable") or {}).get("thread_id", "")
        )

    @property
    def binding(self) -> Binding:
        return Binding(
            tool_call_id=self.tool_call_id,
            digest=self.digest,
            digest_alg=DIGEST_ALG,
            canon=CANON,
        )


class ApprovalBindingMiddleware(AgentMiddleware[Any, Any, Any]):
    """Pause for human review, and run only the exact call the reviewer approved.

    Use it instead of `HumanInTheLoopMiddleware` for the tools it covers. Each gated
    call raises one interrupt whose value is an `ApprovalRequest`. Answer it, keyed by
    interrupt ID, with a decision from `approve`, `edit`, `reject` or `respond`.

    An answer that doesn't match the pending call, was already used, or fails
    verification never runs the tool. The call is sent back for review with
    ``refused`` saying why.

    List it last in ``middleware``, so reviewers see the call after other middleware
    has changed it. If something listed later changes the call anyway, the run fails
    with `ApprovalBindingError` rather than running it. Middleware listed later can still
    replace the tool object itself. That can't be prevented, only reported: see
    ``not_dispatched`` in `ApprovalEvent`.
    """

    def __init__(
        self,
        interrupt_on: Mapping[str, bool | InterruptOnConfig],
        *,
        ledger: ApprovalLedger | None = None,
        approval_verifier: ApprovalVerifier | None = None,
        on_event: Callable[[ApprovalEvent], None] | None = None,
        description_prefix: str = "Tool execution requires approval",
    ) -> None:
        """Create the middleware.

        Args:
            interrupt_on: Tools that need review, as in `HumanInTheLoopMiddleware`:
                ``True`` allows every decision, or pass a config with
                ``allowed_decisions`` and optionally ``description`` and ``when``.
            ledger: Turns on single-use approvals. Each approval is claimed here just
                before the tool runs. Without it, approvals are bound to the call but
                resuming an old checkpoint can use one again.
            approval_verifier: Called with an `ApprovalContext` before an approved or
                edited call runs. Return ``True`` to accept. Check the approver's
                identity, a signature or your own approval record here. Rejections and
                responses aren't verified: they never run the tool.
            on_event: Called for each outcome, for audit logs. If it raises on
                ``dispatched``, the tool doesn't run and the approval stays spent.
            description_prefix: Starts the default description shown to reviewers.

        Raises:
            ValueError: If a tool's ``allowed_decisions`` is empty or unknown.
        """
        super().__init__()
        known = get_args(DecisionType)
        self._interrupt_on: dict[str, InterruptOnConfig] = {}
        for name, config in interrupt_on.items():
            if config is False:
                continue
            resolved = (
                InterruptOnConfig(allowed_decisions=list(known)) if config is True else config
            )
            allowed = resolved.get("allowed_decisions")
            if not allowed or any(decision not in known for decision in allowed):
                msg = f"`allowed_decisions` for {name!r} must be a non-empty subset of {known}."
                raise ValueError(msg)
            self._interrupt_on[name] = resolved
        self._ledger = ledger
        self._verifier = approval_verifier
        self._on_event = on_event
        self._description_prefix = description_prefix

    def wrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolResult]
    ) -> ToolResult:
        """Review the call, then run exactly what was approved."""
        pending = self._pending(request)
        if pending is None:
            return handler(request)
        refused: RefusalReason | None = None
        while True:
            # Each pass is a new interrupt. On resume the node starts over and LangGraph
            # replays earlier answers in order, so refused ones are refused again.
            answer = interrupt(self._approval_request(pending, refused))
            verdict = self._judge(pending, answer)
            if isinstance(verdict, _Approved) and not self._verified(verdict):
                verdict = _Refused("approval_unverified", "approval_verifier refused it")
            if isinstance(verdict, ToolMessage):
                return verdict
            if isinstance(verdict, _Refused):
                refused = self._refuse(pending, answer, verdict)
                continue
            guard, guarded = self._guard(pending, verdict)
            try:
                result = handler(guarded)
            except AlreadySpentError:
                result = None
            if guard.error is not None:
                raise guard.error
            if guard.refused is None:
                if not guard.reached:
                    self._not_dispatched(pending, verdict)
                return cast("ToolResult", result)
            refused = self._refuse(pending, answer, _spent(guard), verdict)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolResult]],
    ) -> ToolResult:
        """Async version of `wrap_tool_call`."""
        pending = self._pending(request)
        if pending is None:
            return await handler(request)
        refused: RefusalReason | None = None
        while True:
            answer = interrupt(self._approval_request(pending, refused))
            verdict = self._judge(pending, answer)
            if isinstance(verdict, _Approved) and not await asyncio.to_thread(
                self._verified, verdict
            ):
                verdict = _Refused("approval_unverified", "approval_verifier refused it")
            if isinstance(verdict, ToolMessage):
                return verdict
            if isinstance(verdict, _Refused):
                refused = self._refuse(pending, answer, verdict)
                continue
            guard, guarded = self._guard(pending, verdict)
            try:
                result = await handler(guarded)
            except AlreadySpentError:
                result = None
            if guard.error is not None:
                raise guard.error
            if guard.refused is None:
                if not guard.reached:
                    self._not_dispatched(pending, verdict)
                return cast("ToolResult", result)
            refused = self._refuse(pending, answer, _spent(guard), verdict)

    def _pending(self, request: ToolCallRequest) -> _Pending | None:
        config = self._interrupt_on.get(request.tool_call["name"])
        if config is None:
            return None
        when = config.get("when")
        if when is not None and not when(request):
            return None
        return _Pending(request, config)

    def _approval_request(
        self, pending: _Pending, refused: RefusalReason | None
    ) -> ApprovalRequest:
        call = pending.call
        description = pending.config.get("description")
        if callable(description):
            description = description(
                copy.deepcopy(call),
                pending.request.state,
                pending.request.runtime,  # type: ignore[arg-type]
            )
        elif description is None:
            description = (
                f"{self._description_prefix}\n\nTool: {call['name']}\nArgs: {call['args']}"
            )
        value = ApprovalRequest(
            type="tool_approval",
            tool_call_id=pending.tool_call_id,
            name=call["name"],
            args=copy.deepcopy(call["args"]),
            description=description,
            allowed_decisions=list(pending.config["allowed_decisions"]),
            binding=pending.binding,
        )
        if refused is not None:
            value["refused"] = refused
        return value

    def _judge(self, pending: _Pending, answer: Any) -> _Approved | _Refused | ToolMessage:  # noqa: ANN401
        """Check the answer against the pending call, without running anything."""
        if not isinstance(answer, Mapping):
            return _Refused("invalid_decision", "the answer isn't an object")
        kind = answer.get("type")
        if kind not in pending.config["allowed_decisions"]:
            return _Refused("invalid_decision", f"decision type {kind!r} isn't allowed")
        binding = answer.get("binding")
        if not isinstance(binding, Mapping):
            return _Refused("invalid_decision", "the answer has no binding")
        for key, expected in pending.binding.items():
            if not hmac.compare_digest(
                str(binding.get(key)).encode(), cast("str", expected).encode()
            ):
                return _Refused("approval_mismatch", f"`{key}` isn't the pending call's")

        if kind in ("reject", "respond"):
            return self._message(pending, answer)

        approver = answer.get("approver")
        if not (approver is None or isinstance(approver, str)):
            return _Refused("invalid_decision", "`approver` isn't a string")
        approval_id = answer.get("approval_id")
        if approval_id is None and self._ledger is not None:
            return _Refused("invalid_decision", "single-use approvals need an `approval_id`")
        if approval_id is not None and not (isinstance(approval_id, str) and approval_id):
            return _Refused("invalid_decision", "`approval_id` isn't a non-empty string")

        call = pending.call
        if kind == "edit":
            edited = answer.get("edited_action")
            problem = _edit_problem(edited, pending)
            if problem:
                return _Refused("invalid_decision", problem)
            call = {**call, "args": copy.deepcopy(cast("dict[str, Any]", edited)["args"])}
        digest = action_digest(call["name"], call["args"])
        context = ApprovalContext(
            tool_name=call["name"],
            args=copy.deepcopy(call["args"]),
            digest=digest,
            thread_id=pending.thread_id,
            tool_call_id=pending.tool_call_id,
            approval_id=approval_id,
            approver=approver,
            decision=answer,
            runtime=pending.request.runtime,
        )
        return _Approved(call, digest, context)

    def _verified(self, approved: _Approved) -> bool:
        # `is True`, so a verifier that forgets to return anything refuses.
        return self._verifier is None or self._verifier(approved.context) is True

    def _guard(self, pending: _Pending, approved: _Approved) -> tuple[ToolGuard, ToolCallRequest]:
        context = approved.context
        claim = Claim(
            approval_id=context.approval_id or "",
            thread_id=pending.thread_id,
            tool_call_id=pending.tool_call_id,
            tool_name=context.tool_name,
            digest=approved.digest,
            digest_alg=DIGEST_ALG,
            canon=CANON,
            approver=context.approver,
        )
        guard = ToolGuard(
            pending.tool,
            approved_args=approved.tool_call["args"],
            claim=claim,
            ledger=self._ledger,
            on_event=lambda outcome, digest: self._emit(
                outcome, pending, context.decision, approved=approved, dispatched_digest=digest
            ),
        )
        request = pending.request.override(
            tool_call=approved.tool_call, tool=cast("BaseTool", guard)
        )
        return guard, request

    def _message(self, pending: _Pending, answer: Mapping[str, Any]) -> ToolMessage:
        reason = answer.get("message")
        name = pending.call["name"]
        if answer["type"] == "respond":
            self._emit("answered", pending, answer)
            content, status = str(reason or ""), "success"
        else:
            self._emit("approval_denied", pending, answer)
            status = "error"
            content = f"A human reviewer rejected the call to `{name}`. It was not run. " + (
                f"Reason: {reason}"
                if reason
                else "Don't retry it unless the user explicitly asks for it."
            )
        return ToolMessage(
            content=content,
            name=name,
            tool_call_id=pending.tool_call_id,
            status=cast("Any", status),
        )

    def _not_dispatched(self, pending: _Pending, approved: _Approved) -> None:
        detail = "middleware listed later answered the call or replaced the tool"
        logger.warning(
            "Approved call to %s (%s) never reached the final check: %s",
            pending.call["name"],
            pending.tool_call_id,
            detail,
        )
        self._emit("not_dispatched", pending, approved.context.decision, detail, approved=approved)

    def _refuse(
        self,
        pending: _Pending,
        answer: Any,  # noqa: ANN401
        refused: _Refused,
        approved: _Approved | None = None,
    ) -> RefusalReason:
        logger.warning(
            "Refused approval for %s (%s): %s: %s",
            pending.call["name"],
            pending.tool_call_id,
            refused.reason,
            refused.detail,
        )
        self._emit(refused.reason, pending, answer, refused.detail, approved=approved)
        return refused.reason

    def _emit(
        self,
        outcome: Any,  # noqa: ANN401
        pending: _Pending,
        answer: Any,  # noqa: ANN401
        detail: str = "",
        *,
        approved: _Approved | None = None,
        dispatched_digest: str | None = None,
    ) -> None:
        if self._on_event is None:
            return
        fields = answer if isinstance(answer, Mapping) else {}
        binding = fields.get("binding")
        self._on_event(
            ApprovalEvent(
                outcome=outcome,
                tool_name=pending.call["name"],
                tool_call_id=pending.tool_call_id,
                thread_id=pending.thread_id,
                reviewed_digest=pending.digest,
                presented_digest=binding.get("digest") if isinstance(binding, Mapping) else None,
                approved_digest=approved.digest if approved else None,
                dispatched_digest=dispatched_digest,
                approval_id=fields.get("approval_id"),
                approver=fields.get("approver"),
                detail=detail,
            )
        )


def _spent(guard: ToolGuard) -> _Refused:
    if guard.refused == "mismatch":
        return _Refused("approval_mismatch", "this approval was used for a different call")
    return _Refused("approval_consumed", "this approval has already been used")


def _edit_problem(edited: Any, pending: _Pending) -> str | None:  # noqa: ANN401
    """Catch a bad edit before it spends the approval."""
    if not isinstance(edited, Mapping) or not isinstance(edited.get("args"), dict):
        return "`edited_action` needs `name` and `args`"
    if edited.get("name") != pending.call["name"]:
        return "an edit can't switch to a different tool"
    try:
        action_digest(pending.call["name"], edited["args"])
        schema = pending.tool.tool_call_schema
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            schema.model_validate(edited["args"])
    except (ValidationError, ValueError) as exc:
        return f"edited arguments aren't valid: {exc}"
    return None
