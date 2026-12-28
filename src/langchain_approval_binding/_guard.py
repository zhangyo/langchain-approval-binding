"""Stand-in for a tool that checks the approval at the moment it's invoked."""

from __future__ import annotations

import asyncio
import copy
import inspect
import logging
from collections.abc import Callable
from typing import Any, Literal, get_args, get_origin, get_type_hints

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langgraph.errors import GraphInterrupt
from langgraph.prebuilt.tool_node import InjectedState, InjectedStore, ToolRuntime

from langchain_approval_binding._digest import CanonicalizationError, action_digest
from langchain_approval_binding._ledger import ApprovalLedger, Claim, Outcome

logger = logging.getLogger("langchain_approval_binding")

_INJECTED_BY_LANGGRAPH = (InjectedState, InjectedStore, ToolRuntime)


class ApprovalBindingError(RuntimeError):
    """The approval can't be enforced as set up, so the tool was not run (or not again)."""


class AlreadySpentError(Exception):
    """Internal: the ledger refused the claim."""


class ToolGuard:
    """Wraps one tool for one approved call.

    LangGraph's tool node calls ``invoke`` after every middleware has run, so checking
    here covers middleware listed after the approval middleware too. It covers only
    ``invoke`` and ``ainvoke`` on this object: middleware that puts another tool in the
    request, or calls the wrapped tool some other way, goes around it. If ``invoke`` was
    never called, ``reached`` stays false, so the caller can at least report it.
    """

    def __init__(
        self,
        tool: BaseTool,
        *,
        approved_args: dict[str, Any],
        claim: Claim,
        ledger: ApprovalLedger | None,
        on_event: Callable[[Literal["dispatched", "dispatch_mismatch"], str | None], None],
    ) -> None:
        self._tool = tool
        self._approved_args = approved_args
        self._claim = claim
        self._ledger = ledger
        self._on_event = on_event
        self.reached = False
        self.refused: Literal["consumed", "mismatch"] | None = None
        self.error: ApprovalBindingError | None = None

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        return getattr(self._tool, name)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        """Other middleware may check ``isinstance(request.tool, BaseTool)``."""
        return type(self._tool)

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:  # noqa: ANN401
        call, digest = self._verified(input)
        if self._ledger is not None:
            self._accept(self._ledger.claim(self._claim))
        self._on_event("dispatched", digest)
        try:
            result = self._tool.invoke(call, config, **kwargs)
        except Exception as exc:
            self._finish("failed")
            self._reject_nested_interrupt(exc)
            raise
        self._finish(_outcome(result))
        return result

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:  # noqa: ANN401
        call, digest = self._verified(input)
        if self._ledger is not None:
            self._accept(await asyncio.to_thread(self._ledger.claim, self._claim))
        self._on_event("dispatched", digest)
        try:
            result = await self._tool.ainvoke(call, config, **kwargs)
        except Exception as exc:
            await asyncio.to_thread(self._finish, "failed")
            self._reject_nested_interrupt(exc)
            raise
        await asyncio.to_thread(self._finish, _outcome(result))
        return result

    def _verified(self, call: Any) -> tuple[dict[str, Any], str]:  # noqa: ANN401
        """Check the call against the approval. Return what to run, and its digest."""
        self.reached = True
        injectable = _injected_params(self._tool)
        injected: dict[str, Any] = {}
        # What will run: a deep copy that nothing else has, hashed below. Other middleware
        # can hold on to the originals and change them while the approval is claimed.
        args = copy.deepcopy(self._approved_args)
        digest = None
        try:
            reviewable = {}
            for key, value in call["args"].items():
                if key in injectable and key not in self._approved_args:
                    injected[key] = value
                else:
                    reviewable[key] = value
            digest = action_digest(call["name"], reviewable)
            unchanged = (
                digest == self._claim.digest == action_digest(call["name"], args)
                and call["id"] == self._claim.tool_call_id
            )
        except (CanonicalizationError, AttributeError, KeyError, TypeError):
            unchanged = False
        if digest is None or not unchanged:
            self.error = ApprovalBindingError(
                f"Tool call {self._claim.tool_name!r} was changed after it was approved, by "
                "middleware listed after ApprovalBindingMiddleware. The tool was not run. "
                "List ApprovalBindingMiddleware last so reviewers see the final call."
            )
            self._on_event("dispatch_mismatch", digest)
            raise self.error
        return {**call, "args": {**args, **injected}}, digest

    def _accept(self, result: str) -> None:
        if result == "claimed":
            return
        self.refused = "mismatch" if result == "mismatch" else "consumed"
        raise AlreadySpentError

    def _finish(self, outcome: Outcome) -> None:
        if self._ledger is None:
            return
        try:
            self._ledger.finish(self._claim.approval_id, outcome)
        except Exception:
            # The tool has already run, so keep its result. The claim stays spent and
            # will read as "unknown".
            logger.exception("Couldn't record outcome of approval %s", self._claim.approval_id)

    def _reject_nested_interrupt(self, exc: Exception) -> None:
        if self._ledger is not None and isinstance(exc, GraphInterrupt):
            self.error = ApprovalBindingError(
                f"Tool {self._claim.tool_name!r} called interrupt() itself. Resuming would "
                "start it again on an approval that's already used, which single-use "
                "approvals don't allow. Move the interrupt out of the tool."
            )
            raise self.error from exc


def _injected_params(tool: BaseTool) -> set[str]:
    """Names of the parameters LangGraph's tool node fills in, whatever the call says.

    Reads the same declarations as the tool node: the input schema and the annotations of
    the wrapped function. Anything else a call contains counts as an argument, so if the
    two ever disagree the call is refused rather than run.
    """
    schema = inspect.signature(tool.get_input_schema()).parameters
    declared = {name: param.annotation for name, param in schema.items()}
    func = getattr(tool, "func", None) or getattr(tool, "coroutine", None)
    if func is not None:
        declared = {**get_type_hints(func, include_extras=True), **declared}
    # The tool node also fills any parameter called "runtime", whatever its type.
    return {name for name, type_ in declared.items() if name == "runtime" or _is_injected(type_)}


def _is_injected(annotation: Any) -> bool:  # noqa: ANN401
    if isinstance(annotation, _INJECTED_BY_LANGGRAPH):
        return True
    for candidate in (annotation, get_origin(annotation)):
        if isinstance(candidate, type) and issubclass(candidate, _INJECTED_BY_LANGGRAPH):
            return True
    return any(_is_injected(arg) for arg in get_args(annotation))


def _outcome(result: Any) -> Outcome:  # noqa: ANN401
    failed = isinstance(result, ToolMessage) and result.status == "error"
    return "failed" if failed else "completed"
