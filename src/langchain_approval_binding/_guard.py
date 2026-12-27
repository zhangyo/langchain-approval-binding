"""Stand-in for a tool that checks the approval at the moment it's invoked."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from typing import Any, Literal

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langgraph.errors import GraphInterrupt
from langgraph.prebuilt.tool_node import ToolRuntime
from langgraph.store.base import BaseStore

from langchain_approval_binding._digest import CanonicalizationError, action_digest
from langchain_approval_binding._ledger import ApprovalLedger, Claim, Outcome

logger = logging.getLogger("langchain_approval_binding")


class ApprovalBindingError(RuntimeError):
    """The approval can't be enforced as set up, so the tool was not run (or not again)."""


class AlreadySpentError(Exception):
    """Internal: the ledger refused the claim."""


class ToolGuard:
    """Wraps one tool for one approved call.

    LangGraph's tool node calls ``invoke`` after every middleware has run, so checking
    here covers middleware listed after the approval middleware too.
    """

    def __init__(
        self,
        tool: BaseTool,
        *,
        approved_args: dict[str, Any],
        claim: Claim,
        ledger: ApprovalLedger | None,
        on_dispatch: Callable[[], None],
    ) -> None:
        self._tool = tool
        self._approved_args = approved_args
        self._claim = claim
        self._ledger = ledger
        self._on_dispatch = on_dispatch
        self.refused: Literal["consumed", "mismatch"] | None = None
        self.error: ApprovalBindingError | None = None

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        return getattr(self._tool, name)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        """Other middleware may check ``isinstance(request.tool, BaseTool)``."""
        return type(self._tool)

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:  # noqa: ANN401
        self._check_unchanged(input)
        if self._ledger is not None:
            self._accept(self._ledger.claim(self._claim))
        self._on_dispatch()
        try:
            result = self._tool.invoke(input, config, **kwargs)
        except Exception as exc:
            self._finish("failed")
            self._reject_nested_interrupt(exc)
            raise
        self._finish(_outcome(result))
        return result

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:  # noqa: ANN401
        self._check_unchanged(input)
        if self._ledger is not None:
            self._accept(await asyncio.to_thread(self._ledger.claim, self._claim))
        self._on_dispatch()
        try:
            result = await self._tool.ainvoke(input, config, **kwargs)
        except Exception as exc:
            await asyncio.to_thread(self._finish, "failed")
            self._reject_nested_interrupt(exc)
            raise
        await asyncio.to_thread(self._finish, _outcome(result))
        return result

    def _check_unchanged(self, call: Any) -> None:  # noqa: ANN401
        try:
            same = (
                isinstance(call, Mapping)
                and action_digest(call["name"], self._reviewable(call["args"]))
                == self._claim.digest
            )
        except (CanonicalizationError, KeyError, TypeError):
            same = False
        if not same:
            self.error = ApprovalBindingError(
                f"Tool call {self._claim.tool_name!r} was changed after it was approved, by "
                "middleware listed after ApprovalBindingMiddleware. The tool was not run. "
                "List ApprovalBindingMiddleware last so reviewers see the final call."
            )
            raise self.error

    def _reviewable(self, args: Mapping[str, Any]) -> dict[str, Any]:
        """Drop what LangGraph injects (state, store, runtime): the model can't set it."""
        by_schema = not isinstance(self._tool.args_schema, dict)
        declared = self._tool.args
        return {
            key: value
            for key, value in args.items()
            if key in self._approved_args
            or key in declared
            or not (by_schema or isinstance(value, (ToolRuntime, BaseStore)))
        }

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


def _outcome(result: Any) -> Outcome:  # noqa: ANN401
    failed = isinstance(result, ToolMessage) and result.status == "error"
    return "failed" if failed else "completed"
