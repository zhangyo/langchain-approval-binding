"""Stand-in for a tool that checks the approval at the moment it's invoked."""

from __future__ import annotations

import asyncio
import copy
import inspect
import logging
from collections.abc import Callable
from typing import Annotated, Any, Literal, Union, get_args, get_origin, get_type_hints

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langgraph.errors import GraphInterrupt
from langgraph.prebuilt.tool_node import InjectedState, ToolRuntime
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
        state_params = _state_params(self._tool)
        injected: dict[str, Any] = {}
        # What will run: a deep copy that nothing else has, hashed below. Other middleware
        # can hold on to the originals and change them while the approval is claimed.
        args = copy.deepcopy(self._approved_args)
        digest = None
        try:
            reviewable = {}
            for key, value in call["args"].items():
                # Runtimes and stores are recognised by value: only LangGraph has them, and
                # a business argument can't be one, whatever the parameter is called.
                supplied = key in state_params or isinstance(value, (ToolRuntime, BaseStore))
                if supplied and key not in self._approved_args:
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


def _state_params(tool: BaseTool) -> set[str]:
    """Names of the parameters LangGraph's tool node fills from graph state.

    State can hold any value, so these go by name. That's safe because the tool node
    replaces or removes whatever the call has under them. It isn't for a name the tool
    node wouldn't recognise, so this follows its rules exactly: the input schema's field
    names, not aliases, then the annotations of the wrapped function.
    """
    schema: Any = tool.get_input_schema()
    fields = schema.model_fields if hasattr(schema, "model_fields") else schema.__fields__
    aliases = {field.alias: name for name, field in fields.items() if field.alias}
    func = getattr(tool, "func", None) or getattr(tool, "coroutine", None)
    declared = get_type_hints(func, include_extras=True) if func else {}
    for name, param in inspect.signature(schema).parameters.items():
        if name in fields or name in aliases:
            declared[aliases.get(name, name)] = param.annotation
    return {
        name
        for name, annotation in declared.items()
        if _is_state(annotation) or any(_is_state(arg) for arg in get_args(annotation))
    }


def _is_state(annotation: Any) -> bool:  # noqa: ANN401
    if isinstance(annotation, InjectedState):
        return True
    if isinstance(annotation, type) and issubclass(annotation, InjectedState):
        return True
    # Not ``X | Y``, which Python before 3.14 keeps apart from Union, as LangGraph does.
    if get_origin(annotation) in (Union, Annotated):
        return any(_is_state(arg) for arg in get_args(annotation))
    return False


def _outcome(result: Any) -> Outcome:  # noqa: ANN401
    failed = isinstance(result, ToolMessage) and result.status == "error"
    return "failed" if failed else "completed"
