"""What reviewers receive and send back, and helpers to build the answer."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, NotRequired

from langgraph.prebuilt.tool_node import ToolRuntime
from typing_extensions import TypedDict

DecisionType = Literal["approve", "edit", "reject", "respond"]

RefusalReason = Literal[
    "approval_mismatch",
    "approval_consumed",
    "approval_unverified",
    "invalid_decision",
]
"""Why an answer didn't release the call. The call is sent back for review.

A reviewer saying no is not a refusal: that is the ``approval_denied`` event.
"""


class Binding(TypedDict):
    """Identifies the exact call a reviewer was shown."""

    tool_call_id: str
    digest: str
    digest_alg: str
    canon: str


class ApprovalRequest(TypedDict):
    """Interrupt value for one tool call.

    Same shape as LangChain's per-call ``tool_approval`` request, plus
    ``allowed_decisions``, ``binding`` and ``refused``.
    """

    type: Literal["tool_approval"]
    tool_call_id: str
    name: str
    args: dict[str, Any]
    description: str
    allowed_decisions: list[DecisionType]
    binding: Binding
    refused: NotRequired[RefusalReason]
    """Set when an earlier answer was refused and this is a request for a new one."""


class Decision(TypedDict):
    """A reviewer's answer. Build it with `approve`, `edit`, `reject` or `respond`."""

    type: DecisionType
    binding: Binding
    approval_id: str
    approver: NotRequired[str]
    edited_action: NotRequired[dict[str, Any]]
    message: NotRequired[str]


@dataclass(frozen=True)
class ApprovalContext:
    """What an ``approval_verifier`` gets to decide on."""

    tool_name: str
    args: dict[str, Any]
    """The arguments that will run, after any reviewer edit."""
    digest: str
    """Digest of ``tool_name`` and ``args``."""
    thread_id: str
    approval_id: str | None
    approver: str | None
    """As claimed in the answer. Nothing has checked it yet: that's the verifier's job."""
    decision: Mapping[str, Any]
    runtime: ToolRuntime = field(repr=False)


@dataclass(frozen=True)
class ApprovalEvent:
    """Passed to ``on_event``. A resumed run repeats events for its earlier answers."""

    outcome: Literal[
        "dispatched",
        "approval_denied",
        "answered",
        "approval_mismatch",
        "approval_consumed",
        "approval_unverified",
        "invalid_decision",
    ]
    tool_name: str
    tool_call_id: str
    thread_id: str
    digest: str
    """Digest of the call as it stands now."""
    presented_digest: str | None = None
    """Digest in the reviewer's answer."""
    approval_id: str | None = None
    approver: str | None = None
    detail: str = ""


def _decision(
    kind: DecisionType,
    request: ApprovalRequest,
    approver: str | None,
    approval_id: str | None,
) -> Decision:
    decision = Decision(
        type=kind,
        binding=request["binding"],
        approval_id=approval_id or uuid.uuid4().hex,
    )
    if approver is not None:
        decision["approver"] = approver
    return decision


def approve(
    request: ApprovalRequest, *, approver: str | None = None, approval_id: str | None = None
) -> Decision:
    """Approve exactly the call in ``request``.

    Create the decision once, when the person decides, and store it. If the resume has
    to be sent again, send the same decision: a new one counts as a new approval.
    """
    return _decision("approve", request, approver, approval_id)


def edit(
    request: ApprovalRequest,
    args: dict[str, Any],
    *,
    approver: str | None = None,
    approval_id: str | None = None,
) -> Decision:
    """Approve the call with different arguments. The approval covers only ``args``."""
    decision = _decision("edit", request, approver, approval_id)
    decision["edited_action"] = {"name": request["name"], "args": args}
    return decision


def reject(
    request: ApprovalRequest,
    message: str | None = None,
    *,
    approver: str | None = None,
    approval_id: str | None = None,
) -> Decision:
    """Refuse the call. The tool doesn't run and the model is told why."""
    decision = _decision("reject", request, approver, approval_id)
    if message is not None:
        decision["message"] = message
    return decision


def respond(
    request: ApprovalRequest,
    message: str,
    *,
    approver: str | None = None,
    approval_id: str | None = None,
) -> Decision:
    """Answer in place of the tool. The tool doesn't run."""
    decision = _decision("respond", request, approver, approval_id)
    decision["message"] = message
    return decision
