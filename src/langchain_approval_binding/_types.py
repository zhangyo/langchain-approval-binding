"""What reviewers receive and send back, and helpers to build the answer."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, NotRequired

from langgraph.prebuilt.tool_node import ToolRuntime
from typing_extensions import TypedDict

from langchain_approval_binding._digest import CANON, DIGEST_ALG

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
    """What an ``approval_verifier`` gets to decide on.

    To authenticate an approval, check a signature or your own record that covers
    ``approval_id``, ``approver``, ``thread_id``, ``tool_call_id``, ``digest``,
    ``digest_alg`` and ``canon`` together. Leave out ``approval_id`` and whoever resumes
    the thread can make up a new one, which gets around single use.

    The digest doesn't cover state, store or runtime values the tool reads. If they
    decide what it does, check them here through ``runtime``.
    """

    tool_name: str
    args: dict[str, Any]
    """The arguments that will run, after any reviewer edit."""
    digest: str
    """Digest of ``tool_name`` and ``args``. After an edit, not the one in the binding."""
    thread_id: str
    tool_call_id: str
    approval_id: str | None
    approver: str | None
    """As claimed in the answer. Nothing has checked it yet: that's the verifier's job."""
    decision: Mapping[str, Any]
    """The answer as received, including any fields you added, such as a signature."""
    runtime: ToolRuntime = field(repr=False)
    digest_alg: str = DIGEST_ALG
    canon: str = CANON


@dataclass(frozen=True)
class ApprovalEvent:
    """Passed to ``on_event``. A resumed run repeats events for its earlier answers.

    - ``dispatched``: about to start the tool. Doesn't say that it succeeded.
    - ``dispatch_mismatch``: the call was changed after approval, so it was stopped.
    - ``not_dispatched``: approved, but the call finished without reaching the final check.
      Middleware listed later answered it, or ran another tool in its place.
    - ``approval_denied`` and ``answered``: the reviewer rejected, or answered instead.
    - The rest are refused answers. The call goes back for review.
    """

    outcome: Literal[
        "dispatched",
        "dispatch_mismatch",
        "not_dispatched",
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
    reviewed_digest: str
    """The call put to the reviewer, as it stands now."""
    presented_digest: str | None = None
    """The digest in the reviewer's answer."""
    approved_digest: str | None = None
    """The call the answer authorises: after an edit, the edited one. ``None`` if the
    answer didn't approve anything or wasn't accepted as genuine."""
    dispatched_digest: str | None = None
    """The call as checked just before the tool starts. Equal to ``approved_digest`` when
    ``dispatched``. For ``dispatch_mismatch``, the call that was stopped, or ``None`` if
    it has no digest."""
    digest_alg: str = DIGEST_ALG
    canon: str = CANON
    approval_id: str | None = None
    approver: str | None = None
    detail: str = ""

    @property
    def digest(self) -> str:
        """Earlier name of ``reviewed_digest``. After an edit, this is not what ran."""
        return self.reviewed_digest


def _decision(
    kind: DecisionType,
    request: ApprovalRequest,
    approver: str | None,
    approval_id: str | None,
) -> Decision:
    if approval_id == "":
        # Making one up here would turn a lost ID into a new approval on every retry.
        msg = "`approval_id` is empty. Pass the stored ID, or None to create one."
        raise ValueError(msg)
    decision = Decision(
        type=kind,
        binding=request["binding"],
        approval_id=uuid.uuid4().hex if approval_id is None else approval_id,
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
