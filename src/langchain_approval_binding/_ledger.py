"""Record of used approvals, kept outside LangGraph checkpoints."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Protocol

ClaimResult = Literal["claimed", "consumed", "mismatch"]
"""``consumed``: already used. ``mismatch``: already used, for a different call.

Neither runs the tool. A different call is one that differs in any `Claim` field except
``approver``, which is only what the answer said and doesn't change what the call does.
"""

Outcome = Literal["completed", "failed"]
Status = Literal["claimed", "completed", "failed", "unknown"]
"""``claimed`` means spent, not started: the process may have died in between.

``dispatched`` is an audit event, not a status. The claim is the last thing before the
tool starts, and a new approval is needed either way, so storing it would add a write
that changes nothing about recovery.
"""


@dataclass(frozen=True)
class Claim:
    """What one approval was spent on."""

    approval_id: str
    thread_id: str
    tool_call_id: str
    tool_name: str
    digest: str
    digest_alg: str
    canon: str
    approver: str | None = None


@dataclass(frozen=True)
class LedgerEntry:
    """A claim and what is known about its outcome."""

    claim: Claim
    status: Status
    claimed_at: float
    finished_at: float | None = None
    checked_at: float | None = None
    unknown_after: float | None = None


class ApprovalLedger(Protocol):
    """Where used approvals are recorded.

    ``claim`` must be atomic across every process that can resume the same threads:
    of any number of concurrent calls with one ``approval_id``, exactly one may return
    ``"claimed"``. Back it with a unique constraint or a transaction. A plain get
    followed by a put is not enough.
    """

    def claim(self, claim: Claim) -> ClaimResult:
        """Spend the approval, or say that it's already spent."""
        ...

    def finish(self, approval_id: str, outcome: Outcome) -> None:
        """Record how the tool call ended. Never makes the approval usable again."""
        ...


def _against(existing: Claim, new: Claim) -> ClaimResult:
    same_call = replace(existing, approver=None) == replace(new, approver=None)
    return "consumed" if same_call else "mismatch"


def _with_unknown(entry: LedgerEntry, now: float, unknown_after: float | None) -> LedgerEntry:
    """A crashed process can't report its own crash, so ``unknown`` is derived on read."""
    overdue = unknown_after is not None and now - entry.claimed_at >= unknown_after
    if entry.status == "claimed" and overdue:
        return replace(entry, status="unknown", checked_at=now, unknown_after=unknown_after)
    return entry


class InMemoryApprovalLedger:
    """Ledger for tests and single-process demos. Forgets everything on restart."""

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: dict[str, LedgerEntry] = {}

    def claim(self, claim: Claim) -> ClaimResult:
        with self._lock:
            if existing := self._entries.get(claim.approval_id):
                return _against(existing.claim, claim)
            self._entries[claim.approval_id] = LedgerEntry(claim, "claimed", self._clock())
            return "claimed"

    def finish(self, approval_id: str, outcome: Outcome) -> None:
        with self._lock:
            entry = self._entries.get(approval_id)
            if entry is not None and entry.status == "claimed":
                self._entries[approval_id] = replace(
                    entry, status=outcome, finished_at=self._clock()
                )

    def get(self, approval_id: str, *, unknown_after: float | None = None) -> LedgerEntry | None:
        """Look up an approval. See `SQLiteApprovalLedger.get`."""
        with self._lock:
            entry = self._entries.get(approval_id)
        return _with_unknown(entry, self._clock(), unknown_after) if entry else None


_COLUMNS = (
    "approval_id, thread_id, tool_call_id, tool_name, digest, digest_alg, canon, approver, "
    "status, claimed_at, finished_at"
)


class SQLiteApprovalLedger:
    """Durable ledger in a SQLite file, for processes that share one machine.

    Keep the file out of reach of anything that can write to the agent's threads.
    """

    def __init__(self, path: str | Path, *, clock: Callable[[], float] = time.time) -> None:
        self._path = str(path)
        if self._path == ":memory:":
            msg = "SQLiteApprovalLedger needs a file. Use InMemoryApprovalLedger for tests."
            raise ValueError(msg)
        self._clock = clock
        with closing(self._connect()) as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS approval_claims (
                    approval_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    tool_call_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    digest TEXT NOT NULL,
                    digest_alg TEXT NOT NULL,
                    canon TEXT NOT NULL,
                    approver TEXT,
                    status TEXT NOT NULL,
                    claimed_at REAL NOT NULL,
                    finished_at REAL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        # Autocommit: each statement below is its own transaction.
        return sqlite3.connect(self._path, timeout=20, isolation_level=None)

    def claim(self, claim: Claim) -> ClaimResult:
        with closing(self._connect()) as con:
            # The primary key decides the race: one INSERT wins, the rest do nothing.
            inserted = con.execute(
                f"INSERT INTO approval_claims ({_COLUMNS}) "  # noqa: S608
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'claimed', ?, NULL) "
                "ON CONFLICT (approval_id) DO NOTHING",
                (
                    claim.approval_id,
                    claim.thread_id,
                    claim.tool_call_id,
                    claim.tool_name,
                    claim.digest,
                    claim.digest_alg,
                    claim.canon,
                    claim.approver,
                    self._clock(),
                ),
            ).rowcount
        if inserted == 1:
            return "claimed"
        existing = self.get(claim.approval_id)
        # Entries are never deleted here; if someone else deleted it, still refuse.
        return _against(existing.claim, claim) if existing else "consumed"

    def finish(self, approval_id: str, outcome: Outcome) -> None:
        with closing(self._connect()) as con:
            con.execute(
                "UPDATE approval_claims SET status = ?, finished_at = ? "
                "WHERE approval_id = ? AND status = 'claimed'",
                (outcome, self._clock(), approval_id),
            )

    def get(self, approval_id: str, *, unknown_after: float | None = None) -> LedgerEntry | None:
        """Look up an approval.

        Args:
            approval_id: The approval to look up.
            unknown_after: Seconds after which a claim with no recorded outcome is
                reported as ``unknown``. The entry then says when it was checked and
                which timeout was used. The approval stays spent.
        """
        with closing(self._connect()) as con:
            row = con.execute(
                f"SELECT {_COLUMNS} FROM approval_claims WHERE approval_id = ?",  # noqa: S608
                (approval_id,),
            ).fetchone()
        if row is None:
            return None
        entry = LedgerEntry(Claim(*row[:8]), *row[8:])
        return _with_unknown(entry, self._clock(), unknown_after)
