"""One approval releases the tool at most once, whichever checkpoint is resumed."""

import multiprocessing
import sqlite3
import threading

import pytest
from conftest import CFG, Bank, answer, bare, pending, start
from langchain.agents.middleware import AgentMiddleware, ToolRetryMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt

from langchain_approval_binding import (
    ApprovalBindingError,
    ApprovalBindingMiddleware,
    Claim,
    InMemoryApprovalLedger,
    SQLiteApprovalLedger,
    approve,
    reject,
)

GATE = {"transfer": True}


@pytest.fixture(params=["memory", "sqlite"])
def ledger(request, tmp_path):
    if request.param == "memory":
        return InMemoryApprovalLedger()
    return SQLiteApprovalLedger(tmp_path / "ledger.db")


@pytest.fixture(params=["memory", "sqlite"])
def saver(request):
    if request.param == "memory":
        yield None
    else:
        con = sqlite3.connect(":memory:", check_same_thread=False)
        yield SqliteSaver(con)
        con.close()


def claim(approval_id="a1", digest="d"):
    return Claim(approval_id, "t1", "c1", "transfer", digest, "sha256", "v1")


@pytest.mark.parametrize("resume", ["by_id", "bare"])
def test_replaying_an_approval_does_not_run_the_tool_again(bank, ledger, saver, resume):
    agent = bank.agent(ApprovalBindingMiddleware(GATE, ledger=ledger), checkpointer=saver)
    [request] = start(agent)
    paused = agent.get_state(CFG).config
    decision = approve(request.value)
    answer(agent, request, decision)
    if resume == "by_id":
        result = answer(agent, request, decision, paused)
    else:
        result = bare(agent, decision, paused)
    [again] = pending(result)
    assert bank.ran == [(20, "vendor")]
    assert again.value["refused"] == "approval_consumed"


def test_a_fresh_approval_after_a_rewind_does_run(bank, ledger, saver):
    agent = bank.agent(ApprovalBindingMiddleware(GATE, ledger=ledger), checkpointer=saver)
    [request] = start(agent)
    paused = agent.get_state(CFG).config
    answer(agent, request, approve(request.value))
    result = bare(agent, approve(request.value), paused)
    if waiting := pending(result):
        answer(agent, waiting[0], approve(waiting[0].value))
    assert bank.ran == [(20, "vendor")] * 2


def test_rejecting_after_a_rewind_does_not_reuse_the_old_approval(bank, ledger, saver):
    """langgraph#10154: LangGraph can hand the node the old answer instead of the new one."""
    agent = bank.agent(ApprovalBindingMiddleware(GATE, ledger=ledger), checkpointer=saver)
    [request] = start(agent)
    paused = agent.get_state(CFG).config
    answer(agent, request, approve(request.value))
    bare(agent, reject(request.value), paused)
    assert bank.ran == [(20, "vendor")]


def test_approval_id_is_required(bank, ledger):
    agent = bank.agent(ApprovalBindingMiddleware(GATE, ledger=ledger))
    [request] = start(agent)
    decision = approve(request.value)
    del decision["approval_id"]
    [again] = pending(answer(agent, request, decision))
    assert again.value["refused"] == "invalid_decision"
    assert bank.ran == []


def test_failed_tool_needs_a_new_approval(bank, ledger):
    bank.fail = True
    agent = bank.agent(ApprovalBindingMiddleware(GATE, ledger=ledger))
    [request] = start(agent)
    with pytest.raises(RuntimeError, match="bank is down"):
        answer(agent, request, approve(request.value, approval_id="a1"))
    assert ledger.get("a1").status == "failed"
    # Picking the run up again must not repeat the payment on the same approval.
    [again] = pending(agent.invoke(None, CFG))
    assert again.value["refused"] == "approval_consumed"
    assert len(bank.ran) == 1


@pytest.mark.parametrize("retry_last", [True, False])
def test_automatic_retries_do_not_reuse_an_approval(bank, ledger, retry_last):
    bank.fail = True
    retry = ToolRetryMiddleware(max_retries=3, initial_delay=0, on_failure="continue")
    gate = ApprovalBindingMiddleware(GATE, ledger=ledger)
    agent = bank.agent(*([gate, retry] if retry_last else [retry, gate]))
    [request] = start(agent)
    [again] = pending(answer(agent, request, approve(request.value)))
    assert len(bank.ran) == 1
    assert "refused" not in again.value or again.value["refused"] == "approval_consumed"


def test_refusal_swallowed_by_other_middleware_still_counts(bank, ledger):
    class Swallow(AgentMiddleware):
        def wrap_tool_call(self, request, handler):
            handler(request)
            try:
                return handler(request)
            except Exception:
                return None

    agent = bank.agent(ApprovalBindingMiddleware(GATE, ledger=ledger), Swallow())
    [request] = start(agent)
    [again] = pending(answer(agent, request, approve(request.value)))
    assert again.value["refused"] == "approval_consumed"
    assert bank.ran == [(20, "vendor")]


def test_tool_that_interrupts_itself_fails_loudly(bank, ledger):
    @tool
    def transfer(amount: int, recipient: str) -> str:
        """Transfer money."""
        return interrupt("really?")

    agent = bank.agent(ApprovalBindingMiddleware(GATE, ledger=ledger), tools=[transfer])
    [request] = start(agent)
    with pytest.raises(ApprovalBindingError, match="interrupt"):
        answer(agent, request, approve(request.value))


def test_ledger_down_means_nothing_runs(bank):
    class Down(InMemoryApprovalLedger):
        def claim(self, claim):
            raise ConnectionError("ledger unreachable")

    agent = bank.agent(ApprovalBindingMiddleware(GATE, ledger=Down()))
    [request] = start(agent)
    with pytest.raises(ConnectionError):
        answer(agent, request, approve(request.value))
    assert bank.ran == []


def test_result_survives_failing_to_record_the_outcome(bank):
    class Flaky(InMemoryApprovalLedger):
        def finish(self, approval_id, outcome):
            raise ConnectionError

    ledger = Flaky()
    agent = bank.agent(ApprovalBindingMiddleware(GATE, ledger=ledger))
    [request] = start(agent)
    result = answer(agent, request, approve(request.value, approval_id="a1"))
    assert result["messages"][-1].content == "done"
    assert ledger.get("a1").status == "claimed"


def test_threads_race_for_one_approval(ledger):
    barrier, results = threading.Barrier(16), []

    def race():
        barrier.wait()
        results.append(ledger.claim(claim()))

    threads = [threading.Thread(target=race) for _ in range(16)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(results) == ["claimed"] + ["consumed"] * 15


def _claim_in_process(path):
    return SQLiteApprovalLedger(path).claim(claim())


def test_processes_race_for_one_approval(tmp_path):
    path = str(tmp_path / "ledger.db")
    with multiprocessing.get_context("spawn").Pool(4) as pool:
        results = pool.map(_claim_in_process, [path] * 20)
    assert results.count("claimed") == 1


def test_concurrent_resumes_run_the_tool_once(ledger):
    bank = Bank()
    agent = bank.agent(ApprovalBindingMiddleware(GATE, ledger=ledger))
    [request] = start(agent)
    paused = agent.get_state(CFG).config
    decision = approve(request.value)
    barrier = threading.Barrier(8)

    def resume():
        barrier.wait()
        answer(agent, request, decision, paused)

    threads = [threading.Thread(target=resume) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert bank.ran == [(20, "vendor")]


def test_ledger_tells_reuse_from_mismatch(ledger):
    assert ledger.claim(claim()) == "claimed"
    assert ledger.claim(claim()) == "consumed"
    assert ledger.claim(claim(digest="other")) == "mismatch"


def test_unknown_is_derived_and_states_its_basis(tmp_path):
    now = [100.0]
    for ledger in (
        InMemoryApprovalLedger(clock=lambda: now[0]),
        SQLiteApprovalLedger(tmp_path / "ledger.db", clock=lambda: now[0]),
    ):
        now[0] = 100.0
        ledger.claim(claim())
        now[0] = 129.0
        assert ledger.get("a1", unknown_after=30).status == "claimed"
        now[0] = 130.0
        entry = ledger.get("a1", unknown_after=30)
        assert (entry.status, entry.claimed_at, entry.checked_at, entry.unknown_after) == (
            "unknown",
            100.0,
            130.0,
            30,
        )
        assert ledger.claim(claim()) == "consumed"
        ledger.finish("a1", "completed")
        assert ledger.get("a1", unknown_after=30).status == "completed"
        ledger.finish("a1", "failed")
        assert ledger.get("a1").status == "completed"
        assert ledger.get("nope") is None
