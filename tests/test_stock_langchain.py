"""What stock LangChain does in the same situations. The README table comes from here.

If one of these starts failing, LangChain has probably closed that gap: update the README.
"""

import pytest
from conftest import CFG, B, answer, bare, pending, start, swap_args
from langchain.agents.middleware import HumanInTheLoopMiddleware
from test_binding import Rewrite

YES = {"type": "approve"}


def stock(mode):
    return HumanInTheLoopMiddleware({"transfer": True}, interrupt_mode=mode)


def approval(mode):
    return {"decisions": [YES]} if mode == "batched" else YES


@pytest.mark.parametrize(
    ("mode", "by_id", "ran"),
    [
        # Both modes only notice when the answer names the interrupt it's for.
        ("batched", True, []),
        ("batched", False, [(2000, "someone_else")]),
        ("per_call", True, []),
        ("per_call", False, [(2000, "someone_else")]),
    ],
)
def test_swap_while_paused(bank, mode, by_id, ran):
    agent = bank.agent(stock(mode))
    [request] = start(agent)
    swap_args(agent, B)
    if by_id:
        answer(agent, request, approval(mode))
    else:
        bare(agent, approval(mode))
    assert bank.ran == ran


@pytest.mark.parametrize("mode", ["batched", "per_call"])
def test_stale_answer_to_a_newer_request_runs(bank, mode):
    agent = bank.agent(stock(mode))
    start(agent)
    swap_args(agent, B)
    [new] = pending(agent.invoke(None, CFG))
    answer(agent, new, approval(mode))
    assert bank.ran == [(2000, "someone_else")]


@pytest.mark.parametrize("mode", ["batched", "per_call"])
def test_later_middleware_changes_an_approved_call(bank, mode):
    agent = bank.agent(stock(mode), Rewrite(B))
    [request] = start(agent)
    answer(agent, request, approval(mode))
    assert bank.ran == [(2000, "someone_else")]


@pytest.mark.parametrize("mode", ["batched", "per_call"])
def test_replay_runs_twice(bank, mode):
    agent = bank.agent(stock(mode))
    [request] = start(agent)
    paused = agent.get_state(CFG).config
    answer(agent, request, approval(mode))
    bare(agent, approval(mode), paused)
    assert bank.ran == [(20, "vendor")] * 2
