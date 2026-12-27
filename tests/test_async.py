"""The async path makes the same promises."""

import asyncio

from conftest import CFG, A
from langgraph.types import Command

from langchain_approval_binding import (
    ApprovalBindingMiddleware,
    InMemoryApprovalLedger,
    approve,
)


async def begin(agent):
    result = await agent.ainvoke({"messages": [("user", "pay")]}, CFG)
    [request] = result["__interrupt__"]
    return request, (await agent.aget_state(CFG)).config


async def test_replay_and_mismatch(bank):
    gate = ApprovalBindingMiddleware(
        {"transfer": True},
        ledger=InMemoryApprovalLedger(),
        approval_verifier=lambda ctx: ctx.args == A,
    )
    agent = bank.agent(gate)
    request, paused = await begin(agent)
    decision = approve(request.value)
    bad = {**decision, "binding": {**decision["binding"], "digest": "0" * 64}}
    result = await agent.ainvoke(Command(resume={request.id: bad}), CFG)
    [again] = result["__interrupt__"]
    assert again.value["refused"] == "approval_mismatch"
    assert bank.ran == []

    await agent.ainvoke(Command(resume={again.id: decision}), CFG)
    assert bank.ran == [(20, "vendor")]
    result = await agent.ainvoke(Command(resume=decision), paused)
    assert bank.ran == [(20, "vendor")]
    assert result["__interrupt__"]


async def test_concurrent_resumes(bank):
    agent = bank.agent(
        ApprovalBindingMiddleware({"transfer": True}, ledger=InMemoryApprovalLedger())
    )
    request, paused = await begin(agent)
    resume = Command(resume={request.id: approve(request.value)})
    await asyncio.gather(*(agent.ainvoke(resume, paused) for _ in range(8)))
    assert bank.ran == [(20, "vendor")]
