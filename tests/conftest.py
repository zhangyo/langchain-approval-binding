from typing import Any

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

CFG = {"configurable": {"thread_id": "t1"}}
A = {"amount": 20, "recipient": "vendor"}
B = {"amount": 2000, "recipient": "someone_else"}


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(args, id="c1", name="transfer"):
    return {"id": id, "name": name, "args": args, "type": "tool_call"}


class Bank:
    """An agent with one payment tool, and a list of the payments that really ran."""

    def __init__(self):
        self.ran: list[tuple[Any, str]] = []
        self.fail = False

        @tool
        def transfer(amount: int, recipient: str) -> str:
            """Transfer money."""
            self.ran.append((amount, recipient))
            if self.fail:
                raise RuntimeError("bank is down")
            return "sent"

        self.tool = transfer

    def agent(self, *middleware, calls=None, checkpointer=None, tools=None, turns=1, **kwargs):
        turns = [AIMessage("", tool_calls=calls or [call(dict(A))])] * turns
        model = ScriptedModel(messages=iter(turns + [AIMessage("done")] * 10))
        return create_agent(
            model,
            tools=tools or [self.tool],
            middleware=list(middleware),
            checkpointer=checkpointer or InMemorySaver(),
            **kwargs,
        )


@pytest.fixture
def bank():
    return Bank()


def start(agent, cfg=CFG):
    return pending(agent.invoke({"messages": [("user", "pay")]}, cfg))


def pending(result):
    return list(result.get("__interrupt__", []))


def answer(agent, interrupt, decision, cfg=CFG):
    """Resume by interrupt ID, as the README tells callers to."""
    return agent.invoke(Command(resume={interrupt.id: decision}), cfg)


def bare(agent, decision, cfg=CFG):
    """Resume without an interrupt ID: LangGraph gives it to whatever is waiting."""
    return agent.invoke(Command(resume=decision), cfg)


def swap_args(agent, args, cfg=CFG, as_node=None):
    """Another writer changes the pending call in thread state, keeping its ID."""
    ai = agent.get_state(cfg).values["messages"][-1]
    changed = ai.model_copy(update={"tool_calls": [call(args)]})
    agent.update_state(cfg, {"messages": [changed]}, as_node=as_node)
