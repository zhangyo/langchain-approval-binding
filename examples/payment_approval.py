"""One approval, three attempts to use it. No API key needed: the model is scripted.

Run: python examples/payment_approval.py
"""

import tempfile
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_approval_binding import ApprovalBindingMiddleware, SQLiteApprovalLedger, approve

payments = []


@tool
def transfer(amount_minor: str, recipient: str) -> str:
    """Transfer money. The amount is in cents, as a string."""
    payments.append((amount_minor, recipient))
    return "sent"


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def payment(amount_minor, recipient):
    args = {"amount_minor": amount_minor, "recipient": recipient}
    return {"id": "c1", "name": "transfer", "args": args, "type": "tool_call"}


model = ScriptedModel(
    messages=iter([AIMessage("", tool_calls=[payment("2000", "vendor")])] + [AIMessage("done")] * 5)
)
with tempfile.TemporaryDirectory() as folder:
    agent = create_agent(
        model,
        tools=[transfer],
        middleware=[
            ApprovalBindingMiddleware(
                {"transfer": True},
                ledger=SQLiteApprovalLedger(Path(folder) / "approvals.db"),
                on_event=lambda e: print(f"   [audit] {e.outcome} {e.detail}"),
            )
        ],
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "t1"}}

    [request] = agent.invoke({"messages": [("user", "Pay the vendor")]}, config)["__interrupt__"]
    print("1. Reviewer sees", request.value["args"], "and approves it")
    decision = approve(request.value, approver="alice")

    print("2. Someone changes the pending call, then the approval arrives")
    paused = agent.get_state(config).config
    message = agent.get_state(config).values["messages"][-1]
    changed = message.model_copy(update={"tool_calls": [payment("200000", "someone_else")]})
    agent.update_state(config, {"messages": [changed]})
    agent.invoke(Command(resume=decision), config)
    print("   payments:", payments)

    print("3. The approval is used on the call it was given for")
    agent.invoke(Command(resume=decision), paused)
    print("   payments:", payments)

    print("4. The same approval is sent again")
    agent.invoke(Command(resume=decision), paused)
    print("   payments:", payments)
