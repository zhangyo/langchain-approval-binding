# langchain-approval-binding

Runs only the exact tool call a human approved, at most once per approval.

When a LangChain agent pauses for review, the approval that comes back isn't tied to what
the reviewer saw. If the call changes while the agent is paused, or the paused checkpoint
is resumed again, the old approval can release a different payment, or the same one twice.

This middleware ties the two together. It is an independent package, not part of LangChain,
and grew out of [langchain#42463](https://github.com/langchain-ai/langchain/issues/42463).
It is an early release and has not had an independent security review.

## What it changes

What runs when the reviewer approved "20 to vendor", tested against langchain 1.7.1 and
langgraph 1.3.6 in [`tests/test_stock_langchain.py`](tests/test_stock_langchain.py):

| Situation | `HumanInTheLoopMiddleware` | This package |
|---|---|---|
| Arguments changed in thread state while paused | Changed call runs, unless the answer is keyed by interrupt ID | Sent back for review |
| Old answer sent to a newer request | Changed call runs | Sent back for review |
| Middleware listed later changes the arguments | Changed call runs | Run fails, tool not called |
| Same approval sent again on the paused checkpoint | Runs twice | Runs once (with a ledger) |

## Use

Not on PyPI yet. Install from a checkout with `pip install .` (Python 3.11 or later).

```python
from langchain.agents import create_agent
from langchain_approval_binding import ApprovalBindingMiddleware, SQLiteApprovalLedger, approve
from langgraph.types import Command

agent = create_agent(
    model,
    tools=[transfer],
    middleware=[
        ApprovalBindingMiddleware(
            interrupt_on={"transfer": True},
            ledger=SQLiteApprovalLedger("approvals.db"),  # single-use approvals
        )
    ],
    checkpointer=checkpointer,
)

result = agent.invoke({"messages": [("user", "Pay the vendor")]}, config)
request = result["__interrupt__"][0]
# Show request.value["name"] and request.value["args"] to the reviewer, then:
decision = approve(request.value, approver="alice")
agent.invoke(Command(resume={request.id: decision}), config)
```

- Use it **instead of** `HumanInTheLoopMiddleware` for the same tools, and list it **last**.
- Answer with `approve`, `edit`, `reject` or `respond`. LangChain's plain
  `{"type": "approve"}` is refused because it doesn't say what was approved.
- Create the decision once, when the person decides, and store it. If you need to send it
  again, send the same one. Building a new one counts as a new approval.
- A refused answer raises a new interrupt with `value["refused"]` set to
  `approval_mismatch`, `approval_consumed`, `approval_unverified` or `invalid_decision`.

`python examples/payment_approval.py` shows it working without an API key.

## How it works

1. The request carries a digest of the tool name and arguments. The decision carries it back.
2. The digest is checked again when the tool is invoked, after all other middleware.
3. With a ledger, the approval is claimed just before the tool starts. The ledger is outside
   LangGraph's checkpoints, so going back to an old checkpoint doesn't restore the approval.

The digest is `SHA-256("langchain-approval-binding/action/v1" + NUL + JCS({"args", "name"}))`,
using RFC 8785 JSON, so other languages can recompute it. By JSON's rules `20` and `20.0` are
the same number. Pass money as a string of minor units (`"2000"`).

## What it does not do

- **It doesn't prove who approved.** `approver` is whatever the answer says, and anyone who can
  resume the thread can build a valid answer. Pass `approval_verifier` to check identity, a
  signature, or your own approval record, and to refuse self-approval.
- **It isn't exactly-once.** One approval starts the tool at most once. If the process dies
  midway, the payment may or may not have happened. Give payment tools an idempotency key too.
- **It can't check what the reviewer's screen showed.** Render `name` and `args`, not text the
  agent wrote.
- **It doesn't cover the tool's code or destination.** If `transfer` starts pointing at another
  server, the digest is the same.
- **Middleware listed later can still replace the tool object** with one of its own, which
  skips the check. List this one last.
- **Without a ledger, an approval can be used again** from an old checkpoint.
- With a ledger, a gated tool can't call `interrupt()` itself. The run fails if it does.

## Ledgers

`SQLiteApprovalLedger` works for processes sharing one machine; `InMemoryApprovalLedger` is for
tests. For several machines, implement `ApprovalLedger` on your database. `claim` must be
atomic, for example an insert on a unique `approval_id`. LangGraph's `BaseStore` has no such
operation, so it can't give this guarantee.

`ledger.get(approval_id, unknown_after=60)` reports `claimed`, `completed`, `failed`, or
`unknown` when a claim has had no outcome for that many seconds. `failed` means the tool raised
or returned an error, so check the other system before approving again. A spent approval is
never released.

## Development

```bash
pip install -e . --group dev
pytest && ruff check . && mypy
```

MIT licensed.
