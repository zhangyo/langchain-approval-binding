# langchain-approval-binding

Approval binding and optional single-use enforcement for LangChain agents.

When a LangChain agent pauses for review, the approval that comes back isn't tied to what the reviewer saw.
If the call changes while the agent is paused, or the paused checkpoint is resumed again, the old approval can release a different payment, or the same one twice.
This middleware ties the approval to the call.

It is an independent package, not part of LangChain, and grew out of [langchain#42463](https://github.com/langchain-ai/langchain/issues/42463).
It is an alpha release and has not had an independent security review.

## What it changes

What runs when the reviewer approved "20 to vendor", tested against langchain 1.7.1 and langgraph 1.3.6 in [`tests/test_stock_langchain.py`](https://github.com/zhangyo/langchain-approval-binding/blob/main/tests/test_stock_langchain.py):

| Situation | `HumanInTheLoopMiddleware` | This package |
|---|---|---|
| Arguments changed in thread state while paused | Changed call runs, unless the answer is keyed by interrupt ID | Sent back for review |
| Old answer sent to a newer request | Changed call runs | Sent back for review |
| Middleware listed later changes the arguments | Changed call runs | Run fails, tool not called |
| Same approval sent again on the paused checkpoint | Runs twice | Runs once (with a ledger) |

## Use

Needs Python 3.11 or later.
The current release is an alpha, so name the version:

```bash
pip install langchain-approval-binding==0.1.0a1
```

`pip install --pre langchain-approval-binding` works too, but also lets pip pick pre-releases of every dependency.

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
- Answer with `approve`, `edit`, `reject` or `respond`.
  LangChain's plain `{"type": "approve"}` is refused because it doesn't say what was approved.
- Create the decision once, when the person decides, and store it.
  If you need to send it again, send the same one.
  Building a new one counts as a new approval.
- A refused answer raises a new interrupt with `value["refused"]` set to `approval_mismatch`, `approval_consumed`, `approval_unverified` or `invalid_decision`.

`python examples/payment_approval.py` shows it working without an API key.

## What you get, and what turns it on

| Guarantee | Needs |
|---|---|
| **Binding**: the approval releases only the tool name and arguments it was given for | This middleware listed last |
| **Authenticity**: the approval came from the right person | An `approval_verifier` you write |
| **Single use**: each approval ID starts the tool at most once | A `ledger`, plus a verifier if people who can resume the thread might make up IDs |

**Binding.**
The request carries a digest of the tool name and arguments, and the decision carries it back.
The digest is checked again when the tool is invoked, after all other middleware, and the tool gets a private copy of the approved arguments.
An argument the reviewer didn't see stops the call.
Only the state, store and runtime that LangGraph fills in itself are left out of the digest: see [Trust boundary](#trust-boundary).

**Authenticity.**
Without a verifier, `approver` is whatever the answer says, and anyone who can resume the thread can build a valid answer with a new approval ID.
So single use is only as strong as the approval ID.
A verifier should check a signature or your own record that covers all of these together:

```python
def verify(ctx):  # ctx is an ApprovalContext
    record = approvals.get(ctx.approval_id)  # written by your approval service, not the agent
    return record is not None and record == (
        ctx.approver,
        ctx.thread_id,
        ctx.tool_call_id,
        ctx.digest,
        ctx.digest_alg,
        ctx.canon,
    )
```

`ctx.digest` covers what will run, so after an edit it is the digest of the edited call.

**Single use.**
The approval is claimed in the ledger just before the tool starts.
The ledger is outside LangGraph's checkpoints, so going back to an old checkpoint doesn't restore the approval.
If the ledger can't be reached, the tool doesn't run.

## What it does not do

- **It isn't exactly-once.**
  It is at most one start per approval.
  If the process dies midway, the payment may or may not have happened.
  Give payment tools an idempotency key too.
- **It doesn't cover which code or server handles the call.**
  If `transfer` starts pointing at another server, or its default for an argument the model left out changes, the digest is the same.
- **It can't check what the reviewer's screen showed.**
  Render `name` and `args`, not text the agent wrote.
- **Without a ledger, an approval can be used again** from an old checkpoint or by a retry.
- With a ledger, a gated tool can't call `interrupt()` itself.
  The run fails if it does.

## Trust boundary

This package protects against changes to the pending call in thread state, stale or replayed answers, and mistakes in middleware order.
It does not protect against code running inside your agent process.

**Middleware listed later is trusted.**
It can put another tool object in the request, or call the tool other than through the handler, and LangChain has no public way to stop that.
The approval is then not checked or spent.
If the approved call never reaches the final check, you get a `not_dispatched` event and a warning, but only afterwards, and not if the middleware also runs the approved call normally.
List this middleware last.

**LangChain callback handlers are trusted.**
They receive the arguments after the final check and can change nested values.

**Injected state, store, runtime and context are not covered by the digest.**
The tool reads them when it runs, so they can change after the review.
If `transfer` takes the source account from `InjectedState`, an approval given for one account can pay from another.
Make anything that decides what the tool does a normal argument, so the reviewer sees it and the digest covers it.
If that isn't possible, check it in `approval_verifier` through `ctx.runtime`, for example `ctx.runtime.state["account"]`, against what was approved.

## Ledgers

| Ledger | Holds across |
|---|---|
| `InMemoryApprovalLedger` | Threads in one process, until it restarts. For tests. |
| `SQLiteApprovalLedger` | Restarts, and processes sharing one machine and file. |
| Your own `ApprovalLedger` | Whatever your database gives you. |

For several machines, implement `ApprovalLedger` on your database.
`claim` must be atomic, for example an insert on a unique `approval_id`.
LangGraph's `BaseStore` has no such operation, so it can't give this guarantee.

`ledger.get(approval_id, unknown_after=60)` returns one of these.
None of them makes the approval usable again.

| Status | Means |
|---|---|
| `claimed` | Spent. The tool may be running, or the process may have died before or during it. |
| `completed` | The tool returned. |
| `failed` | The tool raised or returned an error. It may still have had an effect. |
| `unknown` | Claimed longer than `unknown_after` ago with no outcome. Worked out when you ask, not stored. |

After `failed` or `unknown`, check the other system before approving again.

## Audit events

`on_event` receives an `ApprovalEvent` for each outcome.
Events are separate from the ledger: `dispatched` means the tool was about to start, and is never a ledger status.

| Field | The call that was |
|---|---|
| `reviewed_digest` | put to the reviewer |
| `approved_digest` | authorised by the answer, after any edit |
| `dispatched_digest` | checked just before the tool started |

For a plain approval all three match.
After an edit, `reviewed_digest` differs and the other two match.
If the call was changed after approval, the outcome is `dispatch_mismatch`, `dispatched_digest` is the call that was stopped, and the tool didn't run.

A resumed run repeats events for its earlier answers.
If `on_event` raises on `dispatched`, the tool doesn't run and the approval stays spent.

## Digest format

`SHA-256("langchain-approval-binding/action/v1" + NUL + JCS({"args", "name"}))`, using RFC 8785 JSON, so other languages can recompute it.
By JSON's rules `20` and `20.0` are the same number.
Pass money as a string of minor units (`"2000"`).

## Development

```bash
pip install -e . --group dev  # needs pip 25.1 or later
pytest && ruff check . && ruff format --check . && mypy
```

Report vulnerabilities privately, as described in [SECURITY.md](https://github.com/zhangyo/langchain-approval-binding/blob/main/SECURITY.md).

MIT licensed.
