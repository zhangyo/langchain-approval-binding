# Security policy

## Reporting a vulnerability

Please don't open a public issue.
Report it privately through GitHub: [Report a vulnerability](https://github.com/zhangyo/langchain-approval-binding/security/advisories/new).

Include the package, LangChain and LangGraph versions, and the smallest example that shows the problem.

## Supported versions

Only the latest release gets fixes.
This is an alpha and has not had an independent security review.

## Scope

In scope: a tool call running when the approval doesn't cover its name and arguments, one approval starting a tool twice when a ledger is used, or an audit event that misreports what ran.

The README's [Trust boundary](https://github.com/zhangyo/langchain-approval-binding#trust-boundary) lists what the package doesn't protect against, such as middleware listed after it.
Ways around those limits aren't vulnerabilities, but ideas for closing them are welcome as normal issues.
