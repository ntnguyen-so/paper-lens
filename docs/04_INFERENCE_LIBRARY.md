# Copilot CLI inference

Paper Lens uses the authenticated GitHub Copilot CLI through its Python SDK.
It reuses the owner's `llm_inference` transport from
`inspection-finding-triage`, local source revision
`52ecc2a9881c8376c3c194c311437116fe239b17`.

The copied modules are `copilot.py`, `contracts.py` and `_lifecycle.py`, under
`paper_lens.inference`. The Azure implementation and Azure dependencies were
left out. The package exports only the Copilot provider and shared contracts.

The original repository was read without modification. Runtime safeguards,
strict JSON validation and receipts are retained rather than reimplemented.
The local changes are namespace/import formatting, preserving authentication
errors and keeping caller cancellation authoritative when cleanup also fails.
Explicit JSON-root and runtime guards support full-package type checking. The
shutdown call follows SDK 1.0.35's exception-based, `None`-returning API.
Completed sessions explicitly disconnect before deletion, releasing runtime
handlers before removing saved state. Development exposed delete timeouts;
failed cleanup remains terminal and retains known usage. The subsequent
six-question smoke completed all 15 observed calls with acknowledged disconnect
and deletion. Those observations qualify the changed lifecycle without replacing
earlier failed runs.
Focused regression tests cover cancellation, failure and missing-runtime paths.

## Session boundary

Every request gets a fresh session with replacement system instructions, no
tools, no MCP connections, no repository instructions and no memory retrieval.
The adapter rejects unexpected tool activity, mismatched model identity and
multiple observed inference calls. It deletes the owned session after the call.

Paper Lens supplies the bounded question and retrieved source passages.
Evaluation answers and reference labels stay outside the application context.
Conversation history is used only for a separate, bounded search-query rewrite.

The Python SDK controls the CLI runtime; it does not turn Copilot into a raw
provider API. Internal HTTP retry details and backend cache behavior remain
uncontrolled. Local schema validation is distinct from native structured output.

The SDK also sends a structural response schema to the pinned runtime. Provider
support differs: a full review schema exposed an actual Haiku rejection of
`maxItems`. The wire schema now uses the common structural subset; the full
authored schema, including length and numeric bounds, stays in the instructions
and local validation. Native schema requests improve formatting, not factual
correctness, and do not establish provider-level token constraints.

The lazy application wrapper retires a failed runtime before another request
can start one. If the owned runtime cannot be closed, subsequent requests stay
blocked until cleanup succeeds or the application is restarted. Answer failures
retain earlier query-rewrite receipts as well as the failed call's accounting.

## Compatible runtime

The installed system CLI reported protocol 4 while SDK 1.0.34 and 1.0.35
supported protocol 3. Both actual startup failures were observed during setup.
No global CLI downgrade or configuration change was made.

`tools\setup-copilot.ps1` installs official CLI 1.0.112 into the ignored
`runtime\tools\cli-1.0.112` folder. Its ZIP is checked against the GitHub release
SHA-256 before extraction:

```text
159a5e610c7b64c4b68b97a812fd7913182f372cb84ce688d81167d5277896d9
```

SDK 1.0.35 with this runtime completed an actual tool-free smoke call:
requested and observed model `gpt-6.1-sol`, one observed inference call,
zero available tools, matching supplied messages and a deleted session.
The local receipt is `runtime\transport-smoke.json`.

The app selects `PAPER_LENS_COPILOT` when supplied, then this project-local
runtime if present, otherwise the native CLI on PATH. An incompatible or
unauthenticated runtime produces an explicit error. The application does not
silently change protocols or download executables during a request.

## Usage and cost

Receipts retain exposed input/output/cache/reasoning tokens, observed model,
Copilot usage accounting, call duration and cleanup status. Copilot credits or
premium-request units are not USD. `usd_cost` remains unknown unless an actual
billing conversion is available. The project makes no Azure calls.

The workstation deployment uses the owner's authenticated Copilot session on
loopback. The separate [service configuration](06_OPERATIONS.md) requires an
owned HTTPS provider and service credentials, keeping that personal login local.
