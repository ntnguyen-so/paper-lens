# Copilot CLI inference

Paper Lens invokes the authenticated GitHub Copilot CLI through its Python SDK
via an isolated `paper_lens.inference` package (`copilot.py`, `contracts.py`,
`factory.py`, and `_lifecycle.py`). The package exports the Copilot provider,
the shared `provider_from_settings()` factory (selecting either Copilot CLI or
an OpenAI-compatible HTTP endpoint), and shared typed contracts, with no Azure
dependencies or tool hooks.

The transport enforces strict JSON parsing, structured call receipts,
authentication error preservation, and caller-authoritative cancellation when
cleanup fails. Explicit JSON-root and runtime guards support full-package
static type checking. Shutdown follows SDK 1.0.35's exception-based,
`None`-returning API. Completed sessions explicitly disconnect before deletion
to release runtime handlers before removing saved state. Failed cleanup remains
terminal and retains known usage. Focused regression tests cover cancellation,
failure, and missing-runtime paths.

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
support differs: a full review schema exposed a Haiku rejection of `maxItems`.
The wire schema therefore uses the common structural subset, while the full
authored schema (including length and numeric bounds) stays in the instructions
and local validation. Native schema requests improve formatting, not factual
correctness, and do not establish provider-level token constraints.

The lazy application wrapper retires a failed runtime before another request
can start one. If the owned runtime cannot be closed, subsequent requests stay
blocked until cleanup succeeds or the application is restarted. Answer failures
retain earlier query-rewrite receipts as well as the failed call's accounting.

## Compatible runtime

The system CLI reported protocol 4 while SDK 1.0.34 and 1.0.35 supported
protocol 3. No global CLI downgrade or configuration change is required.

`tools\setup-copilot.ps1` installs official CLI 1.0.112 into the ignored
`runtime\tools\cli-1.0.112` folder. Its ZIP is checked against the GitHub release
SHA-256 before extraction:

```text
159a5e610c7b64c4b68b97a812fd7913182f372cb84ce688d81167d5277896d9
```

The app selects `PAPER_LENS_COPILOT` when supplied, then this project-local
runtime if present, and otherwise the native CLI on `PATH`. An incompatible or
unauthenticated runtime produces an explicit error. The application never
silently changes protocols or downloads executables during a request.

## Usage and cost

Receipts retain exposed input/output/cache/reasoning tokens, observed model,
Copilot usage accounting, call duration and cleanup status. Copilot credits or
premium-request units are not USD. `usd_cost` remains unknown unless an actual
billing conversion is available. The project makes no Azure calls.

The workstation deployment uses the operator's authenticated Copilot session on
loopback. The separate [service configuration](06_OPERATIONS.md) requires an
owned HTTPS provider and service credentials so personal workstation logins stay
local.
