# Go Rewrite — Tasks Plan (Milestones 1 & 2)

Source: `docs/rewrite-system-design.md`, `docs/rewrite-vision.md`.
Scope: milestones 1 (contract extraction) and 2 (first Go route: Chat ingress → Anthropic upstream).
Go baseline: **Go 1.24.6** (local toolchain at `~/sdk/go`; no network/toolchain install in repo).
Source location decision: **`go/`** directory in this repo, module `github.com/model-router/model-router-go`
(stdlib only: `net/http`, `encoding/json`; TOML parsed by a small built-in subset parser — no external deps).
No `map[string]any` IR: typed IR in `internal/protocol`.

## Ordered slices

1. **Scaffold** — `go/` module, `cmd/model-router` (serve, `--validate-config`, `--check-readiness`, `--help`),
   `GET /livez`, `GET /readyz`, stub route table. Acceptance: `go build ./...`, `go vet ./...` clean.
2. **Config subset** — TOML subset parser covering `config.example.toml` shape used by M1/M2:
   `[server]` (auth, limits, timeouts), `[retry]`, `[providers.*]` (dialect, base_url, credentials,
   headers, timeout, compatibility/lossy, count_tokens rejected on non-anthropic, session fields accepted
   but only enforced for the M2 path), `[[models]]` (name/provider/model/aliases). Unknown/unsupported
   keys → explicit startup error with migration hint, never silent ignore. Acceptance: example config
   validates; unsupported `litellm_kwargs` rejected with message.
3. **Typed IR + Chat→Anthropic request translation** — typed messages/content blocks, ordinary function
   tools (definitions, choice, call identity, history, results), generation controls in scope
   (temperature/top_p/max_tokens/stream/stream_options/stop...). Strict rejects unknown/unmappable fields
   with `translation_loss` 400; lossy drops/approximates with `x-model-router-loss` header contract
   (`field/reason/action`, no values). Acceptance: Go unit tests for text + tools + strict/lossy.
4. **Anthropic response translation (JSON + SSE)** — typed stream state machine; upstream JSON →
   Chat JSON; upstream SSE → Chat SSE; bounded buffers; truncated stream without success marker → failure;
   usage passthrough. Acceptance: unit tests incl. truncated stream, oversized frame rejection.
5. **Native scaffold** — Chat ingress → `openai-chat` upstream raw-body passthrough preserving unknown
   fields (byte-preserving except model-alias rewrite path); native response passthrough. Acceptance:
   unknown-field round-trip test.
6. **Transport + server hardening** — client auth (Bearer/x-api-key/api-key, `none`/`required`),
   upstream credential isolation (config key only, never client key; placeholder `model-router-no-auth`
   when empty), absolute upstream deadline covering attempts+backoff+stream, bounded bodies/frames,
   no redirects (`follow_redirects=false` equivalent), single-attempt default + configured status retries
   only before send/commit, `Retry-After` within deadline, capacity (`max_connections`/`max_generations`,
   no queue → 503), cleanup on every exit path, downstream commit error handling, ingress error envelopes.
   Acceptance: fake-upstream tests for auth isolation, deadline, 503 overload, redirect refusal.
7. **Conformance runner** — portable external runner (Python, stdlib only) that launches Python or Go
   backend + fake upstream, asserts upstream wire requests and client-visible output. Initial cases run
   against Python baseline (native Chat passthrough + translated Chat→Anthropic text/tools strict/lossy,
   JSON/SSE). Acceptance: runner passes vs Python; same cases pass vs Go.
8. **Docs** — `go/README.md`: commands, supported config subset, behavior changes vs Python, unsupported
   features (other dialect pairs, discovery/catalog/affinity/token-counting/full operational parity/search).
   No full-rewrite claims.

## Remaining milestones (later, not this task)

3. Protocol coverage (all native + 12 cross-dialect directions). 4. Operational parity. 5. Tool expansion.
6. Cutover. Other dialects, discovery/affinity/token counting/search are explicitly out of scope here.
