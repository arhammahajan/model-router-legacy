# model-router-go (milestones 1–2, partial)

A separate Go executable alongside the pinned Python router. It implements
**one route shape**: OpenAI Chat ingress (`POST /v1/chat/completions`) to an
**Anthropic** upstream, plus a native Chat→Chat passthrough scaffold. This is a
development milestone, not a rewrite claim and not a full milestones-1–2
cutover: other dialect pairs, discovery, affinity, token counting and full
operational parity are later milestones, and several contracts below remain
partial (see “Limits remaining” and “Not implemented”).

Toolchain baseline: **Go 1.24** (`go build ./...`). One TOML dependency:
`github.com/pelletier/go-toml/v2 v2.2.4` for config parsing; everything else
is stdlib (`net/http`, `encoding/json`). Source lives in `go/` so the
existing Python entry points are untouched during migration.

## Run

```bash
cd go
go build -o model-router-go ./cmd/model-router
./model-router-go --config ../router-dev.toml   # serve (default command)
./model-router-go --validate-config --config ../router-dev.toml
./model-router-go --check-readiness --config ../router-dev.toml
./model-router-go --version
```

Flags `--host`/`--port` override `server.host`/`server.port` (used by the
conformance runner for ephemeral ports). Shutdown: SIGINT/SIGTERM stops new
work, allows a bounded drain (10s), then force-closes remaining connections
and idle upstream pools before exit. Exit codes: 0 ok, 1 config/runtime
error, 2 flag misuse.

Never point this at a config holding real credentials for a quick test: use
`config.example.toml`-shaped fixtures with dummy keys (see conformance).

## Endpoints (this build)

| Endpoint | Behavior |
| --- | --- |
| `POST /v1/chat/completions` (+ `/chat/completions`) | Chat ingress; see below |
| `GET /v1/models` | Public list of configured models (`id`, `object`, `owned_by`, `metadata` — the retained `[[models]]` metadata table, `{}` when absent) |
| `GET /livez` (+ `/health`, `/healthz`) | `{"status":"ok"}`, no networking |
| `GET /readyz` | 200 when ≥1 model is configured, else 503 |
| anything else | 404 (`/v1/messages*` uses the Anthropic error shape) |

Chat ingress dispatches on the resolved route:

- route dialect `openai-chat` → **native passthrough** (byte-identical unless
  the public model alias differs from the upstream ID, in which case only the
  `model` field is rewritten).
- route dialect `anthropic` → **translated** (typed IR, strict/lossy policy).
- any other upstream dialect → HTTP 400 `unsupported_route`.

## Supported configuration subset

`[server]`: `host`, `port`, `auth_mode` (`none`|`required`), `api_keys`,
`allow_dynamic_routes`, `max_body_bytes`, `max_connections`,
`max_generations`, `header_read_timeout`, `body_read_timeout`,
`write_timeout`, `bearer_session_compat` (setting `true` is a **startup rejection**: session
affinity is a later milestone — see below). `MODEL_ROUTER_API_KEY(S)` env
fallback mirrors Python.

`[retry]`: `max_attempts` (1–20), `statuses` (only 429/5xx), `connect_errors`,
`backoff_base`, `backoff_max`, `deadline` (absolute, covering preparation,
attempts, backoff and full stream consumption; the clock starts at handler
entry).

`[providers.*]`: `dialect` (`openai-chat`, `openai-responses`, `anthropic`,
`gemini` — only `openai-chat` (native) and `anthropic` (translated) execute
in this build), `base_url`,
`api_key`/`api_key_env`/`api_key_file`, `headers` (trusted static headers),
`timeout`, `compatibility` (`strict`|`lossy`; legacy `drop_params=true`
selects lossy), `auth_header`, `count_tokens` (anthropic only).
`session_header`, `session_source_headers`, `session_prompt_cache_key` and
`session_missing` are **rejected at startup**: session affinity is milestone 4.

`[[models]]`: `name`, `provider`, `model`, `aliases`, `metadata` (retained
table, served on `GET /v1/models`). Per-route `dialect` overrides and
`enabled = false` are **startup rejections** (later milestones); declare the
route under a matching-dialect provider instead, or remove the entry.

Any other table (`[catalog]`, `[llama_cpp]`, `[discovery_cache]`,
`[capabilities.*]`, …) or unknown key — including `litellm_kwargs` and other
LiteLLM-era options — is a **startup error with a migration hint**, never a
silent ignore.

## Translation scope (Chat → Anthropic)

Typed IR only (`internal/protocol`); no `map[string]any` semantic model.
Covered: ordered text messages (system hoisted, same-role merged), ordinary
JSON-schema function tools (definitions, `none`/`auto`/`any`/named choice,
`parallel_tool_calls`, call/result identity in history and streamed output),
`temperature`, `top_p`, `max_tokens`/`max_completion_tokens`,
`stop`, `stream`, `stream_options.include_usage`, `extra_body.top_k`.

Bridge defaults: Anthropic requires `max_tokens`; an absent cap is sent as
`max_tokens: 4096` (documented, not a loss record). `n: 1` is accepted as an
identity without a record.

Strict (default) refuses any planned loss before upstream I/O with HTTP 400
`translation_loss`. Lossy drops/approximates reviewed mappings and reports
`x-model-router-loss` (`field`/`reason`/`action`, never values or prompt
text) on JSON and SSE responses. Unknown request fields are validation errors
(HTTP 400), never silently accepted; OpenAI `metadata` always requires a
same-protocol route. Response features without a Chat representation
(thinking blocks, server tools, unknown stop reasons/deltas) fail the
translation with HTTP 502 — including in lossy mode. A truncated stream never
produces a success marker.

Bounds: request/response bodies at `max_body_bytes`; one SSE frame 8 MiB; one
accumulated tool-argument field 1 MiB; 8 MiB total accumulated tool arguments
per stream (`MaxStreamArgsChars` — not total stream bytes, which are bounded
by `max_body_bytes` for non-streams and the absolute deadline for streams);
1024 tool calls.

## Transport and security posture

- Client auth: `Authorization: Bearer`, `x-api-key`, `api-key` (constant-time
  compare) or `auth_mode = "none"`. Client credentials are never forwarded.
- Upstream credential is always the provider config (stripped); empty keys
  send the `model-router-no-auth` placeholder. Anthropic default
  `x-api-key`, OpenAI default Bearer; `auth_header` overrides. All other
  credential header names are scrubbed before the selected credential is
  applied, so provider statics cannot leave a second credential.
- Native requests forward reviewed inbound headers; bridged (Chat→Anthropic)
  requests forward only destination-dialect opt-ins (`anthropic-version`,
  `anthropic-beta`). In both paths Connection-nominated headers, session
  identities (no session policy in this build), idempotency keys, auth,
  cookies, quota/billing attribution and representation headers are dropped.
  Provider statics override inbound opt-ins; auth wins last; framing
  (`Content-Type: application/json`, `Accept-Encoding: identity`) is enforced.
  Request `GetBody` is cleared so the HTTP layer cannot hidden-replay a
  generation outside the explicit retry policy.
- Upstream timeouts: per-attempt work is bounded by `providers.*.timeout`
  clamped to the remaining absolute deadline; context/deadline expiry surfaces
  as HTTP 504 precommit and is never retried. Stream request contexts live
  until the body closes; pool cancellation is isolated on a dedicated
  transport with environment proxy selection preserved.
- Redirects are refused (never followed). One attempt by default; configured
  statuses and pre-send connection failures retry with jittered backoff and
  `Retry-After` (minimum) inside the absolute deadline. Anything ambiguous —
  timeouts, truncated responses (including truncated error bodies), started
  output — is never replayed. Exhausted retries preserve status/body and
  `Retry-After`/`RateLimit-*` hints; unaffordable `Retry-After` is a 504.
  Upstream `Content-Encoding` is decoded bounded (`gzip`) or refused
  (`br` et al.) before commit; encoded bytes are never forwarded with the
  encoding stripped.
- Admission: `max_connections` is a handler-level bound after headers (raw
  listener admission remains unimplemented); `max_generations` (no queue;
  overload is an immediate HTTP 503 `overloaded`). HTTP server sets
  `ReadHeaderTimeout`, `IdleTimeout` (60s) and `MaxHeaderBytes` (1MiB); body
  and downstream write deadlines are per-request and reset for keep-alive
  reuse. Downstream flush failures cancel upstream work and terminate the
  stream without a success marker.
- Upstream error statuses are preserved downstream (native: status+body;
  translated: status with a stable sanitized message — raw upstream bodies
  are never copied into translated errors). Retry/rate-limit hints are the
  only upstream headers forwarded on errors. Structured logs carry
  route/dialect/status/duration only — no content, sessions or secrets.

## Intentional behavior changes vs the Python baseline

1. Truncated translated streams terminate **without** `finish_reason` or
   `[DONE]`; the Python router fabricates `finish_reason: stop` + `[DONE]`
   (verified against Python 0.3.0; the design forbids success markers).
2. Translated responses restore the **public model name**; Python leaks the
   upstream model ID.
3. Native same-protocol bodies are forwarded **byte-identical** when no alias
   rewrite is needed; Python re-serializes JSON.
4. Native upstream errors keep their **status** (Python: LiteLLM-mapped 500s
   in some paths, e.g. redirects surface as 500 `APIConnectionError` here vs
   Go's 502 refusal).
5. Transport errors after dispatch are never retried; only refused
   connections/DNS failures (pre-send) and configured statuses replay.

## Limits remaining (not full milestones 1–2)

- Raw listener-level connection admission is unimplemented; `max_connections`
  bounds handlers after headers. Bearer `bearer_session_compat=true` is
  rejected at startup until affinity lands (milestone 4).
- Usage accounting is implemented: ordinary tool JSON numbers stay exact (no
  float64 round-trip); standard Anthropic `usage` input/output/cache scalars
  are validated with cumulative accounting (terminal `message_delta` output
  count authoritative); non-null unmapped usage members are refused. The
  server boundary already cancels upstream work and terminates without a
  success marker on downstream flush failure.

## Not implemented (later milestones)

Other ingress/upstream dialect pairs and all cross-protocol directions except
Chat→Anthropic; Gemini/Responses/Anthropic ingress; discovery, catalogs and
`localStorage`-style persistence; session affinity; token counting; reasoning
and media/tool variants beyond ordinary function tools; search replacement
and the harness-native tool matrix; diagnostics endpoint; full CLI parity.
Requests needing these get explicit 400/404/501-class errors, never silent
approximation.

## Verification

```bash
go build ./... && go vet ./... && go test ./...          # unit + fake-upstream
go test -race ./...                                       # concurrency checks
python3 conformance/run.py --backend go --go-bin ./model-router-go
```

Python remains the production baseline; the Go conformance set documents
review fixes (large-integer preservation, header isolation, gzip handling,
sanitized errors, retry exhaustion, unaffordable Retry-After). Python
validation/translation/retry/count_tokens were parent-verified with
`env -u MODEL_ROUTER_API_KEY -u MODEL_ROUTER_API_KEYS`; no live-router
credential or log claims are made here.

Conformance cases (`conformance/cases/*.json`) assert upstream wire requests
and client-visible output for both executables; see `run.py --list`.
