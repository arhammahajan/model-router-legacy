# Universal Harness Router — Vision & Rewrite Plan

## 1. Vision

A single local router any harness and any model can use, irrespective of protocol.

Today: `model_router/` (~8.6k LOC Python + ~20k LOC tests) accepts
OpenAI Chat (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`),
Anthropic Messages (`/v1/messages`), Gemini `generateContent` /
`streamGenerateContent` (`/v1beta/models/*`), and forwards to any upstream
that speaks one of those dialects. Same-protocol passes through untouched;
cross-protocol translates or refuses with diagnostics.

Non-negotiables carried forward:

- Any ingress -> any upstream dialect, streaming or not.
- Strict by default, `compatibility = "lossy"` opts into diagnosed approximation
  via `x-model-router-loss` (`model_router/protocol.py:278`).
- Reasoning mapped as a unit (exact / approximated / unsupported), never renamed
  or clamped (`model_router/reasoning.py:270`).
- Tool translation with fidelity checks (`model_router/tools.py:579`,
  `model_router/tool_namespaces.py:85`).
- Gemini ingress owned natively (`model_router/gemini.py:1023`).
- llama.cpp / Strata auto-discovery (`model_router/discovery.py:1552`).
- Conversation affinity via reviewed headers, not prompt sniffing
  (`model_router/headers.py`, `README` session policy).
- Exact Anthropic token counting by passthrough only, never estimates
  (`model_router/count_tokens.py:100`).
- TOML config, no DB required, local-first (`router.toml`, `config.example.toml`).
- Harness-first: pi extension, Muse, Cline, Antigravity/Gemini compat
  (`integrations/`, `model_router/client_compat.py:227`).

Live deployment today is narrow: 4 dialects of one backend
(OpenCode Go `openai-chat` / `openai-responses` / `anthropic` / `gemini` in
`router.toml:76-120`) + local llama.cpp. Not 100+ providers.

## 2. Where LiteLLM fits today

LiteLLM `1.106.4` (`model_router/constants.py:8`, `pyproject.toml:19`) is used for:

- `AnthropicAdapter.translate_*`, `LiteLLMMessagesToResponsesAPIHandler`,
  `VertexGeminiConfig.is_gemini_3_or_newer` (`model_router/adapters.py:42-46`).
- `litellm.completion / responses / get_supported_openai_params`.
- `HTTPHandler` transport shim (`model_router/adapters.py:88`).

All use is isolated behind `LiteLLMAdapter` (`model_router/adapters.py:156`)
with version/method guards and global-state rejection
(`proxy_auth`, `drop_params`, `num_retries`, fallbacks).

Cost: ~35MB wheels (`uv.lock`), `litellm[mcp]` extra, exact pin fragility,
ambient-credential and retry-policy risks already guarded in code.

## 3. LiteLLM Rust migration — what it means

Verified against `BerriAI/litellm` repo + `docs.litellm.ai/rust-migration`,
`/blog/litellm-rust-launch`, `/blog/rust-migration-rerouted`:

- Tagline is now "Rust core with Python SDK". Build is `maturin`,
  module `litellm.rust_bridge._native` from `litellm/rust/crates/python-bridge`.
- Tracker (Nov 2026): 39% major APIs in `v1.110.0-rc.1`. Targets: 47% auth+spend,
  54% config+cache, `/v1/messages` e2e simple Dec 1. Full `axum` server (V5b)
  is later, likely 2027+.
- Architecture: Stage 0 pure Python -> Stage 1 Rust transforms via PyO3
  flag-gated with parity check (V0-V3) -> Stage 2 FastAPI thin shell (V4-V5a)
  -> Stage 3 pure Rust + Python sidecar for plugins.
- Order: OCR first (done `v1.102`), then `/messages`, then `/chat/completions`,
  then router, then server. Rerouted Oct 2026 to fast-path native `/messages`
  first for ~20x latency win.
- Perf claims: `~0.05ms` vs `~7.5ms` overhead, `6782` vs `453 req/s`,
  `31.7MB` vs `358.9MB`; July AIGatewayBench Rust `0.7ms p99 / 21.8MB`
  vs Python `257.7ms / 329.5MB`. Target `<1ms`, `~65MB` binary.
- Promise: same `config.yaml`, DB, client API, `import litellm` shape.

Implication: the exact private translation internals this router depends on
are what moves first. Pin protects now (upstream already `1.111.0`), but every
minor bump risks `adapters.py` breakage.

## 4. Is LiteLLM still the right core?

No, for this 4-dialect local router. LiteLLM is a 100-provider gateway used
here as a translation library via private APIs. Overkill and wrong layer.

Keep LiteLLM only if broad native provider auth (Bedrock SigV4, Vertex, Azure)
is needed day one. Otherwise own the 4-dialect translation with plain HTTP+JSON
behind the existing `LiteLLMAdapter` interface. The frozen
`router_metadata/opencode-go-v1.json` already replaces LiteLLM capability data.

## 5. IR vs if-else translation

LiteLLM pattern: `if ingress==X and route==Y` per field. Fragile, needs the
`mapped / aliases / special` second-guessing in `protocol.py:465`.

Target pattern from modern gateways:

```text
decode(ingress) -> IR -> dry-run encode(route) -> losses -> encode
```

- One decoder/encoder per dialect, one shared IR.
- Policy layer emits `field / reason / action` losses once; strict refuses,
  lossy carries header. Preserves current `translation_loss` semantics.
- Same-protocol preserves raw bytes; cross-protocol translates event-by-event
  for SSE.
- Provider quirks isolated: one file + one test per quirk.

## 6. Fork vs scratch

Build from scratch using others as reference. Do not fork.

- Forking `Bifrost` / `new-api` inherits multi-tenant billing, MySQL/Redis, UI,
  enterprise gating, AGPL copyleft (`new-api`), or pre-alpha instability
  (`switchyard`, `Antirion`, `Respan`).
- This router's edge is smallness + fidelity policy, not provider count.
- `tests/` (20k lines) is the conformance oracle for any rewrite.

Vendor at most tiny pieces (SSE parser, single quirk file). Keep the policy.

## 7. Rust vs Go

Decision: **Go** for the rewrite.

- Load is `max_connections=32, max_generations=8`. Go's `net/http` +
  goroutines already beats it (`Bifrost 11µs` at 5k RPS). Rust's memory/no-GC
  win is real but unneeded here.
- Go: faster to write JSON/SSE/transport, trivial cross-compile single binary,
  complete prod reference (Bifrost), cheaper solo maintenance.
- Rust: `serde` + exhaustive `match` enforces closed generation fields at
  compile time, smallest binary, aligns with LiteLLM Rust future. Costs 2-3x
  dev time in `tokio/axum/reqwest`.
- IR design transfers languages. Read Rust IR types, implement as Go structs.

Pick Rust only for minimal footprint / no-GC streaming / Rust-as-goal.
Otherwise Go.

## 8. Reference projects (what to steal from each)

1. `maximhq/bifrost` — Go, Apache-2.0
   `core/schemas/` IR types; `core/providers/` encoder layout + reasoning/cache
   maps; `transports/bifrost-http/` native ingress split.
2. NVIDIA `nemo-switchyard` — Rust, Apache-2.0
   `switchyard-libsy` never does I/O (caller does HTTP); route types
   `passthrough/random/llm_classifier`; per-model overhead metrics.
3. `respanai/respan-gateway` — Rust, MIT/Apache
   `PLUGINS.md`, core dispatches events only; quirk = file + test.
4. `Antirion` — Rust, Apache-2.0
   `docs/benchmarks.md` method; dry-run cached per deployment; raw-byte
   passthrough.
5. `logicplanes/kaeso` — Rust, MIT
   Multi-ingress OpenAI/Anthropic/Gemini path parsing; alias routes + budgets.
6. `QuantumNous/new-api` — Go, AGPL-3.0
   Channel priorities/weights/retries only. Reference, do not copy (copyleft).
7. `BerriAI/litellm` Python — MIT
   Quirk tables + e2e vectors + price/context JSON as test oracle. Not architecture.
8. `BerriAI/litellm` Rust — MIT
   `rust/crates/python-bridge` + flag-gated parity rollout as migration pattern.

## 9. Rewrite plan (thin slices)

1. Freeze spec: `tests/test_translation_policy.py`,
   `test_reasoning_translation.py`, `test_tool_translation.py`,
   `test_stream_lifecycle.py` become conformance gates.
2. Define IR from `_GENERATION_FIELDS` (`constants.py:137`) + reasoning plan +
   `ToolPlan`.
3. Port `gemini.py` first: `gemini->IR` + `IR->gemini` (no LiteLLM).
4. Replace `adapters.py` methods one by one: Messages, then Chat, then Responses.
5. Transport: plain HTTP client per provider, keep deadline/retry/capacity
   semantics from `http.py`, `transport.py`, `app.py:74 dispatch`.
6. Then discovery, session affinity, `count_tokens`, catalog, CLI.
7. Ship Go single binary; keep Python router pinned until parity.

## 10. Open questions

- New repo name / binary name (keep `model-router`?).
- Drop `openai-responses` stateful features permanently (current translated
  path already rejects `previous_response_id/conversation/background`)?
- Keep TOML shape stable for existing `router.toml` users?
