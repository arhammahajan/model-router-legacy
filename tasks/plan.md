# Go Rewrite — Tasks Plan (Milestones 1–3 native slice)

Source: `docs/rewrite-system-design.md`, `docs/rewrite-vision.md`.
Scope: milestones 1 (contract extraction) and 2 (first Go route: Chat ingress → Anthropic upstream),
plus the milestone-3 **native slice**: all four same-protocol paths (Chat, Responses, Anthropic
Messages, Gemini generateContent/streamGenerateContent) and Anthropic `count_tokens` passthrough.
Go baseline: **Go 1.24.6** (local toolchain at `~/sdk/go`; no network/toolchain install in repo).
Source location decision: **`go/`** directory in this repo, module `github.com/model-router/model-router-go`
(TOML via `github.com/pelletier/go-toml/v2`; everything else stdlib `net/http`, `encoding/json`).
No `map[string]any` IR: typed IR in `internal/protocol`; native alias rewrites use bounded
`json.RawMessage` only where the public name differs from the upstream ID.

## Ordered slices (completed history kept)

1. **Scaffold** — `go/` module, `cmd/model-router` (serve, `--validate-config`, `--check-readiness`, `--help`),
   `GET /livez`, `GET /readyz`, stub route table. Acceptance: `go build ./...`, `go vet ./...` clean. [done]
2. **Config subset** — TOML subset parser covering `config.example.toml` shape used by M1/M2:
   `[server]` (auth, limits, timeouts), `[retry]`, `[providers.*]` (dialect, base_url, credentials,
   headers, timeout, compatibility/lossy, count_tokens rejected on non-anthropic, session fields accepted
   but only enforced for the M2 path), `[[models]]` (name/provider/model/aliases). Unknown/unsupported
   keys → explicit startup error with migration hint, never silent ignore. Acceptance: example config
   validates; unsupported `litellm_kwargs` rejected with message. [done]
3. **Typed IR + Chat→Anthropic request translation** — typed messages/content blocks, ordinary function
   tools (definitions, choice, call identity, history, results), generation controls in scope
   (temperature/top_p/max_tokens/stream/stream_options/stop...). Strict rejects unknown/unmappable fields
   with `translation_loss` 400; lossy drops/approximates with `x-model-router-loss` header contract
   (`field/reason/action`, no values). Acceptance: Go unit tests for text + tools + strict/lossy. [done]
4. **Anthropic response translation (JSON + SSE)** — typed stream state machine; upstream JSON →
   Chat JSON; upstream SSE → Chat SSE; bounded buffers; truncated stream without success marker → failure;
   usage passthrough. Acceptance: unit tests incl. truncated stream, oversized frame rejection. [done]
5. **Native scaffold** — Chat ingress → `openai-chat` upstream raw-body passthrough preserving unknown
   fields (byte-preserving except model-alias rewrite path); native response passthrough. Acceptance:
   unknown-field round-trip test. [done; extended to all four dialects in slice 9]
6. **Transport + server hardening** — client auth (Bearer/x-api-key/api-key, `none`/`required`),
   upstream credential isolation (config key only, never client key; placeholder `model-router-no-auth`
   when empty), absolute upstream deadline covering attempts+backoff+stream, bounded bodies/frames,
   no redirects (`follow_redirects=false` equivalent), single-attempt default + configured status retries
   only before send/commit, `Retry-After` within deadline, capacity (`max_connections`/`max_generations`,
   no queue → 503), cleanup on every exit path, downstream commit error handling, ingress error envelopes.
   Acceptance: fake-upstream tests for auth isolation, deadline, 503 overload, redirect refusal. [done]
7. **Conformance runner** — portable external runner (Python, stdlib only) that launches Python or Go
   backend + fake upstream, asserts upstream wire requests and client-visible output. Initial cases run
   against Python baseline (native Chat passthrough + translated Chat→Anthropic text/tools strict/lossy,
   JSON/SSE). Acceptance: runner passes vs Python; same cases pass vs Go. [done: 18 baseline cases]
8. **Docs** — `go/README.md`: commands, supported config subset, behavior changes vs Python, unsupported
   features (other dialect pairs, discovery/catalog/affinity/token-counting/full operational parity/search).
   No full-rewrite claims. [done; updated for the native slice]
9. **Milestone-3 native slice (this task)** — Responses/Anthropic/Gemini native ingress plus
   `count_tokens` passthrough, sharing transport safety and JSON numeric fidelity:
   - ingress routes preserve documented endpoint shapes/aliases; Chat/Responses/Anthropic model
     aliases rewritten via bounded RawMessage only when needed; Gemini model+method URL routing with
     escaped public/upstream IDs, version paths, allowlisted `?alt=sse` only (auth-only `?key=`
     stripped; all other query rejected before upstream I/O); unknown/unsupported Gemini methods
     404/501; Responses subresources explicit 404, no conversation store;
   - Gemini JSON-array and SSE streams forwarded opaquely with filtered headers (never forcing
     `text/event-stream`); stateful Responses fields pass through natively;
   - cross-dialect routes without a codec return ingress-native 400 before upstream I/O
     (Chat↔Anthropic both bridged; remaining pairs refuse pre-I/O);
   - modest endpoint/native dispatch seam (`dispatchNativeOrTranslated`), no unnecessary
     exported surface;
   - ingress-specific errors incl. Gemini `google.rpc.Status` names; shared client auth
     (headers + Gemini-only `?key=`), Gemini upstream default `x-goog-api-key`, destination
     allowlist preserved, no auth leaks/redirects; absolute deadline/body/generation cleanup on
     all native handlers (count_tokens holds no generation slot);
   - `count_tokens`: Anthropic-only, declared-true or exact `https://api.anthropic.com` auto-detect
     (userinfo/ports/look-alikes rejected), suffix-tolerant endpoint, bounded 64 KiB
     `{input_tokens: non-negative int}` validation, no estimate, no generation endpoint.
   Acceptance:
   ```bash
   go build ./... && go vet ./... && gofmt -l internal cmd  # empty
   go test -count=1 ./... && go test -race -count=1 ./...
   python3 ../go/conformance/run.py --backend go --go-bin "$PWD/model-router-go"  # runner is source of count
   ```
   [done in this worktree; raw-listener admission integrated (f3fc9a9, HTTP/1 socket scope, distinct conns/gens semaphores, synchronous 500ms bounded 503) plus Gemini decode-once, ingress-aware handler 503, and count slot-bypass proof; both Chat↔Anthropic bridges routed with protocol corrections 1b77537 integrated; reverse terminal fix d857118 integrated (valid finish + terminal usage + `[DONE]` ends the reverse stream without waiting for EOF, trailing bytes in the same response body ignored, upstream body closed)]

## Next ordered roadmap (not claimed done)

Milestone 3 is NOT complete: 4/4 natives + Chat↔Anthropic (two reviewed
bridges) + Chat↔Responses (two reviewed bridges) + Anthropic↔Responses (two
reviewed bridges) + Chat↔Gemini (two reviewed bridges, this worktree) are
done; the remaining **4 cross-dialect translation pairs**
(Responses↔Gemini, Anthropic↔Gemini in both directions)
need one decoder/encoder/loss-plan each plus stream event codecs. Each item
below ships with wire/runtime tests and new `go/conformance/cases/*.json`
cases; the acceptance block above must stay green (runner is source of count).
No live calls. Current integrated acceptance: 108/112 Go external cases
(4 case-vs-codec/brief conflicts recorded in `go/README.md`, owned outside
the server bridge), 53 runner unit tests, full fresh Go race suite, build,
vet and formatting checks pass. Anthropic, Responses and Gemini source
validation is shared with typed destination policies; reviewed stream
lifecycles and exact argument reassembly guard the newly routed directions.

10. **Responses→Chat** — done in this worktree (server `responses_to_chat`
    disposition in `go/internal/server/responses_to_chat.go`: decode via
    `DecodeResponsesRequest`, policy via provider compatibility only, encode
    once via `EncodeChatRequest`; JSON via `TranslateChatJSONToResponses`;
    commitment-aware SSE via `ChatToResponsesSSETranslator` with a lazy
    committer, typed pre-commit 502/504, post-commit single `response.failed`
    reusing the committed ID + next sequence, no fabricated `completed`).
    Wire/runtime cases `responses_to_chat_*` pass; 2 Python divergences
    recorded (fabricated `completed`, raw 500+traceback+secret).
11. **Responses→Anthropic** — done in this worktree (server
    `responses_to_anthropic` disposition in
    `go/internal/server/responses_to_anthropic.go`: decode via
    `DecodeResponsesForAnthropic`, policy via provider compatibility only,
    encode once via `EncodeAnthropicRequest`; JSON via
    `TranslateAnthropicJSONToResponses`; commitment-aware SSE via
    `AnthropicToResponsesSSETranslator` with the shared Responses lazy
    committer, validated tools/tool_choice echo and typed pre-commit 502/504,
    post-commit single `response.failed` reusing the committed ID + next
    sequence, no fabricated `completed`).
12. **Responses→Gemini** (encode contents/parts + generationConfig; stream array/SSE framing).
13. **Chat→Responses** — done in this worktree (server `chat_to_responses`
    disposition in `go/internal/server/chat_to_responses.go`: decode via
    `DecodeChatForResponses`, encode once via `EncodeResponsesRequest` with
    forced `store:false` + explicit `strict:false`; JSON via
    `TranslateResponsesJSONToChat`; commitment-aware SSE via
    `ResponsesToChatSSETranslator` with lazy commit, typed pre-commit 502/504,
    post-commit silent 200 without `[DONE]`). Wire/runtime cases
    `chat_to_responses_*` pass; 4 Python divergences recorded (`[DONE]` after
    truncation, raw 500 exceptions).
14. **Chat→Gemini** — done in this worktree (server `chat_to_gemini`
    disposition in `go/internal/server/chat_to_gemini.go`: decode via
    `DecodeChatForGemini`, policy via provider compatibility only, encode once
    via `EncodeGeminiRequest`; model/method in the URL (`generateContent`,
    or `streamGenerateContent` with `?alt=sse` for streams); JSON via
    `TranslateGeminiJSONToChat`; commitment-aware SSE via the reviewed
    upstream `Content-Type` (SSE vs JSON array, never body sniffing) into the
    shared lazy Chat committer with silent post-commit abort, typed
    pre-commit 502/504, no `[DONE]`). Wire/runtime cases
    `chat_to_gemini_*` pass except 2 case-vs-codec conflicts (malformed
    error code, tool-result response shape) owned by the pending codec
    worker; genuine model-malformed args map to 200 +
    `MALFORMED_FUNCTION_CALL` per the official finish contract.
14b. **Integrated review verification** — all 73 Go conformance cases,
    23 runner unit tests, fresh Go race tests, build, vet and formatting
    checks pass. Responses configuration echoes come from the validated
    plan; source tool strictness and call identity remain explicit. Empty
    annotation arrays, reasoning-token accounting and the stable state-refusal
    code are covered. System messages as input items and string tool outputs
    are accepted wire forms. Exact tool-result content is regression-tested
    for Chat→Anthropic and Chat→Responses, including empty and Unicode text.
    Incremental Responses output retains bounded state for its terminal
    envelope; it does not delay deltas until completion. Python's fabricated
    success markers and raw error leaks remain recorded behavior differences.
15. **Anthropic→Chat reverse integration** — done in this worktree
    (`dispatchNativeOrTranslated` → `anthropic_to_chat`, commitment-aware
    SSE with protocol corrections 1b77537 integrated: string tool_choice,
    top_k drop, thinking loss, cache-subtraction/usage accounting; reverse
    terminal fix d857118 integrated: valid finish + terminal usage + `[DONE]`
    ends the reverse stream without waiting for EOF, trailing bytes in the
    same response body ignored, upstream body closed).
16. **Anthropic→Responses** — done in this worktree (server
    `anthropic_to_responses` disposition in
    `go/internal/server/anthropic_to_responses.go`: decode via
    `DecodeAnthropicForResponses`, policy via provider compatibility only,
    encode once via `EncodeResponsesRequest` with forced `store:false`;
    JSON via `TranslateResponsesJSONToAnthropic`; commitment-aware SSE via
    `ResponsesToAnthropicSSETranslator` with the shared Anthropic lazy
    committer, typed pre-commit 502/504, post-commit single error event with
    no fabricated `message_stop`).
17. **Anthropic→Gemini**.
18. **Gemini→Chat** — done in this worktree (server `gemini_to_chat`
    disposition in `go/internal/server/gemini_to_chat.go`, branched before
    native forwarding in `handleGemini`: decode via `DecodeGeminiRequest`
    with the URL-owned public model and method-derived stream mode, policy
    via provider compatibility only, encode once via `EncodeChatRequest` to
    `/chat/completions` with forced `stream_options.include_usage`; JSON via
    `TranslateChatJSONToGemini` with the public model version; commitment-aware
    streams via `ChatToGeminiSSETranslator` (`?alt=sse` →
    `text/event-stream` data-only frames) or
    `ChatToGeminiJSONArrayTranslator` (missing `alt` / `alt=json` →
    incremental `application/json` array) through a minimal lazy Gemini
    committer; typed pre-commit 502/504 in the `google.rpc.Status` shape,
    post-commit SSE one sanitized `data: {error}` frame, array truncation
    without `]`). Wire/runtime cases `gemini_to_chat_*` pass except 2
    case-vs-brief conflicts (`modelVersion` public name, malformed-args
    `MALFORMED_FUNCTION_CALL` vs 502) recorded in `go/README.md`.
19. **Gemini→Responses**.
20. **Gemini→Anthropic**.
    Each: `go test -run 'TestTranslated|Test.*Responses|Test.*Gemini' ./internal/...` plus named
    conformance cases `chat_to_responses_*`, `responses_to_*`, `anthropic_to_*`, `gemini_to_*`
    (JSON + SSE + truncation + loss strict/lossy + error sanitization).

Milestone 4 — operational parity (explicit routes > llama_cpp discovery > catalog; stale-route
policy; affinity via reviewed headers only, never prompt sniffing; full `count_tokens` policy incl.
`false` disable; limits/auth/retry/deadline; config migration incl. `litellm_kwargs` subset and
rejections; `/diagnostics`; `--validate-config`/`--check-readiness` parity; bounded drain/shutdown).
Acceptance: discovery/catalog/affinity conformance + `go test -race` + readiness/drain checks.

Milestone 5 — tool expansion (reviewed harness-native tool matrix per ingress×destination;
one opt-in search backend with fake-service conformance: filters, backend errors, duplicate call
IDs, mixed ownership, loop exhaustion, size limits, cancellation, cumulative/citation usage).
Acceptance: matrix cases + search continuation/streaming/failure checks, all offline.

Milestone 6 — cutover (harness smoke checks for pi/Muse/Cline/Antigravity flows; installable
binaries for declared platforms; documented rollback to Python; Python stays production until a
selected deployment's complete harness workflows pass). Acceptance: smoke checklist + release
artifacts + rollback doc. No full-rewrite claims before then.

## Notes

- Raw listener admission is implemented here (f3fc9a9, HTTP/1 socket scope with distinct handler/gens semaphores; best-effort synchronous 500ms bounded 503 with empty shape before endpoint known). Handler-level 503 selects the ingress envelope by path.
- Anthropic→Chat bridge is routed here (`anthropic_to_chat` disposition with
  commitment-aware SSE; protocol corrections 1b77537 integrated; reverse
  terminal fix d857118 integrated: valid finish + terminal usage + `[DONE]`
  ends the reverse stream without waiting for EOF, trailing bytes in the same
  response body ignored, upstream body closed).
