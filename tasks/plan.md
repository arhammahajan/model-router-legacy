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
   headers, timeout, compatibility/lossy, count_tokens rejected on non-anthropic, session policy
   rejected until milestone 4), `[[models]]` (name/provider/model/aliases). Unknown/unsupported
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
   backend + fake upstream, asserts upstream wire requests and client-visible output. Acceptance:
   Go cases pass; Python comparisons record intentional design divergences. [done]
8. **Docs** — `go/README.md`: commands, supported config subset, behavior changes vs Python, unsupported
   features (other dialect pairs, discovery/catalog/affinity/tool-counting/full operational parity/search).
   No full-rewrite claims. [done; kept current per slice]
9. **Milestone-3 native slice** — Responses/Anthropic/Gemini native ingress plus
   `count_tokens` passthrough, sharing transport safety and JSON numeric fidelity:
   - ingress routes preserve documented endpoint shapes/aliases; Chat/Responses/Anthropic model
     aliases rewritten via bounded RawMessage only when needed; Gemini model+method URL routing with
     escaped public/upstream IDs, version paths, allowlisted `?alt=sse` only (auth-only `?key=`
     stripped; all other query rejected before upstream I/O); unknown/unsupported Gemini methods
     404/501; Responses subresources explicit 404, no conversation store;
   - Gemini JSON-array and SSE streams forwarded opaquely with filtered headers (never forcing
     `text/event-stream`); stateful Responses fields pass through natively;
   - cross-dialect routes without a codec return ingress-native 400 before upstream I/O
     (eight pairs bridged; remaining four refuse pre-I/O);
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
   go build -o /tmp/model-router-go ./cmd/model-router
   python3 conformance/run.py --backend go --go-bin /tmp/model-router-go
   ```
   [done in this worktree; raw-listener admission integrated (HTTP/1 socket scope, distinct conns/gens semaphores, synchronous 500ms bounded 503) plus Gemini decode-once, ingress-aware handler 503, and count slot-bypass proof; both Chat↔Anthropic bridges routed with protocol corrections integrated; reverse terminal fix integrated (valid finish + terminal usage + `[DONE]` ends the reverse stream without waiting for EOF, trailing bytes in the same response body ignored, upstream body closed)]

## Next ordered roadmap (claimed text/functions scope routed; full matrix not claimed)

Milestone 3 is routed for the claimed ordinary text/function-tools scope:
4/4 natives + twelve bridges (Chat↔Anthropic, Chat↔Responses,
Anthropic↔Responses, Chat↔Gemini, Responses↔Gemini, Anthropic↔Gemini, both
directions) are integrated and externally accepted. Each item below ships
with wire/runtime tests and new `go/conformance/cases/*.json` cases; the
acceptance block above must stay green (runner is source of count). No live
calls. The accepted twelve-bridge baseline passes 173 external cases
(including the final 30 Anthropic↔Gemini contracts 2e8f5e3+968143b+cdbfdd3),
78 runner unit tests, full fresh Go race suite, build, vet and formatting
checks. Routing commits 223d3a9+ff183b2 with corrected codecs 5a5c975 close
the final pair; no full-feature-matrix, M4/M5/M6, or production claim follows.

10. **Responses→Chat** — done (server `responses_to_chat` disposition:
    decode via `DecodeResponsesRequest`, policy via provider compatibility
    only, encode once via `EncodeChatRequest`; JSON via
    `TranslateChatJSONToResponses`; commitment-aware SSE with lazy committer,
    typed pre-commit 502/504, post-commit single `response.failed` reusing
    the committed ID + next sequence, no fabricated `completed`). [done]
11. **Responses→Anthropic** — done (server `responses_to_anthropic`
    disposition: decode via `DecodeResponsesForAnthropic`, policy via
    provider compatibility only, encode once via `EncodeAnthropicRequest`;
    JSON via `TranslateAnthropicJSONToResponses`; commitment-aware SSE with
    the shared Responses lazy committer, validated tools/tool_choice echo,
    typed pre-commit 502/504, post-commit single `response.failed`). [done]
12. **Responses→Gemini** — done (server `responses_to_gemini` disposition:
    decode via `DecodeResponsesForGemini`, policy via provider compatibility
    only, encode once via `EncodeGeminiRequest`; URL-owned
    `generateContent` / `streamGenerateContent?alt=sse`; JSON via
    `TranslateGeminiJSONToResponses`; upstream Content-Type selects the SSE
    vs array decoder; lazy Responses committer, typed pre-commit 502/504,
    post-commit single `response.failed`; post-translation JSON bound to
    `max_body_bytes`). [done]
13. **Chat→Responses** — done (server `chat_to_responses` disposition:
    decode via `DecodeChatForResponses`, encode once via
    `EncodeResponsesRequest` with forced `store:false` + explicit
    `strict:false`; JSON via `TranslateResponsesJSONToChat`;
    commitment-aware SSE with lazy commit, typed pre-commit 502/504,
    post-commit silent 200 without `[DONE]`). [done]
14. **Chat→Gemini** — done (server `chat_to_gemini` disposition: decode via
    `DecodeChatForGemini`, policy via provider compatibility only, encode once
    via `EncodeGeminiRequest`; model/method in the URL (`generateContent`,
    or `streamGenerateContent` with `?alt=sse` for streams); JSON via
    `TranslateGeminiJSONToChat`; commitment-aware SSE via the reviewed
    upstream `Content-Type` (SSE vs JSON array, never body sniffing) into the
    shared lazy Chat committer with silent post-commit abort, typed
    pre-commit 502/504, no `[DONE]`; post-translation JSON body bound to
    `max_body_bytes`); envelope, bound, and truncation failures stay
    502/abort. [done]
14b. **Integrated review verification** — full Go conformance suite, runner
    unit tests, fresh Go race tests, build, vet and formatting checks pass.
    Responses configuration echoes come from the validated plan; source tool
    strictness and call identity remain explicit. Empty annotation arrays,
    scalar reasoning-token accounting and the stable state-refusal code are
    covered. System messages as input items and string tool outputs are
    accepted wire forms. Exact tool-result content is regression-tested for
    Chat→Anthropic and Chat→Responses, including empty and Unicode content.
    Incremental Responses output retains bounded state for its terminal
    envelope; it does not delay deltas until completion. Python's fabricated
    success markers and raw error leaks remain recorded behavior differences.
    [done]
15. **Anthropic→Chat reverse integration** — done
    (`dispatchNativeOrTranslated` → `anthropic_to_chat`, commitment-aware
    SSE; valid finish + terminal usage + `[DONE]` ends the reverse stream
    without waiting for EOF, trailing bytes in the same response body
    ignored, upstream body closed). [done]
16. **Anthropic→Responses** — done (server `anthropic_to_responses`
    disposition: decode via `DecodeAnthropicForResponses`, policy via
    provider compatibility only, encode once via `EncodeResponsesRequest`
    with forced `store:false`; JSON via `TranslateResponsesJSONToAnthropic`;
    commitment-aware SSE with the shared Anthropic lazy committer, typed
    pre-commit 502/504, post-commit single error event with no fabricated
    `message_stop`). [done]
17. **Anthropic→Gemini** — done (server `anthropic_to_gemini` disposition:
    decode via `DecodeAnthropicForGemini`, policy via provider compatibility
    only, encode once via `EncodeGeminiRequest`; URL-owned `generateContent` /
    `streamGenerateContent?alt=sse`; JSON via `TranslateGeminiJSONToAnthropic`
    (upstream Gemini source); upstream `Content-Type` selects the SSE vs array
    decoder; commitment-aware streams with typed pre-commit 502/504 and
    post-commit dialect-native failure; translated JSON bounded by
    `max_body_bytes` after translation). [done]
18. **Gemini→Chat** — done (server `gemini_to_chat` disposition, branched
    before native forwarding in `handleGemini`: decode via
    `DecodeGeminiRequest` with the URL-owned public model and method-derived
    stream mode, policy via provider compatibility only, encode once via
    `EncodeChatRequest` to `/chat/completions` with forced
    `stream_options.include_usage`; JSON via `TranslateChatJSONToGemini`
    with the public model version; commitment-aware streams via SSE or
    incremental-JSON-array translators (`?alt=sse` → `text/event-stream`
    data-only frames; missing `alt` / `alt=json` → incremental
    `application/json` array) through a minimal lazy Gemini committer; typed
    pre-commit 502/504 in the `google.rpc.Status` shape, post-commit SSE one
    sanitized `data: {error}` frame, array truncation without `]`; translated
    JSON bodies bounded by `max_body_bytes` after translation). [done]
19. **Gemini→Responses** — done (server `gemini_to_responses` disposition,
    branched before native forwarding in `handleGemini`: decode via
    `DecodeGeminiForResponses` with the URL-owned public model and
    method-derived stream mode, policy via provider compatibility only,
    encode once via `EncodeResponsesRequest` with forced `store:false`;
    JSON via `TranslateResponsesJSONToGemini`; commitment-aware streams via
    SSE or incremental-JSON-array translators following the requested `alt`;
    typed pre-commit 502/504, post-commit Gemini SSE sanitized error or
    unclosed JSON array; translated
    JSON bounded by `max_body_bytes` after translation). [done]
20. **Gemini→Anthropic** — done (server `gemini_to_anthropic` disposition,
    branched before native forwarding in `handleGemini`: decode via
    `DecodeGeminiForAnthropic` with the URL-owned public model and
    method-derived stream mode, policy via provider compatibility only, encode
    once via `EncodeAnthropicRequest`; JSON via
    `TranslateAnthropicJSONToGemini` (upstream Anthropic source); downstream
    framing follows the requested `alt` through the shared
    `copyGeminiDownstream` flow; typed pre-commit 502/504, post-commit single
    Gemini SSE error or unclosed JSON array with no fabricated finish;
    translated JSON bounded by
    `max_body_bytes` after translation). [done]
    Each: `go test -run 'TestTranslated|Test.*Responses|Test.*Gemini' ./internal/...` plus named
    conformance cases `chat_to_responses_*`, `responses_to_*`, `anthropic_to_*`, `gemini_to_*`
    (JSON + SSE + truncation + loss strict/lossy + error sanitization).

Milestone 4 — operational parity (explicit routes > llama_cpp discovery > catalog; stale-route
policy; affinity via reviewed headers only, never prompt sniffing; full `count_tokens` policy incl.
`false` disable; limits/auth/retry/deadline; config migration incl. `litellm_kwargs` subset and
rejections; `/diagnostics`; `--validate-config`/`--check-readiness` parity; bounded drain/shutdown).
Acceptance: discovery/catalog/affinity conformance + `go test -race` + readiness/drain checks.
M4.1 static snapshot, disabled-reserved routes, model-list auth, and usable readiness
shared with the offline CLI are integrated. Immutable snapshots own copied inputs
and return copied route data; disabled names and aliases cannot dynamically fall
through. All 15 independent external M4.1 contracts pass (188 total external
cases, 78 runner unit tests, full six-package race suite). Diagnostics stays
deferred to preserve the Python schema; refresh workers and discovery remain
outstanding. M4.2 provider session affinity is also integrated (22 independent
contracts). After the accepted response/event IR architecture gate, the next
implementation slice is the portable legacy provider header subset and default
adapter spelling, as scoped in docs/go-provider-config-migration-plan.md §10.
Endpoint overrides, SDK controls, YAML, and per-route dialect remain separate.
The header-only legacy provider slice is integrated: translated-only header
precedence, default adapter spelling, explicit unsupported-kwargs rejections,
single-credential/session isolation, and defensive snapshot copies. Independent
boundary review is accepted with no findings. Redundant endpoint/timeout aliases
are the next slice; equivalent values only, with divergence rejected at startup.
Equivalent aliases are integrated and pass the seven-package race suite;
independent boundary review is accepted with no functional findings. The next
catalog-only refresh/publication contract and portable regex gate are reviewed.
Catalog runtime, immutable registry publication, bounded refresh, startup/CLI
wiring, and 21 independent cases are integrated. Root boundary corrections and
full nine-package race tests pass. Independent catalog review is accepted with
its one dynamic-ID whitespace finding corrected. The llama contract is now
reviewed, including trusted generated providers, typed per-server activation and
reachability, and transactional publication preserving concurrent source layers.
Implementation and 23 independent llama contracts are integrated. The first
combined external run passes 298/298. Root corrections cover losing-row aliases,
case-insensitive trusted headers, fleet deadlines, and worker-state rollback;
the full nine-package race suite passes afterward. Independent boundary review
and its regression tests are integrated, and generated names preserve escaped
URL spelling. The persistence contract is the next source-grounded design unit.
The revised persistence contract is reviewed: route-only v2, atomic restore,
source-owned original timestamps, serialized safe saves, and bounded process
handoff around filesystem calls. Implementation and eight independent restart/CLI
test groups are integrated and passing. Root corrected writer lifecycle, unified
bounded restore, alias normalization, and security-review findings around string
encoding and credential admission. Independent security and final lifecycle
reviews are accepted, with full nine-package race tests and 298/298 external
cases passing. The next design unit covers cached diagnostics, readiness, and
CLI read-path parity. The revised contract is reviewed, including typed source
attempts, one pinned snapshot/clock, shared pure redaction, and explicit payload/
exit-code migration. Implementation, thirteen independent HTTP cases, ten CLI
groups, and seven readiness migrations are integrated. Independent review and
root scheduling/authentication/source-count/UTF-8 corrections pass the full
ten-package race suite and 311/311 external cases. The explicit per-route
dialect override contract is reviewed: effective destination controls dispatch
and codecs while credentials remain provider-owned. Implementation and thirty
independent wire contracts are integrated. The full ten-package race suite,
vet, formatting, 341/341 external cases, and 78 runner units pass. Independent
review found no implementation issues; its adversarial regression tests are
integrated and race-clean. Fixture usage and native alias inconsistencies are
corrected. The next source-grounded design unit is bearer session compatibility,
including auth, affinity, body consumption, and effort forwarding. Its initial
source mechanics are reviewed, including exact Unicode hash bytes, token
grammar, endpoint scope, key admission, and identity precedence. Root selected
capability-first sequencing: freeze and implement useful trusted capability
read paths and typed effort support before enabling the complete compatibility
path. The bounded capability contract is reviewed: first deliver canonical
listing with unknown upstream facts, validated sparse overrides, conflict
evidence, and snapshot-derived freshness. Implementation, closed semantic types,
18 independent HTTP contracts, and independent review regressions are accepted.
Root fixed caller-owned overrides escaping the snapshot and empty lists
rendering null; no review findings remain. Final 360/360 external cases,
78 runner units, full eleven-package race suite, vet, and formatting pass.
Reviewed catalog acquisition and provenance contract is frozen: exact-ID and
dialect gates, config-owned offline asset validation, immutable source evidence,
review TTL independent of availability refresh, and route-only cache identity.
Implementation and 16 independent HTTP contracts are integrated provisionally.
Reviewed catalog capability acquisition, 16 independent HTTP contracts, and
provenance/TTL/restore regressions are accepted. Root fixed latent null limits
by skipping them with unknown provenance. Final 376/376 external cases,
78 runner units, full eleven-package race suite, vet, and formatting pass.
Truthful llama observation acquisition and effort prerequisites are reviewed:
typed source observations, mode-gated props, exact numeric limits and special
defaults, immutable publication, and restored-unknown behavior. Implementation
and 23 independent HTTP contracts are accepted with independent review
regressions. Root corrected compilation/test setup and flat default provenance;
negative effort suppression preserves its reported evidence. Final 399/399
external cases, 78 runner units, full eleven-package race suite, vet, and
formatting pass. Upstream inferred native controls
do not advertise Go's still-unimplemented effort conversion.
Go review timestamps render epoch seconds instead of Python's bundled ISO text,
preserving the observation instant and TTL.
The request-reasoning contract is frozen in `docs/go-request-reasoning-contract.md`.
Chat-to-Responses named effort is integrated through closed request controls,
canonical capability checks, and actual target wire encoding. Full race and
runner tests and 412/412 external cases pass; independent review found no reachable
bugs and its regression tests pass. Reverse named Responses effort to ordinary Chat
destinations is integrated through the same planner; full race, vet, and runner
checks and 432/432 external cases pass. Independent review found no reachable
issues and its regression tests pass under race. The llama/Strata working-mapper
and configured-capability contract is frozen in `docs/go-llama-reasoning-mapper-contract.md`.
Its typed literal mapper, narrow native exception, reverse local effort mapping
and truthful configured facts are integrated. Root fixed engine-token whitespace
and migrated five superseded fixtures against stable-source goldens. Full race,
vet, runner checks, and 452/452 external cases pass. Independent review found no
reachable bugs and its regression suite passes under race. Gemini-ingress typed
reasoning controls are frozen in `docs/go-gemini-request-reasoning-contract.md`;
the source-to-shared-planner runtime unit is integrated with 25 independent
contracts. All 477 external cases, 78 runner tests, full race and vet pass;
independent review found no reachable issues and its regressions pass under race.
The bearer compatibility contract is frozen for one complete keyless F1-F8
admission unit. Anthropic effort is deliberately diagnosed as unsupported loss;
no adapter budget/model-name approximation is invented. Existing session/header
isolation stays active independently of the compatibility flag. Cache-restored runtime
stays unknown until a live probe; bearer admission is the next runtime unit and
other reasoning mappings remain deferred.
Full M4 parity remains incomplete.
The accepted baseline passes 477 external cases plus 78 runner units; the
runner remains the source of truth for totals.

Milestone 5 — tool expansion (reviewed harness-native tool matrix per ingress×destination;
one opt-in search backend with fake-service conformance: filters, backend errors, duplicate call
IDs, mixed ownership, loop exhaustion, size limits, cancellation, cumulative/citation usage).
Acceptance: matrix cases + search continuation/streaming/failure checks, all offline.

Milestone 6 — cutover (harness smoke checks for pi/Muse/Cline/Antigravity flows; installable
binaries for declared platforms; documented rollback to Python; Python stays production until a
selected deployment's complete harness workflows pass). Acceptance: smoke checklist + release
artifacts + rollback doc. No full-rewrite claims before then.

## Notes

- Raw listener admission is implemented here (HTTP/1 socket scope with distinct handler/gens semaphores; best-effort synchronous 500ms bounded 503 with empty shape before endpoint known). Handler-level 503 selects the ingress envelope by path.
- Anthropic→Chat bridge is routed here (`anthropic_to_chat` disposition with
  commitment-aware SSE; valid finish + terminal usage + `[DONE]` ends the
  reverse stream without waiting for EOF, trailing bytes in the same
  response body ignored, upstream body closed).
