# Go Rewrite — Todo (Milestones 1 & 2)

Architecture correction (priority before further feature expansion):

- [x] Replace pair-owned response parsing and stream state machines with
  shared typed response/event IR: one upstream decoder and one client encoder
  per dialect, with explicit destination representability checks. Requests
  use `Generation`; all response/event rows now meet design §§6/8.
  Keep pairwise conformance tests, migrate callers, and delete replaced logic.
  All four source rows and target encoders are integrated and independently
  audited. The chronological acceptance entries below record the migration.
- [x] Independent Chat-source complete-response migration baseline: all
  three target encoders covered for zero/audio/reasoning accounting and long
  opaque IDs. Root fixed the Responses JSON call-ID/name validation mixup.
  Full external suite 222/222, runner units 78/78, six-package race suite pass.
- [x] First runtime cutover: complete Chat-source responses decode once into
  `Response`, then use typed target encoders for Anthropic, Responses, and Gemini.
  Replaced pair-owned JSON parsers removed; compatibility wrappers contain only
  decode+encode selection. Merged stream foundation includes reviewed terminal
  finalization fixes but has no runtime stream callers yet. Full 222-case suite,
  78 runner tests, build/vet/formatting, and six-package race suite pass.
- [x] Reusable target encoders for all four dialects: ordered content,
  provenance-aware cache accounting, scalar reasoning, and bounded opaque
  identities. Anthropic `stop_sequence` retains its reviewed Responses refusal.
  Merged acceptance: 222/222 external cases, 78 runner tests, six-package race suite.
- [x] Anthropic source-row runtime cutover: all three JSON targets use the
  shared decoder and target encoders; replaced pair-owned parsing is deleted.
  Complete tool inputs require objects; Anthropic-to-Gemini name validation
  remains enforced. Full 222-case conformance and six-package race suite pass.
- [x] Gemini and Responses complete-response runtime cutovers: all four
  source rows now use shared IR target encoders and delete replaced pair logic.
  Gemini compatibility metadata has explicit provider/router provenance.
  Combined six-package race suite, 222 external cases, and 78 runner tests pass.
- [x] Independent review of the combined complete-response cutovers:
  executable cross-product probes integrated; root fixed the Chat unknown-finish
  diagnostic leak and deleted unused complete-only Gemini types. Reviewed
  Responses-to-Anthropic filter and empty-output mappings are accepted.
- [x] Shared JSON-array framing delivers each complete object immediately,
  with a separate bare close frame gating terminal success. Bounds, truncation,
  separator checks, and no-overread regressions pass; six-package race suite green.
- [x] Shared Chat event source codec reviewed and integrated: canonical empty args counted, unknown finish diagnostics value-free,
  malformed calls carried as typed facts, optional logical indices explicit.
  Root tightened index ownership and malformed-state finality; race suite passes.
- [x] Independent Chat-source stream contracts integrated: 12 new fixtures
  replay identical usage/tools/reasoning scripts across three targets. Local
  contracts now all pass, including the opaque call-ID regression after the
  Anthropic cutover. No acceptance assertion was weakened.
- [x] First runtime stream cutover: Chat upstream to Responses client uses the
  shared source decoder/pipeline and reusable Responses event encoder. Replaced
  pair-owned source parsing is deleted. Root fixed precommit terminal validation
  and summary provenance. Server tests remain unchanged.
- [x] Remaining Chat-source target cutovers: reusable Anthropic and Gemini
  event encoders integrated; replaced source parsing and dead policy copies
  removed. Root fixed duplicate block stops, invalid initial-accounting fallback,
  and hard-coded Gemini source provenance. Full race suite and 234/234 external
  cases pass; runner units 78/78.
- [x] Independent Chat-source streaming cutover review accepted with no
  findings; cross-target name policy, opaque IDs, and Abort-idempotency
  regressions integrated and verified with race detection.
- [x] Harden pending Chat tool identities before BlockOpen/lifecycle validation;
  incomplete IDs/names now have a separate bounded retention budget.
- [x] Stage shared Anthropic source decoder and reusable Chat target encoder.
  Preserve omitted Anthropic model metadata; root enforces the message_delta
  content-phase boundary. Runtime callers migrated in the following cutover.
- [x] Integrate staged Responses source boundary/lineage corrections: validate
  created cores, done payloads, raw terminal item IDs/positions, canonical empty
  args, pending IDs, and unchanged per-item terminal status.
- [x] Preserve late Responses model reporting through typed ResponseModelEvent;
  all four target encoders update metadata without another wire frame. Absent
  created-model metadata remains truthful; complete-wire validation stays strict.
- [x] Record the Gemini source-stream metadata/framing contract; implementation
  staged with explicit provider-versus-router identity origins and typed late
  provider identity reporting. No Gemini runtime source callers migrated yet.
- [x] Independent Gemini source review found no functional blockers; integrated
  executable origin, collision, bounds, terminal, framing, and write-stop probes.
- [x] Flush the validated shared Chat encoder start immediately; the main race
  suite and the held Anthropic cutover's upstream-close/flush regression pass.
- [x] Anthropic-source runtime streams use shared framing, source decoder,
  pipeline, and target encoders; replaced pair-owned stream state is deleted.
  Gemini tools release promptly at block close with mixed-block order barriers;
  closed empty text blocks cannot delay calls. Existing delivery/order assertions
  pass, along with the full race suite and 234 conformance cases.
- [x] Independent Anthropic-source stream review found no blockers; integrate
  its early-tool, sticky-flush-failure, and zero-wire model-update regressions.
- [x] Responses-source runtime streams use the shared pipeline and target
  encoders; replaced pair-owned parsing/state is deleted. Review fixed the real
  whitespace-only argument regression with numeric-preserving canonical compare;
  corrected incomplete fixture lifecycles retain their behavior assertions.
- [x] Gemini runtime streams now use shared source framing/decoder, pipeline,
  and target encoders. Replaced pair-owned parsing/state is deleted. Restore
  reported initial usage via InitialUsage; never borrow it for terminal totals.
  Empty Responses output stays [] without invented message lifecycle events.
- [x] Final independent cross-row runtime/architecture audit accepted: all four
  complete and stream source rows use shared IR, and native bypass is unchanged.
  Audit regressions integrated; obsolete pair validation/args/framing helpers
  and their dead sort helper removed. Operational parity work can resume.
- [x] M4 portable legacy provider headers/default adapter: implementation and
  eleven independent contracts integrated. Legacy headers affect translation
  only, preserve native behavior, and use the shared transport emission seam.
  Full race suite, vet, 245/245 external cases, and 78 runner units pass.
- [x] Independent review of the legacy header config/transport/snapshot boundary
  accepted with no findings; adversarial config and transport probes integrated
  and verified with race detection.
- [x] Redundant legacy endpoint/timeout aliases and nine independent contracts
  integrated. One pure URL derivation serves config comparison and transport;
  aliases create no second runtime state. Divergent values fail startup.
  Full seven-package race suite, vet, 254/254 external cases, and 78 runner units pass.
- [x] Independent endpoint-alias review accepted with no functional findings;
  conservative URL, timeout, token-count, and custom-prefix wire probes integrated.
- [x] Catalog refresh/publication contract reviewed: immutable static-owned
  publication, stale-route retention, bounded cancellable startup/refresh,
  network-free reads, and deferred enrichment/persistence are explicit.
- [x] Portable catalog regex gate integrated. Root cross-language probes caught
  leading-zero repeat bounds that Python repeats and Go treats literally;
  reject them and preserve canonical zero bounds. Eight-package race suite passes.
- [x] Independent portable-regex review found no new drift in bounded
  cross-language probes; six adversarial regressions integrated and verified.
- [x] Catalog-only implementation and 21 independent contracts integrated:
  complete immutable publication, explicit/alias reservation, mapped/unmapped
  routing, cached readiness/listing, bounded fetch and stale retention.
  Root fixed shutdown, cancellation, parsing, config-null/whitespace/error
  boundaries and Gemini's unmapped error; full nine-package race suite passes.
- [x] Combined catalog acceptance: 275/275 external cases and 78 runner tests.
- [x] Independent catalog snapshot/fetch/lifecycle review integrated. Its one
  routing finding is fixed: dynamic upstream IDs use exact Python stripping,
  reject blanks before upstream I/O, and retain embedded path segments.
- [x] Llama-only discovery contract reviewed and corrected against source:
  all valid router rows publish, existing lossy policy and trusted provider
  headers carry through, unsupported limit knobs reject, and aliases add no
  listing rows. Typed per-server states distinguish initial failure, successful
  empty discovery, and stale retained routes.
- [x] Implement llama discovery and transactional catalog+llama publication;
  implementation and 23 independent external contracts are integrated.
  First combined external run passes 298/298; root corrected losing-row alias
  publication, case-insensitive header precedence, fleet deadline races, and
  retained worker state on rejected publication. Generated provider names also
  preserve escaped URL spelling. Independent boundary review and its regression
  tests are integrated; full nine-package race tests pass.
- [x] Freeze discovery-persistence contract against source and trusted registry
  layers. Contract corrections are reviewed: route-only v2, one atomic restore,
  coherent original timestamps, single-writer saves, safe route strings, and
  bounded process handoff around uninterruptible filesystem calls.
- [x] Implement reviewed persistence and independent restart/CLI contracts;
  implementation and eight independent CLI groups are integrated and passing.
  Root fixed writer/Close lifecycle, unified bounded restore, and normalized
  aliases in full public-name order. Independent security review regressions
  are integrated: strict UTF-8/UTF-16 and credential-pattern/encoded-secret
  admission are corrected. Final independent lifecycle regressions are integrated
  with no additional findings; full nine-package race suite, 298/298 external
  cases, and 78 runner units pass. No full M4 or production claim.
- [x] Freeze operational diagnostics/readiness/CLI read-path parity contract:
  source corrections and final typed attempt/clock/redaction ownership reviewed.
  No frozen ages, duplicate status stores, or invented capability facts.
- [x] Implement operational read paths and independent HTTP/CLI contracts:
  13 HTTP cases, ten CLI groups, and seven explicit readiness migrations pass.
  Independent review regressions plus root busy-scheduler/source-count/UTF-8
  regressions are integrated and fixed. Full ten-package race suite, 311/311
  external cases, and 78 runner units pass. Liveness/upstream-health unchanged.
- [x] Freeze explicit per-route dialect override contract against source,
  dispatch, provider credentials, endpoint aliases, and token-count policy;
  effective destination is separate from provider-owned credential selection.
- [x] Implement per-route dialect overrides and independent wire contracts;
  implementation and thirty independent fixtures are integrated. Full
  ten-package race suite, vet, formatting, 341/341 external cases, and 78 runner
  units pass. Two independent fixture inconsistencies were corrected with
  usage and alias assertions preserved. Independent review found no issues;
  its dispatch/auth/session/count/alias/digest/snapshot regressions are
  integrated and race-clean. No full M4 claim yet.
- [x] Freeze bearer session compatibility against source authentication,
  session identity, body consumption, and effort-forwarding semantics;
  source endpoint/token-case/key/hash/precedence corrections are reviewed.
  Root selected capability-first sequencing: raw metadata cannot authorize
  effort; no unused compatibility runtime behind a rejected flag.
- [x] Freeze trusted capability facts, sparse overrides, and canonical model
  contract read paths. First acceptance unit delivers a working listing,
  unknown upstream facts, validated overrides, and snapshot freshness together;
  conflict evidence remains visible and raw metadata.router is never trusted.
- [x] Implement canonical capability listing and independent HTTP contracts;
  closed semantic types, snapshot-owned overrides, 18 independent fixtures,
  and root empty-list regression are integrated. Independent review has no
  unresolved findings. Final 360/360 external cases, 78 runner units, full
  eleven-package race suite, vet, and formatting pass. Source acquisition
  and typed effort mapping are separate followups; bearer compatibility stays
  startup-rejected until its full enabled path is supported and reviewed.
- [x] Freeze reviewed catalog capability acquisition and provenance contract:
  explicit source opt-in, exact-ID/dialect gates, immutable bundled evidence,
  independent review TTL, original availability timestamps, route-only cache.
- [x] Implement reviewed catalog acquisition and independent HTTP contracts;
  implementation, 16 independent fixtures, and review regressions are accepted.
  Root fixed latent null-limit admission without inventing observed provenance.
  Final 376/376 external cases, 78 runner units, full eleven-package race suite,
  vet, and formatting pass. Review
  timestamps use Go epoch seconds rather than Python's bundled ISO string,
  preserving the instant/TTL. Llama acquisition and effort admission remain separate.
- [x] Freeze truthful llama capability observations and effort prerequisites:
  closed cross-package observations, mode-gated props, empty-vs-missing lists,
  exact reported/inferred limits, special defaults, and source provenance.
  Upstream native-control evidence is distinct from Go effort conversion.
- [x] Implement observed llama capability acquisition and independent HTTP
  contracts; implementation, 23 independent fixtures, and review regressions
  are accepted. Root fixed compilation/test setup and flat default provenance;
  the migrated fixture retains unknown mapper claims, and negative effort
  suppression retains reported provenance. Final 399/399 external cases,
  78 runner units, full eleven-package race suite, vet, and formatting pass.
  Configured effort maps, fallback/limit overrides, and bearer admission remain deferred.
- [x] Freeze typed request reasoning controls and exact loss-planning contract
  (`docs/go-request-reasoning-contract.md`): closed controls, typed target plans,
  same-snapshot capabilities; native passthrough and private output-state refusals stay unchanged.
- [x] Integrate the first request-reasoning vertical: Chat -> Responses named
  effort, canonical capability checks, exact wire emission, and replaced-loss deletion.
  Thirteen independent wire contracts integrated; full race (11 packages), vet,
  78 runner units, and 412/412 external cases pass. Independent review found no
  reachable bugs; its regression tests pass against the shared-selector cleanup.

- [x] Integrate named Responses effort to ordinary Chat destinations through the
  shared request planner. Twenty independent contracts integrated; root corrected
  malformed inner-member error codes with a RED-to-GREEN regression. Full race
  (11 packages), vet, 78 runner units, and 432/432 external cases pass. Root also
  corrected the injection fixture to assert Responses usage names. Independent
  review found no reachable issues; its regressions pass under race against the
  integrated tree. Summaries, generated llama reasoning, and native paths retain
  existing behavior.

- [x] Freeze the working llama/Strata reasoning mapper and configured-capability
  contract: native null/setdefault/consume goldens, server-wide engine identity,
  mode-independent identity vs per-model props, and unknown cache-restored runtime.
- [x] Integrate the shared literal mapper, native generated-provider exception,
  reverse local effort cutover, and matching configured facts. Root fixed Python
  engine-token whitespace and made both paths consume the shared literal mapper.
  Five superseded capability fixtures migrated from stable-source goldens with
  negative evidence retained; 20 independent mapper contracts integrated. Full
  race (11 packages), vet, 78 runner units, and 452/452 external cases pass;
  independent review found no reachable bugs and its regressions pass under race.
  Unknown-runtime refusal and bearer compatibility remain blocked.

- [x] Freeze Gemini-ingress reasoning controls: -1/UNSPECIFIED decode directly
  to absence, explicit budgets use budget gates, and unknown cached runtime
  retains Gemini strict-loss/lossy-drop policy. XHIGH source-grammar fix declared.
- [x] Integrate Gemini source levels/Off/explicit budgets through the shared
  planner for Chat/Responses and known local Chat targets. Twenty-five independent
  contracts integrated. Root closed the level-constructor vocabulary and absent
  origin; regressions proved RED-to-GREEN. All 477 external cases, 78 runner
  units, full 11-package race suite, and vet pass; budget-bound mutation killed.
  Independent review found no reachable issues; regressions pass under race.
  Native Gemini, Anthropic valid-control policy,
  and bearer startup rejection remain unchanged.

- [x] Close the bearer compatibility contract: F1-F8 keyless admission, raw JSON
  canonical ACP hash goldens, carrier origin/alias rules, fallback precedence, and
  preserved Go no-policy header isolation. Anthropic effort is an explicit
  unsupported dropped loss, not adapter-conversion parity.
- [x] Implement complete keyless bearer compatibility and 41 independent
  contracts in one flag-admission unit. Keyed ingress still rejects the flag;
  disabled behavior, provider credentials, and session emission stay unchanged.
  Root regressions fix null-system merging and marked content-shape validation;
  ACP canonical hashing streams through bounded storage; marked system merges
  preserve surrogate code units and exact unrelated numbers. Full 518-case
  external suite, 78 runner units, full eleven-package race suite, vet, and
  formatting pass. Independent runtime review found no reachable F1-F8 bugs;
  its five-package adversarial regressions are integrated and race-clean.

- [x] Slice 1: scaffold (`go/` module, CLI, /livez, /readyz)
- [x] Slice 2: config subset (parse/validate/reject-unsupported)
- [x] Slice 3: typed IR + Chat→Anthropic request translation (text + function tools, strict/lossy)
- [x] Slice 4: Anthropic response translation JSON + SSE (typed stream state, bounds, truncation)
- [x] Slice 5: native Chat→Chat scaffold (unknown-field preservation)
- [x] Slice 6: transport + server hardening (auth, credentials, deadline, bounds, capacity, redirects, commit errors)
- [x] Slice 7: conformance runner + initial cases vs Python baseline, then vs Go
- [x] Slice 8: docs (`go/README.md`: commands, supported subset, behavior changes, unsupported)
- [x] Review corrections: native RawMessage alias rewrite;
  provider/absolute deadlines from handler entry, stream-context lifetime,
  GetBody nil, 504 precommit, truncated-body no-retry; header isolation
  (Connection-nominated, dialect opt-ins, session/idempotency, auth scrub),
  response filtering, gzip decode/refuse, sanitized translated errors;
  bounded drain + forced close + idle-pool close with shutdown test; write
  deadlines, flush-error cancel, keepalive reset, handler-level admission
  note + idle/header bounds; runner tempdir/exact-max/env isolation + new
  cases; README/tasks de-scoped (partial milestones 1–2, see Limits).
- [x] Narrow integration review fixes: translated-SSE flush failure is sticky
  (marks writer failed, closes/cancels upstream synchronously, releases the
  generation slot; no goroutine); retained `[[models]]` metadata served on
  `GET /v1/models` without float round-trip; per-attempt timeout during body
  read is terminal 504 (never retried), truncated/oversize bodies stay 502;
  raw+decompressed caps explicit with consistent max semantics; Retry-After
  seconds saturate instead of overflowing; `bearer_session_compat=true`,
  per-route dialect overrides and `enabled = false` rejected/documented;
  runner subprocesses hermetic per-case HOME/XDG_CONFIG_HOME (concurrent-safe,
  shared nothing); README counts de-hardcoded (runner is source of truth).
- [x] Standard Anthropic usage regression reviewed/verified:
  start/complete/delta input/output/cache scalars, cumulative output
  authority, unmapped-member refusal. Raw listener-level connection admission
  remains unimplemented at that point (handler-level `max_connections` only).
  Not a full rewrite claim: milestones 3–6 still later work.

Milestone 3 is routed for the claimed ordinary text/function-tools scope; see the implemented matrix below.

Milestone-3 native slice (this worktree):

- [x] Native Responses ingress (passthrough incl. stateful fields, subresource 404s, alias RawMessage rewrite)
- [x] Native Anthropic Messages ingress (passthrough, alias RawMessage rewrite, cross-dialect 400 pre-I/O)
- [x] Native Gemini ingress (model+method URL routing/escaping, alt=sse allowlist + key auth-only, body model/stream rejection, 404/501 methods, JSON-array + SSE opaque streams)
- [x] count_tokens passthrough (Anthropic-only: explicit `true` or exact first-party automatic supported, explicit `false` disables, undeclared non-first-party 400; no generation slot, 64KiB input_tokens validation, no estimate)
- [x] Shared dispatch routes Chat↔Anthropic, Chat↔Responses,
  Anthropic↔Responses, Chat↔Gemini, Responses↔Gemini, and Anthropic↔Gemini
  (twelve bridges via
  `dispatchNativeOrTranslated`, reusing the shared downstream committers,
  echo and error helpers with no duplicated committer types)
- [x] Ingress-native errors (OpenAI/Anthropic/google.rpc.Status shapes) + auth across all endpoints
- [x] Wire/runtime tests (server + transport incl. race) + conformance cases (runner is source of count; 173/173 pass)
- [x] Raw listener admission integrated: HTTP/1 socket scope,
  distinct handler (`conns`) vs generation (`gens`) semaphores, best-effort
  synchronous minimal 503 with 500ms bounded write documented as limitation
  (empty shape before endpoint known; handler 503 selects ingress envelope).
- [x] Reverse Anthropic→Chat codec routing integrated
  (`anthropic_to_chat` disposition with commitment-aware SSE; valid finish +
  terminal usage + `[DONE]` ends the reverse stream without waiting for EOF,
  trailing bytes in the same response body ignored, upstream body closed)
- [x] Focused review corrections: Gemini EscapedPath
  single-decode (literal %2F alias vs slash alias, encoded-slash once,
  traversal/query encodings cannot escape, plain / and : preserved; matches
  Python urlsplit path + single unquote); handler 503 selects
  Anthropic/Gemini/OpenAI envelope by endpoint prefix without parsing bodies
  (raw-listener 503 stays empty); count_tokens bypass proven under held gens
  with no generation-endpoint call, unsupported count takes no slot, slots
  recovered; go test -race + conformance green (runner is source of count).
- [x] Chat↔Gemini integration verified: 173/173 Go conformance cases, 78
  runner unit tests, fresh Go race tests, build, vet and formatting pass.
  Grounded semantics (see `go/README.md`): supplied opaque call ids
  preserved exactly (empty/oversize 400 in both modes; only missing ids mint
  `gdec-N`/`g2c-call-n` with complete-path reservation and stream
  collision fail-closed; no provider-private signatures invented);
  `FunctionResponse.response` required object with exact string
  `response.output`; narrow `FunctionResponsePart` media union with closed
  enum/string-vs-Part metadata rules (malformed 400 both modes); Chat-source stop ≤ 5
  with explicit-`true` strict diagnosed as loss; Gemini-source over-length
  stopSequences is 400 in both modes before loss planning (no open item); nonzero upstream
  thought/tool-use accounting refused while Chat scalar `reasoning_tokens`
  maps forward to `thoughtsTokenCount`; every terminal carries its own
  usage (SSE returns at finish, array requires `]` without waiting for EOF, Chat downstream
  usage arrives as a separate empty-choices chunk under `include_usage`);
  translated JSON bounded by `max_body_bytes` after translation plus
  frame/argument/aggregate caps; genuine model-malformed args → 200 +
  `MALFORMED_FUNCTION_CALL`, envelope/bound/truncation failures → 502/abort;
  translated responses carry the public model name.
- [x] Milestone-3 final pair routed: Anthropic↔Gemini in both directions
  (commits 223d3a9+ff183b2, corrected codecs 5a5c975, contracts
  2e8f5e3+968143b+cdbfdd3); native four paths + twelve-bridge
  Chat↔Anthropic / Chat↔Responses / Anthropic↔Responses / Chat↔Gemini /
  Responses↔Gemini / Anthropic↔Gemini matrix done for the claimed scope;
  count_tokens + raw admission implemented. Milestones 4–6 per plan.md remain
  later work.

Four native paths and twelve cross-dialect directions are implemented for
the claimed ordinary text/function-tools scope. Operational parity,
expanded tools and cutover remain unfinished; see plan.md. Python remains
the production baseline: ordinary function tools only, no media/reasoning
variants, no opaque provider ids or signatures beyond exact preservation of
supplied call ids, no thought controls. The first M4.1 static-registry slice is
integrated and independently accepted.

- [x] Responses↔Chat integration verified: full Go conformance suite,
  runner unit tests, fresh race tests, build, vet and formatting pass.
  Exact Chat tool-result content is preserved across both translation
  destinations; the regression covers empty and Unicode content.

- [x] Anthropic↔Responses integration verified: full Go conformance suite,
  runner unit tests, fresh race tests, build, vet and formatting pass.
  All `anthropic_to_responses_*` / `responses_to_anthropic_*` cases
  pass. Omitted Anthropic tool strict maps exactly to explicit `false`.
  Shared source decoders apply typed destination policies. Stream review
  covers generation-wide tool identities, payload/event type agreement,
  terminal identities and usage, malformed completion refusal and cache
  overflow. Fixtures include complete upstream message envelopes; exact
  arguments are checked after fragment reassembly.
  Focused server tests cover wire JSON/SSE text/tools/cache/large-integer and
  exact tool-result content, strict refusal with 0 requests, lossy header,
  malformed/state refusal, credential and header isolation, typed pre-commit
  504, early-invalid 502, post-commit truncation/mid-stream failure framing
  with model-text framing guards, valid-terminal prompt return, flush-failure
  cancel with slot reclaim, and no duplicate failure frames.

- [x] Responses↔Gemini integration verified: full Go conformance suite
  (173/173), runner unit tests (78), fresh race tests, build, vet and
  formatting pass. Request loss plan pre-I/O via provider compatibility
  only; `store:false` forced upstream, stateful refs refused. Gemini URL
  owns model/method (`generateContent` / `streamGenerateContent?alt=sse`);
  upstream Content-Type selects SSE vs array decoding; downstream follows
  requested `alt` (SSE data-only vs incremental JSON array, public alias
  preserved). JSON both ways bounded by `max_body_bytes` post-translation;
  Responses downstream reuses validated typed tools/choice echo within
  bounds. Deadlines 504 early / 502 lazy-commit with sticky flush failure
  (close/cancel/slot reclaim). Post-commit: one framed `response.failed`
  (stable id + next seq), Gemini SSE one sanitized error / array unclosed,
  no `[DONE]`/usage repair. Valid terminal returns without EOF; array
  requires `]`. Reasoning: nonzero Gemini thought/tool-use refused;
  Responses scalar maps to `thoughtsTokenCount`, cache inside prompt,
  totals exact; OUTPUT reasoning items refused; shared echo helper
  validates `summary`/`generate_summary`/`context`/`effort` + string `mode`.
  History: Gemini `FunctionResponse.response` object → compact-JSON string
  `output` (never unwrap/parse); reverse keeps the string in
  `response.output`. IDs opaque bounded; stream checks terminal
  id/status/kind/args/hash; Gemini→Responses keeps text→call→text order;
  Responses→Gemini holds pending calls in logical `output_index` order and
  refuses crossing text before reorder; duplicate terminal text fixed.
  JSON response translators follow the upstream→client mapping in
  `go/README.md`. Codec modules stay <700 lines each after the order helper
  extraction.
- [x] Gemini-source `stopSequences` length cap: more than five entries
  returns 400 in both modes before destination loss planning.
- [x] Reviewed Anthropic↔Gemini bridges routed and accepted, including cache
  accounting (exactly once, no invented Gemini write bucket), opaque history
  IDs, blocked-candidate shapes, stream reuse, logical block ordering guards
  (refuse crossed unfinished blocks, no whole-generation buffer), closed
  payload validation and argument bounds. Upstream Gemini streams use
  `alt=sse` with `Content-Type`-selected SSE/array decoding; downstream Gemini
  follows the client `alt` via the shared copy flow. Both JSON directions are
  bounded by `max_body_bytes` post-translation; failures are typed early
  504/502 with lazy commit and dialect-native post-commit framing.
- [x] Thirty independent final-pair external contracts integrated and routed;
  four Anthropic-ingress fixture assertions corrected to use the client
  dialect (text-before-tool order, ingress-dialect shapes). The accepted
  173-case twelve-bridge baseline stays green (runner is source of count).

- [x] M4.1 static snapshot: copied inputs/outputs, one resolver for all
  ingress, disabled names/aliases reserved before dynamic fallback,
  authenticated enabled-only model listing in config order, usable named
  route readiness shared with the offline CLI. Mutation checks prove the
  disabled-route, metadata-isolation and listing-auth regressions.
- [x] Independent external M4.1 acceptance: all 15 new cases pass; full
  external suite 188/188, runner units 78/78, six-package race suite green.
- [x] M4.2 provider session affinity: implementation and 22 independent
  `m4_session_*` contracts integrated; 210/210 total external cases,
  78 runner tests and six-package race suite pass.
  Snapshot copying preserves explicit empty native-source lists. Preserve reviewed header
  precedence, duplicate/value validation, single upstream identity, and
  native-preserved/translated-consumed prompt-cache fallback. Bearer-session
  compatibility remains a separate deferred feature.
- [x] Resolve portable endpoint/timeout alias semantics: accept equivalent values
  only and reject divergent runtime overrides; header migration is separate.
