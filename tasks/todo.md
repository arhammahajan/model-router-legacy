# Go Rewrite — Todo (Milestones 1 & 2)

- [x] Slice 1: scaffold (`go/` module, CLI, /livez, /readyz)
- [x] Slice 2: config subset (parse/validate/reject-unsupported)
- [x] Slice 3: typed IR + Chat→Anthropic request translation (text + function tools, strict/lossy)
- [x] Slice 4: Anthropic response translation JSON + SSE (typed stream state, bounds, truncation)
- [x] Slice 5: native Chat→Chat scaffold (unknown-field preservation)
- [x] Slice 6: transport + server hardening (auth, credentials, deadline, bounds, capacity, redirects, commit errors)
- [x] Slice 7: conformance runner + initial cases vs Python baseline, then vs Go
- [x] Slice 8: docs (`go/README.md`: commands, supported subset, behavior changes, unsupported)
- [x] Review corrections (92f27e8 follow-up): native RawMessage alias rewrite;
  provider/absolute deadlines from handler entry, stream-context lifetime,
  GetBody nil, 504 precommit, truncated-body no-retry; header isolation
  (Connection-nominated, dialect opt-ins, session/idempotency, auth scrub),
  response filtering, gzip decode/refuse, sanitized translated errors;
  bounded drain + forced close + idle-pool close with shutdown test; write
  deadlines, flush-error cancel, keepalive reset, handler-level admission
  note + idle/header bounds; runner tempdir/exact-max/env isolation + 7 new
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
- [x] Standard Anthropic usage regression reviewed/verified (6086653):
  start/complete/delta input/output/cache scalars, cumulative output
  authority, unmapped-member refusal, `chat_sse_standard_usage` case.
  Raw listener-level connection admission remains unimplemented
  (handler-level `max_connections` only). Not a full rewrite claim:
  milestones 3–6 still later work.

Milestone 3 is partially complete; see the implemented matrix and remaining work below.

Milestone-3 native slice (this worktree, 6fd0cb3 + focused commits):

- [x] Native Responses ingress (passthrough incl. stateful fields, subresource 404s, alias RawMessage rewrite)
- [x] Native Anthropic Messages ingress (passthrough, alias RawMessage rewrite, cross-dialect 400 pre-I/O)
- [x] Native Gemini ingress (model+method URL routing/escaping, alt=sse allowlist + key auth-only, body model/stream rejection, 404/501 methods, JSON-array + SSE opaque streams)
- [x] count_tokens passthrough (Anthropic-only: explicit `true` or exact first-party automatic supported, explicit `false` disables, undeclared non-first-party 400; no generation slot, 64KiB input_tokens validation, no estimate)
- [x] Shared dispatch routes Chat↔Anthropic, Chat↔Responses and
  Anthropic↔Responses (six bridges; this worktree adds the last two via
  `dispatchNativeOrTranslated` + `serveResponsesToAnthropic` /
  `serveAnthropicToResponses`, reusing the shared downstream committers,
  echo and error helpers with no duplicated committer types)
- [x] Ingress-native errors (OpenAI/Anthropic/google.rpc.Status shapes) + auth across all endpoints
- [x] Wire/runtime tests (server + transport incl. race) + conformance cases (runner is source of count, all 92 cases pass; see `go/conformance/run.py --list`)
- [x] Raw listener admission integrated (f3fc9a9): HTTP/1 socket scope,
  distinct handler (`conns`) vs generation (`gens`) semaphores, best-effort
  synchronous minimal 503 with 500ms bounded write documented as limitation
  (empty shape before endpoint known; handler 503 selects ingress envelope).
- [x] Reverse Anthropic->Chat codec routing integrated (`anthropic_to_chat`
  disposition with commitment-aware SSE; protocol corrections 1b77537
  integrated, no pending string-choice/top_k/thinking/cache failures;
  reverse terminal fix d857118 integrated: valid finish + terminal usage +
  `[DONE]` ends the reverse stream without waiting for EOF, trailing bytes in
  the same response body ignored, upstream body closed)
- [x] Focused review corrections (this worktree): Gemini EscapedPath
  single-decode (literal %2F alias vs slash alias, encoded-slash once,
  traversal/query encodings cannot escape, plain / and : preserved; matches
  Python urlsplit path + single unquote); handler 503 selects
  Anthropic/Gemini/OpenAI envelope by endpoint prefix without parsing bodies
  (raw-listener 503 stays empty); count_tokens bypass proven under held gens
  with no generation-endpoint call, unsupported count takes no slot, slots
  recovered; go test -race + conformance green (runner is source of count, 73 cases).
- [x] Chat↔Gemini integration verified: 108/112 Go conformance cases, 53
  runner unit tests, fresh Go race tests, build, vet and formatting pass.
  The 4 remaining failures are case-vs-codec/brief conflicts owned outside
  the server bridge (recorded in `go/README.md`, not server defects):
  `chat_to_gemini_malformed` error code (pending codec worker a995ad7
  source-validation), `chat_to_gemini_tools` tool-result response shape
  (reviewed codec pins verbatim `response.output`), `gemini_to_chat_text`
  `modelVersion` (bridge restores the public name per design), and
  `gemini_to_chat_late_unsupported` (bridge returns 200 +
  `MALFORMED_FUNCTION_CALL` per the official finish contract, not 502).
  All 20 new `chat_to_gemini_*` / `gemini_to_chat_*` cases otherwise pass.
  Focused server tests cover wire JSON/SSE/array text/functions/ordered
  parallel calls/large-integer exactness and tool-result preservation,
  aliases/escaping/query capture with credential isolation, strict refusal
  with 0 requests, lossy header, state refusal, pre-commit provider 504,
  early-invalid 502, post-commit truncation/array-failure framing, SSE
  `data:` model-text `event: error` framing guards, valid-terminal prompt
  return with slot recovery, flush-failure cancel with slot reclaim, empty
  `{}` tool args, stable ordered parallel calls, no fake Gemini STOP and no
  Chat `[DONE]`. Pending independent-conformance worker 9c101609 owns the
  query/SSE/array-integrity case strengthening; its SHA is required before
  its notes become final truth.
- [ ] Milestone-3 remaining 4 Gemini cross pairs (Responses↔Gemini,
  Anthropic↔Gemini in both directions), then milestones 4–6 per plan.md
  roadmap (native four paths + eight-bridge Chat↔Anthropic /
  Chat↔Responses / Anthropic↔Responses / Chat↔Gemini matrix done;
  count_tokens + raw admission implemented; reverse terminal fix d857118
  integrated as above).

Four native paths and eight cross-dialect directions are implemented.
Four Gemini cross-dialect directions (Gemini↔Anthropic/Responses),
operational parity, expanded tools and cutover remain unfinished; see
plan.md. Milestone 3 is not complete and Python remains the production
baseline: ordinary function tools only, no media/reasoning variants,
no opaque IDs/signatures, no thought controls.

- [x] Responses↔Chat integration verified: all 73 Go conformance cases,
  23 runner unit tests, fresh race tests, build, vet and formatting pass.
  Exact Chat tool-result content is preserved across both translation
  destinations; the regression covers empty and Unicode content.

Four native paths and eight cross-dialect directions are implemented.
Four Gemini cross-dialect directions (Gemini↔Responses, Gemini↔Anthropic),
operational parity, expanded tools and cutover remain unfinished; see
plan.md. Milestone 3 is not complete and Python remains the production
baseline.

- [x] Anthropic↔Responses integration verified: all 92 Go conformance cases,
  53 runner unit tests, fresh race tests, build, vet and formatting pass.
  All 19 new `anthropic_to_responses_*` / `responses_to_anthropic_*` cases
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
