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

Milestones 3–6: native slice in progress here (see below); remainder later work.

Milestone-3 native slice (this worktree, 6fd0cb3 + focused commits):

- [x] Native Responses ingress (passthrough incl. stateful fields, subresource 404s, alias RawMessage rewrite)
- [x] Native Anthropic Messages ingress (passthrough, alias RawMessage rewrite, cross-dialect 400 pre-I/O)
- [x] Native Gemini ingress (model+method URL routing/escaping, alt=sse allowlist + key auth-only, body model/stream rejection, 404/501 methods, JSON-array + SSE opaque streams)
- [x] count_tokens passthrough (Anthropic-only: explicit `true` or exact first-party automatic supported, explicit `false` disables, undeclared non-first-party 400; no generation slot, 64KiB input_tokens validation, no estimate)
- [x] Shared seam dispatchNativeOrTranslated (Chat↔Anthropic both bridges routed)
- [x] Ingress-native errors (OpenAI/Anthropic/google.rpc.Status shapes) + auth across all endpoints
- [x] Wire/runtime tests (server + transport incl. race) + conformance cases (runner is source of count, 47 cases; see `go/conformance/run.py --list`)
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
  recovered; go test -race + conformance green (runner is source of count, 47 cases).
- [ ] Milestone-3 remaining 8 cross pairs, then milestones 4-6 per plan.md roadmap
  (native four paths + four-bridge Chat↔Anthropic / Chat↔Responses matrix done;
  count_tokens + raw admission implemented; reverse terminal fix d857118
  integrated as above).

Milestones 3–6: native slice + both Chat↔Anthropic bridges + both
Chat↔Responses bridges done (server routing in
`go/internal/server/{chat_to_responses,responses_to_chat}.go` + tests;
26 `responses_to_chat_*` / `chat_to_responses_*` cases: 22 green, 4 known
protocol-codec dependencies documented in plan.md (empty `annotations`,
reasoning-token scalar, state-refusal code x2 — codec agent 444f8a1b owns
the fixes; server layer verified green beneath them); 7 recorded Python
baseline divergences where Go is correct per the design (fabricated
`completed`/`[DONE]`, raw 500+traceback+secret, equivalent
instructions-vs-input-item wire form); 8 cross pairs + operational
parity + tools + cutover remain (see plan.md).
