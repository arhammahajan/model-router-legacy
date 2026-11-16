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

Milestones 3–6: not started (later work).
