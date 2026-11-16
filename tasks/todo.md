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

Milestones 3–6: not started (later work).
