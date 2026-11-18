# Finish the Go rewrite

The runtime at `810ef10` passes all 606 HTTP conformance cases. Build, vet,
and the twelve-package race suite pass. The follow-up search budget fix at
`6d59b1a` passes the focused race tests. The conformance runner has 78 passing
self-tests.
The user requested completion on 2026-11-18. Historical slice evidence remains
in `todo.md`; the current work is tracked here and in
[`go-rewrite-completion-gates.md`](../docs/go-rewrite-completion-gates.md).

## Operational and request coverage

- [x] All four complete-response and streaming source rows use shared typed IR.
- [x] Keyless bearer compatibility F1–F8 is independently accepted.
- [x] Inventory remaining operational, tool and release requirements from source.
- [x] Finish cached Gemini model resources, Muse catalogs and listing aliases.
  Twelve independent HTTP cases plus root context/null and trailing-path fixes
  pass; independent actual-HTTP review is integrated and race-clean.
- [x] Carry Anthropic disabled thinking through the shared reasoning planner.
  Fifteen independent HTTP cases and four-package review regressions pass;
  malformed-input guards and other-destination policy remain explicit.
- [ ] Complete the remaining reviewed request reasoning and media conversions;
  keep private state and unsupported wire semantics explicit.
  Chat and Gemini translate user inline images in both directions. Replayed
  model images are diagnosed as losses. Gemini audio and PDF inputs translate
  to Chat. Anthropic enabled-thinking budgets translate to confirmed llama.cpp
  Chat routes and to Gemini routes with a trusted native budget capability.
  Chat and Responses named effort translate to Gemini's explicitly supported
  thinking levels. Remaining reviewed image and PDF destinations are in progress.
- [x] Complete TOML/JSON and explicit CLI environment loading, config aliases,
  supplied-value validation and key overrides. Independent config/CLI review
  found no reachable issues; regressions pass under race detection.
- [x] Publish explicit llama fallback and per-model limit overrides. The HTTP
  listing case verifies precedence and provenance, and independent review
  verified snapshot and cache behavior.
- [x] Verify exact token counting and diagnostics admission. Existing transport
  and HTTP tests cover explicit disable, undeclared providers, invalid upstream
  counts, and diagnostics authorization and redaction.

## Tool coverage

- [x] Review a shared reversible tool-plan design with closed semantic types.
- [x] Restore namespace identities across definitions, history, choices,
  returned calls and streams. Fifteen HTTP cases cover the three foreign
  backends, including Gemini SSE and array framing, and native passthrough.
- [x] Implement custom/freeform tool codecs with explicit grammar losses.
  Chat to Responses now carries native custom definitions, grammars, calls and
  results. Complete and streamed HTTP cases pass, including truncation before
  a call is complete. The reviewed path preserves mixed call order and rejects
  mismatched or unsolicited custom calls using the request's tool bindings.
  Responses ingress emulation covers Chat, Anthropic, and Gemini, including
  namespaced custom calls. It reports approximation and validates exact string
  restoration. Chat ingress emulation to Anthropic and Gemini passes HTTP
  tests. The review regression covers name collisions in both history orders.
- [x] Verify the finite versioned and hosted tool boundary matrix.
  Twenty-six HTTP cases cover native forwarding and strict and lossy pre-I/O
  refusal for eight tool contracts, plus translated refusal for an unknown
  editor version. [Tool matrix](../docs/g9-g10-tool-boundary-matrix.md)
- [x] Implement one explicitly bound search backend, bounded continuation,
  usage aggregation, real-result provenance and source-facing streaming.
  Both reply modes pass fake-service tests for binding, continuation, usage,
  and citations. The streamed path also proves early delivery and upstream
  closure after the terminal marker. Independent review covers deadline expiry,
  invalid first events, and a valid empty final answer.

## Release and acceptance

- [x] Commit reproducible Linux/macOS archives, checksums, upstream notices,
  a dummy config, extracted-binary CLI/HTTP/auth/shutdown smoke checks and CI.
  All four targets cross-compile. Linux amd64 smoke and repeated-build byte
  equality pass; other target runtime checks await CI. No live cutover claim.
- [ ] Run the full offline protocol/harness contract and failure matrix after
  the remaining runtime changes, with independent reviews and race checks.
- [x] Document configuration migration, isolated staging, and rollback.
- [ ] Record actual deployment/harness acceptance separately. Real provider
  credentials, launcher availability and paid generations require concrete
  deployment authorization. Offline checks do not imply a live cutover.

No PR, push, service replacement or production cutover is implied by a local
completion commit. Existing Python entry points and private configuration stay
available throughout the migration.
