# Finish the Go rewrite

The runtime at `a482605` passes the 580-case HTTP suite. The executable
admission test synchronization at `959fd56` passes the twelve-package race
suite. Build and vet pass, and the conformance runner has 78 passing self-tests.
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
  model images are diagnosed as losses. Anthropic enabled-thinking budgets translate to
  confirmed llama.cpp Chat routes and to Gemini routes with a trusted native
  numeric budget capability. The Gemini-to-Chat audio and PDF bridge is in progress.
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
- [ ] Verify the finite versioned/native/hosted tool matrix; no harness actions
  execute in the router, and unknown versions remain explicit refusals.
  HTTP cases cover native forwarding and pre-I/O bridge refusal for Anthropic
  `bash_20250124`, Responses `web_search_preview`, and Gemini `googleSearch`.
- [ ] Implement one explicitly bound search backend, bounded continuation,
  usage aggregation, real-result provenance and source-facing streaming.
  The complete Responses-to-Chat path passes fake-service tests for binding,
  continuation, usage, and citations. The independent complete-path review
  passes. Source-facing streaming is in progress.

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
