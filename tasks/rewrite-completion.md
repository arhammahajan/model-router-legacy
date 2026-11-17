# Finish the Go rewrite

Current accepted runtime baseline: 518 external HTTP cases, 78 runner tests,
full eleven-package race suite, build, vet, formatting, and independent reviews.
The user requested completion on 2026-11-18. Historical slice evidence remains
in `todo.md`; the current work is tracked here and in
[`go-rewrite-completion-gates.md`](../docs/go-rewrite-completion-gates.md).

## Operational and request coverage

- [x] All four complete-response and streaming source rows use shared typed IR.
- [x] Keyless bearer compatibility F1–F8 is independently accepted.
- [x] Inventory remaining operational, tool and release requirements from source.
- [ ] Finish cached Gemini model resources, Muse catalogs and listing aliases.
  Implementation and independent HTTP contracts are in progress.
- [ ] Carry Anthropic disabled thinking through the shared reasoning planner.
  Implementation and independent HTTP contracts are in progress.
- [ ] Complete the remaining reviewed request reasoning and media conversions;
  keep private state and unsupported wire semantics explicit.
- [ ] Reconcile supported configuration and CLI migration with the source
  inventory, including remaining discovery-limit and environment options.

## Tool coverage

- [x] Review a shared reversible tool-plan design with closed semantic types.
- [ ] Implement namespace identity restoration across definitions, history,
  choices, returned calls and streams.
- [ ] Implement custom/freeform tool codecs with explicit grammar losses.
- [ ] Verify the finite versioned/native/hosted tool matrix; no harness actions
  execute in the router, and unknown versions remain explicit refusals.
- [ ] Implement one explicitly bound search backend, bounded continuation,
  usage aggregation, real-result provenance and source-facing streaming.
  Offline fake-service work is authorized; real credentials are not invented.

## Release and acceptance

- [ ] Commit reproducible Linux/macOS archives, checksums, a dummy config,
  extracted-binary smoke checks and CI. Root is verifying this unit.
- [ ] Run the full offline protocol/harness contract and failure matrix after
  the remaining runtime changes, with independent reviews and race checks.
- [ ] Complete config migration and rollback instructions for the final subset.
- [ ] Record actual deployment/harness acceptance separately. Real provider
  credentials, launcher availability and paid generations require concrete
  deployment authorization. Offline checks do not imply a live cutover.

No PR, push, service replacement or production cutover is implied by a local
completion commit. Existing Python entry points and private configuration stay
available throughout the migration.
