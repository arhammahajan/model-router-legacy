# Go catalog capability contract (M4 design freeze: catalog acquisition only)

Status: implementation and independent fixtures integrated provisionally;
Initial full eleven-package race suite and 376 external cases pass.
Independent review regressions are integrated; root fixed null-limit admission
by skipping nulls without inventing reviewed provenance. Final checks are running.
Design base: local `1ebfbf2`.
First-slice U1-U4 (typed facts, overrides, snapshot ownership, canonical
listing with `effectiveDialect` + operator-override precedence) is integrated;
root fixed snapshot ownership and explicit empty-list `[]` rendering;
independent review found only the already-fixed empty list; final 360 external
cases, 78 runner tests, and full race pass. Bearer compatibility stays rejected.
This contract freezes the next useful vertical ONLY: catalog capability
acquisition via `catalog.metadata_source='opencode-go-v1'`.
Authorizes NO llama acquisition, props fanout, limit knobs, effort admission,
Generation IR, Muse/Gemini resources, YAML, tools, or release work.

Source: stable Python HEAD via `git show HEAD:...` (read-only):
`router_metadata/__init__.py` (`empty/go/render`), `router_metadata/opencode-go-v1.json`,
`model_router/config.py`, `model_router/discovery.py` (`reasoning.py` excluded:
no effort mapping here). No live `router.toml`/env/credentials/cache/log reads,
no live APIs, no code/config/test edits outside this file.

## 1. Python source facts (HEAD, must preserve)

- `go(model, dialect)`: exact model-ID join to frozen review
  `router_metadata/opencode-go-v1.json` (lru-cached file read). Unknown ID ->
  `empty(dialect)` unchanged. Dialect mismatch (row `dialect` != route dialect)
  -> capabilities stay unknown, `sources.go.review.applicable=false`.
  Match -> `sources.go.review.applicable=true` and only known `FIELDS` paths
  applied as `source "go.review.<path>", kind "reviewed"`.
- Provenance written on every known-ID join (even mismatch):
  `{**review.provenance, model_source: row.source, retrieved_at,
  stale_after_seconds}`. Asset HEAD: `revision 1`,
  `retrieved_at 2026-10-25T19:45:18Z`, `stale_after_seconds 2592000`,
  provenance keys `{source, reviewed_on, repository_revision, snapshot_sha256,
  verification}` (29 models, 27 fact paths, all `limits.*` positive ints,
  dialects `{openai-chat:18, openai-responses:5, anthropic:5, gemini:1}`).
- Limits filter (skip-not-fail): `limits.*` applied only when
  `type(value) is int and value > 0`; other paths raise on invalid review field.
- Availability vs capability separation (`discovery.py:866-895`): route
  `_capabilities = go(model_id, provider.dialect)` iff
  `metadata_source == "opencode-go-v1"` else `empty(provider.dialect)`;
  then `sources.catalog = {retrieved_at: time.time(), verification:
  "availability only"}`. Catalog proves availability, never capability.
- `render` TTL: per-source `age_seconds/stale` derived at READ time from
  `retrieved_at` (ISO or epoch) and `stale_after_seconds`; static/configured
  assertions have no `retrieved_at` so age/stale stay null. Review TTL is
  independent of availability-refresh age; failed probes/restarts/saves never
  refresh review `retrieved_at`.
- Admission (`config.py:983-985`): `metadata_source in (None, "opencode-go-v1")`
  else startup `SystemExit`. No inference by name prefix, endpoint URL, or
  credential shape; source is explicit opt-in only.
- Precedence (unchanged): `empty(configured transport)` < source layer
  (`go.review`) < sparse operator overrides < `normalize`/`validation.*` repair.
  Overrides keyed by canonical public route name, shared by aliases.
  Static explicit routes (even shadowing a catalog ID) win by resolution order
  and render `empty` + overrides until this unit lands for catalog rows only.

## 2. Current Go baseline and gap

- Typed `capability` (U1-U4): closed `Value/Fact/Contract`, `Empty/Render/
  ApplyOverrides/Normalize/CheckRelations`, typed `Discovery` + wall `Clock`.
  Listing renders `metadata.router` from pinned snapshot + one `Clock.Sample`;
  raw `metadata.router` overwritten, never merged.
- `Source` today: private optional float `retrievedAt`, `staleAfterSeconds`,
  `verification`, `endpoint`, `available`, `applicable` + derived
  `ageSeconds/stale`. It cannot carry bundled review provenance
  (`model_source`, review `source/reviewed_on/repository_revision/
  snapshot_sha256`) and has no trusted catalog-availability provenance
  beyond `Discovery`. That is the ONLY typed gap this contract closes.
- `config/catalog.go:173-178` startup-rejects any non-null `metadata_source`;
  `cacheIdentity` omits it. Registry publishes static/catalog/llama bases as
  `empty(effectiveDialect)` + overrides; route-only cache v2 persists IDs only.

## 3. Frozen contract

Admit exactly `catalog.metadata_source = "opencode-go-v1"` (TOML string) or
absent (null/omitted). Any other value (wrong type, empty string, other name)
is a value-free startup error, no silent fallback. Constructor gates on exact
model ID AND dialect from the frozen asset: unknown ID -> empty facts (with
`catalog` availability source only); mismatch -> configured routing transport
facts preserved, review facts stay unknown, `go.review.applicable=false`.
No name-prefix, endpoint-URL, or credential-shape inference. Static explicit
routes keep current base even when shadowing a catalog ID; llama/dynamic rows
stay base-unknown unless trusted overrides apply. Canonical
override/normalize/conflict precedence continues AFTER review facts.

## 4. Exact proposed APIs and layer ownership

`config` owns admission only: `Catalog.MetadataSource string` (`""` absent,
`"opencode-go-v1"` admitted; anything else `catalog.metadata_source:
expected 'opencode-go-v1' or null`-class startup error, value-free).
No other config surface changes.

`capability` owns the smallest typed extension (no open semantic map, no row
metadata trust). Extend `Source` with five optional typed strings only:

```go
// contract.go: Source gains modelSource, reviewSource, reviewedOn,
// repoRevision, snapshotSHA (*string, cloned/copied like existing fields,
// serialized under sources["go.review"] with the existing wire names:
// model_source, source, reviewed_on, repository_revision, snapshot_sha256).
func (s *Source) ModelSource() *string      // copy
func (s *Source) ReviewProvenance() (source, reviewedOn, repo, sha *string)
```

New file `capability/catalogreview.go` owns the pure constructor (no I/O,
no clock, no registry import):

```go
// Validated once per config load; maps/fields private, returned data cloned.
type ReviewRow struct { /* private source, dialect, closed facts */ }
type ReviewAsset struct {
  // private parsed wall timestamp, TTL, typed provenance, exact-ID row map
}
type ReviewProvenance struct{ Source, ReviewedOn, RepoRevision, SnapshotSHA, Verification string }
func LoadReviewAsset(raw []byte) (ReviewAsset, error) // schema/revision/dtype/positive-int/provenance checks
func CatalogReview(modelID, dialect string, asset ReviewAsset) Contract
// CatalogReview = Empty(dialect) + validated row facts (kind reviewed,
// source "go.review.<path>") + sources["go.review"] (provenance above +
// applicable bool); unknown ID or dialect mismatch leaves facts unknown.
func (c *Contract) NoteCatalogAvailability(retrievedWall float64) // sources["catalog"]={retrieved_at, verification:"availability only"}
```

`registry` owns publication: at build/restore time (not on GET) it calls
`CatalogReview` for catalog rows iff `MetadataSource=="opencode-go-v1"`,
then `NoteCatalogAvailability(catAt-wallSuccess)` for every catalog row,
including when the optional review source is absent; stores the private
`Contract` per route immutably. `GET /v1/models` pins one `Snapshot` + one
`Clock.Sample`, looks up `CapabilityOverrides(canonicalName)`, calls existing
`Render`, serializes. No file/network read on the read path.

## 5. Frozen asset delivery

Exact-byte copy of `router_metadata/opencode-go-v1.json` (HEAD sha256
`e9bb58bfefc02999a5839d5ec9ba0b451c5b4b9781054d65a3aff56e71d4c271`) into
`go/internal/capability/opencode-go-v1.json` with `//go:embed`. Copy is
required because the source path sits outside the `go/` embed boundary.
Verify byte-hash at review time; `LoadReviewAsset(embedBytes)` runs once per
config construction when the review source is selected. Store the validated
immutable value with the admitted catalog config; registry construction copies
it into snapshot-owned seed state. No package-global mutable fact cache or
lazy parsing on GET. Malformed embedded schema/revision/dtype/provenance or
non-positive non-null limits fail startup with static diagnostics. Null limits
are skipped and retain unknown provenance, matching Python. Limit rejection is
deliberate hardening for broken bundled assets, unlike Python's skip; the
exact frozen asset has no such rows. No new deps, external fetch, or mutable
global facts (clone on publish, copy on read, same as U3).

## 6. Source facts vs root choices

Python preserves the bundled ISO string in review `retrieved_at` on the wire.
Go's typed source representation renders the parsed epoch seconds instead;
this is an explicit representation delta, preserving the instant and TTL,
not a claim of Python JSON byte compatibility.

Source facts: exact-ID+dialect gates, unknown->empty, mismatch->unknown+
`applicable:false`, full provenance set, review TTL independent of catalog
refresh, availability-only `sources.catalog`, explicit opt-in, override-after-
review precedence. Root choices: Go file layout (`capability/catalogreview.go`
+ embedded JSON sibling), `Source` extension as five typed `*string` (not a
map), config-owned offline validation and constructor-per-route at registry
build (not lazy on GET), cache stays
route-only v2 (never persists facts).

## 7. Cache, restore, fingerprint (decision)

Keep route-only v2: no capability facts on disk. Review constructor reruns
from trusted config + bundled asset for restored catalog routes; catalog
observed time comes from existing `wallSuccess` (`catAt`/`ExportDiscovery`
`SucceededAt`), never save/startup `now`. Explicit overrides still apply
after restore; stale/cached precedence survives (failed probe keeps last good
routes + error + age; TTL never refreshes on failure/restart/save; empty
replacement only on valid empty inventory). Fingerprint DECISION: add
`catalog.metadata_source` to Go `cacheIdentity` digest as a discovery-contract input
(absent vs `opencode-go-v1` invalidates), matching Python
`_discovery_cache_identity` which already includes it. Timeouts/intervals stay
excluded. Preserve the digest-only claim, not Python hash-byte compatibility.
Omit the new digest field when the source is absent so existing route-only v2
files retain their previous identity.

## 8. Errors

Startup (value-free, naming key path only): unsupported `metadata_source`
type/value; embedded asset schema/revision/dtype/provenance violation.
Request-time behavior unchanged (unknown renders null/unknown, never false;
explicit negative renders false + normalize suppression).

## 9. Concrete tests (each must fail if the rule breaks)

- Bundled asset: 29 rows, 27 known fact paths, dtype-exact (bool/string-list/
  native/number), all `limits.*` positive exact int64 incl precise bigints,
  provenance five keys + retrieved/TTL present; byte-hash of embedded copy
  equals source hash.
- Unknown ID -> empty facts + catalog-availability source only; mismatch ->
  facts unknown + `applicable:false` + configured transport preserved;
  null != false everywhere (`IsNull` vs `IsFalse`).
- TTL aging: review `stale` flips only on review age>=TTL; catalog refresh,
  failed probe, restart, and save never move review `retrieved_at`.
- Stale/cache/restore: stale-failure retains routes + error + age; cached
  restore rebuilds review facts from asset (not disk) with original
  `wallSuccess`; valid-empty inventory replaces (not retains); expired info
  absent handling preserved.
- Rotation/shadow/injection/conflict: provider rotation re-gates by new
  dialect; explicit static shadowing catalog ID keeps static base; raw
  `metadata.router` injection overwritten; override-vs-review conflict keeps
  evidence with `validation.*`/`conflict`.
- No-I/O/race: read-path test asserts no file/network read (fake clock +
  pinned snapshot), copy-on-publish/read (mutate-render-output independence),
  `-race` concurrent refresh+GET.
- External: fake-catalog contracts for known/unknown/mismatch rows; old-test
  migration ONLY for the superseded `metadata_source`-rejection expectation
  (admit the one exact value now); no weakening of any other negative test.

## 10. First implementation unit, order, open choices, report

First concrete unit (whole useful vertical, no unused type artifact): admit
`metadata_source`, embed+validate asset once, `CatalogReview`+availability
publication in registry build/restore, rendered `metadata.router` for catalog
rows on existing listing path, cache-identity update, tests above. Later work
(llama acquisition, effort admission) stays out. Root selected config-load
validation and digest-only identity above; no remaining sequencing choice
blocks implementation. Report: this doc only; no
code/config/test edits, no children/PR/push; base `1ebfbf2`.
