# Go Catalog-Refresh Contract (M4-catalog slice)

Status: catalog-only implementation integrated and independently reviewed. The
one dynamic-ID whitespace finding is corrected. The original accepted static
base was `f0a762b` (`internal/router.Snapshot`,
`server.go` resolve/readiness/models, `cmd/model-router/main.go` lifecycle,
`internal/transport` policy). Python stable source is
`HEAD:model_router/{config,discovery,http}.py` (working-copy `gemini.py` ignored).
This doc owns the smallest runnable catalog-only vertical slice. It creates no
README/tasks/config/tests changes and no generic framework or new dependencies.

Non-goals (explicitly deferred, still startup-rejected, never silently ignored):
llama discovery + persistence (`[llama_cpp]`, `[discovery_cache]`), capability
enrichment / `metadata_source` non-null / full models diagnostics / CLI exit parity
(P6), per-route `dialect`, and `bearer_session_compat=true`. Existing reviewed
session affinity and portable legacy header/equivalent endpoint aliases remain
supported and unchanged. Unsupported SDK/fallback kwargs remain rejected.
Llama/discovery-cache/capabilities rejection paths in
`go/internal/config/config.go:576-583` stay as-is.

## 1. Source facts (exact, not invented)

- Config shape (`config.py:908-997`): `[catalog]` needs `url` (`http(s)`),
  validated `headers`, `timeout` default `30` (finite, `>0`), `refresh_seconds`
  default `300` (finite, `>=0`; `0` = exactly one startup attempt), at least one
  `model_providers` exact entry or `[[catalog.rules]]` (`match` regex + known
  `provider`), `metadata_source` null | `"opencode-go-v1"` only. Unknown tables
  still startup-reject (`config.py:821`ff).
- Mapping (`discovery.py:913-918`): exact `model_providers[model_id]` first, else
  first regex with `pattern.search(model_id)` (search, **not** full match).
  Unmapped IDs are omitted from routes, kept in `unmapped`, logged as warning,
  listed in `catalog_status()["unmapped_models"]` (`discovery.py:901-910,920-935`).
- Publish (`discovery.py:747-786`): one immutable `RegistrySnapshot`; merged
  `routes = {**catalog.routes, **llama.routes, **self.config.routes}` (explicit
  wins); `public` order is explicit, then llama, then catalog; explicit
  names+aliases reserve names against discovery (`names.update(source)`).
- Resolve (`discovery.py:1511-1550`): explicit hit (disabled → `None`, reserved,
  **no** fallthrough) → catalog-`unmapped` raises `404 model_endpoint_unknown` →
  dynamic `provider/model` when allowed → `None`. Startup inventory is one
  synchronous `refresh_*(force=True)`; background thread only after `start()`
  (`discovery.py:462-483,660-680`). `refresh_seconds=0` schedules nothing
  (`discovery.py:667-675`, `_next_refresh` sets `next_attempt=None` when
  `interval==0`).
- Failure (`discovery.py:818-841`): overlapping refreshes return immediately
  (even forced); failure republishes **previous** routes with updated
  `error`+`refresh` state (stale retained), sanitized via `ErrorSanitizer`
  (`common.py:122-135`); success — even an empty-but-valid catalog — replaces
  routes (`discovery.py:892-897`). Backoff on failure: `ceil=min(300,
  5*2^(n-1))`, `delay=uniform(ceil/2, ceil)` (`constants.py:84-85`,
  `discovery.py:712-730`). Stale = `last_success is None or error or
  (interval>0 and age>=interval)` (`discovery.py:733-745`).
- Fetch (`discovery.py:844-857`): `GET url`, headers `User-Agent:
  litellm-model-router/<ver>` + trusted `catalog.headers`, `httpx.Timeout(timeout,
  connect=timeout)`, client `follow_redirects=False`, `raise_for_status()`
  (any non-2xx incl. 3xx = failure). Payload: mapping → `payload["data"]` else
  bare value; must be a list or `ValueError`. Rows: mapping → `id`+`metadata`,
  else bare string; non-string/blank IDs skipped; `model_id.strip()`; duplicate
  IDs last-write-wins (plain dict assignment, first-insertion order kept).
  Route takes **only** name/provider/dialect-from-trusted-config/metadata-copy
  from the row; capabilities are `router_metadata.empty(dialect)` unless
  `metadata_source=="opencode-go-v1"` (`discovery.py:858-897`).
- Readiness/read paths (`discovery.py:1449-1458,1483-1510`, `http.py:310-345`):
  readiness counts enabled routes minus llama-unreachable (catalog staleness
  does **not** affect it); `/livez` never touches state; `/readyz`,
  `/v1/models`, `/diagnostics` read the cached snapshot and never dial out.
- Actual Go baseline: `Snapshot` is static-only (`New(cfg)` deep-copies models,
  aliases, metadata, providers; `Resolve` returns fresh `(*Model, *Provider,
  bool)` copies; disabled reserved; dynamic `provider/id` when allowed;
  `UsableCount/Ready/Models` from enabled explicit only)
  (`go/internal/router/snapshot.go:1-153`). `server.resolveModel` maps miss to
  `404 model_not_found` (`go/internal/server/server.go:254-260`). Models listing
  is config-order, enabled-only, minimal shape with client-auth gate
  (`server.go:290-315`). Lifecycle: `drainTimeout=10s`, `serve()` shutdown then
  forced close + idle-pool close (`cmd/model-router/main.go:27-31,96-131`).
  There is **no** `Snapshot.ReplaceCatalog` API anywhere in the tree; the
  historical P4 proposal's imaginary API must not be referenced as existing.
- Harness (`go/conformance/run.py:1240-1420`): `FakeUpstream._handler` serves
  `do_GET` as well as `do_POST` and supports ordered multi-request `sequence`
  scripts (script index follows request count). Catalog GET plus a later
  generation are scriptable in one case; zero-upstream assertions read
  `FakeUpstream.requests`.

## 2. Config contract (only new accepted table: `[catalog]`)

```go
// internal/config — new types, validated in Load; Config gains Catalog *Catalog.
type CatalogRule struct {
    Match    string         // original text, for errors
    Provider string         // must name a configured provider
    Pattern  *regexp.Regexp // compiled portable subset (§3)
}
type Catalog struct {
    URL            string
    Headers        map[string]string // trusted fetch headers only (§5)
    Timeout        float64           // seconds, whole-attempt bound
    RefreshSeconds float64           // >=0; 0 = exactly one startup attempt
    Rules          []CatalogRule     // first-match wins, search semantics
    ModelProviders map[string]string // exact ID -> provider, wins over rules
}
```

Validation follows `config.py:908-997` with explicit restrictions below: `url` required `http(s)`;
`headers` via existing `checkHeaders` (`config.go:425`); `timeout` finite `>0`;
`refresh_seconds` finite `>=0`; at least one `model_providers` entry or rule;
rule `provider` known; `metadata_source` key **rejected if present and non-null**
(this slice performs no enrichment; accepting it would silently ignore a
capability promise).
`[catalog]` absent → behavior identical to today (no worker, no overhead).

`compat doc §9` backoff numbers (base `5`, max `300`) are adopted for the worker,
not the `[retry]` generation policy.

## 3. Portable regex subset (Python `re` vs Go `regexp`/RE2)

The reviewed admission boundary is `internal/catalog.Compile`, with the exact
subset and executed cross-language witnesses in go-catalog-regex-portability.md.
Use that helper rather than direct regexp.Compile. It rejects Unicode shorthand
classes/boundaries, inline flags, non-portable escapes/group constructs, POSIX
classes, and non-canonical brace forms (including leading-zero repeat bounds).
Catalog ID extraction must reproduce Python str.strip exactly, including
U+001C–U+001F; plain strings.TrimSpace is insufficient. These requirements
supersede the preliminary compilation checklist below.

Python compiles rules with `re.compile(match)` (PCRE-like); Go uses RE2, which
rejects backreferences, lookahead/lookbehind, atomic groups. Additionally some
constructs compile in both with different meaning. Rule, no quiet drift:

- Compile every `match` with Go `regexp.Compile`; compile error is a startup
  error naming the rule index.
- Additionally startup-reject patterns containing `(?=`, `(?!`, `(?<=`,
  `(?<!`, `(?>`, `(?P=` or a `\1`–`\9` backreference, even if they compile:
  these are non-portable or express intent RE2 cannot honor.
- Matching uses `Pattern.MatchString(id)` — unanchored search, the exact
  equivalent of Python `pattern.search`. Anchor explicitly (`^…$`) for exactness.
- This scan is conservative: it may reject a pattern RE2 accepts with identical
  meaning (reversible — the rejected operator list shrinks only by root-approved
  proof of identical semantics, never by silent acceptance).

## 4. Ownership and publication (reasoned from actual `Snapshot`)

Do **not** mutate `Snapshot` or add a `ReplaceCatalog` method to it: `Snapshot`
has no catalog fields, no locks, and `server.go` callers rely on
fresh-copy-out, never-mutated-after-`New` semantics. Fewest layers that satisfy
per-request pinning + complete-snapshot publication:

```go
// internal/router — new file registry.go; snapshot.go gains a catalog-carrying
// constructor but no mutation methods.
type CatalogEntry struct {
    Name, Provider, Upstream string
    Metadata                 []byte // raw row metadata copy, read-only surface
}
type Snapshot struct { /* existing fields, plus unexported: */
    // catalogEntries in fetch order; catalogIndex name->pos; unmapped set.
}
func NewWithCatalog(static *Snapshot, entries []CatalogEntry, unmapped []string) (*Snapshot, error)
// Resolve precedence: explicit (disabled→reserved fault) → catalog hit →
// catalog-unmapped fault → dynamic provider/id → miss fault.
func (s *Snapshot) Resolve(name string) (*config.Model, *config.Provider, ResolveFault)
type ResolveFault int // Found, DisabledReserved, UnmappedCatalog, NotFound

type Registry struct{ ptr atomic.Pointer[Snapshot] }
func NewRegistry(cfg *config.Config) *Registry // ptr.Store(New(cfg))
func (r *Registry) Current() *Snapshot         // per-request pin; nil never
func (r *Registry) PublishCatalog(entries []CatalogEntry, unmapped []string) error
// Builds from its immutable static seed and validates trusted provider references;
// callers cannot publish nil or replace trusted provider/explicit-route state.
```

`server.Server` holds `*Registry` instead of `*Snapshot`; each handler does
`snap := s.reg.Current()` once and resolves/list/ready-checks against that pin.
`resolveModel` maps faults: `DisabledReserved|NotFound` → existing `404
model_not_found`; `UnmappedCatalog` → `404 model_endpoint_unknown` with the
Python message shape ("listed by the catalog but its endpoint compatibility is
unknown…"). Dynamic-route construction is unchanged. `UsableCount/Ready` count
enabled explicit **plus** enabled catalog routes (no unreachability input this
slice); `Models()` returns explicit (config order) then catalog (fetch order),
enabled-only. At least one of the two keeps `/readyz` ready — catalog staleness
alone never flips readiness (Python fact §1).

## 5. Discovery worker (owns fetch, refresh state, cancellation)

New `internal/discovery`, the only package that performs catalog I/O:

```go
type Worker struct { /* cfg *config.Catalog, providers, reg *router.Registry, client *http.Client, mu, refresh RefreshState, failures int, lastErr string */ }
func NewCatalogWorker(cat *config.Catalog, providers map[string]*config.Provider, reg *router.Registry) *Worker
func (w *Worker) RefreshOnce(ctx context.Context) // single attempt; force semantics
func (w *Worker) Start(ctx context.Context)       // no-op when RefreshSeconds==0
func (w *Worker) Stop()                           // cancels timer/probe, joins worker
```

- `RefreshOnce`: non-blocking try-lock (overlap returns immediately, matching
  Python); on success publish a **new complete** `Snapshot` via
  `Registry.PublishCatalog`; on any
  error republish previous catalog data with updated error/refresh state (stale
  retained), sanitized static reason/counts only (no raw catalog rows, IDs,
  URLs, headers, bodies, or credentials in ordinary logs).
- Scheduling: after success wait `RefreshSeconds`; after failure wait
  `uniform(ceil/2, ceil)`, `ceil=min(300, 5*2^(n-1))`. `RefreshSeconds==0` →
  never scheduled.
- Cancellation: worker owns a `context.WithCancel` child of the server lifetime;
  an in-flight probe aborts on cancel; `Stop` joins before drain ends so no
  publication races shutdown.
- `main` wiring: build config → `NewRegistry` → if catalog: `worker.RefreshOnce`
  with timeout-bound context **synchronously before listen** (startup inventory,
  one attempt when `0`) → if `RefreshSeconds>0` and serve mode: `worker.Start`
  after bind → on signal: stop accepting → `worker.Stop()` → bounded drain
  (`drainTimeout` unchanged) → forced close + idle-pool close. `--validate-config`
  stays offline (no worker, no attempt). `--check-readiness` performs one bounded
  catalog attempt when configured and keeps current 0/1 exit/payload shapes
  (full 0/3/4 CLI parity stays P6-deferred). Install signal cancellation before
  startup I/O so shutdown can cancel the first probe too.

## 6. Fetch policy (bounds; Python deltas labeled intentional)

- `GET` the exact configured URL; no query added; `User-Agent:
  model-router-go/<version>` + trusted `catalog.headers`. These headers touch
  **only** the catalog GET — never merged into generation requests; provider
  `AuthHeaders` selection is untouched (client creds still never become upstream
  creds; `transport.go:242-256`).
- Whole-attempt bound `catalog.timeout` via `http.Client{Timeout}`.
  **Intentional simplification** (root review): Python sets per-phase
  `Timeout(timeout, connect=timeout)`; one whole-attempt bound is stricter and
  easier to reason about under shutdown.
- Redirects disabled (`CheckRedirect: ErrUseLastResponse`, as generation
  transport); any 3xx = attempt failure. Only 2xx proceeds; `Retry-After` on the
  catalog path is **not** honored with an intra-attempt retry (no hidden
  retry/fallback — failure goes to backoff schedule).
- Body cap **4 MiB** before+after decompression; `identity`/`gzip` only, else
  attempt failure. **Intentional hardening** (root review): Python imposes no
  catalog body cap; an unbounded catalog can OOM the router.
- JSON shape exactly per §1 (mapping→`data` else bare; must be list). Row rules
  exactly per §1 (strip, skip blank/non-string, last-wins duplicates keeping
  first position, metadata mapping-copy else `{}`).
- Mapping exactly per §1: `model_providers` exact → first-rule `MatchString` →
  unmapped set. Provider must exist in trusted config (validated at startup);
  dialect = that provider's dialect; `upstream_model` = catalog ID verbatim. No
  endpoint/credential/capability is ever read from the payload.

## 7. Concurrency and shutdown (designed before code)

- Only publication path is `Registry.PublishCatalog` (atomic Store of a fully built
  immutable `Snapshot`); readers `Load` once per request and pin it. No locks on
  the read path; `go test -race` must cover concurrent resolve+publish.
- Worker timer uses `time.Timer` reset under worker mutex; `Stop` closes a done
  channel and joins; in-flight `http.Request` carries the worker context so
  shutdown does not wait out `catalog.timeout` beyond the drain bound.
- `/livez` never touches the registry pointer beyond existence (liveness
  independence preserved). `/readyz`/`/v1/models` read `Current()` with no I/O.

## 8. Tests (all hermetic, no live network/creds/env/user Python)

- Unit `internal/config`: catalog validation table (bad scheme, bad timeout,
  negative refresh, empty mapping+rules, unknown rule provider, bad regex,
  non-portable lookaround/backref, non-null metadata_source reject).
- Unit `internal/router`: explicit > catalog; disabled name reserved against a
  same-named catalog entry; alias reserved; exact-beats-rule; first-rule-wins;
  unmapped fault; dynamic allow/deny; order (explicit config order, catalog fetch
  order); `UsableCount` includes catalog.
- Unit `internal/discovery` with `httptest.Server`: schema variants
  (mapping/bare, string/object rows, blanks, duplicates, empty-valid,
  non-list failure, non-2xx failure, 3xx failure, oversize, bad encoding);
  failure retains previous snapshot with error state; backoff math.
- Server integration: catalog-backed generation pins snapshot mid-refresh;
  `/v1/models` and `/readyz` serve during catalog outage (stale); unmapped model
  → `404 model_endpoint_unknown`; regeneration of the same request after
  refresh observes new routes (no sticky state).
- External acceptance (`go/conformance/cases/m4_catalog_*.json`, runner is
  source of count): `catalog_exact_route`, `catalog_rule_first_match`,
  `catalog_unmapped_404`, `catalog_disabled_reserved_404_zero_upstream`,
  `catalog_stale_served_on_refresh_failure`, `catalog_refresh_zero_single_attempt`,
  `catalog_models_order`, `catalog_read_paths_no_network`. Catalog GETs are
  scripted as leading `sequence` entries against the existing `FakeUpstream`
  (GET-capable). First-party count and per-route dialect assertions unchanged.

## 9. Probes (source-proof, hermetic, offline)

1. Regex-parity probe: compile each candidate `match` from the new unit table
   under both Python `re` and Go `regexp`, and assert the startup
   accept/reject decision matches on both sides (documents the conservative
   rejection set with evidence, not assertion).
2. Oracle probe: serve a fixture catalog (duplicates, blanks, unmapped rows)
   from loopback `httptest`/`http.server`, drive stable-`HEAD` Python discovery
   `refresh_catalog(force=True)` once, and record resolve/list/order/unmapped
   outputs as the expected values baked into the Go conformance cases. No
   generation is compared; Python remains the oracle only for static catalog
   mapping.

## 10. Conservative assumptions and root decision items

- A1 (reversible): 4 MiB catalog cap and whole-attempt timeout. Revisit only
  with a measured catalog exceeding the cap.
- A2 (reversible): non-null `metadata_source` startup-rejects. Alternative the
  root may choose: accept-and-ignore with a logged warning (risks silent
  capability drift; not recommended).
- A3 (reversible): unmapped surfaces as new `404 model_endpoint_unknown` code
  in the existing 404 envelope. Alternative: reuse `model_not_found` (loses the
  operator hint Python provides; not recommended).
- D1 (accepted): additive-only evolution rule — this slice's minimal
  catalog listing shape must not be mistaken for P6 enrichment parity.
- D2 (accepted): readiness ignores catalog staleness (Python behavior kept).
- D3 (accepted): fetch-policy intentional deltas (§6) vs porting httpx
  per-phase timeouts and unbounded bodies.

Root review: accept A1/A2/A3 and D1–D3. Registry publication must retain static
route/provider ownership; lifecycle Stop is idempotent and cancels/joins in-flight
refresh work, including startup. Existing server construction must remain free of
network I/O; composition code explicitly owns startup refresh. Regex
admission is now encoded by the reviewed helper and regression tests: Go
compilation alone does not prove Python parity. No silent regex drift.

## 11. Integrated implementation and root corrections

Config/registry (`89cb9c0`), worker/lifecycle (`87f7d1f`), tests (`8d802b7`),
and 21 independent cases (`8ee36c2`) are integrated. Server construction remains
I/O-free; runtime catalog support is present, with independent boundary review
pending. Capability enrichment, llama discovery, persistence and full diagnostics
remain deferred.

Root regressions corrected refresh after Stop, periodic-loop restart after
cancellation, trailing JSON, stacked content encodings, cancellation during
mapping, listener shutdown ordering, and worker cleanup on serve failure.
Gemini preserves MODEL_ENDPOINT_UNKNOWN; two new readiness fixtures retain the
already accepted Go `ok` / `not ready` payloads rather than changing them to the
Python shapes. JSON null metadata_source is absent, non-null enrichment stays
rejected, and unknown-provider diagnostics do not echo configured values.
`catalog.StripModelID` now supplies exact Python stripping to config and rows.

The reported unrelated metadata-test flake was reproduced and fixed: generated
IDs may begin with resp_7, so tests compare the exact upstream ID field rather
than rejecting that prefix. The corrected test passes 100 repeated runs.

Independent review tests are integrated as `32cda9c`. The single low-severity
finding was a pre-existing dynamic-route mismatch: blank upstream IDs routed and
padded IDs were forwarded verbatim. Resolve now uses the shared exact stripping
helper before accepting the dynamic fallback. The oracle test failed before the
fix and passes after it. Review additionally covers unmapped-before-dynamic,
mapping precedence, numeric metadata, repeated worker lifetimes, credential
isolation, constructor no-I/O, listen failure, and SIGTERM during startup.
