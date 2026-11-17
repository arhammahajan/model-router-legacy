# Go discovery persistence contract (M4 slice)

Status: held for root corrections below; no implementation. No parity/production claim.
Scope: smallest useful optional `[discovery_cache]` slice grounded in
Python `config.py` / `discovery.py` at HEAD. Owns only this file.

Source evidence (stable `git show HEAD`, working tree untouched):
`model_router/config.py` (`DiscoveryCacheConfig`, `build_config`,
`_config_secrets`, `_config_number`), `model_router/discovery.py`
(`_discovery_cache_identity/sanitizer/_cache_text/_cache_contract/
_cache_metadata/_atomic_discovery_cache_write/_cached_route/_load/
_write_discovery_cache`, `refresh_catalog/refresh_llama_cpp`,
`_publish_registry`, retained `_load_llama_cpp`),
`model_router/constants.py` (`DISCOVERY_CACHE_VERSION=1`,
`DISCOVERY_CACHE_MAX_BYTES=8MiB`); original design
`/home/arhammahajan/dev/model-router/docs/rewrite-system-design.md`
§10 (read-only). Go: `internal/config/{config,catalog,llama}.go`,
`internal/router/registry.go`, `internal/discovery/{worker,llama,
fetch}.go`, `cmd/model-router/main.go`, `internal/server/server.go`.
HEAD `975123d` (review `975123d`), prior `9e73ec0/6c392ad/539ed74/
4cf5c96/a3785c92/f1157bd`.

## 1. Python semantics to preserve

Config: `[discovery_cache]` absent = disabled. Present requires
`path: nonempty str` and `max_age_seconds: finite positive number
<= threading.TIMEOUT_MAX`; `0` is a startup error, not "always
expired" (`_config_number` without `zero=True`; default `86400` only
applies once the table exists). Unknown keys rejected by
`_config_table`. Go must mirror: absent = nil/disabled, `0`/negative/
non-finite/oversize = startup error with a value-free message, unknown
keys = error pointing at `discovery_cache` with the existing
"later milestone" hint removed.

Identity: `sha256(canonical JSON)` over providers (full `vars()`,
incl `base_url/api_key/headers/timeout/litellm_kwargs`), explicit
models (`name/provider/upstream/dialect/enabled`), catalog
(`url/headers/model_providers/rules[pattern,flags,provider]/
metadata_source`), llama (`servers[]` full vars incl
`url/api_key/headers`, global `headers/prefix/expose_aliases/
context_fallback/limit_overrides`). Order matters for llama servers.
Excluded: discovery intervals, ingress auth, retry. Only the hex digest
reaches disk. Any credential/URL/header rotation therefore invalidates
(`load=configuration_changed`, fall through to network). Go must hash
the same logical inputs from its validated structs, never the raw TOML,
and must never persist secrets: digest only.

File: `expanduser()` path; read with
`O_RDONLY|O_NOFOLLOW|O_NONBLOCK`; `fstat` requires regular file,
`st_uid==getuid()`, `mode & 0o077 == 0`, `size <= 8MiB`; read
`MAX+1` and reject oversize; `json.loads` + `_config_finite`.
`schema_version: int == 1` else `incompatible`. Whole-file validated
before any publication. Write: parent `mkdir(0o700)`; `mkstemp` in
same dir, `fchmod 0o600`, write, `fsync` file, `os.replace`, `fsync`
dir; unlink temp on failure. All load/write failures are generic
("ignored"/"write failed"), never logging paths, bodies, or errors.

Timestamps: disk stores wall `succeeded_at` per unit (catalog one
unit; llama keyed by server index string, extra keys rejected).
In-memory `last_success(monotonic) = now_mono - (wall_now - at)`.
Per-unit expiry: `wall - at >= max_age_seconds` counts as
`expired_sources` and that unit contributes nothing. `succeeded_at`
`None` (never succeeded) is never written and never restored.
Future/negative/non-finite times are invalid.

Publication: constructor does `_load_discovery_cache()` then forced
`refresh_llama_cpp` then forced `refresh_catalog`, synchronously,
before any background thread (`start()` owns the thread). Load
publishes one immutable snapshot first; live refresh then overwrites
per source. Catalog success (even valid-empty) replaces, including
empty (a valid empty catalog clears retained routes); catalog failure
retains previous with `error` + backoff. Llama success publishes per
server; later per-server failure retains that server's last-good
routes as stale (`reachable=False,stale=True,cached=True` carried over
`last_success/succeeded_at`, error set); initial failure leaves the
provider inactive. Llama writes cache only when `reachable>0` or no
servers; catalog writes on every success. Monotonic `RefreshState`
drives staleness; wall `succeeded_at` drives disk age only.

Security projection: persist generated capability facts only
(`_cache_contract` over `router_metadata.FIELDS` + llama limit
fields, minus `sampling.dry_sequence_breakers.*`), never arbitrary
upstream `metadata/props`. Every persisted string must pass
`_cache_text`: `str`, nonempty, `len<=2048`, no `https?://`, and
unchanged by the secret sanitizer (which covers `_config_secrets` +
URL user/password + query values). URLs and unknown query/header
names are therefore dropped, never rewritten. `sources{}` keeps only
`{retrieved_at,stale_after_seconds,verification,endpoint,available,
applicable}` scalars. Metadata keeps only `engine in {llama.cpp,
strata}`, numeric limits, safe `display_name`, `capabilities in
{text,image}`, and `llama_cpp{mode,status,n_ctx}` scalars.

## 2. Go constraints (do not violate)

- Registry has independent immutable catalog + llama layers, trusted
  generated-provider inventory from config only (`NewRegistry` copies
  `LlamaProviders()`), and `buildSnapshot` rebuilds from staged
  layers under one short publish mutex. Disk must never supply
  endpoints, keys, providers, or dialects; unknown providers reject the
  whole layer; explicit names reserve against both layers; llama wins
  over catalog.
- `CatalogEntry/LlamaEntry.Metadata` today is a verbatim row copy and
  there is no capability model/enrichment. Persisting verbatim
  metadata would widen arbitrary upstream bytes across restarts.
- `server.New` is I/O-free; `cmd/model-router` owns startup I/O
  (bounded `RefreshOnce`), signal context, bind, `Start`, bounded
  drain. `--validate-config` is offline; `--check-readiness` does one
  bounded fleet attempt per source then the existing 0/1 shape.
- Workers own retained state: catalog failure retains via "publish
  nothing"; llama failure retains via `active` + `retained` maps that
  commit only with a validated `PublishLlama` (`6c392ad`).

## 3. Recommended conservative slice: route-only cache

Persist routes only (`name/provider/upstream/aliases[]` +
`succeeded_at`), no metadata/capabilities. Rationale: it is the only
projection available today without a capability IR, fake IR, or
secret/URL heuristic. Listing/display differences are explicit:
restored rows render with empty metadata (no `display_name`,
`context_window`, `limits`, `router` contract) until the first live
probe enriches them; `/v1/models` shape is unchanged, fields are just
absent. A future narrow projection (engine + numeric limits +
safe display name) needs its own review; do not add `store-ignore`
controls or regex secret claims in this slice. Label delta:
Python restores projected capabilities; Go restores routability only.

Schema: `schema_version: 2` (`go-discovery-cache/2`), `identity:
hex`, `catalog: {succeeded_at, models[]}|null`,
`llama: {index: {succeeded_at, models[]}}`, `8MiB` cap shared with
Python. A Python `v1` file loads as `incompatible` (network path),
never parsed. Go never writes `v1`.

## 4. Seam and ownership (keeps `server.New` I/O-free)

New module `internal/discovery/cache.go` (pure + one owner), no
parallel state, no config-reload framework:

```go
type DiscoveryCacheConfig struct { Path string; MaxAgeSeconds float64 }
func LoadDiscoveryCache(path string, maxAge float64, nowWall func() float64) (CachedInventory, CacheStatus, error)
type CachedInventory struct { Catalog *CachedUnit; Llama map[int]*CachedUnit }
type CachedUnit struct { At float64; Entries []router.CatalogEntry; LlamaEntries []router.LlamaEntry }
func (s *CacheStore) Load(reg *router.Registry, catW *Worker, llamaW *LlamaWorker) CacheStatus
func (s *CacheStore) SaveFromSnapshot(snap *router.Snapshot) error // called by workers post-publish
```

Ownership: `CacheStore` (config path + identity hex + short mutex for
save-vs-save) is built and owned by `main`. `Registry` stays the only
publication path (`PublishCatalog/PublishLlama` validate; failures
change neither layer nor pointer). Workers own per-source retained
maps and the save call; the store owns file bytes, perms, and fsync.
`server` only exposes `Registry()`; no filesystem import.

Transaction (load): `read+stat -> size/digest/shape/version/identity/
time/row validation -> PublishCatalog(cached) -> PublishLlama(stale)
-> seed worker retained`. Save and live publish never interleave
partially: validate fully, then one `Publish*` per source under the
registry mutex; concurrent fresh updates win because load happens
strictly before the first network attempt (see §5), and later saves
read `Registry.Current()` under no extra lock (snapshot is immutable).

Diagram: `main: Load file -> Validate -> PublishCatalog(empty|rows) ->
PublishLlama(stale layer) -> Seed retained -> Network RefreshOnce*
-> Publish* (fresh) -> Save*`. `*` = per source; catalog and llama
stay independent; a failed fresh publish retains the restored layer.

Llama seeding (required): after a successful cached `PublishLlama`,
`main` (or `Load`) copies each restored server's entries into the
llama worker's `active=true` + `retained[name]=entries` under the
worker's existing `stateMu`, before any `RefreshOnce`. Otherwise the
first failed probe sees `active=false` and drops restored routes,
defeating the cache. Catalog needs no seeding (failure retains by
doing nothing; success replaces, even with empty). Seeding only marks
`UnreachableStale`, never `Reachable`, so readiness stays honest.

## 5. Startup / refresh / shutdown order

1. Parse+validate config (incl new table) in `config.Load`.
2. `reg := router.NewRegistry(cfg)`; `srv := server.NewWithRegistry`.
3. If cache enabled: `store.Load(...)` with wall clock; statuses
   `missing/incompatible/configuration_changed/loaded/empty/invalid`
   (plus `expired_sources` count). Any failure → proceed with empty
   seed; log one value-free line.
4. `--validate-config`: exit 0 without touching disk or network (even
   with cache configured). `--check-readiness`: load, then existing
   bounded `RefreshOnce` per source, then `UsableCount` gate.
5. Serve path: install signal context first, load, then bounded
   `RefreshOnce` catalog then llama (existing `catalogBound` /
   `LlamaFleetBound`), abort on `sigCtx.Err()`, bind, `Start` workers
   (no-op when `refresh_seconds==0`), `serve` with bounded drain.
6. Writes: catalog worker saves after each successful publish; llama
   worker saves only when `reachable>0` (or no servers), mirroring
   Python. Save serializes from the pinned snapshot's public routes
   per source (aliases recomputed by identity: same-route names),
   skips entries failing the route-only string check, writes via
   temp+`0600`+`fsync`+rename+dirfsync under the store mutex.
   Write failure sets a status and logs one static line; in-memory
   state is unaffected.
7. Shutdown: existing `stopWorkers` (cancel + join) before drain;
   no shutdown write (avoids extending the drain bound and racing
   in-flight publishes). Bounded I/O everywhere: client timeouts
   already bound probes; file I/O is one `8MiB+1` read and one bounded
   JSON encode; cancel via `sigCtx` for probes, `stopCh` for workers.

Concurrency/locks: registry publish mutex serializes
load-vs-fresh publications; store mutex serializes save-vs-save;
worker `attemptMu` (TryLock) + `stateMu` unchanged. No new goroutine
for cache; no lock held across network or across `os.replace`.

## 6. Validation rules (exact)

Path: nonempty after trimming space is rejected at config boundary
(Python requires `strip()` nonempty); `~`/env expansion follows the
existing config path rules; parent created `0700`. `max_age_seconds`:
finite, `0 < v <= maxTimeoutSeconds`, else startup error. File:
symlink/non-regular/wrong-uid/group-or-other-bits/oversize →
`invalid`, no retry. JSON: strict shape
`{schema_version==2, identity==hex, catalog, llama}`; unknown top
keys reject; `llama` keys must be a subset of configured server
indexes (stringified); per-unit `{succeeded_at: finite wall <= now,
models: list}`; per-row `{id: safe-text, aliases: []safe-text,
provider implied by unit}`; catalog rows with aliases are invalid
(Python: duplicate/alias in catalog rejects); llama alias rules reuse
`checkLlamaLayer`/build (`expose_aliases`, prefix, explicit/llama
reservation, first-wins). Provider for catalog rows re-resolved
through trusted `model_providers/rules` at load (never stored);
llama provider rebuilt from trusted `LlamaProviders()` in configured
order. Endpoints/keys/headers/dialects never read from disk.

## 7. Tests (no live I/O)

- `config`: table absent=nil; `0`/negative/NaN/Inf/oversize=`error`;
  unknown key=`error`; `path` empty=`error`. Identity changes when a
  key/URL/header/rule/prefix/alias flag changes; unchanged when
  intervals/auth/retry change (rotation test flips one credential and
  expects `configuration_changed`).
- `router`: cached catalog publish keeps explicit reservation and
  llama-wins; cached llama with unknown provider rejects whole layer;
  stale entries stay unready (`UsableCount` excludes unreachable).
- `discovery/cache`: hermetic tempdirs only (`t.TempDir`, controlled
  `HOME/XDG`, `O_NOFOLLOW` symlink case, `0600/0700` bits, `8MiB+1`
  oversize, `v1`→`incompatible`, rotated-identity→`unchanged`,
  expired-per-source, future-time invalid, catalog-with-aliases
  invalid); no repo cache paths read. Worker seeding test: restore
  then fail probe → retained routes survive with stale state;
  unseeded → initial failure stays inactive.
- `CLI`: `--validate-config` performs no file/network I/O even with
  cache set (assert via read-only dir / closed port); shutdown test
  asserts no write after `Stop` and no probe outlives the listener.
- External harness limits: offline hermetic only; no live upstream,
  no real user cache, no `~/.cache` inspection. Document that
  concurrency (load-vs-fresh) is covered by the registry's existing
  race tests, not by timing flakes.

## 8. Open choices (no silent defaults)

1. Route-only vs narrow metadata projection: recommend route-only for
   this slice; any verbatim-metadata persistence is explicitly out.
2. Fresh-failure-after-restore for catalog: keep Python (retain
   restored on failure; empty-success clears). No new "cached" flag in
   Go readiness: cached catalog counts ready, cached llama counts
   stale/unready — deliberate, reversible.
3. No TTL `0`="disabled" special case: `0` stays a config error;
   disabling is deleting the table. Unresolved: whether a future
   `max_age_seconds: null` (never expire) is ever wanted — not in
   this slice.

## 9. Root review — required before implementation

The route-only direction is accepted; the API sketch is not yet frozen.

- Restore both source layers transactionally with one validated build/store;
  two sequential `Publish*` calls permit partial restoration if the second fails.
- Export copied source layers and their original success timestamps coherently
  from registry-owned state. Public `Snapshot.Models()` cannot recover hidden
  per-server routes/aliases or source timestamps. Saving must not refresh TTLs.
  Seed llama worker retention only from the successfully restored inventory.
- Serialize save capture plus replacement so an older pinned snapshot cannot
  overwrite a newer save. No registry/worker lock held over filesystem I/O;
  the store's writer lock may span its own replacement transaction.
- Freeze one exact disk schema: sections 3/6 disagree on persisted provider,
  upstream, and public names. Re-resolve providers from config, reconstruct
  prefix/local rename honestly, and define alias/duplicate validation precisely.
- Define safe-text admission for route IDs and aliases too: known configured
  secrets/header values and full URLs must not persist. Route-only projection
  alone does not sanitize IDs. Never rewrite a destination to sanitize it.
- Byte caps do not bound `read`, `fsync`, or rename duration. State a truthful
  filesystem responsiveness assumption or an explicit shutdown tradeoff;
  preserve existing network drain guarantees without an unbounded join claim.
- Correct path expansion to Python `expanduser` semantics (no implicit env
  expansion), and add real cache concurrency/restore tests; existing registry
  race tests do not prove file-save ordering or cross-layer restore atomicity.
