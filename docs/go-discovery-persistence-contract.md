# Go discovery persistence contract (M4 slice)

Status: implemented; independent security and lifecycle reviews accepted.
No full-parity/production claim.
Revises and replaces the §3/§4/§6
sketch held in `c419fae`; no contradictory appendix is kept.
Scope: smallest useful optional `[discovery_cache]` slice grounded in
Python `config.py` / `discovery.py` at HEAD. Owns only this file.

Source evidence (stable `git show HEAD`, working tree untouched):
`model_router/config.py` (`DiscoveryCacheConfig`, `build_config`,
`_config_secrets`, `_config_number`), `model_router/discovery.py`
(`_discovery_cache_identity/sanitizer/_cache_text/_cache_contract/
_cache_metadata/_atomic_discovery_cache_write/_cached_route/_load/
_write_discovery_cache`, `refresh_catalog/refresh_llama_cpp`,
`_publish_registry`), `model_router/common.py` (`ErrorSanitizer`),
`model_router/constants.py` (`DISCOVERY_CACHE_VERSION=1`,
`DISCOVERY_CACHE_MAX_BYTES=8MiB`); original design
`/home/arhammahajan/dev/model-router/docs/rewrite-system-design.md`
§10 (read-only). Go: `internal/config/{config,catalog,llama}.go`,
`internal/router/registry.go` (`PublishCatalog/PublishLlama`,
`buildSnapshot`, `copyCatalogEntries/copyLlamaLayer`),
`internal/discovery/{worker,llama,fetch}.go`,
`cmd/model-router/main.go`, `internal/server/server.go`.

## 1. Python semantics to preserve

Config: `[discovery_cache]` absent = disabled. Present requires
`path: nonempty str` and `max_age_seconds: finite positive number
<= threading.TIMEOUT_MAX`; `0` is a startup error, not "always
expired" (`_config_number` without `zero=True`; default `86400` only
applies once the table exists). Unknown keys rejected by
`_config_table`. Go mirrors: absent = nil/disabled, `0`/negative/
non-finite/oversize = startup error value-free, unknown keys = error.

Identity: `sha256(canonical JSON)` over providers (full `vars()`,
incl `base_url/api_key/headers/timeout/litellm_kwargs`), explicit
models, catalog (`url/headers/model_providers/rules/metadata_source`),
llama (`servers[]` full vars in order, global
`headers/prefix/expose_aliases/context_fallback/limit_overrides`).
Excluded: intervals, ingress auth, retry. Only the hex digest reaches
disk. Any credential/URL/header rotation invalidates
(`load=configuration_changed`, fall through to network). Go hashes
the same logical inputs from validated structs, never raw TOML, and
persists digest only. Exact fingerprint projection is required; no
claim of hash-byte compatibility with Python is made.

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
before any background thread. Load publishes one immutable snapshot
first; live refresh then overwrites per source. Catalog success (even
valid-empty) replaces, including empty; failure retains previous with
`error` + backoff. Llama success publishes per server; later
per-server failure retains last-good as stale
(`reachable=False,stale=True,cached=True`, `last_success/
succeeded_at` carried over); initial failure leaves inactive. Llama
writes only when `reachable>0` or no servers; catalog writes on every
success. Monotonic `RefreshState` drives staleness; wall
`succeeded_at` drives disk age only.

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
  commit only with a validated `PublishLlama`.

## 3. Frozen API (minimal typed units, migrate callers)

New module `internal/discovery/cache.go` (pure validation + one
owner). No parallel state, no config-reload framework. Caller
migration, not duplication: `PublishCatalog/PublishLlama` gain an
explicit wall-clock `successAt` parameter (live probes pass probe
completion wall time; restore passes the decoded disk time, §4), and
the registry stores per-layer success times next to the staged
layers (`catAt` + `catOK`; `llamaAt map[provider]wall`):

```go
type DiscoveryCacheConfig struct { Path string; MaxAgeSeconds float64 }
type CachedRoute struct { ID string; Aliases []string } // IDs only, §5/§6
type CachedUnit struct { At float64; Routes []CachedRoute }
type CachedInventory struct { Catalog *CachedUnit; Llama map[int]*CachedUnit }

// router: optional catalog unit; llama units keyed by trusted provider name.
type CatalogInventory struct { Entries []CatalogEntry; SucceededAt float64 }
type LlamaInventory struct { Entries []LlamaEntry; SucceededAt float64 }
type DiscoveryInventory struct { Catalog *CatalogInventory; Llama map[string]LlamaInventory }
func (r *Registry) RestoreCached(inv DiscoveryInventory) error
func (r *Registry) ExportDiscovery() DiscoveryInventory
func LoadDiscoveryCache(path string, maxAge float64, nowWall float64) (CachedInventory, CacheStatus, error)
func (s *CacheStore) Restore(ctx context.Context, llamaW *LlamaWorker) CacheStatus
func (s *CacheStore) NotifyDirty()
func (s *CacheStore) Close(ctx context.Context) // quiesce and bounded best-effort flush
```

`ExportDiscovery` returns deep copies of the staged source layers
(catalog entries incl. `Upstream`, per-server llama entries incl.
per-server aliases) plus their original wall success times, copied
under the short publish mutex. It never reads `Snapshot.Models()`:
the public list merges servers, drops hidden per-server routes,
aliases, and collision detail, and carries no timestamps. Saves
use the exported times verbatim and never advance TTL.

## 4. One transactional restore (no partial publication)

Restore is exactly one validated build plus one atomic pointer store:

1. `LoadDiscoveryCache` decodes and validates everything (shape,
   version, identity, per-unit times, every route ID/alias per §6)
   into a `CachedInventory` before touching the registry.
2. `Restore` reconstructs candidate layers using trusted config only
   (§5), then calls `RestoreCached` once. `RestoreCached` validates
   both layers, runs one `buildSnapshot`, and only then assigns the
   staged layers, the per-layer success times, and the snapshot
   pointer together under the publish mutex. Restore is startup-only: reject
   if any live discovery publication has already committed, even after a slow load.
3. Any validation/build failure leaves the pointer and both staged
   layers unchanged (`load=invalid`, empty seed, proceed to
   network). Two sequential `Publish*` calls are forbidden for
   restore: they would publish catalog while llama fails.
4. Only after `RestoreCached` succeeds does `Restore` seed llama
   worker retention from the restored inventory: for each restored
   server, `active=true` + `retained[name]=entries` under the
   worker's existing `stateMu`, marked `UnreachableStale`, never
   `Reachable`. Unseeded, the first failed probe would see
   `active=false` and drop restored routes. Catalog needs no
   seeding (failure retains by publishing nothing; empty success
   clears, mirroring Python). Fresh per-source failure after
   restore retains the restored layer with its original success
   time; success replaces it and carries the new probe time.

## 5. Exact route-only disk schema (v2)

Go schema `go-discovery-cache/2`, `schema_version: 2`. A Python `v1`
file loads as `incompatible` (network path), never parsed. Go never
writes `v1`. Endpoints, keys, headers, metadata, and capabilities
are never persisted and never read.

```json
{"schema_version": 2, "identity": "<hex>",
 "catalog": {"succeeded_at": 0.0, "models": [{"id": "m", "aliases": []}]} | null,
 "llama": {"<server-index>": {"succeeded_at": 0.0,
   "models": [{"id": "m", "aliases": ["<full-alias>"]}]}}}
```

Provider is implied by section and re-resolved from trusted config,
never stored: catalog rows re-resolve via `model_providers/rules`
(the row is skipped when no provider matches, as Python continues);
llama section `<index>` selects the configured server in order and
rebuilds provider from `LlamaProviders()`. Catalog `name=id`; llama
`name=prefix+(id=="local" ? "local-llama" : id)`, preserving raw upstream `id`;
aliases are full published alias names and must all carry `prefix`
when `expose_aliases` is set; any alias on a catalog row, or any
llama alias without the prefix while aliases are exposed, rejects
the whole file; when aliases are not exposed any stored alias
rejects the whole file. Duplicate canonical IDs, duplicate aliases,
alias-vs-canonical collisions, and unknown `llama` index keys
reject the whole file on read. Save normalizes each source's rows in order:
first canonical wins, then first alias wins, suppressed rows contribute no aliases;
reuse publication collision rules, independently per server before cross-source
precedence. Unsafe rows are omitted; never write a file the reader would reject.
Hidden per-server layers are
preserved per index, never merged. `8MiB` cap shared with Python.
Top-level and per-unit shapes are closed: unknown keys reject.

## 6. Safe-ID admission (route-only is not sanitization)

Every persisted `id`/alias must pass all of: valid UTF-8, `str`,
nonempty, `len <= 2048` bytes, no case-insensitive `https?://`
substring (rejects full URLs even with unknown credential parameter
names), and unchanged by the cache secret sanitizer built only from
read-validated config. Secret corpus: resolved `api_key` values
(incl env/file-resolved literals), sensitive header values, and for
each configured URL (`base_url`, catalog `url`, llama server URLs)
the percent-decoded `userinfo` (username/password) and
percent-decoded query values (`parse_qsl(keep_blank_values=True)`
semantics); bearer-stripped token forms and quote/JSON-encoded
secret shapes are covered because the sanitizer matches them.
Admission is omission, never rewrite: an unsafe ID/alias omits that
row on save (catalog row omitted; llama row omitted) and rejects
the whole file on load. Conservative false positives (a model ID
that happens to equal a secret or match a secret pattern) are
explicitly accepted: the row is dropped, the destination is never
rewritten. No file errors, paths, bodies, or secrets are logged;
statuses and log lines are value-free. Credential rotation changes
the identity digest and invalidates the cache
(`configuration_changed`).

## 7. Single-writer save serialization

Capture → encode → write → rename; no registry or worker lock is
held across filesystem I/O. One I/O owner serializes the entire capture-to-replace
transaction; there is no public save-from-old-snapshot API:

1. Consume a coalesced notification; capture only inside the single writer.
2. Coherent copy: `ExportDiscovery()` under the short publish
   mutex; release before encoding. Encoding uses only the copy.
3. Replace: encode; `mkdir
   0700`; `mkstemp` in target dir; `fchmod 0600`; write; file
   `fsync`; `rename`; dir `fsync`; unlink this transaction's temp on failure.
   Later notifications capture the latest layers after this transaction;
   older captures cannot overtake newer writes. Write failure sets a value-free status;
   in-memory state is unaffected.

## 8. Honest filesystem boundary and I/O ownership

`8MiB` byte caps and `O_NONBLOCK` on regular files do not bound
`read`/`fsync`/`rename` latency. No claim otherwise is made, and
`syncSave` is never placed on the network-worker stop critical
path with a bounded-shutdown assertion.

- One minimal cache I/O owner (not a framework): `CacheStore`
  owns a depth-1 coalesced dirty slot. Network workers only call
  `NotifyDirty()` after a successful publish; they never write
  files and never publish from a file goroutine. The owner
  exports, encodes, and replaces as in §7.
- Startup read crosses the FS boundary with a context/deadline
  result handoff: `main` runs read+validate in a helper with a 2s handoff deadline
  and selects on `sigCtx`/deadline. Cancellation abandons the
  result and proceeds to the network path; it cannot cancel a
  kernel regular-file syscall already issued, which is stated, not
  hidden. Load happens before the first probe; on cancel/timeout
  the load is skipped (`load=skipped`, empty seed).
- Shutdown: stop new notifications first; bounded best-effort
  flush of at most one coalesced save inside the existing process
  drain budget; the process may exit without joining a stalled
  regular-file syscall. Close rejects new notifications; its one pending
  flush may issue writes during drain.
  Already-running transactions may finish after Close returns on its deadline;
  the file stays atomic old-or-new. Known temporary files are removed on ordinary
  failure; hard exit can leave a `0600` temp. Never glob-delete other writers' temps.
  Process-owned lifetimes only: signal/listen failure performs no
  late publish. `--validate-config` performs no file or network
  I/O even with cache configured.

## 9. Startup / refresh / shutdown order

1. Parse+validate config (incl new table) in `config.Load`.
2. `reg := router.NewRegistry(cfg)`; `srv := server.NewWithRegistry`
   (still I/O-free; no filesystem import in `server`).
3. Cache enabled: `store.Restore(...)` with wall clock; statuses
   `missing/incompatible/configuration_changed/loaded/empty/
   invalid/skipped` plus `expired_sources` count. Any failure →
   empty seed, one value-free line.
4. `--validate-config`: exit 0 without disk or network.
   `--check-readiness`: restore, then bounded `RefreshOnce` per
   source, then `UsableCount` gate.
5. Serve: install signal context, restore, bounded `RefreshOnce`
   catalog then llama, abort on `sigCtx.Err()`, bind, `Start`
   workers (no-op when `refresh_seconds==0`), serve with the
   existing bounded drain (`drainTimeout` unchanged).
6. Writes: catalog notifies after every successful publish; llama
   notifies only when `reachable>0` (or no servers), mirroring
   Python. Lock order is fixed: registry publish mutex (brief,
   copy-out) → worker `stateMu` (seed) → store mutex (replace);
   never hold one across the next; `attemptMu` TryLock unchanged.
7. Close the cache under the same absolute drain deadline, alongside HTTP drain;
   no extra post-drain flush or unbounded join. CLI/listen-failure cleanup gets 2s.

## 10. Validation rules (exact deltas from the held draft)

Path: `~`/`~/` expands via home directory; `~other` startup-rejects (portable subset
of Python `expanduser`). No environment expansion is performed by the cache
module itself (config-layer `${VAR}` expansion already happened
before validation, if at all). Empty-after-trim path is a config
error; parent created `0700`. `max_age_seconds`: finite,
`0 < v <= maxTimeoutSeconds`, else startup error. File:
symlink/non-regular/wrong-uid/group-or-other-bits/oversize →
`invalid`. Per-unit `{succeeded_at: finite wall, 0 <= at <= now,
models: list}`; per-row `{id: safe, aliases: []safe}`.

## 11. Tests (hermetic; cache races are new tests, not reuse)

- `config`: absent=nil; `0`/negative/NaN/Inf/oversize=error;
  unknown key=error; empty path=error; `~` expands, `$VAR`
  does not gain a second expansion in the cache module.
  Rotation test flips one credential/URL/header/rule/prefix and
  expects `configuration_changed`.
- `router`: `RestoreCached` with a failing second layer leaves
  pointer and both staged layers unchanged; `ExportDiscovery`
  round-trips per-server hidden routes/aliases the public list
  cannot see; unknown provider rejects the whole restore; stale
  entries stay unready (`UsableCount` excludes unreachable).
- `discovery/cache` (new, hermetic tempdirs only: `t.TempDir`,
  controlled `HOME`, `O_NOFOLLOW` symlink case, `0600/0700` bits,
  `8MiB+1` oversize, `v1`→`incompatible`,
  rotated-identity→`configuration_changed`, expired-per-source,
  future-time invalid, catalog-with-aliases invalid, secret-echo
  ID omitted on save and rejected on load, full-URL ID rejected):
  restore-atomicity (fault injected between layers →
  unchanged), stale-timestamp retention (fresh failure keeps
  original `At`), save-ordering (older export never overwrites
  newer; gated I/O proves single-writer capture ordering). Existing registry race tests
  are cited as insufficient for file-save ordering and
  cross-layer restore atomicity; these tests replace that claim.
- `CLI`: `--validate-config` performs no file/network I/O even
  with cache set; shutdown tests prove no new notifications after Close, bounded
  return on stalled I/O, no late restore publication, and unchanged HTTP drain.

## 12. Accepted trades vs Python

Route-only (no enrichment): restored rows render with empty
metadata until the first live probe enriches them; `/v1/models`
shape unchanged, fields absent. Go owns schema v2; Python v1 is
read as `incompatible`. Bounded best-effort write may exit
without joining a stalled syscall (file stays atomic old-or-new).
Exact limits: `8MiB` shared cap, `<=2048`-byte IDs, closed shapes,
queue depth 1 (coalesced), lock order §9, startup paths §9.
Root accepts route-only for this slice; metadata/capability projection needs
separate review. TTL `0` stays a config error; disabling removes the table.
Restored llama stays stale/unready; restored catalog counts ready. Live success
updates only that source's timestamp (only reachable llama servers); retained
stale units keep their original time. Source-owned times survive notifications.
