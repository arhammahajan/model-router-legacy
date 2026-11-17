# Go Operational Read-Paths Contract (M4 next slice)

Status: implemented and reviewed. Root fixes cover busy-owner scheduling,
credential unions/scheme casing, source counts, array shape, and UTF-8 text limits.
The source facts and final ownership decisions below remain normative.

Scope: authenticated `GET /diagnostics` with the existing Python schema,
readiness/discovery summaries with truthful pre-success reporting, and CLI
`--validate-config` / `--check-readiness` (`--check` alias) / `--offline`
semantics. No listing, Muse/Gemini resources, affinity, `enabled=false`
migration, per-route dialect, `litellm_kwargs`, YAML, env-file, capability
work unless a source dependency below proves it is required.

## 1. Source truth (stable `HEAD:model_router/*`, design §10)

Design §10 (`rewrite-system-design.md:358-373`): explicit > llama >
catalog precedence; workers publish complete snapshots, stale retained on
failure; health/model-list read cached state, never trigger discovery;
preserve `/livez`, `/readyz`, authed `/diagnostics`, catalogs, both CLI
flags, bounded drain. Request pins one immutable snapshot.

### 1.1 Exact Python payloads (`discovery.py`, `http.py`, `cli.py`)

- Liveness: `{"status":"ok"}`, open, lock/client/clock independent
  (`discovery.py:1445-1447`).
- Readiness: `{"status":"ready"|"not_ready","ready":bool,
  "enabled_routes":int,"usable_routes":int,
  "reason":"usable_routes"|"no_usable_named_routes"}`. `usable` = enabled
  routes whose provider is not in
  `{s["provider"] for s in llama.servers if not s["reachable"]}`
  (`discovery.py:1449-1458`). `enabled_routes` counts effective named map
  keys including aliases (`routes` map, explicit + llama + catalog); `models`
  in diagnostics counts public canonicals only. Never use one
  `Snapshot.Models()` list for both counts. `GET /readyz` is open, maps
  `ready->200` / `not_ready->503`, body `{"status":<same string>}`
  (`http.py:do_GET`).
- `discovery_summary()`: only configured sources, each
  `{"stale","age_seconds","stale_age_seconds","consecutive_failures"}`
  (`discovery.py:1460-1472`).
- `_refresh_status(state,interval,error,now_mono)`: `last_success`,
  `last_attempt`, `next_attempt`, `consecutive_failures`,
  `age_seconds=max(0,now-last_success)|None`,
  `stale=(last_success is None or error or (interval>0 and age>=interval))`,
  `stale_age_seconds=(max(0,age-interval) if interval>0 else 0.0)|None`
  (`discovery.py:731-743`). Aggregate rule, not per-server rule.
- `_next_refresh(prev,interval,attempted,failed)`: failures `+1|0`;
  fail `delay=uniform(ceiling/2,ceiling)`, `ceiling=min(300,5*2^(n-1))`;
  success `delay=interval`; `next_attempt=completed+delay` iff
  `interval>0` else `None`; failure retains `last_success`
  (`discovery.py:712-729`). `refresh_seconds=0`: one attempt, never
  scheduled. Jitter is drawn once at attempt completion; the published
  deadline is the deadline waited on (see §3).
- `catalog_status()`: `enabled,url(sanitized)|None,models,loaded
  (last_success!=None),error,cached,succeeded_at(wall),refresh{above},
  unmapped_models:sorted(set-state.unmapped - routes)` (`:922-942`).
- `llama_cpp_status()`: `enabled,servers[],models(len public),
  loaded(by_server or last_success),error,refresh{...}` (`:1306-1324`).
  Per-server success: `url(sanitized),reachable:true,mode,provider,models,
  stale:false,error:None,last_success/attempt(mono),consecutive_failures:0,
  cached:false,succeeded_at(wall),+age_seconds,stale_age_seconds`
  (`:1271-1289`). Per-server failure: same keys, `reachable:false,
  mode:None,models=<retained count|0>,stale=(previous is not None),
  error=sanitized,last_success/cached/succeeded_at retained,
  last_attempt=now,failures=prev+1` (`:1151-1167`). Initial failure has
  `stale:false` (no previous); any later failure has `stale:true`.
  Per-server `age_seconds`/`stale_age_seconds` are derived at render from
  that server's own mono `last_success` and the interval; they never
  overwrite the persisted `.stale` boolean.
- Mixed fleet: any server error makes the aggregate refresh failed
  (`failed=True`), so the aggregate keeps the prior `last_success` even
  though each freshly reachable server advances its own `last_success`.
  Cached-restore llama aggregate refresh has `last_success=None` even when
  cached per-server times exist. Cached catalog refresh maps wall age onto
  mono: `last_success=nowMono-(wall-succeeded_at)`. Do not synthesize a
  cached aggregate time that Python never publishes.
- `diagnostics_payload()` pins one `self._registry`, sanitizes recursively:
  `status:"ok",providers,models,readiness{...},
  provider_details[{name,dialect,
  reachability:"unavailable"|"available"|"unprobed",enabled_routes}],
  catalog{...},llama_cpp{...},discovery_cache:dict(_cache_status)`
  (`:1483-1504`). `providers` = registry size; `models` = public
  canonicals; `provider_details[].enabled_routes` = effective named map
  keys per provider (aliases included). No headers/creds/transport
  kwargs/bodies/model-metadata.
- `_cache_status`: always `{enabled,load,write_error}` plus
  `expired_sources` after a successful loaded/empty restore (including zero)
  (`:613-614`): `{enabled,load:"disabled"|"missing"|"invalid"|
  "incompatible"|"configuration_changed"|"loaded"|"empty",
  write_error:None|"cache write failed"[,expired_sources:int]}`.
  `expired_sources` stays in `discovery_cache`, never in a llama `cached`
  flag. Preserve Go's `load:"skipped"` for bounded/canceled FS handoff as a
  declared extension. Cache-hit seed: routes with `cached:true,
  error:"cached discovery; live availability unverified",
  succeeded_at=wall-at,last_success=nowMono-(wall-at),last_attempt:None,
  failures:0` (`:564-607`). Restored llama servers report
  `reachable:false,stale:true,mode:None,cached:true` with retained times.
- Auth order (`http.py:do_GET`): `/diagnostics`: no configured keys ->
  `403 diagnostics_disabled` (Chat envelope) before any `401`; else
  unauthed -> `401 Invalid API key`; else `200`. `/v1/models|/models|
  /muse-code/models` (both prefixes): authed-headers-only -> `401`,
  no `?key`. Gemini `models.*` only accepts `?key=`; Chat endpoints never
  do. `authorized()`: empty keys -> true; else Bearer-strip +
  `x-api-key|api-key|x-goog-api-key` + Gemini `query_keys`
  (`discovery.py:789-811`). `server.auth_mode="none"+keys` is a startup
  conflict (`config.py:867`); Go keeps it explicit.
- CLI (`cli.py:132-214`): `--validate-config`: no App/probes/network,
  stdout JSON `{"status":"valid","network_checked":False}`, exit `0`;
  config/usage error exit `2`. `--check-readiness|--check`: build App (one
  discovery attempt), print summary + JSON
  `{**readiness,"discovery":summary}`, exit `0` ready / `3` unready.
  `--offline`+check: no network, JSON
  `{status:"indeterminate",network_checked:False,
  reason:"offline_readiness_requires_discovery"}`, exit `4`. Runtime check
  exception: log sanitized, exit `1`. `--offline --validate-config` is
  allowed (exit `0`); `--offline` with serve is a usage error (exit `2`).
  Catalog startup warns unmapped; llama logs per-probe deltas only.

### 1.2 Sanitization (`common.py`, `config.py:427`)

App-owned corpus: `api_keys`, provider `api_key`, URL passwords + URL
query values, sensitive header/kwarg values (`key|token|secret|password|
credential|headers` name match), bearer-tail split. `ErrorSanitizer`:
known-secret replace (plus quote/JSON encodings), `Bearer <tok>` redact,
`k=v` credential-shape redact, `https://user@` redact, `sk-/AIza/gsk_`
redact, non-printable blank, truncate `MAX_ERROR_MESSAGE`.
`_sanitize_details` recurses over the report: both mapping keys and
values are sanitized (`common.py:338-343`). Corpus URL values are decoded
exactly once before matching (Go: userinfo only). Cache admission
(`_cache_text`) is a different purpose (persistence allow-list) and must
not be reused for diagnostic rendering.

## 2. Go today (deliberately temporary, explicitly deferred)

- `server.go:305-315`: `/livez` ok; `/readyz` `{"status":"ok"}` vs
  `{"status":"not ready"}` (wrong shape, intentional placeholder);
  `/diagnostics` missing entirely; `/v1/models` only, header auth, minimal
  `{id,object,owned_by,metadata}` (full entry + Muse/Gemini projections
  deferred, no fabricated limits/capabilities/engine/display facts).
- `router/registry.go/snapshot.go`: Registry copies route layers + wall
  times (`catAt/catOK/llamaAt`) under `mu`; workers own
  `failures/lastErr/models/unmapped` (`worker.go`, `llama.go`); no
  monotonic attempt/next/stale/cached in `Snapshot`; no registry-owned
  status under `pubMu`.
- `discovery/cache*.go`: `CacheStatus{Load,ExpiredSources}` only; write
  errors log-only with no registry event; `Restore` publishes routes but
  no atomic load-status + cached-fact publication; missing/invalid paths
  risk marking `livePublished`.
- `cmd/model-router/main.go`: validate prints human `OK`, check uses
  `UsableCount` with exits `0/1` (placeholders); startup order is
  catalog-then-llama, one attempt each, then periodic workers.
- Classify `/readyz`-shape and CLI `0/1`-vs-`0/2/3/4` as intentional
  correctness changes, not regressions. Migrate old fixtures/tests to
  the §1.1 shapes before implementation lands.

## 3. Ownership decision (normative)

Request pins ONE immutable `*router.Snapshot` including diagnostic source
status. Never read live counters piecemeal from mutable workers on the
read path. Rationale: concurrent catalog+llama publications must stay
coherent; per-request worker reads race, double-count, and leak lock
ordering into handlers. No registry/worker/store lock is held on any read
path (`/livez /readyz /diagnostics`, models list, CLI validate/offline).

Smallest typed API (under existing publish `mu`, no parallel status
store; legacy parallel paths are migrated, not kept):

- `router.SourceEvent` (stored facts only, never derived values):
  `LastSuccess,LastAttempt,NextAttempt *Mono` (mono, optional presence;
  nil = unknown/never, never fake zero), `Failures int`,
  `Err string` (static sanitized sentinel), `Cached bool` (catalog/server only).
  `Mono`/`Wall` are branded `float64` types so wall/mono can never mix.
  No stored ages/staleness/loaded flag or second wall-success timestamp.
  Loaded derives from source facts/retained units; original wall success times
  remain registry-owned (`catAt/llamaAt`, branded `Wall`).
- `router.ServerEvent`: `Mode *string` (nil = unknown), `Models int`,
  `SourceEvent`. Reachability/stale derive from the same `LlamaLayer` state;
  URL/provider come from trusted config. Live counts use the same canonical
  publication normalization; stale failures retain prior per-server counts.
- `Registry` stages status layers next to route layers (`catEv
  LlamaAggEv`, `llamaEv map[string]ServerEvent` keyed by trusted provider
  name, `cacheEv CacheEvent{Load string,WriteErr *string,Expired *int}`) under
  the same `mu`. `CatalogAttempt{Event,Success *CatalogSuccess}` distinguishes
  failure (nil) from empty success; success carries entries/unmapped/wall time.
  `LlamaAttempt{Layer,AtWall,Aggregate,Servers}` carries the complete fleet.
  `CommitCatalog(attempt)` / `CommitLlama(attempt)` each rebuild the snapshot
  from retained route layers with fresh status and swap the pointer once.
  A failed attempt still publishes atomically: routes + timestamps
  retained, status updated. A partial llama fleet (some servers up, some
  down) publishes routes + aggregate status + per-server facts in ONE
  publication. There is no separate `NoteFailure` + `Publish` half-state.
  `Current()` stays the only reader. The registry already owns the
  coherent inventory `successAt` maps (`catAt/llamaAt`); no second
  timestamp source of truth is added.
- Workers compute events (attempt/next/backoff per §1.1, sanitized `Err`)
  and call exactly one publish per attempt, then schedule exactly the
  published deadline. Scheduling draws jitter once at completion,
  publishes `next_attempt=completed+delay`, and waits that deadline; the
  loop must not re-jitter via a separate `nextDelay` computation. Minimal
  seams: injected clock (mono + wall), injected jitter func, and a
  manual-refresh wakeup rule (a manual refresh that owns a source wakes
  the scheduler on completion; the scheduler excludes the owned source's
  old deadline so an overdue attempt cannot spin). Mono values serialize
  against one app-owned process-relative epoch shared by registry/workers/renderers;
  restored mono values may be negative. One injected `Clock.Sample()` returns a
  branded wall/mono pair. Absent times are null; a real sampled zero is valid.
  Existing `Worker.Failures()/LastError()` may remain only as thin
  snapshot selectors; duplicate mutable worker counters are removed, not
  kept as deprecated mirrors.
- Cache: `RestoreCached` atomically publishes `cacheLoad` status +
  catalog/per-server cached facts + routes. Missing/invalid outcomes are
  status-only publications made before any live attempt and must not set
  `livePublished`, so the later valid-startup-restore guard still works.
  Cache write errors are async registry publications preserving source
  layers (routes + per-server times untouched); `CacheStore.Status()`
  becomes a thin selector over the registry-owned `cacheEv`, not a mutable
  mirror. Cache write I/O never runs on network Stop/drain paths; existing
  network-Stop and `Cache.Close` guarantees are kept.
  Cancellation may publish only a `skipped` cache-status outcome; it never
  restores routes. Old pointer-only tests must distinguish this allowed status
  update from forbidden late helper publication after the call has returned.

## 4. Provenance, staleness, cache (transitions + null shape)

- `succeeded_at`: wall clock, disk age only. `last_*/next_*`, `age`,
  `stale_age`: monotonic clock. Never compare across clocks.
- Renderer captures ONE `nowMono` and ONE snapshot per report, then
  derives `age/stale/stale_age` by the §1.1 rule at render; frozen
  snapshots carry events/times only. `interval` is configured
  `refresh_seconds` (`0` = never stale by age, `next_attempt=None`).
- First failure (no prior success): routes empty, `loaded:false`,
  `stale:true`, failures 1, `next_attempt` per backoff. Empty success
  replaces (emptiness is success), `loaded:true`, `models:0`.
  Unreachable-with-prior: routes retained, persisted `stale:true`,
  excluded from usable count, still resolvable/listed. Never-succeeded
  llama server: no provider, no dynamic fallback. Dynamic-only config:
  usable 0.
- Cache restore marks `cached:true` + unverified error + wall time
  (§1.1); `load:"loaded"` when any valid unexpired unit survives (even empty),
  `empty` when no units survive,
  else `missing|invalid|incompatible|configuration_changed|disabled`.
  Restored-then-unrefreshed reports `reachable:false,stale:true,
  mode:None` (unknown, not `single`), same Python keys. Optional
  `expired_sources` appears after a successful loaded/empty restore;
  otherwise it is absent. Later write outcomes preserve this field's presence.
- `mode` (`single|legacy|router|llama-swap` via `_llama_mode`) is a
  bounded diagnostic fact from `/props`+rows (`:104-113`); `strata` is an
  engine, never a mode. Missing `/props` falls back to `single` as a
  valid source algorithm; no invented capabilities follow. Full
  metadata/capability rules stay rejected.

Field/null shape (Go renders exactly these keys): readiness
`{status,ready,enabled_routes,usable_routes,reason}`;
`discovery_summary` per configured source only
`{stale,age_seconds,stale_age_seconds,consecutive_failures}`;
`catalog_status` and `llama_cpp_status` per §1.1 with `*_success/*_attempt/
next_attempt/age_seconds/stale_age_seconds/succeeded_at` nullable;
per-server `{url,reachable,mode|null,provider,models,stale,error|null,
last_success|null,last_attempt|null,consecutive_failures,cached,
succeeded_at|null,age_seconds|null,stale_age_seconds|null}`;
`discovery_cache {enabled,load,write_error|null[,expired_sources]}`.
Source of each key is Python, not synthetic.

## 5. Security contract

- Order: `auth_mode=="none"+keys` is a startup conflict; empty inferred
  keys -> open only where Python is open (`/livez`, `/readyz`);
  `/diagnostics` closed by `len(keys)==0 -> 403 diagnostics_disabled`
  before any `401`/payload. `?key` never accepted on Chat read endpoints;
  no body/session/provider-key inputs in the report.
- Render only §1.1 keys; sanitize URLs/provider labels/errors with the
  app-owned `ErrorSanitizer` corpus (§1.2) at publish (static `Err`) and
  at render (URL strings), recursively over keys and values; decode URL
  values once (Go: userinfo). No new full-prod telemetry logging; keep
  `discovery_refresh` small summary only.
- Read paths (`/livez /readyz /diagnostics`, models list, CLI validate/
  offline-check) never dial network/FS nor trigger refresh; CLI online
  check performs exactly one bounded attempt per configured source,
  catalog-then-llama (unchanged deliberate order).

## 6. Build order, tests, proofs

Order: registry status layers + snapshot pin -> `/readyz` shape ->
`/diagnostics` (shape+auth+sanitize) -> discovery summaries -> CLI
exits/JSON. Update old `/readyz` payload + CLI `0/1` fixtures to §1.1
(migration, counted separately); new independent HTTP/CLI cases for
diagnostics. Do not claim existing registry tests prove diagnostics.

Migration inventory (exact): old `/readyz` `{"status":"ok"}` ->
`{"status":"ready"}`, `{"status":"not ready"}` -> `{"status":"not_ready"}`
only; `livez`/upstream-health strings are out of scope. Old CLI
intentional `1` (not-ready-or-error) splits into `3` unready vs `2`
config/usage; serve listen failure stays `1`; runtime check exception
stays `1`; JSON stays final line; `--check` stays alias of
`--check-readiness`; `--offline --validate-config` stays allowed (`0`),
`--offline` serve stays usage (`2`).

Required hermetic proofs (tempfiles/fakes, controlled `HOME/XDG`, fake
clocks, no sleeps; Go `/home/arhammahajan/sdk/go/bin/go`): one-snapshot
coherence under concurrent pubs; auth/isolation with no I/O counters;
full-shaped empty/discovered/stale/cache-fallback reports; freshness with
injected clock; secret redaction (query/userinfo/unknown patterns);
CLI exits `0/2/3/4` (+`1` runtime), JSON last-line, network counters,
offline no-network, no-cache FS isolation; freshness uses one pinned
clock; cache write errors preserve source layers; full 298 baseline + 78
runner regression accounting.

## 7. Explicitly not bundled + final ownership decisions

Not bundled: full model entry, Muse/Gemini projections, affinity/session,
token counting, retry/deadline, config migration beyond `none+keys`,
env-file/listing/capability/full-CLI flags, unsupported diagnostics knobs,
fake full model-router contracts.

Defaults frozen but reversible on source evidence: Go `CacheStatus`
carries `ExpiredSources` in `discovery_cache` only; per-server wall times
stay keyed by trusted provider name with URL in `ServerEvent.URL`;
CLI online-check bound per source reuses startup bounds (`catalogBound`,
`LlamaFleetBound`), no shared bound.

Share pure configured-secret extraction and text redaction, including encoded
forms and generic credential patterns, in a neutral package; do not copy the
cache sanitizer. Diagnostic text is redacted (controls normalized, max 4000
characters); cache admission remains reject/omit-only with its independent
UTF-8/ID/URL/length guards. Neither path reads process-wide secrets.
The registry owns one injectable clock and reference epoch; all workers and
renderers use it. Existing persistence timestamps stay wall-clock values.
No additional root approval is required before implementing this contract.
