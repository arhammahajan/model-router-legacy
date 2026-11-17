# Go Operational Read-Paths Contract (M4 next slice)

Status: held for root corrections below. Proposes the next read-path slice after
reviewed catalog/llama/persistence (`919bbc4`). No code changed here.

Scope: authenticated `GET /diagnostics` with the **existing Python schema**,
readiness/discovery summaries with truthful pre-success reporting, and CLI
`--validate-config` / `--check-readiness` (`--check` alias) / `--offline`
semantics. No listing, Muse/Gemini resources, affinity, `enabled=false`
migration, per-route dialect, `litellm_kwargs`, YAML, env-file, or capability
work unless a source dependency below proves it is required.

## 1. Source truth (stable `HEAD:model_router/*`, design §10)

Design §10 (`rewrite-system-design.md:358-373`): explicit > llama > catalog
precedence; workers publish complete snapshots, stale retained on failure;
health/model-list read cached state, never trigger discovery; preserve
`/livez`, `/readyz`, authed `/diagnostics`, catalogs, both CLI flags, bounded
drain. Request pins one immutable snapshot.

### 1.1 Exact Python payloads (`discovery.py`, `http.py`)

- Liveness: `{"status":"ok"}`, open, lock/client/clock independent
  (`discovery.py:1445-1447`).
- Readiness: `{"status":"ready"|"not_ready","ready":bool,
  "enabled_routes":int,"usable_routes":int,
  "reason":"usable_routes"|"no_usable_named_routes"}`.
  `usable` = enabled routes whose provider is not in
  `{s["provider"] for s in llama.servers if not s["reachable"]}`
  (`discovery.py:1449-1458`). `GET /readyz` is **open**, maps
  `ready->200` / `not_ready->503`, body `{"status":<same string>}`
  (`http.py:do_GET`).
- `discovery_summary()`: only configured sources, each
  `{"stale","age_seconds","stale_age_seconds","consecutive_failures"}`
  (`discovery.py:1460-1472`).
- `_refresh_status(state,interval,error,now_mono)`:
  `last_success,last_attempt,next_attempt,consecutive_failures,`
  `age_seconds=max(0,now-last_success)|None,`
  `stale=(last_success is None or error or (interval>0 and age>=interval)),`
  `stale_age_seconds=max(0,age-interval)|None` (`discovery.py:731-743`).
- `_next_refresh(prev,interval,attempted,failed)`: failures `+1|0`;
  fail `delay=uniform(ceiling/2,ceiling)`, `ceiling=min(300,5*2^(n-1))`;
  success `delay=interval`; `next_attempt=completed+delay` iff
  `interval>0` else `None`; failure retains `last_success`
  (`discovery.py:712-729`). `refresh_seconds=0`: one attempt, never scheduled.
- `catalog_status()`: `enabled,url(sanitized)|None,models,loaded
  (last_success!=None),error,cached,succeeded_at(wall),refresh{...above...},
  unmapped_models:sorted(set-state.unmapped - routes)` (`:922-942`).
- `llama_cpp_status()`: `enabled,servers[],models(len public),
  loaded(by_server or last_success),error,refresh{...}` (`:1306-1324`).
  Per server success: `url(sanitized),reachable:true,mode,provider,models,
  stale:false,error:None,last_success/attemp(mono),consecutive_failures:0,
  cached:false,succeeded_at(wall),+age_seconds,stale_age_seconds` (`:1271-1289`).
  Per-server failure: same keys, `reachable:false,mode:None,
  models=<retained count|0>,stale=(previous is not None),error=sanitized,
  last_success/cached/succeeded_at retained, last_attempt=now,
  failures=prev+1` (`:1151-1167`).
- `diagnostics_payload()` pins **one** `self._registry`, sanitizes recursively:
  `status:"ok",providers,models,readiness{...},
  provider_details[{name,dialect,
  reachability:"unavailable"|"available"|"unprobed",enabled_routes}],
  catalog{...},llama_cpp{...},discovery_cache:dict(_cache_status)`
  (`:1483-1504`). No headers/creds/transport-kwargs/bodies/model-metadata.
- `_cache_status`: `{enabled,load:"disabled"|"missing"|"invalid"|
  "incompatible"|"configuration_changed"|"loaded"|"empty",
  write_error:None|"cache write failed"}` (`:474-476,529-657`).
  Cache-hit seed: routes with `cached:true,
  error:"cached discovery; live availability unverified",
  succeeded_at=wall-at, last_success=now_mono-(wall-at), last_attempt:None,
  failures:0` (`:564-607`).
- Auth order (`http.py:do_GET`): `/diagnostics`: no configured keys ->
  `403 diagnostics_disabled` (Chat envelope); else unauthed ->
  `401 Invalid API key`; else `200`. `/v1/models|/models|/muse-code/models`
  (both prefixes): authed-headers-only -> `401`, no `?key`. Gemini
  `models.*` only accepts `?key=`; Chat read endpoints do not.
  `authorized()`: empty keys -> true; else Bearer-strip +
  `x-api-key|api-key|x-goog-api-key` + Gemini `query_keys`
  (`discovery.py:789-811`).
- CLI (`cli.py:132-214`): `--validate-config`: no App/probes/network,
  stdout JSON `{"status":"valid","network_checked":False}`, exit `0`;
  config/usage error exit `2`. `--check-readiness|--check`: build App (one
  discovery attempt), print summary + JSON
  `{**readiness,"discovery":summary}`, exit `0` ready / `3` unready.
  `--offline`+check: no network, JSON
  `{status:"indeterminate",network_checked:False,
  reason:"offline_readiness_requires_discovery"}`, exit `4`.
  Runtime check exception: log sanitized, exit `1`.
  Catalog startup warns unmapped; llama logs per-probe deltas only.

### 1.2 Sanitization (`common.py`, `config.py:427`)

App-owned corpus: `api_keys`, provider `api_key`, URL passwords +
URL query values, sensitive header/kwarg values (`key|token|secret|
password|credential|headers` name match), bearer-tail split.
`ErrorSanitizer`: known-secret replace (plus quote/JSON encodings),
`Bearer <tok>` redact, `k=v` credential-shape redact, `https://user@`
redact, `sk-/AIza/gsk_` redact, non-printable blank, truncate
`MAX_ERROR_MESSAGE`. `_sanitize_details` recurses over the report JSON.
Cache admission (`_cache_text`) is a **different purpose** (persistence
allow-list) and must not be reused for diagnostic rendering.

## 2. Go today (deliberately temporary, explicitly deferred)

- `server.go:305-335`: `/livez` ok; `/readyz` `{"status":"ok"}` vs
  `{"status":"not ready"}` (wrong shape, intentional placeholder);
  `/v1/models` only, header auth, minimal `{id,object,owned_by,metadata}`
  (full entry + Muse/Gemini projections deferred, no fabricated
  limits/capabilities/engine/display facts).
- `router/registry.go/snapshot.go`: Registry copies route layers + wall
  times (`catAt/catOK/llamaAt`) under `mu`; workers own
  `failures/lastErr/models/unmapped` (`discovery/worker.go:76-89`);
  no monotonic attempt/next/stale/cached in `Snapshot`.
- `discovery/cache_store.go:CacheStatus{Load,ExpiredSources}` only;
  write errors log-only. CLI `main.go`: validate prints human `OK`,
  check uses `UsableCount` with exits `0/1` (placeholders); startup order
  is catalog-then-llama, one attempt each, then periodic workers.
- Classify `/readyz`-shape and CLI `0/1`-vs-`0/2/3/4` as **intentional
  correctness changes**, not regressions. Migrate old fixtures/tests to
  the Python shapes in §1.1 before implementation lands.

## 3. Critical ownership decision

Request pins ONE immutable `*router.Snapshot` **including** diagnostic
source status. Never read live counters piecemeal from mutable workers on
the read path. Rationale: concurrent catalog+llama publications must stay
coherent; per-request worker reads race, double-count, and leak lock
ordering into handlers.

Smallest API (under existing `publishMu`, no parallel status store):

- `router.SourceStatus{LastSuccess,LastAttempt,NextAttempt *float64(mono),
  Failures int, Err string(static sanitized), Stale, Age, StaleAge float64/bool,
  Cached bool, SucceededAt *float64(wall), Loaded bool}` and
  `router.ServerStatus{URL,Provider string, Reachable bool, Mode *string,
  Models int, SourceStatus}` (wall+mono kept distinct, see §4).
- `Registry`: stage status layers next to route layers
  (`catSt LlamaAggSt`, `llamaSt map[string]ServerStatus`) under the same
  `mu`; `PublishCatalog(entries,unmapped,atWall,catSt)`,
  `PublishLlama(layer,atWall,aggSt,perServer)` swap pointer once.
  **New**: `NoteCatalogFailure(st)` / `NoteLlamaFailure(agg,perServer)`
  rebuild the snapshot from retained route layers with fresh status, so
  failed refresh keeps routes AND publishes atomic reader-visible
  counts/next-attempt. `Current()` stays the only reader.
- Workers compute status (attempt/next/backoff per §1.1, sanitized `Err`)
  and call exactly one of publish/note per attempt; `Failures()/LastError()`
  become deprecated mirrors of registry status. `CacheStore.Status()`
  stays load/write-only; expiration counts feed `llamaSt.Cached`, not a
  second reader path. Writer late I/O never holds `mu`/read locks.
- If CLI is blocked on status schema, split vertically: (a) registry
  status layers + snapshot pin; (b) `/diagnostics`+`/readyz` rendering;
  (c) CLI exit/JSON wiring. No horizontal "all CLI flags" work.

## 4. Provenance, staleness, cache (must be explicit)

- `succeeded_at`: wall clock, disk-age only. `last_*/next_*`, `age`,
  `stale_age`: monotonic clock. Never compare across clocks.
- `stale`, `age_seconds`, `stale_age_seconds` computed by the §1.1 rule
  at publish/read from the pinned snapshot; `interval` is the configured
  `refresh_seconds` (0 = never stale by age, `next_attempt=None`).
- First failure (no prior success): routes empty, `loaded:false`,
  `stale:true`, failures 1, `next_attempt` per backoff. Empty success:
  replaces (emptiness is success), `loaded:true`, `models:0`.
  Unreachable-with-prior: routes retained, `stale:true`, excluded from
  `UsableCount`, still resolvable/listed. Never-succeeded llama server:
  no provider, no dynamic fallback. Dynamic-only config: usable 0.
- Cache restore marks `cached:true` + unverified error + wall time (§1.1);
  `load:"loaded"|"empty"` only when rows survive validation, else
  `missing|invalid|incompatible|configuration_changed|disabled`.
  Restored-then-unrefreshed reports `reachable:false, stale:true,
  mode:None` (unknown, not fake `single`), same Python keys.
- `mode` (`single|legacy|router|llama-swap|strata` via `_llama_mode`) is a
  bounded diagnostic fact from `/props`+rows; `props` validation only,
  no enrichment claims. Full metadata/capability rules stay rejected.

## 5. Security contract

- Order: `auth_mode=="none"+keys` is a startup conflict (`config.go:679`);
  empty inferred keys -> open only where Python is open (`/livez`,
  `/readyz`); `/diagnostics` closed by `len(keys)==0 -> 403` before any
  `401`/payload. `?key` never accepted on Chat read endpoints; no
  body/session/provider-key inputs in the report.
- Render only §1.1 keys; sanitize URLs/provider labels/errors with the
  app-owned `ErrorSanitizer` corpus (§1.2) at publish (static `Err`) and
  render (URL strings), recursively. No new full-prod telemetry logging;
  keep `discovery_refresh` small summary only.
- Read paths (`/livez /readyz /diagnostics`, models list, CLI validate/
  offline-check) never dial network/FS nor trigger refresh; CLI online
  check performs exactly one bounded attempt per configured source,
  catalog-then-llama (unchanged deliberate order).

## 6. Build order, tests, proofs

Order: registry status layers -> `/readyz` shape -> `/diagnostics`
(shape+auth+sanitize) -> discovery summaries -> CLI exits/JSON.
Update old `/readyz` payload + CLI `0/1` fixtures to §1.1 (migration,
counted separately); new independent HTTP/CLI cases for diagnostics.
Do not claim existing registry tests prove diagnostics.

Required hermetic proofs (tempfiles/fakes, controlled `HOME/XDG`,
fake clocks, no sleeps; Go `/home/arhammahajan/sdk/go/bin/go`):
one-snapshot coherence under concurrent pubs; auth/isolation with no I/O
counters; full-shaped empty/discovered/stale/cache-fallback reports;
freshness with injected clock; secret redaction (query/userinfo/unknown
patterns); CLI exit `0/2/3/4` (+`1` runtime), JSON last-line, network
counters, offline no-network, no-cache FS isolation; full 298 baseline +
78 runner regression accounting.

## 7. Gaps explicitly not bundled / ambiguities

Not bundled: full model entry, Muse/Gemini projections, affinity/session,
token counting, retry/deadline, config migration beyond `none+keys`.
Ambiguities (reversible): Go `CacheStatus.ExpiredSources` has no Python
field -> carry inside `llamaSt.Cached`, not top-level; per-server wall
times retained map keyed by URL vs generated provider name -> follow Go
`llamaOrder` (provider) with URL in `ServerStatus.URL`; CLI online-check
bound per source -> reuse startup bounds (`catalogBound`,
`LlamaFleetBound`), no shared bound.

## 8. Root review — required corrections before implementation

- Python `_load_discovery_cache` does publish `expired_sources` in cache status
  (`discovery.py:613-614`). Keep the count there; it is never a llama `cached` flag.
  Cache load/write status must join the pinned registry report; do not read the
  mutable store piecemeal or leave write failures log-only.
- `_llama_mode` is exactly `single|legacy|router|llama-swap` (`:104-113`);
  `strata` is an engine, not a mode. Per-server `stale` is retained-on-failure,
  false on initial failure; aggregate refresh stale is computed differently.
- Readiness/provider `enabled_routes` count effective named map keys, including
  aliases (`:1449-1458,1496-1499`); diagnostic `models` counts public canonicals.
  Preserve reservations/precedence without using `Models()` as the route count.
- Store events/times/provenance only; derive age/stale at one captured read-time
  monotonic sample, never freeze ages in a snapshot. Brand wall/mono values and
  model absent times explicitly. Draw jitter once per attempt; publish and
  schedule that exact deadline, including manual-refresh wakeup semantics.
- Remove duplicate mutable worker counters rather than deprecating mirrors;
  existing accessor methods may become thin snapshot selectors. Cache status
  is also registry-owned, with no worker/store locks held by read handlers.
- A mixed-result llama fleet advances successful server times, but aggregate
  refresh is failed when any server fails. Restored llama aggregate refresh has
  no last-success even when per-server restored times exist. Do not synthesize it.
- Freeze typed source-publication/status APIs, cache-writer status events, and
  restore-status seeding as one coherent model, not a parallel reporting store.
  Keep cache writes off network Stop/drain paths and no metadata/enrichment creep.
