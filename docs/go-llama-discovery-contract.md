# Go Llama-Discovery Contract (M4-llama slice)

Status: design under root correction, not an implementation gate yet. No code.
Base: `68b219d` (catalog slice accepted, dynamic
whitespace fix in). This doc owns the smallest next llama-only vertical slice.
It creates no other files and changes no existing docs/tasks/config/tests.
Persistence (`[discovery_cache]`), capability/limit enrichment, full model
shapes, diagnostics detail, per-route `dialect`, and `bearer_session_compat`
stay deferred with startup rejection preserved.

Python stable source: `HEAD:model_router/{config,discovery,http}.py`.
Go baseline: `internal/{config,router,snapshot,registry,discovery,server}`,
`cmd/model-router/main.go` at `68b219d`. Nothing here runs live APIs;
probes are hermetic fakes only.

## 1. Source facts (exact, not invented)

- Config (`config.py:646-810,1185-1225`, `constants.py:69-73`): `[llama_cpp]`
  keys only `headers|servers|ports|timeout|refresh_seconds|context_fallback|`
  `limit_overrides|prefix|aliases|compatibility` plus credential fields.
  `compatibility` is `strict|lossy` (default `strict`). `timeout` = per-probe
  bound, default `2.0`, finite `0<timeout<=TIMEOUT_MAX`. `refresh_seconds`
  default `30.0`, finite `>=0`; `0` = exactly one startup attempt, never
  scheduled. `context_fallback` positive int, default `128000`.
  `limit_overrides[model]` keys subset of `LLAMA_LIMIT_FIELDS`, values
  int>=minimum or null. `prefix` string (default `""`), `aliases` bool
  (default `True`). `ports` int array `1..65535`, each becomes
  `http://127.0.0.1:<port>` appended after `servers`; URL set deduped.
  Empty servers+ports falls back to `LLAMA_SERVER_URL` env split on `[;,]`,
  else `http://127.0.0.1:9931`. Server entry is a URL string or
  `{url,name,headers}` + credential keys; URL must be `http(s)://`, trailing
  `/` stripped. Explicit `name` must be unique and must not collide with
  `[providers]` names (startup reject). Generated name:
  `"llama-"+sanitized(netloc+path)` (`[^A-Za-z0-9_.-]`→`-`), uniquified with
  `-2,-3...` against explicit+provider names (`_llama_provider_name`).
  Unknown tables/keys still startup-reject (`build_config`, `_config_table`).
- Provider identity (`discovery.py:486-496`, `config.py:1221-1225`): generated
  provider per server, dialect always `openai-chat`, `base_url=url+/v1`
  (append unless already `/v1`-suffixed), `api_key=server.api_key`,
  `headers={global llm headers + server headers}`, `timeout=DEFAULT_TIMEOUT`
  (600, generation default — not the probe timeout),
  `litellm_provider=openai`, `drop_params=(compatibility==lossy)`,
  `llama_cpp=(engine!=strata)`. Endpoints/keys/dialects come only from
  trusted config. Payload never supplies them.
- Probe order (`discovery.py:955-1015`, pool `min(8, servers)` threads):
  `GET /health` (`>=400` = server error) → `GET /v1/models`
  (`raise_for_status`; mapping→`data` else `models` else bare value; must be
  list; non-mapping rows dropped) → `GET /props?autoload=false` (optional:
  `>=400` or exception → `{}`). All three carry `User-Agent` + trusted llama
  headers + `Authorization: Bearer <server key>` when configured, each under
  `Timeout(probe_timeout, connect=probe_timeout)`. Router-mode fan-out
  (`GET /props?model=<id>&autoload=false` per loaded/sleeping row, responses
  with `role==router|src==llama-swap` discarded) feeds limits only.
- Row mapping (`discovery.py:1113-1195`): skip non-string/blank IDs after
  strip; `public_name = prefix + ("local-llama" if id=="local" else id)`.
  Skip on collision with explicit names or already-published routes
  (first wins — no last-wins, unlike catalog). Aliases from
  `meta.llamaswap.aliases` else row `aliases` (string→single), stripped,
  blanks dropped; added only if `expose_aliases`, each prefixed, each
  collision-skipped. `Route` pins trusted provider, `upstream_model` = raw
  stripped ID, dialect from provider.
- Mode (`discovery.py:104-112`): `props.src==llama-swap`→`llama-swap`;
  `props.role==router`→`router`; first row has `max_model_len`→`legacy`;
  else `single`. Router/swap global props never describe a model; only
  per-model `autoload=false` props do. Status filter: router mode keeps only
  `status.value in (loaded, sleeping)`; single/legacy default to `loaded`.
- Precedence/publish (`discovery.py:747-786,1511-1550`):
  `routes={**catalog.routes,**llama.routes,**explicit}` (explicit wins);
  `public` order explicit, llama, catalog; explicit names+aliases reserve
  names. Resolve: explicit hit (disabled→`None`, reserved, no fallthrough)
  → merged-routes hit → catalog-`unmapped` raises `404
  model_endpoint_unknown` → dynamic `provider/model` (provider must exist,
  `upstream.strip()` nonempty) → `None`.
- Unreachable (`discovery.py:1072-1089,1143-1185,1450-1458`): per-server
  failure retains that server's last good routes (`stale=True`, error kept,
  `last_success` preserved, failures increment); other servers publish
  normally. Readiness subtracts unreachable providers:
  `usable=sum(enabled routes whose provider reachable)`; `ready=usable>0`.
  Catalog staleness never affects readiness; llama unreachability does.
  `/livez` never touches state; `/readyz|/v1/models|/diagnostics` read the
  cached snapshot and never dial out.
- Scheduling (`discovery.py:462-483,660-730`): one synchronous
  `refresh_llama_cpp(force=True)` + `refresh_catalog(force=True)` at startup
  (cache load first, persistence deferred in Go). Overlapping refreshes
  return immediately (per-source `Lock`, `blocking=False`, even forced).
  Backoff shared with catalog: `ceil=min(300,5*2^(n-1))`,
  `delay=uniform(ceil/2,ceil)`; success waits `refresh_seconds`;
  `refresh_seconds=0` schedules nothing (`next_attempt=None`). One worker
  thread serves both sources; `stop()` joins it (restartable),
  `close()` joins then releases transports. Stale =
  `last_success is None or error or (interval>0 and age>=interval)`.

## 2. The layer-loss problem and the fix

`Registry.PublishCatalog` rebuilds from the immutable static seed, so a naive
second `PublishLlama` from the same seed would drop the catalog layer and vice
versa. Fix: keep small typed per-source layers in the Registry and rebuild one
complete Snapshot from `static + catalogLayer + llamaLayer` on every publish.

```go
// internal/router — registry.go grows; snapshot.go gains llama fields only.
type LlamaEntry struct {
    Name, Provider, Upstream string
    Metadata                 []byte // verbatim row metadata copy, else absent
}
type LlamaLayer struct {
    Providers   map[string]*config.Provider // generated, trusted config only
    Entries     []LlamaEntry                // public names in publish order
    Unreachable map[string]struct{}         // provider names currently failing
}
type Registry struct {
    static *Snapshot
    mu     sync.Mutex // serializes layer update + rebuild + Store only
    catE   []CatalogEntry
    catU   []string
    llama  LlamaLayer
    ptr    atomic.Pointer[Snapshot]
}
func (r *Registry) Current() *Snapshot // unchanged: Load once per request
func (r *Registry) PublishCatalog(entries []CatalogEntry, unmapped []string) error
func (r *Registry) PublishLlama(layer LlamaLayer) error
// Both: lock mu, replace only their own layer, rebuild complete Snapshot
// from static+layers via one buildSnapshot helper, Store atomically.
```

`Snapshot` gains `llama []config.Model`, `llamaIndex map[string]int`,
`llamaProviders` (subset view, defensive copies), `unreachable` set.
`NewWithCatalog` is refactored into `buildSnapshot(static, catE, catU, llama)`
— no caller passes a whole replacement config, no `ReplaceConfig`, no
framework, no stubs. Unknown llama provider names are a publish-time error
(same value-free sentinel style as catalog).

Resolve precedence becomes: explicit → llama hit → catalog hit →
catalog-unmapped fault → dynamic → miss. `UsableCount/Ready` count enabled
explicit + catalog + llama routes whose provider is not in `unreachable`.
`Models()` appends llama routes after explicit, before catalog (Python public
order), enabled-only, deep copies. No other read-path change; handlers keep
pinning `Current()` once.

`Server` construction stays I/O-free. Only `main` owns worker lifetimes.

## 3. Config contract (llama-only additions)

Reuse the existing TOML/credential/header helpers; add one table:

- `[llama_cpp]`: `servers`, `ports`, `timeout` (probe bound),
  `refresh_seconds`, `prefix`, `aliases`, `headers`, per-server
  `{url,name,headers}` + existing credential keys. Validation mirrors Python
  §1 (URL scheme, port range, dedup, env fallback chain, explicit-name
  reservation against `[providers]` + generated-name uniquification).
- `compatibility`: accept `strict` only this slice; `lossy` startup-rejects
  (its `drop_params` transport behavior is unimplemented — silent accept
  would lie). `context_fallback` + `limit_overrides`: accepted and validated
  but stored-only; routing/metadata ignore them until the enrichment slice.
  Non-empty `limit_overrides` does not change routes (documented, not
  silent: the contract states limits are unimplemented).
- `[discovery_cache]`, `metadata_source`-style enrichment, per-route
  `dialect`, `bearer_session_compat=true` remain startup-rejected, unchanged.

## 4. Probe worker (no shared worker copies)

New `LlamaWorker` in `internal/discovery`, mirroring `Worker` structure but
owning only llama I/O. Shared reuse without copying: `BackoffCeiling`,
`fetchClient`-style constructor (redirects disabled, `DisableCompression`
with explicit identity/gzip handling), whole-probe `http.Client{Timeout:
probe_timeout}` (intentional simplification of Python's per-phase timeout,
same rationale as catalog §6), value-free sentinel errors, `StripModelID`.

```go
type LlamaWorker struct { /* cfg, providers, reg *router.Registry, client, attemptMu, stateMu, failures, lastErr, counts, stopCh/stopOnce, loopDone, started */ }
func NewLlamaWorker(cfg *LlamaConfig, providers map[string]*config.Provider, reg *router.Registry) *LlamaWorker
func (w *LlamaWorker) RefreshOnce(ctx context.Context)
func (w *LlamaWorker) Start(ctx context.Context) // no-op when RefreshSeconds==0
func (w *LlamaWorker) Stop()
```

Behavior: parallel per-server probes (bounded semaphore, default `min(8,
servers)` goroutines — no new dependency); per-server result or value-free
error; retain previous good routes per unreachable server (stale kept, same
as Python); publish one `LlamaLayer` via `Registry.PublishLlama`; failures
use the shared backoff math; `Stop` cancels in-flight probes via worker
context and joins loop + attempt (idempotent, same pattern as catalog
`Worker.Stop`). No per-model `/props` fan-out this slice (limits deferred);
router-mode status filter (`loaded|sleeping` only) still applied because it
changes routing, not just limits (see §7/A1).

Fetch policy: `GET {server}/health`, then `GET {server}/v1/models`, then
`GET {server}/props?autoload=false` (failure → empty props, attempt
continues). Trusted headers (global+server) + `Authorization: Bearer` only
on these three probe paths — never merged into generation requests, never
read from payloads. Any 3xx/non-2xx on health/models = server failure.
Body cap 4 MiB before+after decompression, identity/gzip only (same
hardening as catalog). JSON: mapping→`data` else `models` else bare, must be
list. Payload secrets are never logged; errors are static sentinels + counts.

## 5. Lifecycle (main + CLI + read paths)

- `main`: build config → `NewRegistry` → construct catalog worker (if
  configured) + llama worker (if configured) → signal context installed
  **before** startup I/O → `RefreshOnce` catalog then llama, each with
  `context.WithTimeout(sigCtx, bound)` where bound is that source's own
  timeout (catalog `timeout`, llama `probe_timeout`; no shared bound) →
  on signal during startup exit before listen → listen → `Start` each worker
  with `RefreshSeconds>0` only → `serve` stops both workers (cancel + join)
  before bounded drain, then forced close + idle-pool close (existing
  `drainTimeout` unchanged).
- `--validate-config`: offline, no workers, no attempts (unchanged).
- `--check-readiness`: one bounded attempt per configured source in order,
  then existing 0/1 exit/payload shapes (full 0/3/4 CLI parity stays
  deferred). Startup failure still serves stale/empty and logs static
  reasons only.
- Read paths: `/livez` never touches the registry; `/readyz` and
  `/v1/models` call `Current()` once and perform no I/O. Unmapped catalog
  IDs keep `404 model_endpoint_unknown`; unknown/llama-miss keeps existing
  `404 model_not_found`; llama routes resolve through the same envelope.
  Minimal listing shape: `id/object/owned_by(=provider name)/metadata`
  (verbatim row-metadata copy, `{}` when absent) — no capability/limit
  claims, no display-name inference beyond the `local→local-llama` rename.

## 6. Tests (hermetic; fake servers only)

- Unit `config`: llama table validation (bad scheme, bad port, dup URL
  dedup, env fallback order, explicit-name collision, generated-name
  uniquification, `lossy` reject, unknown-key reject, `refresh_seconds=0`
  accepted, non-finite/negative timeouts rejected).
- Unit `router`: explicit > llama > catalog > dynamic; disabled-explicit
  reserves against same-named llama/catalog entries; alias reservation;
  prefix applied; `expose_aliases` on/off; `local→local-llama` rename;
  first-wins dedup across servers; unreachable provider excluded from
  `UsableCount/Ready` but routes retained; `Models()` order
  explicit→llama→catalog; pinned snapshot unaffected by later publish.
- Unit `discovery` (`httptest.Server` fakes): probe order
  `/health→/v1/models→/props`; health-400, models-3xx, bad JSON, non-list,
  non-mapping rows, blank IDs, router-mode status filter, swap-nested vs
  row aliases, oversize body, bad encoding, auth-header isolation
  (probe-only, generation untouched); failure retains per-server routes
  with error state; backoff math reuses `BackoffCeiling`.
- Server: generation pins snapshot mid-refresh; `/v1/models`+`/readyz`
  served during llama outage (stale retained); unreachable-only router is
  `not ready`; no per-request network I/O (fake upstream request counts).
- External (`go/conformance/cases/m4_llama_*.json`): `llama_basic_route`,
  `llama_prefix_alias`, `llama_explicit_reserved`, `llama_unreachable_stale`,
  `llama_unreachable_readiness`, `llama_refresh_zero_single_attempt`,
  `llama_models_order`. Llama GETs scripted as leading `sequence` entries
  against the existing GET-capable `FakeUpstream`. Time-driven staleness
  transitions the single-client harness cannot express stay as unit tests.
- Concurrency proof (required, `-race`): (a) catalog `PublishCatalog` ||
  llama `PublishLlama` in a loop with concurrent `Current()+Resolve` —
  assert final snapshot contains both layers, no lost update, no half state;
  (b) `Stop` during in-flight probe — no publish after `Stop` returns;
  (c) request pinned to pre-publish generation completes on old routes.

## 7. Assumptions, deltas, open items

- A1 (reversible): router-mode per-model `/props` fan-out deferred; only the
  `loaded|sleeping` status filter (routing-relevant) is implemented, limits
  stay `unknown`. If root requires exact Python limits now, this slice grows.
- A2 (reversible): 4 MiB cap + whole-probe timeout + `lossy` reject +
  `limit_overrides` store-but-ignore. Each is a documented safe constraint,
  not parity.
- A3 (reversible): `local`→`local-llama` rename and swap-nested-alias
  preference are implemented (routing-visible); `display_name`, `engine`,
  `context_window`, `capabilities` metadata beyond verbatim row copy are
  deferred.
- U1 (unknown): exact legacy `max_model_len` row population on current
  llama.cpp builds is unverified offline — treated as opaque row fields;
  routing does not depend on them.
- U2 (unknown): per-server `consecutive_failures` exposure in Go status
  payloads is deferred with diagnostics detail; internal backoff still
  counts correctly.
- Deltas from Python labeled intentional: whole-attempt/probe timeouts,
  body cap, no persistence, no enrichment, no per-model fan-out, no
  `lossy` transport. Nothing silently ignored: every delta startup-behaves
  or documents.

## 8. Root findings requiring a corrected contract before code

The short publish mutex plus atomic read pin is accepted. The source facts and
API sketch above require these corrections before implementation:

- Router `loaded|sleeping` filtering gates only optional per-model props probes
  (`discovery.py:997-1018`), not route publication (`:1182-1260`). Publish valid
  model IDs regardless of row status; do not silently remove unloaded models.
- Both strict and lossy compatibility map to existing `Provider.Lossy` and the
  reviewed translation policy. No new lossy transport implementation is needed.
- Reject explicitly configured context_fallback and non-empty limit_overrides
  until enrichment is implemented. An empty overrides table is an exact no-op;
  do not store configured behavior and then ignore it.
- Global/server llama headers are generated-provider headers as well as probe
  headers (`_llama_provider`, `discovery.py:486-496`). They apply on generation
  through the existing transport seam, with selected credentials winning. They
  are not catalog-style probe-only credentials. Never use catalog auth here.
- Preserve current Go listing owned_by="model-router" until the separate P6
  shape migration. Aliases resolve to canonical model entries and do not add
  listing rows. Source order is each server's canonical rows first, then its
  aliases, then the next configured server; collisions are first-wins.
- Generated providers are constructed from trusted llama config, not accepted
  as mutable endpoint/header/key objects from worker publication. Registry must
  validate references against its owned trusted provider inventory. A provider
  becomes active after a successful probe (including an empty model list), and
  remains active with stale routes after failure; initial failure must not
  accidentally enable its dynamic provider/model fallback.
- Per-server probe timeout is not an entire fleet timeout. Bound each complete
  probe and the finite startup sweep without canceling later waves merely
  because the first eight servers used one probe interval. Cancellation still
  aborts the entire sweep promptly. Keep source probe order and optional props;
  do not autoload models or perform per-model props fan-out in this slice.
- Preserve Python's health-status rule (failure at >=400, redirects never
  followed), models 2xx-only, and optional props object fallback. Explicitly
  classify any stronger restriction and non-string alias policy before code.

Persistence, enrichment, full model shape, diagnostics detail, per-route dialect,
and bearer compatibility remain deferred. Whole-probe timeouts and the 4 MiB
encoded/decoded caps remain accepted hardenings. A1–A3 are not accepted wholesale;
the corrected source facts and publication/lifecycle APIs must be frozen first.
