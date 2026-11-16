# Go Operational-Parity Next Slice (M4.1)

Status: source inventory and initial recommendation; reviewed implementation
decisions below take precedence over the proposed APIs later in this document.
Scope: first runnable M4 slice. Python remains production; Go behavior below
is proposed unless marked implemented.

Implemented: the reviewed first slice is integrated through `925c895`, with
all 173 prior external cases and the six-package race suite passing.
Independent M4.1 external contracts remain pending. The inventory and original
API proposals below describe baseline `5a5c975`; the reviewed
decision and actual `internal/router/Snapshot` implementation supersede them.

## Reviewed first-slice decision

Implement the static registry boundary, `enabled=false` enforcement,
authenticated `/v1/models`, and readiness from usable named routes first.
Update the offline CLI readiness check to use the same usable-route rule.
Keep the current listing and health payloads for this slice and document their
remaining Python differences. Disabled explicit names and aliases stay reserved:
they must not fall through to dynamic `provider/model` routing.

Do not ship the proposed minimal diagnostics schema. Preserve the existing
Python diagnostics contract when that endpoint is implemented in a later slice.
Do not add hypothetical catalog faults, unavailable-provider arguments, atomic
publication, or replacement APIs before actual refresh workers need them.
The registry owns copied static inputs and presents one resolution path to all
ingress handlers; it must not expose mutable maps from its stored snapshot.

Represent disabled state without changing the behavior of existing Go callers
that construct `config.Model` values with omitted fields (for example, use
`Disabled bool`, normalized from TOML `enabled`). A new default-false `Enabled`
field would silently disable those callers. Existing HTTP model-list tests
must supply auth where configured, rather than weakening the new auth gate.

Independent external cases cover disabled aliases/dynamic fallback, listing
auth/filtering/order/metadata, all-disabled readiness, and no upstream I/O on
read paths. Catalog/discovery, affinity, per-route dialect changes, diagnostics,
and listing enrichment remain separate work.

Design source: `/home/arhammahajan/dev/model-router/docs/rewrite-system-design.md`
(§10 discovery/operations/shutdown, §3 package boundaries, §4 lifecycle,
§11 milestone 4). Python refs are `HEAD:model_router/*` stable source
(working-copy `gemini.py` edits ignored). Go refs are this worktree `go/*`.

Required design behavior (design requires):
- Explicit routes > local discovery > catalog routes; refresh workers publish
  complete snapshots; stale routes preserved on refresh failure
  (design §10, `rewrite-system-design.md:359-364`).
- Health/model-list read cached state, never trigger network discovery
  (`rewrite-system-design.md:365-366`).
- Preserve `/livez`, `/readyz`, authenticated `/diagnostics`, model catalogs,
  `--validate-config`, `--check-readiness`, bounded drain/shutdown
  (`rewrite-system-design.md:366-373`).
- Affinity via reviewed headers only, never prompt sniffing
  (design §2, `rewrite-system-design.md:43`; §7).
- One process owns HTTP server, validated config, upstream pools, route
  registry; request pins one immutable route snapshot (`rewrite-system-design.md:60-86`).
- Package ownership: `internal/router` = registry snapshots/route selection/
  orchestration; `internal/discovery` = catalog + local-server refresh
  (`rewrite-system-design.md:88-106`).

Actual Python behavior (stable source):
- `DiscoveryRegistry` owns snapshots: `RegistrySnapshot{providers,routes,
  public,catalog,llama}` (`HEAD:model_router/discovery.py:96-103,424-468`).
  Startup does one synchronous inventory (`refresh_llama_cpp(force=True)` +
  `refresh_catalog(force=True)`); background thread only after `start()`
  (`discovery.py:462-468,660-680`).
- Precedence: explicit `[[models]]` > llama discovery > catalog exact
  `model_providers` IDs > `rules` first-regex; unmapped catalog IDs omitted
  with diagnostic, never defaulted (`docs/go-config-compatibility.md:198-202`;
  `discovery.py:746-800` per inventory).
- `resolve()` returns `None` for `enabled=false` (reserved but unroutable),
  raises `404 model_endpoint_unknown` for catalog-unmapped IDs, else dynamic
  `provider/model` when `allow_dynamic_routes` (`discovery.py:1511-1550`).
- Readiness counts usable routes: `enabled` minus llama-unreachable providers
  (`discovery.py:1449-1458`). Liveness is lock/client/clock independent
  (`discovery.py:1445-1447`).
- `GET /livez|/health|/healthz` open; `GET /readyz` status from readiness;
  `GET /diagnostics` requires configured keys else `403 diagnostics_disabled`,
  then `401` if unauthed, payload sanitized (no headers/creds/bodies/metadata)
  (`HEAD:model_router/http.py:310-337`; `discovery.py:1483-1510`).
- `GET /v1/models|/models|/muse-code/models|...` requires auth; full entry has
  `id/object/type/created/owned_by/display_name/metadata{provider,
  upstream_model,dialect,router{contract}}` plus `context_window/max_tokens`
  passthrough (`http.py:338-345`; `discovery.py:1329-1443`).
- Session: `session_header` + reviewed `session_source_headers` (7 natives) +
  optional `prompt_cache_key` fallback; `session_missing: omit|reject`;
  identity `1-256 [A-Za-z0-9._:/-]*`, leading alnum, duplicates incl. case
  variants `400 invalid_session_id`; explicit header wins, natives precede
  body fallback; never generated/prompt-derived (`headers.py:50-105`;
  compat doc §7).
- `bearer_session_compat` extras only when enabled: Gemini `sessionId`
  consumed/removed → `agy-acp-<sha256>`, `router-session-<uuidv4>` tokens,
  chat `Bearer router-session-*` → `x-session-id` fallback, exact effort
  header passthrough (`client_compat.py`; compat doc §7).
- CLI: `--validate-config` = offline, no App/probes, `{"status":"valid",
  "network_checked":False}` exit 0; `--check-readiness/--check` builds App
  (one discovery attempt), prints routes/readiness, exit 0 ready / 3 unready;
  `--offline` with check = indeterminate exit 4
  (`HEAD:model_router/cli.py:132-200` per read).
- `count_tokens`: Anthropic-only passthrough, no estimate, `false` disables
  even first-party, absent = first-party auto-detect
  (`count_tokens.py:24-40`; compat doc §4, §10).

Actual Go behavior (this worktree):
- Config: `[catalog]/[llama_cpp]/[discovery_cache]/[capabilities]` startup
  reject with migration hint (`go/internal/config/config.go:563-576,795-814`).
  `session_header` non-empty or `session_prompt_cache_key=true` startup reject
  (`config.go:994-999`); policy-without-header also reject (`config.go:991-992`);
  static reserved session headers rejected (`config.go:430-435,947-950`).
  `bearer_session_compat=true` startup reject (`config.go:711-722`).
  Per-route `dialect` mismatch reject (`config.go:1135-1139`);
  `enabled=false` startup reject (`config.go:1141-1149`).
  `litellm_kwargs` any key reject (not in `providerKeys`)
  (`config.go:795-814`); `allow_dynamic_routes` default true, honored in
  `resolveModel` (`config.go:704-710`; `server.go:252-267`).
- Registry: none. `Server` holds `*config.Config` + `modelIndex`; `resolveModel`
  does explicit-alias lookup then dynamic `provider/id` split, no enabled
  filtering (unreachable — rejected at config), no catalog-unmapped
  `model_endpoint_unknown` (`server.go:141-152,252-267`).
- Readiness: `ready=true` iff `len(Models)>0` at `New()` (`server.go:52-55`);
  `handleReady` 200/503 `{"status":...}` (`server.go:289-295`). No usable-vs-
  enabled distinction, no unreachability concept.
- Models: `GET /v1/models` only, no auth check, serves
  `id/object/owned_by/metadata({} when absent)` (`server.go:297-318`).
  No `type/created/display_name/router{contract}`, no `muse-code`/Gemini
  `models.list/get` projections.
- Diagnostics: no `GET /diagnostics` route (`server.go:43-51` registers
  chat/models/livez/readyz + native routes only).
- CLI: `--validate-config` prints `OK (providers/models)` exit 0;
  `--check-readiness` exits 1 when `len(Models)==0` else 0
  (`cmd/model-router/main.go:65-77`). No JSON `network_checked` shape, no
  3/4 exit-code parity, no discovery attempt (none exists).
- Lifecycle: `drainTimeout=10s`, `Shutdown` then forced `Close` + idle-pool
  close (`main.go:29,91-128`); raw-socket `LimitListener` HTTP/1 scope +
  handler `conns`/`gens` semaphores, handler 503 ingress-envelope
  (`server.go:74-104`; `listener.go`). Transport/retry/deadline/auth already
  per M1/M2/M3 slices; `CountTokensEnabled` + `false`-disable + 64 KiB
  `{input_tokens}` validation done (`transport.go:162-183`;
  `native_count.go`).
- Session transport hygiene present but policy absent: inbound session +
  idempotency names dropped (`transport.go:57-70,277-304`); provider statics
  cannot smuggle session identity via `checkHeaders`
  (`config.go:412-436`).

M4 gap inventory (design/Python required, Go missing):
1. No `internal/router` snapshot: no immutable per-request pin, no
   explicit>llama>catalog precedence, no stale preservation.
2. No `internal/discovery` workers: no catalog/llama refresh, jittered
   backoff, `refresh_seconds=0` single-attempt, persistence (`discovery_cache`
   8 MiB/atomic/private-file), capability-override tri-state.
3. Readiness/diagnostics/models not parity: usable-route counting, authed
   diagnostics sanitized payload, models auth + full entry shape, Gemini +
   muse-code projections, `--check-readiness` exit codes.
4. Affinity not implemented: `session_*` accept + per-request extraction,
   upstream single-identity emission, `session_missing=reject` 400s,
   `bearer_session_compat` opt-in helpers.
5. Config migration incomplete: `enabled=false` reserved-unroutable,
   per-route dialect, `litellm_kwargs` subset preserve
   (`headers/extra_headers/api_base/timeout`) + reject rest with portable
   replacement diagnostic, `litellm_provider` mismatch startup reject.
   (Compat doc §6, §11; Go currently rejects all of the above uniformly.)

Recommended next slice M4.1: static registry + operational read paths.
No network discovery, no affinity execution, no catalog/llama workers.
Smallest end-to-end slice that makes later M4 partitions integrable and
gives observable HTTP behavior with hermetic tests.

Module ownership and exact APIs (no new framework, no new TOML lib):
- Owner: `internal/router` (new, per design §3). `internal/server` calls it;
  `internal/protocol` and `internal/transport` unchanged except to accept the
  pinned route (no signature churn beyond passing `router.RouteRef`).
- `internal/router/snapshot.go`:
  - `type RouteRef struct { Public, Upstream, Provider, Dialect string;
    Enabled bool }` — `Enabled` carried but `false` never returned as usable.
  - `type Snapshot struct { routes map[string]RouteRef; order []string }`
    immutable after construction (defensive copy; no exposed map).
  - `func NewStatic(cfg *config.Config) (*Snapshot, error)` — builds from
    validated explicit `[[models]]` + alias index only; dynamic routes are
    resolved at request time, not materialized.
  - `func (s *Snapshot) Resolve(name string, allowDynamic bool,
    providers map[string]*config.Provider) (*RouteRef, *ResolveFault)` —
    explicit hit (if `!Enabled` → fault `unroutable`); else catalog-unmapped
    sentinel reserved (`model_endpoint_unknown` code path stub returning
    fault, no catalog data yet); else dynamic `provider/id` split when
    allowed; else fault `not_found`. Caller maps faults to ingress envelopes
    (existing `writeIngressError` + Gemini variant).
  - `func (s *Snapshot) UsableCount() int` — count `Enabled` (no
    unreachability input in M4.1; signature reserves
    `UsableCount(unavailable map[string]bool)` with empty map today so P4/P5
    need no API break).
  - `func (s *Snapshot) Models() []RouteRef` — deterministic config order,
    enabled-only flag left to caller.
- `internal/server` changes: `Server` holds `snap *router.Snapshot`
  (built once in `New`; rebuilt only on restart — no reload in M4.1);
  all ingress handlers replace `resolveModel` with `snap.Resolve`
  (keep `resolveModel` as thin wrapper or delete; no dual validation paths).
- Config change (only one): accept `enabled=false` in `fillModel`
  (`config.go:1141-1149`): store `Enabled`, keep name+aliases reserved in
  `modelIndex`, `Snapshot.Resolve` refuses `false` with existing
  `404 model_not_found` shape. Keep rejecting: per-route `dialect` override,
  any `session_*` wiring, `bearer_session_compat=true`,
  `[catalog]/[llama_cpp]/[discovery_cache]/[capabilities]`,
  `litellm_kwargs` (all). Rejection messages unchanged (no new hints).
  Compatibility: `enabled=false` is not loss — it is admission control;
  no `x-model-router-loss` header; strict/lossy policy untouched.
- Endpoints:
  - `GET /v1/models` adds client-auth gate (same `authed`/`authedQuery`
    as generation ingress; Gemini `?key=` not accepted here — Chat-surface
    only). Body: keep current `{object,list,data[{id,object,owned_by,
    metadata}]}` shape; filter to `Enabled` only; order = config order.
    Explicit non-goal: full Python `router{contract}/display_name` enrichment
    stays deferred to P6 (record as difference, not regression).
  - `GET /readyz` uses `snap.UsableCount(nil)>0` (replaces `len(Models)>0`).
    Keeps `{"status":"ok"|"not ready"}` shape; no `reason/enabled_routes`
    fields yet (P6).
  - `GET /diagnostics` (new): auth-gated; if `len(APIKeys)==0` → Chat-envelope
    `403 diagnostics_disabled` (mirrors Python `config.api_keys` empty gate);
    unauthed → `401`; else `200 {"status":"ok","providers":N,
    "models":M,"readiness":{"status":...},"discovery":{"catalog":
    {"configured":false},"llama_cpp":{"configured":false}}}` — static counts
    only, no secrets/headers/bodies/metadata. `Content-Type: application/json`.
- Rejection/loss behavior: unknown tables/keys still startup reject (existing
  `migrationHint`); disabled-route request → existing `404 model_not_found`
  (same envelope as unknown model; no new code); dynamic-disabled path
  unchanged; diagnostics auth failures use existing Chat envelope (Gemini-path
  404s unaffected).

Bounded state / concurrency / lifecycle:
- State: one `*router.Snapshot` per process (~O(models+aliases) entries,
  plus existing 64 KiB metadata cap `config.go:68-70`); no per-request
  allocation beyond `RouteRef` copy; no cache file; no background goroutine
  in M4.1 (no `start/stop` worker — `DiscoveryRegistry.start/stop` parity
  deferred to P4/P5).
- Concurrency: snapshot immutable, safe for concurrent handlers without lock;
  `atomic.Pointer` or plain field set before `Serve` (no mutation after);
  race-detector clean by construction. Admission/generation semaphores,
  deadlines, `GetBody=nil` no-replay, shutdown path untouched.
- Lifecycle: `--validate-config` unchanged (no networking); 
  `--check-readiness` keeps exit 0/1 in M4.1 (full 0/3/4 parity deferred to
  P6 — document, do not half-implement); shutdown `drainTimeout=10s` unchanged
  (`main.go:29`); `/livez` never touches snapshot (liveness independence
  preserved).

Hermetic wire/runtime acceptance (no live calls, no creds):
- `go build ./... && go vet ./... && gofmt -l internal cmd` empty.
- `go test -count=1 ./... && go test -race -count=1 ./...`.
- New Go unit tests `internal/router/snapshot_test.go`: explicit hit,
  alias hit, disabled reserved-unroutable, dynamic allowed/disallowed,
  deterministic order, `UsableCount` with empty unavailable map.
- New server tests: `GET /v1/models` 401 unauthed / 200 enabled-onlyordered;
  disabled model request `404 model_not_found` with zero upstream calls;
  `GET /readyz` 503 when all disabled vs 200 otherwise;
  `GET /diagnostics` 403 no-keys / 401 unauthed / 200 sanitized shape
  (assert no `api_key/authorization/headers/metadata` substrings).
- New conformance cases `conformance/cases/m4_static_*` (runner is source of
  count): `models_auth_required`, `models_enabled_filter`,
  `disabled_route_404`, `readyz_unready_all_disabled`,
  `diagnostics_auth_gating`. All use existing fake-upstream harness; assert
  zero upstream requests for read-path and refusal cases.
- Regression proof: run full existing suite
  (`python3 conformance/run.py --backend go --go-bin /tmp/model-router-go`
  + `conformance/test_run.py`); record new total (143 + new cases) with zero
  prior-case delta. Python comparison limited to static-config behavior:
  explicit routes only, no catalog/llama; `/v1/models` shape difference
  (Go minimal vs Python full contract) recorded as known gap, not failure.

Genuinely separable worktree partitions and integration order:
- P1 M4.1 (this doc): static snapshot + read paths + `enabled=false`.
  Freezes `router.Snapshot.Resolve/UsableCount/Models` API.
- P2 affinity: accept `session_*` + `bearer_session_compat` helpers behind
  `internal/router` session extraction (`SessionID(provider,headers,payload)`),
  single-identity upstream emission, `session_missing=reject`; auth on models
  already done in P1. Depends on P1 API only; parallelizable after P1 freeze.
  Own cases: duplicate/case-variant 400s, native-precedence, prompt_cache_key
  fallback, missing-reject, upstream single-header assertion.
- P3 config migration: `litellm_kwargs{headers,extra_headers,api_base,
  timeout}` preserve with Python normalization + reject rest naming portable
  replacement; `litellm_provider` startup reject; per-route dialect accept.
  Config-only + fake-upstream header/url assertions; parallel with P2.
- P4 catalog worker: `internal/discovery` catalog poll, jittered backoff,
  `refresh_seconds=0` single attempt, complete-snapshot publish, stale retain,
  unmapped omission + `model_endpoint_unknown`. Depends on P1 publish hook
  (`Snapshot.ReplaceCatalog`); needs P1 first.
- P5 llama + persistence: probe/dedup/`context_fallback`/`prefix/aliases`,
  `discovery_cache` atomic/private/8 MiB/identity-gated restore, stale labels.
  Depends on P1+P4 ordering (`explicit>llama>catalog`); last writer of
  precedence logic.
- P6 enrichment + CLI parity: full `router{contract}`/muse-code/Gemini
  listings, `catalog_status/llama_status/discovery_cache` in diagnostics,
  `--check-readiness` 0/3/4 + JSON `network_checked` shape, readiness
  `reason/enabled_routes/usable_routes`. Integrates P4/P5; no new workers.
- Order: P1 → (P2 ∥ P3) → P4 → P5 → P6. P2/P3 must not change P1 snapshot API
  without root approval; P4/P5 must preserve P1 hermetic cases green.

Risks:
- Auth on `GET /v1/models` is behavior change vs current Go open endpoint;
  matches Python (`http.py:338-345`) but may break local scripts relying on
  open listing. Mitigate with explicit README + conformance case.
- Keeping `--check-readiness` exit 1 (not Python 3/4) risks Hyrum capture if
  callers depend on it; document as temporary, gate P6 on CLI contract test.
- Minimal models shape invites parity claims; doc must state full contract
  deferred so partial listing is not mistaken for discovery parity.

Unresolved design question (root decision needed):
- M4.1 proposes `GET /diagnostics` minimal static shape now vs waiting for P6
  full `catalog/llama/discovery_cache/readiness{reason}` shape. Minimal shape
  risks ossifying a second diagnostics schema (Hyrum). Alternative is 404
  until P6. Recommendation here is minimal-gated shape with explicit
  `discovery{configured:false}` markers so growth is additive, but root must
  confirm additive-only evolution is acceptable.
