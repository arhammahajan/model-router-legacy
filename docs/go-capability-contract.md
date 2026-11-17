# Go capability-contract (M4 design freeze, source-grounded)

Status: first implementation and independent fixtures integrated provisionally.
Initial wire checks pass 359/359; root fixed config override ownership and the
eleven-package race suite passes. Closed semantic types are integrated;
independent review regressions are integrated with no unresolved findings.
Root fixed its empty-list finding with unit/race and HTTP regressions. Final
360-case external acceptance is running. No source acquisition or effort admission.
Source: stable Python HEAD via `git show HEAD:model_router/*.py` and
`git show HEAD:router_metadata/__init__.py` only. No live `router.toml` /
env / credential / cache / log reads. Root-owned
`docs/rewrite-system-design.md` is absent in this child (checked); nothing
is cited from it. Owns ONLY this new document.
Base: local main `1d03824`.
Context: `docs/go-bearer-session-compat-contract.md` selected
capability-first sequencing; the full bearer flag stays startup-blocked
until the canonical facts + render + typed effort path exist. This contract
freezes the smallest useful vertical read path. It authorizes NO session
scaffold and NO effort admission.

## 1. Python source facts (HEAD)

All refs are `git show HEAD:<path>` output, read-only.

### 1.1 Fact shape and field table (`router_metadata/__init__.py`)

- Every leaf is `{value, source, kind}` via `fact()`; default is
  `value: None, source: None, kind: "unknown"`. Unknown is explicit null,
  never false and never omitted.
- `FIELDS` is the closed vocabulary: `reasoning.*` (supported / toggle /
  effort values+default+native_parameter / budget min/max/default_tokens),
  `tools.*`, `structured_output.*`, `streaming`,
  `protocols.known_lossy_features`, `modalities.<dir>.<modality>`,
  `protocols.native.<p>` / `protocols.translated.<p>` (4 protocols),
  `sampling.<key>.{supported,default,native_parameter,constraints}`.
  `LIMITS` = context/max-input/max-output/default-output (+trained).
- `put()` keeps displaced evidence: a conflicting previous non-null value
  is retained under `conflicts`. Conflict history is diagnostic, not
  advertised policy.
- `empty(dialect)`: all leaves unknown, plus two **configured** (not
  upstream-reported) claims: `protocols.native.<dialect> = true`
  (`routing.dialect`), `protocols.translated.<p> = (p != dialect)`
  (`routing.adapters`); `sources.routing.verification =
  "configured transport and adapter paths only"`. This is the actual
  configured transport, never a claim about every upstream endpoint or
  surviving translation.

### 1.2 Trusted layer constructors (never network, never model names)

- `go(model, dialect)`: joins exact Go model IDs to the frozen bundled
  review `router_metadata/opencode-go-v1.json` (lru-cached file read).
  Unknown model -> `empty(dialect)` unchanged. Dialect mismatch
  (review row dialect != route dialect) -> capabilities stay unknown,
  `sources.go.review.applicable = False`. Matching rows apply only known
  `FIELDS` paths with validated values as `source "go.review.<path>",
  kind "reviewed"`; limits must be positive ints. Reviewing one native
  endpoint never establishes claims on another operator-selected endpoint.
- `llama(row, props, mode, limits, retrieved_at, ...)`: base
  `empty("openai-chat")` + copied `limits`; `sources` records
  `llama.models` (verification "upstream report") and `llama.props`
  (`retrieved_at` or None, endpoint `/props?...autoload=false`,
  `available`, server build). Rules that MUST be preserved:
  - `/props` modality flags are partial: missing flag = unknown, never
    false; they describe input only; a vision projector says nothing
    about image output.
  - `chat_template_caps` booleans are the only reported tool/effort
    support; a true effort flag also reports `reasoning.supported=true`
    and the `reasoning_effort` native parameter (inferred). No effort
    enum, toggle, budget, or default follows from this boolean.
  - Effort values are router-side, not upstream: llama.cpp
    `LLAMA_EFFORT_VALUES = (none, minimal, low, medium, high, xhigh)`
    (`router.llama_thinking_map`, kind configured) or Strata native
    `STRATA_EFFORT_VALUES = (none, low, medium, high)` (`strata.compat`,
    kind inferred; engine detected by `local_engine(props)` from
    `/props.build_info`, never model name). "max" is absent: llama.cpp
    has no maximum level. Strata additionally reports toggle support +
    `reasoning_effort: {off: none}` mapping.
  - Sampling defaults from `default_generation_settings`: presence is
    support evidence (inferred), e.g. boolean `stream` proves streaming.
- `_llama_limits` (`discovery.py:150-239`): typed limit chain
  per-field `{value, source, kind}` from `/v1/models` status args,
  `/props`, `limit_overrides` (kind override), `context_fallback`
  (kind fallback), `fit-ctx` constraint. `max_tokens` compatibility
  alias = max generation length only; null means unknown, never context
  or a default.
- `_llama_capabilities` (`discovery.py:241-255`): display-only
  `["text"]` or `["text","image"]` list from architecture modalities or
  legacy `multimodal`. It is NOT policy; policy comes from `llama()`.

### 1.3 Static, catalog, and explicit-route sources

- Explicit `[[models]]` routes carry operator `metadata` (display only)
  and default empty `_capabilities` (`config.py:285,290` frozen at
  construction). A static route therefore renders as `empty(dialect)`:
  configured transport claims only. `upstream_model` defaults to the
  name suffix after `provider/`; dialect defaults to the provider
  dialect; duplicate names/aliases across canonical + alias keys are a
  startup error (`config.py:1058-1070`).
- Catalog (`discovery.py:866-895`): route `_capabilities` =
  `router_metadata.go(model_id, provider.dialect)` iff
  `catalog.metadata_source == "opencode-go-v1"`, else
  `empty(provider.dialect)`; plus `sources.catalog = {retrieved_at,
  verification: "availability only"}`. Catalog proves availability,
  never capability. `metadata_source` non-null is currently
  startup-rejected in Go (`go/internal/config/catalog.go:173-178`); any
  non-null value silently promising capabilities is forbidden.
- Identity: `_catalog_provider_name` maps IDs via explicit
  `model_providers` then regex `rules`; unmapped IDs are omitted from
  listings (not fabricated). Llama public names get `llama.prefix`;
  explicit names win collisions; `expose_aliases` reserves alias names.

### 1.4 Overrides: sparse, validated, keyed by canonical route name

- Config shape: `[capabilities]` table containing ONLY `overrides`
  (`config.py:838-841`); parsed by
  `router_metadata.validate_overrides`. Malformed table / bad model key
  (non-string, blank, untrimmed) / unknown field / dotted key / empty
  capability object / bad value type / broken relation (budget min>max,
  default outside range, effort default absent from values) is a
  **startup `SystemExit`**, never a silent drop.
- Lookup in `_route_entry` (`discovery.py:1356-1362`) is
  `self.config.capability_overrides.get(route.name, {})` where
  `route.name` is the canonical route name (aliases share the one
  `Route` object, `config.py:1064-1070`). Sourceproof consequence:
  overrides are keyed by canonical public route name, NOT per-alias and
  NOT by upstream model ID. An override for an unknown/canonical-miss
  name parses but does not apply until that canonical name exists; no warning
  or startup error is emitted. This permits later discovery of that name.
- `normalize()`: explicit `false` at a `*.supported` parent suppresses
  dependent positives (effort values/defaults/mappings become null or
  false). Sparse-override relation repair prefers the explicit
  assertion and withdraws the conflicting derived claim with
  `source "validation.*"`, `kind "conflict"`. Bad combinations *within*
  one override were already rejected at startup; repair only handles
  cross-layer (inherited vs override) conflicts.

### 1.5 The renderer and the trust boundary (`discovery.py:1330-1367`)

```python
contract = router_metadata.render(
    _thaw(route._capabilities) if route._capabilities else router_metadata.empty(route.dialect),
    _thaw(self.config.capability_overrides.get(route.name, {})), freshness, now)
entry = {"id": ..., "metadata": {**route.metadata, ...,
         "provider": ..., "dialect": ..., "router": contract}, ...}
```

- `render(contract, overrides, discovery, now)`: deep-copies the
  private contract, applies overrides, normalizes, attaches
  `freshness.discovery`, and computes per-source `age_seconds`/`stale`
  at READ time (ISO or epoch `retrieved_at`; TTL from
  `stale_after_seconds`; static/configured assertions have no
  `retrieved_at` so age/stale stay null). No network I/O.
- Raw `route.metadata` (including any upstream-echoed `router` key) is
  **overwritten** by the rendered `contract` under
  `metadata.router`. Upstream `metadata.router` is NEVER the router's
  capability contract and MUST NOT be trusted for effort validation.
  Display metadata (`display_name` via `MODEL_DISPLAY_NAMES`, top-level
  `context_window`/`max_tokens` copied from `route.metadata` only) is
  raw display data, not policy. Effort admission reads
  `contract.reasoning.effort.values.value` only
  (`client_compat.py:prepare_gemini_effort`).
- Freshness per layer: llama-server / catalog-refresh / static
  (`{"stale": None, ...}`). Stale data is served with its source +
  age; staleness never invents capabilities and never drops the route.

## 2. Current Go baseline (same base)

- Immutable source layers: explicit static snapshot (`snapshot.go`,
  `registry.go:buildSnapshot`), catalog layer, llama layer; single
  pinned `Current()` snapshot per request; no per-bridge copies.
- Cached metadata is verbatim raw (untrusted display data)
  (`registry.go:41`); safe route-only cache v2 persists NO capability
  facts.
- `Model.EffectiveDialect(provider)` = explicit route override else
  provider default (`config.go:147-151`); `transport.AuthHeaders`
  stays provider-owned; full 16-pair ingress x dest dispatch;
  request+response IR; typed `Generation` (`protocol/ir.go:93-108`)
  with NO reasoning/effort fields.
- `/v1/models` is a minimal listing (`server.go:423-451`):
  id/object/owned_by/raw-metadata only; no rendered `router` contract,
  no freshness, no provenance.
- `catalog.metadata_source` non-null and `[capabilities]` are
  startup-rejected (`catalog.go:173-178`, `config.go:641-642`).
  `bearer_session_compat=true` stays startup-rejected (compat doc F1).

## 3. Frozen contract: smallest useful vertical read unit

First acceptance unit combines typed facts, override admission, snapshot-owned
copies, and a working `/v1/models` renderer. Internal commits may be separate,
but no type-only or unused config runtime is the delivered outcome:

1. **U1 typed fact + provenance value type.** Go mirror of
   `{value, source, kind}` per leaf with kinds
   `unknown|reported|inferred|configured|override|reviewed|conflict|
   fallback|constraint`, sources map with `retrieved_at/verification/
   endpoint/available/applicable`, `age_seconds/stale` derived at
   render. Exact advertisement: unknown leaf renders
   `{"value": null, "source": <origin-or-null>, "kind": "unknown"}`;
   explicit negative renders `false` with its evidence source/kind and
   (after normalize) suppressed dependents; never conflate null with
   false. `conflicts` evidence remains visible in rendered listings:
   `render()` deep-copies without stripping it. Cache projection is separate;
   Go's route-only cache stores no contracts or conflict evidence.
2. **U2 sparse override validation.** Port `FIELDS` table,
   `_flatten`, `validate_overrides`, `apply_overrides`, `_check_relations`,
   `normalize` exactly: unknown field/dotted key/empty object/bad value
   type/broken relation = startup error naming the model key and path,
   value-free of secrets. Sparse semantics: explicit `false`
   suppresses dependents; cross-layer conflicts resolve to the explicit
   assertion with `validation.*`/`conflict` on the withdrawn leaf.
3. **U3 immutable snapshot ownership.** Sources construct private
   contracts; publication deep-copies (copy on publish, copy on read);
   render never mutates stored facts; freshness computed at read time
   from registry-owned mono/wall times (`status.go:SourceEvent` pattern).
   No ambient stores, no per-bridge policy copies, no duplicated mutable
   facts, no extra worker-network read path.
4. **U4 canonical renderer + listing.** First port `empty/render` and extend
   every listed route with `metadata.router = <rendered contract>`;
   freshness belongs at `metadata.router.freshness.discovery`, not a new
   top-level field. Use effective route dialect for configured transport facts,
   with source freshness from the pinned registry snapshot. Preserve other raw
   display metadata and exact numeric values. Raw `metadata.router` from any
   source MUST be overwritten, never merged. Keep the existing list envelope,
   ordering, auth, disabled filtering, `owned_by="model-router"`, and canonical
   rows only. Full Python display-name/created/owner enrichment is later work.

First-slice capability bases for static, catalog, llama, and restored routes
are `empty(effectiveDialect)` plus validated operator overrides. This explicitly
preserves unknown upstream support; it is not a claim that source enrichment
is implemented. Catalog availability and llama reachability already have trusted
registry freshness; neither becomes capability evidence. Later separately
reviewed acquisition units port `go` and `llama` constructors from section 1.2,
using source-owned observations, never opaque metadata. Keep non-null
`catalog.metadata_source`, configured `context_fallback`, and non-empty llama
`limit_overrides` startup-rejected until their acquisition units land.

Startup-rejected dependencies (admit later, NOT silently): full bearer
flag (`true` still rejected), typed request-effort mapping into
`Generation` (no `reasoning_effort` field yet), Gemini/Muse resource
projections (`gemini.models_page`, `muse_models_payload`), YAML/search/
tools/production release. Depending slices fail closed, never with
enrichment that invents capabilities.

## 4. Precedence (exact)

Route resolution: explicit routes + aliases first, then llama, then
catalog (`registry.go:_publish_registry` order; explicit names reserve
against discovery). Effective destination: explicit route dialect else
provider dialect. Capability source precedence inside one route:
`empty(configured transport)` < source layer (`go.review` /
`llama.*` / `catalog-availability`) < sparse operator overrides <
`normalize`/`validation.*` repair. Overrides key: canonical public
route name (`route.name`), shared by all its aliases (1.4 sourceproof).

## 5. Exact errors, shape migrations, tests

- Errors: startup failures name key path + expectation only (no values,
  no lines); request-time effort rejection is 400
  `invalid_generation_parameter` naming the field, never echoing tokens
  or upstream payloads. Reuse existing `RouterError` codes.
- Shape: `metadata.router` appears only after U4; readers MUST treat a
  missing `router` key as unknown (old-shape tolerant), never as
  unsupported. `freshness.discovery` missing likewise means unknown age.
- Tests (each must fail if the rule is broken):
  - Raw `metadata.router` injection cannot advertise effort: row with
    upstream `metadata={"router": <effort values>}` renders unknown
    effort; `prepare`-equivalent rejects.
  - Malformed losing override: unknown field / bad value / broken
    budget relation / effort default outside values => startup error;
    sparse disable (`reasoning.supported=false` + inherited effort
    values) normalizes dependents to null/false, keeps evidence.
  - Unknown vs unsupported: never-reported leaf advertises
    `value:null/kind:unknown`; reviewed-false advertises `false`;
    strict policy refuses unknown-required controls, lossy reports.
  - Later effort unit: source x dest effort/loss matrix (ports `reasoning.plan_reasoning`
    outcomes): 4 ingress x 4 dest x llama for each published effort
    value incl `none/minimal/xhigh/maxabsent`; asserts exact /
    approximated / dropped per Python `reasoning.py`, incl
    inexpressible-on-Gemini 400 and llama budget mapping; generic
    effort-param emission outside this path is a test failure.
  - Copy/race/source transitions: concurrent reads during catalog+llama
    refresh keep one immutable snapshot (`-race`); render output
    mutation never affects stored facts; stale-failure retains last
    good routes with error + age; dialect-mismatched review row leaves
    capabilities unknown with `applicable:false`.
  - Blackbox: `GET /v1/models` shows rendered contract + provenance +
    freshness for static/catalog/llama routes; unmapped catalog IDs
    absent; `?key=`/auth behavior unchanged; disabled-flag parity
    (contract readable, no compat behavior).

## 6. Deferred (NOT this contract)

Muse/Gemini resource endpoints, YAML capability files, capability
search, tools/production release posture, bearer session mechanics
(F2-F8 of the compat doc), any upstream credential handling.

## 7. Root decisions and delivery order

- D1 Effort admission stays out of this read-path slice. The later enabled
  Gemini compatibility carrier must reject an unpublished value with 400 per
  `prepare_gemini_effort`, independently of strict/lossy policy. General typed
  reasoning planning needs its own source/destination contract; do not invent
  a universal unknown-effort policy here.
- D2 Validate every override even when its name is absent or shadowed; retain
  unknown-name overrides without a warning, matching source. Look up by the
  resolved canonical public name so an alias key does not change policy.
- D3 Static-route `_capabilities`: default none (renders
  `empty(dialect)`). Reversible: allow future reviewed static facts
  only via the same validated override path, never inline metadata.
- D4 Cache: keep Go route-only v2 (no capability facts on disk);
  first-slice contracts rebuild from routing facts + config each boot. Revisit
  only with the Python `_cache_contract` projection + sanitizer port.

## 8. Report

- Artifact: `docs/go-capability-contract.md` only (this file); base
  `1d03824`; no code/test/config edits, no children, no PR/push.
- First concrete runtime unit: U1-U4 together as a working canonical listing
  with validated sparse overrides, unknown upstream facts, immutable ownership,
  and snapshot-derived freshness. No generation/session behavior changes.
- Dependencies: compat-doc F6 effort path needs U1-U4 + typed
  `Generation` effort field + `plan_reasoning` port; bearer full
  admission stays blocked until then.
- Followups: reviewed catalog and llama acquisition, then typed request-effort
  mappings and full bearer compatibility admission; no unused compat scaffold.
