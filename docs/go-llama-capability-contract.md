# Go llama-capability contract (M4 observed-only slice, design freeze)

Status: accepted. Implementation, independent fixtures, and review regressions
are integrated. Root corrected compilation/test setup and flat limit-default
provenance. Final 399 external cases, 78 runner tests, full eleven-package race
suite, vet, and formatting pass. Typed request-effort translation stays deferred.
Source: stable `git show HEAD:router_metadata/__init__.py`
(llama/local_engine/normalize/render), `HEAD:model_router/discovery.py`
(_llama_limits/_llama_capabilities/probe/modes/props),
`HEAD:model_router/config.py`, `reasoning.py`/`app.py` effort mapping only.
Owns ONLY this file. Base: local main `8f04c5b`.
Prior slices: `docs/go-capability-contract.md` (U1-U4 read path),
`docs/go-llama-discovery-contract.md` (availability/probe/order),
`docs/go-bearer-session-compat-contract.md` (compat sequencing).
Catalog review is accepted: final 376 external cases, 78 runner tests, full
race suite pass. `server.bearer_session_compat=true` stays rejected.

## 1. Premise (deliberate source divergence)

Python `llama()` ALWAYS advertises `router.llama_thinking_map`
(`LLAMA_EFFORT_VALUES`) or `strata.compat` (`STRATA_EFFORT_VALUES`)
because Python implements the request mapping (`_apply_llama_thinking`,
`LLAMA_THINKING_BUDGETS`, `plan_reasoning`). Go has no typed
reasoning-effort mapper and no `Generation` effort field. Copying the
configured enum/toggle/conversion map without the mapper would be a
false configured claim. Native raw pass-through of user controls does
NOT prove a Go thinking-budget map.
First slice is therefore observed-only: honest upstream reports are
admitted; router-configured effort claims are deferred until a typed
request-mapping unit lands. The gap is documented, not silent.
Operator sparse overrides stay trusted assertions (separate path).

## 2. Python source facts (HEAD, read-only)

- `llama(row,props,mode,limits,retrieved,per_model_props,engine)`:
  base `empty("openai-chat")` + copied `limits`; sources `llama.models`
  (upstream report) + `llama.props` (`retrieved_at` or None, endpoint,
  `available`, server build). `local_engine(props)`: first whitespace
  token of `props.build_info` lowercased, `strata|polystrata` else
  `llama.cpp`; never model name.
- Architecture: `row.architecture.{input,output}_modalities` must pass
  `_strings` (unique nonempty strings); then every `MODALITIES` leaf in
  that direction reports `value=(modality in list)`, source
  `llama.models.architecture.*`. Missing/invalid list: all unknown.
  Reported `false` (list present, member absent) differs from unknown.
- `/props` modality flags are partial, input-only: only
  `vision->input.image`, `audio->input.audio`, `video->input.video`;
  each reports only when exact `bool`, else unknown; never `false` by
  absence. Says nothing about image output.
- Legacy: `mode=="legacy"` and `row.capabilities` list containing exact
  `"multimodal"` reports `input.image=true` (`inferred`). No false otherwise.
- `chat_template_caps` (must be Mapping): `tools.supported=all(tools)`
  where `tools` = exact-bool entries of `supports_tools`,
  `supports_tool_calls`; empty (both missing/non-bool) = unknown.
  `tools.parallel` from `supports_parallel_tool_calls` (exact bool).
  `reasoning.effort.supported` from `supports_reasoning_effort`
  (exact bool, reported); when `True` also `reasoning.supported=true`
  (reported) + `reasoning.effort.native_parameter={openai-chat,
  reasoning_effort}` (`inferred`). No enum/toggle/budget/default follows.
- Sampling: `defaults=params` if `default_generation_settings.params`
  is Mapping else `defaults` itself. For each `SAMPLING` key present
  with valid `_number`/`_strings` value: `supported=true` (`inferred`)
  + `default=<value>` (reported) + `native_parameter={openai-chat,key}`
  (`inferred`). Presence of exact-bool `stream` (even `false`) reports
  `streaming=true` (`inferred`); value itself is a default, not support.
- `_llama_limits`: per-field typed chain (reported/inferred/fallback/
  override/constraint) with `fit-ctx` constraint; `max_tokens` compat
  alias is generation length only, null never means context. Display
  `_llama_capabilities` (`["text"]|["text","image"]`) is NOT policy.
- Mode `_llama_mode`: `props.src=="llama-swap"` -> `llama-swap`;
  `props.role=="router"` -> `router`; `rows[0]` has `max_model_len` ->
  `legacy`; else `single`. Usable props = `per_model_props or mode in
  (single,legacy)`, else `{}`. Router/swap global props never describe
  a model. Per-model fan-out (`GET /props?model=<id>&autoload=false`)
  only for `loaded|sleeping` rows, skipping router-echoed globals.
- Render/overrides/normalize/precedence per capability doc: sparse
  `false` suppresses dependents; `validation.*`/`conflict` repair;
  raw `metadata.router` overwritten, never trusted.

## 3. Go baseline (same base)

- Typed `Fact/Source/Contract/Render/ValidateOverrides/Normalize`
  (U1-U4) done; listing renders `empty(effectiveDialect)` + overrides.
- Llama worker owns only availability: `health->/v1/models->/props?
  autoload=false` (optional, `{}` on failure), no per-model fan-out,
  no enrichment. `LlamaEntry{Name,Upstream,Aliases,Metadata}` only;
  no props/build/mode/observation stored. Route-only v2 cache.
- `Source` has typed `retrievedAt/staleAfterSeconds/verification/
  endpoint/available/applicable` + review provenance; per-source
  `age/stale` derive at render.

## 4. Frozen contract: observed-only vertical

First useful unit = typed observations -> private constructor ->
same atomic publish/wall time -> existing `Render` on one pin/one
clock. No raw-map semantic facts, no whole-props JSON retained as
policy, no `metadata.router` trust, no per-bridge fact store.

1. **Worker-boundary observation (private, typed).** The neutral capability
   package owns `LlamaModelObs` with private fields and cloning, so discovery
   and router can carry the same closed value without accessing private fields
   across packages. A pure boundary extractor accepts existing JSON-decoded
   row/props input (maps allowed only there), validates and immediately closes
   it; no raw maps survive in observations or published policy. Per probed row:
   `mode` (single|legacy|router|llama-swap);
   `propsAvailable bool`; `propsBuild *string` (exact string only);
   `propsEndpoint` (`/props?autoload=false`); validated slices
   (`archIn/archOut` optional validated list values: present `[]` reports all
   modalities false; absent/invalid is unknown, never conflate them);
   `propsVision/Audio/Video *bool` (exact bool only); `legacyMulti
   *bool` (legacy + exact `"multimodal"` member); `toolsSup,
   toolsPar, effortSup *bool` (chat-template exact-bool extraction);
   `streamPresent bool`; sampling defaults as validated
   `(key,value)` pairs (invalid values dropped, not coerced);
   selected typed limit facts and special/constraint evidence (see 5). No
   `[]any`/`any` semantic leaf escapes this boundary. Keep `json.Number` at
   decode so exact integers never round-trip through float64; finite integral
   floats may become int64 only with checked range. Out-of-range integers stay
   unknown as an explicit bounded-number hardening, never rounded capacities.
2. **Private constructor (capability package).**
   `ObservedLlama(obs) Contract`: starts `Empty("openai-chat")`,
   applies ONLY section-2 reported/inferred rules above, sets
   `sources["llama.models"]` + `sources["llama.props"]`
   (`retrieved_at`=original observation wall when `propsAvailable`, else null;
   `endpoint`, `available`, `server_build`). Router/swap modes pass
   empty props: all props-derived leaves stay unknown. `propsAvailable` means
   nonempty usable props after this mode gate, matching Python, not HTTP
   success. Preserve exact `server_build` string or null; `llama.props` always
   carries explicit nullable `retrieved_at`/`server_build`, `available`, endpoint,
   and verification. Routing/configured sources retain their existing key shape.
   Keep verification exactly `upstream report`; do not encode an engine in it.
   Effort=true may infer native `{protocol:"openai-chat",path:"reasoning_effort"}`
   from the explicit template report, as section 2 specifies. This describes
   upstream native shape, not Go conversion. Effort enum/default, toggle, and
   budget mapping remain unknown. Do not add unused engine state until a
   mapper or another observable claim consumes it.
3. **Publish/identity.** `LlamaEntry` carries an optional closed observation
   value (nil means no observed evidence, including cache restore). This
   preserves association through row filtering/collisions, aliases, hidden
   per-server layers, and stale retention without a second keyed mutable store.
   `CommitLlama` copies observations with entries (copy-on-publish,
   copy-on-read); render never mutates stored facts. Publish wall =
   observation `retrieved_at` for all fresh servers in that attempt; stale
   servers use their prior success wall, never the new fleet attempt time.
4. **Read.** Listing base = observed contract (not `empty`) +
   validated overrides + `Normalize` + freshness from pinned snapshot
   (existing `LlamaDiscovery`/one clock). Raw `metadata.router`
   still overwritten. Global props MUST NOT become per-model policy
   in router/swap without per-model observation. Per-model fan-out
   stays deferred (existing one optional GET per server only).

## 5. Limits in this slice

`context_fallback` (explicit) and non-empty `limit_overrides` stay
startup-rejected. No store-then-ignore, no new inference: this slice
ports NO fallback/override application. Port the remaining observed chain of
`_llama_limits` exactly: legacy max_model_len then meta.n_ctx then usable
props defaults.n_ctx/props.n_ctx, then positive ctx-size args as inferred
context; absent chain stays unknown rather than applying Python's configured
fallback. Trained capacity: meta.n_ctx_train, router-only context_length, usable
props.n_ctx_train. Hard input/output limits: meta, row, metadata, usable props,
in that order. Output default: nested params.n_predict, defaults.n_predict,
nested params.max_tokens, defaults.max_tokens, then predict args; minimum -2.
Zero remains 0. -1/-2 render null with exact `special` unlimited/until_context,
source, and reported/inferred kind; extend typed limit evidence to preserve
this marker instead of treating a known special as unobserved. Positive
fit-ctx args produce `limits.constraints.fit_context_min` with constraint kind;
no other inference follows. Args use the final occurrence, including equals
syntax; a final invalid/auto value must not revive an earlier value. Positive
capacities require minimum 1, defaults minimum -2; bool/nonfinite/nonintegral
values are invalid. The later full limit-policy unit admits fallback/overrides.
Unknown/invalid/missing shapes are unknown, never false; no
route/status gating change.

## 6. Precedence, cache, aliasing (preserve)

Explicit > llama-observed > catalog-availability > configured
transport; overrides > source; `normalize` last. Canonical alias
ordering, first-wins collisions, explicit reservation unchanged.
Failed refresh retains last-good obs + source `retrieved_at` with
stale availability; initial failure yields no observations (provider
inactive); empty valid list replaces with active-but-empty.
Restored routes (v2 cache, no facts): obs unknown until fresh probe;
availability may be stale, operator overrides still apply; never
reconstruct obs from cached route metadata nor refresh TTL on
save/restart. Hidden per-server layers restore then re-probe.

## 7. Tests (each must fail if rule breaks)

- Architecture `["text"]` vs `["text","image"]` vs absent: reported
  `false` vs unknown for sibling modalities.
- Mode cross-product: single/legacy use props; router/llama-swap
  ignore global props (unknown); legacy `"multimodal"` exact-match
  infers image, `"Multimodal"` does not.
- Tools conjunction: one-sided `supports_tools=true` -> true; true+
  false -> false; both absent -> unknown; non-bool ignored.
- Reasoning: `supports_reasoning_effort=true` reports effort+reasoning
  support; effort `values/toggle/budget` stay unknown (no configured
  map); `false` reports false without inventing values.
- `stream:false` present proves `streaming=true`; absent = unknown.
- Numerics: `0/1/2.0/2.5/NaN/Inf/true/"3"` accepted only per
  `_limit_number`; invalid -> unknown, never zero/false.
- Limits provenance: winner source string exact
  (`/v1/models.meta.n_ctx`, `status.args.ctx-size`, props paths).
- Empty valid modality lists report false; missing/invalid lists stay unknown.
- Default 0/-1/-2 and fit-ctx retain exact value/special/source/kind; final
  invalid args never revive an earlier positive occurrence.
- Raw `metadata.router` injection still overwritten (unknown effort).
- Alias/shadow/collision: canonical order, first-wins, explicit
  reserve; stale/restore/empty/timestamp/race: concurrent
  catalog+llama publish keeps one snapshot (`-race`); list path does
  no extra GET (fake counts). Independent blackbox cases from same
  fakes as discovery doc.

## 8. Deferred (explicit later units)

Observed acquisition (this doc) -> typed reasoning map + 4-dest
policies (`plan_reasoning` port, `Generation` effort field) ->
final `bearer_session_compat=true` admission. No Muse/Gemini
resource projection, YAML, search, tools, release claims here.

## 9. Source facts vs root choices

Source facts: section-2 extraction/mode/partial-prop/conjunction/
stream-presence/numeric/unknown-rules. Deliberate divergences (kept):
narrow non-string-alias skip, URL hardening, whole-probe timeouts,
4MiB cap, no per-model fan-out. Root choices: observed-only first
(frozen above), keep `context_fallback`/non-empty overrides rejected
until full limits port, cache stays route-only. Root chose a closed observation
on each LlamaEntry and exact server_build provenance; no remaining choice blocks
implementation. No engine-specific configured claim is admitted in this slice.

## 10. Report

Artifact: this file only. Base `8f04c5b`. First vertical: worker
typed obs -> `ObservedLlama` -> atomic publish -> existing render.
Limitation: effort/toggle/budget/limits-fallback intentionally
unknown until mapper + limits units land; bearer flag stays rejected.
