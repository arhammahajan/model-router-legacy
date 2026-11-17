# Go request-reasoning contract (M4 design freeze, request vertical only)

Status: frozen design. Bidirectional ordinary Chat/Responses named effort
is accepted (432 external cases, 78 runner tests, full 11-package race suite,
independent reviews). Remaining controls and mappings are deferred. Baseline
source inventory below describes local main
`98acf8c`. Source: stable `git show HEAD:model_router/{reasoning,protocol,
app,adapters,client_compat,constants,discovery,config}.py`,
`HEAD:model_router/gemini.py`; stable HEAD only (working tree user-modified,
never read). Current Go: request IR/decoders/encoders, `Loss`/`EnforcePolicy`,
capability facts/snapshot ownership, response IR. Read:
`docs/go-bearer-session-compat-contract.md`, `docs/go-llama-capability-contract.md`.
Response IR + all 16 paths unchanged. Observed llama root compiles; flat-limit
provenance, review regressions integrated; 399 external cases and full 11-package race suite accepted. Catalog
review + canonical listing done. `Generation` still has NO reasoning control;
`bearer_session_compat=true` stays rejected. Native bypass + raw-body fidelity
preserved.

## 1. Scope

Freeze the next request-runtime vertical: typed reasoning intent +
destination plan + wire through EXISTING decode/encode ONCE. No Chat-JSON
intermediate, no `map[string]any` semantic params, no LiteLLM reintroduction.
Source `reasoning.plan_reasoning` + `_prepare_translation` /
`_prepare_gemini_translation` are facts, but `completion`/`extra_body`
adapter params are NOT wire truth: Go maps exact target JSON path + origin +
hard bounds. Out of scope: response reasoning output, retries/session/auth/
body-count, context fallback/limit overrides, Muse/Gemini resources, YAML,
search/tools, release.

## 2. Source facts (Python HEAD, frozen)

- Planner (`reasoning.py:plan_reasoning`): inputs `ingress,target,llama,
  params,fact,gemini_levels`; outputs `strip,losses,completion,body,origins`.
  Verdicts `exact|approximated|unsupported(=dropped)`; strict rejects both,
  lossy applies+reports. Level names never renamed/clamped
  (`minimal` stays `minimal`, never `low`); unknown value never clamped.
- Ingress shapes (`protocol.py:_clean/_validate`): Chat `reasoning_effort:str`
  + `extra_body.thinking{type,budget_tokens,display,summary?}` closed;
  Responses `reasoning{effort,summary,generate_summary}` closed;
  Anthropic `thinking{type,budget_tokens,display,summary}` closed +
  `output_config{effort,format}` closed; Gemini native
  `generationConfig.thinkingConfig{includeThoughts,thinkingBudget,
  thinkingLevel}` with budget-vs-level conflict = 400 (`gemini.py:thinking`,
  `generation`). Gemini `-1` = model dynamic default (no plan);
  `0` = `reasoning_effort none`; `>0` = `extra_body.thinking enabled`;
  level `MINIMAL|LOW|MEDIUM|HIGH` -> `reasoning_effort` lowercase by name.
- Admitted subset: effort conflict (`effort + thinking`) = 400
  `invalid_generation_parameter`; summary/`generate_summary`/`display`
  (non-Anthropic dest) = dropped with reason; `adaptive` non-Anthropic =
  dropped; `output_config.effort` carried only to Chat/Responses when in
  route values else dropped; Chat<->Responses same enum = exact;
  effort->Anthropic = approximated (budget/adaptive per model);
  Anthropic budget->Chat/Responses = approximated (bucketed level);
  effort->Gemini = approximated unless `gemini_levels && value in
  (low,medium,high)` = exact native level; Gemini levels can become named effort; budget delivery depends on the
  actual destination. `extra_body` is an adapter parameter, not Chat wire
  equivalence; ordinary Chat budget support must not be invented.
  OPAQUE history/signature output/private state is never an input control.
- Llama (`common.py:_apply_llama_thinking`, `constants.LLAMA_THINKING_BUDGETS`):
  explicit `chat_template_kwargs`/`thinking_budget_tokens` win; `none` ->
  `chat_template_kwargs.enable_thinking=false` (merge, not overwrite);
  `minimal:1024,low:2048,medium:8192,high:16384,xhigh:32768` ->
  `thinking_budget_tokens` setdefault; unknown/`max`/non-string adds nothing.
  Advertised `LLAMA_EFFORT_VALUES=(none,minimal,low,medium,high,xhigh)` /
  `STRATA_EFFORT_VALUES=(none,low,medium,high)` exist BECAUSE this mapper
  exists (`router_metadata.llama()` strata.compat/configured).
- Gemini level gating (`adapters.gemini_thinking_levels`): inspects model via
  `VertexGeminiConfig.is_gemini_3_or_newer`; failure = `False` (approximate).
  Go MUST NOT copy model-name heuristics; see section 5.
- Malformed BEFORE loss in both modes: `_clean`/`_validate_thinking`/
  `check_shape` 400 (`invalid_generation_parameter`/`invalid_request`,
  value-free) before any `plan_reasoning`; unknown nested keys closed.
- Stale caps: discovery freshness derives age/stale at render; planner treats
  unknown (null) as neutral EXCEPT explicit `false`/known-enum mismatch;
  no new refusal invented.
- Effort header (`client_compat.prepare_gemini_effort`): Gemini ingress +
  compat-ON only, validated against rendered canonical contract, conflicts
  rejected, never forwarded; still BLOCKED until F1-F8 full.

## 3. Go baseline (same base, no new domain yet)

- `protocol/ir.go`: `Generation` has sampling/tools/stream only, no
  reasoning slot; `Loss{field,reason,action}`, `EnforcePolicy` (strict
  pre-I/O reject / lossy carry + `EncodeLosses` header) done.
- Decoders shared across dest: `chat_decode` (`reasoning_effort`,
  `extra_body.thinking` validated, reasoning branches = diagnosed loss, never
  forwarded), `responses_decode` (`reasoning` object gated same-protocol),
  `anthropic_decode` (`thinking`/`output_config.effort` validated, bridge =
  loss), `gemini_decode_generation` (`thinkingConfig` validated shape,
  budget/level = loss `no representation`). Target renderers
  (`chat_for_*`, `anthropic_for_*`, `gemini_for_*`, `responses_for_*`)
  own per-dest losses; reasoning losses live there today and must migrate.
- Response pipeline still REJECTS output reasoning items/thought/signature/
  private state at decode, carries scalar usage only
  (`reasoning_tokens`/`thoughtsTokenCount` buckets). Do NOT broaden or
  promise private-reasoning fidelity.
- Capability: typed `Contract/Put/Get/Normalize/CheckRelations/
  ValidateOverrides/ApplyOverrides`, `Empty(dialect)+overrides+Normalize`
  flow; snapshot owns base contracts; raw `Model.Metadata.router` always
  overwritten (never trusted). Llama observed-only: `effort.supported` +
  native `openai-chat/reasoning_effort` shape only; enum/toggle/budget
  unknown until mapper lands. Route override = `EffectiveDialect`; provider
  owns auth; native bypass preserves raw body/unknown fields/numeric fidelity
  when compat OFF.

## 4. Frozen contract

### 4.1 `ReasoningIntent` (closed, `protocol` owns decode)

The semantic control is a sealed union with private fields and validated
constructors: absent, effort(level), disabled, enabled-budget(positive int64),
adaptive, and Gemini-dynamic-default. Generation owns one control plus typed
orthogonal options: Anthropic whole-output scope effort, Responses summary
request, display, and include-thoughts. Every supplied option retains presence
and its source path; summary values are not reduced to booleans. No public
string discriminator plus several nullable payloads, and no arbitrary path map.

The source decoder validates conflicts before constructing the union: effort
and thinking cannot coexist; Anthropic scope effort can accompany thinking
and is deliberately separate. Thinking requires a known type, enabled requires
budget, disabled/adaptive forbid budget, display is summarized|omitted.
`summary` is a string per `protocol.py:178-190`, not an invented closed enum.
Gemini admits THINKING_LEVEL_UNSPECIFIED as no control, budget >= -1,
and forbids budget+level. Integral int64 bounds and malformed nested fields
are validated before losses in both modes. Origins are static source paths.

Native routes continue through the existing raw-body bypass, without decoding
this intent or adding validation. Only translated paths construct the domain.

### 4.2 `ReasoningCapabilities` (typed, `capability` owns)

```go
type ReasoningCapabilities struct {
  Supported, ToggleSupported, EffortSupported, BudgetSupported *bool // nil=unknown
  // Preserve known-empty versus unknown; use the existing typed Value accessor.
  EffortValues OptionalStringList; EffortDefault *string
  EffortNative, ToggleNative, BudgetNative *NativeParam
  BudgetMin, BudgetMax, BudgetDefault *int64
}
func ReasoningFor(c Contract) ReasoningCapabilities // private, normalized trusted contract
```

- Source: snapshot base contract (trusted base + canonical overrides +
  `Normalize`) ONLY. Never opaque metadata. `false` = explicit unsupported;
  null/missing = unknown (neutral); `true` + published enum = admitted set.
  `CheckRelations` failures stay startup errors, not request 400s.

### 4.3 Planner (`protocol/plan_reasoning.go`, one shared seam)

`PlanReasoning(intent, destination, caps, runtime)` returns a typed target
control and diagnosed losses. Target controls form a closed union (Chat effort,
Responses effort, Anthropic thinking/scope, Gemini budget/level, llama native
controls, or absent). Encoders alone own JSON member names and serialization.
No `map[string]RawMessage`, dotted-path setter, raw JSON patch, or adapter
completion/body map is a semantic planning API.

Exact mappings emit NO Loss: Loss.Action remains approximated|dropped.
Unknown capabilities remain neutral except existing planner-specific conditions;
explicit false and known-enum mismatch diagnose loss. A known-empty enum is
not unknown. Preserve literal effort names without renaming/clamping. Whole-
output effort versus reasoning-only effort is approximated. The implementation
must enumerate real target wire mappings before admitting each target; an
unimplemented conversion remains its existing loss/refusal, never a placeholder
that claims an adapter will choose a value later.

The server resolves route, provider and private canonical capability contract
from the SAME pinned snapshot. Build base (catalog/llama/static) + canonical
overrides + Normalize through a shared snapshot selector used by listing and
request planning; never reconstruct from metadata.router or repin mid-request.
Retained stale contracts retain facts: freshness alone adds no refusal.

### 4.4 Gemini level-vs-budget gating (genuine missing fact)

Python's model-name check is NOT portable. Go gates exact-level ONLY on
trusted facts: route `reasoning.effort.native_parameter.protocol/path`
describes a level-shaped native path AND published `effort.values`
contains the level. Otherwise an implemented, source-grounded numeric budget conversion is
`approximated`; strict rejects it, lossy emits that concrete budget. Until
that conversion is implemented the existing unsupported loss stays in force.
There is no adapter in Go to pick a value. Do not invent per-model detection. Report as
limitation until a capability source publishes level-vs-budget.

### 4.5 Llama/Strata engine fact (minimal, same vertical)

Keep two independent trusted facts: generated llama-provider membership
(from config inventory), and observed engine (llama.cpp|strata|unknown from
usable props). Router/swap ignoring global props must NOT erase generated-
provider membership: the llama mapper is provider-specific, not inferred from
model names. Absent build_info gives no Strata evidence. Derive engine using
the source `local_engine` rule only when its props are usable.

A later mapper unit must emit actual native fields and only then advertise
configured enum/toggle/budget facts. `none` merges enable_thinking=false;
minimal/low/medium/high/xhigh map to 1024/2048/8192/16384/32768 under llama;
explicit native fields win. Keep native Chat passthrough unchanged in the
first unit. Any later native llama mutation is a separate explicit migration
with raw-value preservation and observed wire tests, not an accidental result
of calling native routes translated. Strata mappings require their own source-
backed wire table; do not substitute llama mappings merely by enum membership.

### 4.6 Seams, bypass, response boundary

- One shared preparation seam: decoders -> `ReasoningIntent` ->
  `PlanReasoning(caps from snapshot)` -> existing target encoders render
  the closed target control. No 16 per-pair reasoning copies, no duplicate untrusted
  validation. Route override selects `EffectiveDialect` dest; provider owns
  auth; native bypass = existing raw-body route remains unchanged.
- Response side UNCHANGED: output reasoning/thought/signature/private
  stays fail-closed; scalar usage only. Request tests use ordinary
  text/tool responses + existing fail-closed response cases.

## 5. Bounds, errors, losses migration

- Bounds: budgets `int64`, `>=1` (Gemini `>=-1`); overflow/non-integral/
  bool-as-int = 400; caps `min<=max`, default in range/values else startup
  `CheckRelations` error (existing). No silent clamp.
- Errors: malformed = 400 `invalid_generation_parameter`/`invalid_request`
  value-free pre-I/O both modes; losses = 400 `translation_loss` strict
  pre-I/O, lossy apply + `x-model-router-loss` header. Condition gates:
  unknown caps = neutral pass; explicit `false`/enum-mismatch = loss.
- First runtime unit: Chat ingress -> Responses destination named effort.
  Decode the Chat effort into the closed request IR; plan actual Responses
  `reasoning.effort` using canonical trusted capabilities; encode that field.
  Remove the replaced Chat-to-Responses loss branch in the same wave. Other
  destinations retain their existing diagnosed behavior until migrated. No
  orphan scaffold, no native-path mutation, no premature llama claims.
- Subsequent units migrate remaining source controls and destination mappings
  with their replaced branches deleted per unit. Then implement the llama
  mapper with trusted membership/engine facts and matching configured claims.
  Bearer compatibility stays startup-blocked until full F1-F8 delivery.

## 6. Tests (each must fail if rule breaks)

- Matrix 4 src x 4 dst + llama/Strata engine: exact (Chat<->Responses same
  enum, Gemini level-gated exact, llama budget/off), approx (budget<->level,
  Anthropic scope, Gemini budget map), dropped (summary/display/adaptive
  off-dest, unknown/`max` llama, unsupported caps), 400-before-loss
  (malformed shape, budget+level, effort+thinking, unknown nested key).
- Value-free errors; origin = source path on every loss; `minimal` never
  becomes `low`; stale/unknown caps neutral; `EffectiveDialect` override +
  native raw fidelity (compat OFF byte/number preserved); response
  thought/signature still rejected, scalar usage carried. `-race` publish +
  list-path-no-extra-GET preserved. No model-name inference test.

## 7. Open choices (bounded, source-proof only)

1. Gemini dynamic `-1` on translated dests: no explicit target control
   (destination default, mirrors Python no-plan). No loss emitted.
2. `includeThoughts=true` translated: dropped loss (no text-slot
   representation today). Revisit only with response-IR change (out of scope).

## 8. Report

- Artifact: `docs/go-request-reasoning-contract.md` only.
- Base `98acf8c`. First runtime unit: closed effort intent + `ReasoningFor` +
  `PlanReasoning` + Chat->Responses wire cutover, with replaced loss deletion.
  Llama/native mutation and other controls follow in separately verified units.
- Conflicts/limits: Gemini level-vs-budget lacks a trusted capability fact
  (approx fallback, section 4.4); Strata toggle/budget beyond section 4.5
  unknown until mapper; response private-reasoning fidelity out of scope;
  compat-ON header path blocked until F1-F8; no new refusal for stale caps.

## 9. Second runtime unit: reverse named effort (accepted)

Responses ingress to ordinary Chat destinations carries only validated named
`reasoning.effort` into actual `reasoning_effort`. Generalize the existing
closed intent with a closed source origin and reuse one named-effort planner
and target-control type across both OpenAI targets; encoders own member names.
Migrate callers and remove replaced planner/encoder APIs in the same wave.
Do not add a second pair-owned capability policy.

Pin the snapshot in the existing ingress preamble; thread that pin to planning.
Canonical base, overrides, normalization, false/empty/unknown gates and literal
preservation match the accepted forward unit. Null/empty reasoning objects have
no control. Malformed members fail before loss; unknown nested members fail.
Well-formed summary/generate_summary controls retain the current refusal in
both modes until their own migration. Other ingress/destination policies remain.

Generated llama providers retain their current pre-I/O reasoning refusal:
this unit adds no mapper, configured enum claims, or native mutation. Determine
membership from trusted snapshot inventory, never a model/provider-name prefix.
Native Responses and Chat paths remain raw passthrough. Include exact wire,
strict/lossy gates, aliases, actual dialect overrides, same-pin publication,
known-empty enum, malformed controls, and unchanged llama/native regressions.
