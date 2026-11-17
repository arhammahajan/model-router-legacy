# Go remaining-reasoning contract (design freeze, request vertical only)

Status: first Anthropic disabled-to-Chat/Responses unit is implemented and
independently reviewed. The integrated baseline passes 545 external cases,
78 runner tests, full eleven-package race suite, vet and formatting.
Other reasoning mappings below remain design, not runtime claims.
Design base: `a83929e` (bearer compat 518 accepted).
Source: stable `git show HEAD:model_router/{reasoning,protocol,adapters,
constants,common,gemini}.py` + `HEAD:router_metadata/__init__.py` only.
Never working `gemini.py`, `router.toml`, live env/creds/cache/logs.
Read: `docs/go-request-reasoning-contract.md` (many baseline claims stale:
`Generation` now HAS `Reasoning`; Chat<->Responses named + Gemini
Off/Budget/levels + native llama mapper + bearer compat are implemented),
`docs/go-gemini-request-reasoning-contract.md`,
`docs/go-llama-reasoning-mapper-contract.md`,
`docs/go-bearer-session-compat-contract.md`.
Implemented: `ReasoningIntent` Absent/Named/Off/Budget (origins Chat,
Responses, GeminiBudget, GeminiLevel, Compat); `PlanEffort` for
TargetChat/TargetResponses/TargetAnthropic-terminal + Ordinary/Local/
Unobserved scopes; `ReasoningFor`; Chat/Responses/Gemini decoders;
Chat/Responses encoders; same-pin `snap.RequestCapability` wiring.
Remaining: Anthropic thinking/output_config as SOURCE; Chat/Responses/
Anthropic thinking controls to ALL targets; outbound Gemini + Anthropic
native plans; orthogonal options (display/summary/includeThoughts/
generate_summary) as typed data, never strings.

## 1. Source facts (Python HEAD, frozen)

- Grammar (`protocol._clean/_validate/_closed_generation_object`,
  `_validate_thinking`): Chat `reasoning_effort:str` + `extra_body.thinking
  {type,budget_tokens,display,summary}` closed; Responses `reasoning{effort,
  summary,generate_summary}` closed strs; Anthropic `thinking{type,
  budget_tokens,display,summary}` + `output_config{effort,format}` closed;
  Gemini `thinkingConfig{includeThoughts,thinkingBudget,thinkingLevel}`
  closed; unknown nested keys = 400 both modes before loss.
- Thinking shape: `type` in (enabled,disabled,adaptive); enabled REQUIRES
  `budget_tokens>=1`, others forbid it; `display` in (summarized,omitted);
  `budget+level` (Gemini) and `effort+thinking` (Chat/Responses) = 400
  `invalid_generation_parameter` value-free before `plan_reasoning`.
- Planner (`reasoning.plan_reasoning`) branch order is normative:
  `reasoning.supported=false` first (disable strips exactly); then
  disable toggle gate (Anthropic-native / llama / ordinary+Strata /
  Gemini variants); then thinking adaptive (non-Anthropic drop, Anthropic
  approximated) and enabled (budget gates, llama body, Gemini completion,
  Anthropic-native passthrough, Anthropic-ingress bucket approximated,
  else native-route drop); then named effort (support+values, llama table,
  Anthropic approximated, Gemini level-vs-budget); then `output_config.
  effort` scope (carry iff no effort_off, non-llama, Chat/Responses dest,
  value in route values else drop; always approximated whole->reasoning
  scope note). Literals never renamed/clamped; `minimal` stays `minimal`.
- `completion`/`extra_body` adapter params are NOT wire truth: Go maps the
  exact target JSON member + origin + bounds. `output_format`/`metadata`/
  `top_k` routing stays as-is. Opaque history/signature/private output is
  never an input control.

## 2. Go baseline (same base)

- `protocol/reasoning_intent.go`: Absent/Named/Off/Budget only; no
  adaptive, no enabled-budget-as-thinking, no scope effort, no options.
- `protocol/plan_reasoning.go`: TargetChat/TargetResponses +
  TargetAnthropic bearer-terminal drop; no TargetGemini, no Anthropic
  native target; Budget renders only LlamaCpp-Chat, else diagnosed drop.
- Decoders: Anthropic `thinking disabled`=loss, enabled/adaptive/
  between_tools=hard 400 same-protocol; `output_config`=validated loss;
  Chat `extra_body.thinking`=validated loss; Responses summary/
  generate_summary=hard 400; Gemini thinkingConfig builds Off/Budget/
  Named. Encoders: Chat renders all four kinds; Responses Named/Absent
  only (Budget/Off misuse=500); Anthropic/Gemini encoders ignore
  reasoning entirely. Response IR stays fail-closed (scalar usage only).

## 3. Candidate A: evolve shared typed pipeline (proposed)

Extend the closed union + options; generalize `PlanEffort`; one
destination each for outbound Gemini/Anthropic; encoders own wire only.

```go
// protocol/reasoning_intent.go (extend, no new module for intent)
type ThinkingKind uint8 // Disabled | Enabled | Adaptive
type ReasoningOptions struct {
  Display *string // "summarized"|"omitted", presence-typed
  Summary *string // Anthropic/Chat thinking summary string
  IncludeThoughts *bool // Gemini only, never an effort control
  RespSummary *string; RespGenerateSummary *string // Responses-only
}
type ReasoningIntent struct {
  kind EffortKindX; level string; budget int64
  thinking ThinkingKind; scope string; hasScope bool
  opts ReasoningOptions; origin EffortOrigin // new origins below
}
func NewAnthropicThinkingDisabled() ReasoningIntent // origin thinking
func NewAnthropicThinkingEnabled(budget int64, o ReasoningOptions) (ReasoningIntent, bool)
func NewAnthropicAdaptive(o ReasoningOptions) ReasoningIntent
func NewAnthropicScopeEffort(level string) (ReasoningIntent, bool) // origin output_config.effort
func NewChatThinkingEnabled(budget int64, o ReasoningOptions) (ReasoningIntent, bool)
func NewResponsesSummary(...) (ReasoningIntent, bool) // diagnosed, never planned silently
```

```go
// protocol/plan_reasoning.go (generalize, no copy)
type EffortTarget int // + TargetGemini, TargetAnthropicNative
type PlannedEffort struct { kind; effort string; budget int64; thinking ThinkingKind; level string }
// PlanReasoning(intent ReasoningIntent, caps capability.ReasoningCapabilities,
//   scope RouteScope) (PlannedEffort, []Loss)
```

Usage: decoders -> `ReasoningIntent` (malformed 400 first) ->
`PlanEffort(caps from SAME snap, scope with EffectiveDialect dest)` ->
`EnforcePolicy` -> `EncodeChat/Responses/Anthropic/GeminiRequest(gen,
planned,...)`. No `map[string]any` semantic params, no Chat-JSON
intermediate, no per-pair planner copy, no new capability policy.
Same-wave deletions: replaced Anthropic/Chat/Responses thinking +
output_config loss/refusal branches that the new intent covers; replaced
`EncodeAnthropic/GeminiRequest(gen,...)` signatures (thread `planned`);
removed destination-local effort gates. Orphan branches fail review.

## 4. Candidate B: pair-owned mappers + adapter params (rejected)

Per-pair `planChatToGemini`, `planAnthropicToChat`, ... each with own
gates; `completion`/`extra_body` maps threaded as semantic params;
optional Chat-JSON intermediate for Responses/Anthropic hops.
Same-wave deletions: none coherent (each pair owns its branch, nothing
can be deleted without breaking another pair).
Rejected: duplicates branch order N times (drift from §1 order);
`completion` params are not wire truth (§1); Chat-JSON intermediate
loses origins/bounds and invents Chat equivalence for `extra_body`
budgets; capability gates diverge per pair; review cost scales with
pairs, not controls.

## 5. Comparison and choice

A keeps one branch order, one capability gate set, one origin per
control; B multiplies all three. A deletes replaced branches per unit
(no orphans); B cannot. A separates adapter params from wire (encoders
render `thinkingConfig`/`thinking` members directly); B threads them as
semantics. Choose A: smallest diff on the accepted `PlanEffort` design,
evolves `ReasoningIntent` + `PlanEffort` + four encoders, no pair copy,
no map params, no Chat-JSON intermediate.

## 6. First runtime unit (smallest useful, independently shippable)

Anthropic `thinking type=disabled` as Off SOURCE to existing targets.
Decode `thinking{type:disabled}` (existing Go null/validation behavior) into
the existing Off intent with origin `thinking` for Chat/Responses
destinations only; enabled/adaptive/between_tools,
`output_config`, display/summary, outbound Gemini/Anthropic stay on
current behavior. Reuses Off branch, caps gates, Chat/Responses
encoders verbatim (incl. LlamaCpp toggle + Unobserved refusal +
`none`-enum checks). No new target, no budget table, no native
mutation, no compat change.
Deletions same wave: Anthropic-decode disabled-loss branch for the
migrated destinations only; thread `planned` where the caller still
uses the old `Encode*` signature. Malformed (bad type, non-null budget/display, unknown nested key) keeps
its existing 400 before loss in both modes. Existing null-as-absent behavior
is preserved; broader source display/summary support is a later typed unit.

## 7. Errors, origins, gates, IO (all units)

- Malformed: 400 `invalid_generation_parameter`/`invalid_request`,
  value-free, pre-loss, both modes, zero upstream IO. Conflicts
  (effort+thinking, budget+level, scope+disabled) fail here.
- Losses: strict 400 `translation_loss` pre-IO; lossy apply +
  `x-model-router-loss` header. Unknown caps=nil neutral; explicit
  `false`/known-empty/known-enum mismatch=diagnosed drop; literals
  never clamped; `minimal` never `low`.
- Origins (static, value-free): `reasoning_effort`,
  `extra_body.thinking[.display]`, `reasoning.effort`,
  `reasoning.summary`, `reasoning.generate_summary`, `thinking`,
  `thinking.display`, `output_config.effort`, `generationConfig.
  thinkingConfig.thinking{Budget,Level}`, `x-model-router-
  reasoning-effort`. One origin per loss.
- Gate order per §1; same-pin `snap.RequestCapability` for route+
  provider+caps; dest=`model.EffectiveDialect(p)`; provider owns auth;
  `EnforcePolicy` before any `s.up.Do`; native same-protocol stays raw
  bypass (byte/numeric fidelity, compat OFF).

## 8. Trusted-fact gaps + conservative loss policy

- Gemini level gate: Python uses `adapter.gemini_thinking_levels`
  (model-name check, NOT portable). Go gates exact level ONLY on
  `reasoning.effort.native_parameter.protocol/path` level-shaped +
  published `effort.values` containing it; else implemented numeric
  budget conversion is `approximated`, unimplemented stays `dropped`.
  No model-name inference, ever.
- Anthropic adaptive gate: Python delegates to LiteLLM model-dependent
  budget/adaptive choice. No portable capability fact exists; Go has no
  invented table. Adaptive stays `dropped` non-Anthropic,
  `approximated` Anthropic-native only when source says so.
- Final wire fallback only if source justifies: `-1`/UNSPECIFIED=
  Absent (no loss); disable strips when unsupported; `none` emits only
  via effort/enum gates. No silent default, no clamp.
- Bearer `TargetAnthropic` terminal drop (§6 of bearer contract) is NOT
  reversed by this design. Any future Anthropic-outbound approximation
  is a separately named scope (`TargetAnthropicNative`) with its own
  unit, never a silent widening of `CompatAnthropicRoute`.

## 9. Tests (each must fail if rule breaks)

HTTP fixtures per ingress x dest (Chat/Responses/Anthropic/Gemini x
Chat/Responses; Anthropic/Gemini outbound when their unit lands):
exact/approx/drop matrix, 400-before-loss shapes, conflict pairs,
static origins, literal preservation, stale/unknown-cap neutral,
`EffectiveDialect` override, native raw fidelity, response
thought/signature still rejected + scalar usage carried, `-race`
same-pin concurrency, no model-name heuristic, no extra GET.
Mutations: drop origin, swap gate order, clamp `minimal`, forward
adapter map, skip `EnforcePolicy`, invent budget caps — all must fail.
Unit scope only; no framework prerequisite.

## 10. Report

- Artifact: `docs/go-remaining-reasoning-contract.md` only.
- Native opaque requests unchanged; scalar response/private fail-closed
  unchanged. Missing evidence is reversible-safe: unknown stays
  neutral, unsupported stays diagnosed drop, never silent emit.
