# Go Gemini-request reasoning contract (design freeze, request vertical only)

Status: frozen design, no implementation. Root accepted: shared ordinary
Chat/Responses named effort + local-runtime Llama/Strata mapper (452
external cases, 78 runner units, full 11-package race suite, independent
reviews). This unit adds ONLY Gemini generation ingress ->
ordinary Chat/Responses + known-local Chat runtimes through the EXISTING
shared planner/renderers. No outbound Gemini conversion, no bearer-flag
admission yet. Root reviews this freeze BEFORE implementation.

Source: stable `git show HEAD:model_router/{gemini,reasoning,protocol,
app,adapters,client_compat}.py` + `HEAD:router_metadata/__init__.py`
(constants only). NEVER working-tree `model_router/gemini.py`, live
config/env/creds/cache/logs. Probes: AST/stdlib only. Base `cb68b78`.
Read: `docs/go-request-reasoning-contract.md`,
`docs/go-llama-reasoning-mapper-contract.md`,
`docs/go-bearer-session-compat-contract.md`.

## 1. Scope

Useful Gemini ingress (`generationConfig.thinkingConfig.*`) as request
effort into the accepted closed target (`Absent/Named/Off/Budget`) and
the actual Chat/Responses encoders. Reuses the shared planner
(`PlanEffort`) and `capability.ReasoningFor` with NO pair-owned gates,
NO Chat-JSON intermediates, NO `map[string]any` semantic params, NO
`map` path setter / raw JSON patch. Out of scope: Gemini as a planning
DESTINATION (Chat/Responses/Anthropic -> Gemini thinking stays on current
losses), `prepare_gemini_effort` / bearer compat (flag stays
startup-rejected until full F1-F8; no unused compat helpers), response
reasoning output, retries/session/auth/body-count, unrelated generation
controls.

## 2. Source facts (Python HEAD, frozen)

- `gemini.py` `_Translator.thinking` (`generationConfig.thinkingConfig`,
  closed keys `includeThoughts/thinkingBudget/thinkingLevel`; unknown
  nested key = 400): `includeThoughts` bool-validated, never an effort
  control; budget+level BOTH present (non-null) = 400; budget `_int(...,
  low=-1)` else 400; `0` -> `reasoning_effort "none"` (origin
  `...thinkingConfig.thinkingBudget`); `>0` -> `extra_body.thinking
  {type enabled, budget_tokens}` (origin `...thinkingConfig.
  thinkingBudget`); `-1` = model dynamic default: NO plan, NO loss, NO
  origin. Level str-validated, must be in (`THINKING_LEVEL_UNSPECIFIED,
  MINIMAL, LOW, MEDIUM, HIGH`) else 400; `UNSPECIFIED` = no control;
  else `reasoning_effort` lowercase level name (origin `...
  thinkingConfig.thinkingLevel`). Returns `includeThoughts is True`.
- Verified: `-1` is NOT an alias of `none`. `0` disables; `-1` emits
  nothing (destination default). Int64 hardening is declared at the Go
  decode: bool-as-int, non-integral, overflow, out-of-range are 400s.
- `reasoning.py plan_reasoning` branch order is the planner reference:
  `reasoning.supported=false` first (none strips exactly), then none's
  toggle gate (LlamaCpp maps directly after it; ordinary/Strata also
  check effort/enum), then named effort checks effort support + known
  enum before the runtime mapping. Literal names never renamed/clamped;
  known-empty enum admits nothing; unknown (nil) facts stay neutral.
  Known Llama budgets exact after budget false/min/max gates
  (`LLAMA_THINKING_BUDGETS`: minimal 1024, low 2048, medium 8192, high
  16384, xhigh 32768). Strata has NO native budget conversion: ordinary
  named semantics only.
- `protocol.py`: malformed shape fails 400 (`invalid_generation_
  parameter`/`invalid_request`, value-free) BEFORE any loss, both modes;
  unknown nested keys closed. `app.py` Gemini path: `to_chat` -> Chat
  params -> `_prepare_translation` with `gemini_levels` from
  `adapter.gemini_thinking_levels` (model-name check, NOT portable).
  Native Gemini same-protocol = raw bypass, unchanged.

## 3. Go baseline (same base, to be superseded in one wave)

- `protocol/gemini_decode_generation.go d.thinking`: shape validated,
  then budgets (`i != -1`) and levels both hardcode
  `loseDrop(... "no representation")`; `includeThoughts=true` keeps its
  existing loss; conflict/shape stay 400. `Generation.Reasoning` holds
  only the named Chat/Responses control.
- `server/gemini_to_chat.go:52`, `server/gemini_to_responses.go:51`:
  both encode with `protocol.AbsentEffort()` (no planning).
- `server/native_gemini.go handleGemini` does NOT use `startPreamble`:
  it inlines method/auth/query-allowlist/deadline/generation-slot/body
  handling and resolves via `s.resolveModel` with NO snapshot pin.
  `serveGeminiToChat/Responses` plan with provider-lossy only, no caps.
- Accepted pattern to mirror: `server/responses_to_chat.go` (pin from
  caller -> `snap.RequestCapability` -> `ReasoningFor` -> Unobserved
  refusal -> `PlanEffort` scope -> `EnforcePolicy` -> encode).

## 4. Frozen contract

### 4.1 Closed intent (protocol owns decode)

Extend `ReasoningIntent` with two further closed variants, private
fields + validated constructors only:

- `Absent` (nothing supplied; also the canonical form of dynamic
  default, see below), `Named(level)` literal incl. `"none"`,
  `Off` (budget `0`), `Budget(positive int64)`,
  `DynamicDefault` (budget `-1`, canonicalizes to `Absent` at plan).
- Canonicalizing `-1` to absent loses NO diagnostics: source emits no
  params, no loss, no origin for `-1`, so `Absent` is behavior-identical
  downstream and a distinct renderable variant would be orphan state
  with no encoder. Keep the constructor evidence (`-1` seen) out of
  losses/headers; do not surface it as a loss.
- Origins are closed: `generationConfig.thinkingConfig.thinkingBudget`
  and `generationConfig.thinkingConfig.thinkingLevel` only. Never an
  arbitrary caller string. Bare `thinkingConfig` with only
  `includeThoughts` constructs NO intent (keeps its existing loss) and
  therefore never triggers the unknown-runtime refusal.

### 4.2 Shared PlanEffort generalization

Generalize `PlanEffort` (no copy): intent `Off` follows the existing
disabled branch (toggle gate, then LlamaCpp direct / ordinary+Strata
effort-enum check); `Budget(n)` follows the enabled-budget position
(budget-false/min/max gates, then LlamaCpp exact member, ordinary
Strata/Chat named?? no: ordinary Chat has no budget wire -> dropped
loss, Responses always dropped/misuse). `Named` keeps the accepted
branch order exactly. No pairwise planner gates, no Chat-JSON
intermediate, no `map` semantic patch.

### 4.3 Wire matrix (actual semantics, not provider default)

| Gemini source | Intent | Chat ordinary | Chat LlamaCpp | Chat Strata | Responses any |
|---|---|---|---|---|---|
| budget `-1` / level UNSPECIFIED / absent / null members | Absent | nothing | nothing | nothing | nothing |
| budget `0` (+caps) | Off | `none` exact | kwargs toggle exact | `none` exact | `none` exact |
| budget `>0` (+caps) | Budget(n) | dropped loss | exact budget member | dropped loss | misuse/dropped |
| level MINIMAL/LOW/MEDIUM/HIGH (+caps) | Named(lower) | literal exact | budget table exact | literal exact | literal exact |
| budget+level / bad shape / bool-as-int / overflow / unknown nested / empty-schema violation | 400 both modes, pre-loss | - | - | - | - |
| `includeThoughts=true` | none (existing loss unchanged) | - | - | - | - |

Budget variant renders ONLY Chat-local: `EncodeChatRequest` already
renders all four target kinds; `EncodeResponsesRequest` admits only
Named/Absent and fails any other combination as internal misuse.
Destination is `model.EffectiveDialect(p)` (actual), never a provider
default. Provider owns auth/session/headers/count; untouched.

### 4.4 Snapshot pin + explicit threading (minimal)

`handleGemini` keeps its custom URL preamble (model/method come from
the path, not a body `"model"`; `startPreamble` must NOT be reused).
Minimal change: pin `snap := s.reg.Current()` once where the model is
resolved, resolve model+provider from that snap, compute
`dest`/`RequestCapability`/`LlamaRuntime` from the SAME pin, and pass
`(snap, caps/scope)` as explicit function arguments into
`serveGeminiToChat/Responses`. No context values, no global repin, no
`metadata.router` reconstruction, no mid-request repin. Stale retained
snapshots keep facts; freshness alone adds no refusal. Unknown cached
local runtime keeps the CURRENT unsupported behavior (pre-I/O hard
refusal when intent present; absent intent proceeds); no engine guess.
Known-empty enum != unknown; explicit `false`/enum-mismatch diagnose;
no invented clamp; no model-name heuristics; no extra GET.

## 5. Bounds, errors, deletion list

- Bounds: budgets int64 `>=1` (`0` = Off, `-1` = Absent); overflow /
  non-integral / bool-as-int / `<-1` = 400 value-free pre-I/O both
  modes. Null member == absent. `{}` thinkingConfig == Absent, no loss.
- Losses: strict 400 `translation_loss` pre-I/O with zero upstream IO;
  lossy applies + `x-model-router-loss` header. Unknown caps neutral
  except existing planner gates; explicit `false`/known-enum mismatch =
  dropped loss with the static source path.
- Unchanged: native Gemini raw bypass (byte/number fidelity, compat
  OFF); Anthropic-destination thinking losses/refusals; summaries +
  private-output reasoning fail-closed; `bearer_session_compat=true`
  startup-rejected; cache-v2/config policies.
- Exact branch deletions in the same wave (no orphans): `d.thinking`
  budget `loseDrop(...thinkingBudget...)` for `i != -1` superseded by
  Off/Budget/Absent construction; level `loseDrop(...thinkingLevel...)`
  for named levels superseded by Named construction; both
  `AbsentEffort()` encode calls in `serveGeminiToChat/Responses`
  replaced by the planned effort; `DecodeGeminiForAnthropic` untouched.
  No new budget capability claims: mapper renderability alone invents
  no `budget.supported`/bounds/default facts.

## 6. Tests (each must fail if rule breaks)

Same Gemini source x ordinary Chat/Responses/LlamaCpp/Strata with
levels/budgets/off/default; strict zero-IO vs lossy drop+header;
native/raw bigint unaffected; malformed (both modes, incl. XHIGH level,
conflict, bool-as-int, overflow, unknown nested, empty schema) before
loss; includeThoughts-only (no intent, no refusal); cached-unknown /
stale-pin / overrides / aliases / actual-dest; Unobserved refusal both
modes; no model-name heuristics, no extra GET; mutations catch the
loss gate, static origin, typed budget wire, Off-vs-`-1` separation.

## 7. Source conflicts / open facts (not handwaving)

- Go `d.thinking` currently ACCEPTS `XHIGH` level; Python source set
  has no `XHIGH` (only MINIMAL/LOW/MEDIUM/HIGH). Freeze: reject `XHIGH`
  (400, like unknown level) to match source.
- Gemini level-vs-budget still has no trusted capability fact (model-
  name check not portable): approximated fallback stays per section 4.4
  of the request contract until a capability source publishes it.
- Upstream budget support stays unknown-neutral: no claim invented from
  mapper renderability. Strata budget mapping unknown: ordinary named
  only. Response private-reasoning fidelity out of scope.
- New modules < 700 lines total; no behavior change outside this unit.

## 8. Report

- Artifact: `docs/go-gemini-request-reasoning-contract.md` only.
- Next runtime unit: extend intent + generalize `PlanEffort` + thread
  the same-pin plan into both Gemini bridges with the deletion list
  above; reversals/regressions per section 6.
