# Go llama/Strata reasoning-mapper contract (M4 bounded vertical, design freeze)

Status: frozen design only. No runtime/config/test edits in this slice.
Base: root `a44f641` (bidirectional ordinary named-effort accepted pending
review-regression rerun; 432 external / 78 runner / full 11-package race green).
Artifact: this file only, `<=330` lines. Root reviews freeze BEFORE implementation.
No children/PR/push. Source: stable `git show HEAD:model_router/{common,reasoning,
app,adapters,protocol,constants,discovery,config}.py`,
`HEAD:router_metadata/__init__.py`, `HEAD:model_router/client_compat.py` (effort
header only). NEVER working `gemini.py`/live `router.toml`/env/credentials/cache/
logs. Read: `docs/go-request-reasoning-contract.md` (planner/seams),
`docs/go-llama-capability-contract.md` (observed-only slice),
`docs/go-bearer-session-compat-contract.md` (F6 sequencing). Go baseline read from
worktree: `go/internal/{protocol,capability,router,server,transport,discovery}`.

## 1. Scope

Freeze source-exact WORKING Go llama/Strata effort conversion, and only then the
truthful router-configured enum/toggle/budget claims that depend on it. This is the
prerequisite vertical for bearer effort F6. Out of scope: response IR, media/private
reasoning output state, Muse/Gemini resources, YAML, tool expansion,
`context_fallback`, non-empty `limit_overrides`, `bearer_session_compat=true`
admission (all stay startup-rejected / deferred as today).

## 2. Python source facts (frozen)

- Constants (`constants.py`): `LLAMA_THINKING_BUDGETS =
  {minimal:1024, low:2048, medium:8192, high:16384, xhigh:32768}`. `"max"` is
  deliberately absent (means server default). `router_metadata`: `LLAMA_EFFORT_VALUES
  = (none,minimal,low,medium,high,xhigh)`; `STRATA_EFFORT_VALUES =
  (none,low,medium,high)`.
- Mapper (`common.py:_apply_llama_thinking(body, effort)`): request-only. Non-string
  effort returns without touching the body. `none`: `chat_template_kwargs` absent
  creates `{"enable_thinking": False}`; dict merges as
  `{"enable_thinking": False, **kwargs}` (explicit native fields win, existing keys
  preserved). Non-dict `chat_template_kwargs` (incl null) is left untouched (no
  crash, no overwrite). Named budget level: `body.setdefault(
  "thinking_budget_tokens", BUDGET)` (explicit native budget wins). Unknown/`max`/
  non-string adds nothing; server default applies. No clamp, no rename.
- ONLY runtime caller (`app.py:_passthrough`, native same-protocol path): `if
  provider.llama_cpp and ingress == OPENAI_CHAT: _apply_llama_thinking(body,
  body.pop("reasoning_effort", None))`. The wire member is consumed (`pop`), never
  forwarded. Translated paths NEVER call it directly; they use `plan_reasoning`
  with `llama=provider.llama_cpp`, whose `plan.body` carries the same two native
  fields and is merged in `adapters._translation_call_kwargs` via `native["body"]`
  into `extra_body`. Strata providers have `llama_cpp == False` (`discovery:
  llama_cpp=engine != "strata"`), so NEITHER path applies the llama budget map to
  them. `local_engine(props)`: first whitespace token of string `build_info`
  lowercased; `strata|polystrata` else `llama.cpp`; non-mapping/absent/blank props
  fall back to `llama.cpp`. Engine is independent of model names and of membership.
- `plan_reasoning(ingress, target, llama, ...)`: `none` + llama emits
  `body={chat_template_kwargs:{enable_thinking:False}}`; named level in map emits
  `body={thinking_budget_tokens: BUDGET}`; level outside map drops
  (`"llama.cpp has no control for this effort level"`); thinking-disabled + llama
  same `none` body. Thinking-enabled budget + llama emits
  `body={thinking_budget_tokens: budget}` after bounds gating. Budget bounds and
  `effort+thinking` conflict are validated BEFORE planning (400, value-free).
- Strata configured claims (`router_metadata.llama(..., engine)`): when
  `engine=="strata"`, and ONLY then: `reasoning.effort.supported=true` (inferred,
  `strata.compat`), `values=list(STRATA_EFFORT_VALUES)` (inferred),
  `native_parameter={protocol:openai-chat, path:reasoning_effort}` (inferred),
  `reasoning.toggle.supported=true` (inferred, field `none`),
  `toggle.native_parameter={protocol:openai-chat, path:reasoning_effort,
  values:{off:none}}` (inferred), source `strata.compat` with verification
  `PolyStrata 0.1.45 serve/frontend.py effort_kwargs; identified by
  /props.build_info`. Llama branch mirrors with `router.llama_thinking_map`,
  kind `configured`, values `LLAMA_EFFORT_VALUES`, no toggle/budget/default.
  Control recognition MUST key on `engine=="strata"` at extraction; a matching
  effort enum NEVER proves Strata. Observed template shape
  (`chat_template_caps.supports_reasoning_effort` native `reasoning_effort`) is an
  upstream-shape report, not a Go conversion claim.
- Headers: `x-model-router-reasoning-effort` exists ONLY on the Gemini+compat path
  (`client_compat.prepare_gemini_effort`), validated against the rendered canonical
  contract, conflicts rejected, never forwarded (`_DROP_REQUEST_HEADERS`). Ordinary
  Chat/Responses `reasoning_effort`/`reasoning.effort` are BODY members, not headers.
- Request-only boundary: reasoning controls are ingress params. Output
  thinking/summary/signature/private state is never an input control (fail-closed
  on response decode, scalar usage only).

## 3. Go baseline (same base, no new domain yet)

- Typed intent: `ReasoningIntent` (closed, `protocol/reasoning_intent.go`: absent /
  literal level + `ChatEffortOrigin|ResponsesEffortOrigin`), constructors
  `NewChatEffort`/`NewResponsesEffort` (empty rejected). Planner
  `PlanNamedEffort(intent, caps, isLlama)` (`protocol/plan_reasoning.go`): unknown
  nil facts neutral; explicit `false`/known-empty-mismatch dropped; literals never
  renamed/clamped; llama branch currently diagnosed loss (`no reviewed bridge
  mapping`). Encoders own wire names: `EncodeChatRequest` emits `reasoning_effort`,
  `EncodeResponsesRequest` emits `reasoning:{effort}`. Decoders own malformed shape
  (`chat_decode.go`, `responses_decode.go:decodeResponsesReasoningForChat`): null =
  absent, empty object = no control, unknown nested keys/non-string members = 400
  pre-loss both modes, summary/`generate_summary` retain hard refusal both modes.
- Membership: `Snapshot.HasLlamaProvider(name)` (`router/snapshot.go`) = active from
  the llama layer (reachable or stale), never a name heuristic. Planning pin:
  `RequestCapability(model, provider)` = `CanonicalBase` (catalog base | llama base
  | `Empty(effDialect)`) + trusted overrides + `Normalize`, caller-owned; same pin
  supplies route/provider/caps (`server/chat_to_responses.go`,
  `server/responses_to_chat.go`). Raw `metadata.router` never read.
- Observed facts: `LlamaModelObs` (private, `capability/llama.go`) via
  `ExtractLlamaObs` boundary only; `ObservedLlama(obs, wall)` -> private `Contract`;
  `LlamaEntry.Obs` cloned on every ownership boundary (`router/registry.go`,
  `discovery/llama.go`); nil Obs (incl cache restore, route-only v2 cache) = unknown
  until fresh probe; router/swap modes pass empty props (global props never become
  per-model policy); no per-model fan-out; no reads during listing/generation.
- Native: same-protocol Chat/Responses forward byte-identical except documented
  `model`-alias rewrite via `RawMessage` members (`server/native.go:
  rewriteModelAlias`, `serveNative`, `handleResponses`); transport/session/provider
  identity/retry stable (`transport.OutboundHeaders`, `prepareSession`). Ordinary
  nativeChat/Responses stay unchanged in this vertical.
- ReverseResponses (`server/responses_to_chat.go`): preflight hard-refuses generated
  llama when `gen.Reasoning.IsPresent()` (400 `invalid_generation_parameter` both
  modes, before I/O). Deletion is tied to the REAL mapper landing below.

## 4. Frozen contract

### 4.1 Wire matrix (source-grounded; body members unless noted)

| Ingress control | Destination | Python behavior (Go MUST match) | Go wire emit |
|---|---|---|---|
| Chat `reasoning_effort: none` | llama_cpp native (`_passthrough`) | consume (`pop`); merge `chat_template_kwargs.enable_thinking=false`, explicit keys win; non-dict left alone | mutate decoded `map[string]RawMessage` `chat_template_kwargs` member only (section 6) |
| Chat `reasoning_effort in {minimal,low,medium,high,xhigh}` | llama_cpp native | consume; `setdefault thinking_budget_tokens=BUDGET`; explicit budget wins | same, one member only |
| Chat `reasoning_effort` unknown/`max`/non-string/absent | llama_cpp native | `pop` consumed, adds nothing | consume, emit nothing |
| Chat `reasoning_effort` (any present incl `none`) | llama_cpp translated (route dialect openai-chat, other provider) | `plan_reasoning` llama branch: strip ingress, `plan.body` = `none` body or budget body or dropped loss | encode `plan.body` members once via existing translated seam; diagnosed losses via `EnforcePolicy` |
| Responses `reasoning.effort` (same value set) | llama_cpp native+translated | same two rows as Chat (planner treats both origins; `strip` removes `reasoning` object vs `reasoning_effort`) | same; origin field preserved for loss diagnostics |
| Any `reasoning_effort`/`reasoning.effort` | Strata native or translated | NO llama map (`llama_cpp==False`); Strata native wire IS `reasoning_effort` itself (`none|low|medium|high` per `strata.compat`); translated planning follows non-llama target branches | carry/validate literal; never substitute llama budgets by enum membership |
| Anthropic thinking/Gemini thinking/native Gemini or Anthropic routes | any | unchanged by this vertical (existing losses/refusals stay) | no new mapping invented |
| Response-side reasoning/thought/signature/private state | any | never an input control | unchanged fail-closed; scalar usage only |

Origins: Chat `reasoning_effort`, Responses `reasoning.effort`, Gemini-compat header
`x-model-router-reasoning-effort` (compat path only). Loss `field` uses the closed
source origin. Exact mappings emit NO loss; `approximated|dropped` only where Python
reports them. `minimal` stays `minimal`; `max`/unknown never clamped.

### 4.2 Concrete first unit (one reviewable slice)

Prefer ONE unit covering native-Chat + translated (Chat and Responses ingress)
through a single shared deep typed mapper if reviewable: extend the closed target
union (present `NoneOff | Budget(int64)` + absent) planned by ONE function taking
`(ReasoningIntent, ReasoningCapabilities, isLlama, engine)` with branch order
mirroring `plan_reasoning` llama section; native applier + translated body emitter
both consume it; encoders/`_passthrough`-equivalent own member names. Justify a
smaller first unit ONLY if the combined review is not tractable: then native-Chat
consume+merge/setdefault first (it replays the proven `_passthrough` mutation),
translated second, with the shared type already in place. Either way:

- Cut callers over in the same wave: wire the new plan into native-Chat llama
  forwarding AND the translated Chat/Responses llama paths that pass
  `isLlama=true` today; delete the replaced `no reviewed bridge mapping` llama
  branch AND the `responses_to_chat.go` preflight hard refusal for generated llama
  (it exists only because there is no mapper). No permanent dual planner loops,
  no scaffold claims, no orphan loss branch.
- Keep Strata on its own path: Strata recognition by pinned `engine` fact only;
  Strata emits/validates `reasoning_effort` literals (`none` toggle-off per
  `values:{off:none}`), never llama budgets. Do not ship Strata configured claims
  without the matching Strata wire behavior in the same unit.
- New configured facts ONLY in the same unit as the working mapper:
  llama `effort.supported=true`+`values=LLAMA_EFFORT_VALUES`+native `reasoning_effort`
  (`configured`, `router.llama_thinking_map`); Strata effort+toggle facts exactly
  per section 2 (`inferred`, `strata.compat`). The already-observed native
  `reasoning_effort` shape is NOT a Go enum claim. Membership stays
  `HasLlamaProvider`; engine-unknown never erases membership.
- Source/kind/provenance + conflict ordering preserved: base contract ->
  sparse operator overrides (`override.*`, `operator assertion`) -> `Normalize`
  (explicit `false` suppresses dependents; budget `min>max`/default-out-of-range
  and effort default-not-in-values become `validation.*` conflicts, never request
  400s); known-empty enum (`Set:true, List:[]`) admits nothing and is NOT unknown;
  limits port exact chain only (no fallback/override application; cache stays
  route-only v2, no facts schema change).

## 5. Bounds, errors, bypass fidelity

- Budgets `int64`, `>=1` (thinking-enabled); overflow/non-integral/bool-as-int =
  400. Caps `min<=max`, default in range/values else startup `CheckRelations`.
- Malformed = 400 value-free pre-I/O both modes (`invalid_generation_parameter` /
  `invalid_request`): non-object `reasoning`/`thinking`, unknown nested keys,
  null/non-string nested members, `effort+thinking` conflict, budget+level conflict,
  empty-string effort. Malformed NATIVE body members fail the same closed shape
  check at the mapper boundary; translated source validation stays in decoders.
  Losses = 400 `translation_loss` strict pre-I/O, lossy carry + `X-Model-Router-Loss`.
  Unknown caps neutral; explicit `false`/known-enum mismatch diagnoses loss.
- Byte-fidelity boundary: untouched bodies byte-identical; mutated bodies change
  ONLY the proven members (`reasoning_effort` consumed; `chat_template_kwargs` /
  `thinking_budget_tokens` merged) as `json.RawMessage`/object members preserving
  exact sub-values and big integers (no float64 round-trip), model-alias rewrite
  unchanged. Auth/session/provider-identity/retry behavior stable. Never route
  native through translated decoders; never enforce a new capability refusal on
  native.
- `context_fallback` + non-empty `limit_overrides` + `bearer_session_compat=true`
  stay startup-rejected. No response IR/media/Muse/resources/YAML/tool changes.

## 6. Tests (each must fail if the rule breaks)

- Hermetic matrix: Chat/Responses ingress x native-llama/translated-llama/native-
  Strata/translated-Strata/ordinary-non-llama x `none/minimal/low/medium/high/
  xhigh/max/unknown/non-string/absent/null`: exact wire members (section 4.1),
  explicit-native-wins (`chat_template_kwargs` merge keeps custom keys;
  `setdefault` keeps explicit budget; non-dict kwargs untouched),
  consume-not-forward (`reasoning_effort` absent upstream), strict-400 vs
  lossy-carry, origin on every loss, literal preservation, no clamp.
- Mutation guards: delete the `setdefault` (explicit budget must win), delete the
  merge-win (explicit kwarg must survive), forward the consumed member, route native
  through translated decoders, trust `metadata.router`, infer Strata from enum,
  erase membership on unknown engine, skip duplicate/`Connection` session checks —
  all must fail. Native byte-identity (untouched incl bigint) + mutated-member
  preservation goldens.
- Standalone Python stdlib goldens where feasible: run HEAD `common.
  _apply_llama_thinking` + `router_metadata.local_engine/llama` cases
  (absent/null/non-object kwargs, unknown/`max`/non-string, strata-vs-llama engine
  strings) and assert Go parity byte-for-byte on the two members.
- Config/router/discovery/protocol/server/native/gated suites: overrides+`Normalize`
  conflicts, empty-vs-unknown enum, stale/retained/restored Obs ownership (nil =
  unknown, clone-on-boundary, same-pin publication, no listing/generation reads),
  `EffectiveDialect` override, session affinity single-identity, retry-hint
  preservation; `-race` publish + list-path-no-extra-GET preserved.
- Hardening (keep) vs parity (this vertical) vs deferred: value-free errors +
  bigint fidelity + validate-losers are hardening; wire matrix + configured claims +
  preflight deletion are parity; Gemini level-vs-budget exactness, budget
  min/max/default publication, fallback/override application, F6 admission are
  deferred with the existing rejections intact.

## 7. Conflicts / unresolved (do not invent)

- Strata upstream proof is a single pinned source string (PolyStrata 0.1.45
  `effort_kwargs`); no broader Strata budget/toggle semantics claimed.
- Translated llama `plan.body` reaches LiteLLM via `extra_body` merge in Python;
  Go must mirror the reviewed seam exactly, not invent adapter tables.
- ReverseResponses preflight deletion is REQUIRED in theMapper unit; leaving both
  the refusal and the mapper is a failure, not a migration.

## 8. Report

- Artifact: this file only. Base `a44f641`. First unit: shared typed llama/Strata
  mapper + native-Chat cutover + translated Chat/Responses cutover + configured
  claims + preflight/orphan-branch deletions, all same-wave with section-6 proofs.
- Limits: Gemini level-vs-budget exactness needs a trusted capability fact (approx
  stays); effort/toggle/budget stay unknown until mapper lands; bearer flag stays
  rejected until full F1-F8.
