# Go llama/Strata request mapper contract

Status: accepted runtime unit. All 452 external cases, 78 runner units, full
eleven-package race suite and vet pass. Independent review found no reachable
bugs; its five-package regression suite passes under race against root fixes.
Root source review supersedes
contradictions in the initial proposal. Ordinary bidirectional named effort is
accepted: 432 external cases, 78 runner units, full eleven-package race suite,
and independent review. This contract bounds the next implementation unit.

Source: stable `git show HEAD:model_router/{common,app,reasoning,adapters,
protocol,constants,discovery}.py` and `HEAD:router_metadata/__init__.py`.
Never working Python files or live config/environment/credentials/cache/logs.
Related contracts: `go-request-reasoning-contract.md`,
`go-llama-capability-contract.md`, `go-bearer-session-compat-contract.md`.

## 1. Source facts and scope

`common._apply_llama_thinking` is called only by native Chat `_passthrough`
when `provider.llama_cpp` is true. The caller first pops `reasoning_effort`.
Translated requests instead use `reasoning.plan_reasoning` and its body fields;
`adapters._translation_call_kwargs` merges those into the actual outbound body.
Go must render the concrete fields directly, without LiteLLM or an extra_body
semantic intermediary.

The exact budget map is minimal=1024, low=2048, medium=8192, high=16384,
xhigh=32768. Native unknown/max/non-string/null values are consumed without
adding controls. Native does not apply capability-policy gates or translated
source validation. `none` sets a default `enable_thinking=false` inside
`chat_template_kwargs`. An absent OR null kwargs value becomes an object;
an existing object wins key-by-key, including an explicit true or null value;
an existing non-object/non-null value remains untouched. A mapped budget uses
setdefault: any existing thinking_budget_tokens member wins, including null.

`discovery` calls `local_engine` on the SERVER props before model-property
mode filtering. A string build_info's first whitespace-separated token,
lowercased, identifies strata or polystrata as Strata; everything else,
including absent/blank/malformed props, defaults to llama.cpp on that live
successful probe. Python sets provider.llama_cpp = engine != strata.
This server identity is independent of per-model capability evidence.

Strata native Chat does NOT consume effort or apply llama budgets. Its native
reasoning_effort member passes through. For translated Requests, named effort
is rendered as reasoning_effort through the ordinary shared planner, with
capability checks. Source-pinned Strata values are none/low/medium/high.
No additional Strata budget conversion is inferred.

First runtime unit: native Chat generated-provider compatibility plus Responses
named effort to generated Chat providers, and matching configured capability
claims. Chat ingress to a generated Chat provider is native, NOT an additional
translated path. Other ingress controls (thinking objects, Anthropic scope,
Gemini controls), summaries and private output reasoning remain unmigrated.
Bearer compatibility, context_fallback, nonempty limit_overrides, media/tools,
YAML, Muse and Gemini resources remain outside scope and rejected as before.

## 2. Trusted server runtime and ownership

Add a closed LocalRuntime kind: Unobserved | LlamaCpp | Strata. Membership is
separate: Snapshot.HasLlamaProvider already identifies generated providers.
Do not mutate Provider.Dialect, credentials, endpoint, or trust row metadata,
metadata.router, override enum values, names, or prefixes as engine evidence.

The discovery boundary derives runtime from raw server props on each successful
probe, before single/legacy/router/swap per-model property gating. Router/swap
still ignore global modality/template/limit evidence and perform no fan-out;
they may use global build_info ONLY as server engine identity, matching source.
A successful probe with unavailable optional props gets LlamaCpp by the source
fallback. A cache-only server is Unobserved: no live probe has established it.

Carry runtime on each LlamaServerSnapshot (including successful empty servers),
not solely LlamaEntry.Obs. Publish it atomically with routes/status/wall times;
copy it across worker retention and snapshot construction. A failed refresh
retains the old runtime; first failure does not invent it. Validate the closed
kind at publication. Expose a same-pin snapshot selector for request preparation.
No network/FS/read-path locks, global mutable engine map, or hidden request state.

Cache remains route-only v2. Restore explicitly resets runtime to Unobserved,
ignoring programmatic supplied live runtime just as it drops live Obs. Export
may copy runtime in memory but file encoding must omit it. No new engine field,
cache identity input, or disk inference. This is an intentional conservative
Go cache delta: Python restores engine from cached metadata; Go does not persist
that metadata. A restored unknown server keeps the existing native passthrough
and translated reasoning refusal until a successful probe. It publishes no
mapper claims. Membership remains true; unknown never becomes non-local.

## 3. One mapper, distinct native and translated policies

A pure typed literal mapper owns the budget table exactly once. Its result is
Absent | DisableThinking | Budget(positive int64). It knows no JSON paths,
capabilities, HTTP, errors, loss headers, or raw body maps. Unknown names return
Absent with a classification the translated planner can diagnose.

The native applier and translated planner share that literal mapper; they must
NOT share translated validation/policy enforcement. Native extracts only the
raw effort member for a confirmed generated LlamaCpp server. If absent, it
returns the original bytes. If present, it consumes it even when null, empty,
non-string, max or unknown. String recognized controls use the default/merge
rules in section 1. Native Strata, Unobserved and ordinary providers are left
untouched. Do not run native through Generation decoders or capability refusal.

Translated Responses keeps its closed source decoder, malformed-before-loss
validation and source origin reasoning.effort. Generalize the existing single
named-effort planner into one typed plan supporting ordinary named effort and
local native controls, rather than adding pair-owned gates. Preserve branch
order from reasoning.py: reasoning.supported=false first (none removes exactly),
then none's toggle gate; ordinary/Strata none also checks effort/enum, while
LlamaCpp none maps directly after the toggle gate. Named effort checks effort
support and known enum before selecting the runtime mapping. Known-empty is not
unknown. Unknown facts stay neutral; literal names are never renamed/clamped.

For LlamaCpp, a recognized budget level is exact; a name not in the table is a
dropped loss. For Strata, reuse ordinary named-effort behavior and emit the
unchanged literal. Unobserved generated providers retain the current hard
refusal before I/O in both modes; do not silently treat them as ordinary Chat.
Strict rejects diagnosed losses before I/O; lossy drops/reports. Exact mappings
emit no loss. All diagnostics use static source paths and exclude values.

The typed target plan carries ordinary effort, off, budget, or absence. Chat
encoder alone renders reasoning_effort, chat_template_kwargs and
thinking_budget_tokens. Responses encoder only admits its named-effort/absence
variants; impossible target combinations fail as internal misuse. Migrate all
callers and delete superseded planner/target APIs in the same wave. No generic
path setter, map of RawMessage patches, or serialized Chat intermediate.

Delete the unconditional reverse generated-provider refusal when the working
known-runtime mapper replaces it; retain a narrow Unobserved refusal. Remove
the old blanket llama-loss branch. Preserve native header/session/auth, count,
response codecs, retry and commit behavior. Plans and bodies are request-local
and stable across retries.

## 4. Concrete wire matrix

| Path | Input | Result |
|---|---|---|
| Native Chat, confirmed LlamaCpp | none, absent/null kwargs | consume effort; kwargs={enable_thinking:false} |
| Same | none, object kwargs | consume; preserve every explicit key/value; add false only if key absent |
| Same | none, non-object/non-null kwargs | consume; leave kwargs unchanged |
| Same | mapped level | consume; default thinking_budget_tokens only if member absent |
| Same | max/unknown/non-string/null/empty | consume; no added control, no loss/error |
| Native Chat, Strata/Unobserved/ordinary | any | existing raw passthrough, no mapper mutation |
| Responses -> LlamaCpp Chat | valid mapped level | capability gates, exact budget member, no effort member |
| Same | none | capability gates, exact kwargs false, no effort member |
| Same | max/unknown/outside known enum | dropped loss, strict refusal or lossy no control |
| Responses -> Strata Chat | admitted literal | capability gates, exact reasoning_effort, no llama budget |
| Responses -> Unobserved local | any supplied effort | retained pre-I/O hard refusal both modes |
| Native Responses | any | existing raw passthrough |
| Other controls/destinations/private output | any | existing loss/refusal behavior |

Translated source still does not admit arbitrary native body extensions.
There is no unresolved extra_body override seam in this unit: its source decoder
has no admitted thinking_budget_tokens/chat_template_kwargs payload to merge.
Do not broaden that boundary to imitate arbitrary LiteLLM argument merging.

## 5. Truthful configured facts

Build a private base from observed evidence, then apply the runtime mapper facts
only for live-known or stale-retained runtimes. Apply canonical operator
overrides and Normalize afterward, through the same pinned selector used by
listing and request planning. Raw metadata.router stays overwritten.

For LlamaCpp: reasoning.effort.supported=true, values=[none,minimal,low,medium,
high,xhigh], native_parameter={protocol:openai-chat,path:reasoning_effort};
source paths router.llama_thinking_map.supported/.values/.native_parameter,
kind configured. Source verification is exactly
"router request mapping, not an upstream report".

For Strata: the same effort fields with values=[none,low,medium,high],
source strata.compat.supported/.values/.native_parameter, kind inferred;
toggle.supported=true and native_parameter={protocol:openai-chat,
path:reasoning_effort,values:{off:none}}, both source strata.compat.none.
Source verification is exactly "PolyStrata 0.1.45 serve/frontend.py effort_kwargs;
identified by /props.build_info" (one line on the wire).

These facts do not set reasoning.supported=true or assert that the model thinks.
They do not invent budget support/bounds/defaults, effort default, or llama
native toggle facts. Existing observed reports retain their original time;
mapper sources carry verification, not fabricated retrieval times. A false
observed effort report may be superseded by the configured mapper fact as in
Python; operator false/empty remains authoritative via overrides+Normalize.
Conflict evidence and special limits remain unchanged. Static shadows and losing
rows get no local mapper base. Restored unknown rows get no mapper facts.

## 6. Verification and acceptance

- Execute stable-source native goldens via AST extraction/stdlib only: null kwargs
  equals absent, explicit true/null wins, non-object stays, null budget wins
  setdefault, max/unknown/non-string consumed. No working Python imports.
- Native tests prove ordinary/Strata/Unobserved untouched bytes, LlamaCpp consumed
  effort and exact bigints/raw subvalues on mutation; absent effort unchanged;
  both strict/lossy native avoid new validation/gates. Alias rewrite stays correct.
- Translated same-source cases prove known engine mappings, none branch ordering,
  false/empty/unknown gates, strict zero-I/O and lossy drop/header, source origins,
  summary/other-dest/private-output refusal, ordinary forward/reverse regressions.
- Probe router/swap Strata build_info vs ignored model flags; empty server dynamic
  routes use the retained server runtime; malformed build defaults LlamaCpp only
  after live success. Stale retains, cache restores Unobserved, failed publication
  rolls back both runtime and staged layers. Same-pin concurrent requests/listing.
- Listing proves configured/inferred source strings, no unsupported extra claims,
  override conflicts/false suppression, restored/shadow/alias ownership, no I/O.
- Mutations must catch null handling, explicit-field precedence, effort consumption,
  swapped runtime, global model-property leakage, removed capability gate,
  unknown-cache inference, and an orphan reverse refusal. Run full Go/race,
  existing external suite plus independent new fixtures, runner/vet/gofmt.
- No full M4/parity/production claim. The route-only cache delta is explicit;
  no new Strata semantics beyond the pinned upstream identification evidence.
  Bearer flag remains rejected until the complete F1-F8 compatibility path lands.
