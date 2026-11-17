# Go Tool Expansion Contract (M5, finite)

Base: `a83929e6ca2d4c82c7011f96258790c20a7981c2` (accepted 518 cases).
Status: architecture contract only. No M5 code, no prod claim, no live verification.

Sources (stable, HEAD): `model_router/tools.py` (579 lines),
`model_router/tool_namespaces.py`, `model_router/protocol.py`,
`model_router/app.py`, `docs/tool-translation.md`,
`docs/native-tools-triage.md`, `tests/test_tool_translation.py` (21 tests),
`tests/test_mixed_tools.py`, `tests/test_tool_namespaces.py`.
Go baseline: `go/internal/protocol/ir.go` (`Generation`/`ToolDef`/`ToolCall`/
`ToolResult`/`ToolChoice`), `chat_decode.go`, `responses_decode.go`,
`anthropic_decode.go`, `gemini_decode_tools.go`, `chat_encode.go`,
`responses_encode.go`, shared `Response`/`ResponseEvent` IR
(`response_ir_types.go`), per-target event encoders.

## 1. Scope: ordinary functions only today

Go decodes/encodes ordinary JSON-schema functions only:

- Chat: `type=="function"` else `invalid_generation_parameter`.
- Responses: `type==""|"function"` else refuse; `strict` dest policy only.
- Anthropic: absent/`type=="custom"` is a plain function; else refuse.
- Gemini: `functionDeclarations`/`functionCall`/`functionResponse` only;
  `partialArgs`/`willContinue`/scheduling/multimodal parts refuse or lose.
- Response IR `ToolCallItem.Arguments` is a compact JSON **object**
  (`CompactArgs`); `EmptyArgs()` marks Chat-absent explicitly. No string
  custom input, no grammar, no namespace, no hosted item exists in Go.

## 2. Target matrix (Python-reviewed, port as-is)

| Kind | Chat | Responses | Messages | Gemini |
| --- | --- | --- | --- | --- |
| JSON function | exact | exact | exact | exact |
| Chat `custom` freeform | — | exact (native `custom`) | approx (`content`-string fn) | approx |
| Responses `custom` | approx | — | approx | approx |
| Namespaces (`ns_<sha56>`) | flat/restore | native group | flat/restore | flat/restore |
| Anthropic plain/`custom` | exact (function) | exact | — | exact |
| Versioned typed client | unsupported¹ | unsupported¹ | same-proto exact | unsupported¹ |
| Hosted/vendor | unsupported² | same-proto exact | unsupported² | same-proto exact |
| Unknown type | refuse | refuse | refuse | refuse |

¹ `bash_*`, `text_editor_*`, `computer_*`, `memory_*` prefixes
(e.g. `bash_20250124` in tracked tests). Execution=`client`, outcome=
`unsupported` cross-protocol until a version-specific mapping is reviewed.
² Responses history set (tracked): `web_search_call`, `file_search_call`,
`code_interpreter_call`, `image_generation_call`, `computer_call[_output]`,
`local_shell_call[_output]`, `shell_call[_output]`, `apply_patch_call[_output]`,
`mcp_call`, `mcp_list_tools`, `mcp_approval_request/response`,
`tool_search_call`; choice types `file_search`, `web_search_preview`,
`computer[_use_preview]`, `mcp`, `code_interpreter`, `image_generation`,
`custom`, `apply_patch`, `shell`, `programmatic_tool_calling`; Chat `WEB`/
`MCP` mixed-test fixtures; Gemini `googleSearch`/`urlContext`/`fileSearch`/
`mcpServers`. Chat `web_search_options` mapping is unchanged and out of scope.

Six surfaces share one decision: definitions, `tool_choice`, history
(messages/`input`), results (`function_call_output`/`tool_result`/
`functionResponse`), returned calls, stream identity (reversible
`fc_`↔`ctc_` mapping, namespace alias restore, call/index lineage).
History referencing a removed tool refuses (`unsupported_tool_history`)
even in lossy mode. Orphaned custom history mints a minimal
`plan.custom[name]` entry with its own loss. Loss paths retain origins
(`tools[1]` vs `tools[0].tools[1]`). Grammar → description text is always
`approximated`, including lossless wire round-trips. `allowed_tools` has
no bridge: strict refuses, lossy drops.

## 3. Execution ownership (closed)

- Harness-owned (client): schema functions, freeform `custom`, versioned
  typed client tools. Caller or upstream executes; router never executes.
- Provider-hosted (upstream): search/file/code/MCP/grounding/computer-use
  services. Require native routes; router adds no hosted execution.
- Router-owned: transport deadlines, retries, resource cleanup, body-field
  bypass for reviewed native choices the Chat facade rejects. No tool
  execution, no shell/editor/computer execution, no MCP gateway execution.

Unknown/version/grammar loss policy: strict → HTTP 400 `translation_loss`
(or `invalid_generation_parameter` for unreviewed shapes) before upstream
I/O; lossy → `approximated`/`dropped` in `x-model-router-loss` plus
reconciled choice/history. `parallel_tool_calls` keeps existing per-dest
mappings; unmapped nested controls are diagnosed, never silently kept.

## 4. Design comparison (whole-shape)

**A. Shared ToolPlan (chosen).** One typed plan built at decode, threaded
through request encode, response decode/encode, and both stream paths.
Single `decide_tool` table, one custom codec (`{"content":str}`),
one namespace flattener, one buffered stream restorer with Python bounds
(1M chars/field, 8M/stream, 1024 calls).

**B. Per-pair bridge adapters (rejected).** Extend the current
`decodeXToolForDest` pattern to 12 pairs × custom/namespace/hosted
branches. Proven to diverge: Gemini-early-filter vs `_reconcile_tools`
already disagreed once. 12 copies of `ctc_`/`ns_` identity logic cannot
stay reversible; response/source re-encode would need a second invention
of the same mapping, including fabricated opaque signatures.

Cutover is A: smallest typed same-wave change. One `ToolPlan` type, one
decision table, codecs shared by all four dialects on both waves.

```go
// package protocol: semantic variants are closed; fields shown are sketches.
type ToolKind uint8 // Function, Custom, Namespace, Hosted, VersionedClient
type ToolExecution uint8 // Harness, Provider, Router
type ToolOutcome uint8 // Exact, Approximated, Unsupported, Unknown
type ToolIdentity struct { name string; namespace OptionalToolNamespace }
type ToolDefinition struct { /* private validated kind and typed payload */ }
type NamespaceDefinition struct { name string; children []ToolDefinition }
type ToolDecision struct {
    origin ToolOrigin; execution ToolExecution; outcome ToolOutcome
    reason ToolReason
}
type ToolBinding struct {
    source ToolIdentity; target ToolIdentity; codec ToolArgumentCodec
}
type ToolPlan struct {
    ingress, target Dialect
    decisions []ToolDecision
    bindings []ToolBinding // immutable; indexed lookup may be derived internally
}
func PlanTools(defs []ToolDefinition, choice ToolSelection, history []Message,
    ingress, target Dialect, lim Limits) (ToolPlan, []Loss, *RouterError)
```

Schemas remain bounded `json.RawMessage` only at named schema boundaries.
Custom input is a distinct string variant, never passed to `CompactArgs` as
if it were an object. The plan contains no adapter-body map or arbitrary
semantic payload. Namespace definitions and choices are typed, and bindings
carry explicit provenance; generated-name prefixes never establish ownership.


Caller (schematic, all four ingress decoders → one encode):

```go
gen, sourceLosses, rerr := DecodeChatRequest(raw, lim, dest)
plan, toolLosses, rerr := PlanTools(gen.Tools, gen.ToolChoice, gen.Messages, ingress, dest, lim)
losses, rerr := EnforcePolicy(append(sourceLosses, toolLosses...), lossy)
body, rerr := EncodeChatRequest(gen, reasoningPlan, upstreamModel, plan)
resp, rerr := DecodeUpstreamResponse(wire, sourceDialect)
restored, rerr := plan.RestoreResponse(resp)
out, rerr := EncodeTargetResponse(restored, targetDialect)
```

Stream: `plan.WrapStream(src) ResponseEventIter` buffers emulated
`function_call_arguments.delta/done` into `custom_tool_call_input.delta/done`
(Chat) or defers `functionCall` deltas into one `custom_tool_call` item
(Responses), preserving call IDs, item IDs, indexes, sequence numbers.
Terminal mismatch/oversize/unfinished → `upstream_response_invalid`
post-commit as terminal protocol error, never fabricated completion.

Modules: add `toolplan.go` (+ `toolplan_test.go`); extend `ir.go`
(closed tool-definition/input/selection variants); thread the immutable
request-scoped plan into request encoders and one response/event restoration
step. Source response decoders remain source-neutral; target encoders render
typed identities/input variants. Delete
per-dest tool validators (`decodeResponsesToolForDest`,
`decodeAnthropicToolForDest`, Chat `typ != "function"` branches,
Gemini ad-hoc refuses) once the table covers them; delete any pair-owned
JSON tool parsing left in compat wrappers.

First runtime unit (offline, fake upstreams): Chat `custom` grammar tool →
Responses native `custom` definition + matching `ctc_` returned call +
`custom_tool_call_input.delta/done` stream, asserting exact-vs-approx
losses. Independent fixtures (no shared mutable plan between cases),
mutations: drop grammar (still approx), rename choice to unknown (refuse),
truncate final SSE frame (terminal error, no completion), interleave a
second function call (identity/order preserved), oversize one argument
chunk (502, no partial emit).

## 5. Search: source-owned adapter, not a plugin framework

No generic plugin framework. Search is one source-owned normalized shape
with per-backend credential/trust limits:

- Explicit opt-in named backend binding in config (e.g.
  `search.backend="searxng:internal"`). Absent binding → hosted search
  tools stay `unsupported` exactly as today. Strict refuses substitution;
  lossy alone never enables it.
- First and only adapter: SearXNG. Filters are supported-or-rejected,
  never ignored. Bounded, request-local, same-pin/same-route continuation.
  Aggregate usage across all rounds; deadline/cancel/generation-slot
  enforced; stable call IDs with dedup, no replay; harness calls never
  consumed by the router. Mixed ownership (search + functions/custom) and
  private-state combinations (store/conversation/previous_response_id)
  refuse until reviewed. No invented citations: source-facing stream
  lifecycle (open/delta/close/terminal usage) must pass before any claim.
- Third-party search docs were not provided; defer SearXNG runtime work
  until primary docs verify. No browsing performed for this contract.

## 6. Decisions required vs reversible defaults

Required for live use: the operator enables a binding, supplies its backend
URL/credentials, and selects strict or lossy policy. Offline implementation
uses explicit fake-service configuration and needs no new approval. Versioned
mappings need executable source review, not an operator permission checkpoint.
Reversible defaults: function-only translation exactness;
custom emulation marked `approximated`; namespace alias format `ns_<sha56>`;
`ctc_` stream prefix; buffer bounds above; `store:false` stateless
translation; terminal-error (not fabricated-complete) on broken streams.
