# Go Gemini Stream IR Contract

Status: implemented source decoder and runtime cutover; final independent
architecture audit pending. The original design below records the source
contract. Runtime acceptance and subsequent refinements are tracked in
go-response-ir-migration.md.

## 1. Accepted source contracts (proof-backed)

Official Gemini REST reference (`GenerateContentResponse`, fetched 2026):
`modelVersion` / `responseId` are `Output only` with no always-present
guarantee (optional, may first appear after initial text).
`Candidate.finishReason` is `Optional`: empty means not stopped.
`FunctionCall.id` is `Optional`; `args` is `Optional`; `name` is required.
`totalTokenCount` = prompt + tool-use prompt + thoughts + candidates.
Unmapped finish reasons exist (`MALFORMED_FUNCTION_CALL`,
`UNEXPECTED_TOOL_CALL`, `CONTINUATION`, `MALFORMED_RESPONSE`, `ESCALATION`,
...): all fail closed, never become a `Finish`.

Proven against existing translators (throwaway probes, since removed):
early text with `responseId`/`modelVersion` absent streams immediately;
terminal-chunk `responseId`/`modelVersion` accepted (`TestProbeGeminiLateIDs`
passed). JSON-array source completes only at the bare `]` close; EOF before
`]` fails with `Upstream stream ended without completion` and never succeeds
(`TestProbeGeminiArrayNeedsClose` passed). Legacy state machines prove the
rest: `responseId` stability across chunks or conflict
(`gemini_to_chat_stream.go:217-222`); terminal chunk must carry its own
`usageMetadata`, borrowing earlier counts is refused (`:357-359`); targets
stamp the public model, never the upstream string (`gemini_chat_stream_test.go:94`
expects `modelVersion == public-model`).

## 2. Event IR additions (smallest coherent set)

No metadata bags, no duplicated policy, no redesign. Additive fields only;
`""` origin reads as provider (every current emitter never mints, so this
documents construction-site fact, never prefix inference):

- `ResponseStart` gains `IDOrigin IdentityOrigin` and
  `ModelOrigin IdentityOrigin`. Gemini decoder sets them explicitly on every
  start: provider iff the value was observed on the wire, router iff minted
  (`geminiCompatResponseID`) / absent (`Model == ""`).
- `BlockOpen` gains `CallOrigin IdentityOrigin` (`""` = provider; router =
  minted compat call id). Only the Gemini decoder ever sets router.
- New `ProviderIdentityEvent{ ID ResponseID }`: the late-arriving provider
  `responseId`. Implicit origin provider (the decoder observed it on the
  wire); a value equal to the minted start ID flips origin provider without
  changing the string, so provider-supplied `gemini-compat-...` strings stay
  truthful and are never added to the minted set.
- Late `modelVersion` reuses the pending model-report event owned by the
  separate Responses-minimal-starts actor (name/API pending; required
  semantics in §4). No second model event is added here.
- `LifecycleResult` gains `IDOrigin`, `ModelOrigin`,
  `RouterMintedCalls map[CallID]struct{}` mirroring `Response`.

Lifecycle rules: router-origin start ID / router call origin permitted only
when `source == DialectGemini`; provider origin requires the value was
observed. `ProviderIdentityEvent` is at-most-once, pre-terminal only,
requires started. Decoder-side stability (mirroring legacy + Chat
`observeEnvelope`): once provider ID/model is reported, a differing later
wire value is a 502 conflict, never a second event. `Result()` exposes the
final ID, both origins, and the minted call set; it still requires every
block closed, exactly one terminal usage, one completion.

Target handling: the four reusable encoders gain a case for the two late
events and record them for terminal provenance only. Committed frames are
never rewritten; downstream identity stays target-stable per generation
(Chat/Anthropic/Responses mint their own IDs today; the Gemini target's
mid-stream `responseId` echo keeps the start value, and only terminal
assembly via `EncodeGeminiResponse` — which already omits router-origin IDs
(`response_encode_gemini.go:66-81`) — sees the final values).

## 3. Source decoder API and framing freeze

```go
type GeminiStreamDecoder struct { /* upstream source state only; no writes, no reader, no goroutines */ }
func NewGeminiStreamDecoder(lim Limits) *GeminiStreamDecoder
func (d *GeminiStreamDecoder) DecodeFrame(frame Frame) ([]ResponseEvent, *RouterError)
func (d *GeminiStreamDecoder) Close() ([]ResponseEvent, *RouterError)
```

Used as `TranslateStream(frames, dec, enc, w, flush, lim, DialectGemini)`
with `NewSSEFrameReader` (SSE `?alt=sse`) or `NewJSONArrayFrameReader`
(default array). Decoder behavior:

- `ResponseStart` emits on the first content-bearing or terminal-signalling
  chunk so text streams immediately: provider `responseId`/`modelVersion`
  when present, else minted `geminiCompatResponseID` (router) / `""`
  (router). Later arrivals become `ProviderIdentityEvent` / model-report.
- Per chunk, after neutral envelope validation (`geminiResponseObject`
  with the complete-row allowlist — never the Chat-worded
  `g2cValidateResponseEnvelope`): text runs emit `BlockOpen`(`t<n>`) +
  `TextFragment` immediately (empty text emits nothing, creates no block; a
  tool call ends the run, so `text-call-text` stays three ordered items);
  each `functionCall` validates via `geminiParseFunctionCall` (name grammar,
  opaque bounded id, `g2cCompactArgsObject` args, `partialArgs` /
  `willContinue=true` / `thoughtSignature` refused) and emits
  `BlockOpen`(`c<n>`, `CallOrigin` set) + `ArgsFragment` immediately
  (missing args emit exact `{}` counted in both bounds). Absent id mints
  `gemini-compat-call-<n>` skipping every seen id; a later supplied id
  colliding with a minted one conflicts. Duplicate supplied ids conflict.
- `thought=true`, `thoughtSignature`, media, `executableCode`,
  `functionResponse`, server tools, nonempty `*TokensDetails`, nonzero
  `thoughts/toolUsePrompt` all fail closed. `role`, when present, must be
  `model` (complete-row tightening carried over; legacy streams accepted the
  `assistant` alias — deliberate, §5 case 11). Finish maps via closed
  `geminiDecodeFinish`; blocked `promptFeedback` reuses
  `geminiDecodePromptBlocked` with the legacy contradiction rules.
- Usage: every present `usageMetadata` validates via `geminiParseUsage`
  (exact totals, cache subset, overflow). Reported counts at generation start
  become `ResponseStart.InitialUsage`; later intermediate chunks emit no usage
  event. The terminal chunk's own usage becomes the single terminal `UsageEvent`.
- SSE framing: the finish chunk emits `BlockClose*` + `UsageEvent` +
  `CompletionEvent` and returns promptly; `Close()` validates state and
  reads nothing — no EOF read after the valid finish chunk.
- JSON-array framing: the finish element arms the pending terminal and
  emits deltas only; `BlockClose*` + `UsageEvent` + `CompletionEvent` emit
  only on the separate bare `Frame{Closed:true}`. Post-finish elements are
  `content-after-finish` 502s. EOF before close and trailing commas are
  framing errors that can never succeed.
- Retention: slot identity table (bounded by `MaxToolCalls` ×
  `MaxArgsChars`, already counted by the lifecycle identity budget) plus
  bounded finish/usage scalars. No text/args retention, no whole-generation
  buffering. Bounds are the inherited `Limits` (`MaxArgsChars`,
  `MaxStreamArgsChars`, `MaxStreamBlocks`, `MaxToolCalls`); identity bytes
  are budgeted as in the Chat decoder.

Ordering: intra-chunk part order and inter-chunk arrival order are source
fact and canonical (text runs coalesce exactly like the complete row).
Target representation, never source rewrite: Chat single-message collapse
(`text-after-tool` refuses per the unified `CheckRepresentable` gate —
deliberate change vs the legacy concatenator, §5 case 10); Gemini-target
logical `SourceIndex` sort (no-op: Gemini source emits no indices, arrival
order preserved); Responses per-block items (1:1, order-preserving).

## 4. Pending model-report dependency (other actor)

The Gemini decoder reports late `modelVersion` through that event, subject
to: decoder-emitted only, at-most-once per generation, pre-terminal only,
nonempty value, decoder-side stability (differing later `modelVersion`
conflicts). Encoders treat it as §2 (record for terminal provenance, never
rewrite committed frames). Exact type/event name is owned by that actor;
this contract consumes it but does not define it.

## 5. Ownership and deletion list for the later runtime cutover

New files only: `response_gemini_stream_decode.go` (+ usage split if it
passes 700 lines) and its `response_gemini_stream_*_test.go` traces.
On cutover, one step replaces all three Gemini-source stream translators
(all target event encoders already exist), deleting the pair-owned semantic
state (never wrapping it, never reintroducing Chat/Responses JSON
intermediates or `map[string]any` semantics):

- Delete: `gemini_to_chat_stream{,_sse,_json}.go` (`g2cStreamState`,
  translators, `g2cFinishReason`, `g2cParseUsage`,
  `g2cValidateResponseEnvelope`); `gemini_to_anthropic_stream{,_json,_sse,_terminal}.go`
  and `gemini_to_responses_stream{,_json,_parts,_sse}.go` in full
  (state machines, translators, per-target usage/finish/mint copies).
- Reuse once, keep: `geminiNormalizeCandidates`, `geminiResponseObject`,
  `geminiAcceptEmptyRatings`, `geminiDecodePromptBlocked`,
  `geminiDecodeFinish` (+ `g2cIsFilterFinish`), `geminiParseUsage`,
  `geminiParseFunctionCall`, `g2cCompactArgsObject`, `validateCallID` /
  `validateToolName`, `CompactArgs`, `geminiCompatResponseID` /
  `geminiCompatCallPrefix`, `DefaultLimits` bounds.
- Wrappers keep names only as thin decode+encode compatibility shims with
  no parsing or policy, matching the complete-row pattern.

## 6. Proof-backed compatibility cases

1. Absent early `responseId`/`modelVersion` + text streams immediately;
   start carries minted ID / `""` model with router origins (probe §1).
2. Terminal-chunk IDs upgrade via late events; later differing values
   conflict (legacy `:217-222` + Chat `observeEnvelope` precedent).
3. Provider-supplied `gemini-compat-call-3` keeps provider origin, echoes
   verbatim, steers minting, never enters the minted set (complete-row
   `response_gemini_runtime_test.go:213` precedent, carried to streams).
4. SSE stops at the finish chunk without EOF reads; array defers success
   to `Frame{Closed:true}` (probes §1 + framing contract).
5. Terminal chunk without its own `usageMetadata` fails; intermediate
   usage never substitutes (legacy `:357-359`).
6. Nonzero thoughts/tool-use, nonempty `*TokensDetails`, inexact totals
   refuse (`geminiParseUsage` reuse).
7. Safety family → `ContentFilter`, never stop; filter+calls and
   blocked+calls contradict; unknown finishes (incl.
   `MALFORMED_FUNCTION_CALL`) decode-fail (`geminiDecodeFinish` reuse).
8. Args exact (`g2cCompactArgsObject`, bigint-preserving); missing → `{}`.
9. `role: assistant` rejected (deliberate tightening from the complete
   row, §3).
10. `text-call-text` → Chat target refuses at terminal (unified policy,
    deliberate vs legacy concatenation); ordered elsewhere.
11. No invented provider strings: absent model stays `""`, minted IDs stay
    router-origin and omitted downstream (`EncodeGeminiResponse` guard).

## 7. Unresolved facts with reversible defaults

- U1: Intermediate `usageMetadata` shape. Official docs describe running
  counts without guaranteeing full triples per chunk; legacy code required
  all three whenever present. Implemented: validate via `geminiParseUsage`,
  preserve reported start counts as `InitialUsage`, and discard later running
  updates. Terminal-owned accounting remains required independently.
- U2: Pending model-report exact API. Default: consume it per §4; if its
  final shape cannot carry Gemini semantics, add a symmetric
  decoder-local event with identical lifecycle rules and converge on
  rename. Reversible by construction.
- U3: Mid-stream `responseId` change legitimacy. Docs call it a
  per-response identifier and legacy conflicts on change. Default:
  conflict (matches complete-row single generation). Reversible if
  multi-response streams are ever observed.
