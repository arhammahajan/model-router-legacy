# Go Response IR Contract Audit (independent review)

Status: review-only. No production code changed. No sibling worktree inspected.

Root review follow-up: D5 is now reproduced by
`TestChatZeroUsageDetailsAcrossTargets` and fixed in the Gemini destination;
all three targets accept known zero-valued accounting buckets while nonzero
unmapped audio still fails. The inventory below records the earlier baseline.
Other divergences remain design constraints or candidates, not proven bugs.

For migration acceptance, distinguish actual source usage updates from encoder
placeholders: multiple cumulative source updates may be valid, with final
authoritative accounting. Do not impose a universal single-update restriction.
Likewise, canonical accounting may normalize bucket meaning while retaining
presence and provenance; it need not retain each dialect's wire layout.
Cross-target outcomes may legitimately differ with target representability.
Reduced pair-owned validation/state is architectural evidence, but mechanically
lowering helper/guard counts is not a correctness criterion by itself.

## Foundation review: proposal `1f6f73a` rejected

This proposal is not integrated and has no runtime callers. Review found:

- `TranslateStream` always retains all text through `ResponseAssembler`,
  imposing a new 1 MB text-block cap even on incremental destinations.
- `CheckRepresentable` refuses scalar reasoning accounting for every target,
  including the existing Chat→Gemini mapping. A temporary executable review
  test reproduced this refusal.
- `WithCache(8, 8)` accepts prompt total 10. A second executable test proved
  the combined cache subset is not validated.
- SSE framing discards named events, preventing source event/type coherence
  checks, and treats Chat `[DONE]` as a universal terminal.
- The pipeline has no decoder terminal signal for prompt return without EOF,
  and its post-commit error handling differs between parser and encoder errors.

A new worktree revision is assigned. It must separate bounded lifecycle
validation from destination-owned reconstruction, preserve source framing,
support source-owned terminal recognition, and test existing accounting mappings.
The first runtime migration must remove replaced pair-owned semantics; a
strict-object/ID-helper cleanup alone does not address the architectural gap.

Revision `5a26496` improves retention and framing but remains unintegrated.
Review found a new global 64-character identity cap and a cache-creation
representability rule contradicting existing Anthropic→Gemini accounting.
The first runtime worktree will correct these boundaries and migrate complete
Chat responses to one source decoder plus three target encoders, deleting
replaced pair-owned JSON semantics. Separate worktrees review streaming error
classification/framing ownership and add independent cross-target contracts.
No runtime response path is declared migrated by the additive foundation alone.

Independent Chat-source migration contracts: `7e09ab8` adds 11 baseline cases
covering identical zero/audio/reasoning usage across three targets and long
opaque identities. Root added the missing Responses long-ID case after proving
its complete-response decoder incorrectly used function-name validation for
call IDs. Fix `8c9e2b8` uses bounded `validateCallID` for that JSON boundary;
tool-name validation and oversized-ID refusal remain intact. Existing pair-owned
stream identity checks still belong to the pending stream migration review.

Stream-foundation correction `788ecbc` adds typed semantic-versus-write encoder
errors, source-owned SSE/array framing, SHA-256 integrity summaries, and failure
state validation. Root review then reproduced two terminal-finalization bugs:
`Close()` could fail after completion was already encoded, and a failure event
could be both encoded and aborted. Follow-up `4969d30` validates source close
before encoding completion, rejects events after completion in the same frame,
and routes failure output exclusively through abort finalization. Protocol tests
and targeted race tests pass in that isolated worktree.

These stream commits are held for integration with the corrected shared types
from the Chat JSON migration worktree. No existing runtime stream caller uses
them yet. On integration, update the `FailureEvent` type documentation to reflect
that the pipeline finalizer, rather than `Encode`, owns its terminal output.
No router.toml / credentials / env / logs / Python Gemini touched.
Skills applied: `code-review-and-quality`, `api-and-interface-design`, `codebase-design`.
Design source read: `/home/arhammahajan/dev/model-router/docs/rewrite-system-design.md` (esp. sections 5, 6, 8, 11).
Codebase under review: worktree `go/internal/protocol`, `go/internal/server`, `go/conformance/cases` (210 cases, 77 response-named).

Verification performed: `/home/arhammahajan/sdk/go/bin/go test ./internal/protocol/ -count=1` → ok (from `go/`).
No live API calls. No observable-behavior bug proven by new execution beyond the divergences below; suite is green so the items below are contract risks, not failing tests.

## 1. Inventory (concise)

Request IR exists; response/event IR does not:

- `go/internal/protocol/ir.go:38-108` — typed request `Generation`, `Message{Texts,ToolCalls,Results}`, `ToolDef`, `ToolChoice`, `Limits`, `EnforcePolicy`. No response type, no event type.
- Pairwise complete-response decoders (each owns source validation + target framing):
  - Chat source: `chat_to_anthropic_response.go:32`, `chat_to_gemini_response.go:35`, `chat_to_responses_response.go:86`.
  - Gemini source: `gemini_to_chat_response.go:41`, `gemini_to_anthropic_response.go:84`, `gemini_to_responses_response.go:50`.
  - Anthropic source: `anthropic_to_chat.go:203`, `anthropic_to_gemini_json.go:58`, `anthropic_to_responses_response.go:29`.
  - Responses source: `responses_to_chat_response.go:32`, `responses_to_anthropic_json.go:55`, `responses_to_gemini_json.go:51`.
- Pairwise stream translators (each owns source event state + target event state + terminal reconstruction):
  - Chat source: `chat_to_anthropic_response.go:506`, `chat_to_responses_response.go:598`, `chat_to_gemini_stream*.go`.
  - Gemini source: `gemini_to_chat_stream*.go`, `gemini_to_anthropic_stream*.go`, `gemini_to_responses_stream*.go` (+ `_terminal.go`, `_json.go`, `_sse.go` variants).
  - Anthropic source: `anthropic_to_chat.go:474`, `anthropic_to_gemini_stream*.go`, `anthropic_to_responses_stream.go:91` + `anthropic_to_responses_terminal.go`.
  - Responses source: `chat_responses_stream.go:104` (Responses→Chat), `responses_to_anthropic_stream_*.go`, `responses_to_gemini_stream*.go`.
- Server wrappers select source+dest and call the pairwise function directly (no shared IR):
  `go/internal/server/anthropic_to_chat.go:84`, `chat_to_gemini.go:86`, `chat_to_responses.go:72`, `gemini_to_chat.go:84`, `gemini_to_anthropic.go:89`, `gemini_to_responses.go:84`, `responses_to_chat.go:77`, `responses_to_anthropic.go:74`, `responses_to_gemini.go:88`, `server.go:658,686`.
- Native bypass is separate and must stay so: `go/internal/server/native.go`, `native_anthropic.go:16`, `native_gemini.go:18,101,209-250`, `native_responses.go:16`, plus `native_count.go`.
- Design requirement: rewrite-system-design §6 typed semantic IR (not Chat JSON), §8 bounded incremental parser + semantic event decoder + ingress encoder, §5 native bypass without semantic normalization.

Conclusion: response paths are pairwise today. Any `response_ir.go` must replace — not wrap — the semantic state/validation listed in §2.

## 2. Semantic divergences that naive factoring would silently change

Each item: source fact → current target behavior → classification.

### D1. Usage presence: all-required vs late-authoritative correction

- Source fact: Chat non-stream usage requires all three of `prompt_tokens,completion_tokens,total_tokens` present and non-null (`chat_to_anthropic_response.go:363-366`, `chat_to_gemini_response.go:389-392`, `chat_to_responses_response.go:399-402`); Gemini requires all three of `promptTokenCount,candidatesTokenCount,totalTokenCount` (`gemini_to_chat_response.go:643-646`, `gemini_to_anthropic_response.go:574-577`, `gemini_to_responses_response.go:489-492`); Anthropic/Responses require `usage` object present (`anthropic_to_responses_response.go:75-79`, `responses_to_chat_response.go:162`, `responses_to_anthropic_json.go:171`).
- Target fact: Chat→Anthropic SSE emits `usage:{input_tokens:0,output_tokens:0}` placeholder at `message_start` because Chat prompt totals arrive only in the terminal chunk (`chat_to_anthropic_response.go:453-458`); authoritative totals arrive in `message_delta.usage` and must correct the placeholder exactly once (`chat_to_anthropic_response.go:672-688`, `anthropic_to_responses_stream.go:774-782` distinguishes first vs delta usage with `parseAnthropicUsage(...,true,false)` vs `(...,false,true)`).
- Risk: a shared IR that makes usage optional everywhere, or that treats the placeholder as final, changes stream accounting. Canonical IR MUST model `usage presence = absent | placeholder | authoritative-once`, and MUST enforce late-correction exactly-once per dialect.
- Classification: deliberate (documented placeholder + terminal correction). Unresolved for factoring: placeholder emission is target-framing, correction validation is source-validation; they must live in separate modules.

### D2. Usage arithmetic: identical totals, different cache buckets

- Source facts: all decoders require `total == prompt+completion` with overflow check (Chat→Anthropic `chat_to_anthropic_response.go:434-441`; Chat→Gemini `chat_to_gemini_response.go:463-468`; Gemini→Chat `gemini_to_chat_response.go:714-720`; Gemini→Anthropic `gemini_to_anthropic_response.go:637-643`; Chat→Responses comment `chat_to_responses_response.go:376-384`).
- Divergence: same `cached` input maps three ways: Anthropic excludes it (`input = prompt-cached`, `chat_to_anthropic_response.go:442`, `gemini_to_anthropic_response.go:644`); Responses keeps full prompt and details it (`chat_to_responses_response.go:376-381`, `gemini_to_responses_response.go:549-566`); Chat keeps verbatim prompt plus `prompt_tokens_details.cached_tokens` (`gemini_to_chat_response.go:711-721`); Gemini emits `cachedContentTokenCount` only when `>0` (`chat_to_gemini_response.go:478-480`).
- Classification: deliberate per-target contract. Factoring MUST NOT normalize to one bucket; IR must carry `(prompt, completion, cacheRead, cacheWrite?)` raw and let each target encoder apply its own subtraction/detail rule with the same subset check (`cache <= prompt`).

### D3. Cache creation/read split is target-dependent

- Source facts: Chat `prompt_tokens_details` may carry `cached_tokens, cache_write_tokens, text_tokens` (`chat_to_responses_response.go:417-448`); Anthropic `usage` carries `cache_read_input_tokens, cache_creation_input_tokens` via `parseAnthropicUsage`; Responses `usage.input_tokens_details` carries `cached_tokens, cache_write_tokens` (`responses_to_anthropic_usage_envelope.go:10-35`, `responses_to_chat_response.go:519-545`).
- Divergence: Chat→Anthropic accepts only `cached_tokens`, fails closed on nonzero `cache_write_tokens/text_tokens` (`chat_to_anthropic_response.go:381-404`); Chat→Responses accepts `cached_tokens + cache_write_tokens`, treats `text_tokens` as harmless-subsumed (`chat_to_responses_response.go:434-442`); Responses→Anthropic maps both cached and creation (`r2aParseUsage`); Responses→Chat maps both (`r2cParseUsage`).
- Classification: deliberate refusal in Chat→Anthropic, deliberate preservation elsewhere. IR MUST carry `cacheRead` and `cacheWrite` as separate optional fields (`cacheWrite` absent in Chat→Anthropic path is loss/refusal, not zero-fill).

### D4. Reasoning / thoughts / tool-use accounting is asymmetric (highest factoring risk)

- Source facts:
  - Chat→Gemini: `reasoning_tokens` maps to `thoughtsTokenCount` and is subtracted from candidates (`candidatesTokenCount = completion-thoughts`, `chat_to_gemini_response.go:450-477`); subset-checked `thoughts <= completion` (`:460`).
  - Chat→Anthropic: any nonzero `reasoning_tokens` (and audio/prediction) fails closed (`chat_to_anthropic_response.go:406-426`).
  - Chat→Responses: `reasoning_tokens` carried natively to `output_tokens_details.reasoning_tokens`, subset-checked (`chat_to_responses_response.go:450-491`); `text_tokens` harmless.
  - Gemini→*: nonzero `thoughtsTokenCount` or `toolUsePromptTokenCount` fails closed in all three Gemini decoders (`gemini_to_chat_response.go:677-686`, `gemini_to_anthropic_response.go:600-609`, `gemini_to_responses_response.go:515-525`); nonempty `*TokensDetails[]` fails closed (`:688-697` etc.).
  - Responses→Chat: `reasoning_tokens` maps to `completion_tokens_details.reasoning_tokens` (`responses_to_chat_response.go:560-604`); other nonzero output details fail closed.
- Risk: naive IR with a single `reasoning` int would either silently drop Chat reasoning on the Anthropic path (behavior change: 502 → success) or silently invent Gemini thoughts on the Chat→Gemini path. IR MUST carry `reasoningTokens?`, `thoughtsTokens?`, `toolUsePromptTokens?` as distinct optional provenance-tagged fields; each target encoder decides carry vs refuse. Zero-vs-absent-vs-null must be preserved (decoders already skip `isNull` before `responseInt`).
- Classification: deliberate refusals today; asymmetry is the contract. Do not unify.

### D5. Chat detail strictness differs by target (likely bug, must be decided before IR)

- Source fact: same Chat `prompt_tokens_details` / `completion_tokens_details` object is validated three ways:
  - Chat→Anthropic: nonzero-only refusal (`chat_to_anthropic_response.go:401-402,423-424`) — `text_tokens:0` passes.
  - Chat→Responses: `text_tokens` explicitly harmless, nonzero-only refusal otherwise (`chat_to_responses_response.go:439-446,470-476`).
  - Chat→Gemini: unconditional refusal for any present non-cached/non-reasoning key (`chat_to_gemini_response.go:426-430,450-454`) — even `text_tokens:0` or `cache_write_tokens:0` fails.
- Classification: unresolved — either Chat→Gemini is intentionally stricter (then IR must preserve the distinction as target-framing policy) or it is a bug (then fixing it is a behavior change requiring a recorded intentional-change note per rewrite-system-design §11). Acceptance MUST state which before IR lands. Recommended: treat as bug-candidate; add mutation trace `text_tokens:0` × all three Chat targets and require identical-accept or documented-divergence.

### D6. Finish / stop mapping is not 1:1; filter and tool-call finishes diverge

- Source facts:
  - Chat `content_filter → Anthropic refusal` (`chat_to_anthropic_response.go:178-179`), `length → max_tokens` (`:174`); unknown/deprecated `function_call` fails closed (`:170-183`).
  - Gemini `SAFETY/RECITATION/BLOCKLIST/PROHIBITED_CONTENT/SPII/IMAGE_* → Chat content_filter` (`gemini_to_chat_response.go:230-233`), `MAX_TOKENS → length` (`:228-229`); anything else fails closed (`:236`); empty finish means not-stopped (`:140`). Gemini→Anthropic maps same safety family to `refusal` (`gemini_to_anthropic_response.go:264-265`) and never fabricates completion on refusal (`:209` emits empty text block).
  - Chat→Responses maps to `(completed | incomplete/content_filter | incomplete/length)` via `responsesTerminalStatus` (`chat_to_responses_response.go:234-247`); Gemini→Responses via `g2rFinishReason` (`gemini_to_responses_response.go:204`); Anthropic→Responses via `a2rResponsesStatus` (`anthropic_to_responses_response.go:179-196`, `end_turn/tool_use → completed`).
  - Tool-call finish requires calls present (`anthropic_to_responses_response.go:108`; `chat_to_responses_response.go:176`).
- Classification: deliberate per-target refusal semantics. IR MUST model `Finish{kind: stop|length|contentFilter|refusal|toolCalls|incomplete(reason)}` plus raw source string for provenance; target encoders map, never the validator. Streaming MUST NOT emit synthetic success on filter/refusal.

### D7. Refusal content handling diverges

- Source facts: Chat→Anthropic folds non-empty `message.refusal` into text (`chat_to_anthropic_response.go:231-237`) but fails closed on streamed `delta.refusal` (`:744-750`); Chat→Responses emits a distinct `refusal` output item (`chat_to_responses_response.go:203-204`); Gemini safety never becomes ordinary stop (`gemini_to_chat_response.go:10-11`, `gemini_to_anthropic_response.go:11-13`).
- Classification: deliberate (streaming refusal has no Anthropic incremental form today). IR MUST distinguish `text` vs `refusal` blocks; Chat→Anthropic streaming refusal-unrepresentable must remain a post-commit failure, not a silent text fold.

### D8. Malformed tool arguments: exact bytes vs compacted validation

- Source facts: all paths use `compactObject`/`compactChatArgs`/`c2gemCompactArgs`/`g2cCompactArgsObject` with `MaxArgsChars` bounds (`ir.go:112-124`); Responses→Chat terminal requires done-args to match accumulated deltas exactly (`chat_responses_stream.go:922-932,1142-...`); duplicate tool IDs fail (`anthropic_to_responses_stream.go` tracks IDs; `anthropic_gemini_response_test.go:234` duplicate-id 502).
- Risk: normalizing args through `map[string]any` or re-serialization would change whitespace/key-order and break the exact-match rule. IR MUST carry `rawExactArgs: json.RawMessage` (compact-validated, bounded) plus validated-ness flag; encoders MUST NOT re-parse-and-reserialize through a generic map.
- Classification: deliberate exactness. Also `opaque IDs`: upstream `call_id`/`tool_use id`/`functionCall.id` is restored verbatim as the cross-dialect identity (`anthropic_to_responses_response.go:136-137` uses upstream `c.ID` as `call_id` with fresh `fc_` wrapper; `anthropic_responses_stream_test.go:222-223` asserts `tool_use.id == call_id`); generated wrapper IDs (`msg_`, `fc_`, `resp_`, `msg`) are target-side only (`newResponsesID`, `newAnthropicID`, `newAnthropicMessageID`).

### D9. Ordered blocks: preserved in some decoders, rejected/split in others

- Source facts: Gemini→Anthropic preserves upstream part order via `g2aOrderedBlock` + `g2aBuildContent` (`gemini_to_anthropic_response.go:272-405`); Gemini→Responses same via `g2rOrderedBlock` + `g2rBuildOutput` (`gemini_to_responses_response.go:227-352`); Anthropic→Responses preserves block order (`anthropic_to_responses_response.go:224-228`); Chat→* concatenates text and appends calls (order-normalizing, not order-preserving).
- Classification: deliberate per-pair capability today. Canonical response IR MUST be an ordered block list (text/refusal/tool-call/tool-result/reasoning-placeholder), not `(Texts[], ToolCalls[])`. Note this is the response-side fix for the known request-side limitation (§7).

### D10. Source validation vs late-unsupported vs malformed

- Source facts: unknown non-null envelope members fail closed pre-commit (`g2cValidateResponseEnvelope`, `g2aValidateResponseEnvelope`, `r2cValidateResponseEnvelope`, strictObject allowlists); `late_unsupported` conformance cases assert post-commit 502/no-synthetic-success for all pairs (`anthropic_to_gemini_late_unsupported`, `anthropic_to_responses_late_unsupported`, `chat_to_gemini_late_unsupported`, `chat_to_responses_late_unsupported`, `gemini_to_anthropic_late_unsupported`, `gemini_to_chat_late_unsupported`, `gemini_to_responses_late_unsupported`, `responses_to_anthropic_late_unsupported`, `responses_to_chat_late_unsupported`, `responses_to_gemini_late_unsupported` under `go/conformance/cases/`); truncation cases assert hold-200 + single native error frame, no terminal, no `[DONE]` (`*_sse_truncated.json`, e.g. `gemini_to_chat_sse_truncated` comment; `responses_to_gemini_sse_truncated` comment).
- Classification: deliberate. IR contract MUST keep source-validator (pre-commit strictness, unknown-field policy) separate from target-encoder (post-commit failure without synthetic terminal), with immediate backpressure and `Limits` bounds (`MaxArgsChars, MaxStreamArgsChars, MaxToolCalls, MaxStreamBlocks, MaxFrameBytes`, `ir.go:110-136`).

### D11. Source provenance and source-private state

- Source facts: Gemini `thought/thoughtSignature/inlineData/fileData/executableCode/functionResponse/server-tools/grounding/citation/logprobs` fail closed (`gemini_to_chat_response.go:330-408`, `gemini_to_anthropic_response.go:346ff`); Anthropic `thinking/redacted/server-tools/citations` fail closed (`anthropic_to_responses_response.go:226-307`, `anthropic_to_responses_stream.go:456-533`); Chat `audio/function_call/annotations` fail closed (`chat_to_anthropic_response.go:195-212`); Responses reasoning echo/defaults fail closed unless native bucket (`anthropic_responses_response_test.go:242`, `responses_reasoning_echo_test.go`).
- Classification: deliberate refusals. IR MUST carry `provenance: sourceDialect` + `privateState: opaque|absent` (never decoded into semantics); encoders MUST NOT forward private state cross-dialect. No `map[string]any` escape hatch; bounded `json.RawMessage` only at a named opaque boundary per §6, and it does not authorize cross-dialect forwarding.

## 3. Canonical IR acceptance shape (minimum)

Complete responses and incremental events, one model (not Chat JSON):

- `Response{ provenance, id?, createdAt?, status/finish, blocks: Block[], usage?: Usage, rawEnvelopeID? }` where `Block = Text{text} | Refusal{text} | ToolCall{id,name,rawExactArgs} | ToolResult{callID,content,isError} | ReasoningPlaceholder{provenance,refusalReason}` (no speculative future reasoning execution).
- `Usage{ prompt, completion, cacheRead?, cacheWrite?, reasoningTokens?, thoughtsTokens?, toolUsePromptTokens?, totalMustEqualPromptPlusCompletion }` with optional-presence preserved (absent ≠ 0) and late-authoritative-correction flag for streams.
- `Event = Start | BlockStart(index,kind) | Delta(index,bytes) | BlockEnd | Usage(authoritative,once) | Complete(status,terminalOutput) | Failure(code,valueFreeMessage)` with explicit valid sequences per source dialect; terminal reconstruction for Responses under existing caps (bounded tool-arg accumulation, no whole-generation buffering beyond `Limits`).
- Separate `SourceValidator` (per dialect: allowlist, null-skipping, int-parsing via `responseInt`, overflow/totals checks, unrepresentable-vs-malformed distinction) from `TargetEncoder` (per dialect: framing, placeholder/correction, ID generation, refusal mapping). Shared code is only the block/usage types + bounds + error envelope — never a shared parser or shared serializer.
- Preserved invariants: raw exact args, opaque upstream call IDs, generated wrapper IDs target-side only, ordered blocks, filter/refusal never downgraded to stop, malformed tools fail closed, unknown non-null fails closed, stream backpressure immediate, disconnect/deadline cancels upstream with no replay (rewrite-system-design §8).

Negative constraints (hard fail):

- No Chat JSON as universal intermediate; no `map[string]any` semantic model; no swallowing unknowns (admitted fields must be represented, diagnosed, or rejected per §6).
- Wrappers may select `(sourceValidator, targetEncoder)` but MUST NOT embed old pairwise parsers; migration DELETES the corresponding `Translate*JSONTo*` + `*SSETranslator` pair when its route migrates (§5).
- Native bypass unchanged (`native*.go`); no semantic normalization on native paths.

## 4. What existing external tests do and do not prove

Do prove (rely on them as regression gates):

- 210 conformance cases pin wire behavior per pair: text/SSE/tools, `late_unsupported` post-commit failure (10 cases), `sse_truncated` no-synthetic-terminal, `malformed`, `unknown_response`/`unknown_fields`, `totals_overflow`, `cache_usage` round-trips, credential isolation, header isolation, gzip/large-int, redirect/refused, retry-after, plus 22 new session-slice cases (pre-integration).
- Unit tests pin totals exactness, cache subset checks, duplicate-ID refusal, envelope allowlists, terminal-state machines, done-args exact match (e.g. `anthropic_responses_response_test.go:79,132-159`, `anthropic_gemini_response_test.go:96-114,170-235`, `chat_responses_response_test.go:128`, `responses_ingress_*_test.go`).

Do NOT prove (gaps the IR proposal must close with new tests, not claims):

- Cross-target consistency for identical source feature (e.g. same Chat usage with `text_tokens:0` across Anthropic/Gemini/Responses targets — D5 has no cross-product case).
- Late-correction exactly-once under interleaved text+tool fragments (placeholder → authoritative totals with `input = prompt-cached` re-verified at terminal).
- Ordered-block fidelity when tool calls interleave text differently per source (Gemini order-preserving vs Chat order-normalizing).
- Mutation guards: inverting one `unrepresentable` to accept, swapping `cached` add/subtract, widening an allowlist, or permitting `thoughtsTokenCount:1` must turn a green suite red — currently many such mutations stay green because no cross-product trace covers them.

Smallest new coverage (independent of the architect's implementation):

1. Semantic traces (tiny, no network): table of `(sourceBytes, sourceDialect) → IR blocks/usage/provenance` asserting D2/D3/D4/D8/D9/D11, including null-vs-absent-vs-zero usage members and duplicate-ID rejection.
2. Cross-product tests: same source feature × all valid targets (D5 `text_tokens:0`, D4 `reasoning_tokens:1`, D6 filter family, D7 refusal streaming) asserting accept/refuse per target, not just per pair.
3. Stream lifecycle traces: `start/blockstart/delta/end/usage/complete/failure` sequences including placeholder→correction, duplicate-finish, content-after-finish, missing-usage, late-unsupported-after-commit, truncation-mid-tool-args; assert no synthetic terminal and bounded state (`MaxStreamBlocks/MaxArgsChars`).
4. Mutation guards: for each `unrepresentable` site and each totals/subset check, a one-line-invert test that must fail (document the command, e.g. `go test ./internal/protocol -run 'TestResponseIR<Feature>'`).

## 5. Known request-IR limitation (out of scope)

`ir.go:67-73` splits assistant content into `Texts` + `ToolCalls` and tool results into `Results`. Mixed/interleaved order is rejected at request decode (`anthropic_decode.go:656-783`, `gemini_decode.go:22-27,478-540`) rather than preserved. This audit does NOT propose expanding request scope; the response/event IR MUST be ordered (`§2/D9`) even though the request IR is not. Do not let response-IR work re-litigate request ordering.

## 6. Verifiable migration partition and order

1. Land `Response` + `Event` + `Usage` + `Limits` types with no behavior change (no callers).
2. Land per-source validators (4: chat, anthropic, gemini, responses) mapping wire → IR, each DELETEs its source-side validation from all pairwise decoders when wired; prove by decreasing pair-owned `strictObject` allowlists and `parse*Usage` call sites, not by file counts.
3. Land per-target encoders (4: chat, anthropic, gemini, responses) mapping IR → wire/SSE, each DELETEs its target-side framing/terminal logic from all pairwise translators when wired.
4. Migrate one source row at a time (e.g. Gemini source → all targets), then one target column at a time; each step deletes the obsolete `Translate*` + `*Translator` pair and moves its cases to IR traces + cross-product tests. Wrappers select `(validator, encoder)` only.
5. Health proof per step: `grep -c strictObject|parse*Usage|unrepresentable` inside `*_response.go`/`*_stream*.go` strictly decreases; no new `map[string]any` semantic surface; `go test ./internal/protocol` + conformance subset green; native tests untouched.

Acceptance for the architect's `response_ir.go`/`types`/`tests`/design: must satisfy §2 per-divergence representability, §3 shape + negatives, §4 new traces, §5 scope fence, and §6 delete-on-migrate with pair-owned-state metrics.
