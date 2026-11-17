# Go Response IR Migration

Status: foundation only. This revision lands the corrected semantic
types, lifecycle validator, framing, and pipeline plus contract tests.
It changes NO runtime behavior: no server, config, transport,
request-IR, codec, or conformance file is edited, and no caller
migrates yet. Architecture is corrected in the foundation; runtime
claims wait for real caller migration (see Unit 1).

Dependency: proposal `1f6f73a` was read as a git artifact only
(`git show 1f6f73a`) and NOT integrated. Every finding below cites
the exact proposal lines and the existing pair code that
contradicts them.

## 1. Module map (all new files, each <700 lines)

| File | Owns | Must never own |
| --- | --- | --- |
| `go/internal/protocol/response_ir_types.go` | Dialect tags, identity syntax, Text/Refusal/ToolCall items, exact args, closed Finish (stop/length/content-filter/refusal/tool-calls), sealed events, Response + NewResponse | Byte parsing, framing, destination policy |
| `go/internal/protocol/response_ir_usage.go` | Pointer-presence usage buckets + provenance/scope, terminal validation, (source,dest) representability | Wire parsing, unknown-field policy |
| `go/internal/protocol/response_ir_lifecycle.go` | Order/kind/closure/count validation with NO content retention (counts + hashes only); opt-in target-owned TerminalBuffer | Argument JSON validity (source decoder + TerminalBuffer re-check), text content |
| `go/internal/protocol/response_ir_framing.go` | SSE byte splitting into typed Frame{event, data}, MaxFrameBytes bound | Payload meaning, [DONE] handling, event-required policy |
| `go/internal/protocol/response_ir_pipeline.go` | Single read→decode→validate→encode→flush loop, source-terminal stop, one fail() with at-most-once Abort | Retention (encoder-owned), replay (forbidden) |

Tests mirror the files 1:1 (`response_ir_*_test.go`).

## 2. Ownership split

- Source codecs own byte validation: envelopes, unknown-field
  allowlists, per-source emptiness rules, argument JSON validity,
  event/type coherence (Anthropic envelope-type equality,
  Responses event/body coherence, Chat `[DONE]`, Gemini data-only).
- The common lifecycle owns structural validation only: start once,
  unique blocks/IDs in arrival order, kind-correct deltas, closed
  before terminal, exactly one terminal usage + one completion,
  count bounds. It invents no dense indices (sources map sparse or
  string ids to ItemIDs), rejects no empty delta the source allows,
  and imposes no usage-once rule (multiple cumulative updates valid).
- Target encoders own framing state, commitment, ID minting, and any
  terminal-envelope reconstruction via their own TerminalBuffer.
- Native same-dialect forwarding stays a byte bypass and never
  enters this IR.

## 3. Mapping and normalization assumptions (explicit)

- Canonical order is an ordered item list; sources map native
  indices/ids to ItemIDs (documented per source at migration).
- Canonical Prompt is the INCLUSIVE total each wire contract
  reports (Chat prompt_tokens includes cached; Anthropic prompt is
  input+creation+read per `anthropic_to_chat.go` prompt(); Responses
  input_tokens verbatim; Gemini promptTokenCount verbatim).
- Canonical Reasoning/Thoughts/ToolUsePrompt are scalar numbers
  only; reasoning output/state (thinking text, signatures, echo)
  fails at source decode and never enters the IR.
- Cache shares are overlapping subsets: each <= prompt, combined
  may exceed, combined overflow fails.
- Zero buckets are representable everywhere; only nonzero
  unmapped buckets refuse, per the (source,dest) matrix in
  `response_ir_usage_test.go`.
- Finish preserves five kinds; unknown stops fail at source decode,
  never become a Finish.

## 4. Bound provenance (no new caps)

| Bound | Value | Provenance |
| --- | --- | --- |
| Per-args-field | `MaxArgsChars` 1MB | Existing one-call cap, all pairs |
| Retained text+args aggregate | `MaxStreamArgsChars` 8MB | Existing shared aggregate (e.g. `chat_to_responses_response.go:944`) |
| Frame | `MaxFrameBytes` 8MB | Existing SSE/element cap |
| Distinct blocks | `MaxStreamBlocks` 1024 | Existing |
| Tool calls | `MaxToolCalls` 1024 | Existing |
| Per-text-block cap | NONE | Rejected: no existing translator has one; the rejected proposal's per-block `MaxArgsChars` text cap was new |

The lifecycle retains nothing; the TerminalBuffer applies exactly the
rows above and is instantiated only by targets needing a terminal
envelope (Responses). Incremental encoders pass nothing.

## 5. What the rejected proposal got wrong (with proof)

1. `response_ir.go:625-659,753-773` retained full text per block
   (`strings.Builder`) and capped each text block at MaxArgsChars
   1MB — a new cap no translator has (`chat_to_responses_response.go:944`
   caps retained text only by the 8MB aggregate) — and forced every
   stream through whole-generation retention. Fixed: validator
   counts + hashes only; retention is opt-in target-owned.
2. `CheckRepresentable` (`response_ir.go:913-940`) refused ALL
   nonzero reasoning at ALL targets, contradicting
   `chat_to_gemini_response.go:452` (reasoning→thoughts),
   `chat_to_responses_response.go:468` (reasoning carried),
   `responses_to_chat_response.go:584` and
   `responses_to_gemini_json.go:518` (Responses reasoning carried),
   and refused cache-creation in Chat, contradicting
   `anthropic_to_chat.go` prompt summation. Fixed: (source,dest,
   bucket) matrix with cross-product tests.
3. `nextSSEPayload` (`response_ir.go:1174-1184`) dropped the
   `event:` field and treated `[DONE]` as a universal terminal,
   contradicting `anthropic_to_responses_stream.go:285`
   (event/body coherence), `chat_responses_stream.go:228-232`
   (Responses `[DONE]` is truncation), and
   `gemini_to_chat_stream_sse.go` (`[DONE]` is truncation).
   Fixed: typed Frame preserves event; `[DONE]` passes through.
4. `TranslateStream` (`response_ir.go:1050-1098`) looped on framing
   `done` with no source-terminal signal (completions followed by
   reads hang) and returned frame/decode errors with no post-commit
   Abort while other paths abort. Fixed: stop at lifecycle
   terminal; single fail() for all non-encode errors; encode errors
   never Abort.
5. String-alias IDs plus public structs made invalid states
   constructible with no honest boundary, and the outcome
   coarsened filter/refusal/tool-calls. Fixed: modest boundary
   (constructors + NewResponse/lifecycle rejection, documented
   honesty note), pointer-presence buckets (no bool+int pairs),
   five preserved finish kinds.
6. Unifying the three strict-object validators by "strictest
   behavior" changes error text per destination (each names its
   own representation) and is not behavior-preserving; no
   validator is unified here.

## 6. First runtime unit (next, not this revision)

Migrate ONE complete source row through validated Response to all
three target encoders, deleting the replaced pair semantic logic
(never wrapping pair parsers, Chat JSON, or maps):

- Recommended row: Chat source → Anthropic, Gemini, Responses
  complete encoders (largest proven surface incl. the zero-bucket
  regression `response_usage_cross_target_test.go`).
- Explicit callers to change: the three server wrappers
  (`chat_to_anthropic`, `chat_to_gemini`, `chat_to_responses`
  complete paths in `go/internal/server/`) select
  (Chat source validator, target encoder) instead of
  `TranslateChatJSONTo*`.
- Explicit deletions: the source-validation halves of
  `chat_to_anthropic_response.go`, `chat_to_gemini_response.go`,
  `chat_to_responses_response.go` complete decoders move into one
  Chat source validator; target framing halves stay in the new
  encoders. Health proof: pair-owned `strictObject`/`responseInt`
  call sites for Chat shrink; no new `map[string]any` semantic
  surface; `go test ./internal/protocol` + conformance green.
- Streaming migrates only after the framing/types proof in this
  revision is accepted; JSON-array framing stays Gemini-owned
  until its row migrates.

Parallel semantic implementations are forbidden: each migration step deletes
the replaced pair-owned logic. Existing function names may remain as thin
decode+encode compatibility wrappers with no parsing or semantic policy.

## 7. Unit 1 landed: Chat complete-response row

`DecodeChatResponse` (`response_chat_decode.go`) validates the Chat
source once; `EncodeAnthropicResponse` / `EncodeResponsesResponse` /
`EncodeGeminiResponse` render without reparsing Chat bytes, each
calling `CheckRepresentable` first. Server callers needed no change:
the `TranslateChatJSONTo*` names remain as 4-line compatibility
wrappers (decode+encode, no pair semantics) while tests use them.

Deleted pair-owned JSON logic: the three `Translate*` bodies, the
three message decoders (`decodeChatResponseMessage`,
`decodeChatResponseMessageForResponses`, `c2gemResponseParts`), and
the three usage parses (now thin target renderers over the shared
`parseChatUsageBuckets`, still serving the untouched stream
translators). Net: ~1100 lines removed from the three pair files;
five new files, each under 700 lines.

Preserved intentional divergences (proven against the old pair code,
pinned by `response_chat_ir_test.go` cross-product tests): Gemini
`MALFORMED_FUNCTION_CALL` vs Anthropic/Responses refusal (carried as
`Response.MalformedTools`); Anthropic refusal-fold vs Responses
refusal item vs Gemini refusal refusal; tool_calls-without-calls
refusal only in Responses; grammar-invalid names passing Gemini but
refusing elsewhere; Anthropic `input = prompt - cached` subtraction;
Gemini reasoning-as-thoughts and Responses reasoning details; text_tokens harmless only in
Responses; Anthropic creation summing into the Gemini prompt.

Two deliberate tightenings vs the old row (no test or case covers
them): opaque response/call IDs bounded by `lim.MaxArgsChars` and
whitespace-only rejected uniformly; the aggregate
`MaxStreamArgsChars` tool-args cap now enforced at decode for all
three targets (previously Gemini-only). Streams are untouched and
migrate separately.

## Complete-source migration status

Chat, Anthropic, Gemini, and Responses complete-response rows are now wired
through their shared source decoders and target encoders. Units 1–5 below record
the deletions, preserved semantics, and reviewed behavior changes. Gemini metadata
has explicit provider/router provenance; a compatibility prefix alone never
claims provider ownership. All runtime stream paths remain pending migration.

## 8. Unit 2 landed: shared source-neutral target encoders (this revision)

`EncodeAnthropicResponse` / `EncodeResponsesResponse` /
`EncodeGeminiResponse` are now source-neutral (`response_encode_*`),
plus new shared `EncodeChatResponse` (`response_encode_chat.go`). No
fresh per-source encoding copies: every source row will call the same
four functions. No old pair translator is called inside encoders, no
source bytes are reparsed, no `map[string]any` semantic IR exists.
Native bypass is unchanged. `TranslateChatJSONTo*` remain 4-line
compat wrappers; server/config/transport/request codecs/legacy other-
source parsers/conformance/README/tasks/framing/pipeline untouched.
Functions stay `Encode*Response(Response, publicModel)`; no new limit
parameter was needed (encoders take no `lim`).

Ordering: Anthropic/Responses/Gemini preserve canonical order
one-to-one (Anthropic per-block text/tool_use, Responses per-block
message/function_call, Gemini ordered parts). Chat keeps the proven
collapse (one message + tool_calls) and explicitly refuses
text-after-tool interleaving and refusal+tools (`response.items order`,
`refusal with function calls`) instead of silently reordering like the
legacy concatenators (`r2cDecodeOutput`, `g2cDecodeContent`). The Chat-
source fold is preserved (refusal wins into one text block); non-Chat
sources emit ordered blocks. Provenance gates are explicit (`resp.Source`
branches), not per-pair parse copies.

Usage (explicit canonical buckets, grounded in old parsers/encoders):
Prompt is the inclusive total every wire reports; Completion/Total exact
with overflow checks. Anthropic/Responses creation+read are disjoint
portions (`anthropic_to_chat.go prompt()`, `a2gemUsageFromScalars`,
`r2aParseUsage` rejects `cacheWrite > input-cacheRead`): `WithCache`
and `ValidateAuthoritative` enforce combined `<= Prompt` for those two
sources only; Chat/Gemini shares stay individual-bounds + overflow
only. Anthropic target subtracts BOTH shares and emits creation where
representable (`Responses`/`Anthropic` sources). Gemini `thoughtsTokenCount`
renders `Reasoning + Thoughts` with subset/overflow checks (no silent
drop of gate-allowed `Thoughts`). Reasoning (scalar accounting) stays
distinct from reasoning output/state (fails at source decode).

Identity integration: lifecycle + `TerminalBuffer` use the same opaque
policy as the types (`validOpaqueID` + `lim.MaxArgsChars` per ID, names
nonempty/bounded, grammar target-side) instead of the merged 64-char
`validIdentity` predicate. Retained identity/name bytes are budgeted
cumulatively under `MaxStreamArgsChars`, separate from content bytes
(lifecycle counts/hashes only, buffer target-owned). Long colon/space IDs
accepted where proven; oversize/cumulative rejected. Provenance and
terminal checks unchanged.

Contracts: `FailureEvent` now documents that the pipeline centralizes
`Abort` and never passes failure to `Encode` (no pipeline code change).
Dead `NativePassthroughNote()` removed. Identity comments name the
tool-name-only grammar explicitly.

Behavior-tightening bugfixes in this unit (distinguished from the pure
refactor in these notes): Chat text-after-tool and
refusal+tools refusal (legacy silently reordered/concatenated);
Anthropic combined cache + creation emission; Gemini Thoughts rendering;
universal `MalformedTools`/tool-name/finish gates (previously Chat-
scoped).

Proof: `response_encode_targets_test.go` (direct IR cross-product for
all 4 sources x 4 targets: order, buckets, finish, call IDs),
`response_ir_usage_provenance_test.go` (Anthropic/Responses 8+8/10
refused, Chat overlapping allowed), `response_ir_lifecycle_identity_test.go`
(opaque/oversize/budget/provenance). Existing Chat row, zero/cache/
reasoning/refusal/long-ID/bigint tests all green; full
`build/vet/gofmt/go test ./... -race` + 222 external + 78 runner green.

At this checkpoint, the remaining three complete-response source rows could
use these encoders. Unit 3 below records the subsequent Anthropic cutover;
Gemini, Responses, and runtime streams remain pending.

## 9. Unit 3 landed: Anthropic complete-response row (this revision)

All three Anthropic-upstream complete JSON paths now select
(`DecodeAnthropicResponse`, target encoder) with no per-pair reparsing:
`TranslateAnthropicJSON` → `EncodeChatResponse`,
`TranslateAnthropicJSONToGemini` → `EncodeGeminiResponse`,
`TranslateAnthropicJSONToResponses` → `EncodeResponsesResponse`.
The three names remain as thin compatibility wrappers (decode+encode,
no semantic policy); server callers needed no change.

Deleted pair-owned JSON logic (stream/shared helpers kept): the three
`Translate*` bodies, `a2gemResponseParts` + `a2gemUsage` (JSON-only),
`a2rDecodeContent` + `a2rItem`/`a2rToolCall` (JSON-only). Kept in place
for streaming: `a2gemFinishReason`, `a2gemToolName`, `a2gemCounters`/
`a2gemReadCounters`/`a2gemRejectBilling`/`a2gemUsageFromScalars`,
`a2rResponsesStatus`, `a2rRenderUsage`, `parseAnthropicUsage`/
`anthropicUsage`, `strictObject`, `compactObject`, `chatFinishReason`,
`responseInt`/`responseString`/`isNull`, `c2gemStrictObject`/
`responsesStrictObject` (other files, untouched).

Deliberate strictness (new refusal vs old silent default): complete
`tool_use.input` missing/null now 502 (old Chat/Responses defaulted
`{}`; Gemini already refused). Per-kind closed blocks (old Chat
envelope allowed cross-kind members). Aggregate `MaxStreamArgsChars`
now enforced at decode (previously Gemini-only). Empty text spans
retained as IR items per target emission policy.

Preserved (proven by `response_anthropic_cutover_test.go` wrapper
cross-product + `response_anthropic_ir_test.go` source proof):
inclusive prompt (input+creation+read once), Chat full prompt, Gemini
cached=read-only, Responses cache details, canonical ordered blocks,
`stop_sequence`→Responses refuse (618f95f) with Chat/Gemini stop,
refusal→Chat content_filter / Responses incomplete+content_filter /
Gemini refuse, call-less `tool_use`→Responses refuse, opaque call IDs
(bounded, never 64-char name grammar), exact 9007199254740993,
value-free errors (ee3c76d), public-model stamping (Gemini preserves
upstream id as responseId; Chat/Responses mint).

Review resolution: `f38e97c` updates the obsolete null-input positive to
expect 502 and adds an explicit empty-object positive. The generic gate retains
Anthropic-source name validation for Gemini, preserving the old rejection;
Chat-source Gemini name handling remains unchanged. Both original red cases
now pass. Mutation proofs cover the required input and stop-sequence gates.

Accepted integrated proof: build/vet/formatting clean; the full six-package
race suite and all 222 external conformance cases pass. The unchanged runner
has 78 unit tests. Chat and Anthropic complete-response rows are migrated;
Gemini, Responses, and all runtime streams remain pending.

## 10. Unit 4 landed: Gemini complete-response runtime cutover

`DecodeGeminiResponse` is now the runtime source for all three Gemini
upstream complete paths (`chat_to_gemini`, `anthropic_to_gemini`,
`responses_to_gemini` via `TranslateGeminiJSONToChat/Anthropic/
Responses`). The three wrappers are thin decode+encode with no pair
parsing or semantic policy. Deleted complete-only JSON logic:
`g2c/g2a/g2rDecodeContent`, `g2c/g2a/g2rBlockedResponse`,
`g2c/g2a/g2rToolCall`, `g2a/g2rOrderedBlock`, `g2aBuildContent`,
`g2rBuildOutput`. Kept stream-shared helpers once:
`g2c/g2a/g2rFinishReason`, `g2cIsFilterFinish`, `g2cCompactArgsObject`,
`checkGeminiPartPayloads`/`parseGeminiFunctionCall`,
`g2c/g2aPromptBlocked`, `g2a/g2rCheckRole`, usage/envelope/ratings
(streams still use them; streams are not cut over).

Identity provenance (exact choice): explicit `IdentityOrigin`
(`provider`/`router`) on `Response.IDOrigin`/`ModelOrigin` plus
`Response.RouterMintedCalls` for router-minted functionCall ids.
Canonical internal ID may be router-scoped (`gemini-compat-response`)
but origin is never inferred from the prefix: a provider-supplied
`gemini-compat-...` string keeps a provider origin and echoes, while a
minted one is omitted by `EncodeGeminiResponse`. Absent `modelVersion`
leaves `Model=""` with a router origin (no fake `gemini-unknown`);
`NewResponse` allows empty only for Gemini, still rejects empty for
other sources and always rejects empty IDs. Call IDs are preserved
verbatim (tool-result correlation); the minted set proves router
ownership without rewriting provider IDs.

Proof: `response_gemini_runtime_test.go` (same upstream x3:
ordered/bigint/cache, blocked, absent-id honesty, supplied-prefix
distinction, text-after-tool Chat 502 vs ordered elsewhere,
value-free malformed/bounds), updated `response_gemini_ir_test.go`
(unified divergence, origin assertions) and `chat_gemini_response_test.go`
(unified `gemini-compat-call-` prefix). Full `build/vet/gofmt/go test
./... -race` + 222 external + 78 runner green. Streams remain legacy.
Only the Gemini COMPLETE row is runtime-migrated.

## 11. Unit 5 landed: Responses complete-response row cutover (this revision)

All three Responses UPSTREAM complete-JSON paths now select
(`DecodeResponsesResponse`, target encoder):
`TranslateResponsesJSONToChat` -> `EncodeChatResponse`,
`TranslateResponsesJSONToAnthropic` -> `EncodeAnthropicResponse`,
`TranslateResponsesJSONToGemini` -> `EncodeGeminiResponse`. The
`Translate*` names remain as thin compatibility wrappers (decode+encode,
no pair semantics) while the server call sites are unchanged. No old
translator is called inside any parser/encoder, no Chat JSON
intermediate and no `map[string]any` semantic IR exist on this row.

Deleted pair-owned complete-only logic (~1300 lines): `r2cDecodeOutput`
+ `r2cToolCall`, `r2aDecodeOutput` + `r2aTextBlock` + `r2aToolCall`
(entire `responses_to_anthropic_output.go` file), `r2gDecodeOutput` +
`r2gToolCall`, and the duplicate `r2cResponseInt` (call sites migrate
to the canonical `responseInt`). Kept ONCE with streaming-row ownership
notes because streams still call them: `validateResponsesReasoningEcho`,
`r2cValidateCreatedAt`, `r2aStrictObject`, `newAnthropicID`,
`r2cParseUsage` (chat terminal), `r2aParseUsage` + `r2aValidateResponseEnvelope`
(Anthropic terminal/state), `r2gParseUsage` + `r2gValidateResponseEnvelope`
(Gemini terminal/envelope). No stream file was edited; the envelope/usage
validators remain pair-specific for streams until the streaming row
migrates separately. Streams stay pairwise; only the complete row is
claimed here.

`response_responses_decode.go` (709 lines) is split without behavior
change: usage validation moves to `response_responses_decode_usage.go`.
One decoder refinement inside the split: usage sub-objects accept
unknown null members as newer defaults via `responsesUsageObject`
(matching the pre-cutover `r2c`/`r2a` contract, the decoder's own
documented policy, and `TestR2AUsageExactness`; only legacy `r2g`
rejected them). Output-level and `incomplete_details` objects keep the
strict shared validator (all three legacy rows rejected unknowns
there), as does the Chat source row.

Deliberate cutover behavior changes (old fixtures corrected with
justification, reported here for root review):
- Anthropic `incomplete` + `content_filter` now renders the `refusal`
  terminal instead of 502 (unified policy: Chat row already maps
  content_filter to Anthropic refusal; the shared encoder maps the
  canonical ContentFilter finish to refusal).
- Anthropic zero-item/empty-part output now renders `end_turn` with one
  empty text block instead of 502 (unified policy: Chat and Gemini rows
  already rendered stop there; the staged decoder deliberately allows
  zero-item output as Stop).
`TestR2ATerminalMapping` pins both with provenance comments; a missing
or null `output` array still fails at source decode.

Proof: `response_responses_row_test.go` (same source x three wrappers:
full order/id/bigint/usage coherence, refusal, incomplete terminals,
reasoning/cache/malformed/order gates, envelope and failure hygiene
with value-free diagnostics) plus the decoder-level usage-null pin in
`response_responses_ir_test.go`. Existing Chat/Anthropic/Gemini row,
zero/cache/reasoning/refusal/long-ID/bigint tests all green; full
`build/vet/gofmt/go test ./... -race` + 222 external + 78 runner green.
Streams baseline unchanged (same stream cases green).

## Combined acceptance checkpoint

The integrated four-source complete-response migration passes build, vet,
formatting, the full six-package race suite, all 222 external conformance cases,
and 78 runner unit tests. Independent review probes are integrated; the Chat
unknown-finish diagnostic leak is fixed and unused complete-only types removed.
Streaming source-decoder and framing work is isolated and has no runtime
callers yet.

## Streaming source review checkpoint

The initial Chat source stream artifact (`242b873`) was held outside main.
Root probes reproduce two failures: unknown finish values appear in error
messages, and empty-object tool fallback succeeds under a one-byte aggregate
argument bound. The correction must emit and count canonical `{}` once.

Before runtime cutover, the source must also carry malformed-tool classification
and logical tool indices as typed facts. Global source refusal would erase
Gemini's reviewed malformed-call terminal; hiding indices in opaque item IDs
would make target encoders parse identity strings. The correction is now integrated as recorded below; no runtime stream caller
is migrated or accepted yet.

## Independent complete-response review acceptance

Independent review (`e7788c8`, integrated as `9063e19`) exercises ordered blocks,
opaque identities, exact numbers, cache/reasoning accounting, destination gates,
empty versus missing output, unknown-field policy, identity provenance, and caps.
Its source-deletion audit confirms thin complete-response wrappers and retained
helpers used by streams. The two deliberate Responses-to-Anthropic changes are
accepted: valid filtered incompletes render refusal; valid empty completions
render empty end_turn. Unknown reasons and missing/null output still fail.

Root follow-up `6598e75` fixes the remaining complete Chat unknown-finish error
leak with a regression that failed before the fix and passes through all three
target wrappers afterwards. It also deletes two unused Gemini complete-only
types. These are complete-response changes only; staged stream corrections
remain a separate gate before runtime streaming migration.

## Shared JSON-array framing accepted

`f858e1b` integrates immediate object delivery from `876c0ec`. An object frame
returns before its separator arrives. The next framing call validates the
separator or emits an explicit bare `Frame{Closed:true}` for `]`; only that
closure can permit successful source completion. EOF before closure and trailing
commas fail. SSE framing is unchanged.

Root follow-up `10bf426` updates the old pipeline probe to this contract and
shares its test helpers with the new delivery regressions. Tests prove gated
and stalled delivery, exact frame bounds, valid closure without EOF reads, and
truncated arrays without success (one abort after commitment). Build/vet/format
and the full six-package race suite pass. The framing remains unwired to runtime
streams; Chat source corrections and cross-target stream contracts are pending.

## Shared Chat event source accepted (unwired)

`96e6ea1` integrates the additive source artifact; `612e2b4` integrates reviewed
corrections from `8a75a19`. The source emits canonical `{}` argument bytes once
under both argument bounds, static unknown-finish diagnostics, and typed
`MalformedToolEvent` facts for destination policy. Logical tool indices travel
explicitly on tool block openings rather than requiring item-ID parsing.

Root `f379207` expresses optional indices with pointer presence, snapshots
indices at lifecycle boundaries, returns fresh summary indices, and refuses
argument fragments after malformed classification. Regressions cover the
classification finality and alias isolation. Build/vet/formatting and the full
six-package race suite pass. The codec has no runtime callers yet.

The next runtime units select this source decoder, shared framing and pipeline,
and reusable Anthropic/Responses target event encoders. Their replaced pair-owned
Chat parsing must be deleted during cutover. The Gemini target follows with its
reviewed native malformed-call terminal. Independent cross-target stream wire
contracts are delegated separately. No runtime stream migration is claimed here.

## Independent Chat-source stream wire contracts

`da7e781` integrates twelve fixtures from `3d2e116`. Usage, tool, and reasoning
scripts are byte-identical across their three target clients. Assertions cover
cache subtraction/detailing, scalar reasoning mapping/refusal, fragmented exact
bigints, empty tool objects, malformed-call native outcomes, and opaque call IDs.
Root verified the script identity and ran all twelve against a fresh binary:
eleven pass; `response_ir_chat_stream_opaque_anthropic` remains intentionally red
because the legacy stream translator applies tool-name grammar to an opaque ID.
The 78 runner units pass. The contract agent's full run is 233/234, with all
222 prior fixtures green. No assertion was relaxed to make the migration pass.

Reusable Anthropic, Responses, and Gemini event-encoder cutovers are delegated
in separate worktrees. They must use the shared Chat source/pipeline and delete
the old source-validation state. The opaque-ID contract is an acceptance gate
for the Anthropic cutover, not a new source policy. Runtime streams are unchanged
in main until those reviewed cuts land.

## First runtime stream cutover: Chat upstream to Responses client

The Responses event encoder artifact was secured as `65b9cc7` from the completed
worktree and integrated as `8e7a524`. `ChatToResponsesSSETranslator.Translate` now
only selects the shared SSE framing, `NewChatStreamDecoder`, reusable
`NewResponsesEventEncoder`, and `TranslateStream`. The old Chat payload/choice/
usage/tool/done parsing and per-pair source state are deleted; neutral helpers
still referenced elsewhere are retained once. No server code changed.

The target streams deltas immediately and reconstructs the required terminal
output through bounded `TerminalBuffer`. It preserves stable response/item/call
identities, sequence numbers and emission indices; late authoritative accounting
is source-aware. Malformed tools refuse through the target policy and produce
one sanitized failure after commitment, with no success terminal.

Root review `f17ae1a` moves representability checks before lifecycle writes on
an otherwise empty stream, preserves the actual upstream model in the typed
terminal summary, and removes invented provenance fallbacks. Both regressions
failed before correction. Source ID/model stability is now enforced; the obsolete
mismatched usage-chunk ID fixture was corrected, with server tests unchanged.

Integrated proof: build/vet/formatting and the full six-package race suite pass;
full external conformance is 233/234. The sole red remains
`response_ir_chat_stream_opaque_anthropic` in the still-legacy Anthropic target.
This accepts one runtime stream path, not the whole streaming migration.
Anthropic/Gemini targets and the next Responses source decoder remain delegated.

## Chat-source streaming row runtime accepted

All three Chat-upstream translated stream targets now select one shared source
codec/pipeline and reusable target event encoders. Anthropic artifacts
`47821dd`/`8ad1e86` integrated as `94ac094`/`10f85b7`; Gemini artifact was secured
as `d04b3f6` and integrated as `085422a`. Their old Chat-source parse/state loops
are deleted. Gemini's unused `c2gemUsage`/`c2gemFinishReason` policy copies are
also removed; live neutral validation helpers remain.

Root review `1985367` fixes duplicate Anthropic block-stop frames and refuses
invalid/unrepresentable supplied initial usage before commitment. Only nil
initial accounting selects the documented placeholder. Usage representability
is shared between snapshots and complete responses via `CheckUsageRepresentable`;
Anthropic accounting accepts usage facts directly, without invented content.
Root `d057ac7` preserves the actual source dialect in Gemini terminal summaries,
restoring source-specific cache creation and name policy. Regression probes
failed before each correction and pass afterwards.

Combined proof: build/vet/formatting clean, full six-package race suite green,
234/234 external cases and 78/78 runner units green. The opaque-ID contract now
passes with its original assertions and strict Anthropic lifecycle validator.
Native paths and other source streaming rows are unchanged. Independent review
of the combined Chat-source runtime cutovers is delegated; the shared Responses
source stream decoder is staged separately. This is one streaming source row,
not completion of all runtime event-IR migration.

## Independent Chat-source stream review accepted

The independent review reported no findings and confirmed the previous root
fixes with executable probes. Its `84195d2` test artifact is integrated as
`4c19883`; the cross-target name-policy, Responses opaque-ID stability, and
failure-path Abort-idempotency regressions pass under race detection. Production
code is unchanged from the verified 234/234 external, 78-runner, six-package race
checkpoint.

Next isolated units stage the Responses source decoder, Anthropic source decoder,
and reusable Chat destination event encoder. The existing minimal Anthropic
message_start compatibility case omits model metadata; source facts must retain
that absence, never invent a provider model. Only narrowly justified semantic
metadata guards may change, and complete-response wire validation must remain
strict. No additional runtime streaming source row is claimed yet.

## Next source codecs staged and reviewed

The initial Responses source artifact was held out of main after root probes
accepted contradictory created/done/terminal data. Dependency `f518ba7` and
correction `29b9d72` now stage the corrected codec: raw terminal array lineage is
checked before canonicalization; done payloads, source item IDs, content hashes,
empty argument bytes, ordering limitations, and pending identities are explicit.
Root `ee3de5d` also preserves each done item status through terminal validation,
with message/tool regressions. This does not force item status to equal overall
response status. There are no runtime callers yet.

The probes also exposed pending identity retention before semantic BlockOpen on
the live Chat source path. Root `2e51011` bounds these unfinished ID/name strings
separately until they enter lifecycle validation, then releases their pending
budget. Fail-before/pass-after tests cover both field kinds and the handoff.

Chat target artifact `ca67338` and root absence fix `cdad67f` are staged, unwired.
Anthropic source artifacts `c78e424`/`85fe0a0` preserve minimal-start model absence
without changing complete wire validation. Root `eacd6f4` closes the content phase
at message_delta: blocks must already be closed and later content fails. Multiple
subsequent cumulative usage updates still retain their established semantics.

Runtime acceptance after the pending-identity fix remains 234/234 external cases,
78 runner units, and the six-package race suite. Responses source late-model
compatibility still needs a typed update event: accepted existing minimal
response.created traces omit model and report it later. That refinement is
delegated; no fixtures may invent a value to satisfy the IR. Anthropic runtime
cutover is delegated separately. No additional source-row runtime migration is
claimed at this staging checkpoint.

## Anthropic streaming row runtime accepted

Anthropic-upstream streams now select NewAnthropicStreamDecoder and the shared
Chat, Responses, or Gemini event encoder through TranslateStream. Pair-owned
Anthropic stream parsing/state and the duplicate terminal handlers are deleted.
The shared Chat target flushes the validated start role immediately, preserving
flush-failure cancellation even when the provider stalls before content.

The cutover was held until the shared Gemini encoder preserved early tool
delivery and mixed-block order. Tools now release at block close in logical
source-index order; lower unfinished blocks hold calls and prevent crossing text.
Closed empty text blocks resolve their barrier without emitting content. Typed
source indices now cover all block kinds, without deriving indices from IDs.
Gated-reader regressions prove delivery before reading the terminal, exactly-once
calls, and both SSE and array framing. Existing Anthropic delivery/order tests
remain intact. Prompt-return testing explicitly proves trailing bytes are unread.

Late Responses model reporting is also integrated as ResponseModelEvent: all four
target encoders update source metadata without writing another frame. Missing
created-model metadata remains absent until reported; complete wire validation
still requires the authoritative model. Responses and Gemini source runtime
stream migrations remain outstanding. This is two migrated streaming source
rows, not architectural completion.

## Gemini source codec staged

The final source codec is integrated but has no runtime translator callers yet:
NewGeminiStreamDecoder(lim, sse) uses the explicit source-framing mode. SSE
finishes on its authoritative finish chunk; array mode delivers content
immediately but holds completion until the separate closing-bracket frame.
Close performs no reads. Both modes require terminal-owned accounting.

ResponseStart and BlockOpen now carry explicit identity origins. The lifecycle
and target encoders consume late ProviderIdentityEvent and ResponseModelEvent
without additional wire frames, preserve provider-supplied compat-prefix IDs,
and track router-minted calls without inferring origins from string prefixes.
Unknown provider model metadata stays absent until reported. The Gemini target
omits router-owned response IDs rather than presenting them as provider IDs.

The six-package race suite and vet pass with the staged source and shared
metadata plumbing. Independent source review and the final runtime wrapper
migration remain separate gates; the held Responses cutover is also outstanding.

## Responses streaming row runtime accepted

Responses-upstream SSE now selects NewResponsesStreamDecoder and the shared
Chat, Anthropic, or Gemini target encoder. The wrappers preserve their public
shape while deleting the replaced source state machines, terminal handlers, and
usage/envelope parsers (roughly 5,950 lines). Source lineage, target formatting,
and representability no longer live in those pairs.

The cutover was held for nine existing protocol test failures. Review found one
real regression: raw argument-string comparison rejected whitespace-only JSON
differences that the former Anthropic path accepted. responsesCanonicalArgsEqual
now compacts valid objects without converting numeric tokens, normalizes absent
arguments to {}, and compares malformed payloads exactly so malformed-tool
classification remains distinct. Contradictory values still fail.

Incomplete test fixtures now supply the required content-part and done lifecycle,
authoritative terminal model, and coherent output indices. Minimal created-model
absence remains tested. Positive/negative outcome, accounting, ordering, terminal,
and cancellation assertions remain. The writer-failure test uses a valid prefix
and expects the semantic text block to open at content_part.added. Start accounting
uses the shared two-counter placeholder with optional zero cache counters.

Full six-package race tests and vet pass. Gemini is the only upstream streaming
row still using pair-owned source state; its shared decoder has passed independent
review and its runtime wrapper migration is underway.

## Gemini streaming row runtime migrated

The final source row now selects NewGeminiStreamDecoder with explicit SSE/array
mode and a shared target encoder through TranslateStream. The replaced three
pair state machines and their usage/finish/envelope copies are deleted (roughly
3,775 lines). Neutral Gemini validators remain once for complete and stream
source decoding. All four complete and streaming upstream rows now use the IR.

Root review rejected the proposed loss of reported start accounting: Gemini
usage available on the chunk that starts the generation now becomes InitialUsage
with initial scope. Existing Anthropic start-accounting tests remain unchanged
and pass; a source-level test also proves initial totals cannot satisfy missing
terminal-owned usage. Later intermediate counts remain non-authoritative.

The accepted empty-output change is explicit: no Gemini content yields Responses
output:[] and no invented added/done message lifecycle, matching the complete
Gemini row and shared target policy. The former positive test now requires no
fabricated item and still requires successful completion.

Full six-package race tests and vet pass. Final independent cross-row runtime
and architectural audit is pending; no feature-parity or production claim follows
from the structural migration.

## Final independent gate accepted

The final audit (docs/go-response-ir-final-audit.md) verifies the executable
call graph: four complete source decoders, four stream source decoders, four
complete target encoders, and four event encoders. Pair wrappers only select
these components; native forwarding remains unchanged. Cross-row audit tests
are integrated, including initial-versus-terminal accounting and empty output.

The seven obsolete validation/argument/framing helpers identified by the audit
are removed, along with the sort helper that became unused after their deletion.
Full race tests passed before that final dead-sort deletion, and the protocol
suite passed afterward. The architecture objective is achieved; operational
parity work may resume. Full feature parity and production readiness remain
separate milestones.
