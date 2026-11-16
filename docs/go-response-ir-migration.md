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

## Staged next source rows (not runtime cutovers)

Anthropic decoder artifact `66b5409` supplies one source-only
`DecodeAnthropicResponse`, preserving ordered blocks, cache presence and finish
provenance. Root follow-up `ee3c76d` removes an upstream enum value from error
diagnostics, with a failing-before/passing-after regression. Source tests and
race checks pass in its isolated worktree. Both commits are held until generic
target encoders can preserve the remaining destination-specific semantics.

Gemini and Responses source decoders are being prepared independently; no
runtime migration is implied by those staged parsers. Each cutover must switch
all affected callers and delete its replaced pair-owned JSON validation.
