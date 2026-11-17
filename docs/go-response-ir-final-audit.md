# Go Response IR Final Audit (independent review, 739f8bd)

Status: current. Gate verdict for M4 ops: architecture objective ACHIEVED.
Full feature parity / production readiness are NOT claimed (unchanged).

Scope: final cross-row/cross-merge audit of the response IR migration at
`739f8bd` (after Gemini stream cutover `a729651`, -3775 lines, plus
`739f8bd` InitialUsage/empty-output fix). No children/PR/push/production
edits/live config/env/creds/logs/Python touched. Read: user design
`docs/rewrite-system-design.md` (§§5,6,8,11),
`docs/go-response-ir-contract-audit.md`,
`docs/go-response-ir-migration.md`,
`docs/go-gemini-stream-ir-contract.md`.
Proves or refutes with actual calls and code, not file counts.

## 1. Verdict

Architecture objective achieved:

- ALL 4 complete upstream rows (Chat, Anthropic, Gemini, Responses) decode
  once via `Decode*Response` and render via 4 shared typed target encoders
  (`EncodeChat/Anthropic/Responses/GeminiResponse`). Thin wrappers
  (`Translate*JSONTo*`) select (decoder, encoder) only.
- ALL 4 stream upstream rows (same 4 sources) translate via shared framing
  (`NewSSEFrameReader` / `NewJSONArrayFrameReader`) + source-neutral stream
  decoder (`NewChat/Anthropic/Responses/GeminiStreamDecoder`) + reusable
  target event encoder (`NewChat/Anthropic/Responses/GeminiEventEncoder`) +
  single `TranslateStream` + shared `ResponseLifecycle`. Both Gemini
  framings covered: SSE prompt-return, JSON-array bare-`]` close. All 12
  translated pairs per direction family verified (complete 12 + stream 12
  incl. Gemini SSE/array × Chat/Anthropic/Responses targets).
- Old pair-owned source JSON/usage/finish/lifecycle parsing deleted from
  executable paths. Native bypass unchanged (`go/internal/server/native*.go`
  untouched in `a729651..HEAD`; native tests green).
- No semantic `map[string]any` IR: decoders return typed
  `Response`/`ResponseEvent`; encoders take typed IR. `map[string]any`
  appears only as target-side wire serialization, never as the
  decoder→encoder contract (verified `response_encode_*.go`,
  `response_event_encode_*.go` take `Response`/events, never raw source
  bytes; `Translate*` wrappers do decode+encode with no reparsing).

M4 ops may resume after this gate. This says nothing about full feature
parity or production readiness: deferred items in `go/README.md`
(discovery/catalogs, bearer-session compat, media/reasoning variants,
search replacement, full CLI parity, Python as production baseline) stand.

Docs drift note (distinguish current header from audit trail):
`go/README.md` Architecture status still says "Gemini-upstream streams still
require source migration", and `tasks/todo.md` still lists "Gemini source
review ... runtime wrapper migration remains delegated" as unchecked. Both
are stale after `a729651`+`739f8bd` (all 4 stream rows now migrated;
234/234 external green). The migration doc's unit trail (§§8-11 + streaming
sections) is audit history, not current status; its "pending" checkpoints
are superseded. Recommend updating those two headers only; no fixture or
code change needed.

## 2. Executable proof (new + existing)

New: `go/internal/protocol/response_ir_final_review_test.go` (6 tests,
all pass, race-clean). Existing: full `go vet`, `go test ./...`,
protocol `-race`, server race subset, 234/234 external conformance,
78/78 runner units — all green at `739f8bd` + new test file (uncommitted
during run; commit SHA reported separately).

| Claim | Proof |
| --- | --- |
| Thin complete wrappers, one validator per source | `TestFinalCompleteSharedValidatorIdenticalErrors`: same bad wire (unknown non-null member) through all 3 wrappers of each source yields byte-identical 502 `Msg` (no value leak); valid minimal wire succeeds on all 3. Proves `Decode*Response` owns validation, not pairs. |
| Target gates without reparsing | `TestFinalCompleteTargetGatesNoReparsing`: one typed `Response` with nonzero reasoning refuses only on `EncodeAnthropicResponse`, succeeds on Chat/Responses/Gemini. Encoders take `Response`, never source JSON. |
| InitialUsage preserved, never borrowed, all targets | `TestFinalGeminiStreamInitialUsageAllTargets` + `response_gemini_stream_initial_usage_test.go`: start chunk `prompt 12/cached 4/completion 1/total 13` → Anthropic start `input 8 + cache_read 4 + output 1` (shared mapping, not zeros/verbatim); terminal `10/3` authoritative on every target; missing terminal fails on all 4 wrappers despite initial present; decoder `ResponseStart.InitialUsage.Provenance.Scope == UsageInitial` for SSE+array. |
| Empty generation, no invented items | `TestFinalGeminiStreamEmptyAllTargets` + updated `TestGeminiToResponsesStreamEmptyLifecycle`: `parts:[]` + STOP succeeds on all 6 Gemini stream wrappers; Responses emits no `added/done` and terminal `output:[]` (not fake empty message); Chat/Anthropic/Gemini succeed empty. |
| Identity origins, exactness, order, failure ownership | `TestFinalCrossRowIdentityExactnessOrderFailure`: provider `gemini-compat-7` keeps `IdentityProvider` and echoes; absent id mints router origin and is omitted by `EncodeGeminiResponse`; bigint `9007199254740993` exact on all 4 complete encoders; missing args → `{}`; text-call-text refuses Chat, preserves Anthropic/Responses/Gemini; `MALFORMED_FUNCTION_CALL` decode-fails value-free; Chat→Anthropic post-commit refusal aborts exactly once with no `message_stop`; writer failure propagates with no post-failure Abort write. |
| Framing + lifecycle | `TestFinalFramingAndLifecycle`: SSE stops at terminal with trailing bytes unread (no EOF read); array without `]` fails truncation value-free; array with `]` succeeds; first chunk delivers text immediately; duplicate start and content-after-completion fail. |
| Prior gates preserved | `TestAnthropicStreamStandardStart`, `TestAnthropicStreamSeamVsCompleteBoundary`, `TestAnthropicStreamLifecycleModelSeam` pass unchanged; 234 external + 78 runner unaffected by `739f8bd` except the 2 intended expectation updates (Anthropic start now reported counts, Responses empty `[]`). |

Call-graph evidence (all wrappers, HEAD):

- Complete: `TranslateChatJSONTo*` → `DecodeChatResponse` → `Encode*`;
  `TranslateAnthropicJSON*` → `DecodeAnthropicResponse` → `Encode*`;
  `TranslateGeminiJSONTo*` → `DecodeGeminiResponse` → `Encode*`;
  `TranslateResponsesJSONTo*` → `DecodeResponsesResponse` → `Encode*`.
- Stream: every `*Translator.Translate` builds fresh
  `FrameReader + New*StreamDecoder + New*EventEncoder` and calls
  `TranslateStream(frames, dec, enc, w, flush, lim, Dialect<SRC>)` with no
  retained state (verified all 15 stream files; server wrappers select the
  translator only, e.g. `go/internal/server/gemini_to_chat.go:165`,
  `responses_to_gemini.go:149`).
- Server complete paths call the same `Translate*JSONTo*` used by tests;
  server stream paths construct the same translators (checked all 12
  `go/internal/server/*to*.go` + `server.go:658,686`).

## 3. Pair-owned parsing: deleted from executable paths (with one cleanup note)

Deleted (verified absent from non-test callers): `g2c/g2a/g2r`
stream states/terminals/parts/splitters, per-target finish/usage/envelope
copies, `a2gemResponseParts/a2gemUsage`, `a2rDecodeContent/a2rItem`,
`r2cDecodeOutput/r2cToolCall`, `r2aDecodeOutput` (whole file),
`r2gDecodeOutput/r2gToolCall`, `g2c/g2a/g2rDecodeContent`,
`g2c/g2a/g2rBlockedResponse/ToolCall`, `g2a/g2rOrderedBlock`,
`g2aBuildContent/g2rBuildOutput` (see `a729651 --stat`, prior units).

Retained once + live (still called): `geminiNormalizeCandidates`,
`geminiResponseObject`, `geminiDecodeFinish` (+`g2cIsFilterFinish`),
`geminiDecodePromptBlocked`, `geminiParseUsage`, `geminiAcceptEmptyRatings`,
`geminiParseFunctionCall`, `g2cCompactArgsObject`, `validateCallID` /
`validateToolName`, `CompactArgs`/`EmptyArgs`, `geminiCompat*` IDs,
`mustRaw`, `streamIndex`, `newChatID/newAnthropicMessageID/newResponsesID`,
`renderResponsesResponse` (via `EncodeResponsesResponse`),
`r2cValidateCreatedAt`, `DefaultLimits` bounds.

Cleanup note (severity: low, no runtime effect): 7 helpers are now dead
(definition + comments only, zero non-test callers, build still passes
because unused funcs are legal): `strictObject`, `responsesStrictObject`,
`r2aStrictObject`, `c2gemStrictObject`, `c2gemCompactArgs`,
`compactChatArgs`, `readLineBounded`. They are generic validators, not
executable pair semantics, so the architecture claim stands; delete them
in a trivial follow-up. Do NOT treat helper-count deltas as proof by
themselves — the proof above is behavioral (identical-error + cross-target
tests).

## 4. Contract properties verified

- Source validators target-independent: identical-error test (§2) + shared
  `(source,dest)` matrix in `CheckUsageRepresentable`
  (`response_ir_usage.go:441`) with cross-product tests intact.
- Target gates reparability-free: encoders never `json.Unmarshal` source
  wire, never call pair translators, never build Chat JSON intermediate.
- No semantic map IR: `Response`/`ResponseEvent` are closed typed items;
  `map[string]any` only at target serialization boundary.
- Bounded retention / backpressure / stop-read: `TranslateStream`
  read→decode→validate→encode→flush per frame; retention only in
  target-owned `TerminalBuffer`; `aborted` latch + `WriteFailed` path give
  at-most-once Abort, no Abort after write failure, no replay, prompt
  terminal return (framing test §2).
- True identity / usage presence: explicit `IdentityOrigin`
  (provider/router) on start/blocks, `ProviderIdentityEvent` +
  `ResponseModelEvent` metadata-only (no downstream rewrite), absent Gemini
  model stays `""` router-origin, compat prefix never inferred;
  `UsageInitial` vs `UsageTerminal` scopes enforced (initial gate +
  terminal-authoritative, never borrowed).
- Failure classification + value-free: unknown/unmapped → static
  `response.<path> has no <dest> representation` / `invalid response`;
  secrets/values never interpolated (bad-field test asserts no `bogus`
  echo; secret test asserts no leak); truncation/missing-usage →
  `Upstream stream ended without completion` with no synthetic terminal.
- Writer-fail / Abort ownership: pipeline `fail()` owns the single Abort;
  `Encode` never receives `FailureEvent`; Gemini/Chat Abort paths emit
  nothing (server committer owns the frame), Anthropic emits one native
  error, all idempotent and sticky after write failure.

## 5. Limits (not blockers for this gate)

- This gate covers ordinary text/function-tools scope only (per
  `go/README.md` milestones 1–3); reasoning/media/tool variants beyond
  reviewed paths, search replacement, discovery/catalogs remain deferred.
- Dead helpers (§3) should be removed; `go/README.md` + `tasks/todo.md`
  headers should be updated to reflect all-4-stream-row completion.
- No old fixture expectations changed by this review except the two
  intended `739f8bd` updates already in main (Anthropic start reported
  counts; Responses empty `[]`).
