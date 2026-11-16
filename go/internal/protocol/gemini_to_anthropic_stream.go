// Gemini -> Anthropic streaming: bounded incremental state machine shared
// by the SSE and JSON-array upstream framings.
//
// Upstream contract (current Gemini REST reference,
// https://ai.google.dev/api/generate-content and
// https://ai.google.dev/api/rest/v1beta/models/streamGenerateContent):
//
//   - Framings: `POST ...:streamGenerateContent` streams partial
//     GenerateContentResponse values: a streamed JSON array by default, or
//     `data:` SSE frames with `?alt=sse` (no `event:`/`id:` fields and no
//     `[DONE]` sentinel). Each frame/element is one partial
//     GenerateContentResponse.
//   - Chunk = partial GenerateContentResponse: `usageMetadata` carries the
//     running token counts and the terminal chunk carries the authoritative
//     final counts; `modelVersion`/`responseId` repeat per chunk with a
//     constant responseId; `finishReason` appears on the terminal chunk;
//     text deltas concatenate; functionCall parts carry complete args
//     objects (partialArgs/willContinue without a reviewed mapping fail
//     closed).
//   - FunctionCall id is optional; the client echoes it back in the
//     matching functionResponse id. Parallel calls in one response carry
//     distinct ids. Missing ids mint stream-scoped `g2a-call-<n>`
//     compatibility ids, skipping every id seen so far in the stream; a
//     later collision with a minted id fails closed.
//   - Thought summaries and signatures preserve provider reasoning state
//     and must be returned verbatim in their original part; this bridge has
//     no reviewed thought mapping, so any thought part, thoughtSignature,
//     or opaque signature fails closed, never stripped or merged.
//   - Token accounting: promptTokenCount already includes the cached share;
//     totalTokenCount equals prompt + tool-use prompt + thoughts +
//     candidates. Translatable scope supports only zero thought/tool-use
//     accounting (nonzero fails closed); totals and the cache subset are
//     exact with overflow checks, and Anthropic input_tokens never
//     double-counts the cache.
//   - Finish reasons: STOP maps to end_turn (tool_use when calls were
//     returned), MAX_TOKENS to max_tokens, and the safety family to
//     refusal, never to a fabricated completion; anything else without a
//     reviewed mapping fails closed.
//   - Terminals are framing-distinct: SSE ends with the finishReason chunk
//     (no sentinel; return promptly without requiring EOF); the JSON array
//     ends with the finishReason element followed by the closing `]` (EOF
//     before `]` is truncation). Neither framing fabricates a terminal on
//     truncation, and no events are accepted after the terminal. A bare `]`
//     after a comma is a trailing comma (invalid JSON), never a terminal.
//   - The terminal chunk must carry its own authoritative usageMetadata:
//     emitting stale running counts (or zeros) would silently misreport
//     the generation, so a terminal chunk without usage fails.
//
// Downstream framing is Anthropic named SSE
// (https://docs.anthropic.com/en/api/messages): message_start with the
// content-block lifecycle (content_block_start/delta/stop with incremental
// text and complete call input), and exactly one terminal
// (message_delta/message_stop) or, on post-commit failure, exactly one
// typed error event. The Anthropic terminal carries no repeated payload,
// so streamed text is counted under the aggregate bound but never
// retained; tool arguments are validated complete at arrival under the
// args bounds.
//
// Start-usage accounting limitation: Gemini streams the running counts in
// usageMetadata, but the authoritative totals arrive only in the terminal
// chunk, so the translator emits message_start usage with the actual
// running counts when any chunk has carried them, or explicit zeros as a
// placeholder otherwise, and corrects them authoritatively in the terminal
// message_delta (input = prompt - cache, output = candidates, cache_read
// separate). Downstream clients must use the terminal totals; this
// correction-in-delta is the same mechanism the reviewed Chat and
// Responses bridges use when prompt accounting grows mid-stream.
//
// Bounds: frames/elements MaxFrameBytes, one call MaxArgsChars, combined
// text-plus-args counting MaxStreamArgsChars, distinct items
// MaxStreamBlocks/MaxToolCalls. Failures are sticky: a downstream write
// failure stops further reads and writes. No goroutines and no
// whole-generation buffering: the translator is single-threaded and
// incremental.
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
)

// g2aStreamMsg is one Anthropic text block in upstream order. A new message
// starts after any function call so text->call->text renders as
// [text, tool_use, text] instead of collapsing to text-before-call. Only
// the downstream block index is retained; streamed text itself is counted
// under the aggregate bound but never buffered.
type g2aStreamMsg struct {
	idx int
}

// g2aStreamUsage is the Anthropic-facing usage accounting for one generation.
// input already excludes the cached share (input = prompt - cache, per the
// Gemini REST contract that promptTokenCount includes cachedContentTokenCount
// and the Anthropic Messages contract that reports the cached share
// separately as cache_read_input_tokens). The stream state keeps this form
// so start and terminal renderings never subtract the cache twice.
type g2aStreamUsage struct {
	input  int
	output int
	cache  int
}

// geminiNormalizeCandidates is the policy-neutral candidate-array shape
// helper shared by the Gemini response bridges. It reports the candidacy
// array as absent when the member is missing, null, or an empty array; a
// malformed (non-array) member reports malformed=true; otherwise the
// decoded candidates are returned. Callers apply their own destination
// policy (blocked contradiction vs multiple-choices vs invalid) so one
// shape check serves JSON and both stream framings coherently.
func geminiNormalizeCandidates(raw json.RawMessage, present bool) (cands []json.RawMessage, absent bool, malformed bool) {
	if !present || isNull(raw) {
		return nil, true, false
	}
	var arr []json.RawMessage
	if err := json.Unmarshal(raw, &arr); err != nil {
		return nil, false, true
	}
	if len(arr) == 0 {
		return nil, true, false
	}
	return arr, false, false
}

// g2aOrderEntry preserves upstream part order across text and calls.
type g2aOrderEntry struct {
	isCall bool
	msg    *g2aStreamMsg
	callID string
}

// g2aStreamCall is one in-flight Gemini functionCall mapped onto an
// Anthropic tool_use block. Complete args objects arrive whole, so there
// is no fragment cursor: args are validated, bounded and emitted exactly
// once at arrival. Only the downstream block index is retained after the
// emit; the call identity lives in the slots map key and the order list,
// and args/name are function-local at emit time.
type g2aStreamCall struct {
	idx int
}

// g2aStreamState is the shared Gemini->Anthropic stream translator state.
// Both upstream framings drive it with one complete GenerateContentResponse
// object per frame/element; it emits Anthropic deltas immediately and the
// Anthropic terminal exactly once at the protocol terminal.
type g2aStreamState struct {
	publicModel string
	limits      Limits

	msgID       string
	started     bool
	writeFailed bool
	sawFinish   bool
	stop        string
	done        bool
	failed      bool

	nextIdx int

	order     []g2aOrderEntry
	curMsg    *g2aStreamMsg
	slots     map[string]*g2aStreamCall
	totalArgs int
	textTotal int

	// usage is the running Anthropic-facing accounting from the latest
	// chunk carrying usageMetadata; the terminal chunk's own counts are
	// authoritative (see chunkUsage). hasUsage reports whether any chunk
	// has carried usage yet, so message_start can emit actual counts
	// when available.
	usage    g2aStreamUsage
	hasUsage bool
	// chunkUsage tracks whether the chunk currently being handled carried
	// its own usageMetadata. Terminal chunks must carry authoritative
	// usage; earlier intermediate counts are never borrowed at the
	// terminal.
	chunkUsage bool

	response     string
	modelVersion string
	blocked      bool
}

func newG2AStreamState(publicModel string, lim Limits) *g2aStreamState {
	return &g2aStreamState{
		publicModel: publicModel,
		limits:      lim,
		msgID:       newAnthropicMessageID(),
		slots:       map[string]*g2aStreamCall{},
	}
}

func (s *g2aStreamState) writeEvent(w io.Writer, flush func(), name string, payload map[string]any) *RouterError {
	if s.writeFailed {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	payload["type"] = name
	var buf bytes.Buffer
	buf.WriteString("event: ")
	buf.WriteString(name)
	buf.WriteString("\ndata: ")
	data, err := json.Marshal(payload)
	if err != nil {
		return &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream event"}
	}
	buf.Write(data)
	buf.WriteString("\n\n")
	// A near-limit accumulation could push a frame over the cap. Fail
	// before emitting a success marker rather than truncating.
	if buf.Len() > s.limits.MaxFrameBytes {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream response exceeds the size bound"}
	}
	if _, err := w.Write(buf.Bytes()); err != nil {
		// A downstream write failure is terminal: no further writes or
		// reads may be attempted. Mark and stop; failAfterCommit no-ops.
		s.writeFailed = true
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	// Any successful downstream write commits the stream: later failures
	// are post-commit and must emit exactly one typed error event.
	s.started = true
	if flush != nil {
		flush()
	}
	return nil
}

// g2aStartUsage renders the message_start accounting: the actual running
// counts when any chunk has carried usage, else explicit zeros as a
// placeholder corrected authoritatively at the terminal.
func (s *g2aStreamState) g2aStartUsage() map[string]any {
	usage := map[string]any{"input_tokens": 0, "output_tokens": 0}
	if s.hasUsage {
		usage["input_tokens"] = s.usage.input
		usage["output_tokens"] = s.usage.output
		if s.usage.cache > 0 {
			usage["cache_read_input_tokens"] = s.usage.cache
		}
	}
	return usage
}

func (s *g2aStreamState) ensureStarted(w io.Writer, flush func()) *RouterError {
	if s.writeFailed {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	if s.started {
		return nil
	}
	return s.writeEvent(w, flush, "message_start", map[string]any{
		"message": map[string]any{
			"id": s.msgID, "type": "message", "role": "assistant",
			"model": s.publicModel, "content": []any{},
			"stop_reason": nil, "stop_sequence": nil,
			"usage": s.g2aStartUsage(),
		},
	})
}

// failAfterCommit reports an upstream failure in-band after commitment.
// It emits at most one typed Anthropic error per stream and never a
// message_stop. Pre-commit failures emit no bytes. A downstream write
// failure is terminal: no additional writes are attempted.
func (s *g2aStreamState) failAfterCommit(w io.Writer, flush func()) {
	if !s.started || s.done || s.failed || s.writeFailed {
		return
	}
	s.failed = true
	_ = s.writeEvent(w, flush, "error", map[string]any{
		"error": map[string]any{"type": "api_error", "message": "Upstream stream reported an error"},
	})
}

// allocIdx opens one downstream content block index under the block bound.
func (s *g2aStreamState) allocIdx() (int, *RouterError) {
	if s.nextIdx >= s.limits.MaxStreamBlocks {
		return 0, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream exceeds the content block bound"}
	}
	idx := s.nextIdx
	s.nextIdx++
	return idx, nil
}

// handleChunk processes one complete GenerateContentResponse object. It
// returns (terminal, rerr): terminal is true when this chunk carried the
// finishReason and the caller should complete the framing terminal
// (immediately for SSE; after the closing bracket for JSON arrays).
func (s *g2aStreamState) handleChunk(data []byte, w io.Writer, flush func()) (bool, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if s.writeFailed {
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	if s.sawFinish {
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent events after completion"}
	}
	s.chunkUsage = false
	var top map[string]json.RawMessage
	if err := json.Unmarshal(data, &top); err != nil || top == nil {
		return false, bad
	}
	if _, rerr := g2aValidateResponseEnvelope(data); rerr != nil {
		return false, rerr
	}
	// Response identity must stay constant across chunks: a change before
	// any success marker fails closed without leaking values.
	if rawRID, ok := top["responseId"]; ok && !isNull(rawRID) {
		var rid string
		if err := json.Unmarshal(rawRID, &rid); err != nil || rid == "" {
			return false, bad
		}
		if s.response == "" {
			s.response = rid
		} else if s.response != rid {
			return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream changed its response identity"}
		}
	}
	if rawMV, ok := top["modelVersion"]; ok && !isNull(rawMV) {
		var mv string
		if err := json.Unmarshal(rawMV, &mv); err != nil || mv == "" {
			return false, bad
		}
		if s.modelVersion == "" {
			s.modelVersion = mv
		} else if s.modelVersion != mv {
			return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream changed its model version"}
		}
	}
	if rawPF, ok := top["promptFeedback"]; ok && !isNull(rawPF) {
		blocked, rerr := g2aPromptBlocked(rawPF)
		if rerr != nil {
			return false, rerr
		}
		if blocked {
			s.blocked = true
		}
	}
	rawCands, hasCands := top["candidates"]
	cands, absent, malformed := geminiNormalizeCandidates(rawCands, hasCands)
	if malformed {
		return false, bad
	}
	if absent {
		// A candidacy-less chunk is only meaningful as a blocked-prompt
		// signal — and for a blocked prompt it IS the terminal: there is
		// no finishReason chunk to wait for. Usage rides the same chunk.
		if s.blocked {
			if len(s.slots) > 0 || s.textTotal > 0 || len(s.order) > 0 {
				return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned a contradictory blocked response"}
			}
			// Terminal usage is authoritative: this chunk must carry the
			// final counts. Borrowing earlier intermediate counts would
			// silently underreport the generation.
			chunkUsage := false
			if rawU, ok := top["usageMetadata"]; ok && !isNull(rawU) {
				input, completion, cache, rerr := g2aParseUsage(rawU)
				if rerr != nil {
					return false, rerr
				}
				s.usage = g2aStreamUsage{input: input, output: completion, cache: cache}
				s.hasUsage = true
				chunkUsage = true
			}
			if !chunkUsage {
				return false, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
			}
			s.sawFinish = true
			s.stop = "refusal"
			return true, nil
		}
		return false, bad
	}
	if len(cands) != 1 {
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned multiple choices with no Anthropic representation"}
	}
	cand, rerr := r2aStrictObject(cands[0], map[string]bool{
		"content": true, "finishReason": true, "finishMessage": true,
		"safetyRatings": true, "citationMetadata": true, "groundingMetadata": true,
		"avgLogprobs": true, "logprobsResult": true, "index": true,
		"tokenCountMetadata": true, "continuationToken": true,
	}, "chunk.candidates[0]")
	if rerr != nil {
		return false, rerr
	}
	if rawIdx, ok := cand["index"]; ok && !isNull(rawIdx) {
		idx, rerr := responseInt(rawIdx)
		if rerr != nil || idx != 0 {
			return false, bad
		}
	}
	if rawSR, ok := cand["safetyRatings"]; ok && !isNull(rawSR) {
		if rerr := g2aAcceptEmptyRatings(rawSR); rerr != nil {
			return false, rerr
		}
	}
	for _, k := range []string{"citationMetadata", "groundingMetadata", "logprobsResult", "tokenCountMetadata"} {
		if rawV, ok := cand[k]; ok && !isNull(rawV) {
			return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "chunk.candidates[0]."+k)}
		}
	}
	if rawLP, ok := cand["avgLogprobs"]; ok && !isNull(rawLP) {
		var f float64
		if err := json.Unmarshal(rawLP, &f); err != nil || f != 0 {
			if err != nil {
				return false, bad
			}
			return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "chunk.candidates[0].avgLogprobs")}
		}
	}
	if rawCT, ok := cand["continuationToken"]; ok && !isNull(rawCT) {
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "chunk.candidates[0].continuationToken")}
	}
	if rawFM, ok := cand["finishMessage"]; ok && !isNull(rawFM) {
		var m string
		if err := json.Unmarshal(rawFM, &m); err != nil {
			return false, bad
		}
		if m != "" {
			return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "chunk.candidates[0].finishMessage")}
		}
	}
	var finish *string
	if rawF, ok := cand["finishReason"]; ok && !isNull(rawF) {
		var f string
		if err := json.Unmarshal(rawF, &f); err != nil {
			return false, bad
		}
		finish = &f
	}
	rawContent, ok := cand["content"]
	if !ok || isNull(rawContent) {
		if finish != nil && g2cIsFilterFinish(*finish) {
			rawContent = json.RawMessage(`{"parts":[]}`)
		} else {
			return false, bad
		}
	}
	// Usage is parsed before any part is emitted: message_start reports
	// the actual running counts when this chunk carries them, and a
	// malformed usage fails pre-commit without partial content.
	if rawU, ok := top["usageMetadata"]; ok && !isNull(rawU) {
		input, completion, cache, rerr := g2aParseUsage(rawU)
		if rerr != nil {
			return false, rerr
		}
		s.usage = g2aStreamUsage{input: input, output: completion, cache: cache}
		s.hasUsage = true
		s.chunkUsage = true
	}
	if rerr := s.handleParts(rawContent, w, flush); rerr != nil {
		return false, rerr
	}
	if finish != nil {
		stop, rerr := g2aFinishReason(*finish)
		if rerr != nil {
			return false, rerr
		}
		// The terminal chunk carries the authoritative final counts.
		// Intermediate chunks may carry running counts, but a terminal
		// chunk without its own usageMetadata is incomplete: emitting
		// stale counts (or zeros) would silently misreport the
		// generation, so fail instead.
		if !s.chunkUsage {
			return false, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		if s.blocked && !g2cIsFilterFinish(*finish) {
			return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned a contradictory blocked response"}
		}
		if s.blocked && (len(s.slots) > 0 || s.textTotal > 0) {
			return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned a contradictory blocked response"}
		}
		if g2cIsFilterFinish(*finish) && len(s.slots) > 0 {
			return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned a contradictory blocked response"}
		}
		s.sawFinish = true
		s.stop = stop
		return true, nil
	}
	if s.blocked {
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned a contradictory blocked response"}
	}
	return false, nil
}

// handleParts validates one candidate content and emits Anthropic deltas
// immediately in parts order. Role validation happens before any write, so
// malformed roles never partially commit.
func (s *g2aStreamState) handleParts(raw json.RawMessage, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	content, rerr := r2aStrictObject(raw, map[string]bool{
		"role": true, "parts": true,
	}, "chunk.candidates[0].content")
	if rerr != nil {
		return rerr
	}
	if rerr := g2rCheckRole(content); rerr != nil {
		return rerr
	}
	rawParts, ok := content["parts"]
	if !ok || isNull(rawParts) {
		return bad
	}
	var parts []json.RawMessage
	if err := json.Unmarshal(rawParts, &parts); err != nil || parts == nil {
		return bad
	}
	if len(parts) > s.limits.MaxStreamBlocks+len(s.slots)+8 {
		// Cheap pre-check against part-count explosions; the exact per-call
		// and block bounds are enforced as identities materialize below.
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream exceeds the content block bound"}
	}
	for pi, praw := range parts {
		if s.writeFailed {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
		}
		part, rerr := r2aStrictObject(praw, map[string]bool{
			"text": true, "functionCall": true, "functionResponse": true,
			"thought": true, "thoughtSignature": true, "inlineData": true,
			"fileData": true, "executableCode": true, "codeExecutionResult": true,
			"toolCall": true, "toolResponse": true, "mediaResolution": true,
			"videoMetadata": true, "partMetadata": true, "mediaProcessing": true,
		}, fmt.Sprintf("chunk.candidates[0].content.parts[%d]", pi))
		if rerr != nil {
			return rerr
		}
		if rerr := checkGeminiPartPayloads(part, pi, "chunk.candidates[0].content", "Anthropic"); rerr != nil {
			return rerr
		}
		if rawText, ok := part["text"]; ok && !isNull(rawText) {
			var t string
			if err := json.Unmarshal(rawText, &t); err != nil {
				return bad
			}
			if t != "" {
				if rerr := s.emitText(t, w, flush); rerr != nil {
					return rerr
				}
			}
		}
		if rawFC, ok := part["functionCall"]; ok && !isNull(rawFC) {
			if rerr := s.handleStreamCall(rawFC, pi, w, flush); rerr != nil {
				return rerr
			}
		}
	}
	return nil
}

// g2aMintStreamID returns the first free stream-scoped compatibility id,
// skipping every call identity seen so far in this stream.
func (s *g2aStreamState) g2aMintStreamID() string {
	for n := 0; ; n++ {
		id := fmt.Sprintf("g2a-call-%d", n)
		if _, dup := s.slots[id]; !dup {
			return id
		}
	}
}

// emitText counts text under the aggregate bound and emits the text
// delta immediately. A new text block starts after any function call so
// interleaved text preserves upstream order.
func (s *g2aStreamState) emitText(t string, w io.Writer, flush func()) *RouterError {
	if s.textTotal+s.totalArgs+len(t) > s.limits.MaxStreamArgsChars {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream response text exceeds the size bound"}
	}
	if s.curMsg == nil {
		idx, rerr := s.allocIdx()
		if rerr != nil {
			return rerr
		}
		if rerr := s.ensureStarted(w, flush); rerr != nil {
			return rerr
		}
		msg := &g2aStreamMsg{idx: idx}
		if rerr := s.writeEvent(w, flush, "content_block_start", map[string]any{
			"type": "content_block_start", "index": idx,
			"content_block": map[string]any{"type": "text", "text": ""},
		}); rerr != nil {
			return rerr
		}
		s.curMsg = msg
		s.order = append(s.order, g2aOrderEntry{msg: msg})
	}
	s.textTotal += len(t)
	return s.writeEvent(w, flush, "content_block_delta", map[string]any{
		"type": "content_block_delta", "index": s.curMsg.idx,
		"delta": map[string]any{"type": "text_delta", "text": t},
	})
}

// handleStreamCall validates one streamed functionCall (complete args only)
// and emits the tool_use block plus its complete input immediately. The
// call closes the current text run so later text starts a new block.
func (s *g2aStreamState) handleStreamCall(raw json.RawMessage, pi int, w io.Writer, flush func()) *RouterError {
	name, id, hasID, argsRaw, rerr := parseGeminiFunctionCall(raw, pi, s.limits, "chunk.candidates[0].content", "Anthropic")
	if rerr != nil {
		return rerr
	}
	callID := id
	args := string(argsRaw)
	// The args object is always emitted exactly once below (even the empty
	// object, so downstream input reassembles to a valid object), and its
	// bytes always count toward the bounds — even "{}".
	if len(args) > s.limits.MaxArgsChars || s.textTotal+s.totalArgs+len(args) > s.limits.MaxStreamArgsChars {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
	}
	if !hasID {
		callID = s.g2aMintStreamID()
	}
	if _, dup := s.slots[callID]; dup {
		// Standard calls are complete objects arriving once; a repeated
		// call part restates an identity (including a later-supplied id
		// colliding with a minted one) and contradicts the stream.
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting tool call identities"}
	}
	if len(s.slots) >= s.limits.MaxToolCalls {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
	}
	idx, rerr := s.allocIdx()
	if rerr != nil {
		return rerr
	}
	s.slots[callID] = &g2aStreamCall{idx: idx}
	s.order = append(s.order, g2aOrderEntry{isCall: true, callID: callID})
	// A call closes the trailing text run: later text starts a new block.
	s.curMsg = nil
	if rerr := s.ensureStarted(w, flush); rerr != nil {
		return rerr
	}
	if rerr := s.writeEvent(w, flush, "content_block_start", map[string]any{
		"type": "content_block_start", "index": idx,
		"content_block": map[string]any{
			"type": "tool_use", "id": callID, "name": name,
			"input": map[string]any{},
		},
	}); rerr != nil {
		return rerr
	}
	s.totalArgs += len(args)
	return s.writeEvent(w, flush, "content_block_delta", map[string]any{
		"type": "content_block_delta", "index": idx,
		"delta": map[string]any{"type": "input_json_delta", "partial_json": args},
	})
}
