// Gemini -> Responses streaming: bounded incremental state machine shared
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
//     distinct ids.
//   - Thought summaries and signatures preserve provider reasoning state
//     and must be returned verbatim in their original part; this bridge has
//     no reviewed thought mapping, so any thought part, thoughtSignature,
//     or opaque signature fails closed, never stripped or merged.
//   - Token accounting: promptTokenCount already includes the cached share;
//     totalTokenCount equals prompt + tool-use prompt + thoughts +
//     candidates. Translatable scope supports only zero thought/tool-use
//     accounting (nonzero fails closed); totals and the cache subset are
//     exact with overflow checks, and Responses input_tokens never
//     double-counts the cache.
//   - Finish reasons: STOP, MAX_TOKENS, and the safety family map onto the
//     Responses completed/incomplete contract; safety maps to
//     incomplete/content_filter, never to a fabricated completion; anything
//     else without a reviewed mapping fails closed.
//   - Terminals are framing-distinct: SSE ends with the finishReason chunk
//     (no sentinel; return promptly without requiring EOF); the JSON array
//     ends with the finishReason element followed by the closing `]` (EOF
//     before `]` is truncation). Neither framing fabricates a terminal on
//     truncation, and no events are accepted after the terminal. A bare `]`
//     after a comma is a trailing comma (invalid JSON), never a terminal.
//
// Downstream framing is Responses named SSE, mirroring the Responses
// streaming contract
// (https://developers.openai.com/api/reference/resources/responses/methods/create):
// response.created/response.in_progress, per-item added/delta/done events
// with explicit monotonic output_index and stable item/call identities,
// and exactly one terminal (response.completed/response.incomplete) or, on
// post-commit failure, exactly one response.failed. The terminal response
// repeats the full reconstructed output, so text and tool arguments are
// retained under explicit bounds (one call MaxArgsChars, total retention
// MaxStreamArgsChars, distinct items MaxToolCalls/MaxStreamBlocks) while
// deltas flush immediately.
//
// Bounds: frames/elements MaxFrameBytes (8MB), one call MaxArgsChars (1MB),
// total accumulation MaxStreamArgsChars (8MB), distinct items 1024.
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"strings"
)

// g2rStreamMsg is one Responses message item in upstream order. A new
// message starts after any function call so text->call->text renders as
// [message, function_call, message] instead of collapsing to
// text-before-call.
type g2rStreamMsg struct {
	id     string
	outIdx int
	text   strings.Builder
}

// g2rOrderEntry preserves upstream part order across text and calls.
type g2rOrderEntry struct {
	isCall bool
	msg    *g2rStreamMsg
	callID string
}

// g2rStreamState is the shared Gemini->Responses stream translator state.
// Both upstream framings drive it with one complete GenerateContentResponse
// object per frame/element; it emits Responses deltas immediately and the
// Responses terminal exactly once at the protocol terminal.
type g2rStreamState struct {
	publicModel string
	limits      Limits

	respID      string
	createdAt   int64
	seq         int
	started     bool
	writeFailed bool
	sawFinish   bool
	status      string
	inGateway   string
	done        bool
	failed      bool

	nextIdx int

	order     []g2rOrderEntry
	curMsg    *g2rStreamMsg
	slots     map[string]*g2rStreamCall
	totalArgs int
	textTotal int

	// usage is the authoritative terminal accounting. Intermediate chunks
	// may carry running counts, but only the terminal chunk's own
	// usageMetadata is rendered (see chunkUsage).
	usage    map[string]any
	hasUsage bool
	// chunkUsage tracks whether the chunk currently being handled carried
	// its own usageMetadata. Terminal chunks must carry authoritative
	// usage; intermediate counts are never borrowed at the terminal.
	chunkUsage bool

	response     string
	modelVersion string
	blocked      bool
}

// g2rStreamCall is one in-flight Gemini functionCall mapped onto a
// Responses function_call output item. Complete args objects arrive whole,
// so there is no fragment cursor: args are validated, bounded and emitted
// exactly once at arrival.
type g2rStreamCall struct {
	fcID   string
	callID string
	name   string
	args   string
	outIdx int
}

func newG2RStreamState(publicModel string, lim Limits) *g2rStreamState {
	return &g2rStreamState{
		publicModel: publicModel,
		limits:      lim,
		respID:      newResponsesID("resp"),
		createdAt:   responsesNowUnix(),
		slots:       map[string]*g2rStreamCall{},
	}
}

func (s *g2rStreamState) writeEvent(w io.Writer, flush func(), name string, payload map[string]any) *RouterError {
	if s.writeFailed {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	payload["type"] = name
	payload["sequence_number"] = s.seq
	s.seq++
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
	// The terminal response repeats the full text plus JSON escaping, which
	// can push a near-limit accumulation over the frame cap. Fail before
	// emitting a success marker rather than truncating.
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
	// are post-commit and must emit exactly one response.failed.
	s.started = true
	if flush != nil {
		flush()
	}
	return nil
}

// g2rSkeleton renders the response object shared by created, in_progress
// and terminal events. Usage is nil until the terminal accounting arrives;
// output carries the items known so far.
func (s *g2rStreamState) g2rSkeleton(status, incompleteReason string, output []any, usage map[string]any) map[string]any {
	var incomplete any
	if status == "incomplete" {
		incomplete = map[string]any{"reason": incompleteReason}
	}
	if output == nil {
		output = []any{}
	}
	return map[string]any{
		"id": s.respID, "object": "response",
		"created_at": s.createdAt, "model": s.publicModel,
		"status": status, "error": nil,
		"incomplete_details": incomplete,
		"output":             output,
		"usage":              usage,
	}
}

func (s *g2rStreamState) ensureStarted(w io.Writer, flush func()) *RouterError {
	if s.writeFailed {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	if s.started {
		return nil
	}
	if rerr := s.writeEvent(w, flush, "response.created", map[string]any{
		"response": s.g2rSkeleton("in_progress", "", nil, nil),
	}); rerr != nil {
		return rerr
	}
	return s.writeEvent(w, flush, "response.in_progress", map[string]any{
		"response": s.g2rSkeleton("in_progress", "", nil, nil),
	})
}

// failAfterCommit reports an upstream failure in-band after commitment.
// It emits at most one response.failed per stream and never a success
// marker. Pre-commit failures emit no bytes. A downstream write failure
// is terminal: no additional writes are attempted.
func (s *g2rStreamState) failAfterCommit(w io.Writer, flush func()) {
	if !s.started || s.done || s.failed || s.writeFailed {
		return
	}
	s.failed = true
	_ = s.writeEvent(w, flush, "response.failed", map[string]any{
		"response": map[string]any{
			"id": s.respID, "object": "response",
			"created_at": s.createdAt, "model": s.publicModel,
			"status": "failed",
			"error": map[string]any{
				"code": "server_error", "message": "Upstream stream reported an error",
			},
			"incomplete_details": nil,
			"output":             []any{},
			"usage":              nil,
		},
	})
}

// handleChunk processes one complete GenerateContentResponse object. It
// returns (terminal, rerr): terminal is true when this chunk carried the
// finishReason and the caller should complete the framing terminal
// (immediately for SSE; after the closing bracket for JSON arrays).
func (s *g2rStreamState) handleChunk(data []byte, w io.Writer, flush func()) (bool, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what)}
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
	if _, rerr := g2rValidateResponseEnvelope(data); rerr != nil {
		return false, rerr
	}
	// Response identity must stay constant across chunks. The upstream
	// model version is tracked the same way: a change before any success
	// marker fails closed without leaking values.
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
		blocked, rerr := g2cPromptBlocked(rawPF)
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
				usage, rerr := g2rParseUsage(rawU)
				if rerr != nil {
					return false, rerr
				}
				s.usage, s.hasUsage = usage, true
				chunkUsage = true
			}
			if !chunkUsage {
				return false, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
			}
			s.sawFinish = true
			s.status = "incomplete"
			s.inGateway = "content_filter"
			return true, nil
		}
		return false, bad
	}
	if len(cands) != 1 {
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned multiple choices with no Responses representation"}
	}
	cand, rerr := responsesStrictObject(cands[0], map[string]bool{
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
		if rerr := g2rAcceptEmptyRatings(rawSR); rerr != nil {
			return false, rerr
		}
	}
	for _, k := range []string{"citationMetadata", "groundingMetadata", "logprobsResult", "tokenCountMetadata"} {
		if rawV, ok := cand[k]; ok && !isNull(rawV) {
			return false, unrepresentable("chunk.candidates[0]." + k)
		}
	}
	if rawLP, ok := cand["avgLogprobs"]; ok && !isNull(rawLP) {
		var f float64
		if err := json.Unmarshal(rawLP, &f); err != nil || f != 0 {
			if err != nil {
				return false, bad
			}
			return false, unrepresentable("chunk.candidates[0].avgLogprobs")
		}
	}
	if rawCT, ok := cand["continuationToken"]; ok && !isNull(rawCT) {
		return false, unrepresentable("chunk.candidates[0].continuationToken")
	}
	if rawFM, ok := cand["finishMessage"]; ok && !isNull(rawFM) {
		var m string
		if err := json.Unmarshal(rawFM, &m); err != nil {
			return false, bad
		}
		if m != "" {
			return false, unrepresentable("chunk.candidates[0].finishMessage")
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
	if rerr := s.handleParts(rawContent, w, flush); rerr != nil {
		return false, rerr
	}
	if rawU, ok := top["usageMetadata"]; ok && !isNull(rawU) {
		usage, rerr := g2rParseUsage(rawU)
		if rerr != nil {
			return false, rerr
		}
		s.usage, s.hasUsage = usage, true
		s.chunkUsage = true
	}
	if finish != nil {
		status, incomplete, rerr := g2rFinishReason(*finish)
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
		s.status = status
		s.inGateway = incomplete
		return true, nil
	}
	if s.blocked {
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned a contradictory blocked response"}
	}
	return false, nil
}
