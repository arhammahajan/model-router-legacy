// Anthropic -> Gemini response streaming: bounded incremental translation
// of an Anthropic SSE stream into Gemini downstream frames (SSE data
// frames in AnthropicToGeminiSSETranslator; incremental JSON array in
// AnthropicToGeminiJSONArrayTranslator, see
// anthropic_to_gemini_stream_array.go).
//
// Event/state contract (grounded in the primary sources cited in
// anthropic_to_gemini_json.go and the Anthropic streaming reference):
//
//	Upstream (Anthropic SSE): named events with matching type members —
//	message_start (full Message envelope with empty content and the input
//	accounting), then per-block content_block_start / content_block_delta /
//	content_block_stop triplets keyed by logical content index, then one or
//	more message_delta events (stop_reason plus cumulative authoritative
//	usage), then message_stop. usage counts in message_delta are cumulative
//	totals, never increments. ping events are keepalive; error events and
//	any other name fail closed.
//	Downstream (Gemini): a sequence of GenerateContentResponse objects —
//	as SSE `data: {...}` frames with no [DONE] marker, or as one JSON
//	array written incrementally (`[` frame (`,` frame)* `]`, never a
//	whole-generation buffer). Each object carries one candidate (index 0)
//	with model content parts; only the terminal object carries
//	finishReason and usageMetadata. Only text and complete functionCall
//	parts are ever emitted; thinking, signatures, citations, media,
//	server tools and provider-private state are never fabricated.
//	State machine: text deltas flush downstream immediately with no
//	retention; tool fragments accumulate under the Limits bounds (1 MiB
//	per call, 8 MiB combined, 1024 blocks, 8 MiB per frame) and are
//	emitted exactly once, as complete validated functionCall parts.
//	Complete parallel calls release by logical index: a closed call waits
//	while any smaller index is still open, so emission order always
//	matches content order. Later text while an earlier block is still
//	incomplete fails closed — emitting it would change the order, and the
//	generation is never buffered whole to reorder it.
//	The terminal object is written only after message_stop with all blocks
//	closed, the stop reason and the cumulative usage accounted. It carries
//	no text (nothing is duplicated) and no DONE marker. Midstream failures
//	are sanitized 502s with no success marker (no terminal object; for the
//	array path no `]`). A downstream write failure stops upstream reads
//	immediately. A valid message_stop returns promptly without requiring
//	EOF.
//
// Source contracts (verified November 2026):
//
//	Anthropic event flow, delta types and cumulative message_delta usage:
//	https://platform.claude.com/docs/en/build-with-claude/streaming
//	Anthropic stop reasons and usage summation:
//	https://docs.anthropic.com/en/api/messages
//	Gemini streamGenerateContent (SSE frames; otherwise one JSON array):
//	https://ai.google.dev/api/rest/v1beta/models/streamGenerateContent
package protocol

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"strings"
)

// AnthropicToGeminiSSETranslator converts an Anthropic SSE stream into
// Gemini SSE `data:` frames with no [DONE] terminator, enforcing the typed
// stream state machine and all buffer bounds documented above.
type AnthropicToGeminiSSETranslator struct {
	PublicModel string
	Limits      Limits

	core a2gemStream
}

// Translate reads Anthropic SSE from r and writes Gemini SSE frames to w,
// calling flush after each frame. It returns nil promptly after a complete
// message_stop; EOF is not required after the protocol terminal. Any
// truncation, missing accounting, unfinished blocks, invalid tool
// arguments, duplicate preterminal markers, or unrepresentable event is an
// error with no success marker.
func (t *AnthropicToGeminiSSETranslator) Translate(r io.Reader, w io.Writer, flush func()) *RouterError {
	t.core.reset(t.PublicModel, t.Limits)
	emit := func(payload map[string]any) *RouterError {
		return t.writeFrame(w, flush, payload)
	}
	return t.core.run(r, emit, func() *RouterError { return nil })
}

func (t *AnthropicToGeminiSSETranslator) writeFrame(w io.Writer, flush func(), payload map[string]any) *RouterError {
	data, err := json.Marshal(payload)
	if err != nil {
		return &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream event"}
	}
	framed := len("data: ") + len(data) + len("\n\n")
	if framed > t.core.lim.MaxFrameBytes {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream frame exceeds the size bound"}
	}
	var buf bytes.Buffer
	buf.WriteString("data: ")
	buf.Write(data)
	buf.WriteString("\n\n")
	if _, err := w.Write(buf.Bytes()); err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	if flush != nil {
		flush()
	}
	return nil
}

// --- shared upstream state machine (also used by the JSON-array path) ---

// a2gemBlock accumulates one Anthropic content block. Text blocks stream
// out immediately and keep no payload; tool blocks buffer fragments until
// content_block_stop validates them as one complete functionCall.
type a2gemBlock struct {
	kind     string // "text" | "tool"
	toolID   string
	toolName string
	args     strings.Builder
	argsLen  int
}

// a2gemCompleted is one closed, validated tool call awaiting ordered
// release downstream.
type a2gemCompleted struct {
	id   string
	name string
	args json.RawMessage
}

// a2gemEvent is one parsed SSE event: the event name and its data payload.
type a2gemEvent struct {
	name string
	data string
}

// a2gemStream is the shared Anthropic-upstream parse state. Text is never
// retained: handlers emit it immediately. Tool fragments buffer here until
// their block stop validates and releases them in logical index order.
type a2gemStream struct {
	publicModel string
	lim         Limits
	responseID  string
	hasID       bool
	sawStart    bool
	sawDelta    bool
	stopReason  string
	inputBase   int
	creation    int
	read        int
	output      int
	hasInput    bool
	hasOutput   bool
	seenIdx     map[int]bool
	open        map[int]*a2gemBlock
	pending     map[int]a2gemCompleted
	seenToolIDs map[string]bool
	toolCount   int
	totalArgs   int
	frameBytes  int
	done        bool
	maxEmitted  int
	hasEmitted  bool
}

func (s *a2gemStream) reset(publicModel string, lim Limits) {
	*s = a2gemStream{
		publicModel: publicModel,
		lim:         lim,
		seenIdx:     map[int]bool{},
		open:        map[int]*a2gemBlock{},
		pending:     map[int]a2gemCompleted{},
		seenToolIDs: map[string]bool{},
	}
}

func (s *a2gemStream) markEmitted(idx int) {
	if !s.hasEmitted || idx > s.maxEmitted {
		s.maxEmitted = idx
		s.hasEmitted = true
	}
}

func (s *a2gemStream) lowerBlocksText(idx int) bool {
	for oidx := range s.open {
		if oidx < idx {
			return true
		}
	}
	for pidx := range s.pending {
		if pidx < idx {
			return true
		}
	}
	return false
}

// frame renders one non-terminal Gemini GenerateContentResponse object.
func (s *a2gemStream) frame(parts []any) map[string]any {
	if parts == nil {
		parts = []any{}
	}
	candidate := map[string]any{
		"content": map[string]any{"role": "model", "parts": parts},
		"index":   0,
	}
	out := map[string]any{
		"candidates":   []any{candidate},
		"modelVersion": s.publicModel,
	}
	if s.hasID {
		out["responseId"] = s.responseID
	}
	return out
}

// terminal renders the final object: finishReason plus the authoritative
// usage, with no content parts (text streamed earlier; tools released at
// their block stops; nothing is duplicated here).
func (s *a2gemStream) terminal(finish string, usage map[string]any) map[string]any {
	out := s.frame([]any{})
	out["candidates"].([]any)[0].(map[string]any)["finishReason"] = finish
	out["usageMetadata"] = usage
	return out
}

// run reads Anthropic SSE from r, dispatching complete events to the core
// state machine. emit renders one downstream object; finalize closes the
// downstream framing after the terminal object (a no-op for SSE, `]` for
// the JSON array). It returns nil promptly after the terminal
// message_stop; truncation is an error with no success marker, and a
// downstream write failure stops upstream reads immediately.
func (s *a2gemStream) run(r io.Reader, emit func(map[string]any) *RouterError, finalize func() *RouterError) *RouterError {
	br := bufio.NewReaderSize(r, 64*1024)
	var eventName string
	var dataLines []string
	dispatch := func() (bool, *RouterError) {
		ev := a2gemEvent{name: eventName, data: strings.Join(dataLines, "\n")}
		eventName = ""
		dataLines = nil
		s.frameBytes = 0
		return s.handleEvent(ev, emit)
	}
	for {
		line, err := readLineBounded(br, s.lim.MaxFrameBytes)
		if err != nil {
			if err == io.EOF {
				if len(dataLines) > 0 || eventName != "" {
					done, rerr := dispatch()
					if rerr != nil {
						return rerr
					}
					if done {
						return finalize()
					}
				}
				if s.done {
					return nil
				}
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream ended without completion"}
			}
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: err.Error()}
		}
		s.frameBytes += len(line) + 1
		if s.frameBytes > s.lim.MaxFrameBytes {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream SSE frame exceeds the size bound"}
		}
		if line == "" {
			if eventName == "" && len(dataLines) == 0 {
				// A blank, comment-only or leading frame carries no event:
				// drop it and restart frame accounting so keepalives never
				// accumulate toward the frame bound.
				s.frameBytes = 0
				continue
			}
			done, rerr := dispatch()
			if rerr != nil {
				return rerr
			}
			if done {
				return finalize()
			}
			continue
		}
		if strings.HasPrefix(line, ":") {
			continue // SSE comment / keepalive
		}
		name, value, _ := strings.Cut(line, ":")
		value = strings.TrimPrefix(value, " ")
		switch name {
		case "event":
			eventName = value
		case "data":
			dataLines = append(dataLines, value)
		default:
			// Unknown SSE field names are framing, not semantics; ignore.
		}
	}
}
