// Anthropic -> Gemini JSON-array streaming: the same shared upstream
// state machine as AnthropicToGeminiSSETranslator (see
// anthropic_to_gemini_stream.go for the event/state contract), framed
// incrementally as one JSON array:
//
//	`[` object (` ,` object)* `]`
//
// Frames are written through without ever buffering the whole generation:
// the `[` prefix rides on the first object, `,\r\n` separates later
// objects, and `]` closes the array after a valid message_stop. A stream
// that fails before any frame writes nothing (an ordinary 502, never a
// partial array); a failure after the first frame terminates without `]`,
// so the client detects truncation instead of reading a manufactured
// success.
package protocol

import (
	"bytes"
	"encoding/json"
	"io"
)

// AnthropicToGeminiJSONArrayTranslator converts an Anthropic SSE stream
// into a Gemini streamGenerateContent JSON array, written incrementally.
// It enforces the same typed stream state machine and buffer bounds as the
// SSE translator: terminal output only after message_stop with the stop
// reason and authoritative usage; text deltas flush immediately; complete
// functionCalls release once in logical index order.
type AnthropicToGeminiJSONArrayTranslator struct {
	PublicModel string
	Limits      Limits

	core     a2gemStream
	wroteAny bool
}

// Translate reads Anthropic SSE from r and writes the incremental JSON
// array to w, calling flush after each frame. It returns nil promptly
// after the complete message_stop with the array closed; EOF is not
// required after the protocol terminal. Any truncation, missing usage,
// unfinished tool identity, invalid tool arguments, duplicate preterminal
// markers, or unrepresentable event is an error with no success marker.
func (t *AnthropicToGeminiJSONArrayTranslator) Translate(r io.Reader, w io.Writer, flush func()) *RouterError {
	t.core.reset(t.PublicModel, t.Limits)
	t.wroteAny = false
	emit := func(payload map[string]any) *RouterError {
		return t.writeObject(w, flush, payload)
	}
	finalize := func() *RouterError {
		var buf bytes.Buffer
		buf.WriteByte(']')
		if _, err := w.Write(buf.Bytes()); err != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
		}
		if flush != nil {
			flush()
		}
		return nil
	}
	return t.core.run(r, emit, finalize)
}

// writeObject appends one array element with incremental framing: `[` on
// the first object, `,\r\n` before later ones. The encoded element plus its
// framing prefix must fit MaxFrameBytes; oversize elements fail before any
// write, so a failed array never closes with `]`.
func (t *AnthropicToGeminiJSONArrayTranslator) writeObject(w io.Writer, flush func(), payload map[string]any) *RouterError {
	data, err := json.Marshal(payload)
	if err != nil {
		return &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream event"}
	}
	prefix := 1
	if t.wroteAny {
		prefix = len(",\r\n")
	}
	if prefix+len(data) > t.core.lim.MaxFrameBytes {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream frame exceeds the size bound"}
	}
	var buf bytes.Buffer
	if !t.wroteAny {
		buf.WriteByte('[')
		t.wroteAny = true
	} else {
		buf.WriteString(",\r\n")
	}
	buf.Write(data)
	if _, err := w.Write(buf.Bytes()); err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	if flush != nil {
		flush()
	}
	return nil
}
