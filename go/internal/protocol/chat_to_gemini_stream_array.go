// Chat -> Gemini JSON-array streaming: the same shared upstream state
// machine as ChatToGeminiSSETranslator (see chat_to_gemini_stream.go for
// the event/state contract), framed incrementally as one JSON array:
//
//	`[` object (` ,` object)* `]`
//
// Frames are written through without ever buffering the whole generation:
// the `[` prefix rides on the first object, `,\r\n` separates later
// objects, and `]` closes the array after a valid [DONE]. A stream that
// fails before any frame writes nothing (an ordinary 502, never a partial
// array); a failure after the first frame terminates without `]`, so the
// client detects truncation instead of reading a manufactured success.
package protocol

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"strings"
)

// ChatToGeminiJSONArrayTranslator converts a Chat SSE stream into a
// Gemini streamGenerateContent JSON array, written incrementally. It
// enforces the same typed stream state machine and buffer bounds as the
// SSE translator: terminal output only after finish_reason, authoritative
// usage and [DONE]; text deltas flush immediately; complete functionCalls
// render once in the terminal object.
type ChatToGeminiJSONArrayTranslator struct {
	PublicModel string
	Limits      Limits

	core      c2gemStream
	wroteAny  bool
	wroteDone bool
}

// Translate reads Chat SSE from r and writes the incremental JSON array to
// w, calling flush after each frame. It returns nil promptly after a
// complete terminal sequence (finish_reason, terminal usage, [DONE]) with
// the array closed; EOF is not required after the protocol terminal. Any
// truncation, missing usage, unfinished tool identity, invalid tool
// arguments, duplicate preterminal markers, or unrepresentable event is an
// error with no success marker.
func (t *ChatToGeminiJSONArrayTranslator) Translate(r io.Reader, w io.Writer, flush func()) *RouterError {
	t.core.reset(t.PublicModel, t.Limits)
	t.wroteAny, t.wroteDone = false, false
	br := bufio.NewReaderSize(r, 64*1024)
	var dataLines []string
	emit := func() *RouterError {
		data := strings.Join(dataLines, "\n")
		dataLines = nil
		t.core.frameBytes = 0
		return t.handlePayload(data, w, flush)
	}
	for {
		line, err := readLineBounded(br, t.Limits.MaxFrameBytes)
		if err != nil {
			if err == io.EOF {
				if len(dataLines) > 0 {
					if rerr := emit(); rerr != nil {
						return rerr
					}
				}
				if t.core.done {
					return nil
				}
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream ended without completion"}
			}
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: err.Error()}
		}
		t.core.frameBytes += len(line) + 1
		if t.core.frameBytes > t.Limits.MaxFrameBytes {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream SSE frame exceeds the size bound"}
		}
		if line == "" {
			if len(dataLines) == 0 {
				t.core.frameBytes = 0
				continue
			}
			if rerr := emit(); rerr != nil {
				return rerr
			}
			if t.core.done {
				return nil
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
			// Chat streams carry no event names; framing from a proxy is
			// not part of the translated contract.
		case "data":
			dataLines = append(dataLines, value)
		default:
			// Unknown SSE field names are framing, not semantics; ignore.
		}
	}
}

// writeObject appends one array element with incremental framing: `[` on
// the first object, `,\r\n` before later ones. The encoded element plus its
// framing prefix must fit MaxFrameBytes; oversize elements fail before any
// write, so a failed array never closes with `]`.
func (t *ChatToGeminiJSONArrayTranslator) writeObject(w io.Writer, flush func(), payload map[string]any) *RouterError {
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
	t.core.started = true
	return nil
}

func (t *ChatToGeminiJSONArrayTranslator) handlePayload(data string, w io.Writer, flush func()) *RouterError {
	if data == "[DONE]" {
		payload, rerr := t.core.handleDone()
		if rerr != nil {
			return rerr
		}
		if rerr := t.writeObject(w, flush, payload); rerr != nil {
			return rerr
		}
		var buf bytes.Buffer
		buf.WriteByte(']')
		if _, err := w.Write(buf.Bytes()); err != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
		}
		if flush != nil {
			flush()
		}
		t.wroteDone = true
		return nil
	}
	text, rerr := t.core.handleChunk(data)
	if rerr != nil {
		return rerr
	}
	if text != "" {
		return t.writeObject(w, flush, t.core.frame([]any{map[string]any{"text": text}}, false, ""))
	}
	return nil
}
