// Canonical Response IR: SSE framing with preserved event metadata.
//
// Framing is transport shape, not semantics: this file splits a Server-
// Sent Events byte stream into typed frames and bounds them. It never
// interprets payloads. In particular:
//
//   - The SSE `event:` field is preserved in the typed Frame. Existing
//     translators prove it is semantic, not ignorable metadata:
//     Anthropic->Chat requires a nonempty event name matching the body
//     type (a2rCheckEnvelopeType / handleEvent), and Responses->Chat
//     fails a frame whose event name contradicts its body type. A
//     framing layer that throws the event away regresses those proven
//     guards, so the SOURCE decoder checks event/type/lifecycle
//     coherence; framing only carries the name, bounded by the frame
//     bound like every other framing byte.
//   - `[DONE]` is Chat termination ONLY, not a universal terminal. A
//     Responses upstream `[DONE]` without a valid terminal is a
//     truncation (chat_responses_stream.go); a Gemini upstream `[DONE]`
//     before the finish chunk is a truncation (gemini_to_chat_stream_sse.go);
//     Anthropic has no `[DONE]` (message_stop terminates). Framing
//     therefore passes `[DONE]` through as ordinary data; each source
//     decoder decides what it means.
//   - Empty ping / event-only / comment / keepalive handling stays
//     source-specific: framing returns event-only frames (e.g.
//     `event: ping` with no data) and lets the source decoder ignore or
//     reject them per its contract. Pure comments and blank keepalives
//     are skipped without accumulating toward the frame bound, matching
//     all four existing translators.
//   - Clean EOF is a truncation for SSE: every SSE dialect terminates
//     semantically (finish chunk, message_stop, response.completed,
//     Chat [DONE]), never by connection close. EOF before the source
//     terminal is reported here so the pipeline fails instead of
//     emitting a synthetic success.
//
// JSON-array streaming (Gemini) stays source-owned for now: array
// element boundaries require JSON-balanced reads coupled to Gemini
// candidate semantics, and the existing Gemini translators already own
// that framing. A shared array reader arrives with the Gemini source
// migration unit, not here.
package protocol

import (
	"bufio"
	"io"
	"strings"
)

// Frame is one typed SSE frame: the coalesced data payload plus the
// frame's event name. HasEvent distinguishes "event: present" from
// "no event field" so source decoders can enforce their own
// event-required vs data-only contracts. Neither field is interpreted
// here.
type Frame struct {
	Event    string
	HasEvent bool
	Data     string
}

// SSEFrameReader pulls one typed framing frame at a time from r under
// lim.MaxFrameBytes, with no goroutines. For SSE it returns one frame
// per blank-line-terminated event block (coalescing multi-line data
// fields with "\n", skipping comments and keepalives); the caller must
// not expect EOF after a semantic terminal, and bytes after it belong
// to the next generation. Downstream write failure stops upstream
// reads immediately: callers check the write result before calling
// Next again.
type SSEFrameReader struct {
	br  *bufio.Reader
	lim Limits
}

// NewSSEFrameReader creates the framing reader for one stream.
func NewSSEFrameReader(r io.Reader, lim Limits) *SSEFrameReader {
	return &SSEFrameReader{br: bufio.NewReaderSize(r, 64*1024), lim: lim}
}

func frameBoundExceeded() *RouterError {
	return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream SSE frame exceeds the size bound"}
}

func frameTruncated() *RouterError {
	return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream ended without completion"}
}

// readFrameLine reads one \n-terminated line bounded by max total bytes
// (including the newline). It reports (line, eof) where eof means the
// reader ended cleanly at a line boundary.
func readFrameLine(br *bufio.Reader, max int) (string, bool, *RouterError) {
	var sb strings.Builder
	for {
		c, err := br.ReadByte()
		if err != nil {
			if sb.Len() == 0 {
				return "", true, nil
			}
			return "", false, frameTruncated()
		}
		if sb.Len()+1 > max {
			return "", false, frameBoundExceeded()
		}
		if c == '\n' {
			s := sb.String()
			return strings.TrimSuffix(s, "\r"), false, nil
		}
		sb.WriteByte(c)
	}
}

// Next returns the next typed frame. Truncation (EOF with no framing
// terminal, mid-frame EOF) is a 502 naming the failure; a bare framing
// violation (oversize frame) is a 502 naming the framing. EOF always
// errors: SSE streams terminate semantically, never by close. Calling
// Next after an error keeps erroring; the reader has no terminal state
// to advance past.
func (f *SSEFrameReader) Next() (Frame, *RouterError) {
	var event string
	var hasEvent bool
	var dataLines []string
	frameBytes := 0
	for {
		line, eof, rerr := readFrameLine(f.br, f.lim.MaxFrameBytes)
		if rerr != nil {
			return Frame{}, rerr
		}
		if eof {
			// Clean EOF ends no SSE frame: without a semantic
			// terminal this is truncation, never success.
			return Frame{}, frameTruncated()
		}
		frameBytes += len(line) + 1
		if frameBytes > f.lim.MaxFrameBytes {
			return Frame{}, frameBoundExceeded()
		}
		if line == "" {
			if !hasEvent && len(dataLines) == 0 {
				// Blank, comment-only, or leading frame: drop
				// and restart accounting so keepalives never
				// accumulate toward the bound.
				frameBytes = 0
				continue
			}
			break
		}
		if strings.HasPrefix(line, ":") {
			continue // SSE comment / keepalive
		}
		name, value, _ := strings.Cut(line, ":")
		value = strings.TrimPrefix(value, " ")
		switch name {
		case "event":
			// Last event field wins per SSE dispatch semantics.
			event, hasEvent = value, true
		case "data":
			dataLines = append(dataLines, value)
		default:
			// Unknown SSE field names are framing, not
			// semantics, and stay ignored here; the event
			// name above is preserved for the source
			// decoder, which owns all semantic checks.
		}
	}
	return Frame{Event: event, HasEvent: hasEvent, Data: strings.Join(dataLines, "\n")}, nil
}
