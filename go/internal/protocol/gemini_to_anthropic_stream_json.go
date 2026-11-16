// Gemini JSON-array -> Anthropic streaming. Upstream framing: a
// pretty-printed JSON array streamed incrementally (`[{` ... elements
// separated by a bare `,` ... `]`), one GenerateContentResponse object per
// element. Element splitting reuses the shared neutral Gemini array
// framing helpers (brace-depth and string tracking, bounded per element to
// MaxFrameBytes without decoding the whole array into memory). The
// protocol terminal is the closing `]` after the finishReason element:
// only then is the Anthropic terminal emitted. EOF before `]` is
// truncation and fails without a success marker.
package protocol

import (
	"bufio"
	"io"
)

// GeminiToAnthropicJSONArrayTranslator converts a Gemini
// streamGenerateContent JSON-array stream (default framing, no ?alt=sse)
// into Anthropic Messages named SSE events.
//
// Upstream framing is a JSON array; downstream framing is Anthropic SSE.
type GeminiToAnthropicJSONArrayTranslator struct {
	PublicModel string
	Limits      Limits
}

// Translate reads the JSON array from r and writes Anthropic SSE events to
// w, calling flush after each frame. It returns after the closing bracket
// without requiring EOF. Pre-commit failures emit no bytes; post-commit
// failures emit exactly one typed Anthropic error event. Trailing bytes on
// the same HTTP body after `]` are ignored by the transport (closed) and
// left unread here.
func (t *GeminiToAnthropicJSONArrayTranslator) Translate(r io.Reader, w io.Writer, flush func()) *RouterError {
	s := newG2AStreamState(t.PublicModel, t.Limits)
	br := bufio.NewReaderSize(r, 64*1024)
	elem, rerr := g2cReadArrayElement(br, t.Limits, true)
	if rerr != nil {
		return rerr
	}
	_ = elem // first call validates/consumes `[`; elements follow below.
	// allowBareClose distinguishes the empty array (`[]`, reported as
	// truncation since no finish arrived) from a trailing comma
	// (`[elem,]`, invalid JSON). After a comma-terminated element the next
	// frame must be an element, never a bare close.
	allowBareClose := true
	for {
		data, closed, rerr := g2cNextArrayElement(br, t.Limits, allowBareClose)
		if rerr != nil {
			s.failAfterCommit(w, flush)
			return rerr
		}
		if data == nil && closed {
			// Bare closing bracket: the framing-distinct terminal. The
			// finishReason element must already have been handled.
			if !s.sawFinish {
				s.failAfterCommit(w, flush)
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream ended without completion"}
			}
			if rerr := s.writeTerminal(w, flush); rerr != nil {
				s.failAfterCommit(w, flush)
				return rerr
			}
			return nil
		}
		isTerminal, rerr := s.handleChunk(data, w, flush)
		if rerr != nil {
			s.failAfterCommit(w, flush)
			return rerr
		}
		if closed {
			// Closing bracket right after the element: the element must
			// have carried the finishReason.
			if !isTerminal && !s.sawFinish {
				s.failAfterCommit(w, flush)
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream ended without completion"}
			}
			if !s.sawFinish {
				s.failAfterCommit(w, flush)
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream ended without completion"}
			}
			if rerr := s.writeTerminal(w, flush); rerr != nil {
				s.failAfterCommit(w, flush)
				return rerr
			}
			return nil
		}
		if isTerminal {
			// Finish element seen; the closing bracket must still arrive.
			// The next iteration requires `]` (or `,` then `]`); any
			// further element fails in handleChunk via sawFinish.
		}
		// A comma-terminated element was consumed: the next frame must
		// be another element, never a bare close (trailing commas are
		// invalid JSON and never complete the stream).
		allowBareClose = false
	}
}
