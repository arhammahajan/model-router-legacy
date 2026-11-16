// Gemini JSON-array -> Chat streaming. Upstream framing: a pretty-printed
// JSON array streamed incrementally (`[{` ... elements separated by a bare
// `,` ... `]`), one GenerateContentResponse object per element. The parser
// below splits elements incrementally with brace-depth and string tracking,
// bounding each element to MaxFrameBytes without decoding the whole array
// into memory. The protocol terminal is the closing `]` after the
// finishReason element: only then is the Chat terminal plus `[DONE]`
// emitted. EOF before `]` is truncation and fails without a success marker.
package protocol

import (
	"bufio"
	"io"
)

// GeminiToChatJSONArrayTranslator converts a Gemini streamGenerateContent
// JSON-array stream (default framing, no ?alt=sse) into Chat Completions
// SSE chunks.
type GeminiToChatJSONArrayTranslator struct {
	PublicModel  string
	IncludeUsage bool
	Limits       Limits
}

// Translate reads the JSON array from r and writes Chat SSE chunks to w,
// calling flush after each frame. It returns after the closing bracket
// without requiring EOF; bytes after `]` belong to the next generation and
// are left unread.
func (t *GeminiToChatJSONArrayTranslator) Translate(r io.Reader, w io.Writer, flush func()) *RouterError {
	s := newG2CStreamState(t.PublicModel, t.IncludeUsage, t.Limits)
	br := bufio.NewReaderSize(r, 64*1024)
	elem, rerr := g2cReadArrayElement(br, t.Limits, true)
	if rerr != nil {
		return rerr
	}
	_ = elem // first call validates/consumes `[`; elements follow below.
	for {
		data, closed, rerr := g2cNextArrayElement(br, t.Limits)
		if rerr != nil {
			return rerr
		}
		if data == nil && closed {
			// Bare closing bracket: the framing-distinct terminal. The
			// finishReason element must already have been handled.
			if !s.sawFinish {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream ended without completion"}
			}
			if rerr := s.emitTerminal(w, flush); rerr != nil {
				return rerr
			}
			return nil
		}
		isTerminal, rerr := s.handleChunk(data, w, flush)
		if rerr != nil {
			return rerr
		}
		if closed {
			// Closing bracket right after the element: the element must
			// have carried the finishReason.
			if !isTerminal && !s.sawFinish {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream ended without completion"}
			}
			if !s.sawFinish {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream ended without completion"}
			}
			if rerr := s.emitTerminal(w, flush); rerr != nil {
				return rerr
			}
			return nil
		}
		if isTerminal {
			// Finish element seen; the closing bracket must still arrive.
			// The next iteration requires `]` (or `,` then `]`); any
			// further element fails in handleChunk via sawFinish.
		}
	}
}

// g2cReadArrayElement consumes the opening `[` of the streamed array. It
// exists to make the empty-array and missing-bracket failures explicit at
// the framing layer before any chunk handling.
func g2cReadArrayElement(br *bufio.Reader, lim Limits, first bool) ([]byte, *RouterError) {
	_ = first
	if err := g2cExpectByte(br, '['); err != nil {
		return nil, err
	}
	return nil, nil
}

// g2cNextArrayElement reads one array element plus its terminator. It
// returns the element bytes and whether the array closed after it
// (`,` => false, `]` => true). EOF anywhere before the close is truncation.
func g2cNextArrayElement(br *bufio.Reader, lim Limits) ([]byte, bool, *RouterError) {
	trunc := &RouterError{Status: 502, Code: CodeUpstreamBad,
		Msg: "Upstream stream ended without completion"}
	// Skip whitespace between elements.
	for {
		b, err := br.ReadByte()
		if err != nil {
			return nil, false, trunc
		}
		if b == ' ' || b == '\n' || b == '\r' || b == '\t' {
			continue
		}
		if b == ']' {
			// Bare close with no element: `[]`, or whitespace then `]`
			// after a `,`-terminated element. The caller checks sawFinish.
			return nil, true, nil
		}
		if b == '{' {
			elem, rerr := g2cReadObject(br, lim, b)
			if rerr != nil {
				return nil, false, rerr
			}
			// Element terminator determines framing terminal.
			for {
				nb, err := br.ReadByte()
				if err != nil {
					return nil, false, trunc
				}
				if nb == ' ' || nb == '\n' || nb == '\r' || nb == '\t' {
					continue
				}
				if nb == ',' {
					return elem, false, nil
				}
				if nb == ']' {
					return elem, true, nil
				}
				return nil, false, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned an invalid response"}
			}
		}
		return nil, false, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned an invalid response"}
	}
}

// g2cReadObject accumulates one brace-balanced JSON object starting with
// the already-consumed opening byte, bounded to MaxFrameBytes. Strings and
// escapes are tracked so braces inside strings never affect depth.
func g2cReadObject(br *bufio.Reader, lim Limits, open byte) ([]byte, *RouterError) {
	buf := make([]byte, 0, 4096)
	buf = append(buf, open)
	depth := 1
	inString := false
	escaped := false
	for {
		if len(buf) > lim.MaxFrameBytes {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream SSE frame exceeds the size bound"}
		}
		b, err := br.ReadByte()
		if err != nil {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream ended without completion"}
		}
		buf = append(buf, b)
		if inString {
			if escaped {
				escaped = false
			} else if b == '\\' {
				escaped = true
			} else if b == '"' {
				inString = false
			}
			continue
		}
		switch b {
		case '"':
			inString = true
		case '{', '[':
			depth++
		case '}', ']':
			depth--
			if depth == 0 {
				return buf, nil
			}
			if depth < 0 {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned an invalid response"}
			}
		}
	}
}

// g2cExpectByte skips JSON whitespace and requires the next byte to match.
func g2cExpectByte(br *bufio.Reader, want byte) *RouterError {
	for {
		b, err := br.ReadByte()
		if err != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream ended without completion"}
		}
		if b == ' ' || b == '\n' || b == '\r' || b == '\t' {
			continue
		}
		if b != want {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned an invalid response"}
		}
		return nil
	}
}
