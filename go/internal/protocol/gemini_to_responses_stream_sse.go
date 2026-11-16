// Gemini SSE -> Responses streaming. Upstream framing: `data: {...}` per
// partial GenerateContentResponse, no `event:`/`id:` fields, no `[DONE]`
// sentinel. The protocol terminal is the finishReason chunk: the translator
// emits the Responses terminal and returns promptly without requiring EOF.
// Truncation (EOF or an upstream `[DONE]` before the finish chunk) fails
// without a success marker. HTTP bodies end at the terminal; trailing bytes
// are ignored by the transport and never treated as a next generation.
package protocol

import (
	"bufio"
	"io"
	"strings"
)

// GeminiToResponsesSSETranslator converts a Gemini streamGenerateContent
// SSE stream (?alt=sse) into Responses API named SSE events.
type GeminiToResponsesSSETranslator struct {
	PublicModel string
	Limits      Limits
}

// Translate reads Gemini SSE from r and writes Responses SSE events to w,
// calling flush after each frame. It returns promptly after the valid
// terminal (finishReason chunk) without requiring EOF. Pre-commit failures
// emit no bytes; post-commit failures emit exactly one response.failed.
func (t *GeminiToResponsesSSETranslator) Translate(r io.Reader, w io.Writer, flush func()) *RouterError {
	s := newG2RStreamState(t.PublicModel, t.Limits)
	br := bufio.NewReaderSize(r, 64*1024)
	var dataLines []string
	frameBytes := 0
	emit := func() (bool, *RouterError) {
		data := strings.Join(dataLines, "\n")
		dataLines = nil
		frameBytes = 0
		if data == "[DONE]" {
			// Gemini SSE carries no [DONE]: an upstream DONE before the
			// finish chunk is a truncation, never a terminal.
			s.failAfterCommit(w, flush)
			return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream ended without completion"}
		}
		if strings.TrimSpace(data) == "" {
			return false, nil
		}
		terminal, rerr := s.handleChunk([]byte(data), w, flush)
		if rerr != nil {
			s.failAfterCommit(w, flush)
			return false, rerr
		}
		return terminal, nil
	}
	for {
		line, err := readLineBounded(br, t.Limits.MaxFrameBytes)
		if err != nil {
			if err == io.EOF {
				if len(dataLines) > 0 {
					if terminal, rerr := emit(); rerr != nil {
						return rerr
					} else if terminal {
						if rerr := s.writeTerminal(w, flush); rerr != nil {
							s.failAfterCommit(w, flush)
							return rerr
						}
						return nil
					}
				}
				s.failAfterCommit(w, flush)
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream ended without completion"}
			}
			s.failAfterCommit(w, flush)
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: err.Error()}
		}
		frameBytes += len(line) + 1
		if frameBytes > t.Limits.MaxFrameBytes {
			s.failAfterCommit(w, flush)
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream SSE frame exceeds the size bound"}
		}
		if line == "" {
			if len(dataLines) == 0 {
				// Blank, comment-only or leading frame: drop and restart
				// accounting so keepalives never accumulate.
				frameBytes = 0
				continue
			}
			terminal, rerr := emit()
			if rerr != nil {
				return rerr
			}
			if terminal {
				// Protocol terminal reached: return without requiring
				// EOF. The HTTP body ends here; trailing bytes are
				// ignored by the transport.
				if rerr := s.writeTerminal(w, flush); rerr != nil {
					s.failAfterCommit(w, flush)
					return rerr
				}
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
			// Gemini streams carry no event names; framing from a proxy is
			// not part of the translated contract.
		case "data":
			dataLines = append(dataLines, value)
		default:
			// Unknown SSE field names are framing, not semantics; ignore.
		}
	}
}
