// Gemini -> Anthropic streaming terminal: closes every open block and
// emits the single terminal message_delta plus message_stop. See
// gemini_to_anthropic_stream.go for the chunk lifecycle.

package protocol

import "io"

// writeTerminal closes every open block in index order, then emits the
// single terminal message_delta with the authoritative accounting plus
// message_stop. Callers invoke it exactly once at the framing-distinct
// protocol terminal; truncation paths never call it.
func (s *g2aStreamState) writeTerminal(w io.Writer, flush func()) *RouterError {
	if s.writeFailed {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	if !s.sawFinish {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream ended without completion"}
	}
	if !s.hasUsage {
		// Prompt accounting never arrived: emitting zeros would silently
		// underreport. Fail instead of guessing.
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	// Ensure the stream committed even for empty generations. An empty turn
	// still emits a text block lifecycle so block indexes stay ordered.
	if rerr := s.ensureStarted(w, flush); rerr != nil {
		return rerr
	}
	if len(s.order) == 0 {
		idx, rerr := s.allocIdx()
		if rerr != nil {
			return rerr
		}
		if rerr := s.writeEvent(w, flush, "content_block_start", map[string]any{
			"type": "content_block_start", "index": idx,
			"content_block": map[string]any{"type": "text", "text": ""},
		}); rerr != nil {
			return rerr
		}
		s.order = append(s.order, g2aOrderEntry{msg: &g2aStreamMsg{idx: idx}})
	}
	for _, e := range s.order {
		idx := 0
		if e.isCall {
			slot, ok := s.slots[e.callID]
			if !ok {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
			}
			idx = slot.idx
		} else {
			idx = e.msg.idx
		}
		if rerr := s.writeEvent(w, flush, "content_block_stop", map[string]any{
			"type": "content_block_stop", "index": idx,
		}); rerr != nil {
			return rerr
		}
	}
	stop := s.stop
	anyTools := len(s.slots) > 0
	if anyTools && stop == "end_turn" {
		stop = "tool_use"
	}
	usage := map[string]any{
		"input_tokens": s.usage.input, "output_tokens": s.usage.output,
	}
	if s.usage.cache > 0 {
		usage["cache_read_input_tokens"] = s.usage.cache
	}
	if rerr := s.writeEvent(w, flush, "message_delta", map[string]any{
		"type": "message_delta",
		"delta": map[string]any{
			"stop_reason": stop, "stop_sequence": nil,
		},
		"usage": usage,
	}); rerr != nil {
		return rerr
	}
	if rerr := s.writeEvent(w, flush, "message_stop", map[string]any{"type": "message_stop"}); rerr != nil {
		return rerr
	}
	s.done = true
	return nil
}
