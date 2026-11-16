// Gemini -> Responses streaming, part two: content-part handling, delta
// emission and terminal rendering for the shared g2rStreamState. See
// gemini_to_responses_stream.go for the chunk lifecycle.
package protocol

import (
	"encoding/json"
	"fmt"
	"io"
)

// handleParts validates one candidate content and emits Responses deltas
// immediately in parts order. Role validation happens before any write, so
// malformed roles never partially commit. Empty text parts create no item.
func (s *g2rStreamState) handleParts(raw json.RawMessage, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	content, rerr := responsesStrictObject(raw, map[string]bool{
		"role": true, "parts": true,
	}, "chunk.candidates[0].content")
	if rerr != nil {
		return rerr
	}
	if rerr := g2rCheckRole(content, "chunk.candidates[0].content"); rerr != nil {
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
		part, rerr := responsesStrictObject(praw, map[string]bool{
			"text": true, "functionCall": true, "functionResponse": true,
			"thought": true, "thoughtSignature": true, "inlineData": true,
			"fileData": true, "executableCode": true, "codeExecutionResult": true,
			"toolCall": true, "toolResponse": true, "mediaResolution": true,
			"videoMetadata": true, "partMetadata": true, "mediaProcessing": true,
		}, fmt.Sprintf("chunk.candidates[0].content.parts[%d]", pi))
		if rerr != nil {
			return rerr
		}
		if rerr := g2rCheckPartPayloads(part, pi, "chunk.candidates[0].content"); rerr != nil {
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

// g2rMintStreamID returns the first free response-scoped compatibility id,
// skipping every call identity already seen in this stream.
func (s *g2rStreamState) g2rMintStreamID() string {
	for n := 0; ; n++ {
		id := fmt.Sprintf("g2r-call-%d", n)
		if _, dup := s.slots[id]; !dup {
			return id
		}
	}
}

// emitText accumulates text under the aggregate retention bound and emits
// the output_text delta immediately. A new message item starts after any
// function call so interleaved text preserves upstream order.
func (s *g2rStreamState) emitText(t string, w io.Writer, flush func()) *RouterError {
	if s.textTotal+s.totalArgs+len(t) > s.limits.MaxStreamArgsChars {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream response text exceeds the size bound"}
	}
	if s.curMsg == nil {
		if s.nextIdx >= s.limits.MaxStreamBlocks {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream exceeds the content block bound"}
		}
		if rerr := s.ensureStarted(w, flush); rerr != nil {
			return rerr
		}
		msg := &g2rStreamMsg{id: newResponsesID("msg"), outIdx: s.nextIdx}
		s.nextIdx++
		if rerr := s.writeEvent(w, flush, "response.output_item.added", map[string]any{
			"output_index": msg.outIdx,
			"item": map[string]any{
				"type": "message", "id": msg.id,
				"status": "in_progress", "role": "assistant", "content": []any{},
			},
		}); rerr != nil {
			return rerr
		}
		if rerr := s.writeEvent(w, flush, "response.content_part.added", map[string]any{
			"item_id": msg.id, "output_index": msg.outIdx, "content_index": 0,
			"part": map[string]any{
				"type": "output_text", "text": "",
				"annotations": []any{}, "logprobs": []any{},
			},
		}); rerr != nil {
			return rerr
		}
		s.curMsg = msg
		s.order = append(s.order, g2rOrderEntry{msg: msg})
	}
	s.curMsg.text.WriteString(t)
	s.curMsg.textLen += len(t)
	s.textTotal += len(t)
	return s.writeEvent(w, flush, "response.output_text.delta", map[string]any{
		"item_id": s.curMsg.id, "output_index": s.curMsg.outIdx, "content_index": 0,
		"delta": t, "logprobs": []any{},
	})
}

// handleStreamCall validates one streamed functionCall (complete args only)
// and emits the function_call identity plus the args delta immediately.
// The call closes the current text run so later text starts a new message.
func (s *g2rStreamState) handleStreamCall(raw json.RawMessage, pi int, w io.Writer, flush func()) *RouterError {
	name, id, hasID, argsRaw, rerr := g2rParseFunctionCall(raw, pi, s.limits, "chunk.candidates[0].content")
	if rerr != nil {
		return rerr
	}
	callID := id
	args := string(argsRaw)
	// The args object is always emitted exactly once below (even the empty
	// object, so downstream arguments reassemble to valid JSON), and its
	// bytes always count toward the bounds — even "{}".
	if len(args) > s.limits.MaxArgsChars || s.totalArgs+len(args) > s.limits.MaxStreamArgsChars {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
	}
	if !hasID {
		callID = s.g2rMintStreamID()
	}
	if _, dup := s.slots[callID]; dup {
		// Standard calls are complete objects arriving once; a repeated
		// call part restates an identity and contradicts the stream.
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting tool call identities"}
	}
	if len(s.slots) >= s.limits.MaxToolCalls {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
	}
	if s.nextIdx >= s.limits.MaxStreamBlocks {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream exceeds the content block bound"}
	}
	slot := &g2rStreamCall{fcID: newResponsesID("fc"), callID: callID, name: name, args: args, outIdx: s.nextIdx}
	s.nextIdx++
	s.slots[callID] = slot
	s.order = append(s.order, g2rOrderEntry{isCall: true, callID: callID})
	// A call closes the trailing text run: later text starts a new message.
	s.curMsg = nil
	if rerr := s.ensureStarted(w, flush); rerr != nil {
		return rerr
	}
	if rerr := s.writeEvent(w, flush, "response.output_item.added", map[string]any{
		"output_index": slot.outIdx,
		"item": map[string]any{
			"type": "function_call", "id": slot.fcID,
			"call_id": slot.callID, "name": slot.name,
			"arguments": "", "status": "in_progress",
		},
	}); rerr != nil {
		return rerr
	}
	// The args object is emitted exactly once per call, even when it is
	// the empty object: downstream arguments must reassemble to a valid
	// object, never to the empty string.
	s.totalArgs += len(args)
	return s.writeEvent(w, flush, "response.function_call_arguments.delta", map[string]any{
		"item_id": slot.fcID, "output_index": slot.outIdx, "delta": args,
	})
}

// writeTerminal emits the Responses done events plus the single terminal
// event carrying the fully reconstructed output. Callers invoke it exactly
// once at the framing-distinct protocol terminal; truncation paths never
// call it. Items render in upstream order, matching added/delta identities.
func (s *g2rStreamState) writeTerminal(w io.Writer, flush func()) *RouterError {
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
	// still emits a message added/done lifecycle so the terminal output
	// matches observed items.
	if rerr := s.ensureStarted(w, flush); rerr != nil {
		return rerr
	}
	if len(s.order) == 0 {
		if s.nextIdx >= s.limits.MaxStreamBlocks {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream exceeds the content block bound"}
		}
		msg := &g2rStreamMsg{id: newResponsesID("msg"), outIdx: s.nextIdx}
		s.nextIdx++
		if rerr := s.writeEvent(w, flush, "response.output_item.added", map[string]any{
			"output_index": msg.outIdx,
			"item": map[string]any{
				"type": "message", "id": msg.id,
				"status": "in_progress", "role": "assistant", "content": []any{},
			},
		}); rerr != nil {
			return rerr
		}
		s.curMsg = msg
		s.order = append(s.order, g2rOrderEntry{msg: msg})
	}
	itemStatus := "completed"
	if s.status == "incomplete" {
		itemStatus = "incomplete"
	}
	output := make([]any, 0, len(s.order))
	for _, e := range s.order {
		if !e.isCall {
			msg := e.msg
			fullText := msg.text.String()
			if fullText != "" {
				if rerr := s.writeEvent(w, flush, "response.output_text.done", map[string]any{
					"item_id": msg.id, "output_index": msg.outIdx, "content_index": 0,
					"text": fullText, "logprobs": []any{},
				}); rerr != nil {
					return rerr
				}
				if rerr := s.writeEvent(w, flush, "response.content_part.done", map[string]any{
					"item_id": msg.id, "output_index": msg.outIdx, "content_index": 0,
					"part": map[string]any{
						"type": "output_text", "text": fullText,
						"annotations": []any{}, "logprobs": []any{},
					},
				}); rerr != nil {
					return rerr
				}
				if rerr := s.writeEvent(w, flush, "response.output_item.done", map[string]any{
					"output_index": msg.outIdx,
					"item": map[string]any{
						"type": "message", "id": msg.id,
						"status": itemStatus, "role": "assistant",
						"content": []any{map[string]any{
							"type": "output_text", "text": fullText,
							"annotations": []any{}, "logprobs": []any{},
						}},
					},
				}); rerr != nil {
					return rerr
				}
				output = append(output, map[string]any{
					"type": "message", "id": msg.id,
					"status": itemStatus, "role": "assistant",
					"content": []any{map[string]any{
						"type": "output_text", "text": fullText,
						"annotations": []any{}, "logprobs": []any{},
					}},
				})
				continue
			}
			// Empty generation: lifecycle for the single empty message.
			if rerr := s.writeEvent(w, flush, "response.output_item.done", map[string]any{
				"output_index": msg.outIdx,
				"item": map[string]any{
					"type": "message", "id": msg.id,
					"status": itemStatus, "role": "assistant", "content": []any{},
				},
			}); rerr != nil {
				return rerr
			}
			output = append(output, map[string]any{
				"type": "message", "id": msg.id,
				"status": itemStatus, "role": "assistant", "content": []any{},
			})
			continue
		}
		slot, ok := s.slots[e.callID]
		if !ok {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		args := slot.args
		if args == "" {
			args = "{}"
		}
		if rerr := s.writeEvent(w, flush, "response.function_call_arguments.done", map[string]any{
			"item_id": slot.fcID, "output_index": slot.outIdx, "arguments": args,
		}); rerr != nil {
			return rerr
		}
		if rerr := s.writeEvent(w, flush, "response.output_item.done", map[string]any{
			"output_index": slot.outIdx,
			"item": map[string]any{
				"type": "function_call", "id": slot.fcID,
				"call_id": slot.callID, "name": slot.name,
				"arguments": args, "status": itemStatus,
			},
		}); rerr != nil {
			return rerr
		}
		output = append(output, map[string]any{
			"type": "function_call", "id": slot.fcID,
			"call_id": slot.callID, "name": slot.name,
			"arguments": args, "status": itemStatus,
		})
	}
	terminal := "response.completed"
	if s.status == "incomplete" {
		terminal = "response.incomplete"
	}
	if rerr := s.writeEvent(w, flush, terminal, map[string]any{
		"response": s.g2rSkeleton(s.status, s.inGateway, output, s.usage),
	}); rerr != nil {
		return rerr
	}
	s.done = true
	return nil
}
