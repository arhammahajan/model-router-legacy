// Gemini -> Responses streaming, part two: content-part handling, delta
// emission and terminal rendering for the shared g2rStreamState. See
// gemini_to_responses_stream.go for the chunk lifecycle.
package protocol

import (
	"encoding/json"
	"fmt"
	"io"
	"strings"
)

// handleParts validates one candidate content and emits Responses deltas
// immediately in parts order. Empty text parts are parsed (never dropped)
// and contribute no characters.
func (s *g2rStreamState) handleParts(raw json.RawMessage, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what)}
	}
	content, rerr := responsesStrictObject(raw, map[string]bool{
		"role": true, "parts": true,
	}, "chunk.candidates[0].content")
	if rerr != nil {
		return rerr
	}
	if rawRole, ok := content["role"]; ok && !isNull(rawRole) {
		var role string
		if err := json.Unmarshal(rawRole, &role); err != nil || (role != "model" && role != "assistant") {
			return bad
		}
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
		// Part.data is a oneof union: at most one content payload may be
		// set per part. Multiple payloads are malformed upstream data.
		payloads := 0
		for _, k := range []string{"text", "inlineData", "fileData", "functionCall",
			"functionResponse", "executableCode", "codeExecutionResult"} {
			if rawV, ok := part[k]; ok && !isNull(rawV) {
				payloads++
			}
		}
		if payloads > 1 {
			return bad
		}
		if rawT, ok := part["thought"]; ok && !isNull(rawT) {
			var b bool
			if err := json.Unmarshal(rawT, &b); err != nil {
				return bad
			}
			if b {
				return unrepresentable(fmt.Sprintf("chunk.candidates[0].content.parts[%d].thought", pi))
			}
		}
		for _, k := range []string{"thoughtSignature", "inlineData", "fileData", "executableCode",
			"codeExecutionResult", "toolCall", "toolResponse", "mediaResolution", "videoMetadata",
			"partMetadata", "mediaProcessing", "functionResponse"} {
			if rawV, ok := part[k]; ok && !isNull(rawV) {
				return unrepresentable(fmt.Sprintf("chunk.candidates[0].content.parts[%d].%s", pi, k))
			}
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

// emitText accumulates text under the aggregate retention bound and emits
// the output_text delta immediately. The terminal response repeats the full
// text, so unbounded retention would be unbounded buffering.
func (s *g2rStreamState) emitText(t string, w io.Writer, flush func()) *RouterError {
	if s.textLen+len(t) > s.limits.MaxStreamArgsChars ||
		s.textLen+s.totalArgs+len(t) > s.limits.MaxStreamArgsChars {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream response text exceeds the size bound"}
	}
	if s.textIdx < 0 {
		if s.nextIdx >= s.limits.MaxStreamBlocks {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream exceeds the content block bound"}
		}
		if rerr := s.ensureStarted(w, flush); rerr != nil {
			return rerr
		}
		s.textIdx = s.nextIdx
		s.nextIdx++
		if rerr := s.writeEvent(w, flush, "response.output_item.added", map[string]any{
			"output_index": s.textIdx,
			"item": map[string]any{
				"type": "message", "id": s.msgID,
				"status": "in_progress", "role": "assistant", "content": []any{},
			},
		}); rerr != nil {
			return rerr
		}
		if rerr := s.writeEvent(w, flush, "response.content_part.added", map[string]any{
			"item_id": s.msgID, "output_index": s.textIdx, "content_index": 0,
			"part": map[string]any{
				"type": "output_text", "text": "",
				"annotations": []any{}, "logprobs": []any{},
			},
		}); rerr != nil {
			return rerr
		}
	}
	s.text.WriteString(t)
	s.textLen += len(t)
	return s.writeEvent(w, flush, "response.output_text.delta", map[string]any{
		"item_id": s.msgID, "output_index": s.textIdx, "content_index": 0,
		"delta": t, "logprobs": []any{},
	})
}

// handleStreamCall validates one streamed functionCall (complete args only)
// and emits the function_call identity plus the args delta immediately.
func (s *g2rStreamState) handleStreamCall(raw json.RawMessage, pi int, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what)}
	}
	fc, rerr := responsesStrictObject(raw, map[string]bool{
		"name": true, "args": true, "id": true,
		"partialArgs": true, "willContinue": true, "thoughtSignature": true,
	}, fmt.Sprintf("chunk.candidates[0].content.parts[%d].functionCall", pi))
	if rerr != nil {
		return rerr
	}
	if rawPA, ok := fc["partialArgs"]; ok && !isNull(rawPA) {
		var arr []json.RawMessage
		if err := json.Unmarshal(rawPA, &arr); err != nil || len(arr) > 0 {
			return unrepresentable(fmt.Sprintf("chunk.candidates[0].content.parts[%d].functionCall.partialArgs", pi))
		}
	}
	if rawWC, ok := fc["willContinue"]; ok && !isNull(rawWC) {
		var b bool
		if err := json.Unmarshal(rawWC, &b); err != nil {
			return bad
		}
		if b {
			return unrepresentable(fmt.Sprintf("chunk.candidates[0].content.parts[%d].functionCall.willContinue", pi))
		}
	}
	if rawTS, ok := fc["thoughtSignature"]; ok && !isNull(rawTS) {
		return unrepresentable(fmt.Sprintf("chunk.candidates[0].content.parts[%d].functionCall.thoughtSignature", pi))
	}
	var name string
	if rawN, ok := fc["name"]; !ok || json.Unmarshal(rawN, &name) != nil || strings.TrimSpace(name) == "" {
		return bad
	}
	if err := validateToolName(name); err != nil {
		return bad
	}
	var key, callID string
	if rawID, ok := fc["id"]; ok && !isNull(rawID) {
		var id string
		if err := json.Unmarshal(rawID, &id); err != nil || strings.TrimSpace(id) == "" {
			return bad
		}
		// Call IDs are opaque provider handles, never tool names:
		// preserve any bounded nonempty string exactly.
		if err := validateCallID(id, s.limits); err != nil {
			return bad
		}
		callID = id
		key = "id:" + id
	} else {
		// Router-owned compatibility identity, scoped to this stream.
		// Future chunks are unpredictable, so later collisions with a
		// supplied id fail closed at arrival; the suffix loop below
		// only avoids ids already seen.
		key = fmt.Sprintf("compat:%d", len(s.slotOrder))
	}
	args := "{}"
	if rawArgs, ok := fc["args"]; ok && !isNull(rawArgs) {
		compacted, rerr := g2cCompactArgsObject(
			fmt.Sprintf("chunk.candidates[0].content.parts[%d].functionCall.args", pi), rawArgs, s.limits)
		if rerr != nil {
			return rerr
		}
		args = string(compacted)
	}
	// The args object is always emitted exactly once below (even the empty
	// object, so downstream arguments reassemble to valid JSON), and its
	// bytes always count toward the bounds — even "{}".
	if len(args) > s.limits.MaxArgsChars || s.totalArgs+len(args) > s.limits.MaxStreamArgsChars {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
	}
	if _, dup := s.slots[key]; dup {
		// Standard calls are complete objects arriving once; a repeated
		// call part restates an identity and contradicts the stream.
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting tool call identities"}
	}
	if len(s.slots) >= s.limits.MaxToolCalls {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
	}
	if strings.HasPrefix(key, "id:") {
		for _, other := range s.slots {
			if other.callID == callID {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
		}
	} else {
		callID = fmt.Sprintf("g2r-call-%d", len(s.slotOrder))
		// Avoid ids already seen in this stream. A later supplied id
		// colliding with a minted one fails closed at arrival (the
		// supplied branch above); no claim about future chunks is made.
		for dup := true; dup; {
			dup = false
			for _, other := range s.slots {
				if other.callID == callID {
					dup = true
					break
				}
			}
			if dup {
				callID += "_r"
			}
		}
	}
	if s.nextIdx >= s.limits.MaxStreamBlocks {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream exceeds the content block bound"}
	}
	slot := &g2rStreamCall{fcID: newResponsesID("fc"), callID: callID, name: name}
	slot.outIdx = s.nextIdx
	s.nextIdx++
	s.slots[key] = slot
	s.slotOrder = append(s.slotOrder, key)
	if rerr := s.ensureStarted(w, flush); rerr != nil {
		return rerr
	}
	slot.emitted = true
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
	slot.args.WriteString(args)
	s.totalArgs += len(args)
	return s.writeEvent(w, flush, "response.function_call_arguments.delta", map[string]any{
		"item_id": slot.fcID, "output_index": slot.outIdx, "delta": args,
	})
}

// writeTerminal emits the Responses done events plus the single terminal
// event carrying the fully reconstructed output. Callers invoke it exactly
// once at the framing-distinct protocol terminal; truncation paths never
// call it.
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
	// Ensure the stream committed even for empty generations: an empty
	// completion still needs its lifecycle events.
	if rerr := s.ensureStarted(w, flush); rerr != nil {
		return rerr
	}
	itemStatus := "completed"
	if s.status == "incomplete" {
		itemStatus = "incomplete"
	}
	output := []any{}
	var order []int
	if s.textIdx >= 0 {
		order = append(order, s.textIdx)
	}
	for _, key := range s.slotOrder {
		slot := s.slots[key]
		if slot.emitted {
			order = append(order, slot.outIdx)
		}
	}
	for i := 1; i < len(order); i++ {
		for j := i; j > 0 && order[j] < order[j-1]; j-- {
			order[j], order[j-1] = order[j-1], order[j]
		}
	}
	// Output indices must be unique across text and tools; a collision
	// means an allocator bug and must never silently drop a tool.
	seenIdx := map[int]bool{}
	for _, idx := range order {
		if seenIdx[idx] {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		seenIdx[idx] = true
	}
	byKey := map[int]*g2rStreamCall{}
	for _, key := range s.slotOrder {
		slot := s.slots[key]
		if slot.emitted {
			if _, dup := byKey[slot.outIdx]; dup {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
			}
			byKey[slot.outIdx] = slot
		}
	}
	fullText := s.text.String()
	for _, idx := range order {
		if s.textIdx >= 0 && idx == s.textIdx {
			if rerr := s.writeEvent(w, flush, "response.output_text.done", map[string]any{
				"item_id": s.msgID, "output_index": s.textIdx, "content_index": 0,
				"text": fullText, "logprobs": []any{},
			}); rerr != nil {
				return rerr
			}
			if rerr := s.writeEvent(w, flush, "response.content_part.done", map[string]any{
				"item_id": s.msgID, "output_index": s.textIdx, "content_index": 0,
				"part": map[string]any{
					"type": "output_text", "text": fullText,
					"annotations": []any{}, "logprobs": []any{},
				},
			}); rerr != nil {
				return rerr
			}
			if rerr := s.writeEvent(w, flush, "response.output_item.done", map[string]any{
				"output_index": s.textIdx,
				"item": map[string]any{
					"type": "message", "id": s.msgID,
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
				"type": "message", "id": s.msgID,
				"status": itemStatus, "role": "assistant",
				"content": []any{map[string]any{
					"type": "output_text", "text": fullText,
					"annotations": []any{}, "logprobs": []any{},
				}},
			})
			continue
		}
		slot := byKey[idx]
		if slot == nil {
			continue
		}
		args := slot.finalArgs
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
	// Mirror the JSON path: a calls-only turn emits just the function_call
	// items, while an empty turn still emits one empty message item.
	if len(output) == 0 {
		output = append(output, map[string]any{
			"type": "message", "id": s.msgID,
			"status": itemStatus, "role": "assistant", "content": []any{},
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
