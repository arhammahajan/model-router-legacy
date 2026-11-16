// Anthropic -> Gemini stream event handlers: the per-event validation
// and state transitions for the shared upstream state machine defined in
// anthropic_to_gemini_stream.go. See that file for the event/state
// contract. Handlers emit downstream objects through the emit callback
// and never buffer a generation.
package protocol

import (
	"encoding/json"
	"fmt"
	"strings"
)

func (s *a2gemStream) handleEvent(ev a2gemEvent, emit func(map[string]any) *RouterError) (bool, *RouterError) {
	if ev.name == "" {
		// Data-only frames carry no event identity and cannot be placed in
		// the state machine.
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream event is missing its event name"}
	}
	switch ev.name {
	case "message_start":
		return false, s.handleStart(ev)
	case "content_block_start":
		return false, s.handleBlockStart(ev, emit)
	case "content_block_delta":
		return false, s.handleBlockDelta(ev, emit)
	case "content_block_stop":
		return false, s.handleBlockStop(ev, emit)
	case "message_delta":
		return false, s.handleMessageDelta(ev)
	case "message_stop":
		return s.handleMessageStop(ev, emit)
	case "ping":
		return false, s.handlePing(ev)
	case "error":
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream reported an error"}
	default:
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stream event %q has no Gemini representation", ev.name)}
	}
}

func (s *a2gemStream) handlePing(ev a2gemEvent) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if ev.data == "" {
		return nil
	}
	var body map[string]json.RawMessage
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		return bad
	}
	top, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{"type": true}, "ping")
	if rerr != nil {
		return rerr
	}
	var typ string
	if rawT, ok := top["type"]; !ok || isNull(rawT) || json.Unmarshal(rawT, &typ) != nil || typ != "ping" {
		return bad
	}
	return nil
}

// emitText order-checks and immediately emits one downstream text object.
func (s *a2gemStream) emitText(idx int, text string, emit func(map[string]any) *RouterError) *RouterError {
	if text == "" {
		return nil
	}
	if s.lowerBlocksText(idx) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream text precedes an incomplete block with no Gemini representation"}
	}
	if rerr := emit(s.frame([]any{map[string]any{"text": text}})); rerr != nil {
		return rerr
	}
	s.markEmitted(idx)
	return nil
}

// release emits closed tool calls in ascending logical index order. A
// closed call waits while any smaller index is still open, so emission
// order always matches content order.
func (s *a2gemStream) release(emit func(map[string]any) *RouterError) *RouterError {
	for {
		best := -1
		for idx := range s.pending {
			if best == -1 || idx < best {
				best = idx
			}
		}
		if best == -1 {
			return nil
		}
		for oidx := range s.open {
			if oidx < best {
				return nil
			}
		}
		c := s.pending[best]
		delete(s.pending, best)
		call := map[string]any{"name": c.name, "args": c.args}
		if c.id != "" {
			call["id"] = c.id
		}
		if rerr := emit(s.frame([]any{map[string]any{"functionCall": call}})); rerr != nil {
			return rerr
		}
		s.markEmitted(best)
	}
}

func (s *a2gemStream) requireStarted() *RouterError {
	if !s.sawStart {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent content before message_start"}
	}
	return nil
}

func (s *a2gemStream) handleStart(ev a2gemEvent) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if s.sawStart {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent a duplicate message_start"}
	}
	if ev.data == "" {
		return bad
	}
	var body map[string]json.RawMessage
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		return bad
	}
	top, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{"type": true, "message": true}, "message_start")
	if rerr != nil {
		return rerr
	}
	var typ string
	if rawT, ok := top["type"]; !ok || isNull(rawT) || json.Unmarshal(rawT, &typ) != nil || typ != "message_start" {
		return bad
	}
	rawMsg, ok := top["message"]
	if !ok || isNull(rawMsg) {
		return bad
	}
	msg, rerr := c2gemStrictObject(rawMsg, map[string]bool{
		"id": true, "type": true, "role": true, "model": true,
		"content": true, "stop_reason": true, "stop_sequence": true, "usage": true,
	}, "message_start.message")
	if rerr != nil {
		return rerr
	}
	rawID, ok := msg["id"]
	if !ok || isNull(rawID) {
		return bad
	}
	var id string
	if err := json.Unmarshal(rawID, &id); err != nil || strings.TrimSpace(id) == "" {
		return bad
	}
	if rawT, ok := msg["type"]; ok && !isNull(rawT) {
		var t string
		if err := json.Unmarshal(rawT, &t); err != nil || t != "message" {
			return bad
		}
	}
	if rawRole, ok := msg["role"]; ok && !isNull(rawRole) {
		var role string
		if err := json.Unmarshal(rawRole, &role); err != nil || role != "assistant" {
			return bad
		}
	}
	if rawModel, ok := msg["model"]; ok && !isNull(rawModel) {
		var m string
		if err := json.Unmarshal(rawModel, &m); err != nil || strings.TrimSpace(m) == "" {
			return bad
		}
	}
	if rawContent, ok := msg["content"]; ok && !isNull(rawContent) {
		var blocks []json.RawMessage
		if err := json.Unmarshal(rawContent, &blocks); err != nil || len(blocks) != 0 {
			return bad
		}
	}
	for _, k := range []string{"stop_reason", "stop_sequence"} {
		if rawS, ok := msg[k]; ok && !isNull(rawS) {
			return bad
		}
	}
	rawUsage, ok := msg["usage"]
	if !ok || isNull(rawUsage) {
		return bad
	}
	usage, rerr := c2gemStrictObject(rawUsage, map[string]bool{
		"input_tokens": true, "output_tokens": true,
		"cache_creation_input_tokens": true, "cache_read_input_tokens": true,
		"cache_creation": true, "output_tokens_details": true,
		"server_tool_use": true, "service_tier": true,
		"speed": true, "inference_geo": true,
	}, "message_start.message.usage")
	if rerr != nil {
		return rerr
	}
	u, rerr := a2gemReadCounters(usage, true, false)
	if rerr != nil {
		return rerr
	}
	if rerr := a2gemRejectBilling(usage, "message_start.message.usage"); rerr != nil {
		return rerr
	}
	s.responseID, s.hasID = id, true
	s.inputBase, s.creation, s.read = u.input, u.creation, u.read
	s.output, s.hasOutput = u.output, u.hasOutput
	// The start output count is informational only: the terminal
	// message_delta carries the cumulative authoritative total, which
	// overwrites this without summing.
	s.hasInput = true
	s.sawStart = true
	return nil
}

func (s *a2gemStream) handleBlockStart(ev a2gemEvent, emit func(map[string]any) *RouterError) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := s.requireStarted(); rerr != nil {
		return rerr
	}
	if s.sawDelta {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent content after message_delta"}
	}
	var body map[string]json.RawMessage
	if ev.data == "" {
		return bad
	}
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		return bad
	}
	top, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{"type": true, "index": true, "content_block": true}, "content_block_start")
	if rerr != nil {
		return rerr
	}
	var typ string
	if rawT, ok := top["type"]; !ok || isNull(rawT) || json.Unmarshal(rawT, &typ) != nil || typ != "content_block_start" {
		return bad
	}
	rawIdx, ok := top["index"]
	if !ok {
		return bad
	}
	idx, rerr := streamIndex(rawIdx)
	if rerr != nil {
		return rerr
	}
	if s.seenIdx[idx] {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream reused a content block index"}
	}
	if s.hasEmitted && idx <= s.maxEmitted {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream reused a content block index"}
	}
	if len(s.seenIdx) >= s.lim.MaxStreamBlocks {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream exceeds the content block bound"}
	}
	if len(s.open) >= maxOpenStreamBlocks {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream exceeds the open block bound"}
	}
	rawCB, ok := top["content_block"]
	if !ok || isNull(rawCB) {
		return bad
	}
	var cbType struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(rawCB, &cbType); err != nil || cbType.Type == "" {
		return bad
	}
	switch cbType.Type {
	case "text":
		cb, rerr := c2gemStrictObject(rawCB, map[string]bool{
			"type": true, "text": true, "citations": true,
		}, "content_block_start.content_block")
		if rerr != nil {
			return rerr
		}
		var text string
		if rawText, ok := cb["text"]; ok && !isNull(rawText) {
			if err := json.Unmarshal(rawText, &text); err != nil {
				return bad
			}
		}
		if rawCit, ok := cb["citations"]; ok && !isNull(rawCit) {
			var cits []json.RawMessage
			if err := json.Unmarshal(rawCit, &cits); err != nil || len(cits) > 0 {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream response feature \"citations\" has no Gemini representation"}
			}
		}
		s.seenIdx[idx] = true
		s.open[idx] = &a2gemBlock{kind: "text"}
		// Initial block text is content, not framing: emit it instead of
		// silently dropping it (after the reorder check).
		return s.emitText(idx, text, emit)
	case "tool_use":
		cb, rerr := c2gemStrictObject(rawCB, map[string]bool{
			"type": true, "id": true, "name": true, "input": true,
		}, "content_block_start.content_block")
		if rerr != nil {
			return rerr
		}
		rawID, okID := cb["id"]
		rawName, okName := cb["name"]
		if !okID || !okName {
			return bad
		}
		var toolID, toolName string
		if err := json.Unmarshal(rawID, &toolID); err != nil {
			return bad
		}
		if err := validateCallID(toolID, s.lim); err != nil {
			return bad
		}
		if err := json.Unmarshal(rawName, &toolName); err != nil {
			return bad
		}
		if rerr := a2gemToolName(toolName); rerr != nil {
			return rerr
		}
		if s.seenToolIDs[toolID] {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting tool call identities"}
		}
		blk := &a2gemBlock{kind: "tool", toolID: toolID, toolName: toolName}
		rawInput, ok := cb["input"]
		if !ok || isNull(rawInput) {
			return bad
		}
		compacted, rerr := compactObject(rawInput)
		if rerr != nil {
			return rerr
		}
		// The primary streaming contract always carries input ({} as the
		// placeholder for deltas to come). A non-empty start carries the
		// whole payload with no deltas to follow; {} seeds nothing so
		// later fragment concatenation stays valid.
		if string(compacted) != "{}" {
			if len(compacted) > s.lim.MaxArgsChars {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
			blk.args.Write(compacted)
			blk.argsLen = len(compacted)
			s.totalArgs += len(compacted)
			if s.totalArgs > s.lim.MaxStreamArgsChars {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
		}
		s.toolCount++
		if s.toolCount > s.lim.MaxToolCalls {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
		}
		s.seenToolIDs[toolID] = true
		s.seenIdx[idx] = true
		s.open[idx] = blk
		return nil
	default:
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", cbType.Type)}
	}
}

func (s *a2gemStream) handleBlockDelta(ev a2gemEvent, emit func(map[string]any) *RouterError) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := s.requireStarted(); rerr != nil {
		return rerr
	}
	if s.sawDelta {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent content after message_delta"}
	}
	var body map[string]json.RawMessage
	if ev.data == "" {
		return bad
	}
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		return bad
	}
	top, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{"type": true, "index": true, "delta": true}, "content_block_delta")
	if rerr != nil {
		return rerr
	}
	var typ string
	if rawT, ok := top["type"]; !ok || isNull(rawT) || json.Unmarshal(rawT, &typ) != nil || typ != "content_block_delta" {
		return bad
	}
	rawIdx, ok := top["index"]
	if !ok {
		return bad
	}
	idx, rerr := streamIndex(rawIdx)
	if rerr != nil {
		return rerr
	}
	blk, ok := s.open[idx]
	if !ok {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent a delta for an unknown block"}
	}
	rawDelta, ok := top["delta"]
	if !ok || isNull(rawDelta) {
		return bad
	}
	var deltaType struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(rawDelta, &deltaType); err != nil || deltaType.Type == "" {
		return bad
	}
	switch deltaType.Type {
	case "text_delta":
		delta, rerr := c2gemStrictObject(rawDelta, map[string]bool{"type": true, "text": true}, "content_block_delta.delta")
		if rerr != nil {
			return rerr
		}
		if blk.kind != "text" {
			return bad
		}
		rawText, ok := delta["text"]
		if !ok || isNull(rawText) {
			return bad
		}
		var text string
		if err := json.Unmarshal(rawText, &text); err != nil {
			return bad
		}
		return s.emitText(idx, text, emit)
	case "input_json_delta":
		delta, rerr := c2gemStrictObject(rawDelta, map[string]bool{"type": true, "partial_json": true}, "content_block_delta.delta")
		if rerr != nil {
			return rerr
		}
		if blk.kind != "tool" {
			return bad
		}
		rawFrag, ok := delta["partial_json"]
		if !ok || isNull(rawFrag) {
			return bad
		}
		var frag string
		if err := json.Unmarshal(rawFrag, &frag); err != nil {
			return bad
		}
		blk.argsLen += len(frag)
		s.totalArgs += len(frag)
		if blk.argsLen > s.lim.MaxArgsChars || s.totalArgs > s.lim.MaxStreamArgsChars {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
		}
		blk.args.WriteString(frag)
		return nil
	default:
		// Thinking, signature and any other delta types have no Gemini
		// representation.
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stream delta %q has no Gemini representation", deltaType.Type)}
	}
}

func (s *a2gemStream) handleBlockStop(ev a2gemEvent, emit func(map[string]any) *RouterError) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := s.requireStarted(); rerr != nil {
		return rerr
	}
	if s.sawDelta {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent content after message_delta"}
	}
	var body map[string]json.RawMessage
	if ev.data == "" {
		return bad
	}
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		return bad
	}
	top, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{"type": true, "index": true}, "content_block_stop")
	if rerr != nil {
		return rerr
	}
	var typ string
	if rawT, ok := top["type"]; !ok || isNull(rawT) || json.Unmarshal(rawT, &typ) != nil || typ != "content_block_stop" {
		return bad
	}
	rawIdx, ok := top["index"]
	if !ok {
		return bad
	}
	idx, rerr := streamIndex(rawIdx)
	if rerr != nil {
		return rerr
	}
	blk, ok := s.open[idx]
	if !ok {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream stopped an unknown block"}
	}
	delete(s.open, idx)
	if blk.kind == "tool" {
		// Validate the reconstructed call: an unfinished or invalid tool
		// stream is a translation failure, never a fabricated completion.
		// Seed plus fragments were counted incrementally; json.Compact
		// never expands so the prechecked bound holds. An empty fragment
		// stream falls back to exactly "{}" (2 bytes), counted once and
		// bounded here before emission.
		raw := blk.args.String()
		fallback := raw == ""
		if fallback {
			raw = "{}"
		}
		compacted, rerr := compactObject(json.RawMessage(raw))
		if rerr != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call is not valid JSON"}
		}
		if len(compacted) > s.lim.MaxArgsChars {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
		}
		if fallback {
			s.totalArgs += len(compacted)
			if s.totalArgs > s.lim.MaxStreamArgsChars {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
		}
		s.pending[idx] = a2gemCompleted{id: blk.toolID, name: blk.toolName, args: compacted}
	}
	return s.release(emit)
}

func (s *a2gemStream) handleMessageDelta(ev a2gemEvent) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := s.requireStarted(); rerr != nil {
		return rerr
	}
	if ev.data == "" {
		return bad
	}
	var body map[string]json.RawMessage
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		return bad
	}
	top, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{"type": true, "delta": true, "usage": true}, "message_delta")
	if rerr != nil {
		return rerr
	}
	var typ string
	if rawT, ok := top["type"]; !ok || isNull(rawT) || json.Unmarshal(rawT, &typ) != nil || typ != "message_delta" {
		return bad
	}
	rawDelta, ok := top["delta"]
	if !ok || isNull(rawDelta) {
		return bad
	}
	delta, rerr := c2gemStrictObject(rawDelta, map[string]bool{"stop_reason": true, "stop_sequence": true}, "message_delta.delta")
	if rerr != nil {
		return rerr
	}
	if rawStop, ok := delta["stop_reason"]; ok && !isNull(rawStop) {
		var stop string
		if err := json.Unmarshal(rawStop, &stop); err != nil {
			return bad
		}
		s.stopReason = stop
		s.sawDelta = true
	}
	if rawSS, ok := delta["stop_sequence"]; ok && !isNull(rawSS) {
		var ss string
		if err := json.Unmarshal(rawSS, &ss); err != nil {
			return bad
		}
	}
	rawUsage, ok := top["usage"]
	if !ok || isNull(rawUsage) {
		return bad
	}
	usage, rerr := c2gemStrictObject(rawUsage, map[string]bool{
		"input_tokens": true, "output_tokens": true,
		"cache_creation_input_tokens": true, "cache_read_input_tokens": true,
		"cache_creation": true, "output_tokens_details": true,
		"server_tool_use": true, "service_tier": true,
		"speed": true, "inference_geo": true,
	}, "message_delta.usage")
	if rerr != nil {
		return rerr
	}
	u, rerr := a2gemReadCounters(usage, false, true)
	if rerr != nil {
		return rerr
	}
	if rerr := a2gemRejectBilling(usage, "message_delta.usage"); rerr != nil {
		return rerr
	}
	// Delta counts are cumulative authoritative totals, never increments:
	// the output count overwrites, and any input components present refresh
	// the start values rather than adding to them.
	if u.hasInput {
		s.inputBase = u.input
		s.hasInput = true
	}
	if u.hasCreation {
		s.creation = u.creation
	}
	if u.hasRead {
		s.read = u.read
	}
	s.output, s.hasOutput = u.output, true
	return nil
}

func (s *a2gemStream) handleMessageStop(ev a2gemEvent, emit func(map[string]any) *RouterError) (bool, *RouterError) {
	if rerr := s.requireStarted(); rerr != nil {
		return false, rerr
	}
	var body map[string]json.RawMessage
	if ev.data == "" {
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	top, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{"type": true}, "message_stop")
	if rerr != nil {
		return false, rerr
	}
	var typ string
	if rawT, ok := top["type"]; !ok || isNull(rawT) || json.Unmarshal(rawT, &typ) != nil || typ != "message_stop" {
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	// Terminal success requires the full accounting: a delta carrying the
	// stop reason and usage, and no unfinished or unreleased blocks.
	if !s.sawDelta || s.stopReason == "" || !s.hasInput || !s.hasOutput {
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream ended without completion"}
	}
	if len(s.open) > 0 || len(s.pending) > 0 {
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream ended with unfinished blocks"}
	}
	finish, rerr := a2gemFinishReason(s.stopReason)
	if rerr != nil {
		return false, rerr
	}
	usage, rerr := a2gemUsageFromScalars(s.inputBase, s.creation, s.read, s.output)
	if rerr != nil {
		return false, rerr
	}
	if rerr := emit(s.terminal(finish, usage)); rerr != nil {
		return false, rerr
	}
	s.done = true
	return true, nil
}
