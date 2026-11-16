// Anthropic upstream -> Responses terminal: message_stop, ping, and error
// validation plus terminal rendering.
//
// Every event body must carry a matching nonempty type against its SSE name
// (https://platform.claude.com/en/docs/en/build-with-claude/streaming).
// Contradictions and unknown terminal members fail closed with 502 and no
// success marker; model, text, and error bytes are never echoed. A valid
// terminal returns promptly with no EOF required and emits no second
// failure after a completed generation.
package protocol

import (
	"encoding/json"
	"io"
	"strings"
)

func (t *AnthropicToResponsesSSETranslator) a2rHandlePing(ev sseEvent) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if strings.TrimSpace(ev.data) == "" {
		return nil
	}
	var body map[string]json.RawMessage
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		return bad
	}
	if _, rerr := strictObject(mustRaw(body), map[string]bool{"type": true}, "ping"); rerr != nil {
		return rerr
	}
	return a2rCheckEnvelopeType(body, "ping")
}

func (t *AnthropicToResponsesSSETranslator) a2rHandleUpstreamError(ev sseEvent, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if strings.TrimSpace(ev.data) == "" {
		t.a2rFailAfterCommit(w, flush)
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream reported an error"}
	}
	var body map[string]json.RawMessage
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		t.a2rFailAfterCommit(w, flush)
		return bad
	}
	if _, rerr := strictObject(mustRaw(body), map[string]bool{"type": true, "error": true}, "error"); rerr != nil {
		t.a2rFailAfterCommit(w, flush)
		return rerr
	}
	if rerr := a2rCheckEnvelopeType(body, "error"); rerr != nil {
		t.a2rFailAfterCommit(w, flush)
		return rerr
	}
	t.a2rFailAfterCommit(w, flush)
	return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream reported an error"}
}

func (t *AnthropicToResponsesSSETranslator) a2rHandleMessageStop(ev sseEvent, w io.Writer, flush func()) *RouterError {
	if rerr := t.a2rRequireStarted(); rerr != nil {
		return rerr
	}
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	failTerminal := func() *RouterError {
		t.a2rFailAfterCommit(w, flush)
		return bad
	}
	if strings.TrimSpace(ev.data) == "" {
		return failTerminal()
	}
	var body map[string]json.RawMessage
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		return failTerminal()
	}
	if _, rerr := strictObject(mustRaw(body), map[string]bool{"type": true}, "message_stop"); rerr != nil {
		t.a2rFailAfterCommit(w, flush)
		return rerr
	}
	if rerr := a2rCheckEnvelopeType(body, "message_stop"); rerr != nil {
		t.a2rFailAfterCommit(w, flush)
		return rerr
	}
	// Terminal success requires the full accounting: a start with usage, a
	// delta carrying the stop reason and usage, and no unfinished blocks.
	if !t.sawDelta || t.stopReason == "" || !t.inputSeen || !t.outputSeen {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream ended without completion"}
	}
	if len(t.blocks) > 0 {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream ended with unfinished blocks"}
	}
	status, incomplete, rerr := a2rResponsesStatus(t.stopReason)
	if rerr != nil {
		t.a2rFailAfterCommit(w, flush)
		return rerr
	}
	toolSeen := false
	for _, blk := range t.byOut {
		if blk.kind != "tool_use" {
			continue
		}
		toolSeen = true
		raw := blk.args.String()
		if raw == "" {
			raw = "{}"
		}
		if _, rerr := compactObject(json.RawMessage(raw)); rerr != nil {
			t.a2rFailAfterCommit(w, flush)
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call is not valid JSON"}
		}
	}
	if t.stopReason == "tool_use" && !toolSeen {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned a tool stop with no tool calls"}
	}
	for i := 1; i < len(t.outOrder); i++ {
		for j := i; j > 0 && t.outOrder[j] < t.outOrder[j-1]; j-- {
			t.outOrder[j], t.outOrder[j-1] = t.outOrder[j-1], t.outOrder[j]
		}
	}
	seenOut := map[int]bool{}
	for _, idx := range t.outOrder {
		if seenOut[idx] {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		seenOut[idx] = true
	}
	if rerr := t.a2rEnsureStarted(w, flush); rerr != nil {
		return rerr
	}
	itemStatus := "completed"
	if status == "incomplete" {
		itemStatus = "incomplete"
	}
	output := []any{}
	for _, idx := range t.outOrder {
		blk := t.byOut[idx]
		if blk == nil {
			continue
		}
		if blk.kind == "text" {
			full := blk.text.String()
			if rerr := t.a2rWriteEvent(w, flush, "response.output_text.done", map[string]any{
				"item_id": blk.msgID, "output_index": idx, "content_index": 0,
				"text": full, "logprobs": []any{},
			}); rerr != nil {
				return rerr
			}
			if rerr := t.a2rWriteEvent(w, flush, "response.content_part.done", map[string]any{
				"item_id": blk.msgID, "output_index": idx, "content_index": 0,
				"part": map[string]any{
					"type": "output_text", "text": full,
					"annotations": []any{}, "logprobs": []any{},
				},
			}); rerr != nil {
				return rerr
			}
			if rerr := t.a2rWriteEvent(w, flush, "response.output_item.done", map[string]any{
				"output_index": idx,
				"item": map[string]any{
					"type": "message", "id": blk.msgID,
					"status": itemStatus, "role": "assistant",
					"content": []any{map[string]any{
						"type": "output_text", "text": full,
						"annotations": []any{}, "logprobs": []any{},
					}},
				},
			}); rerr != nil {
				return rerr
			}
			output = append(output, map[string]any{
				"type": "message", "id": blk.msgID,
				"status": itemStatus, "role": "assistant",
				"content": []any{map[string]any{
					"type": "output_text", "text": full,
					"annotations": []any{}, "logprobs": []any{},
				}},
			})
			continue
		}
		args := blk.args.String()
		if args == "" {
			args = "{}"
		}
		unsent := ""
		if blk.sentLen < len(blk.args.String()) {
			unsent = blk.args.String()[blk.sentLen:]
		}
		if unsent != "" {
			if rerr := t.a2rWriteEvent(w, flush, "response.function_call_arguments.delta", map[string]any{
				"item_id": blk.fcID, "output_index": idx, "delta": unsent,
			}); rerr != nil {
				return rerr
			}
			blk.sentLen = len(blk.args.String())
		}
		if rerr := t.a2rWriteEvent(w, flush, "response.function_call_arguments.done", map[string]any{
			"item_id": blk.fcID, "output_index": idx, "arguments": args,
		}); rerr != nil {
			return rerr
		}
		if rerr := t.a2rWriteEvent(w, flush, "response.output_item.done", map[string]any{
			"output_index": idx,
			"item": map[string]any{
				"type": "function_call", "id": blk.fcID,
				"call_id": blk.toolID, "name": blk.toolName,
				"arguments": args, "status": itemStatus,
			},
		}); rerr != nil {
			return rerr
		}
		output = append(output, map[string]any{
			"type": "function_call", "id": blk.fcID,
			"call_id": blk.toolID, "name": blk.toolName,
			"arguments": args, "status": itemStatus,
		})
	}
	// An empty generation still needs its lifecycle: emit one empty message
	// item so the terminal output is well-formed.
	if len(output) == 0 {
		outIdx, rerr := t.a2rAllocIndex()
		if rerr != nil {
			return rerr
		}
		msgID := newResponsesID("msg")
		if rerr := t.a2rWriteEvent(w, flush, "response.output_item.added", map[string]any{
			"output_index": outIdx,
			"item": map[string]any{
				"type": "message", "id": msgID,
				"status": itemStatus, "role": "assistant", "content": []any{},
			},
		}); rerr != nil {
			return rerr
		}
		if rerr := t.a2rWriteEvent(w, flush, "response.content_part.added", map[string]any{
			"item_id": msgID, "output_index": outIdx, "content_index": 0,
			"part": map[string]any{
				"type": "output_text", "text": "",
				"annotations": []any{}, "logprobs": []any{},
			},
		}); rerr != nil {
			return rerr
		}
		if rerr := t.a2rWriteEvent(w, flush, "response.output_text.done", map[string]any{
			"item_id": msgID, "output_index": outIdx, "content_index": 0,
			"text": "", "logprobs": []any{},
		}); rerr != nil {
			return rerr
		}
		if rerr := t.a2rWriteEvent(w, flush, "response.content_part.done", map[string]any{
			"item_id": msgID, "output_index": outIdx, "content_index": 0,
			"part": map[string]any{
				"type": "output_text", "text": "",
				"annotations": []any{}, "logprobs": []any{},
			},
		}); rerr != nil {
			return rerr
		}
		if rerr := t.a2rWriteEvent(w, flush, "response.output_item.done", map[string]any{
			"output_index": outIdx,
			"item": map[string]any{
				"type": "message", "id": msgID,
				"status": itemStatus, "role": "assistant",
				"content": []any{map[string]any{
					"type": "output_text", "text": "",
					"annotations": []any{}, "logprobs": []any{},
				}},
			},
		}); rerr != nil {
			return rerr
		}
		output = append(output, map[string]any{
			"type": "message", "id": msgID,
			"status": itemStatus, "role": "assistant",
			"content": []any{map[string]any{
				"type": "output_text", "text": "",
				"annotations": []any{}, "logprobs": []any{},
			}},
		})
	}
	usage, rerr := a2rRenderUsage(anthropicUsage{
		input: t.inputBase, creation: t.cacheCreate, read: t.cacheRead,
		output:      t.output,
		hasInput:    true,
		hasOutput:   true,
		hasCreation: t.cacheCreate != 0,
		hasRead:     t.cacheRead != 0,
	})
	if rerr != nil {
		return rerr
	}
	terminal := "response.completed"
	if status == "incomplete" {
		terminal = "response.incomplete"
	}
	if rerr := t.a2rWriteEvent(w, flush, terminal, map[string]any{
		"response": t.a2rSkeleton(status, incomplete, output, usage),
	}); rerr != nil {
		return rerr
	}
	t.done = true
	return nil
}
