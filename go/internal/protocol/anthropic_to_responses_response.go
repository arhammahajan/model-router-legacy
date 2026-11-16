// Anthropic upstream -> Responses JSON translation: complete Messages
// responses into the Responses envelope with exact usage accounting.
//
// The guiding rule for unrepresentable upstream features (thinking and
// redacted-thinking blocks, server tools, citations, unknown stop reasons,
// unknown accounting members, private state) is: fail the translation with
// HTTP 502, in both strict and lossy modes. Errors are value-free: they name
// field paths, never content or secrets.
//
// Source contracts:
//   - Messages response and usage accounting
//     (https://docs.anthropic.com/en/api/messages): input_tokens excludes
//     the cache buckets (cache_creation_input_tokens,
//     cache_read_input_tokens); the Responses input total includes them,
//     so Responses input is the exact sum and output is unchanged. The
//     cached share is reported honestly (read -> cached_tokens,
//     creation -> cache_write_tokens per openai-python response_usage.py).
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// TranslateAnthropicJSONToResponses converts one Anthropic Messages response
// into a Responses API response object for the public model name.
func TranslateAnthropicJSONToResponses(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var top map[string]json.RawMessage
	if err := dec.Decode(&top); err != nil || top == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	obj, rerr := responsesStrictObject(raw, map[string]bool{
		"id": true, "type": true, "role": true, "model": true,
		"content": true, "stop_reason": true, "stop_sequence": true, "usage": true,
	}, "response")
	if rerr != nil {
		return nil, rerr
	}
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	var typ, role string
	if err := json.Unmarshal(obj["type"], &typ); err != nil || typ != "message" {
		return nil, bad
	}
	if err := json.Unmarshal(obj["role"], &role); err != nil || role != "assistant" {
		return nil, bad
	}
	if _, rerr := responseString(obj, "id"); rerr != nil {
		return nil, rerr
	}
	if _, rerr := responseString(obj, "model"); rerr != nil {
		return nil, rerr
	}
	rawStop, ok := obj["stop_reason"]
	if !ok || isNull(rawStop) {
		return nil, bad
	}
	var stop string
	if err := json.Unmarshal(rawStop, &stop); err != nil {
		return nil, bad
	}
	status, incompleteReason, rerr := a2rResponsesStatus(stop)
	if rerr != nil {
		return nil, rerr
	}
	if rawSS, ok := obj["stop_sequence"]; ok && !isNull(rawSS) {
		var ss string
		if err := json.Unmarshal(rawSS, &ss); err != nil {
			return nil, bad
		}
	}
	rawUsage, ok := obj["usage"]
	if !ok || isNull(rawUsage) {
		return nil, bad
	}
	u, rerr := parseAnthropicUsage(rawUsage, "response.usage", true, true)
	if rerr != nil {
		return nil, rerr
	}
	usage, rerr := a2rRenderUsage(u)
	if rerr != nil {
		return nil, rerr
	}
	rawContent, ok := obj["content"]
	if !ok || isNull(rawContent) {
		return nil, bad
	}
	var blocks []json.RawMessage
	if err := json.Unmarshal(rawContent, &blocks); err != nil || blocks == nil {
		return nil, bad
	}
	items, rerr := a2rDecodeContent(blocks, lim)
	if rerr != nil {
		return nil, rerr
	}
	toolCount := 0
	for _, it := range items {
		if it.isTool {
			toolCount++
		}
	}
	if toolCount > lim.MaxToolCalls {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
	}
	if stop == "tool_use" && toolCount == 0 {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned a tool stop with no tool calls"}
	}
	itemStatus := "completed"
	if status == "incomplete" {
		itemStatus = "incomplete"
	}
	output := make([]any, 0, len(items))
	for _, it := range items {
		if !it.isTool {
			var content []any
			if it.text != "" {
				content = append(content, map[string]any{
					"type": "output_text", "text": it.text,
					"annotations": []any{}, "logprobs": []any{},
				})
			} else {
				content = []any{}
			}
			output = append(output, map[string]any{
				"type": "message", "id": newResponsesID("msg"),
				"status": itemStatus, "role": "assistant", "content": content,
			})
			continue
		}
		c := it.call
		output = append(output, map[string]any{
			"type": "function_call", "id": newResponsesID("fc"),
			"call_id": c.ID, "name": c.Name,
			"arguments": string(c.Arguments), "status": itemStatus,
		})
	}
	if len(items) == 0 {
		output = append(output, map[string]any{
			"type": "message", "id": newResponsesID("msg"),
			"status": itemStatus, "role": "assistant", "content": []any{},
		})
	}
	data, rerr := renderResponsesResponse(publicModel, responsesNowUnix(), status, incompleteReason, output, usage)
	if rerr != nil {
		return nil, rerr
	}
	return data, nil
}

// a2rItem is one ordered Responses output item decoded from an Anthropic
// content block: either a per-block text or a tool call. Block order is
// preserved one-to-one, so a tool-first response keeps its tool item before
// later text.
type a2rItem struct {
	isTool bool
	text   string
	call   a2rToolCall
}

// a2rToolCall is one validated Anthropic tool_use block. ID carries the
// upstream tool identity (restored as call_id); the generated Responses
// item id (fc_...) is always distinct from it.
type a2rToolCall struct {
	ID        string
	Name      string
	Arguments json.RawMessage
}

// a2rResponsesStatus maps an Anthropic stop reason onto the Responses
// status contract. max_tokens truncates to incomplete/max_output_tokens;
// refusal is an explicit incomplete/content_filter marker, never a
// fabricated completed message. tool_use and end_turn complete. Any other
// stop (including stop_sequence, which has no Responses equivalent) fails
// closed rather than inventing a terminal.
func a2rResponsesStatus(stop string) (status, incompleteReason string, rerr *RouterError) {
	switch stop {
	case "end_turn", "tool_use":
		return "completed", "", nil
	case "max_tokens":
		return "incomplete", "max_output_tokens", nil
	case "refusal":
		return "incomplete", "content_filter", nil
	default:
		return "", "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Responses representation", stop)}
	}
}

// a2rRenderUsage renders the Responses usage contract from validated
// Anthropic accounting. Per the Messages API, input_tokens excludes the
// cache buckets, while the Responses input total includes cached tokens:
// Responses input is therefore the exact sum
// (input + cache_creation + cache_read) with no double counting, output is
// unchanged, and total must equal input+output exactly. The cached share is
// reported honestly (read -> cached_tokens, creation -> cache_write_tokens);
// any other nonzero accounting detail fails via parseAnthropicUsage.
func a2rRenderUsage(u anthropicUsage) (map[string]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	input, rerr := u.prompt()
	if rerr != nil {
		return nil, rerr
	}
	total := input + u.output
	if total < input || total < u.output {
		return nil, bad
	}
	return map[string]any{
		"input_tokens": input,
		"input_tokens_details": map[string]any{
			"cached_tokens": u.read, "cache_write_tokens": u.creation,
		},
		"output_tokens": u.output,
		"output_tokens_details": map[string]any{
			"reasoning_tokens": 0,
		},
		"total_tokens": total,
	}, nil
}

// a2rDecodeContent splits Anthropic content blocks into ordered output
// items preserving the upstream block order (so a tool-first response
// keeps its tool item before later text). Only text and tool_use blocks
// are supported; thinking, redacted thinking, server tools and any other
// unrepresentable block type fail closed.
func a2rDecodeContent(blocks []json.RawMessage, lim Limits) ([]a2rItem, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what)}
	}
	var items []a2rItem
	seenIDs := map[string]bool{}
	totalArgs := 0
	for bi, braw := range blocks {
		b, rerr := responsesStrictObject(braw, map[string]bool{
			"type": true, "text": true, "citations": true,
			"id": true, "name": true, "input": true,
		}, fmt.Sprintf("response.content[%d]", bi))
		if rerr != nil {
			return nil, rerr
		}
		var btype string
		if err := json.Unmarshal(b["type"], &btype); err != nil {
			return nil, bad
		}
		switch btype {
		case "text":
			rawText, ok := b["text"]
			if !ok || isNull(rawText) {
				return nil, bad
			}
			var text string
			if err := json.Unmarshal(rawText, &text); err != nil {
				return nil, bad
			}
			if rawCit, ok := b["citations"]; ok && !isNull(rawCit) {
				var cits []json.RawMessage
				if err := json.Unmarshal(rawCit, &cits); err != nil || len(cits) > 0 {
					return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation",
							fmt.Sprintf("response.content[%d].citations", bi))}
				}
			}
			items = append(items, a2rItem{text: text})
		case "tool_use":
			rawID, okID := b["id"]
			rawName, okName := b["name"]
			if !okID || !okName {
				return nil, bad
			}
			var toolID, toolName string
			if err := json.Unmarshal(rawID, &toolID); err != nil || strings.TrimSpace(toolID) == "" {
				return nil, bad
			}
			if err := validateToolName(toolID); err != nil {
				return nil, bad
			}
			if err := json.Unmarshal(rawName, &toolName); err != nil || strings.TrimSpace(toolName) == "" {
				return nil, bad
			}
			if err := validateToolName(toolName); err != nil {
				return nil, bad
			}
			if seenIDs[toolID] {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
			seenIDs[toolID] = true
			args := json.RawMessage("{}")
			if rawInput, ok := b["input"]; ok && !isNull(rawInput) {
				compacted, rerr := compactObject(rawInput)
				if rerr != nil {
					return nil, rerr
				}
				args = compacted
			}
			totalArgs += len(args)
			if len(args) > lim.MaxArgsChars || totalArgs > lim.MaxStreamArgsChars {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
			items = append(items, a2rItem{isTool: true, call: a2rToolCall{ID: toolID, Name: toolName, Arguments: args}})
		default:
			return nil, unrepresentable(fmt.Sprintf("response.content[%d].type", bi))
		}
	}
	return items, nil
}
