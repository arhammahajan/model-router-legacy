// Chat row target encoder: canonical Response -> Anthropic Messages.
//
// EncodeAnthropicResponse renders WITHOUT reparsing the original Chat
// bytes: every source fact comes from resp (decodeChatResponse once),
// every destination difference from CheckRepresentable plus the
// target-owned framing below. It replaces the target-framing half of
// TranslateChatJSONToAnthropic (stop mapping, text/refusal fold,
// tool_use blocks, usage subtraction, envelope); the source-validation
// half now lives in DecodeChatResponse.
package protocol

import (
	"encoding/json"
)

// EncodeAnthropicResponse renders a Chat-source canonical Response as
// an Anthropic Messages response for the public model name.
func EncodeAnthropicResponse(resp Response, publicModel string) ([]byte, *RouterError) {
	if rerr := CheckRepresentable(resp, DialectAnthropic); rerr != nil {
		return nil, rerr
	}
	stop, rerr := anthropicResponseStop(resp)
	if rerr != nil {
		return nil, rerr
	}
	var texts, refusals []string
	var calls []ToolCallItem
	for _, it := range resp.Items {
		switch v := it.(type) {
		case TextItem:
			texts = append(texts, v.Text)
		case RefusalItem:
			refusals = append(refusals, v.Text)
		case ToolCallItem:
			calls = append(calls, v)
		default:
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
	}
	// The former decoder folded refusal over text (refusal wins when
	// nonempty); the encoder preserves that fold target-side.
	text := joinTexts(texts)
	if len(refusals) > 0 {
		text = joinTexts(refusals)
	}
	var content []any
	if text != "" || len(calls) == 0 {
		content = append(content, map[string]any{"type": "text", "text": text})
	}
	for _, c := range calls {
		content = append(content, map[string]any{
			"type": "tool_use", "id": string(c.CallID), "name": c.Name,
			"input": json.RawMessage(c.Arguments),
		})
	}
	if len(content) == 0 {
		content = []any{map[string]any{"type": "text", "text": ""}}
	}
	prompt, completion := *resp.Usage.Prompt, *resp.Usage.Completion
	cached := 0
	if resp.Usage.CacheRead != nil {
		cached = *resp.Usage.CacheRead
	}
	usage := map[string]any{"input_tokens": prompt - cached, "output_tokens": completion}
	if cached > 0 {
		usage["cache_read_input_tokens"] = cached
	}
	out := map[string]any{
		"id": newAnthropicMessageID(), "type": "message", "role": "assistant",
		"model": publicModel, "content": content,
		"stop_reason": stop, "stop_sequence": nil, "usage": usage,
	}
	data, err := json.Marshal(out)
	if err != nil {
		return nil, &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream response"}
	}
	return data, nil
}

// anthropicResponseStop maps the canonical finish onto the Anthropic
// stop reason, preserving the former decoder's coercion: tool calls
// returned under a bare stop still report tool_use.
func anthropicResponseStop(resp Response) (string, *RouterError) {
	hasCalls := false
	for _, it := range resp.Items {
		if _, ok := it.(ToolCallItem); ok {
			hasCalls = true
			break
		}
	}
	switch resp.Finish.Kind {
	case FinishStop:
		if hasCalls {
			return "tool_use", nil
		}
		return "end_turn", nil
	case FinishLength:
		return "max_tokens", nil
	case FinishToolCalls:
		return "tool_use", nil
	case FinishContentFilter:
		return "refusal", nil
	default:
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stop reason has no Anthropic representation"}
	}
}

// joinTexts concatenates ordered text spans. Decoded generations carry
// at most one span per kind; concatenation keeps hand-built multi-span
// Responses total without inventing separators.
func joinTexts(parts []string) string {
	out := ""
	for _, p := range parts {
		out += p
	}
	return out
}

// TranslateChatJSONToAnthropic converts one Chat Completions response
// into an Anthropic Messages response. Compatibility wrapper selecting
// (Chat source decoder, Anthropic target encoder); it retains no pair
// semantics of its own.
func TranslateChatJSONToAnthropic(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	resp, rerr := DecodeChatResponse(raw, lim)
	if rerr != nil {
		return nil, rerr
	}
	return EncodeAnthropicResponse(resp, publicModel)
}
