// Chat -> Anthropic response translation: complete JSON responses. The
// streaming path lives below in ChatToAnthropicSSETranslator.
//
// The guiding rule for unrepresentable upstream features (audio, refusal
// streaming, logprobs, annotations, reasoning accounting, unknown stop
// reasons, unknown usage members) is: fail the translation with HTTP 502.
// A truncated or contradictory response never produces a success marker.
// Errors are value-free: they name field paths, never content or secrets.
package protocol

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"
)

// newAnthropicMessageID mints a nondeterministic Message ID. Conformance
// normalizes it.
func newAnthropicMessageID() string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return "msg_" + hex.EncodeToString(b[:])
}

// TranslateChatJSONToAnthropic converts one Chat Completions response into
// an Anthropic Messages response for the public model name.
func TranslateChatJSONToAnthropic(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var top map[string]json.RawMessage
	if err := dec.Decode(&top); err != nil || top == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	obj, rerr := strictObject(raw, map[string]bool{
		"id": true, "object": true, "created": true, "model": true,
		"choices": true, "usage": true, "system_fingerprint": true,
		"service_tier": true,
	}, "response")
	if rerr != nil {
		return nil, rerr
	}
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
	}
	if _, rerr := responseString(obj, "id"); rerr != nil {
		return nil, rerr
	}
	if _, rerr := responseString(obj, "model"); rerr != nil {
		return nil, rerr
	}
	if rawObj, ok := obj["object"]; ok && !isNull(rawObj) {
		var o string
		if err := json.Unmarshal(rawObj, &o); err != nil || o != "chat.completion" {
			return nil, bad
		}
	}
	if rawCreated, ok := obj["created"]; ok && !isNull(rawCreated) {
		if _, rerr := responseInt(rawCreated); rerr != nil {
			return nil, bad
		}
	}
	for _, k := range []string{"system_fingerprint", "service_tier"} {
		if rawV, ok := obj[k]; ok && !isNull(rawV) {
			var s string
			if err := json.Unmarshal(rawV, &s); err != nil {
				return nil, bad
			}
		}
	}
	rawChoices, ok := obj["choices"]
	if !ok || isNull(rawChoices) {
		return nil, bad
	}
	var choices []json.RawMessage
	if err := json.Unmarshal(rawChoices, &choices); err != nil || len(choices) != 1 {
		// Multiple choices have no single-Message representation.
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned multiple choices with no Anthropic representation"}
	}
	choice, rerr := strictObject(choices[0], map[string]bool{
		"index": true, "message": true, "finish_reason": true, "logprobs": true,
	}, "response.choices[0]")
	if rerr != nil {
		return nil, rerr
	}
	if rawIdx, ok := choice["index"]; ok && !isNull(rawIdx) {
		idx, rerr := responseInt(rawIdx)
		if rerr != nil || idx != 0 {
			return nil, bad
		}
	}
	if rawLP, ok := choice["logprobs"]; ok && !isNull(rawLP) {
		return nil, unrepresentable("response.choices[0].logprobs")
	}
	rawFinish, ok := choice["finish_reason"]
	if !ok || isNull(rawFinish) {
		return nil, bad
	}
	var finish string
	if err := json.Unmarshal(rawFinish, &finish); err != nil {
		return nil, bad
	}
	stop, rerr := anthropicStopReason(finish)
	if rerr != nil {
		return nil, rerr
	}
	rawMsg, ok := choice["message"]
	if !ok || isNull(rawMsg) {
		return nil, bad
	}
	text, calls, rerr := decodeChatResponseMessage(rawMsg, lim)
	if rerr != nil {
		return nil, rerr
	}
	if len(calls) > 0 && stop == "end_turn" {
		// Tool calls were returned; the stop reason must say so.
		stop = "tool_use"
	}
	rawUsage, ok := obj["usage"]
	if !ok || isNull(rawUsage) {
		return nil, bad
	}
	inTokens, outTokens, cacheRead, rerr := parseChatUsage(rawUsage)
	if rerr != nil {
		return nil, rerr
	}
	var content []any
	if text != "" || len(calls) == 0 {
		content = append(content, map[string]any{"type": "text", "text": text})
	} else {
		// Tool-only responses still need ordered content; the calls below
		// carry the payload, so no empty text lead is emitted.
		content = []any{}
	}
	for _, c := range calls {
		content = append(content, map[string]any{
			"type": "tool_use", "id": c.ID, "name": c.Name,
			"input": json.RawMessage(c.Arguments),
		})
	}
	if len(content) == 0 {
		content = []any{map[string]any{"type": "text", "text": ""}}
	}
	usage := map[string]any{"input_tokens": inTokens, "output_tokens": outTokens}
	if cacheRead > 0 {
		usage["cache_read_input_tokens"] = cacheRead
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

// anthropicStopReason maps a Chat finish reason to the Anthropic stop
// reason. The deprecated function_call finish and any unknown reason fail
// closed: inventing a stop reason would misreport the generation.
func anthropicStopReason(finish string) (string, *RouterError) {
	switch finish {
	case "stop":
		return "end_turn", nil
	case "length":
		return "max_tokens", nil
	case "tool_calls":
		return "tool_use", nil
	case "content_filter":
		return "refusal", nil
	default:
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Anthropic representation", finish)}
	}
}

// decodeChatResponseMessage validates one Chat assistant message and splits
// it into ordered text and tool-call payloads.
func decodeChatResponseMessage(raw json.RawMessage, lim Limits) (string, []ToolCall, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
	}
	msg, rerr := strictObject(raw, map[string]bool{
		"role": true, "content": true, "tool_calls": true, "refusal": true,
		"audio": true, "function_call": true, "annotations": true, "name": true,
	}, "response.choices[0].message")
	if rerr != nil {
		return "", nil, rerr
	}
	var role string
	if rawRole, ok := msg["role"]; !ok || json.Unmarshal(rawRole, &role) != nil || role != "assistant" {
		return "", nil, bad
	}
	if rawName, ok := msg["name"]; ok && !isNull(rawName) {
		var name string
		if err := json.Unmarshal(rawName, &name); err != nil || name != "" {
			return "", nil, unrepresentable("response.choices[0].message.name")
		}
	}
	if rawAudio, ok := msg["audio"]; ok && !isNull(rawAudio) {
		return "", nil, unrepresentable("response.choices[0].message.audio")
	}
	if rawFn, ok := msg["function_call"]; ok && !isNull(rawFn) {
		return "", nil, unrepresentable("response.choices[0].message.function_call")
	}
	if rawAnn, ok := msg["annotations"]; ok && !isNull(rawAnn) {
		var anns []json.RawMessage
		if err := json.Unmarshal(rawAnn, &anns); err != nil || len(anns) > 0 {
			return "", nil, unrepresentable("response.choices[0].message.annotations")
		}
	}
	text := ""
	if rawC, ok := msg["content"]; ok && !isNull(rawC) {
		var s string
		if err := json.Unmarshal(rawC, &s); err != nil {
			return "", nil, bad
		}
		text = s
	}
	if rawRef, ok := msg["refusal"]; ok && !isNull(rawRef) {
		var refusal string
		if err := json.Unmarshal(rawRef, &refusal); err != nil {
			return "", nil, bad
		}
		if refusal != "" {
			text = refusal
		}
	}
	var calls []ToolCall
	if rawTC, ok := msg["tool_calls"]; ok && !isNull(rawTC) {
		var arr []json.RawMessage
		if err := json.Unmarshal(rawTC, &arr); err != nil {
			return "", nil, bad
		}
		seen := map[string]bool{}
		for ti, traw := range arr {
			tc, rerr := strictObject(traw, map[string]bool{
				"id": true, "type": true, "function": true,
			}, fmt.Sprintf("response.choices[0].message.tool_calls[%d]", ti))
			if rerr != nil {
				return "", nil, rerr
			}
			var id, typ string
			if rawID, ok := tc["id"]; !ok || json.Unmarshal(rawID, &id) != nil || strings.TrimSpace(id) == "" {
				return "", nil, bad
			}
			if rawT, ok := tc["type"]; ok && !isNull(rawT) {
				if err := json.Unmarshal(rawT, &typ); err != nil {
					return "", nil, bad
				}
			}
			if typ != "" && typ != "function" {
				return "", nil, unrepresentable(fmt.Sprintf("response.choices[0].message.tool_calls[%d].type", ti))
			}
			if seen[id] {
				return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
			seen[id] = true
			rawFn, ok := tc["function"]
			if !ok || isNull(rawFn) {
				return "", nil, bad
			}
			fn, rerr := strictObject(rawFn, map[string]bool{
				"name": true, "arguments": true,
			}, fmt.Sprintf("response.choices[0].message.tool_calls[%d].function", ti))
			if rerr != nil {
				return "", nil, rerr
			}
			var name string
			if rawN, ok := fn["name"]; !ok || json.Unmarshal(rawN, &name) != nil || strings.TrimSpace(name) == "" {
				return "", nil, bad
			}
			if err := validateToolName(name); err != nil {
				return "", nil, bad
			}
			args := json.RawMessage("{}")
			if rawArgs, ok := fn["arguments"]; ok && !isNull(rawArgs) {
				var s string
				if err := json.Unmarshal(rawArgs, &s); err != nil {
					return "", nil, bad
				}
				if strings.TrimSpace(s) != "" {
					compacted, rerr := compactChatArgs(
						fmt.Sprintf("response.choices[0].message.tool_calls[%d].function.arguments", ti), s, lim)
					if rerr != nil {
						return "", nil, rerr
					}
					args = compacted
				}
			}
			calls = append(calls, ToolCall{ID: id, Name: name, Arguments: args})
		}
		if len(calls) > lim.MaxToolCalls {
			return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
		}
	}
	return text, calls, nil
}

// compactChatArgs validates a JSON-stringified tool argument value: it must
// decode to a JSON object (never a scalar or array) and is preserved as
// compact raw JSON without a float64 round-trip, so large integers and
// number literals survive exactly.
func compactChatArgs(what, s string, lim Limits) (json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if len(s) > lim.MaxArgsChars {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
	}
	trimmed := bytes.TrimSpace([]byte(s))
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return nil, bad
	}
	var compact bytes.Buffer
	if err := json.Compact(&compact, []byte(s)); err != nil {
		return nil, bad
	}
	return json.RawMessage(compact.Bytes()), nil
}

// parseChatUsage validates one Chat usage object and returns prompt,
// completion and cached-input counts. Cached prompt tokens map to the
// Anthropic cache_read_input_tokens scalar; any other non-zero accounting
// detail (audio, image, reasoning, prediction tokens) has no Anthropic
// representation and fails closed. Unknown members fail closed.
func parseChatUsage(raw json.RawMessage) (prompt, completion, cacheRead int, rerr *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
	}
	obj, rerr := strictObject(raw, map[string]bool{
		"prompt_tokens": true, "completion_tokens": true, "total_tokens": true,
		"prompt_tokens_details": true, "completion_tokens_details": true,
	}, "response.usage")
	if rerr != nil {
		return 0, 0, 0, rerr
	}
	for _, k := range []string{"prompt_tokens", "completion_tokens", "total_tokens"} {
		rawN, ok := obj[k]
		if !ok || isNull(rawN) {
			return 0, 0, 0, bad
		}
		n, rerr := responseInt(rawN)
		if rerr != nil {
			return 0, 0, 0, rerr
		}
		switch k {
		case "prompt_tokens":
			prompt = n
		case "completion_tokens":
			completion = n
		}
	}
	if rawDet, ok := obj["prompt_tokens_details"]; ok && !isNull(rawDet) {
		det, rerr := strictObject(rawDet, map[string]bool{
			"cached_tokens": true, "audio_tokens": true, "image_tokens": true,
			"text_tokens": true, "cache_write_tokens": true,
		}, "response.usage.prompt_tokens_details")
		if rerr != nil {
			return 0, 0, 0, rerr
		}
		for k, v := range det {
			if isNull(v) {
				continue
			}
			n, rerr := responseInt(v)
			if rerr != nil {
				return 0, 0, 0, bad
			}
			if k == "cached_tokens" {
				cacheRead = n
				continue
			}
			if n != 0 {
				return 0, 0, 0, unrepresentable("response.usage.prompt_tokens_details." + k)
			}
		}
	}
	if rawDet, ok := obj["completion_tokens_details"]; ok && !isNull(rawDet) {
		det, rerr := strictObject(rawDet, map[string]bool{
			"accepted_prediction_tokens": true, "audio_tokens": true,
			"reasoning_tokens": true, "rejected_prediction_tokens": true,
			"text_tokens": true,
		}, "response.usage.completion_tokens_details")
		if rerr != nil {
			return 0, 0, 0, rerr
		}
		for k, v := range det {
			if isNull(v) {
				continue
			}
			n, rerr := responseInt(v)
			if rerr != nil {
				return 0, 0, 0, bad
			}
			if n != 0 {
				return 0, 0, 0, unrepresentable("response.usage.completion_tokens_details." + k)
			}
		}
	}
	if prompt < 0 || completion < 0 {
		return 0, 0, 0, bad
	}
	return prompt, completion, cacheRead, nil
}
