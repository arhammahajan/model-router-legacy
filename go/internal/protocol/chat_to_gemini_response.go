// Chat -> Gemini response translation: complete JSON responses. The
// streaming paths live in chat_to_gemini_stream.go (SSE) and
// chat_to_gemini_stream_array.go (JSON array).
//
// The guiding rule for unrepresentable upstream features (audio,
// deprecated function_call, annotations, refusal text, unknown stop
// reasons, unknown usage members, multiple choices) is: fail the
// translation with HTTP 502, in both strict and lossy modes. A truncated
// or contradictory response never produces a success marker. Errors are
// value-free: they name field paths, never content or secrets.
//
// Source contracts (verified November 2026):
//
//	GenerateContentResponse/Candidate/usageMetadata (promptTokenCount still
//	includes cached content; totalTokenCount covers prompt + tool-use +
//	thoughts + candidates; thoughtsTokenCount and cachedContentTokenCount
//	reported separately):
//	https://ai.google.dev/api/generate-content
//	Chat completions response and streaming (finish reasons, message tool
//	calls, terminal usage chunk, [DONE]):
//	https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// TranslateChatJSONToGemini converts one Chat Completions response into a
// GenerateContentResponse for the public model name. The public model is
// restored as modelVersion and the upstream Chat id as responseId; the
// candidate index is always 0.
func TranslateChatJSONToGemini(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var top map[string]json.RawMessage
	if err := dec.Decode(&top); err != nil || top == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	obj, rerr := c2gemStrictObject(raw, map[string]bool{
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
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what)}
	}
	var chatID string
	rawID, ok := obj["id"]
	if !ok || isNull(rawID) {
		return nil, bad
	}
	if err := json.Unmarshal(rawID, &chatID); err != nil || strings.TrimSpace(chatID) == "" {
		return nil, bad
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
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned multiple choices with no Gemini representation"}
	}
	choice, rerr := c2gemStrictObject(choices[0], map[string]bool{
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
	finishReason, rerr := c2gemFinishReason(finish)
	if rerr != nil {
		return nil, rerr
	}
	rawMsg, ok := choice["message"]
	if !ok || isNull(rawMsg) {
		return nil, bad
	}
	parts, malformed, rerr := c2gemResponseParts(rawMsg, lim)
	if rerr != nil {
		return nil, rerr
	}
	if malformed {
		finishReason = "MALFORMED_FUNCTION_CALL"
	}
	rawUsage, ok := obj["usage"]
	if !ok || isNull(rawUsage) {
		return nil, bad
	}
	usage, rerr := c2gemUsage(rawUsage)
	if rerr != nil {
		return nil, rerr
	}
	out := map[string]any{
		"candidates": []any{map[string]any{
			"content":      map[string]any{"role": "model", "parts": parts},
			"index":        0,
			"finishReason": finishReason,
		}},
		"modelVersion": publicModel,
	}
	if chatID != "" {
		out["responseId"] = chatID
	}
	if usage != nil {
		out["usageMetadata"] = usage
	}
	data, err := json.Marshal(out)
	if err != nil {
		return nil, &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream response"}
	}
	return data, nil
}

// c2gemStrictObject decodes a JSON object, rejecting non-objects and any
// member outside the allowed set. `what` is a static field path for
// value-free diagnostics. It is the Chat->Gemini counterpart of
// strictObject, whose diagnostics name the Chat representation.
func c2gemStrictObject(raw json.RawMessage, allowed map[string]bool, what string) (map[string]json.RawMessage, *RouterError) {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	keys := make([]string, 0, len(obj))
	for k := range obj {
		keys = append(keys, k)
	}
	sortStrings(keys)
	for _, k := range keys {
		if !allowed[k] {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what+"."+k)}
		}
	}
	return obj, nil
}

// c2gemFinishReason maps a Chat finish reason onto the Gemini finishReason
// contract. The deprecated function_call finish has no honest STOP mapping:
// without a representable functionCall part it would misreport the
// generation, so it fails closed like any unknown reason.
func c2gemFinishReason(finish string) (string, *RouterError) {
	switch finish {
	case "stop", "tool_calls":
		return "STOP", nil
	case "length":
		return "MAX_TOKENS", nil
	case "content_filter":
		return "SAFETY", nil
	default:
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Gemini representation", finish)}
	}
}

// c2gemResponseParts validates one Chat assistant message and renders the
// ordered Gemini parts. Text comes first (in message order), then complete
// functionCalls. Malformed tool calls (bad name, non-object args string)
// are omitted and reported via malformed, which the caller maps to
// MALFORMED_FUNCTION_CALL; anything unrepresentable is a 502.
func c2gemResponseParts(raw json.RawMessage, lim Limits) ([]any, bool, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what)}
	}
	msg, rerr := c2gemStrictObject(raw, map[string]bool{
		"role": true, "content": true, "tool_calls": true, "refusal": true,
		"audio": true, "function_call": true, "annotations": true, "name": true,
	}, "response.choices[0].message")
	if rerr != nil {
		return nil, false, rerr
	}
	var role string
	if rawRole, ok := msg["role"]; !ok || json.Unmarshal(rawRole, &role) != nil || role != "assistant" {
		return nil, false, bad
	}
	if rawName, ok := msg["name"]; ok && !isNull(rawName) {
		var name string
		if err := json.Unmarshal(rawName, &name); err != nil || name != "" {
			return nil, false, unrepresentable("response.choices[0].message.name")
		}
	}
	if rawAudio, ok := msg["audio"]; ok && !isNull(rawAudio) {
		return nil, false, unrepresentable("response.choices[0].message.audio")
	}
	if rawFn, ok := msg["function_call"]; ok && !isNull(rawFn) {
		return nil, false, unrepresentable("response.choices[0].message.function_call")
	}
	if rawAnn, ok := msg["annotations"]; ok && !isNull(rawAnn) {
		var anns []json.RawMessage
		if err := json.Unmarshal(rawAnn, &anns); err != nil || len(anns) > 0 {
			return nil, false, unrepresentable("response.choices[0].message.annotations")
		}
	}
	if rawRef, ok := msg["refusal"]; ok && !isNull(rawRef) {
		var refusal string
		if err := json.Unmarshal(rawRef, &refusal); err != nil {
			return nil, false, bad
		}
		if refusal != "" {
			return nil, false, unrepresentable("response.choices[0].message.refusal")
		}
	}
	parts := []any{}
	if rawC, ok := msg["content"]; ok && !isNull(rawC) {
		var s string
		if err := json.Unmarshal(rawC, &s); err != nil {
			return nil, false, bad
		}
		if s != "" {
			parts = append(parts, map[string]any{"text": s})
		}
	}
	malformed := false
	if rawTC, ok := msg["tool_calls"]; ok && !isNull(rawTC) {
		var arr []json.RawMessage
		if err := json.Unmarshal(rawTC, &arr); err != nil {
			return nil, false, bad
		}
		if len(arr) > lim.MaxToolCalls {
			return nil, false, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
		}
		seen := map[string]bool{}
		totalArgs := 0
		for ti, traw := range arr {
			tc, rerr := c2gemStrictObject(traw, map[string]bool{
				"id": true, "type": true, "function": true,
			}, fmt.Sprintf("response.choices[0].message.tool_calls[%d]", ti))
			if rerr != nil {
				return nil, false, rerr
			}
			var id, typ string
			if rawID, ok := tc["id"]; !ok || json.Unmarshal(rawID, &id) != nil || strings.TrimSpace(id) == "" {
				return nil, false, bad
			}
			if rawT, ok := tc["type"]; ok && !isNull(rawT) {
				if err := json.Unmarshal(rawT, &typ); err != nil {
					return nil, false, bad
				}
			}
			if typ != "" && typ != "function" {
				return nil, false, unrepresentable(fmt.Sprintf("response.choices[0].message.tool_calls[%d].type", ti))
			}
			if seen[id] {
				return nil, false, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
			seen[id] = true
			rawFn, ok := tc["function"]
			if !ok || isNull(rawFn) {
				return nil, false, bad
			}
			fn, rerr := c2gemStrictObject(rawFn, map[string]bool{
				"name": true, "arguments": true,
			}, fmt.Sprintf("response.choices[0].message.tool_calls[%d].function", ti))
			if rerr != nil {
				return nil, false, rerr
			}
			var name string
			if rawN, ok := fn["name"]; !ok || json.Unmarshal(rawN, &name) != nil || strings.TrimSpace(name) == "" {
				malformed = true
				continue
			}
			args := json.RawMessage("{}")
			if rawArgs, ok := fn["arguments"]; ok && !isNull(rawArgs) {
				var s string
				if err := json.Unmarshal(rawArgs, &s); err != nil {
					malformed = true
					continue
				}
				if strings.TrimSpace(s) != "" {
					if len(s) > lim.MaxArgsChars {
						return nil, false, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
					}
					compacted, rerr := c2gemCompactArgs(
						fmt.Sprintf("response.choices[0].message.tool_calls[%d].function.arguments", ti), s, lim)
					if rerr != nil {
						malformed = true
						continue
					}
					args = compacted
				}
			}
			totalArgs += len(args)
			if len(args) > lim.MaxArgsChars || totalArgs > lim.MaxStreamArgsChars {
				return nil, false, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
			call := map[string]any{"name": name, "args": json.RawMessage(args)}
			if id != "" {
				call["id"] = id
			}
			parts = append(parts, map[string]any{"functionCall": call})
		}
	}
	return parts, malformed, nil
}

// c2gemCompactArgs validates a JSON-stringified tool argument value: it
// must decode to a JSON object (never a scalar or array) and is preserved
// as compact raw JSON without a float64 round-trip, so large integers and
// number literals survive exactly.
func c2gemCompactArgs(what, s string, lim Limits) (json.RawMessage, *RouterError) {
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

// c2gemUsage validates one Chat usage object and renders the Gemini
// usageMetadata contract. Per the Gemini REST contract, promptTokenCount
// still includes cached content, totalTokenCount covers prompt plus
// candidates (and thoughts), and thoughtsTokenCount and
// cachedContentTokenCount are reported separately. total_tokens must equal
// prompt+completion exactly (with overflow check); cached and thoughts
// counts are subsets of prompt and completion respectively. Any non-null
// unmapped accounting detail (audio, image, prediction tokens, text-token
// breakdowns) has no Gemini representation and fails closed. Unknown
// members fail closed. Usage is never underreported.
func c2gemUsage(raw json.RawMessage) (map[string]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what)}
	}
	obj, rerr := c2gemStrictObject(raw, map[string]bool{
		"prompt_tokens": true, "completion_tokens": true, "total_tokens": true,
		"prompt_tokens_details": true, "completion_tokens_details": true,
	}, "response.usage")
	if rerr != nil {
		return nil, rerr
	}
	var prompt, completion, total int
	for _, k := range []string{"prompt_tokens", "completion_tokens", "total_tokens"} {
		rawN, ok := obj[k]
		if !ok || isNull(rawN) {
			return nil, bad
		}
		n, rerr := responseInt(rawN)
		if rerr != nil {
			return nil, rerr
		}
		switch k {
		case "prompt_tokens":
			prompt = n
		case "completion_tokens":
			completion = n
		case "total_tokens":
			total = n
		}
	}
	cached, thoughts := 0, 0
	if rawDet, ok := obj["prompt_tokens_details"]; ok && !isNull(rawDet) {
		det, rerr := c2gemStrictObject(rawDet, map[string]bool{
			"cached_tokens": true, "audio_tokens": true, "image_tokens": true,
			"text_tokens": true, "cache_write_tokens": true,
		}, "response.usage.prompt_tokens_details")
		if rerr != nil {
			return nil, rerr
		}
		for k, v := range det {
			if isNull(v) {
				continue
			}
			// Zero known buckets add no accounting. Nonzero unmapped
			// buckets fail rather than silently understating usage.
			n, rerr := responseInt(v)
			if rerr != nil {
				return nil, bad
			}
			if k == "cached_tokens" {
				cached = n
				continue
			}
			if n != 0 {
				return nil, unrepresentable("response.usage.prompt_tokens_details." + k)
			}
		}
	}
	if rawDet, ok := obj["completion_tokens_details"]; ok && !isNull(rawDet) {
		det, rerr := c2gemStrictObject(rawDet, map[string]bool{
			"accepted_prediction_tokens": true, "audio_tokens": true,
			"reasoning_tokens": true, "rejected_prediction_tokens": true,
			"text_tokens": true,
		}, "response.usage.completion_tokens_details")
		if rerr != nil {
			return nil, rerr
		}
		for k, v := range det {
			if isNull(v) {
				continue
			}
			n, rerr := responseInt(v)
			if rerr != nil {
				return nil, bad
			}
			if k == "reasoning_tokens" {
				thoughts = n
				continue
			}
			if n != 0 {
				return nil, unrepresentable("response.usage.completion_tokens_details." + k)
			}
		}
	}
	if cached < 0 || cached > prompt {
		return nil, bad
	}
	if thoughts < 0 || thoughts > completion {
		return nil, bad
	}
	sum := prompt + completion
	if sum < prompt || sum < completion {
		return nil, bad
	}
	if total != sum {
		return nil, bad
	}
	usage := map[string]any{
		"promptTokenCount":     prompt,
		"candidatesTokenCount": completion - thoughts,
		"totalTokenCount":      total,
	}
	if thoughts > 0 {
		usage["thoughtsTokenCount"] = thoughts
	}
	if cached > 0 {
		usage["cachedContentTokenCount"] = cached
	}
	return usage, nil
}
