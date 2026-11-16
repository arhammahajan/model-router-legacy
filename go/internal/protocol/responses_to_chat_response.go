// Responses -> Chat response translation: complete JSON responses. The
// streaming path lives in chat_responses_stream.go.
//
// Guiding rule for unrepresentable upstream features (reasoning items,
// audio/image/service tools, annotations, logprobs, unknown usage members,
// unknown stop reasons, unknown item types) is: fail the translation with
// HTTP 502. A truncated or contradictory response never produces a success
// marker. Errors are value-free: they name field paths, never content.
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"time"
)

// TranslateResponsesJSONToChat converts one Responses response into a Chat
// Completions response for the public model name.
func TranslateResponsesJSONToChat(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var top map[string]json.RawMessage
	if err := dec.Decode(&top); err != nil || top == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	obj, rerr := strictObject(raw, map[string]bool{
		"id": true, "object": true, "created_at": true, "model": true,
		"status": true, "output": true, "usage": true,
		"error": true, "incomplete_details": true,
	}, "response")
	if rerr != nil {
		return nil, rerr
	}
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what)}
	}
	id, rerr := responseString(obj, "id")
	if rerr != nil {
		return nil, rerr
	}
	_ = id
	if _, rerr := responseString(obj, "model"); rerr != nil {
		return nil, rerr
	}
	if rawObj, ok := obj["object"]; ok && !isNull(rawObj) {
		var o string
		if err := json.Unmarshal(rawObj, &o); err != nil || o != "response" {
			return nil, bad
		}
	}
	if rawCreated, ok := obj["created_at"]; ok && !isNull(rawCreated) {
		if _, rerr := r2cResponseInt(rawCreated); rerr != nil {
			return nil, bad
		}
	}
	rawStatus, ok := obj["status"]
	if !ok || isNull(rawStatus) {
		return nil, bad
	}
	var status string
	if err := json.Unmarshal(rawStatus, &status); err != nil {
		return nil, bad
	}
	if rawErr, ok := obj["error"]; ok && !isNull(rawErr) {
		// Any concrete error object means the generation did not produce
		// translatable content. Failed generations never become a fake stop.
		var errObj map[string]json.RawMessage
		if err := json.Unmarshal(rawErr, &errObj); err != nil {
			return nil, bad
		}
		if len(errObj) > 0 {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream response reported an error"}
		}
	}
	var finish string
	var allowContent bool
	switch status {
	case "completed":
		allowContent = true
	case "incomplete":
		rawDet, ok := obj["incomplete_details"]
		if !ok || isNull(rawDet) {
			return nil, bad
		}
		det, rerr := strictObject(rawDet, map[string]bool{"reason": true}, "response.incomplete_details")
		if rerr != nil {
			return nil, rerr
		}
		rawReason, ok := det["reason"]
		if !ok || isNull(rawReason) {
			return nil, bad
		}
		var reason string
		if err := json.Unmarshal(rawReason, &reason); err != nil {
			return nil, bad
		}
		switch reason {
		case "max_output_tokens":
			finish = "length"
		case "content_filter":
			finish = "content_filter"
		default:
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream stop reason %q has no Chat representation", reason)}
		}
		allowContent = true
	case "failed":
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream response reported an error"}
	default:
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Chat representation", status)}
	}

	rawOut, ok := obj["output"]
	if !ok || isNull(rawOut) {
		return nil, bad
	}
	var items []json.RawMessage
	if err := json.Unmarshal(rawOut, &items); err != nil || items == nil {
		return nil, bad
	}
	text, refusal, calls, rerr := r2cDecodeOutput(items, lim)
	if rerr != nil {
		return nil, rerr
	}
	if !allowContent {
		return nil, bad
	}
	if len(calls) > lim.MaxToolCalls {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
	}
	if refusal != "" && len(calls) > 0 {
		return nil, unrepresentable("response.output refusal with function calls")
	}
	if finish == "" {
		if refusal != "" {
			finish = "content_filter"
		} else if len(calls) > 0 {
			finish = "tool_calls"
		} else {
			finish = "stop"
		}
	} else if finish == "length" || finish == "content_filter" {
		// Incomplete terminal keeps its mapped finish even with calls.
	} else {
		return nil, bad
	}

	rawUsage, ok := obj["usage"]
	if !ok || isNull(rawUsage) {
		return nil, bad
	}
	inTokens, outTokens, cacheRead, rerr := r2cParseUsage(rawUsage)
	if rerr != nil {
		return nil, rerr
	}
	_ = cacheRead

	message := map[string]any{"role": "assistant", "content": text}
	if refusal != "" {
		message["refusal"] = refusal
	}
	if len(calls) > 0 {
		wire := make([]any, 0, len(calls))
		for _, c := range calls {
			wire = append(wire, map[string]any{
				"id":   c.ChatID,
				"type": "function",
				"function": map[string]any{
					"name":      c.Name,
					"arguments": string(c.Arguments),
				},
			})
		}
		message["tool_calls"] = wire
		// Chat uses call_id identity as the tool_call id; the Responses
		// item id (fc_...) is response-item identity, not the call identity.
	}
	total := inTokens + outTokens
	if total < inTokens || total < outTokens {
		return nil, bad
	}
	usageOut := map[string]any{
		"prompt_tokens":     inTokens,
		"completion_tokens": outTokens,
		"total_tokens":      total,
	}
	if cacheRead > 0 {
		usageOut["prompt_tokens_details"] = map[string]any{"cached_tokens": cacheRead}
	}
	out := map[string]any{
		"id":      newChatID(false),
		"object":  "chat.completion",
		"created": time.Now().Unix(),
		"model":   publicModel,
		"choices": []any{map[string]any{
			"index": 0, "message": message, "finish_reason": finish,
		}},
		"usage": usageOut,
	}
	data, err := json.Marshal(out)
	if err != nil {
		return nil, &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream response"}
	}
	return data, nil
}

// r2cToolCall is a validated Responses function_call for Chat rendering.
// ChatID carries the Responses call_id (the stable call identity); ItemID is
// the Responses item id (fc_...) and is never used as the Chat identity.
type r2cToolCall struct {
	ChatID    string
	Name      string
	Arguments json.RawMessage
}

// r2cDecodeOutput splits Responses output items into concatenated text,
// concatenated refusal text, and ordered function calls. Only message items
// with output_text/refusal content and function_call items are supported;
// every other item type fails closed.
func r2cDecodeOutput(items []json.RawMessage, lim Limits) (string, string, []r2cToolCall, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what)}
	}
	var text strings.Builder
	var refusal strings.Builder
	var calls []r2cToolCall
	seenCall := map[string]bool{}
	seenItem := map[string]bool{}
	totalArgs := 0
	for oi, raw := range items {
		var probe struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal(raw, &probe); err != nil || probe.Type == "" {
			return "", "", nil, bad
		}
		switch probe.Type {
		case "message":
			msg, rerr := strictObject(raw, map[string]bool{
				"id": true, "type": true, "role": true, "content": true, "status": true,
			}, fmt.Sprintf("response.output[%d]", oi))
			if rerr != nil {
				return "", "", nil, rerr
			}
			var role string
			if rawRole, ok := msg["role"]; !ok || json.Unmarshal(rawRole, &role) != nil || role != "assistant" {
				return "", "", nil, bad
			}
			if rawSt, ok := msg["status"]; ok && !isNull(rawSt) {
				var st string
				if err := json.Unmarshal(rawSt, &st); err != nil ||
					(st != "completed" && st != "incomplete") {
					return "", "", nil, bad
				}
			}
			if rawID, ok := msg["id"]; ok && !isNull(rawID) {
				var mid string
				if err := json.Unmarshal(rawID, &mid); err != nil || strings.TrimSpace(mid) == "" {
					return "", "", nil, bad
				}
				if seenItem[mid] {
					return "", "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: "Upstream returned conflicting response item identities"}
				}
				seenItem[mid] = true
			}
			rawContent, ok := msg["content"]
			if !ok || isNull(rawContent) {
				return "", "", nil, bad
			}
			var parts []json.RawMessage
			if err := json.Unmarshal(rawContent, &parts); err != nil || parts == nil {
				return "", "", nil, bad
			}
			for pi, praw := range parts {
				part, rerr := strictObject(praw, map[string]bool{
					"type": true, "text": true, "annotations": true, "logprobs": true,
					"refusal": true,
				}, fmt.Sprintf("response.output[%d].content[%d]", oi, pi))
				if rerr != nil {
					return "", "", nil, rerr
				}
				var ptype string
				if err := json.Unmarshal(part["type"], &ptype); err != nil {
					return "", "", nil, bad
				}
				switch ptype {
				case "output_text":
					rawT, ok := part["text"]
					if !ok || isNull(rawT) {
						return "", "", nil, bad
					}
					var s string
					if err := json.Unmarshal(rawT, &s); err != nil {
						return "", "", nil, bad
					}
					if rawAnn, ok := part["annotations"]; ok && !isNull(rawAnn) {
						var anns []json.RawMessage
						if err := json.Unmarshal(rawAnn, &anns); err != nil || len(anns) > 0 {
							return "", "", nil, unrepresentable(fmt.Sprintf("response.output[%d].content[%d].annotations", oi, pi))
						}
					}
					if rawLP, ok := part["logprobs"]; ok && !isNull(rawLP) {
						var lps []json.RawMessage
						if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
							return "", "", nil, unrepresentable(fmt.Sprintf("response.output[%d].content[%d].logprobs", oi, pi))
						}
					}
					text.WriteString(s)
				case "refusal":
					rawR, ok := part["refusal"]
					if !ok || isNull(rawR) {
						return "", "", nil, bad
					}
					var s string
					if err := json.Unmarshal(rawR, &s); err != nil {
						return "", "", nil, bad
					}
					refusal.WriteString(s)
				default:
					return "", "", nil, unrepresentable(fmt.Sprintf("response.output[%d].content[%d].type", oi, pi))
				}
			}
		case "function_call":
			fc, rerr := strictObject(raw, map[string]bool{
				"type": true, "id": true, "call_id": true, "name": true,
				"arguments": true, "status": true, "namespace": true,
				"caller": true, "async": true,
			}, fmt.Sprintf("response.output[%d]", oi))
			if rerr != nil {
				return "", "", nil, rerr
			}
			for _, k := range []string{"namespace", "caller", "async"} {
				if rawV, ok := fc[k]; ok && !isNull(rawV) {
					// Namespaced/async/programmatic calls are native
					// execution contracts beyond the reviewed scope.
					if k == "async" {
						var b bool
						if err := json.Unmarshal(rawV, &b); err != nil {
							return "", "", nil, bad
						}
						if b {
							return "", "", nil, unrepresentable(fmt.Sprintf("response.output[%d].%s", oi, k))
						}
						continue
					}
					return "", "", nil, unrepresentable(fmt.Sprintf("response.output[%d].%s", oi, k))
				}
			}
			var callID, name string
			if rawC, ok := fc["call_id"]; !ok || json.Unmarshal(rawC, &callID) != nil || strings.TrimSpace(callID) == "" {
				return "", "", nil, bad
			}
			if err := validateToolName(callID); err != nil {
				return "", "", nil, bad
			}
			if rawN, ok := fc["name"]; !ok || json.Unmarshal(rawN, &name) != nil || strings.TrimSpace(name) == "" {
				return "", "", nil, bad
			}
			if err := validateToolName(name); err != nil {
				return "", "", nil, bad
			}
			if seenCall[callID] {
				return "", "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
			seenCall[callID] = true
			if rawI, ok := fc["id"]; ok && !isNull(rawI) {
				var iid string
				if err := json.Unmarshal(rawI, &iid); err != nil || strings.TrimSpace(iid) == "" {
					return "", "", nil, bad
				}
				if seenItem[iid] {
					return "", "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: "Upstream returned conflicting response item identities"}
				}
				seenItem[iid] = true
			}
			if rawSt, ok := fc["status"]; ok && !isNull(rawSt) {
				var st string
				if err := json.Unmarshal(rawSt, &st); err != nil ||
					(st != "completed" && st != "incomplete") {
					return "", "", nil, bad
				}
			}
			args := json.RawMessage("{}")
			if rawA, ok := fc["arguments"]; ok && !isNull(rawA) {
				var s string
				if err := json.Unmarshal(rawA, &s); err != nil {
					return "", "", nil, bad
				}
				if strings.TrimSpace(s) != "" {
					compacted, rerr := compactChatArgs(
						fmt.Sprintf("response.output[%d].arguments", oi), s, lim)
					if rerr != nil {
						return "", "", nil, rerr
					}
					args = compacted
				}
			}
			totalArgs += len(args)
			if len(args) > lim.MaxArgsChars || totalArgs > lim.MaxStreamArgsChars {
				return "", "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
			calls = append(calls, r2cToolCall{ChatID: callID, Name: name, Arguments: args})
		default:
			return "", "", nil, unrepresentable(fmt.Sprintf("response.output[%d].type", oi))
		}
	}
	return text.String(), refusal.String(), calls, nil
}

// r2cResponseInt parses a non-negative JSON integer literal exactly.
func r2cResponseInt(raw json.RawMessage) (int, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	lit := strings.TrimSpace(string(raw))
	if lit == "" {
		return 0, bad
	}
	for i := 0; i < len(lit); i++ {
		if lit[i] < '0' || lit[i] > '9' {
			return 0, bad
		}
	}
	var n json.Number
	if err := json.Unmarshal(raw, &n); err != nil {
		return 0, bad
	}
	i, err := n.Int64()
	if err != nil || i < 0 {
		return 0, bad
	}
	return int(i), nil
}

// r2cParseUsage validates one Responses usage object. Per the Responses
// contract, input_tokens already includes cached tokens; the Chat contract
// reports prompt_tokens including cached tokens with the cached share
// detailed separately. Returning prompt=input preserves the total without
// double counting. total_tokens must equal input+output exactly. Nonzero
// reasoning/audio/service accounting has no reviewed Chat mapping and fails.
func r2cParseUsage(raw json.RawMessage) (input, completion, cacheRead int, rerr *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what)}
	}
	obj, rerr := strictObject(raw, map[string]bool{
		"input_tokens": true, "input_tokens_details": true,
		"output_tokens": true, "output_tokens_details": true,
		"total_tokens": true,
	}, "response.usage")
	if rerr != nil {
		return 0, 0, 0, rerr
	}
	var total int
	for _, k := range []string{"input_tokens", "output_tokens", "total_tokens"} {
		rawN, ok := obj[k]
		if !ok || isNull(rawN) {
			return 0, 0, 0, bad
		}
		n, rerr := r2cResponseInt(rawN)
		if rerr != nil {
			return 0, 0, 0, rerr
		}
		switch k {
		case "input_tokens":
			input = n
		case "output_tokens":
			completion = n
		case "total_tokens":
			total = n
		}
	}
	if rawDet, ok := obj["input_tokens_details"]; ok && !isNull(rawDet) {
		det, rerr := strictObject(rawDet, map[string]bool{
			"cached_tokens": true, "text_tokens": true, "audio_tokens": true,
			"image_tokens": true,
		}, "response.usage.input_tokens_details")
		if rerr != nil {
			return 0, 0, 0, rerr
		}
		for k, v := range det {
			if isNull(v) {
				continue
			}
			n, rerr := r2cResponseInt(v)
			if rerr != nil {
				return 0, 0, 0, bad
			}
			if k == "cached_tokens" {
				cacheRead = n
				continue
			}
			if n != 0 {
				return 0, 0, 0, unrepresentable("response.usage.input_tokens_details." + k)
			}
		}
	}
	if rawDet, ok := obj["output_tokens_details"]; ok && !isNull(rawDet) {
		det, rerr := strictObject(rawDet, map[string]bool{
			"reasoning_tokens": true, "audio_tokens": true, "text_tokens": true,
			"accepted_prediction_tokens": true, "rejected_prediction_tokens": true,
		}, "response.usage.output_tokens_details")
		if rerr != nil {
			return 0, 0, 0, rerr
		}
		for k, v := range det {
			if isNull(v) {
				continue
			}
			n, rerr := r2cResponseInt(v)
			if rerr != nil {
				return 0, 0, 0, bad
			}
			if n != 0 {
				return 0, 0, 0, unrepresentable("response.usage.output_tokens_details." + k)
			}
		}
	}
	if input < 0 || completion < 0 {
		return 0, 0, 0, bad
	}
	if cacheRead < 0 || cacheRead > input {
		return 0, 0, 0, bad
	}
	sum := input + completion
	if sum < input || sum < completion {
		return 0, 0, 0, bad
	}
	if total != sum {
		return 0, 0, 0, bad
	}
	return input, completion, cacheRead, nil
}
