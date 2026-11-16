// Responses -> Chat response translation: complete JSON responses decode
// once via DecodeResponsesResponse and render via EncodeChatResponse. The
// streaming path lives in chat_responses_stream.go.
//
// Guiding rule for unrepresentable upstream features (reasoning items,
// audio/image/service tools, annotations, logprobs, unknown usage members,
// unknown stop reasons, unknown item types) is: fail the translation with
// HTTP 502. A truncated or contradictory response never produces a success
// marker. Errors are value-free: they name field paths, never content.
package protocol

import (
	"encoding/json"
	"fmt"
	"strings"
)

// TranslateResponsesJSONToChat converts one Responses response into a Chat
// Completions response for the public model name.
//
// Compatibility wrapper selecting (Responses source decoder,
// Chat target encoder); it retains no pair semantics of its own.
func TranslateResponsesJSONToChat(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	resp, rerr := DecodeResponsesResponse(raw, lim)
	if rerr != nil {
		return nil, rerr
	}
	return EncodeChatResponse(resp, publicModel)
}

// r2cParseUsage validates one Responses usage object. Per the Responses
// contract, input_tokens already includes cached tokens; the Chat contract
// reports prompt_tokens including cached tokens with the cached share
// detailed separately. Returning prompt=input preserves the total without
// double counting. total_tokens must equal input+output exactly. Reasoning
// tokens are exact accounting in Chat completion_tokens_details (not exposed
// reasoning text) and map when they are a scalar subset of output_tokens.
// Nonzero reasoning output items still fail via output validation; unknown
// accounting members fail. Zero ordinary details validate; unknown null
// members are accepted as newer defaults, unknown non-null members fail.
//
// Streaming-row owner: the complete-JSON path now decodes via
// DecodeResponsesResponse (parseResponsesIRUsage) and only the Responses
// streaming terminal (chat_responses_stream.go) still calls this parser.
// It stays until the streaming row migrates; do not add new callers.
func r2cParseUsage(raw json.RawMessage) (input, completion, cacheRead, reasoning int, rerr *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what)}
	}
	var rawObj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &rawObj); err != nil || rawObj == nil {
		return 0, 0, 0, 0, bad
	}
	for k, v := range rawObj {
		switch k {
		case "input_tokens", "input_tokens_details", "output_tokens", "output_tokens_details", "total_tokens":
		default:
			if isNull(v) {
				continue
			}
			return 0, 0, 0, 0, unrepresentable("response.usage." + k)
		}
	}
	obj := map[string]json.RawMessage{}
	for k, v := range rawObj {
		switch k {
		case "input_tokens", "input_tokens_details", "output_tokens", "output_tokens_details", "total_tokens":
			obj[k] = v
		default:
			// null unknowns dropped; non-null already rejected.
		}
	}
	var total int
	for _, k := range []string{"input_tokens", "output_tokens", "total_tokens"} {
		rawN, ok := obj[k]
		if !ok || isNull(rawN) {
			return 0, 0, 0, 0, bad
		}
		n, rerr := responseInt(rawN)
		if rerr != nil {
			return 0, 0, 0, 0, rerr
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
		var detRaw map[string]json.RawMessage
		if err := json.Unmarshal(rawDet, &detRaw); err != nil || detRaw == nil {
			return 0, 0, 0, 0, bad
		}
		for k, v := range detRaw {
			switch k {
			case "cached_tokens", "cache_write_tokens", "text_tokens", "audio_tokens", "image_tokens":
			default:
				if isNull(v) {
					continue
				}
				return 0, 0, 0, 0, unrepresentable("response.usage.input_tokens_details." + k)
			}
		}
		det := map[string]json.RawMessage{}
		for k, v := range detRaw {
			switch k {
			case "cached_tokens", "cache_write_tokens", "text_tokens", "audio_tokens", "image_tokens":
				det[k] = v
			default:
				// null unknowns already allowed above; drop them.
			}
		}
		for k, v := range det {
			if isNull(v) {
				continue
			}
			n, rerr := responseInt(v)
			if rerr != nil {
				return 0, 0, 0, 0, bad
			}
			if k == "cached_tokens" {
				cacheRead = n
				continue
			}
			if n != 0 {
				return 0, 0, 0, 0, unrepresentable("response.usage.input_tokens_details." + k)
			}
		}
	}
	if rawDet, ok := obj["output_tokens_details"]; ok && !isNull(rawDet) {
		var detRaw map[string]json.RawMessage
		if err := json.Unmarshal(rawDet, &detRaw); err != nil || detRaw == nil {
			return 0, 0, 0, 0, bad
		}
		for k, v := range detRaw {
			switch k {
			case "reasoning_tokens", "audio_tokens", "text_tokens", "accepted_prediction_tokens", "rejected_prediction_tokens":
			default:
				if isNull(v) {
					continue
				}
				return 0, 0, 0, 0, unrepresentable("response.usage.output_tokens_details." + k)
			}
		}
		det := map[string]json.RawMessage{}
		for k, v := range detRaw {
			switch k {
			case "reasoning_tokens", "audio_tokens", "text_tokens", "accepted_prediction_tokens", "rejected_prediction_tokens":
				det[k] = v
			default:
			}
		}
		for k, v := range det {
			if isNull(v) {
				continue
			}
			n, rerr := responseInt(v)
			if rerr != nil {
				return 0, 0, 0, 0, bad
			}
			if k == "reasoning_tokens" {
				reasoning = n
				continue
			}
			if n != 0 {
				return 0, 0, 0, 0, unrepresentable("response.usage.output_tokens_details." + k)
			}
		}
	}
	if input < 0 || completion < 0 {
		return 0, 0, 0, 0, bad
	}
	if cacheRead < 0 || cacheRead > input {
		return 0, 0, 0, 0, bad
	}
	if reasoning < 0 || reasoning > completion {
		return 0, 0, 0, 0, bad
	}
	sum := input + completion
	if sum < input || sum < completion {
		return 0, 0, 0, 0, bad
	}
	if total != sum {
		return 0, 0, 0, 0, bad
	}
	return input, completion, cacheRead, reasoning, nil
}

// r2cValidateCreatedAt accepts integer or float unix timestamps (the official
// sample uses 1746989954.0). Quoted strings, bools and non-finite numbers
// fail.
func r2cValidateCreatedAt(raw json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	lit := strings.TrimSpace(string(raw))
	if lit == "" || lit[0] == '"' || lit[0] == '\'' {
		return bad
	}
	var n json.Number
	if err := json.Unmarshal(raw, &n); err != nil {
		return bad
	}
	f, err := n.Float64()
	if err != nil {
		return bad
	}
	if f != f || f > 1e18 || f < -1e18 {
		return bad
	}
	// NaN/Inf check without importing math: Float64 already rejects Inf?
	// Guard overflow via string check.
	if lit == "NaN" || lit == "Infinity" || lit == "-Infinity" {
		return bad
	}
	return nil
}

// r2cValidateResponseEnvelope validates the full Responses response envelope,
// allowing documented request echoes with defaults while failing
// unrepresentable non-default features and unknown non-null members.
//
// Streaming-row owner: the complete-JSON path now validates via
// responsesSourceEnvelope and only the Responses streaming lifecycle
// (chat_responses_stream.go) still calls this validator. It stays until
// the streaming row migrates; do not add new callers.
func r2cValidateResponseEnvelope(raw json.RawMessage) (map[string]json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what)}
	}
	var top map[string]json.RawMessage
	if err := json.Unmarshal(raw, &top); err != nil || top == nil {
		return nil, bad
	}
	core := map[string]bool{
		"id": true, "object": true, "created_at": true, "model": true,
		"status": true, "output": true, "usage": true,
		"error": true, "incomplete_details": true,
	}
	for k, v := range top {
		if core[k] {
			continue
		}
		if isNull(v) {
			continue
		}
		switch k {
		case "background":
			var b bool
			if err := json.Unmarshal(v, &b); err != nil {
				return nil, bad
			}
			if b {
				return nil, unrepresentable("response.background")
			}
		case "instructions":
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return nil, bad
			}
		case "max_output_tokens":
			if _, rerr := responseInt(v); rerr != nil {
				return nil, bad
			}
		case "parallel_tool_calls":
			var b bool
			if err := json.Unmarshal(v, &b); err != nil {
				return nil, bad
			}
		case "previous_response_id":
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return nil, bad
			}
		case "reasoning":
			if rerr := validateResponsesReasoningEcho(v); rerr != nil {
				return nil, rerr
			}
		case "store":
			var b bool
			if err := json.Unmarshal(v, &b); err != nil {
				return nil, bad
			}
		case "temperature", "top_p":
			lit := strings.TrimSpace(string(v))
			if lit == "" || lit[0] == '"' || lit[0] == '\'' {
				return nil, bad
			}
			var n json.Number
			if err := json.Unmarshal(v, &n); err != nil {
				return nil, bad
			}
			if _, err := n.Float64(); err != nil {
				return nil, bad
			}
		case "text":
			var obj map[string]json.RawMessage
			if err := json.Unmarshal(v, &obj); err != nil || obj == nil {
				return nil, bad
			}
			for tk, tv := range obj {
				if tk != "format" {
					if isNull(tv) {
						continue
					}
					return nil, unrepresentable("response.text." + tk)
				}
				var fmtObj map[string]json.RawMessage
				if err := json.Unmarshal(tv, &fmtObj); err != nil || fmtObj == nil {
					return nil, bad
				}
				for fk, fv := range fmtObj {
					if fk != "type" {
						if isNull(fv) {
							continue
						}
						return nil, unrepresentable("response.text.format." + fk)
					}
					var t string
					if err := json.Unmarshal(fv, &t); err != nil || t != "text" {
						if err != nil {
							return nil, bad
						}
						return nil, unrepresentable("response.text.format.type")
					}
				}
			}
		case "tool_choice":
			var s string
			if err := json.Unmarshal(v, &s); err == nil {
				if s != "auto" && s != "none" && s != "required" {
					return nil, bad
				}
			} else {
				var obj map[string]json.RawMessage
				if err := json.Unmarshal(v, &obj); err != nil || obj == nil {
					return nil, bad
				}
				// Named/object choices are echoes; output determines mapping.
			}
		case "tools":
			var arr []json.RawMessage
			if err := json.Unmarshal(v, &arr); err != nil {
				return nil, bad
			}
		case "truncation":
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return nil, bad
			}
			if s != "auto" && s != "disabled" {
				return nil, unrepresentable("response.truncation")
			}
		case "user":
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return nil, bad
			}
		case "metadata":
			var obj map[string]json.RawMessage
			if err := json.Unmarshal(v, &obj); err != nil || obj == nil {
				return nil, bad
			}
		case "service_tier":
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return nil, bad
			}
		case "completed_at":
			if rerr := r2cValidateCreatedAt(v); rerr != nil {
				return nil, bad
			}
		default:
			return nil, unrepresentable("response." + k)
		}
	}
	return top, nil
}
