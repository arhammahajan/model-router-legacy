// Responses -> Anthropic usage accounting and envelope validation.
package protocol

import (
	"encoding/json"
	"fmt"
	"strings"
)

func r2aParseUsage(raw json.RawMessage) (input, completion, cacheRead, cacheWrite int, rerr *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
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
		}
	}
	var total, inTotal int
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
			inTotal = n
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
		for k, v := range detRaw {
			switch k {
			case "cached_tokens", "cache_write_tokens", "text_tokens", "audio_tokens", "image_tokens":
			default:
				continue
			}
			if isNull(v) {
				continue
			}
			n, rerr := responseInt(v)
			if rerr != nil {
				return 0, 0, 0, 0, rerr
			}
			switch k {
			case "cached_tokens":
				cacheRead = n
			case "cache_write_tokens":
				cacheWrite = n
			default:
				if n != 0 {
					return 0, 0, 0, 0, unrepresentable("response.usage.input_tokens_details." + k)
				}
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
		for k, v := range detRaw {
			switch k {
			case "reasoning_tokens", "audio_tokens", "text_tokens", "accepted_prediction_tokens", "rejected_prediction_tokens":
			default:
				continue
			}
			if isNull(v) {
				continue
			}
			n, rerr := responseInt(v)
			if rerr != nil {
				return 0, 0, 0, 0, rerr
			}
			if k == "reasoning_tokens" {
				if n != 0 {
					// No Anthropic usage field carries reasoning tokens;
					// folding them into output_tokens would misreport the
					// text total, so refuse explicitly.
					return 0, 0, 0, 0, unrepresentable("response.usage.output_tokens_details.reasoning_tokens")
				}
				continue
			}
			if n != 0 {
				return 0, 0, 0, 0, unrepresentable("response.usage.output_tokens_details." + k)
			}
		}
	}
	if cacheRead < 0 || cacheRead > inTotal {
		return 0, 0, 0, 0, bad
	}
	if cacheWrite < 0 || cacheWrite > inTotal {
		return 0, 0, 0, 0, bad
	}
	if cacheWrite > inTotal-cacheRead {
		return 0, 0, 0, 0, bad
	}
	sum := inTotal + completion
	if sum < inTotal || sum < completion {
		return 0, 0, 0, 0, bad
	}
	if total != sum {
		return 0, 0, 0, 0, bad
	}
	return inTotal - cacheRead - cacheWrite, completion, cacheRead, cacheWrite, nil
}

// r2aValidateResponseEnvelope validates the full Responses response envelope,
// allowing documented request echoes with defaults while failing
// unrepresentable non-default features and unknown non-null members.
func r2aValidateResponseEnvelope(raw json.RawMessage) (map[string]json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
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
			var obj map[string]json.RawMessage
			if err := json.Unmarshal(v, &obj); err != nil || obj == nil {
				return nil, bad
			}
			for rk, rv := range obj {
				switch rk {
				case "effort":
					if isNull(rv) {
						continue
					}
					var s string
					if err := json.Unmarshal(rv, &s); err != nil {
						return nil, bad
					}
				case "summary":
					if isNull(rv) {
						continue
					}
					var arr []json.RawMessage
					if err := json.Unmarshal(rv, &arr); err != nil {
						return nil, bad
					}
				case "generate_summary":
					if isNull(rv) {
						continue
					}
					var s string
					if err := json.Unmarshal(rv, &s); err != nil {
						return nil, bad
					}
				default:
					if isNull(rv) {
						continue
					}
					return nil, unrepresentable("response.reasoning." + rk)
				}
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

// --- Streaming ---

// ResponsesToAnthropicSSETranslator converts a Responses SSE stream into
// Anthropic Messages SSE events, enforcing a typed stream state machine and
// all buffer bounds. A truncated stream (EOF before a terminal completed/
// incomplete event), usage arriving before completion, unfinished tool
// arguments, or any unrepresentable event is a failure, never a synthetic
// success.
//
// Client limitation: Responses reports prompt accounting only in the
// terminal event, so the translator emits message_start with usage zeros as
// placeholders and corrects them authoritatively in the terminal
// message_delta. Downstream clients must use the terminal totals; summing
// the placeholder with cache buckets would underreport.
//
// Terminal consistency is enforced without retaining all text: streamed text
// is hashed (sha256) per block under the Limits bounds, and the repeated
// full payload in response.completed must hash identically. Tool arguments
// are retained under the args bounds (required to validate complete JSON
// objects) and compared compactly.
