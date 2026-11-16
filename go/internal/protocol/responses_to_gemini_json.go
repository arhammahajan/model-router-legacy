// Responses -> Gemini response translation: complete JSON responses. The
// streaming paths live in responses_to_gemini_stream.go (SSE) and
// responses_to_gemini_stream_array.go (incremental JSON array).
//
// This is a direct translation: Responses output items become Gemini
// parts in output order, and Responses usage becomes Gemini
// usageMetadata. It is never composed via Chat JSON or a Chat
// translator.
//
// Guiding rule for unrepresentable upstream features (refusal items,
// audio/image/service tools, annotations, logprobs, unknown usage
// members, unknown stop reasons, unknown item types) is: fail the
// translation with HTTP 502, in both strict and lossy modes. A truncated
// or contradictory response never produces a success marker. Errors are
// value-free: they name field paths, never content or secrets.
//
// Call identity: the Responses call_id is the stable call identity and
// is preserved exactly as the Gemini functionCall id (opaque provider
// handle, never constrained by the tool-name grammar). The Responses
// item id (fc_...) is response-item identity, validated for conflicts
// but never used as the call identity.
//
// Usage contract (established, not silently dropped): per the Responses
// contract input_tokens already includes cached tokens and per the
// Gemini REST contract promptTokenCount still includes the cached share
// (cachedContentTokenCount), while thoughtsTokenCount is the reasoning
// share of candidates. total_tokens must equal input+output exactly with
// overflow checks; cached is a subset of input and reasoning a subset of
// output. Any other nonzero accounting detail has no Gemini
// representation and fails closed.
//
// Source contracts (primary references):
//
//	GenerateContentResponse/Candidate/usageMetadata:
//	https://ai.google.dev/api/generate-content
//	Responses create/streaming (response object, output items, usage):
//	https://developers.openai.com/api/reference/resources/responses/methods/create
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// TranslateResponsesJSONToGemini converts one Responses response into a
// Gemini GenerateContentResponse for the public model name. The public
// model is restored as modelVersion and the upstream Responses id as
// responseId; the candidate index is always 0.
func TranslateResponsesJSONToGemini(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var top map[string]json.RawMessage
	if err := dec.Decode(&top); err != nil || top == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	obj, rerr := r2gValidateResponseEnvelope(raw)
	if rerr != nil {
		return nil, rerr
	}
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	id, rerr := responseString(obj, "id")
	if rerr != nil {
		return nil, rerr
	}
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
		if rerr := r2cValidateCreatedAt(rawCreated); rerr != nil {
			return nil, rerr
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
		var errObj map[string]json.RawMessage
		if err := json.Unmarshal(rawErr, &errObj); err != nil {
			return nil, bad
		}
		if len(errObj) > 0 {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream response reported an error"}
		}
	}
	finish := ""
	switch status {
	case "completed":
		finish = "STOP"
	case "incomplete":
		rawDet, ok := obj["incomplete_details"]
		if !ok || isNull(rawDet) {
			return nil, bad
		}
		det, rerr := c2gemStrictObject(rawDet, map[string]bool{"reason": true}, "response.incomplete_details")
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
			finish = "MAX_TOKENS"
		case "content_filter":
			finish = "SAFETY"
		default:
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream stop reason %q has no Gemini representation", reason)}
		}
	case "failed":
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream response reported an error"}
	default:
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Gemini representation", status)}
	}
	rawOut, ok := obj["output"]
	if !ok || isNull(rawOut) {
		return nil, bad
	}
	var items []json.RawMessage
	if err := json.Unmarshal(rawOut, &items); err != nil || items == nil {
		return nil, bad
	}
	parts, malformed, rerr := r2gDecodeOutput(items, lim)
	if rerr != nil {
		return nil, rerr
	}
	if malformed {
		finish = "MALFORMED_FUNCTION_CALL"
	}
	rawUsage, ok := obj["usage"]
	if !ok || isNull(rawUsage) {
		return nil, bad
	}
	usage, rerr := r2gParseUsage(rawUsage)
	if rerr != nil {
		return nil, rerr
	}
	out := map[string]any{
		"candidates": []any{map[string]any{
			"content":      map[string]any{"role": "model", "parts": parts},
			"index":        0,
			"finishReason": finish,
		}},
		"modelVersion":  publicModel,
		"responseId":    id,
		"usageMetadata": usage,
	}
	data, err := json.Marshal(out)
	if err != nil {
		return nil, &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream response"}
	}
	return data, nil
}

// r2gToolCall is one validated Responses function_call for Gemini rendering.
type r2gToolCall struct {
	CallID    string
	Name      string
	Arguments json.RawMessage
}

// r2gDecodeOutput splits Responses output items into ordered Gemini parts.
// Text comes from message items with output_text content; calls come from
// function_call items; both keep output order. Malformed tool calls (bad
// name, non-object args string) are omitted and reported via malformed,
// which the caller maps to MALFORMED_FUNCTION_CALL; anything
// unrepresentable is a 502.
func r2gDecodeOutput(items []json.RawMessage, lim Limits) ([]any, bool, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what)}
	}
	parts := []any{}
	seenCall := map[string]bool{}
	seenItem := map[string]bool{}
	totalArgs := 0
	malformed := false
	for oi, raw := range items {
		var probe struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal(raw, &probe); err != nil || probe.Type == "" {
			return nil, false, bad
		}
		switch probe.Type {
		case "message":
			msg, rerr := c2gemStrictObject(raw, map[string]bool{
				"id": true, "type": true, "role": true, "content": true, "status": true,
			}, fmt.Sprintf("response.output[%d]", oi))
			if rerr != nil {
				return nil, false, rerr
			}
			var role string
			if rawRole, ok := msg["role"]; !ok || json.Unmarshal(rawRole, &role) != nil || role != "assistant" {
				return nil, false, bad
			}
			if rawSt, ok := msg["status"]; ok && !isNull(rawSt) {
				var st string
				if err := json.Unmarshal(rawSt, &st); err != nil ||
					(st != "completed" && st != "incomplete") {
					return nil, false, bad
				}
			}
			if rawID, ok := msg["id"]; ok && !isNull(rawID) {
				var mid string
				if err := json.Unmarshal(rawID, &mid); err != nil || strings.TrimSpace(mid) == "" {
					return nil, false, bad
				}
				if seenItem[mid] {
					return nil, false, &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: "Upstream returned conflicting response item identities"}
				}
				seenItem[mid] = true
			}
			rawContent, ok := msg["content"]
			if !ok || isNull(rawContent) {
				return nil, false, bad
			}
			var cparts []json.RawMessage
			if err := json.Unmarshal(rawContent, &cparts); err != nil || cparts == nil {
				return nil, false, bad
			}
			var sb strings.Builder
			for pi, praw := range cparts {
				part, rerr := c2gemStrictObject(praw, map[string]bool{
					"type": true, "text": true, "annotations": true, "logprobs": true,
					"refusal": true,
				}, fmt.Sprintf("response.output[%d].content[%d]", oi, pi))
				if rerr != nil {
					return nil, false, rerr
				}
				var ptype string
				if err := json.Unmarshal(part["type"], &ptype); err != nil {
					return nil, false, bad
				}
				switch ptype {
				case "output_text":
					rawT, ok := part["text"]
					if !ok || isNull(rawT) {
						return nil, false, bad
					}
					var s string
					if err := json.Unmarshal(rawT, &s); err != nil {
						return nil, false, bad
					}
					if rawAnn, ok := part["annotations"]; ok && !isNull(rawAnn) {
						var anns []json.RawMessage
						if err := json.Unmarshal(rawAnn, &anns); err != nil || len(anns) > 0 {
							return nil, false, unrepresentable(fmt.Sprintf("response.output[%d].content[%d].annotations", oi, pi))
						}
					}
					if rawLP, ok := part["logprobs"]; ok && !isNull(rawLP) {
						var lps []json.RawMessage
						if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
							return nil, false, unrepresentable(fmt.Sprintf("response.output[%d].content[%d].logprobs", oi, pi))
						}
					}
					sb.WriteString(s)
				case "refusal":
					return nil, false, unrepresentable(fmt.Sprintf("response.output[%d].content[%d].refusal", oi, pi))
				default:
					return nil, false, unrepresentable(fmt.Sprintf("response.output[%d].content[%d].type", oi, pi))
				}
			}
			if sb.Len() > 0 {
				parts = append(parts, map[string]any{"text": sb.String()})
			}
		case "function_call":
			fc, rerr := c2gemStrictObject(raw, map[string]bool{
				"type": true, "id": true, "call_id": true, "name": true,
				"arguments": true, "status": true, "namespace": true,
				"caller": true, "async": true,
			}, fmt.Sprintf("response.output[%d]", oi))
			if rerr != nil {
				return nil, false, rerr
			}
			for _, k := range []string{"namespace", "caller"} {
				if rawV, ok := fc[k]; ok && !isNull(rawV) {
					return nil, false, unrepresentable(fmt.Sprintf("response.output[%d].%s", oi, k))
				}
			}
			if rawA, ok := fc["async"]; ok && !isNull(rawA) {
				var bAsync bool
				if err := json.Unmarshal(rawA, &bAsync); err != nil {
					return nil, false, bad
				}
				if bAsync {
					return nil, false, unrepresentable(fmt.Sprintf("response.output[%d].async", oi))
				}
			}
			var callID string
			if rawC, ok := fc["call_id"]; !ok || json.Unmarshal(rawC, &callID) != nil || strings.TrimSpace(callID) == "" {
				return nil, false, bad
			}
			// Call IDs are opaque provider handles: preserve any bounded
			// nonempty string exactly; the tool-name grammar is never
			// imposed on them.
			if err := validateCallID(callID, lim); err != nil {
				return nil, false, bad
			}
			var name string
			if rawN, ok := fc["name"]; !ok || json.Unmarshal(rawN, &name) != nil || strings.TrimSpace(name) == "" {
				malformed = true
				continue
			}
			if err := validateToolName(name); err != nil {
				malformed = true
				continue
			}
			if seenCall[callID] {
				return nil, false, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
			seenCall[callID] = true
			if rawI, ok := fc["id"]; ok && !isNull(rawI) {
				var iid string
				if err := json.Unmarshal(rawI, &iid); err != nil || strings.TrimSpace(iid) == "" {
					return nil, false, bad
				}
				if seenItem[iid] {
					return nil, false, &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: "Upstream returned conflicting response item identities"}
				}
				seenItem[iid] = true
			}
			if rawSt, ok := fc["status"]; ok && !isNull(rawSt) {
				var st string
				if err := json.Unmarshal(rawSt, &st); err != nil ||
					(st != "completed" && st != "incomplete") {
					return nil, false, bad
				}
			}
			args := json.RawMessage("{}")
			if rawA, ok := fc["arguments"]; ok && !isNull(rawA) {
				var s string
				if err := json.Unmarshal(rawA, &s); err != nil {
					malformed = true
					continue
				}
				if strings.TrimSpace(s) != "" {
					if len(s) > lim.MaxArgsChars {
						return nil, false, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
					}
					compacted, rerr := c2gemCompactArgs(
						fmt.Sprintf("response.output[%d].arguments", oi), s, lim)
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
			if callID != "" {
				call["id"] = callID
			}
			parts = append(parts, map[string]any{"functionCall": call})
		default:
			return nil, false, unrepresentable(fmt.Sprintf("response.output[%d].type", oi))
		}
	}
	if len(seenCall) > lim.MaxToolCalls {
		return nil, false, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
	}
	if parts == nil {
		parts = []any{}
	}
	return parts, malformed, nil
}

// r2gParseUsage validates one Responses usage object and renders the
// Gemini usageMetadata contract. Per the Responses contract input_tokens
// already includes cached tokens, and per the Gemini REST contract
// promptTokenCount still includes the cached share
// (cachedContentTokenCount) while thoughtsTokenCount is the reasoning
// share of candidates. total_tokens must equal input+output exactly
// (with overflow checks); cached is a subset of input and reasoning a
// subset of output. Any other nonzero accounting detail has no Gemini
// representation and fails closed; unknown null members are accepted as
// newer defaults, unknown non-null members fail.
func r2gParseUsage(raw json.RawMessage) (map[string]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what)}
	}
	obj, rerr := c2gemStrictObject(raw, map[string]bool{
		"input_tokens": true, "input_tokens_details": true,
		"output_tokens": true, "output_tokens_details": true,
		"total_tokens": true,
	}, "response.usage")
	if rerr != nil {
		return nil, rerr
	}
	var input, output, total int
	for _, k := range []string{"input_tokens", "output_tokens", "total_tokens"} {
		rawN, ok := obj[k]
		if !ok || isNull(rawN) {
			return nil, bad
		}
		n, rerr := responseInt(rawN)
		if rerr != nil {
			return nil, rerr
		}
		switch k {
		case "input_tokens":
			input = n
		case "output_tokens":
			output = n
		case "total_tokens":
			total = n
		}
	}
	cached, reasoning := 0, 0
	if rawDet, ok := obj["input_tokens_details"]; ok && !isNull(rawDet) {
		det, rerr := c2gemStrictObject(rawDet, map[string]bool{
			"cached_tokens": true, "cache_write_tokens": true,
			"text_tokens": true, "audio_tokens": true, "image_tokens": true,
		}, "response.usage.input_tokens_details")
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
			switch k {
			case "cached_tokens":
				cached = n
			default:
				// Harmless accounting detail only when zero: the prompt
				// total already carries it, and Gemini has no bucket for
				// it. Any nonzero share would be silently dropped.
				if n != 0 {
					return nil, unrepresentable("response.usage.input_tokens_details." + k)
				}
			}
		}
	}
	if rawDet, ok := obj["output_tokens_details"]; ok && !isNull(rawDet) {
		det, rerr := c2gemStrictObject(rawDet, map[string]bool{
			"reasoning_tokens": true, "audio_tokens": true, "text_tokens": true,
			"accepted_prediction_tokens": true, "rejected_prediction_tokens": true,
		}, "response.usage.output_tokens_details")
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
			switch k {
			case "reasoning_tokens":
				reasoning = n
			default:
				if n != 0 {
					return nil, unrepresentable("response.usage.output_tokens_details." + k)
				}
			}
		}
	}
	if cached < 0 || cached > input {
		return nil, bad
	}
	if reasoning < 0 || reasoning > output {
		return nil, bad
	}
	sum := input + output
	if sum < input || sum < output {
		return nil, bad
	}
	if total != sum {
		return nil, bad
	}
	usage := map[string]any{
		"promptTokenCount":     input,
		"candidatesTokenCount": output - reasoning,
		"totalTokenCount":      total,
	}
	if cached > 0 {
		usage["cachedContentTokenCount"] = cached
	}
	if reasoning > 0 {
		usage["thoughtsTokenCount"] = reasoning
	}
	return usage, nil
}
