// Responses -> Gemini response translation: complete JSON responses decode
// once via DecodeResponsesResponse and render via EncodeGeminiResponse. The
// streaming paths live in responses_to_gemini_stream.go (SSE) and
// responses_to_gemini_stream_array.go (incremental JSON array).
//
// It is never composed via Chat JSON or a Chat translator.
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
	"encoding/json"
	"fmt"
)

// TranslateResponsesJSONToGemini converts one Responses response into a
// Gemini GenerateContentResponse for the public model name. The public
// model is restored as modelVersion and the upstream Responses id as
// responseId; the candidate index is always 0.
//
// Compatibility wrapper selecting (Responses source decoder,
// Gemini target encoder); it retains no pair semantics of its own.
func TranslateResponsesJSONToGemini(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	resp, rerr := DecodeResponsesResponse(raw, lim)
	if rerr != nil {
		return nil, rerr
	}
	return EncodeGeminiResponse(resp, publicModel)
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
//
// Streaming-row owner: the complete-JSON path now decodes via
// DecodeResponsesResponse (parseResponsesIRUsage) and only the Responses
// streaming terminal (responses_to_gemini_stream_terminal.go) still calls
// this parser. It stays until the streaming row migrates; do not add new
// callers.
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
