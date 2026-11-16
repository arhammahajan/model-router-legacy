// Gemini -> Responses response translation: complete JSON responses via
// the shared Response IR. The streaming paths live in
// gemini_to_responses_stream*.go. Complete-path source validation now
// lives once in DecodeGeminiResponse (response_gemini_decode.go); this
// file keeps only the thin compatibility wrapper plus the stream-shared
// helpers (finish mapping, usage, envelope, ratings) still used by
// gemini_to_responses_stream.go.
package protocol

import (
	"encoding/json"
	"fmt"
)

// TranslateGeminiJSONToResponses converts one Gemini generateContent
// response into a Responses API response object. Compatibility wrapper
// selecting (Gemini source decoder, Responses target encoder); it retains
// no pair semantics of its own.
func TranslateGeminiJSONToResponses(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	resp, rerr := DecodeGeminiResponse(raw, lim)
	if rerr != nil {
		return nil, rerr
	}
	return EncodeResponsesResponse(resp, publicModel)
}

func g2rFinishReason(finish string) (status, incompleteReason string, rerr *RouterError) {
	switch finish {
	case "STOP":
		return "completed", "", nil
	case "MAX_TOKENS":
		return "incomplete", "max_output_tokens", nil
	default:
		if g2cIsFilterFinish(finish) {
			return "incomplete", "content_filter", nil
		}
		return "", "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Responses representation", finish)}
	}
}

// g2rAcceptEmptyRatings accepts documented empty safety-rating defaults
// for the stream-shared Responses path. Kept for
// gemini_to_responses_stream.go; complete responses use
// geminiAcceptEmptyRatings.

func g2rAcceptEmptyRatings(raw json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what)}
	}
	var arr []json.RawMessage
	if err := json.Unmarshal(raw, &arr); err != nil {
		return bad
	}
	for i, rraw := range arr {
		rating, rerr := responsesStrictObject(rraw, map[string]bool{
			"category": true, "probability": true, "blocked": true, "severity": true,
		}, fmt.Sprintf("response.candidates[0].safetyRatings[%d]", i))
		if rerr != nil {
			return rerr
		}
		if rawB, ok := rating["blocked"]; ok && !isNull(rawB) {
			var b bool
			if err := json.Unmarshal(rawB, &b); err != nil {
				return bad
			}
			if b {
				return unrepresentable("response.candidates[0].safetyRatings")
			}
		}
		if rawP, ok := rating["probability"]; ok && !isNull(rawP) {
			var p string
			if err := json.Unmarshal(rawP, &p); err != nil {
				return bad
			}
			switch p {
			case "NEGLIGIBLE", "HARM_PROBABILITY_UNSPECIFIED":
			default:
				return unrepresentable("response.candidates[0].safetyRatings")
			}
		}
		for _, k := range []string{"category", "severity"} {
			if rawV, ok := rating[k]; ok && !isNull(rawV) {
				var s string
				if err := json.Unmarshal(rawV, &s); err != nil || s == "" {
					return bad
				}
			}
		}
	}
	return nil
}

// g2rParseUsage validates one Gemini usageMetadata object for the
// stream-shared Responses path. Kept for gemini_to_responses_stream.go;
// complete responses use geminiParseUsage.

func g2rParseUsage(raw json.RawMessage) (map[string]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what)}
	}
	obj, rerr := responsesStrictObject(raw, map[string]bool{
		"promptTokenCount": true, "candidatesTokenCount": true, "totalTokenCount": true,
		"cachedContentTokenCount": true, "thoughtsTokenCount": true, "toolUsePromptTokenCount": true,
		"promptTokensDetails": true, "cacheTokensDetails": true, "candidatesTokensDetails": true,
		"toolUsePromptTokensDetails": true, "trafficType": true,
	}, "response.usageMetadata")
	if rerr != nil {
		return nil, rerr
	}
	var prompt, completion, total int
	for _, k := range []string{"promptTokenCount", "candidatesTokenCount", "totalTokenCount"} {
		rawN, ok := obj[k]
		if !ok || isNull(rawN) {
			return nil, bad
		}
		n, rerr := responseInt(rawN)
		if rerr != nil {
			return nil, rerr
		}
		switch k {
		case "promptTokenCount":
			prompt = n
		case "candidatesTokenCount":
			completion = n
		case "totalTokenCount":
			total = n
		}
	}
	cacheRead := 0
	if rawC, ok := obj["cachedContentTokenCount"]; ok && !isNull(rawC) {
		n, rerr := responseInt(rawC)
		if rerr != nil {
			return nil, rerr
		}
		cacheRead = n
	}
	for _, k := range []string{"thoughtsTokenCount", "toolUsePromptTokenCount"} {
		if rawV, ok := obj[k]; ok && !isNull(rawV) {
			n, rerr := responseInt(rawV)
			if rerr != nil {
				return nil, rerr
			}
			if n != 0 {
				return nil, unrepresentable("response.usageMetadata." + k)
			}
		}
	}
	for _, k := range []string{"promptTokensDetails", "cacheTokensDetails", "candidatesTokensDetails", "toolUsePromptTokensDetails"} {
		if rawV, ok := obj[k]; ok && !isNull(rawV) {
			var arr []json.RawMessage
			if err := json.Unmarshal(rawV, &arr); err != nil {
				return nil, bad
			}
			if len(arr) > 0 {
				return nil, unrepresentable("response.usageMetadata." + k)
			}
		}
	}
	if rawT, ok := obj["trafficType"]; ok && !isNull(rawT) {
		var s string
		if err := json.Unmarshal(rawT, &s); err != nil || s == "" {
			return nil, bad
		}
	}
	if prompt < 0 || completion < 0 {
		return nil, bad
	}
	if cacheRead < 0 || cacheRead > prompt {
		return nil, bad
	}
	// No double counting: prompt already includes the cached share, so
	// Responses input_tokens equals promptTokenCount verbatim and the
	// cached share is detailed separately.
	sum := prompt + completion
	if sum < prompt || sum < completion {
		return nil, bad
	}
	if total != sum {
		return nil, bad
	}
	return map[string]any{
		"input_tokens": prompt,
		"input_tokens_details": map[string]any{
			"cached_tokens": cacheRead, "cache_write_tokens": 0,
		},
		"output_tokens": completion,
		"output_tokens_details": map[string]any{
			"reasoning_tokens": 0,
		},
		"total_tokens": total,
	}, nil
}

// g2rValidateResponseEnvelope validates the full Gemini response envelope,
// allowing documented harmless metadata defaults while failing
// unrepresentable features and unknown non-null members.

func g2rValidateResponseEnvelope(raw json.RawMessage) (map[string]json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what)}
	}
	var top map[string]json.RawMessage
	if err := json.Unmarshal(raw, &top); err != nil || top == nil {
		return nil, bad
	}
	for k, v := range top {
		switch k {
		case "candidates", "promptFeedback", "usageMetadata":
		case "modelVersion", "responseId", "createTime":
			if isNull(v) {
				continue
			}
			var s string
			if err := json.Unmarshal(v, &s); err != nil || s == "" {
				return nil, bad
			}
		default:
			if isNull(v) {
				continue
			}
			return nil, unrepresentable("response." + k)
		}
	}
	return top, nil
}
