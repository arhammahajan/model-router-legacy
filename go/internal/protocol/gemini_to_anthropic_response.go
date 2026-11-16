// Gemini -> Anthropic response translation: complete JSON responses via
// the shared Response IR. The streaming translators share the part
// validators below and live in gemini_to_anthropic_stream*.go.
// Complete-path source validation now lives once in DecodeGeminiResponse
// (response_gemini_decode.go); this file keeps only the thin compatibility
// wrapper plus the stream-shared helpers (finish mapping, prompt-blocked,
// usage, envelope, ratings) still used by gemini_to_anthropic_stream.go.
package protocol

import (
	"encoding/json"
	"fmt"
	"strings"
)

// TranslateGeminiJSONToAnthropic converts one Gemini generateContent
// response into an Anthropic Messages response object. Compatibility
// wrapper selecting (Gemini source decoder, Anthropic target encoder);
// it retains no pair semantics of its own.
func TranslateGeminiJSONToAnthropic(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	resp, rerr := DecodeGeminiResponse(raw, lim)
	if rerr != nil {
		return nil, rerr
	}
	return EncodeAnthropicResponse(resp, publicModel)
}

func g2aFinishReason(finish string) (string, *RouterError) {
	switch finish {
	case "STOP":
		return "end_turn", nil
	case "MAX_TOKENS":
		return "max_tokens", nil
	default:
		if g2cIsFilterFinish(finish) {
			return "refusal", nil
		}
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Anthropic representation", finish)}
	}
}

// g2aAcceptEmptyRatings accepts documented empty safety rating defaults
// for the stream-shared Anthropic path. Kept for
// gemini_to_anthropic_stream.go; complete responses use
// geminiAcceptEmptyRatings.

func g2aAcceptEmptyRatings(raw json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
	}
	var arr []json.RawMessage
	if err := json.Unmarshal(raw, &arr); err != nil {
		return bad
	}
	for i, rraw := range arr {
		rating, rerr := r2aStrictObject(rraw, map[string]bool{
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

// g2aPromptBlocked reports whether promptFeedback carries a blocking
// reason for the stream-shared Anthropic path. Kept for
// gemini_to_anthropic_stream.go; complete responses use
// geminiDecodePromptBlocked.

func g2aPromptBlocked(raw json.RawMessage) (bool, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	pf, rerr := r2aStrictObject(raw, map[string]bool{
		"blockReason": true, "safetyRatings": true,
	}, "response.promptFeedback")
	if rerr != nil {
		return false, rerr
	}
	if rawSR, ok := pf["safetyRatings"]; ok && !isNull(rawSR) {
		var arr []json.RawMessage
		if err := json.Unmarshal(rawSR, &arr); err != nil {
			return false, bad
		}
	}
	rawBR, ok := pf["blockReason"]
	if !ok || isNull(rawBR) {
		return false, nil
	}
	var reason string
	if err := json.Unmarshal(rawBR, &reason); err != nil {
		return false, bad
	}
	switch reason {
	case "", "BLOCK_REASON_UNSPECIFIED", "BLOCK_REASON_UNKNOWN":
		return false, nil
	case "SAFETY", "OTHER", "BLOCKLIST", "PROHIBITED_CONTENT", "IMAGE_SAFETY":
		return true, nil
	default:
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Anthropic representation", "response.promptFeedback.blockReason")}
	}
}

// g2aParseUsage validates one Gemini usageMetadata object and returns the
// Anthropic input/output/cache_read totals. Per the REST contract,
// promptTokenCount already includes the cached share
// (cachedContentTokenCount), while the Anthropic Messages contract
// excludes the cached bucket from input_tokens and reports it separately
// as cache_read_input_tokens. Returning prompt unchanged would
// double-count cached tokens when a caller sums input+cache_read, so the
// translator returns input = prompt - cached and requires cache <=
// prompt. The translatable scope supports only generations with zero
// thought and tool-use accounting: nonzero shares fail closed, so total
// must equal prompt+candidates exactly. Totals and subsets use exact
// integer arithmetic with overflow checks. Unknown members fail closed,
// matching the reviewed bridges (null tolerance applies only at the
// envelope level).

func g2aParseUsage(raw json.RawMessage) (input, completion, cacheRead int, rerr *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
	}
	obj, rerr := r2aStrictObject(raw, map[string]bool{
		"promptTokenCount": true, "candidatesTokenCount": true, "totalTokenCount": true,
		"cachedContentTokenCount": true, "thoughtsTokenCount": true, "toolUsePromptTokenCount": true,
		"promptTokensDetails": true, "cacheTokensDetails": true, "candidatesTokensDetails": true,
		"toolUsePromptTokensDetails": true, "trafficType": true,
	}, "response.usageMetadata")
	if rerr != nil {
		return 0, 0, 0, rerr
	}
	var prompt, total int
	for _, k := range []string{"promptTokenCount", "candidatesTokenCount", "totalTokenCount"} {
		rawN, ok := obj[k]
		if !ok || isNull(rawN) {
			return 0, 0, 0, bad
		}
		n, rerr := responseInt(rawN)
		if rerr != nil {
			return 0, 0, 0, rerr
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
	cache := 0
	if rawC, ok := obj["cachedContentTokenCount"]; ok && !isNull(rawC) {
		n, rerr := responseInt(rawC)
		if rerr != nil {
			return 0, 0, 0, rerr
		}
		cache = n
	}
	for _, k := range []string{"thoughtsTokenCount", "toolUsePromptTokenCount"} {
		if rawV, ok := obj[k]; ok && !isNull(rawV) {
			n, rerr := responseInt(rawV)
			if rerr != nil {
				return 0, 0, 0, rerr
			}
			if n != 0 {
				return 0, 0, 0, unrepresentable("response.usageMetadata." + k)
			}
		}
	}
	for _, k := range []string{"promptTokensDetails", "cacheTokensDetails", "candidatesTokensDetails", "toolUsePromptTokensDetails"} {
		if rawV, ok := obj[k]; ok && !isNull(rawV) {
			var arr []json.RawMessage
			if err := json.Unmarshal(rawV, &arr); err != nil {
				return 0, 0, 0, bad
			}
			if len(arr) > 0 {
				return 0, 0, 0, unrepresentable("response.usageMetadata." + k)
			}
		}
	}
	if rawT, ok := obj["trafficType"]; ok && !isNull(rawT) {
		var s string
		if err := json.Unmarshal(rawT, &s); err != nil || s == "" {
			return 0, 0, 0, bad
		}
	}
	if prompt < 0 || completion < 0 {
		return 0, 0, 0, bad
	}
	if cache < 0 || cache > prompt {
		return 0, 0, 0, bad
	}
	// No double counting: prompt already includes the cached share, so
	// Anthropic input_tokens equals prompt minus cache and the cached
	// share is detailed separately.
	sum := prompt + completion
	if sum < prompt || sum < completion {
		return 0, 0, 0, bad
	}
	if total != sum {
		return 0, 0, 0, bad
	}
	return prompt - cache, completion, cache, nil
}

// g2aValidateResponseEnvelope validates the full Gemini response envelope,
// allowing documented harmless metadata defaults while failing
// unrepresentable features and unknown non-null members.

func g2aValidateResponseEnvelope(raw json.RawMessage) (map[string]json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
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
			if err := json.Unmarshal(v, &s); err != nil || strings.TrimSpace(s) == "" {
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
