// Gemini -> Chat response translation: complete JSON responses via the
// shared Response IR. The streaming paths live in
// gemini_to_chat_stream*.go. Complete-path source validation now lives
// once in DecodeGeminiResponse (response_gemini_decode.go); this file
// keeps only the thin compatibility wrapper plus the stream-shared
// helpers (finish mapping, filter predicate, args compaction, ratings,
// prompt-blocked, usage, envelope) still used by gemini_to_chat_stream.go.
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
)

// TranslateGeminiJSONToChat converts one Gemini generateContent response
// into a Chat Completions response. Compatibility wrapper selecting
// (Gemini source decoder, Chat target encoder); it retains no pair
// semantics of its own.
func TranslateGeminiJSONToChat(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	resp, rerr := DecodeGeminiResponse(raw, lim)
	if rerr != nil {
		return nil, rerr
	}
	return EncodeChatResponse(resp, publicModel)
}

func g2cFinishReason(finish string, hasCalls bool) (string, *RouterError) {
	switch finish {
	case "STOP":
		if hasCalls {
			return "tool_calls", nil
		}
		return "stop", nil
	case "MAX_TOKENS":
		return "length", nil
	case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
		"IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION", "IMAGE_OTHER",
		"LANGUAGE", "NO_IMAGE", "IMAGE_NO_IMAGE", "SPII_MODEL", "BLOCKLIST_MODEL":
		return "content_filter", nil
	default:
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Chat representation", finish)}
	}
}

// g2cIsFilterFinish reports whether a finish reason maps to content_filter.

func g2cIsFilterFinish(finish string) bool {
	switch finish {
	case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
		"IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION", "IMAGE_OTHER",
		"LANGUAGE", "NO_IMAGE", "IMAGE_NO_IMAGE", "SPII_MODEL", "BLOCKLIST_MODEL":
		return true
	}
	return false
}

// g2cCompactArgsObject validates a Gemini functionCall args value: it must
// be a JSON object (never a scalar or array) and is preserved as compact
// raw JSON without a float64 round-trip, so large integers and number
// literals survive exactly.

func g2cCompactArgsObject(what string, raw json.RawMessage, lim Limits) (json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if len(raw) > lim.MaxArgsChars {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return nil, bad
	}
	var compact bytes.Buffer
	if err := json.Compact(&compact, raw); err != nil {
		return nil, bad
	}
	// Confirm the compacted value decodes to an object (guards `{}`
	//-shaped scalars and trailing garbage the compactor tolerates).
	var v any
	dec := json.NewDecoder(bytes.NewReader(compact.Bytes()))
	dec.UseNumber()
	if err := dec.Decode(&v); err != nil {
		return nil, bad
	}
	if _, isObj := v.(map[string]any); !isObj {
		return nil, bad
	}
	_ = what
	return json.RawMessage(compact.Bytes()), nil
}

// g2cAcceptEmptyRatings accepts documented empty safety rating defaults.
// Any populated rating (blocked or probability-bearing) carries filter
// semantics and fails closed rather than being stripped.

func g2cAcceptEmptyRatings(raw json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what)}
	}
	var arr []json.RawMessage
	if err := json.Unmarshal(raw, &arr); err != nil {
		return bad
	}
	for i, rraw := range arr {
		rating, rerr := strictObject(rraw, map[string]bool{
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

// g2cPromptBlocked reports whether promptFeedback carries a blocking reason.
// UNSPECIFIED/absent/null means not blocked.

func g2cPromptBlocked(raw json.RawMessage) (bool, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	pf, rerr := strictObject(raw, map[string]bool{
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
			Msg: fmt.Sprintf("Upstream stop reason %q has no Chat representation", "response.promptFeedback.blockReason")}
	}
}

// g2cParseUsage validates one Gemini usageMetadata object for the
// stream-shared Chat path. Per the REST contract, promptTokenCount
// already includes the cached share; total must equal prompt+completion
// here (nonzero thoughts/tool-use fail closed). Kept for
// gemini_to_chat_stream.go; complete responses use geminiParseUsage.

func g2cParseUsage(raw json.RawMessage) (prompt, completion, cacheRead int, rerr *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what)}
	}
	obj, rerr := strictObject(raw, map[string]bool{
		"promptTokenCount": true, "candidatesTokenCount": true, "totalTokenCount": true,
		"cachedContentTokenCount": true, "thoughtsTokenCount": true, "toolUsePromptTokenCount": true,
		"promptTokensDetails": true, "cacheTokensDetails": true, "candidatesTokensDetails": true,
		"toolUsePromptTokensDetails": true, "trafficType": true,
	}, "response.usageMetadata")
	if rerr != nil {
		return 0, 0, 0, rerr
	}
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
			// checked below against prompt+completion.
			_ = n
		}
	}
	var total int
	{
		n, rerr := responseInt(obj["totalTokenCount"])
		if rerr != nil {
			return 0, 0, 0, rerr
		}
		total = n
	}
	if rawC, ok := obj["cachedContentTokenCount"]; ok && !isNull(rawC) {
		n, rerr := responseInt(rawC)
		if rerr != nil {
			return 0, 0, 0, rerr
		}
		cacheRead = n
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
	if cacheRead < 0 || cacheRead > prompt {
		return 0, 0, 0, bad
	}
	// No double counting: prompt already includes the cached share, so
	// Chat prompt_tokens equals promptTokenCount verbatim and the cached
	// share is detailed separately.
	sum := prompt + completion
	if sum < prompt || sum < completion {
		return 0, 0, 0, bad
	}
	if total != sum {
		return 0, 0, 0, bad
	}
	return prompt, completion, cacheRead, nil
}

// g2cValidateResponseEnvelope validates the full Gemini response envelope,
// allowing documented harmless metadata defaults while failing
// unrepresentable features and unknown non-null members.

func g2cValidateResponseEnvelope(raw json.RawMessage) (map[string]json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what)}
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
