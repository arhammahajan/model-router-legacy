// Shared JSON validation helpers retained for response stream codecs.
// Complete Chat responses use DecodeChatResponse and EncodeGeminiResponse;
// Chat-source streams use shared semantic events and a target event encoder.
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
)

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
