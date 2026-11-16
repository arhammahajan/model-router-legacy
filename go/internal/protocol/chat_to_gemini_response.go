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
// breakdowns, cache_write) has no Gemini representation and fails closed.
// Unknown members fail closed. Usage is never underreported.
//
// Source validation lives in parseChatUsageBuckets (shared with the
// complete decoder and the other Chat streams); only the Gemini rendering
// and its target-specific refusals stay here, so the stream path keeps
// its reviewed behavior without a second copy of the parse.
func c2gemUsage(raw json.RawMessage) (map[string]any, *RouterError) {
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what)}
	}
	b, rerr := parseChatUsageBuckets(raw)
	if rerr != nil {
		return nil, rerr
	}
	if b.cacheWrite != nil && *b.cacheWrite != 0 {
		return nil, unrepresentable("response.usage.prompt_tokens_details.cache_write_tokens")
	}
	if b.textPrompt != nil {
		return nil, unrepresentable("response.usage.prompt_tokens_details.text_tokens")
	}
	if b.textCompletion != nil {
		return nil, unrepresentable("response.usage.completion_tokens_details.text_tokens")
	}
	cached, thoughts := 0, 0
	if b.cached != nil {
		cached = *b.cached
	}
	if b.reasoning != nil {
		thoughts = *b.reasoning
	}
	// Subsets were validated by the shared parse; re-checking here
	// would be a second copy of the same policy, so render directly.
	usage := map[string]any{
		"promptTokenCount":     b.prompt,
		"candidatesTokenCount": b.completion - thoughts,
		"totalTokenCount":      b.total,
	}
	if thoughts > 0 {
		usage["thoughtsTokenCount"] = thoughts
	}
	if cached > 0 {
		usage["cachedContentTokenCount"] = cached
	}
	return usage, nil
}
