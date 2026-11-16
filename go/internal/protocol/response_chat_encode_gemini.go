// Chat row target encoder: canonical Response -> Gemini.
//
// EncodeGeminiResponse renders WITHOUT reparsing the original Chat
// bytes: every source fact comes from resp, every destination
// difference from CheckRepresentable plus the target-owned framing
// below (ordered parts, MALFORMED_FUNCTION_CALL terminal, usage
// subsets, envelope). It replaces the target-framing half of
// TranslateChatJSONToGemini; the source-validation half now lives in
// DecodeChatResponse.
package protocol

import (
	"encoding/json"
)

// EncodeGeminiResponse renders a Chat-source canonical Response as a
// GenerateContentResponse for the public model version.
func EncodeGeminiResponse(resp Response, publicModel string) ([]byte, *RouterError) {
	if rerr := CheckRepresentable(resp, DialectGemini); rerr != nil {
		return nil, rerr
	}
	finishReason, rerr := geminiResponseFinish(resp.Finish)
	if rerr != nil {
		return nil, rerr
	}
	// Omitted malformed tool calls surface as MALFORMED_FUNCTION_CALL
	// (the former decoder's terminal override); valid calls still
	// render. CheckRepresentable already refused this provenance for
	// every other destination.
	if resp.MalformedTools > 0 {
		finishReason = "MALFORMED_FUNCTION_CALL"
	}
	var parts []any
	for _, it := range resp.Items {
		switch v := it.(type) {
		case TextItem:
			if v.Text != "" {
				parts = append(parts, map[string]any{"text": v.Text})
			}
		case ToolCallItem:
			call := map[string]any{"name": v.Name, "args": json.RawMessage(v.Arguments)}
			if v.CallID != "" {
				call["id"] = string(v.CallID)
			}
			parts = append(parts, map[string]any{"functionCall": call})
		case RefusalItem:
			// Unreachable: the gate refuses refusal for Gemini. Kept
			// explicit so a future gate change fails closed here
			// instead of silently dropping refusal text.
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream response feature \"response.choices[0].message.refusal\" has no Gemini representation"}
		default:
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
	}
	if parts == nil {
		parts = []any{}
	}
	completion := *resp.Usage.Completion
	thoughts := 0
	if resp.Usage.Reasoning != nil {
		thoughts = *resp.Usage.Reasoning
	}
	cached := 0
	if resp.Usage.CacheRead != nil {
		cached = *resp.Usage.CacheRead
	}
	usage := map[string]any{
		"promptTokenCount":     *resp.Usage.Prompt,
		"candidatesTokenCount": completion - thoughts,
		"totalTokenCount":      *resp.Usage.Total,
	}
	if thoughts > 0 {
		usage["thoughtsTokenCount"] = thoughts
	}
	if cached > 0 {
		usage["cachedContentTokenCount"] = cached
	}
	out := map[string]any{
		"candidates": []any{map[string]any{
			"content":      map[string]any{"role": "model", "parts": parts},
			"index":        0,
			"finishReason": finishReason,
		}},
		"modelVersion": publicModel,
	}
	if resp.ID != "" {
		out["responseId"] = string(resp.ID)
	}
	if usage != nil {
		out["usageMetadata"] = usage
	}
	data, err := json.Marshal(out)
	if err != nil {
		return nil, &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream response"}
	}
	return data, nil
}

// geminiResponseFinish maps the canonical finish onto the Gemini
// finishReason contract. Only documented-equivalent stops map; a
// refusal finish has no Gemini counterpart and fails closed.
func geminiResponseFinish(finish Finish) (string, *RouterError) {
	switch finish.Kind {
	case FinishStop, FinishToolCalls:
		return "STOP", nil
	case FinishLength:
		return "MAX_TOKENS", nil
	case FinishContentFilter:
		return "SAFETY", nil
	default:
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stop reason has no Gemini representation"}
	}
}

// TranslateChatJSONToGemini converts one Chat Completions response
// into a GenerateContentResponse. Compatibility wrapper selecting
// (Chat source decoder, Gemini target encoder); it retains no pair
// semantics of its own.
func TranslateChatJSONToGemini(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	resp, rerr := DecodeChatResponse(raw, lim)
	if rerr != nil {
		return nil, rerr
	}
	return EncodeGeminiResponse(resp, publicModel)
}
