// Anthropic -> Gemini response translation: complete JSON responses. The
// streaming paths live in anthropic_to_gemini_stream.go (SSE) and
// anthropic_to_gemini_stream_array.go (JSON array).
//
// The guiding rule for unrepresentable upstream features (thinking and
// signature blocks, server tools and their results, citations, media,
// refusal and pause stops, unknown stop reasons, TTL cache breakdowns,
// server-tool billing and other unmapped usage members) is: fail the
// translation with HTTP 502, in both strict and lossy modes. A truncated
// or contradictory response never produces a success marker. Errors are
// value-free: they name field paths, never content or secrets.
//
// Event/state contract (grounded in the primary sources below):
//
//	Upstream (Anthropic Message): a typed message envelope (id, type
//	"message", role "assistant", model) with ordered content blocks
//	(text, tool_use), a stop_reason, an optional stop_sequence echo, and
//	a usage object. Input accounting is the summation of input_tokens,
//	cache_creation_input_tokens and cache_read_input_tokens.
//	Downstream (Gemini): one GenerateContentResponse with a single
//	candidate (index 0) carrying the ordered parts, a mapped finishReason,
//	modelVersion stamped from the public model, the upstream id as
//	responseId, and usageMetadata.
//	Usage conservation: promptTokenCount is input plus cache creation
//	plus cache read (Gemini promptTokenCount still includes cached
//	content and the API publishes no cache-write bucket, so creation
//	tokens aggregate into the prompt and only the read share is reported
//	separately); candidatesTokenCount is output_tokens; totalTokenCount is
//	the precise checked sum. No write-bucket billing is invented and no
//	unmapped member is silently dropped.
//	Stop mapping: end_turn, stop_sequence and tool_use map to STOP
//	(STOP covers the natural stop point and provided stop sequences);
//	max_tokens maps to MAX_TOKENS. pause_turn (a continuation contract),
//	refusal (never a normal STOP) and model_context_window_exceeded have
//	no honest mapping and fail closed, as does any unknown reason.
//
// Source contracts (verified November 2026):
//
//	GenerateContentResponse/Candidate/usageMetadata (promptTokenCount still
//	includes cached content; totalTokenCount covers prompt plus candidates):
//	https://ai.google.dev/api/generate-content
//	Anthropic Messages response (stop reasons, usage summation,
//	stop_sequence echo):
//	https://docs.anthropic.com/en/api/messages
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// TranslateAnthropicJSONToGemini converts one Anthropic Messages response
// into a GenerateContentResponse for the public model name. The public
// model is stamped as modelVersion and the upstream Anthropic id is
// preserved as responseId; the candidate index is always 0.
func TranslateAnthropicJSONToGemini(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var top map[string]json.RawMessage
	if err := dec.Decode(&top); err != nil || top == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	obj, rerr := c2gemStrictObject(raw, map[string]bool{
		"id": true, "type": true, "role": true, "model": true,
		"content": true, "stop_reason": true, "stop_sequence": true, "usage": true,
	}, "response")
	if rerr != nil {
		return nil, rerr
	}
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	var typ, role string
	if err := json.Unmarshal(obj["type"], &typ); err != nil || typ != "message" {
		return nil, bad
	}
	if err := json.Unmarshal(obj["role"], &role); err != nil || role != "assistant" {
		return nil, bad
	}
	var upstreamID string
	if rawID, ok := obj["id"]; !ok || isNull(rawID) || json.Unmarshal(rawID, &upstreamID) != nil || strings.TrimSpace(upstreamID) == "" {
		return nil, bad
	}
	if _, rerr := responseString(obj, "model"); rerr != nil {
		return nil, rerr
	}
	rawStop, ok := obj["stop_reason"]
	if !ok || isNull(rawStop) {
		return nil, bad
	}
	var stop string
	if err := json.Unmarshal(rawStop, &stop); err != nil {
		return nil, bad
	}
	finishReason, rerr := a2gemFinishReason(stop)
	if rerr != nil {
		return nil, rerr
	}
	// The matched stop sequence is documented harmless metadata: it echoes
	// the request's own stop_sequences. A well-formed echo is ignored;
	// a mistyped one fails closed.
	if rawSS, ok := obj["stop_sequence"]; ok && !isNull(rawSS) {
		var ss string
		if err := json.Unmarshal(rawSS, &ss); err != nil {
			return nil, bad
		}
	}
	rawUsage, ok := obj["usage"]
	if !ok || isNull(rawUsage) {
		return nil, bad
	}
	usage, rerr := a2gemUsage(rawUsage)
	if rerr != nil {
		return nil, rerr
	}
	rawContent, ok := obj["content"]
	if !ok || isNull(rawContent) {
		return nil, bad
	}
	var blocks []json.RawMessage
	if err := json.Unmarshal(rawContent, &blocks); err != nil || blocks == nil {
		return nil, bad
	}
	parts, rerr := a2gemResponseParts(blocks, lim)
	if rerr != nil {
		return nil, rerr
	}
	out := map[string]any{
		"candidates": []any{map[string]any{
			"content":      map[string]any{"role": "model", "parts": parts},
			"index":        0,
			"finishReason": finishReason,
		}},
		"modelVersion": publicModel,
		"responseId":   upstreamID,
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

// a2gemFinishReason maps an Anthropic stop reason onto the Gemini
// finishReason contract. Only documented-equivalent stops map: pause_turn
// is a continuation contract, refusal is never a normal STOP, and a
// context-window stop has no Gemini counterpart, so all three fail closed
// like any unknown reason.
func a2gemFinishReason(stop string) (string, *RouterError) {
	switch stop {
	case "end_turn", "stop_sequence", "tool_use":
		return "STOP", nil
	case "max_tokens":
		return "MAX_TOKENS", nil
	default:
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Gemini representation", stop)}
	}
}

// a2gemToolName validates an upstream tool name against the Gemini
// functionCall name contract: the documented grammar with a maximum length
// of 128. Anything else has no Gemini representation.
func a2gemToolName(name string) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if len(name) == 0 || len(name) > 128 {
		return bad
	}
	for i := 0; i < len(name); i++ {
		c := name[i]
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '_' || c == '-') {
			return bad
		}
	}
	return nil
}

// a2gemResponseParts validates Anthropic content blocks and renders the
// ordered Gemini parts. Text comes through in block order, then complete
// tool_use blocks become functionCall parts with raw-exact arguments.
// Validation is closed per kind: text allows only type/text/citations and
// tool_use allows only type/id/name/input; cross-kind members and unknown
// members fail closed (null policy matches c2gemStrictObject: unknown
// members are never ignored). Complete tool_use requires a present input
// object — missing or null never invents {} — verified against the primary
// Messages contract. Anything without a Gemini representation fails closed.
func a2gemResponseParts(blocks []json.RawMessage, lim Limits) ([]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what)}
	}
	parts := []any{}
	var totalArgs int
	toolCount := 0
	seenIDs := map[string]bool{}
	for bi, braw := range blocks {
		var kindProbe map[string]json.RawMessage
		if err := json.Unmarshal(braw, &kindProbe); err != nil || kindProbe == nil {
			return nil, bad
		}
		var btype string
		if rawT, ok := kindProbe["type"]; !ok || isNull(rawT) || json.Unmarshal(rawT, &btype) != nil {
			return nil, bad
		}
		what := fmt.Sprintf("response.content[%d]", bi)
		switch btype {
		case "text":
			b, rerr := c2gemStrictObject(braw, map[string]bool{
				"type": true, "text": true, "citations": true,
			}, what)
			if rerr != nil {
				return nil, rerr
			}
			rawText, ok := b["text"]
			if !ok || isNull(rawText) {
				return nil, bad
			}
			var text string
			if err := json.Unmarshal(rawText, &text); err != nil {
				return nil, bad
			}
			if rawCit, ok := b["citations"]; ok && !isNull(rawCit) {
				var cits []json.RawMessage
				if err := json.Unmarshal(rawCit, &cits); err != nil || len(cits) > 0 {
					return nil, unrepresentable(fmt.Sprintf("response.content[%d].citations", bi))
				}
			}
			if text != "" {
				parts = append(parts, map[string]any{"text": text})
			}
		case "tool_use":
			b, rerr := c2gemStrictObject(braw, map[string]bool{
				"type": true, "id": true, "name": true, "input": true,
			}, what)
			if rerr != nil {
				return nil, rerr
			}
			toolCount++
			if toolCount > lim.MaxToolCalls {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
			}
			rawID, okID := b["id"]
			rawName, okName := b["name"]
			if !okID || !okName {
				return nil, bad
			}
			var toolID, toolName string
			if err := json.Unmarshal(rawID, &toolID); err != nil {
				return nil, bad
			}
			if err := validateCallID(toolID, lim); err != nil {
				return nil, bad
			}
			if err := json.Unmarshal(rawName, &toolName); err != nil {
				return nil, bad
			}
			if rerr := a2gemToolName(toolName); rerr != nil {
				return nil, rerr
			}
			if seenIDs[toolID] {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
			seenIDs[toolID] = true
			rawInput, ok := b["input"]
			if !ok || isNull(rawInput) {
				return nil, bad
			}
			compacted, rerr := compactObject(rawInput)
			if rerr != nil {
				return nil, rerr
			}
			if len(compacted) > lim.MaxArgsChars {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
			args := compacted
			totalArgs += len(args)
			if totalArgs > lim.MaxStreamArgsChars {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
			parts = append(parts, map[string]any{"functionCall": map[string]any{
				"name": toolName, "args": json.RawMessage(args), "id": toolID,
			}})
		default:
			// Thinking and redacted-thinking blocks, server tools and
			// their results, media, citations and any unknown block have
			// no Gemini representation and fail the translation,
			// including in lossy mode.
			return nil, unrepresentable(btype)
		}
	}
	return parts, nil
}

// a2gemUsage validates one Anthropic usage object and renders the Gemini
// usageMetadata contract. Only the documented scalar counters cross the
// bridge; the TTL cache breakdown, thinking breakdown, server-tool counts
// and service/geo/speed members have no Gemini representation and fail
// closed when non-null. Explicit null means absent.
func a2gemUsage(raw json.RawMessage) (map[string]any, *RouterError) {
	obj, rerr := c2gemStrictObject(raw, map[string]bool{
		"input_tokens": true, "output_tokens": true,
		"cache_creation_input_tokens": true, "cache_read_input_tokens": true,
		"cache_creation": true, "output_tokens_details": true,
		"server_tool_use": true, "service_tier": true,
		"speed": true, "inference_geo": true,
	}, "response.usage")
	if rerr != nil {
		return nil, rerr
	}
	u, rerr := a2gemReadCounters(obj, true, true)
	if rerr != nil {
		return nil, rerr
	}
	if rerr := a2gemRejectBilling(obj, "response.usage"); rerr != nil {
		return nil, rerr
	}
	return a2gemUsageFromScalars(u.input, u.creation, u.read, u.output)
}

// a2gemCounters holds validated Anthropic token scalars.
type a2gemCounters struct {
	input, creation, read, output             int
	hasInput, hasCreation, hasRead, hasOutput bool
}

// a2gemReadCounters validates the scalar counters of one Anthropic usage
// object. requireInput/requireOutput select which of input_tokens and
// output_tokens must be present as non-null integers (a complete Message
// needs both; message_start needs input; message_delta needs output).
// The cache scalars are optional everywhere with missing/null meaning
// zero. Malformed counters fail closed. Unknown members are rejected by
// the caller's strict object; non-null unmapped billing members are
// rejected by a2gemRejectBilling.
func a2gemReadCounters(obj map[string]json.RawMessage, requireInput, requireOutput bool) (a2gemCounters, *RouterError) {
	var u a2gemCounters
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	for _, k := range []string{"input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"} {
		rawN, ok := obj[k]
		if !ok || isNull(rawN) {
			if (k == "input_tokens" && requireInput) || (k == "output_tokens" && requireOutput) {
				return u, bad
			}
			continue
		}
		n, rerr := responseInt(rawN)
		if rerr != nil {
			return u, rerr
		}
		switch k {
		case "input_tokens":
			u.input, u.hasInput = n, true
		case "output_tokens":
			u.output, u.hasOutput = n, true
		case "cache_creation_input_tokens":
			u.creation, u.hasCreation = n, true
		case "cache_read_input_tokens":
			u.read, u.hasRead = n, true
		}
	}
	return u, nil
}

// a2gemRejectBilling fails closed on non-null unmapped billing members of
// an Anthropic usage object. Explicit null means the feature is unused
// and is accepted as absent; any non-null value names a feature with no
// Gemini representation (TTL breakdowns, thinking breakdowns, server-tool
// counts, service tier, speed, inference geo).
func a2gemRejectBilling(obj map[string]json.RawMessage, what string) *RouterError {
	for _, k := range []string{"cache_creation", "output_tokens_details", "server_tool_use", "service_tier", "speed", "inference_geo"} {
		if v, ok := obj[k]; ok && !isNull(v) {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what+"."+k)}
		}
	}
	return nil
}

// a2gemUsageFromScalars renders Gemini usageMetadata from validated token
// scalars. promptTokenCount aggregates input plus cache creation plus
// cache read (the Gemini contract still counts cached content in the
// prompt and publishes no cache-write bucket, so creation tokens are
// reported only here); cachedContentTokenCount reports the read share
// only, never double-counted. Addition is overflow-checked: usage is
// never wrapped or underreported.
func a2gemUsageFromScalars(input, creation, read, output int) (map[string]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	prompt := input + creation
	if prompt < input || prompt < creation {
		return nil, bad
	}
	prompt += read
	if prompt < input || prompt < creation || prompt < read {
		return nil, bad
	}
	total := prompt + output
	if total < prompt || total < output {
		return nil, bad
	}
	usage := map[string]any{
		"promptTokenCount":     prompt,
		"candidatesTokenCount": output,
		"totalTokenCount":      total,
	}
	if read > 0 {
		usage["cachedContentTokenCount"] = read
	}
	return usage, nil
}
