// Gemini -> Responses shared ordered-block validation. Both the complete
// JSON path and the streaming paths preserve upstream part order: the
// destination Responses output is an ordered item array, so a tool-first
// turn renders [function_call, message] and an interleaved
// text->call->text turn renders [message, function_call, message].
// Text and calls are not collapsed into a single message-first layout.
//
// Role policy: the Gemini content role must be missing or exactly
// "model". The Chat alias "assistant" is rejected, and malformed roles
// fail before any downstream write.
package protocol

import (
	"encoding/json"
	"fmt"
	"strings"
)

// g2rToolCall is one validated Gemini functionCall for Responses rendering.
type g2rToolCall struct {
	ID        string
	Name      string
	Arguments json.RawMessage
}

// g2rOrderedBlock is one Responses item in upstream order.
type g2rOrderedBlock struct {
	IsCall bool
	Text   string
	Call   g2rToolCall
}

// g2rCheckRole rejects any content role other than missing or "model".
func g2rCheckRole(content map[string]json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	rawRole, ok := content["role"]
	if !ok || isNull(rawRole) {
		return nil
	}
	var role string
	if err := json.Unmarshal(rawRole, &role); err != nil || role != "model" {
		return bad
	}
	return nil
}

// g2rCheckPartPayloads enforces the Part oneof union and rejects thought,
// signature, media, executable-code, server-tool and function-response
// members that have no Responses mapping.
func g2rCheckPartPayloads(part map[string]json.RawMessage, pi int, prefix string) *RouterError {
	return checkGeminiPartPayloads(part, pi, prefix, "Responses")
}

// checkGeminiPartPayloads is the destination-neutral Part validator shared
// by the Gemini response bridges. dest names the downstream representation
// in value-free diagnostics ("Responses" or "Anthropic"). The Responses
// wrapper above preserves the exact existing behavior and messages.
func checkGeminiPartPayloads(part map[string]json.RawMessage, pi int, prefix, dest string) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no "+dest+" representation", what)}
	}
	payloads := 0
	for _, k := range []string{"text", "inlineData", "fileData", "functionCall",
		"functionResponse", "executableCode", "codeExecutionResult"} {
		if rawV, ok := part[k]; ok && !isNull(rawV) {
			payloads++
		}
	}
	if payloads > 1 {
		return bad
	}
	if rawT, ok := part["thought"]; ok && !isNull(rawT) {
		var b bool
		if err := json.Unmarshal(rawT, &b); err != nil {
			return bad
		}
		if b {
			return unrepresentable(fmt.Sprintf("%s.parts[%d].thought", prefix, pi))
		}
	}
	for _, k := range []string{"thoughtSignature", "inlineData", "fileData", "executableCode",
		"codeExecutionResult", "toolCall", "toolResponse", "mediaResolution", "videoMetadata",
		"partMetadata", "mediaProcessing", "functionResponse"} {
		if rawV, ok := part[k]; ok && !isNull(rawV) {
			return unrepresentable(fmt.Sprintf("%s.parts[%d].%s", prefix, pi, k))
		}
	}
	return nil
}

// g2rParseFunctionCall validates one complete functionCall part. Partial-arg
// streaming, willContinue and thought signatures fail closed. Missing args
// default to the empty object. The returned id is "" when the provider
// omitted it; callers mint response/stream-scoped compatibility ids.
func g2rParseFunctionCall(raw json.RawMessage, pi int, lim Limits, prefix string) (name, id string, hasID bool, args json.RawMessage, rerr *RouterError) {
	return parseGeminiFunctionCall(raw, pi, lim, prefix, "Responses")
}

// parseGeminiFunctionCall is the destination-neutral functionCall validator
// shared by the Gemini response bridges. dest names the downstream
// representation in value-free diagnostics and selects the matching strict
// object validator (identical behavior, destination-appropriate wording).
// The Responses wrapper above preserves the exact existing behavior.
func parseGeminiFunctionCall(raw json.RawMessage, pi int, lim Limits, prefix, dest string) (name, id string, hasID bool, args json.RawMessage, rerr *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no "+dest+" representation", what)}
	}
	strict := responsesStrictObject
	if dest != "Responses" {
		strict = r2aStrictObject
	}
	fc, rerr := strict(raw, map[string]bool{
		"name": true, "args": true, "id": true,
		"partialArgs": true, "willContinue": true, "thoughtSignature": true,
	}, fmt.Sprintf("%s.parts[%d].functionCall", prefix, pi))
	if rerr != nil {
		return "", "", false, nil, rerr
	}
	if rawPA, ok := fc["partialArgs"]; ok && !isNull(rawPA) {
		var arr []json.RawMessage
		if err := json.Unmarshal(rawPA, &arr); err != nil || len(arr) > 0 {
			return "", "", false, nil, unrepresentable(fmt.Sprintf("%s.parts[%d].functionCall.partialArgs", prefix, pi))
		}
	}
	if rawWC, ok := fc["willContinue"]; ok && !isNull(rawWC) {
		var b bool
		if err := json.Unmarshal(rawWC, &b); err != nil {
			return "", "", false, nil, bad
		}
		if b {
			return "", "", false, nil, unrepresentable(fmt.Sprintf("%s.parts[%d].functionCall.willContinue", prefix, pi))
		}
	}
	if rawTS, ok := fc["thoughtSignature"]; ok && !isNull(rawTS) {
		return "", "", false, nil, unrepresentable(fmt.Sprintf("%s.parts[%d].functionCall.thoughtSignature", prefix, pi))
	}
	var n string
	if rawN, ok := fc["name"]; !ok || json.Unmarshal(rawN, &n) != nil || strings.TrimSpace(n) == "" {
		return "", "", false, nil, bad
	}
	if err := validateToolName(n); err != nil {
		return "", "", false, nil, bad
	}
	var callID string
	var present bool
	if rawID, ok := fc["id"]; ok && !isNull(rawID) {
		var s string
		if err := json.Unmarshal(rawID, &s); err != nil || strings.TrimSpace(s) == "" {
			return "", "", false, nil, bad
		}
		if err := validateCallID(s, lim); err != nil {
			return "", "", false, nil, bad
		}
		callID, present = s, true
	}
	out := json.RawMessage("{}")
	if rawArgs, ok := fc["args"]; ok && !isNull(rawArgs) {
		compacted, rerr := g2cCompactArgsObject(
			fmt.Sprintf("%s.parts[%d].functionCall.args", prefix, pi), rawArgs, lim)
		if rerr != nil {
			return "", "", false, nil, rerr
		}
		out = compacted
	}
	return n, callID, present, out, nil
}
