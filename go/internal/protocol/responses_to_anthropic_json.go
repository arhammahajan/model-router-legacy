// Responses -> Anthropic JSON response translation.
//
// See responses_to_anthropic_response.go split: this file holds the complete JSON translation.
package protocol

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
)

// Conformance normalizes it.
func newAnthropicID(prefix string) string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return prefix + "_" + hex.EncodeToString(b[:])
}

// r2aStrictObject decodes a JSON object, rejecting non-objects and any
// member outside the allowed set. `what` is a static field path for
// value-free diagnostics.
func r2aStrictObject(raw json.RawMessage, allowed map[string]bool, what string) (map[string]json.RawMessage, *RouterError) {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	keys := make([]string, 0, len(obj))
	for k := range obj {
		keys = append(keys, k)
	}
	sortResponsesStrings(keys)
	for _, k := range keys {
		if !allowed[k] {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what+"."+k)}
		}
	}
	return obj, nil
}

// TranslateResponsesJSONToAnthropic converts one Responses response into an
// Anthropic Messages response object for the public model name.
//
// Envelope policy: the core contract
// (id/object/created_at/model/status/output/usage/error/incomplete_details)
// is required; documented request echoes
// (background/instructions/max_output_tokens/parallel_tool_calls/reasoning/
// store/temperature/text/tool_choice/tools/top_p/truncation/user/metadata/
// service_tier/previous_response_id/completed_at) are validated and ignored
// when they carry defaults. Non-default features (background=true,
// non-text formats, service tools) fail as unrepresentable; unknown null
// members are accepted as newer defaults, unknown non-null members fail.
func TranslateResponsesJSONToAnthropic(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var top map[string]json.RawMessage
	if err := dec.Decode(&top); err != nil || top == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	obj, rerr := r2aValidateResponseEnvelope(raw)
	if rerr != nil {
		return nil, rerr
	}
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if _, rerr := responseString(obj, "id"); rerr != nil {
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
	var stop string
	switch status {
	case "completed":
	case "incomplete":
		rawDet, ok := obj["incomplete_details"]
		if !ok || isNull(rawDet) {
			return nil, bad
		}
		det, rerr := r2aStrictObject(rawDet, map[string]bool{"reason": true}, "response.incomplete_details")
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
			stop = "max_tokens"
		default:
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream stop reason %q has no Anthropic representation", reason)}
		}
	case "failed":
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream response reported an error"}
	default:
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Anthropic representation", status)}
	}

	rawOut, ok := obj["output"]
	if !ok || isNull(rawOut) {
		return nil, bad
	}
	var items []json.RawMessage
	if err := json.Unmarshal(rawOut, &items); err != nil || items == nil {
		return nil, bad
	}
	texts, trailing, rerr := r2aDecodeOutput(items, lim)
	if rerr != nil {
		return nil, rerr
	}
	nCalls := len(trailing)
	hasCalls := nCalls > 0
	for _, tx := range texts {
		nCalls += len(tx.Calls)
		if len(tx.Calls) > 0 {
			hasCalls = true
		}
	}
	if nCalls > lim.MaxToolCalls {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
	}
	if stop == "" {
		if hasCalls {
			stop = "tool_use"
		} else {
			stop = "end_turn"
		}
	}
	if len(texts) == 0 && !hasCalls {
		return nil, bad
	}

	rawUsage, ok := obj["usage"]
	if !ok || isNull(rawUsage) {
		return nil, bad
	}
	inTokens, outTokens, cacheRead, cacheWrite, rerr := r2aParseUsage(rawUsage)
	if rerr != nil {
		return nil, rerr
	}

	// Calls before the first text segment lead via the trailing bucket;
	// later calls ride on the text segment they followed, so the Anthropic
	// content array preserves the exact upstream output order.
	content := make([]any, 0, len(texts)+len(trailing))
	for _, c := range trailing {
		content = append(content, map[string]any{
			"type": "tool_use", "id": c.CallID, "name": c.Name, "input": c.Input,
		})
	}
	for _, tx := range texts {
		content = append(content, map[string]any{"type": "text", "text": tx.Text})
		for _, c := range tx.Calls {
			content = append(content, map[string]any{
				"type": "tool_use", "id": c.CallID, "name": c.Name, "input": c.Input,
			})
		}
	}
	usageOut := map[string]any{
		"input_tokens":                inTokens,
		"output_tokens":               outTokens,
		"cache_creation_input_tokens": cacheWrite,
		"cache_read_input_tokens":     cacheRead,
	}
	out := map[string]any{
		"id": newAnthropicID("msg"), "type": "message",
		"role": "assistant", "model": publicModel,
		"content": content, "stop_reason": stop,
		"usage": usageOut,
	}
	data, err := json.Marshal(out)
	if err != nil {
		return nil, &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream response"}
	}
	return data, nil
}

// r2aTextBlock is one ordered text segment with the tool calls that followed
// it in output order, so the Anthropic content array preserves the exact
// upstream order without reordering text across tool calls.
