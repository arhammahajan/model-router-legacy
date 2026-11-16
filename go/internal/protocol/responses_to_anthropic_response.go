// Responses -> Anthropic response translation: complete JSON responses and
// the bounded incremental SSE event path.
//
// The guiding rule for unrepresentable upstream features (reasoning items
// and reasoning accounting, refusal content, media/service tools,
// citations/annotations, logprobs, unknown stop reasons, unknown accounting
// or item members) is: fail the translation with HTTP 502, in both strict
// and lossy modes. A truncated or contradictory stream never produces a
// success marker. Errors are value-free: they name field paths, never
// content or secrets.
//
// Usage direction (reviewed against the Responses usage contract and the
// Anthropic Messages usage contract,
// https://docs.anthropic.com/en/api/messages): Responses input_tokens
// already includes cached tokens, while Anthropic excludes the cached
// buckets from input_tokens and reports them separately. Returning the
// Responses input total unchanged would double-count cached tokens when a
// caller sums input+cache_read, so input = input-cached-cache_write with
// subset and overflow checks. A nonzero reasoning counter has no Anthropic
// accounting field and fails closed; only an exact official representation
// could change that.
//
// Streaming accounting limitation: Responses reports prompt accounting only
// in the terminal response.completed event, so message_start carries usage
// zeros as placeholders and the terminal message_delta carries the
// authoritative totals. Downstream clients must use the terminal totals;
// the placeholder is documented on the translator, not corrected in-band
// earlier because no authoritative number exists yet.
//
// Source contracts:
//   - Responses create/streaming
//     (https://developers.openai.com/api/reference/resources/responses/methods/create)
//   - Anthropic Messages
//     (https://docs.anthropic.com/en/api/messages)
package protocol

import (
	"bufio"
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"hash"
	"io"
	"strings"
)

// newAnthropicID mints a nondeterministic Anthropic-style response ID.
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
type r2aTextBlock struct {
	Text  string
	Calls []r2aToolCall
}

// r2aToolCall is a validated Responses function_call for Anthropic
// rendering. CallID carries the Responses call_id (the stable call
// identity); ItemID is the Responses item id (fc_...) and is never used as
// the Anthropic identity. Input is the decoded arguments object.
type r2aToolCall struct {
	CallID string
	ItemID string
	Name   string
	Input  json.RawMessage
}

// r2aDecodeOutput splits Responses output items into ordered text segments
// and ordered function calls. Only message items with output_text content
// and function_call items are supported; every other item type fails
// closed. Text and calls interleave in output order: each text segment
// carries the calls that followed it, plus a trailing call bucket.
func r2aDecodeOutput(items []json.RawMessage, lim Limits) ([]r2aTextBlock, []r2aToolCall, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
	}
	var texts []r2aTextBlock
	var trailing []r2aToolCall
	var pending strings.Builder
	flush := func() {
		if pending.Len() > 0 {
			texts = append(texts, r2aTextBlock{Text: pending.String()})
			pending.Reset()
		}
	}
	seenCall := map[string]bool{}
	seenItem := map[string]bool{}
	totalArgs := 0
	for oi, raw := range items {
		var probe struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal(raw, &probe); err != nil || probe.Type == "" {
			return nil, nil, bad
		}
		switch probe.Type {
		case "message":
			msg, rerr := r2aStrictObject(raw, map[string]bool{
				"id": true, "type": true, "role": true, "content": true, "status": true,
			}, fmt.Sprintf("response.output[%d]", oi))
			if rerr != nil {
				return nil, nil, rerr
			}
			var role string
			if rawRole, ok := msg["role"]; !ok || json.Unmarshal(rawRole, &role) != nil || role != "assistant" {
				return nil, nil, bad
			}
			if rawSt, ok := msg["status"]; ok && !isNull(rawSt) {
				var st string
				if err := json.Unmarshal(rawSt, &st); err != nil ||
					(st != "completed" && st != "incomplete") {
					return nil, nil, bad
				}
			}
			if rawID, ok := msg["id"]; ok && !isNull(rawID) {
				var mid string
				if err := json.Unmarshal(rawID, &mid); err != nil || strings.TrimSpace(mid) == "" {
					return nil, nil, bad
				}
				if seenItem[mid] {
					return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: "Upstream returned conflicting response item identities"}
				}
				seenItem[mid] = true
			}
			rawContent, ok := msg["content"]
			if !ok || isNull(rawContent) {
				return nil, nil, bad
			}
			var parts []json.RawMessage
			if err := json.Unmarshal(rawContent, &parts); err != nil || parts == nil {
				return nil, nil, bad
			}
			for pi, praw := range parts {
				part, rerr := r2aStrictObject(praw, map[string]bool{
					"type": true, "text": true, "annotations": true, "logprobs": true,
					"refusal": true,
				}, fmt.Sprintf("response.output[%d].content[%d]", oi, pi))
				if rerr != nil {
					return nil, nil, rerr
				}
				var ptype string
				if err := json.Unmarshal(part["type"], &ptype); err != nil {
					return nil, nil, bad
				}
				switch ptype {
				case "output_text":
					rawT, ok := part["text"]
					if !ok || isNull(rawT) {
						return nil, nil, bad
					}
					var s string
					if err := json.Unmarshal(rawT, &s); err != nil {
						return nil, nil, bad
					}
					if rawAnn, ok := part["annotations"]; ok && !isNull(rawAnn) {
						var anns []json.RawMessage
						if err := json.Unmarshal(rawAnn, &anns); err != nil || len(anns) > 0 {
							return nil, nil, unrepresentable(fmt.Sprintf("response.output[%d].content[%d].annotations", oi, pi))
						}
					}
					if rawLP, ok := part["logprobs"]; ok && !isNull(rawLP) {
						var lps []json.RawMessage
						if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
							return nil, nil, unrepresentable(fmt.Sprintf("response.output[%d].content[%d].logprobs", oi, pi))
						}
					}
					pending.WriteString(s)
				case "refusal":
					return nil, nil, unrepresentable(fmt.Sprintf("response.output[%d].content[%d].refusal", oi, pi))
				default:
					return nil, nil, unrepresentable(fmt.Sprintf("response.output[%d].content[%d].type", oi, pi))
				}
			}
		case "function_call":
			flush()
			fc, rerr := r2aStrictObject(raw, map[string]bool{
				"type": true, "id": true, "call_id": true, "name": true,
				"arguments": true, "status": true, "namespace": true,
				"caller": true, "async": true,
			}, fmt.Sprintf("response.output[%d]", oi))
			if rerr != nil {
				return nil, nil, rerr
			}
			for _, k := range []string{"namespace", "caller"} {
				if rawV, ok := fc[k]; ok && !isNull(rawV) {
					return nil, nil, unrepresentable(fmt.Sprintf("response.output[%d].%s", oi, k))
				}
			}
			if rawA, ok := fc["async"]; ok && !isNull(rawA) {
				var b bool
				if err := json.Unmarshal(rawA, &b); err != nil {
					return nil, nil, bad
				}
				if b {
					return nil, nil, unrepresentable(fmt.Sprintf("response.output[%d].async", oi))
				}
			}
			var callID, name string
			if rawC, ok := fc["call_id"]; !ok || json.Unmarshal(rawC, &callID) != nil || strings.TrimSpace(callID) == "" {
				return nil, nil, bad
			}
			if err := validateToolName(callID); err != nil {
				return nil, nil, bad
			}
			if rawN, ok := fc["name"]; !ok || json.Unmarshal(rawN, &name) != nil || strings.TrimSpace(name) == "" {
				return nil, nil, bad
			}
			if err := validateToolName(name); err != nil {
				return nil, nil, bad
			}
			if seenCall[callID] {
				return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
			seenCall[callID] = true
			var itemID string
			if rawI, ok := fc["id"]; ok && !isNull(rawI) {
				if err := json.Unmarshal(rawI, &itemID); err != nil || strings.TrimSpace(itemID) == "" {
					return nil, nil, bad
				}
				if seenItem[itemID] {
					return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: "Upstream returned conflicting response item identities"}
				}
				seenItem[itemID] = true
			}
			if rawSt, ok := fc["status"]; ok && !isNull(rawSt) {
				var st string
				if err := json.Unmarshal(rawSt, &st); err != nil ||
					(st != "completed" && st != "incomplete") {
					return nil, nil, bad
				}
			}
			input := json.RawMessage("{}")
			if rawA, ok := fc["arguments"]; ok && !isNull(rawA) {
				var s string
				if err := json.Unmarshal(rawA, &s); err != nil {
					return nil, nil, bad
				}
				if strings.TrimSpace(s) != "" {
					compacted, rerr := compactChatArgs(
						fmt.Sprintf("response.output[%d].arguments", oi), s, lim)
					if rerr != nil {
						return nil, nil, rerr
					}
					input = compacted
				}
			}
			totalArgs += len(input)
			if len(input) > lim.MaxArgsChars || totalArgs > lim.MaxStreamArgsChars {
				return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
			call := r2aToolCall{CallID: callID, ItemID: itemID, Name: name, Input: input}
			if len(texts) > 0 {
				texts[len(texts)-1].Calls = append(texts[len(texts)-1].Calls, call)
			} else {
				trailing = append(trailing, call)
			}
		default:
			return nil, nil, unrepresentable(fmt.Sprintf("response.output[%d].type", oi))
		}
	}
	flush()
	return texts, trailing, nil
}

// r2aParseUsage validates one Responses usage object and returns Anthropic
// accounting: input (excluding cached buckets), completion, cache_read and
// cache_write. Per the Responses contract, input_tokens already includes
// cached tokens, so input = input-cached-cache_write with subset, total and
// overflow checks. A nonzero reasoning counter has no Anthropic accounting
// field and fails closed. Unknown null members are accepted as newer
// defaults; unknown non-null members fail.
func r2aParseUsage(raw json.RawMessage) (input, completion, cacheRead, cacheWrite int, rerr *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
	}
	var rawObj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &rawObj); err != nil || rawObj == nil {
		return 0, 0, 0, 0, bad
	}
	for k, v := range rawObj {
		switch k {
		case "input_tokens", "input_tokens_details", "output_tokens", "output_tokens_details", "total_tokens":
		default:
			if isNull(v) {
				continue
			}
			return 0, 0, 0, 0, unrepresentable("response.usage." + k)
		}
	}
	obj := map[string]json.RawMessage{}
	for k, v := range rawObj {
		switch k {
		case "input_tokens", "input_tokens_details", "output_tokens", "output_tokens_details", "total_tokens":
			obj[k] = v
		}
	}
	var total, inTotal int
	for _, k := range []string{"input_tokens", "output_tokens", "total_tokens"} {
		rawN, ok := obj[k]
		if !ok || isNull(rawN) {
			return 0, 0, 0, 0, bad
		}
		n, rerr := responseInt(rawN)
		if rerr != nil {
			return 0, 0, 0, 0, rerr
		}
		switch k {
		case "input_tokens":
			inTotal = n
		case "output_tokens":
			completion = n
		case "total_tokens":
			total = n
		}
	}
	if rawDet, ok := obj["input_tokens_details"]; ok && !isNull(rawDet) {
		var detRaw map[string]json.RawMessage
		if err := json.Unmarshal(rawDet, &detRaw); err != nil || detRaw == nil {
			return 0, 0, 0, 0, bad
		}
		for k, v := range detRaw {
			switch k {
			case "cached_tokens", "cache_write_tokens", "text_tokens", "audio_tokens", "image_tokens":
			default:
				if isNull(v) {
					continue
				}
				return 0, 0, 0, 0, unrepresentable("response.usage.input_tokens_details." + k)
			}
		}
		for k, v := range detRaw {
			switch k {
			case "cached_tokens", "cache_write_tokens", "text_tokens", "audio_tokens", "image_tokens":
			default:
				continue
			}
			if isNull(v) {
				continue
			}
			n, rerr := responseInt(v)
			if rerr != nil {
				return 0, 0, 0, 0, rerr
			}
			switch k {
			case "cached_tokens":
				cacheRead = n
			case "cache_write_tokens":
				cacheWrite = n
			default:
				if n != 0 {
					return 0, 0, 0, 0, unrepresentable("response.usage.input_tokens_details." + k)
				}
			}
		}
	}
	if rawDet, ok := obj["output_tokens_details"]; ok && !isNull(rawDet) {
		var detRaw map[string]json.RawMessage
		if err := json.Unmarshal(rawDet, &detRaw); err != nil || detRaw == nil {
			return 0, 0, 0, 0, bad
		}
		for k, v := range detRaw {
			switch k {
			case "reasoning_tokens", "audio_tokens", "text_tokens", "accepted_prediction_tokens", "rejected_prediction_tokens":
			default:
				if isNull(v) {
					continue
				}
				return 0, 0, 0, 0, unrepresentable("response.usage.output_tokens_details." + k)
			}
		}
		for k, v := range detRaw {
			switch k {
			case "reasoning_tokens", "audio_tokens", "text_tokens", "accepted_prediction_tokens", "rejected_prediction_tokens":
			default:
				continue
			}
			if isNull(v) {
				continue
			}
			n, rerr := responseInt(v)
			if rerr != nil {
				return 0, 0, 0, 0, rerr
			}
			if k == "reasoning_tokens" {
				if n != 0 {
					// No Anthropic usage field carries reasoning tokens;
					// folding them into output_tokens would misreport the
					// text total, so refuse explicitly.
					return 0, 0, 0, 0, unrepresentable("response.usage.output_tokens_details.reasoning_tokens")
				}
				continue
			}
			if n != 0 {
				return 0, 0, 0, 0, unrepresentable("response.usage.output_tokens_details." + k)
			}
		}
	}
	if cacheRead < 0 || cacheRead > inTotal {
		return 0, 0, 0, 0, bad
	}
	if cacheWrite < 0 || cacheWrite > inTotal {
		return 0, 0, 0, 0, bad
	}
	if cacheRead+cacheWrite > inTotal {
		return 0, 0, 0, 0, bad
	}
	sum := inTotal + completion
	if sum < inTotal || sum < completion {
		return 0, 0, 0, 0, bad
	}
	if total != sum {
		return 0, 0, 0, 0, bad
	}
	return inTotal - cacheRead - cacheWrite, completion, cacheRead, cacheWrite, nil
}

// r2aValidateResponseEnvelope validates the full Responses response envelope,
// allowing documented request echoes with defaults while failing
// unrepresentable non-default features and unknown non-null members.
func r2aValidateResponseEnvelope(raw json.RawMessage) (map[string]json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
	}
	var top map[string]json.RawMessage
	if err := json.Unmarshal(raw, &top); err != nil || top == nil {
		return nil, bad
	}
	core := map[string]bool{
		"id": true, "object": true, "created_at": true, "model": true,
		"status": true, "output": true, "usage": true,
		"error": true, "incomplete_details": true,
	}
	for k, v := range top {
		if core[k] {
			continue
		}
		if isNull(v) {
			continue
		}
		switch k {
		case "background":
			var b bool
			if err := json.Unmarshal(v, &b); err != nil {
				return nil, bad
			}
			if b {
				return nil, unrepresentable("response.background")
			}
		case "instructions":
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return nil, bad
			}
		case "max_output_tokens":
			if _, rerr := responseInt(v); rerr != nil {
				return nil, bad
			}
		case "parallel_tool_calls":
			var b bool
			if err := json.Unmarshal(v, &b); err != nil {
				return nil, bad
			}
		case "previous_response_id":
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return nil, bad
			}
		case "reasoning":
			var obj map[string]json.RawMessage
			if err := json.Unmarshal(v, &obj); err != nil || obj == nil {
				return nil, bad
			}
			for rk, rv := range obj {
				switch rk {
				case "effort":
					if isNull(rv) {
						continue
					}
					var s string
					if err := json.Unmarshal(rv, &s); err != nil {
						return nil, bad
					}
				case "summary":
					if isNull(rv) {
						continue
					}
					var arr []json.RawMessage
					if err := json.Unmarshal(rv, &arr); err != nil {
						return nil, bad
					}
				case "generate_summary":
					if isNull(rv) {
						continue
					}
					var s string
					if err := json.Unmarshal(rv, &s); err != nil {
						return nil, bad
					}
				default:
					if isNull(rv) {
						continue
					}
					return nil, unrepresentable("response.reasoning." + rk)
				}
			}
		case "store":
			var b bool
			if err := json.Unmarshal(v, &b); err != nil {
				return nil, bad
			}
		case "temperature", "top_p":
			lit := strings.TrimSpace(string(v))
			if lit == "" || lit[0] == '"' || lit[0] == '\'' {
				return nil, bad
			}
			var n json.Number
			if err := json.Unmarshal(v, &n); err != nil {
				return nil, bad
			}
			if _, err := n.Float64(); err != nil {
				return nil, bad
			}
		case "text":
			var obj map[string]json.RawMessage
			if err := json.Unmarshal(v, &obj); err != nil || obj == nil {
				return nil, bad
			}
			for tk, tv := range obj {
				if tk != "format" {
					if isNull(tv) {
						continue
					}
					return nil, unrepresentable("response.text." + tk)
				}
				var fmtObj map[string]json.RawMessage
				if err := json.Unmarshal(tv, &fmtObj); err != nil || fmtObj == nil {
					return nil, bad
				}
				for fk, fv := range fmtObj {
					if fk != "type" {
						if isNull(fv) {
							continue
						}
						return nil, unrepresentable("response.text.format." + fk)
					}
					var t string
					if err := json.Unmarshal(fv, &t); err != nil || t != "text" {
						if err != nil {
							return nil, bad
						}
						return nil, unrepresentable("response.text.format.type")
					}
				}
			}
		case "tool_choice":
			var s string
			if err := json.Unmarshal(v, &s); err == nil {
				if s != "auto" && s != "none" && s != "required" {
					return nil, bad
				}
			} else {
				var obj map[string]json.RawMessage
				if err := json.Unmarshal(v, &obj); err != nil || obj == nil {
					return nil, bad
				}
			}
		case "tools":
			var arr []json.RawMessage
			if err := json.Unmarshal(v, &arr); err != nil {
				return nil, bad
			}
		case "truncation":
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return nil, bad
			}
			if s != "auto" && s != "disabled" {
				return nil, unrepresentable("response.truncation")
			}
		case "user":
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return nil, bad
			}
		case "metadata":
			var obj map[string]json.RawMessage
			if err := json.Unmarshal(v, &obj); err != nil || obj == nil {
				return nil, bad
			}
		case "service_tier":
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return nil, bad
			}
		case "completed_at":
			if rerr := r2cValidateCreatedAt(v); rerr != nil {
				return nil, bad
			}
		default:
			return nil, unrepresentable("response." + k)
		}
	}
	return top, nil
}

// --- Streaming ---

// ResponsesToAnthropicSSETranslator converts a Responses SSE stream into
// Anthropic Messages SSE events, enforcing a typed stream state machine and
// all buffer bounds. A truncated stream (EOF before a terminal completed/
// incomplete event), usage arriving before completion, unfinished tool
// arguments, or any unrepresentable event is a failure, never a synthetic
// success.
//
// Client limitation: Responses reports prompt accounting only in the
// terminal event, so the translator emits message_start with usage zeros as
// placeholders and corrects them authoritatively in the terminal
// message_delta. Downstream clients must use the terminal totals; summing
// the placeholder with cache buckets would underreport.
//
// Terminal consistency is enforced without retaining all text: streamed text
// is hashed (sha256) per block under the Limits bounds, and the repeated
// full payload in response.completed must hash identically. Tool arguments
// are retained under the args bounds (required to validate complete JSON
// objects) and compared compactly.
type ResponsesToAnthropicSSETranslator struct {
	PublicModel string
	Limits      Limits

	msgID     string
	upstream  string
	lastSeq   int
	nextIdx   int
	started   bool
	done      bool
	seq       int
	blocks    []*r2aStreamBlock
	byItem    map[string]*r2aStreamBlock
	byCall    map[string]*r2aStreamBlock
	totalArgs int
	totalText int
	frameLen  int
	sawCreated bool
}

type r2aStreamBlock struct {
	kind     string // "text" | "tool"
	itemID   string
	outIdx   int
	anthIdx  int
	emitted  bool
	closed   bool
	hash     hash.Hash
	textLen  int
	callID   string
	name     string
	args     strings.Builder
	argsLen  int
	sentLen  int
	textDone bool
	partDone bool
	itemDone bool
	argsDone bool
}

// Translate reads Responses SSE from r and writes Anthropic SSE events to w,
// calling flush after each frame. It returns promptly after the terminal
// sequence (response.completed/incomplete validated, message_delta and
// message_stop emitted): EOF is not required after the protocol terminal
// and bytes after the terminal marker belong to the next generation and are
// left unread. A downstream write failure stops upstream reads immediately.
func (t *ResponsesToAnthropicSSETranslator) Translate(r io.Reader, w io.Writer, flush func()) *RouterError {
	t.msgID = newAnthropicID("msg")
	t.lastSeq = -1
	t.byItem = map[string]*r2aStreamBlock{}
	t.byCall = map[string]*r2aStreamBlock{}
	br := bufio.NewReaderSize(r, 64*1024)
	var dataLines []string
	var frameEvent string
	emit := func() *RouterError {
		data := strings.Join(dataLines, "\n")
		evName := frameEvent
		dataLines = nil
		frameEvent = ""
		t.frameLen = 0
		return t.handlePayload(data, evName, w, flush)
	}
	for {
		line, err := readLineBounded(br, t.Limits.MaxFrameBytes)
		if err != nil {
			if err == io.EOF {
				if len(dataLines) > 0 {
					if rerr := emit(); rerr != nil {
						return rerr
					}
				}
				if t.done {
					return nil
				}
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream ended without completion"}
			}
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: err.Error()}
		}
		t.frameLen += len(line) + 1
		if t.frameLen > t.Limits.MaxFrameBytes {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream SSE frame exceeds the size bound"}
		}
		if line == "" {
			if len(dataLines) == 0 && frameEvent == "" {
				t.frameLen = 0
				continue
			}
			if rerr := emit(); rerr != nil {
				return rerr
			}
			if t.done {
				return nil
			}
			continue
		}
		if strings.HasPrefix(line, ":") {
			continue
		}
		name, value, _ := strings.Cut(line, ":")
		value = strings.TrimPrefix(value, " ")
		switch name {
		case "event":
			// Named SSE event: the data payload's type must match when
			// present. Data-only frames (no event line) remain supported
			// per existing tests.
			if frameEvent != "" && frameEvent != value {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
			}
			frameEvent = value
		case "data":
			dataLines = append(dataLines, value)
		default:
		}
	}
}

func (t *ResponsesToAnthropicSSETranslator) writeEvent(w io.Writer, flush func(), name string, payload map[string]any) *RouterError {
	payload["type"] = name
	var buf bytes.Buffer
	buf.WriteString("event: ")
	buf.WriteString(name)
	buf.WriteString("\ndata: ")
	data, err := json.Marshal(payload)
	if err != nil {
		return &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream event"}
	}
	buf.Write(data)
	buf.WriteString("\n\n")
	if buf.Len() > t.Limits.MaxFrameBytes {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream response exceeds the size bound"}
	}
	if _, err := w.Write(buf.Bytes()); err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	if flush != nil {
		flush()
	}
	return nil
}

func (t *ResponsesToAnthropicSSETranslator) ensureStarted(w io.Writer, flush func()) *RouterError {
	if t.started {
		return nil
	}
	t.started = true
	return t.writeEvent(w, flush, "message_start", map[string]any{
		"message": map[string]any{
			"id": t.msgID, "type": "message", "role": "assistant",
			"model": t.PublicModel, "content": []any{},
			"stop_reason": nil,
			// Placeholder accounting: the authoritative totals arrive in
			// the terminal message_delta. See the translator doc comment.
			"usage": map[string]any{
				"input_tokens": 0, "output_tokens": 0,
				"cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
			},
		},
	})
}

// checkSeq validates the Responses sequence_number contract: present,
// integer, strictly increasing. Gaps are tolerated (retries may skip), but
// replays and reorders fail closed.
func (t *ResponsesToAnthropicSSETranslator) checkSeq(ev map[string]json.RawMessage, what string) *RouterError {
	raw, ok := ev["sequence_number"]
	if !ok || isNull(raw) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	n, rerr := responseInt(raw)
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	_ = what
	if n <= t.lastSeq {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	t.lastSeq = n
	return nil
}

func (t *ResponsesToAnthropicSSETranslator) checkRespID(ev map[string]json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	raw, ok := ev["response"]
	if !ok || isNull(raw) {
		return nil // not every event carries the response object.
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		return bad
	}
	rawID, ok := obj["id"]
	if !ok || isNull(rawID) {
		return nil
	}
	var id string
	if err := json.Unmarshal(rawID, &id); err != nil || id == "" {
		return bad
	}
	if t.upstream == "" {
		t.upstream = id
		return nil
	}
	if id != t.upstream {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response identities"}
	}
	return nil
}

// r2aCheckEventKeys rejects unknown semantic members on streaming
// events: unknown non-null members fail, unknown null members are accepted
// as newer defaults (matching the envelope policy).
func r2aCheckEventKeys(ev map[string]json.RawMessage, allowed map[string]bool, what string) *RouterError {
	for k, v := range ev {
		if allowed[k] {
			continue
		}
		if isNull(v) {
			continue
		}
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what+"."+k)}
	}
	return nil
}

// r2aValidateStreamResponse validates a streamed response object with the
// canonical envelope validator. Partial created/progress objects pass (only
// unknown non-null members fail); the terminal object is fully validated by
// the caller afterwards for required members.
func (t *ResponsesToAnthropicSSETranslator) validateStreamResponse(obj map[string]json.RawMessage) *RouterError {
	raw, err := json.Marshal(obj)
	if err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if _, rerr := r2aValidateResponseEnvelope(json.RawMessage(raw)); rerr != nil {
		return rerr
	}
	return nil
}

func (t *ResponsesToAnthropicSSETranslator) handlePayload(data, frameEvent string, w io.Writer, flush func()) *RouterError {
	if data == "[DONE]" {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	var ev map[string]json.RawMessage
	if err := json.Unmarshal([]byte(data), &ev); err != nil || ev == nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	var typ string
	if rawT, ok := ev["type"]; !ok || json.Unmarshal(rawT, &typ) != nil || typ == "" {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if frameEvent != "" && frameEvent != typ {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if rerr := t.checkSeq(ev, typ); rerr != nil {
		return rerr
	}
	if rerr := t.checkRespID(ev); rerr != nil {
		return rerr
	}
	if t.done {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream sent content after completion"}
	}
	// Valid start: the first event must be response.created. Queued and
	// in_progress are lifecycle no-ops only after creation.
	if !t.sawCreated {
		if typ != "response.created" {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream ended without completion"}
		}
	}
	switch typ {
	case "response.created":
		return t.onCreated(ev, w, flush)
	case "response.queued", "response.in_progress":
		if rerr := r2aCheckEventKeys(ev, map[string]bool{"type": true, "sequence_number": true, "response": true}, typ); rerr != nil {
			return rerr
		}
		if rawResp, ok := ev["response"]; ok && !isNull(rawResp) {
			var obj map[string]json.RawMessage
			if err := json.Unmarshal(rawResp, &obj); err != nil || obj == nil {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
			}
			if rerr := t.validateStreamResponse(obj); rerr != nil {
				return rerr
			}
		}
		return nil
	case "response.output_item.added":
		return t.onItemAdded(ev, w, flush)
	case "response.content_part.added":
		return t.onPartAdded(ev)
	case "response.output_text.delta":
		return t.onTextDelta(ev, w, flush)
	case "response.output_text.done":
		return t.onTextDone(ev, w, flush)
	case "response.content_part.done":
		return t.onPartDone(ev)
	case "response.function_call_arguments.delta":
		return t.onArgsDelta(ev, w, flush)
	case "response.function_call_arguments.done":
		return t.onArgsDone(ev, w, flush)
	case "response.output_item.done":
		return t.onItemDone(ev)
	case "response.completed", "response.incomplete":
		return t.onTerminal(ev, typ == "response.incomplete", w, flush)
	case "response.failed":
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream reported an error"}
	case "error":
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream reported an error"}
	default:
		// Refusal deltas, reasoning summaries, media calls and any other
		// upstream feature have no Anthropic representation: fail rather
		// than silently dropping content the client would never see.
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", typ)}
	}
}

func r2aEventObject(ev map[string]json.RawMessage, key string) (map[string]json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	raw, ok := ev[key]
	if !ok || isNull(raw) {
		return nil, bad
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		return nil, bad
	}
	return obj, nil
}

func (t *ResponsesToAnthropicSSETranslator) onCreated(ev map[string]json.RawMessage, w io.Writer, flush func()) *RouterError {
	if t.sawCreated {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream sent a duplicate stream start"}
	}
	if rerr := r2aCheckEventKeys(ev, map[string]bool{"type": true, "sequence_number": true, "response": true}, "response.created"); rerr != nil {
		return rerr
	}
	// checkRespID already captured the response id; the created event must
	// carry the response object, validated with the canonical envelope
	// validator so unknown terminal semantics cannot be dropped.
	resp, rerr := r2aEventObject(ev, "response")
	if rerr != nil {
		return rerr
	}
	if rerr := t.validateStreamResponse(resp); rerr != nil {
		return rerr
	}
	t.sawCreated = true
	return t.ensureStarted(w, flush)
}

func (t *ResponsesToAnthropicSSETranslator) allocIndex() (int, *RouterError) {
	if t.nextIdx >= t.Limits.MaxStreamBlocks {
		return 0, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream exceeds the content block bound"}
	}
	idx := t.nextIdx
	t.nextIdx++
	return idx, nil
}

func (t *ResponsesToAnthropicSSETranslator) onItemAdded(ev map[string]json.RawMessage, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
	}
	if rerr := r2aCheckEventKeys(ev, map[string]bool{"type": true, "sequence_number": true, "output_index": true, "item": true}, "response.output_item.added"); rerr != nil {
		return rerr
	}
	rawIdx, ok := ev["output_index"]
	if !ok || isNull(rawIdx) {
		return bad
	}
	outIdx, rerr := responseInt(rawIdx)
	if rerr != nil {
		return rerr
	}
	item, rerr := r2aEventObject(ev, "item")
	if rerr != nil {
		return rerr
	}
	var itype string
	if rawT, ok := item["type"]; !ok || json.Unmarshal(rawT, &itype) != nil || itype == "" {
		return bad
	}
	var itemID string
	if rawID, ok := item["id"]; ok && !isNull(rawID) {
		if err := json.Unmarshal(rawID, &itemID); err != nil || itemID == "" {
			return bad
		}
		if _, dup := t.byItem[itemID]; dup {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting response item identities"}
		}
	}
	switch itype {
	case "message":
		if rerr := r2aCheckEventKeys(item, map[string]bool{"type": true, "id": true, "status": true, "role": true, "content": true}, "response.output_item.added.item"); rerr != nil {
			return rerr
		}
		var role string
		if rawRole, ok := item["role"]; !ok || json.Unmarshal(rawRole, &role) != nil || role != "assistant" {
			return bad
		}
		var status string
		if rawSt, ok := item["status"]; !ok || json.Unmarshal(rawSt, &status) != nil || status != "in_progress" {
			return bad
		}
		if rawContent, ok := item["content"]; !ok || isNull(rawContent) {
			return bad
		} else {
			var arr []json.RawMessage
			if err := json.Unmarshal(rawContent, &arr); err != nil || arr == nil || len(arr) != 0 {
				return bad
			}
		}
		b := &r2aStreamBlock{kind: "text", itemID: itemID, outIdx: outIdx, anthIdx: -1, hash: sha256.New()}
		for _, b2 := range t.blocks {
			if b2.outIdx == outIdx {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting response item identities"}
			}
		}
		t.blocks = append(t.blocks, b)
		if itemID != "" {
			t.byItem[itemID] = b
		}
		if len(t.blocks) > t.Limits.MaxToolCalls {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
		}
		return nil
	case "function_call":
		if rerr := r2aCheckEventKeys(item, map[string]bool{
			"type": true, "id": true, "call_id": true, "name": true,
			"arguments": true, "status": true, "namespace": true,
			"caller": true, "async": true,
		}, "response.output_item.added.item"); rerr != nil {
			return rerr
		}
		for _, k := range []string{"namespace", "caller"} {
			if rawV, ok := item[k]; ok && !isNull(rawV) {
				return unrepresentable(fmt.Sprintf("response.output_item.added.item.%s", k))
			}
		}
		if rawA, ok := item["async"]; ok && !isNull(rawA) {
			var bAsync bool
			if err := json.Unmarshal(rawA, &bAsync); err != nil {
				return bad
			}
			if bAsync {
				return unrepresentable("response.output_item.added.item.async")
			}
		}
		var status string
		if rawSt, ok := item["status"]; !ok || json.Unmarshal(rawSt, &status) != nil || status != "in_progress" {
			return bad
		}
		var callID, name string
		if rawC, ok := item["call_id"]; !ok || json.Unmarshal(rawC, &callID) != nil || strings.TrimSpace(callID) == "" {
			return bad
		}
		if err := validateToolName(callID); err != nil {
			return bad
		}
		if rawN, ok := item["name"]; !ok || json.Unmarshal(rawN, &name) != nil || strings.TrimSpace(name) == "" {
			return bad
		}
		if err := validateToolName(name); err != nil {
			return bad
		}
		if _, dup := t.byCall[callID]; dup {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting tool call identities"}
		}
		for _, b2 := range t.blocks {
			if b2.outIdx == outIdx {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting response item identities"}
			}
		}
		b := &r2aStreamBlock{kind: "tool", itemID: itemID, outIdx: outIdx, anthIdx: -1, callID: callID, name: name}
		t.blocks = append(t.blocks, b)
		if itemID != "" {
			t.byItem[itemID] = b
		}
		t.byCall[callID] = b
		if len(t.blocks) > t.Limits.MaxToolCalls {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
		}
		if rerr := t.ensureStarted(w, flush); rerr != nil {
			return rerr
		}
		idx, rerr := t.allocIndex()
		if rerr != nil {
			return rerr
		}
		// Anthropic block indexes are dense in first-appearance order, so
		// tool-first and text-first streams keep distinct indexes.
		b.anthIdx = idx
		b.emitted = true
		_ = outIdx
		return t.writeEvent(w, flush, "content_block_start", map[string]any{
			"index": idx,
			"content_block": map[string]any{
				"type": "tool_use", "id": callID, "name": name, "input": map[string]any{},
			},
		})
	default:
		return unrepresentable("response.output_item.added.item.type")
	}
}

func (t *ResponsesToAnthropicSSETranslator) findBlock(itemID string, outIdx int) *r2aStreamBlock {
	if itemID != "" {
		if b, ok := t.byItem[itemID]; ok {
			if b.outIdx == outIdx {
				return b
			}
			return nil
		}
	}
	for _, b := range t.blocks {
		if b.outIdx == outIdx && (itemID == "" || b.itemID == itemID || b.itemID == "") {
			return b
		}
	}
	return nil
}

func (t *ResponsesToAnthropicSSETranslator) onPartAdded(ev map[string]json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := r2aCheckEventKeys(ev, map[string]bool{"type": true, "sequence_number": true, "output_index": true, "item_id": true, "content_index": true, "part": true}, "response.content_part.added"); rerr != nil {
		return rerr
	}
	rawIdx, ok := ev["output_index"]
	if !ok || isNull(rawIdx) {
		return bad
	}
	outIdx, rerr := responseInt(rawIdx)
	if rerr != nil {
		return rerr
	}
	part, rerr := r2aEventObject(ev, "part")
	if rerr != nil {
		return rerr
	}
	if rerr := r2aCheckEventKeys(part, map[string]bool{"type": true, "text": true, "annotations": true, "logprobs": true}, "response.content_part.added.part"); rerr != nil {
		return rerr
	}
	var ptype string
	if rawT, ok := part["type"]; !ok || json.Unmarshal(rawT, &ptype) != nil || ptype != "output_text" {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.content_part.added.part.type")}
	}
	if rawAnn, ok := part["annotations"]; ok && !isNull(rawAnn) {
		var anns []json.RawMessage
		if err := json.Unmarshal(rawAnn, &anns); err != nil || len(anns) > 0 {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.content_part.added.part.annotations")}
		}
	}
	if rawLP, ok := part["logprobs"]; ok && !isNull(rawLP) {
		var lps []json.RawMessage
		if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.content_part.added.part.logprobs")}
		}
	}
	var itemID string
	if rawID, ok := ev["item_id"]; ok && !isNull(rawID) {
		if err := json.Unmarshal(rawID, &itemID); err != nil {
			return bad
		}
	}
	if rawCI, ok := ev["content_index"]; ok && !isNull(rawCI) {
		ci, rerr := responseInt(rawCI)
		if rerr != nil {
			return rerr
		}
		if ci != 0 {
			return bad
		}
	}
	b := t.findBlock(itemID, outIdx)
	if b == nil || b.kind != "text" {
		return bad
	}
	if itemID != "" && b.itemID != "" && itemID != b.itemID {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
	}
	if b.itemDone {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream sent content after completion"}
	}
	return nil
}

func (t *ResponsesToAnthropicSSETranslator) emitTextStart(b *r2aStreamBlock, w io.Writer, flush func()) *RouterError {
	if b.emitted {
		return nil
	}
	if rerr := t.ensureStarted(w, flush); rerr != nil {
		return rerr
	}
	idx, rerr := t.allocIndex()
	if rerr != nil {
		return rerr
	}
	b.anthIdx = idx
	b.emitted = true
	return t.writeEvent(w, flush, "content_block_start", map[string]any{
		"index":         idx,
		"content_block": map[string]any{"type": "text", "text": ""},
	})
}

func (t *ResponsesToAnthropicSSETranslator) onTextDelta(ev map[string]json.RawMessage, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := r2aCheckEventKeys(ev, map[string]bool{"type": true, "sequence_number": true, "output_index": true, "item_id": true, "content_index": true, "delta": true, "logprobs": true}, "response.output_text.delta"); rerr != nil {
		return rerr
	}
	rawIdx, ok := ev["output_index"]
	if !ok || isNull(rawIdx) {
		return bad
	}
	outIdx, rerr := responseInt(rawIdx)
	if rerr != nil {
		return rerr
	}
	var itemID string
	if rawID, ok := ev["item_id"]; ok && !isNull(rawID) {
		if err := json.Unmarshal(rawID, &itemID); err != nil {
			return bad
		}
	}
	if rawCI, ok := ev["content_index"]; ok && !isNull(rawCI) {
		ci, rerr := responseInt(rawCI)
		if rerr != nil {
			return rerr
		}
		if ci != 0 {
			return bad
		}
	}
	b := t.findBlock(itemID, outIdx)
	if b == nil || b.kind != "text" || b.closed || b.textDone || b.itemDone {
		return bad
	}
	if itemID != "" && b.itemID != "" && itemID != b.itemID {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
	}
	var delta string
	if rawD, ok := ev["delta"]; !ok || json.Unmarshal(rawD, &delta) != nil {
		return bad
	}
	if rawLP, ok := ev["logprobs"]; ok && !isNull(rawLP) {
		var lps []json.RawMessage
		if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.output_text.delta.logprobs")}
		}
	}
	if delta == "" {
		return nil
	}
	if t.totalArgs+t.totalText+len(delta) > t.Limits.MaxStreamArgsChars {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream response text exceeds the size bound"}
	}
	if rerr := t.emitTextStart(b, w, flush); rerr != nil {
		return rerr
	}
	b.hash.Write([]byte(delta))
	b.textLen += len(delta)
	t.totalText += len(delta)
	return t.writeEvent(w, flush, "content_block_delta", map[string]any{
		"index": b.anthIdx,
		"delta": map[string]any{"type": "text_delta", "text": delta},
	})
}

func (t *ResponsesToAnthropicSSETranslator) onTextDone(ev map[string]json.RawMessage, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := r2aCheckEventKeys(ev, map[string]bool{"type": true, "sequence_number": true, "output_index": true, "item_id": true, "content_index": true, "text": true, "logprobs": true}, "response.output_text.done"); rerr != nil {
		return rerr
	}
	rawIdx, ok := ev["output_index"]
	if !ok || isNull(rawIdx) {
		return bad
	}
	outIdx, rerr := responseInt(rawIdx)
	if rerr != nil {
		return rerr
	}
	var itemID string
	if rawID, ok := ev["item_id"]; ok && !isNull(rawID) {
		if err := json.Unmarshal(rawID, &itemID); err != nil {
			return bad
		}
	}
	if rawCI, ok := ev["content_index"]; ok && !isNull(rawCI) {
		ci, rerr := responseInt(rawCI)
		if rerr != nil {
			return rerr
		}
		if ci != 0 {
			return bad
		}
	}
	b := t.findBlock(itemID, outIdx)
	if b == nil || b.kind != "text" || b.closed || b.textDone || b.itemDone {
		return bad
	}
	if itemID != "" && b.itemID != "" && itemID != b.itemID {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
	}
	var text string
	if rawT, ok := ev["text"]; !ok || json.Unmarshal(rawT, &text) != nil {
		return bad
	}
	if rawLP, ok := ev["logprobs"]; ok && !isNull(rawLP) {
		var lps []json.RawMessage
		if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.output_text.done.logprobs")}
		}
	}
	sum := sha256.Sum256([]byte(text))
	if b.hash.Sum(nil) == nil || string(b.hash.Sum(nil)) != string(sum[:]) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned an inconsistent terminal payload"}
	}
	if rerr := t.emitTextStart(b, w, flush); rerr != nil {
		return rerr
	}
	b.closed = true
	b.textDone = true
	return t.writeEvent(w, flush, "content_block_stop", map[string]any{"index": b.anthIdx})
}

func (t *ResponsesToAnthropicSSETranslator) onPartDone(ev map[string]json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := r2aCheckEventKeys(ev, map[string]bool{"type": true, "sequence_number": true, "output_index": true, "item_id": true, "content_index": true, "part": true}, "response.content_part.done"); rerr != nil {
		return rerr
	}
	rawIdx, ok := ev["output_index"]
	if !ok || isNull(rawIdx) {
		return bad
	}
	outIdx, rerr := responseInt(rawIdx)
	if rerr != nil {
		return rerr
	}
	var itemID string
	if rawID, ok := ev["item_id"]; ok && !isNull(rawID) {
		if err := json.Unmarshal(rawID, &itemID); err != nil {
			return bad
		}
	}
	b := t.findBlock(itemID, outIdx)
	if b == nil || b.kind != "text" {
		return bad
	}
	if itemID != "" && b.itemID != "" && itemID != b.itemID {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
	}
	if b.partDone || b.itemDone {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if rawCI, ok := ev["content_index"]; ok && !isNull(rawCI) {
		ci, rerr := responseInt(rawCI)
		if rerr != nil {
			return rerr
		}
		if ci != 0 {
			return bad
		}
	}
	part, rerr := r2aEventObject(ev, "part")
	if rerr != nil {
		return rerr
	}
	if rerr := r2aCheckEventKeys(part, map[string]bool{"type": true, "text": true, "annotations": true, "logprobs": true}, "response.content_part.done.part"); rerr != nil {
		return rerr
	}
	var ptype string
	if rawT, ok := part["type"]; !ok || json.Unmarshal(rawT, &ptype) != nil || ptype != "output_text" {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.content_part.done.part.type")}
	}
	if rawAnn, ok := part["annotations"]; ok && !isNull(rawAnn) {
		var anns []json.RawMessage
		if err := json.Unmarshal(rawAnn, &anns); err != nil || len(anns) > 0 {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.content_part.done.part.annotations")}
		}
	}
	if rawLP, ok := part["logprobs"]; ok && !isNull(rawLP) {
		var lps []json.RawMessage
		if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.content_part.done.part.logprobs")}
		}
	}
	rawT, ok := part["text"]
	if !ok || isNull(rawT) {
		return bad
	}
	var text string
	if err := json.Unmarshal(rawT, &text); err != nil {
		return bad
	}
	sum := sha256.Sum256([]byte(text))
	if string(b.hash.Sum(nil)) != string(sum[:]) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned an inconsistent terminal payload"}
	}
	b.partDone = true
	return nil
}

func (t *ResponsesToAnthropicSSETranslator) onArgsDelta(ev map[string]json.RawMessage, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := r2aCheckEventKeys(ev, map[string]bool{"type": true, "sequence_number": true, "output_index": true, "item_id": true, "delta": true}, "response.function_call_arguments.delta"); rerr != nil {
		return rerr
	}
	rawIdx, ok := ev["output_index"]
	if !ok || isNull(rawIdx) {
		return bad
	}
	outIdx, rerr := responseInt(rawIdx)
	if rerr != nil {
		return rerr
	}
	var itemID string
	if rawID, ok := ev["item_id"]; ok && !isNull(rawID) {
		if err := json.Unmarshal(rawID, &itemID); err != nil {
			return bad
		}
	}
	b := t.findBlock(itemID, outIdx)
	if b == nil || b.kind != "tool" || b.closed || b.argsDone || b.itemDone || !b.emitted {
		return bad
	}
	if itemID != "" && b.itemID != "" && itemID != b.itemID {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
	}
	var delta string
	if rawD, ok := ev["delta"]; !ok || json.Unmarshal(rawD, &delta) != nil {
		return bad
	}
	if delta == "" {
		return nil
	}
	if b.argsLen+len(delta) > t.Limits.MaxArgsChars ||
		t.totalArgs+len(delta) > t.Limits.MaxStreamArgsChars {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
	}
	b.args.WriteString(delta)
	b.argsLen += len(delta)
	t.totalArgs += len(delta)
	if b.sentLen < b.argsLen {
		pending := b.args.String()[b.sentLen:]
		b.sentLen = b.argsLen
		return t.writeEvent(w, flush, "content_block_delta", map[string]any{
			"index": b.anthIdx,
			"delta": map[string]any{"type": "input_json_delta", "partial_json": pending},
		})
	}
	return nil
}

func (t *ResponsesToAnthropicSSETranslator) onArgsDone(ev map[string]json.RawMessage, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := r2aCheckEventKeys(ev, map[string]bool{"type": true, "sequence_number": true, "output_index": true, "item_id": true, "arguments": true}, "response.function_call_arguments.done"); rerr != nil {
		return rerr
	}
	rawIdx, ok := ev["output_index"]
	if !ok || isNull(rawIdx) {
		return bad
	}
	outIdx, rerr := responseInt(rawIdx)
	if rerr != nil {
		return rerr
	}
	var itemID string
	if rawID, ok := ev["item_id"]; ok && !isNull(rawID) {
		if err := json.Unmarshal(rawID, &itemID); err != nil {
			return bad
		}
	}
	b := t.findBlock(itemID, outIdx)
	if b == nil || b.kind != "tool" || b.closed || b.argsDone || b.itemDone || !b.emitted {
		return bad
	}
	if itemID != "" && b.itemID != "" && itemID != b.itemID {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
	}
	var s string
	if rawA, ok := ev["arguments"]; !ok || json.Unmarshal(rawA, &s) != nil {
		return bad
	}
	want := b.args.String()
	if strings.TrimSpace(s) == "" {
		s = "{}"
	}
	if strings.TrimSpace(want) == "" {
		want = "{}"
	}
	compactWant, rerr := compactChatArgs("response.function_call_arguments.done", want, t.Limits)
	if rerr != nil {
		return rerr
	}
	compactGot, rerr := compactChatArgs("response.function_call_arguments.done", s, t.Limits)
	if rerr != nil {
		return rerr
	}
	if string(compactWant) != string(compactGot) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned an inconsistent terminal payload"}
	}
	b.args.Reset()
	b.args.Write(compactGot)
	b.argsLen = len(compactGot)
	b.closed = true
	b.argsDone = true
	return t.writeEvent(w, flush, "content_block_stop", map[string]any{"index": b.anthIdx})
}

func (t *ResponsesToAnthropicSSETranslator) onItemDone(ev map[string]json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := r2aCheckEventKeys(ev, map[string]bool{"type": true, "sequence_number": true, "output_index": true, "item": true}, "response.output_item.done"); rerr != nil {
		return rerr
	}
	rawIdx, ok := ev["output_index"]
	if !ok || isNull(rawIdx) {
		return bad
	}
	outIdx, rerr := responseInt(rawIdx)
	if rerr != nil {
		return rerr
	}
	item, rerr := r2aEventObject(ev, "item")
	if rerr != nil {
		return rerr
	}
	var itype string
	if rawT, ok := item["type"]; !ok || json.Unmarshal(rawT, &itype) != nil || itype == "" {
		return bad
	}
	var itemID string
	if rawID, ok := item["id"]; ok && !isNull(rawID) {
		if err := json.Unmarshal(rawID, &itemID); err != nil || itemID == "" {
			return bad
		}
	}
	b := t.findBlock(itemID, outIdx)
	if b == nil {
		return bad
	}
	if b.itemDone {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if itemID != "" && b.itemID != "" && itemID != b.itemID {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
	}
	switch itype {
	case "message":
		if b.kind != "text" {
			return bad
		}
		if rerr := r2aCheckEventKeys(item, map[string]bool{"type": true, "id": true, "status": true, "role": true, "content": true}, "response.output_item.done.item"); rerr != nil {
			return rerr
		}
		var role string
		if rawRole, ok := item["role"]; !ok || json.Unmarshal(rawRole, &role) != nil || role != "assistant" {
			return bad
		}
		var st string
		if rawSt, ok := item["status"]; !ok || json.Unmarshal(rawSt, &st) != nil || (st != "completed" && st != "incomplete") {
			return bad
		}
		if rawID, ok := item["id"]; ok && !isNull(rawID) {
			var mid string
			if err := json.Unmarshal(rawID, &mid); err != nil || mid != b.itemID {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting response item identities"}
			}
		} else if b.itemID != "" {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting response item identities"}
		}
		if !b.textDone {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		rawContent, ok := item["content"]
		if !ok || isNull(rawContent) {
			return bad
		}
		var parts []json.RawMessage
		if err := json.Unmarshal(rawContent, &parts); err != nil || parts == nil {
			return bad
		}
		var sb strings.Builder
		for pi, praw := range parts {
			part, rerr := r2aStrictObject(praw, map[string]bool{
				"type": true, "text": true, "annotations": true, "logprobs": true, "refusal": true,
			}, fmt.Sprintf("response.output_item.done.item.content[%d]", pi))
			if rerr != nil {
				return rerr
			}
			var ptype string
			if err := json.Unmarshal(part["type"], &ptype); err != nil {
				return bad
			}
			switch ptype {
			case "output_text":
				rawT, ok := part["text"]
				if !ok || isNull(rawT) {
					return bad
				}
				var s string
				if err := json.Unmarshal(rawT, &s); err != nil {
					return bad
				}
				if rawAnn, ok := part["annotations"]; ok && !isNull(rawAnn) {
					var anns []json.RawMessage
					if err := json.Unmarshal(rawAnn, &anns); err != nil || len(anns) > 0 {
						return &RouterError{Status: 502, Code: CodeUpstreamBad,
							Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.output_item.done.item.annotations")}
					}
				}
				if rawLP, ok := part["logprobs"]; ok && !isNull(rawLP) {
					var lps []json.RawMessage
					if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
						return &RouterError{Status: 502, Code: CodeUpstreamBad,
							Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.output_item.done.item.logprobs")}
					}
				}
				sb.WriteString(s)
			case "refusal":
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.output_item.done.item.refusal")}
			default:
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.output_item.done.item.type")}
			}
		}
		sum := sha256.Sum256([]byte(sb.String()))
		if string(b.hash.Sum(nil)) != string(sum[:]) {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned an inconsistent terminal payload"}
		}
		b.itemDone = true
	case "function_call":
		if b.kind != "tool" {
			return bad
		}
		if rerr := r2aCheckEventKeys(item, map[string]bool{
			"type": true, "id": true, "call_id": true, "name": true,
			"arguments": true, "status": true, "namespace": true,
			"caller": true, "async": true,
		}, "response.output_item.done.item"); rerr != nil {
			return rerr
		}
		for _, k := range []string{"namespace", "caller"} {
			if rawV, ok := item[k]; ok && !isNull(rawV) {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.output_item.done.item."+k)}
			}
		}
		if rawA, ok := item["async"]; ok && !isNull(rawA) {
			var bAsync bool
			if err := json.Unmarshal(rawA, &bAsync); err != nil {
				return bad
			}
			if bAsync {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.output_item.done.item.async")}
			}
		}
		var st string
		if rawSt, ok := item["status"]; !ok || json.Unmarshal(rawSt, &st) != nil || (st != "completed" && st != "incomplete") {
			return bad
		}
		if rawID, ok := item["id"]; ok && !isNull(rawID) {
			var iid string
			if err := json.Unmarshal(rawID, &iid); err != nil || iid != b.itemID {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
		} else if b.itemID != "" {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting tool call identities"}
		}
		var callID, name string
		if rawC, ok := item["call_id"]; !ok || json.Unmarshal(rawC, &callID) != nil || callID != b.callID {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting tool call identities"}
		}
		if rawN, ok := item["name"]; !ok || json.Unmarshal(rawN, &name) != nil || name != b.name {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting tool call identities"}
		}
		var s string
		if rawA, ok := item["arguments"]; ok && !isNull(rawA) {
			if err := json.Unmarshal(rawA, &s); err != nil {
				return bad
			}
		}
		if strings.TrimSpace(s) == "" {
			s = "{}"
		}
		compactGot, rerr := compactChatArgs("response.output_item.done.item.arguments", s, t.Limits)
		if rerr != nil {
			return rerr
		}
		if !b.closed {
			// Args were never closed at arguments.done: an unfinished
			// block never validates, even if the repeated payload
			// happens to match the fragments seen so far.
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream tool call is not valid JSON"}
		}
		if b.args.String() != string(compactGot) {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned an inconsistent terminal payload"}
		}
		b.itemDone = true
	default:
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.output_item.done.item.type")}
	}
	return nil
}

func (t *ResponsesToAnthropicSSETranslator) onTerminal(ev map[string]json.RawMessage, incomplete bool, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := r2aCheckEventKeys(ev, map[string]bool{"type": true, "sequence_number": true, "response": true}, "response.completed"); rerr != nil {
		// Both completed and incomplete share the envelope shape; the
		// feature name stays canonical for diagnostics.
		return rerr
	}
	resp, rerr := r2aEventObject(ev, "response")
	if rerr != nil {
		return rerr
	}
	// Full envelope validation with the canonical source validator: unknown
	// terminal semantics (background, service tools, future features) fail
	// instead of being silently dropped.
	if rerr := t.validateStreamResponse(resp); rerr != nil {
		return rerr
	}
	var status string
	if rawS, ok := resp["status"]; !ok || json.Unmarshal(rawS, &status) != nil {
		return bad
	}
	stop := ""
	if incomplete {
		if status != "incomplete" {
			return bad
		}
		rawDet, ok := resp["incomplete_details"]
		if !ok || isNull(rawDet) {
			return bad
		}
		det, rerr := r2aStrictObject(rawDet, map[string]bool{"reason": true}, "response.incomplete_details")
		if rerr != nil {
			return rerr
		}
		rawReason, ok := det["reason"]
		if !ok || isNull(rawReason) {
			return bad
		}
		var reason string
		if err := json.Unmarshal(rawReason, &reason); err != nil {
			return bad
		}
		if reason != "max_output_tokens" {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream stop reason %q has no Anthropic representation", reason)}
		}
		stop = "max_tokens"
	} else {
		if status != "completed" {
			return bad
		}
	}
	if rawErr, ok := resp["error"]; ok && !isNull(rawErr) {
		var errObj map[string]json.RawMessage
		if err := json.Unmarshal(rawErr, &errObj); err != nil {
			return bad
		}
		if len(errObj) > 0 {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream response reported an error"}
		}
	}
	rawOut, ok := resp["output"]
	if !ok || isNull(rawOut) {
		return bad
	}
	var items []json.RawMessage
	if err := json.Unmarshal(rawOut, &items); err != nil || items == nil {
		return bad
	}
	if rerr := t.checkTerminalOutput(items); rerr != nil {
		return rerr
	}
	rawUsage, ok := resp["usage"]
	if !ok || isNull(rawUsage) {
		// Prompt accounting never arrived: emitting zeros would silently
		// underreport. Fail instead of a success marker.
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	inTokens, outTokens, cacheRead, cacheWrite, rerr := r2aParseUsage(rawUsage)
	if rerr != nil {
		return rerr
	}
	if stop == "" {
		hasTool := false
		for _, b := range t.blocks {
			if b.kind == "tool" {
				hasTool = true
				break
			}
		}
		if hasTool {
			stop = "tool_use"
		} else {
			stop = "end_turn"
		}
	}
	if rerr := t.ensureStarted(w, flush); rerr != nil {
		return rerr
	}
	if rerr := t.writeEvent(w, flush, "message_delta", map[string]any{
		"delta": map[string]any{"stop_reason": stop, "stop_sequence": nil},
		"usage": map[string]any{
			"input_tokens": inTokens, "output_tokens": outTokens,
			"cache_creation_input_tokens": cacheWrite, "cache_read_input_tokens": cacheRead,
		},
	}); rerr != nil {
		return rerr
	}
	if rerr := t.writeEvent(w, flush, "message_stop", map[string]any{}); rerr != nil {
		return rerr
	}
	t.done = true
	return nil
}

// checkTerminalOutput validates the repeated full payload in the terminal
// event against the streamed blocks: same blocks in the same output order
// (sorted by output_index), text matching by hash (never retained), tool
// arguments matching compactly. Item identities, roles, statuses and
// content indexes are matched across added/done/terminal; populated
// annotations/logprobs, reasoning/media/private fields and namespaced,
// caller or async tool semantics fail. The terminal payload must not
// introduce new blocks or drop streamed ones.
func (t *ResponsesToAnthropicSSETranslator) checkTerminalOutput(items []json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	type termBlock struct {
		kind   string
		text   string
		itemID string
		callID string
		name   string
		args   string
		closed bool
	}
	var terms []termBlock
	for oi, raw := range items {
		var probe struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal(raw, &probe); err != nil || probe.Type == "" {
			return bad
		}
		switch probe.Type {
		case "message":
			msg, rerr := r2aStrictObject(raw, map[string]bool{
				"id": true, "type": true, "role": true, "content": true, "status": true,
			}, fmt.Sprintf("response.completed.output[%d]", oi))
			if rerr != nil {
				return rerr
			}
			var mid string
			if rawID, ok := msg["id"]; !ok || isNull(rawID) || json.Unmarshal(rawID, &mid) != nil || strings.TrimSpace(mid) == "" {
				return bad
			}
			var role string
			if rawRole, ok := msg["role"]; !ok || json.Unmarshal(rawRole, &role) != nil || role != "assistant" {
				return bad
			}
			var st string
			if rawSt, ok := msg["status"]; !ok || json.Unmarshal(rawSt, &st) != nil || (st != "completed" && st != "incomplete") {
				return bad
			}
			rawContent, ok := msg["content"]
			if !ok || isNull(rawContent) {
				return bad
			}
			var parts []json.RawMessage
			if err := json.Unmarshal(rawContent, &parts); err != nil || parts == nil {
				return bad
			}
			var sb strings.Builder
			for pi, praw := range parts {
				part, rerr := r2aStrictObject(praw, map[string]bool{
					"type": true, "text": true, "annotations": true, "logprobs": true, "refusal": true,
				}, fmt.Sprintf("response.completed.output[%d].content[%d]", oi, pi))
				if rerr != nil {
					return rerr
				}
				var ptype string
				if err := json.Unmarshal(part["type"], &ptype); err != nil {
					return bad
				}
				switch ptype {
				case "output_text":
					rawT, ok := part["text"]
					if !ok || isNull(rawT) {
						return bad
					}
					var s string
					if err := json.Unmarshal(rawT, &s); err != nil {
						return bad
					}
					if rawAnn, ok := part["annotations"]; ok && !isNull(rawAnn) {
						var anns []json.RawMessage
						if err := json.Unmarshal(rawAnn, &anns); err != nil || len(anns) > 0 {
							return &RouterError{Status: 502, Code: CodeUpstreamBad,
								Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.completed.annotations")}
						}
					}
					if rawLP, ok := part["logprobs"]; ok && !isNull(rawLP) {
						var lps []json.RawMessage
						if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
							return &RouterError{Status: 502, Code: CodeUpstreamBad,
								Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.completed.logprobs")}
						}
					}
					sb.WriteString(s)
				case "refusal":
					return &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.completed.refusal")}
				default:
					return &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.completed.type")}
				}
			}
			if sb.Len() == 0 && len(parts) == 0 {
				return bad
			}
			terms = append(terms, termBlock{kind: "text", text: sb.String(), itemID: mid, closed: true})
		case "function_call":
			fc, rerr := r2aStrictObject(raw, map[string]bool{
				"type": true, "id": true, "call_id": true, "name": true,
				"arguments": true, "status": true, "namespace": true, "caller": true, "async": true,
			}, fmt.Sprintf("response.completed.output[%d]", oi))
			if rerr != nil {
				return rerr
			}
			for _, k := range []string{"namespace", "caller"} {
				if rawV, ok := fc[k]; ok && !isNull(rawV) {
					return &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.completed."+k)}
				}
			}
			if rawA, ok := fc["async"]; ok && !isNull(rawA) {
				var bAsync bool
				if err := json.Unmarshal(rawA, &bAsync); err != nil {
					return bad
				}
				if bAsync {
					return &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.completed.async")}
				}
			}
			var iid string
			if rawI, ok := fc["id"]; !ok || isNull(rawI) || json.Unmarshal(rawI, &iid) != nil || strings.TrimSpace(iid) == "" {
				return bad
			}
			var st string
			if rawSt, ok := fc["status"]; !ok || json.Unmarshal(rawSt, &st) != nil || (st != "completed" && st != "incomplete") {
				return bad
			}
			var callID, name string
			if rawC, ok := fc["call_id"]; !ok || json.Unmarshal(rawC, &callID) != nil || callID == "" {
				return bad
			}
			if rawN, ok := fc["name"]; !ok || json.Unmarshal(rawN, &name) != nil || name == "" {
				return bad
			}
			var s string
			if rawA, ok := fc["arguments"]; ok && !isNull(rawA) {
				if err := json.Unmarshal(rawA, &s); err != nil {
					return bad
				}
			}
			if strings.TrimSpace(s) == "" {
				s = "{}"
			}
			terms = append(terms, termBlock{kind: "tool", itemID: iid, callID: callID, name: name, args: s, closed: true})
		default:
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.completed.type")}
		}
	}
	// Streamed blocks sorted by output_index define the canonical order;
	// every block must have completed its full lifecycle (emitted, closed,
	// item done) before the terminal.
	sorted := append([]*r2aStreamBlock(nil), t.blocks...)
	for i := 1; i < len(sorted); i++ {
		for j := i; j > 0 && sorted[j].outIdx < sorted[j-1].outIdx; j-- {
			sorted[j], sorted[j-1] = sorted[j-1], sorted[j]
		}
	}
	var streamed []termBlock
	for _, b := range sorted {
		if !b.emitted {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream ended with an unfinished block"}
		}
		if !b.closed || !b.itemDone {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream ended with an unfinished block"}
		}
		switch b.kind {
		case "text":
			streamed = append(streamed, termBlock{kind: "text", text: string(b.hash.Sum(nil)), itemID: b.itemID, closed: true})
		case "tool":
			streamed = append(streamed, termBlock{kind: "tool", itemID: b.itemID, callID: b.callID, name: b.name, args: b.args.String(), closed: true})
		}
	}
	if len(terms) != len(streamed) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned an inconsistent terminal payload"}
	}
	for i := range terms {
		if terms[i].kind != streamed[i].kind {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned an inconsistent terminal payload"}
		}
		if terms[i].itemID != streamed[i].itemID {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting response item identities"}
		}
		if terms[i].kind == "text" {
			sum := sha256.Sum256([]byte(terms[i].text))
			if string(sum[:]) != streamed[i].text {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned an inconsistent terminal payload"}
			}
			continue
		}
		if terms[i].callID != streamed[i].callID || terms[i].name != streamed[i].name {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting tool call identities"}
		}
		compactTerm, rerr := compactChatArgs("response.completed.arguments", terms[i].args, t.Limits)
		if rerr != nil {
			return rerr
		}
		if string(compactTerm) != streamed[i].args {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned an inconsistent terminal payload"}
		}
	}
	return nil
}
