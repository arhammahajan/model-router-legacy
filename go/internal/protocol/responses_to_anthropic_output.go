// Responses -> Anthropic ordered output decoding.
package protocol

import (
	"encoding/json"
	"fmt"
	"strings"
)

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
