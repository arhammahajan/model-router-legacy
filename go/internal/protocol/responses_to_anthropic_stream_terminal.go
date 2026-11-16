// Responses -> Anthropic SSE terminal validation.
package protocol

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"strings"
)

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
