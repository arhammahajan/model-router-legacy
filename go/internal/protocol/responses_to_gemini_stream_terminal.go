// Responses -> Gemini stream terminal validation: the single
// response.completed/incomplete event must agree with every streamed
// block (sequence, id/call_id/index/kind, role, status, hash,
// annotations/logprobs, unknown semantics) and carries the authoritative
// usage last. See responses_to_gemini_stream*.go for the state machine.

package protocol

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"strings"
)

// onTerminal validates one response.completed/incomplete event and renders
// the single terminal Gemini object: only previously unemitted parts (in
// output order), the mapped finishReason, and the authoritative
// usageMetadata. Text already flushed via deltas and tools already
// emitted at output_item.done are validated but never repeated.
// It returns (nil, terminal, nil) on success; the caller frames the
// terminal downstream.
func (s *r2gStream) onTerminal(body map[string]json.RawMessage, kind string) ([]any, map[string]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	fail := func() ([]any, map[string]any, *RouterError) { return nil, nil, bad }
	if rerr := s.requireCreated(); rerr != nil {
		return nil, nil, rerr
	}
	if _, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "response": true,
	}, "response."+kind); rerr != nil {
		return nil, nil, rerr
	}
	if rerr := s.checkSequence(body); rerr != nil {
		return nil, nil, rerr
	}
	rawResp, ok := body["response"]
	if !ok || isNull(rawResp) {
		return fail()
	}
	obj, rerr := r2gValidateResponseEnvelope(rawResp)
	if rerr != nil {
		return nil, nil, rerr
	}
	if rawID, ok := obj["id"]; !ok || isNull(rawID) {
		return fail()
	} else {
		var id string
		if err := json.Unmarshal(rawID, &id); err != nil || id != s.responseID {
			return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream changed its response identity"}
		}
	}
	rawStatus, ok := obj["status"]
	if !ok || isNull(rawStatus) {
		return fail()
	}
	var status string
	if err := json.Unmarshal(rawStatus, &status); err != nil || status != kind {
		return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent contradictory terminal state"}
	}
	if rawErr, ok := obj["error"]; ok && !isNull(rawErr) {
		var errObj map[string]json.RawMessage
		if err := json.Unmarshal(rawErr, &errObj); err != nil {
			return fail()
		}
		if len(errObj) > 0 {
			return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream reported an error"}
		}
	}
	finish := ""
	switch status {
	case "completed":
		finish = "STOP"
	case "incomplete":
		rawDet, ok := obj["incomplete_details"]
		if !ok || isNull(rawDet) {
			return fail()
		}
		det, rerr := c2gemStrictObject(rawDet, map[string]bool{"reason": true}, "response.incomplete_details")
		if rerr != nil {
			return nil, nil, rerr
		}
		rawReason, ok := det["reason"]
		if !ok || isNull(rawReason) {
			return fail()
		}
		var reason string
		if err := json.Unmarshal(rawReason, &reason); err != nil {
			return fail()
		}
		switch reason {
		case "max_output_tokens":
			finish = "MAX_TOKENS"
		case "content_filter":
			finish = "SAFETY"
		default:
			return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream stop reason %q has no Gemini representation", reason)}
		}
	default:
		return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Gemini representation", status)}
	}
	// Every opened block must be fully closed before the terminal: an
	// unfinished block contradicts the stream.
	for _, b := range s.blocks {
		switch b.kind {
		case "text":
			if !b.textDoneSeen || !b.partDone || !b.itemDone {
				return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream ended with unfinished content"}
			}
		case "tool":
			if !b.argsDoneSeen || !b.itemDone {
				return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream ended with unfinished content"}
			}
		}
	}
	rawOut, ok := obj["output"]
	if !ok || isNull(rawOut) {
		return fail()
	}
	var items []json.RawMessage
	if err := json.Unmarshal(rawOut, &items); err != nil || items == nil {
		return fail()
	}
	parts, rerr := s.terminalParts(items)
	if rerr != nil {
		return nil, nil, rerr
	}
	rawUsage, ok := obj["usage"]
	if !ok || isNull(rawUsage) {
		return fail()
	}
	usage, rerr := r2gParseUsage(rawUsage)
	if rerr != nil {
		return nil, nil, rerr
	}
	if s.malformed {
		finish = "MALFORMED_FUNCTION_CALL"
	}
	terminal := s.frame(parts, true, finish, usage)
	s.done = true
	return nil, terminal, nil
}

// terminalParts validates the terminal output against the streamed blocks
// and renders only previously unemitted Gemini parts, in output order.
// Each message item must match added/done/terminal in item id, role,
// status, kind and output index; each function_call item must match in
// item id, call_id, name, status, kind and output index, with canonical
// item semantics (namespace/caller/async, annotations/logprobs, unknown
// members fail). Text already flushed via deltas and tools already
// emitted at output_item.done are validated but omitted here, so text
// never repeats. Malformed calls (recorded at args.done) are omitted;
// the caller maps them to MALFORMED_FUNCTION_CALL.
func (s *r2gStream) terminalParts(items []json.RawMessage) ([]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what)}
	}
	// Expected order: blocks sorted by output_index.
	indices := make([]int, 0, len(s.blocks))
	for idx := range s.blocks {
		indices = append(indices, idx)
	}
	for i := 1; i < len(indices); i++ {
		for j := i; j > 0 && indices[j] < indices[j-1]; j-- {
			indices[j], indices[j-1] = indices[j-1], indices[j]
		}
	}
	parts := []any{}
	pos := 0
	for oi, raw := range items {
		var probe struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal(raw, &probe); err != nil || probe.Type == "" {
			return nil, bad
		}
		if pos >= len(indices) {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream sent contradictory terminal output"}
		}
		b := s.blocks[indices[pos]]
		switch probe.Type {
		case "message":
			if b.kind != "text" {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream sent contradictory terminal output"}
			}
			msg, rerr := c2gemStrictObject(raw, map[string]bool{
				"id": true, "type": true, "role": true, "content": true, "status": true,
			}, fmt.Sprintf("response.output[%d]", oi))
			if rerr != nil {
				return nil, rerr
			}
			// Item identity and status must agree with added/done.
			if b.itemID != "" {
				rawID, ok := msg["id"]
				if !ok || isNull(rawID) {
					return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: "Upstream stream sent contradictory terminal output"}
				}
				var mid string
				if err := json.Unmarshal(rawID, &mid); err != nil || mid != b.itemID {
					return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: "Upstream stream sent contradictory terminal output"}
				}
			}
			var role string
			if rawRole, ok := msg["role"]; !ok || json.Unmarshal(rawRole, &role) != nil || role != "assistant" {
				return nil, bad
			}
			var st string
			if rawSt, ok := msg["status"]; !ok || isNull(rawSt) {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream sent contradictory terminal output"}
			} else if err := json.Unmarshal(rawSt, &st); err != nil || (st != "completed" && st != "incomplete") {
				return nil, bad
			} else if b.doneStatus != "" && st != b.doneStatus {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream sent contradictory terminal output"}
			}
			rawContent, ok := msg["content"]
			if !ok || isNull(rawContent) {
				return nil, bad
			}
			var cparts []json.RawMessage
			if err := json.Unmarshal(rawContent, &cparts); err != nil || cparts == nil {
				return nil, bad
			}
			var sb strings.Builder
			for pi, praw := range cparts {
				part, rerr := c2gemStrictObject(praw, map[string]bool{
					"type": true, "text": true, "annotations": true, "logprobs": true, "refusal": true,
				}, fmt.Sprintf("response.output[%d].content[%d]", oi, pi))
				if rerr != nil {
					return nil, rerr
				}
				var ptype string
				if err := json.Unmarshal(part["type"], &ptype); err != nil {
					return nil, bad
				}
				if ptype != "output_text" {
					return nil, unrepresentable(fmt.Sprintf("response.output[%d].content[%d].type", oi, pi))
				}
				rawT, ok := part["text"]
				if !ok || isNull(rawT) {
					return nil, bad
				}
				var t string
				if err := json.Unmarshal(rawT, &t); err != nil {
					return nil, bad
				}
				if rawAnn, ok := part["annotations"]; ok && !isNull(rawAnn) {
					var anns []json.RawMessage
					if err := json.Unmarshal(rawAnn, &anns); err != nil || len(anns) > 0 {
						return nil, unrepresentable(fmt.Sprintf("response.output[%d].content[%d].annotations", oi, pi))
					}
				}
				if rawLP, ok := part["logprobs"]; ok && !isNull(rawLP) {
					var lps []json.RawMessage
					if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
						return nil, unrepresentable(fmt.Sprintf("response.output[%d].content[%d].logprobs", oi, pi))
					}
				}
				sb.WriteString(t)
			}
			// Terminal text must equal streamed deltas (hash+length, no retention).
			h := sha256.New()
			h.Write([]byte(sb.String()))
			if len(sb.String()) != b.length || string(h.Sum(nil)) != string(b.hash.Sum(nil)) {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream sent contradictory terminal output"}
			}
			if !b.emitted && sb.Len() > 0 {
				parts = append(parts, map[string]any{"text": sb.String()})
			}
			pos++
		case "function_call":
			if b.kind != "tool" {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream sent contradictory terminal output"}
			}
			fc, rerr := c2gemStrictObject(raw, map[string]bool{
				"type": true, "id": true, "call_id": true, "name": true,
				"arguments": true, "status": true, "namespace": true,
				"caller": true, "async": true,
			}, fmt.Sprintf("response.output[%d]", oi))
			if rerr != nil {
				return nil, rerr
			}
			// Canonical item semantics, same as JSON path and done events.
			for _, k := range []string{"namespace", "caller"} {
				if rawV, ok := fc[k]; ok && !isNull(rawV) {
					return nil, unrepresentable(fmt.Sprintf("response.output[%d].%s", oi, k))
				}
			}
			if rawA, ok := fc["async"]; ok && !isNull(rawA) {
				var bAsync bool
				if err := json.Unmarshal(rawA, &bAsync); err != nil {
					return nil, bad
				}
				if bAsync {
					return nil, unrepresentable(fmt.Sprintf("response.output[%d].async", oi))
				}
			}
			if b.itemID != "" {
				rawID, ok := fc["id"]
				if !ok || isNull(rawID) {
					return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: "Upstream stream sent contradictory terminal output"}
				}
				var iid string
				if err := json.Unmarshal(rawID, &iid); err != nil || iid != b.itemID {
					return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: "Upstream stream sent contradictory terminal output"}
				}
			}
			var st string
			if rawSt, ok := fc["status"]; !ok || isNull(rawSt) {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream sent contradictory terminal output"}
			} else if err := json.Unmarshal(rawSt, &st); err != nil || (st != "completed" && st != "incomplete") {
				return nil, bad
			} else if b.doneStatus != "" && st != b.doneStatus {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream sent contradictory terminal output"}
			}
			var callID, name string
			if rawC, ok := fc["call_id"]; !ok || json.Unmarshal(rawC, &callID) != nil || callID != b.callID {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream sent contradictory terminal output"}
			}
			if rawN, ok := fc["name"]; !ok || json.Unmarshal(rawN, &name) != nil || name != b.name {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream sent contradictory terminal output"}
			}
			if b.malformed {
				// Malformed model args omit the part; finish maps above.
				pos++
				continue
			}
			var termCompact []byte
			if rawA, ok := fc["arguments"]; ok && !isNull(rawA) {
				var as string
				if err := json.Unmarshal(rawA, &as); err != nil {
					return nil, bad
				}
				if strings.TrimSpace(as) == "" {
					as = "{}"
				}
				var itemCompact bytes.Buffer
				if err := json.Compact(&itemCompact, []byte(as)); err != nil {
					return nil, bad
				}
				termCompact = itemCompact.Bytes()
				h := sha256.New()
				h.Write(termCompact)
				if len(termCompact) != b.argsDoneLen || string(h.Sum(nil)) != string(b.argsDoneHash) {
					return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: "Upstream stream sent contradictory terminal output"}
				}
			} else if b.argsDoneSeen {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream sent contradictory terminal output"}
			}
			if !b.emitted {
				args := "{}"
				if termCompact != nil {
					args = string(termCompact)
				}
				call := map[string]any{"name": b.name, "args": json.RawMessage(args)}
				if b.callID != "" {
					call["id"] = b.callID
				}
				parts = append(parts, map[string]any{"functionCall": call})
			}
			pos++
		default:
			return nil, unrepresentable(fmt.Sprintf("response.output[%d].type", oi))
		}
	}
	if pos != len(indices) {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent contradictory terminal output"}
	}
	if parts == nil {
		parts = []any{}
	}
	return parts, nil
}
