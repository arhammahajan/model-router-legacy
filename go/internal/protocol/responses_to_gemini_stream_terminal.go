// Responses -> Gemini stream terminal validation: the single
// response.completed/incomplete event must agree with every streamed
// block (sequence, id/call_id/index/kind, role, status, hash,
// annotations/logprobs, unknown semantics) and carries the authoritative
// usage last. See responses_to_gemini_stream*.go for the state machine.

package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// onTerminal validates one response.completed/incomplete event and renders
// the single terminal Gemini object: the complete functionCall parts in
// output order, the mapped finishReason, and the authoritative
// usageMetadata. It returns ("", terminal, nil) on success; the caller
// frames the terminal downstream.
func (s *r2gStream) onTerminal(body map[string]json.RawMessage, kind string) (string, map[string]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	fail := func() (string, map[string]any, *RouterError) { return "", nil, bad }
	if rerr := s.requireCreated(); rerr != nil {
		return "", nil, rerr
	}
	if _, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "response": true,
	}, "response."+kind); rerr != nil {
		return "", nil, rerr
	}
	if rerr := s.checkSequence(body); rerr != nil {
		return "", nil, rerr
	}
	rawResp, ok := body["response"]
	if !ok || isNull(rawResp) {
		return fail()
	}
	obj, rerr := r2gValidateResponseEnvelope(rawResp)
	if rerr != nil {
		return "", nil, rerr
	}
	if rawID, ok := obj["id"]; !ok || isNull(rawID) {
		return fail()
	} else {
		var id string
		if err := json.Unmarshal(rawID, &id); err != nil || id != s.responseID {
			return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream changed its response identity"}
		}
	}
	rawStatus, ok := obj["status"]
	if !ok || isNull(rawStatus) {
		return fail()
	}
	var status string
	if err := json.Unmarshal(rawStatus, &status); err != nil || status != kind {
		return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent contradictory terminal state"}
	}
	if rawErr, ok := obj["error"]; ok && !isNull(rawErr) {
		var errObj map[string]json.RawMessage
		if err := json.Unmarshal(rawErr, &errObj); err != nil {
			return fail()
		}
		if len(errObj) > 0 {
			return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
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
			return "", nil, rerr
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
			return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream stop reason %q has no Gemini representation", reason)}
		}
	default:
		return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Gemini representation", status)}
	}
	// Every opened block must be fully closed before the terminal: an
	// unfinished block contradicts the stream.
	for _, b := range s.blocks {
		switch b.kind {
		case "text":
			if !b.textDoneSeen || !b.partDone || !b.itemDone {
				return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream ended with unfinished content"}
			}
		case "tool":
			if !b.argsDoneSeen || !b.itemDone {
				return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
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
		return "", nil, rerr
	}
	rawUsage, ok := obj["usage"]
	if !ok || isNull(rawUsage) {
		return fail()
	}
	usage, rerr := r2gParseUsage(rawUsage)
	if rerr != nil {
		return "", nil, rerr
	}
	if s.malformed {
		finish = "MALFORMED_FUNCTION_CALL"
	}
	s.finish = finish
	s.usage = usage
	s.hasUsage = true
	s.sawTerminal = true
	terminal := s.frame(parts, true, finish, usage)
	s.done = true
	return "", terminal, nil
}

// terminalParts validates the terminal output against the streamed blocks
// and renders the Gemini parts: each message item's text must equal its
// done payload, each function_call item must agree in call_id/name with
// the done arguments, in output order with no extras. Malformed calls
// (recorded at args.done) are omitted; the caller maps them to
// MALFORMED_FUNCTION_CALL.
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
			var role string
			if rawRole, ok := msg["role"]; !ok || json.Unmarshal(rawRole, &role) != nil || role != "assistant" {
				return nil, bad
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
			if sb.String() != b.textDone {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream sent contradictory terminal output"}
			}
			if sb.Len() > 0 {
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
			var callID, name string
			if rawC, ok := fc["call_id"]; !ok || json.Unmarshal(rawC, &callID) != nil || callID != b.callID {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream sent contradictory terminal output"}
			}
			if rawN, ok := fc["name"]; !ok || json.Unmarshal(rawN, &name) != nil || name != b.name {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream sent contradictory terminal output"}
			}
			args := "{}"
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
				args = itemCompact.String()
			}
			if args != b.argsDone {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream sent contradictory terminal output"}
			}
			call := map[string]any{"name": b.name, "args": json.RawMessage(args)}
			if b.callID != "" {
				call["id"] = b.callID
			}
			parts = append(parts, map[string]any{"functionCall": call})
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
