// Responses -> Gemini stream per-event handlers and terminal validation.
// See responses_to_gemini_stream.go for the shared state machine.
package protocol

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"strings"
)

// onTextDelta validates one response.output_text.delta and returns the
// delta text for immediate downstream emission.
func (s *r2gStream) onTextDelta(body map[string]json.RawMessage) (string, map[string]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what)}
	}
	if rerr := s.requireCreated(); rerr != nil {
		return "", nil, rerr
	}
	if _, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true,
		"item_id": true, "content_index": true, "delta": true, "logprobs": true,
	}, "response.output_text.delta"); rerr != nil {
		return "", nil, rerr
	}
	if rerr := s.checkSequence(body); rerr != nil {
		return "", nil, rerr
	}
	outIdx, rerr := s.outputIndex(body)
	if rerr != nil {
		return "", nil, rerr
	}
	var itemID string
	if rawID, ok := body["item_id"]; ok && !isNull(rawID) {
		if err := json.Unmarshal(rawID, &itemID); err != nil {
			return "", nil, bad
		}
	}
	if rawCI, ok := body["content_index"]; ok && !isNull(rawCI) {
		ci, rerr := streamIndex(rawCI)
		if rerr != nil || ci != 0 {
			return "", nil, bad
		}
	}
	b := s.findBlock(itemID, outIdx)
	if b == nil || b.kind != "text" {
		return "", nil, bad
	}
	if b.textDoneSeen || b.itemDone {
		return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream sent content after completion"}
	}
	if rawLP, ok := body["logprobs"]; ok && !isNull(rawLP) {
		var lps []json.RawMessage
		if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
			return "", nil, unrepresentable("response.output_text.delta.logprobs")
		}
	}
	rawDelta, ok := body["delta"]
	if !ok || isNull(rawDelta) {
		return "", nil, bad
	}
	var delta string
	if err := json.Unmarshal(rawDelta, &delta); err != nil {
		return "", nil, bad
	}
	if delta == "" {
		return "", nil, nil
	}
	if b.length+len(delta) > s.lim.MaxStreamArgsChars ||
		s.totalArgs+len(delta) > s.lim.MaxStreamArgsChars {
		return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream response text exceeds the size bound"}
	}
	b.hash.Write([]byte(delta))
	b.length += len(delta)
	s.totalArgs += len(delta)
	return delta, nil, nil
}

func (s *r2gStream) onArgsDelta(body map[string]json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := s.requireCreated(); rerr != nil {
		return rerr
	}
	if _, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true,
		"item_id": true, "delta": true,
	}, "response.function_call_arguments.delta"); rerr != nil {
		return rerr
	}
	if rerr := s.checkSequence(body); rerr != nil {
		return rerr
	}
	outIdx, rerr := s.outputIndex(body)
	if rerr != nil {
		return rerr
	}
	var itemID string
	if rawID, ok := body["item_id"]; ok && !isNull(rawID) {
		if err := json.Unmarshal(rawID, &itemID); err != nil {
			return bad
		}
	}
	b := s.findBlock(itemID, outIdx)
	if b == nil || b.kind != "tool" {
		return bad
	}
	if b.argsDoneSeen || b.itemDone {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream sent content after completion"}
	}
	rawDelta, ok := body["delta"]
	if !ok || isNull(rawDelta) {
		return bad
	}
	var delta string
	if err := json.Unmarshal(rawDelta, &delta); err != nil {
		return bad
	}
	if delta == "" {
		return nil
	}
	if b.length+len(delta) > s.lim.MaxArgsChars ||
		s.totalArgs+len(delta) > s.lim.MaxStreamArgsChars {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
	}
	b.args.WriteString(delta)
	b.length += len(delta)
	s.totalArgs += len(delta)
	b.hash.Write([]byte(delta))
	return nil
}

func (s *r2gStream) onTextDone(body map[string]json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what)}
	}
	if rerr := s.requireCreated(); rerr != nil {
		return rerr
	}
	if _, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true,
		"item_id": true, "content_index": true, "text": true, "logprobs": true,
	}, "response.output_text.done"); rerr != nil {
		return rerr
	}
	if rerr := s.checkSequence(body); rerr != nil {
		return rerr
	}
	outIdx, rerr := s.outputIndex(body)
	if rerr != nil {
		return rerr
	}
	var itemID string
	if rawID, ok := body["item_id"]; ok && !isNull(rawID) {
		if err := json.Unmarshal(rawID, &itemID); err != nil {
			return bad
		}
	}
	if rawCI, ok := body["content_index"]; ok && !isNull(rawCI) {
		ci, rerr := streamIndex(rawCI)
		if rerr != nil || ci != 0 {
			return bad
		}
	}
	b := s.findBlock(itemID, outIdx)
	if b == nil || b.kind != "text" {
		return bad
	}
	if b.textDoneSeen {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream sent a duplicate done marker"}
	}
	if rawLP, ok := body["logprobs"]; ok && !isNull(rawLP) {
		var lps []json.RawMessage
		if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
			return unrepresentable("response.output_text.done.logprobs")
		}
	}
	rawText, ok := body["text"]
	if !ok || isNull(rawText) {
		return bad
	}
	var text string
	if err := json.Unmarshal(rawText, &text); err != nil {
		return bad
	}
	h := sha256.New()
	h.Write([]byte(text))
	if h.Sum(nil) != nil && string(h.Sum(nil)) != string(b.hash.Sum(nil)) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent contradictory text"}
	}
	b.textDone = text
	b.textDoneSeen = true
	return nil
}

func (s *r2gStream) onArgsDone(body map[string]json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := s.requireCreated(); rerr != nil {
		return rerr
	}
	if _, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true,
		"item_id": true, "arguments": true,
	}, "response.function_call_arguments.done"); rerr != nil {
		return rerr
	}
	if rerr := s.checkSequence(body); rerr != nil {
		return rerr
	}
	outIdx, rerr := s.outputIndex(body)
	if rerr != nil {
		return rerr
	}
	var itemID string
	if rawID, ok := body["item_id"]; ok && !isNull(rawID) {
		if err := json.Unmarshal(rawID, &itemID); err != nil {
			return bad
		}
	}
	b := s.findBlock(itemID, outIdx)
	if b == nil || b.kind != "tool" {
		return bad
	}
	if b.argsDoneSeen {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream sent a duplicate done marker"}
	}
	rawArgs, ok := body["arguments"]
	if !ok || isNull(rawArgs) {
		return bad
	}
	var argsStr string
	if err := json.Unmarshal(rawArgs, &argsStr); err != nil {
		return bad
	}
	if strings.TrimSpace(argsStr) == "" {
		argsStr = "{}"
	}
	if len(argsStr) > s.lim.MaxArgsChars {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
	}
	if b.length > 0 {
		// Deltas must reassemble to the done payload. Compare compact
		// forms so sender whitespace cannot cause a false contradiction;
		// both sides are bounded by MaxArgsChars.
		var accCompact, doneCompact bytes.Buffer
		if err := json.Compact(&accCompact, []byte(b.args.String())); err != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream sent contradictory tool arguments"}
		}
		if err := json.Compact(&doneCompact, []byte(argsStr)); err != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream sent contradictory tool arguments"}
		}
		if accCompact.String() != doneCompact.String() {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream sent contradictory tool arguments"}
		}
	}
	// Complete arguments must validate as a JSON object. Malformed model
	// output maps to MALFORMED_FUNCTION_CALL at the terminal rather than
	// failing the whole translation: the call is omitted there.
	compacted, rerr := c2gemCompactArgs("response.function_call_arguments.done.arguments", argsStr, s.lim)
	if rerr != nil {
		s.malformed = true
		b.argsDone = "{}"
		b.argsDoneSeen = true
		return nil
	}
	b.argsDone = string(compacted)
	b.argsDoneSeen = true
	return nil
}

func (s *r2gStream) onPartDone(body map[string]json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what)}
	}
	if rerr := s.requireCreated(); rerr != nil {
		return rerr
	}
	if _, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true,
		"item_id": true, "content_index": true, "part": true,
	}, "response.content_part.done"); rerr != nil {
		return rerr
	}
	if rerr := s.checkSequence(body); rerr != nil {
		return rerr
	}
	outIdx, rerr := s.outputIndex(body)
	if rerr != nil {
		return rerr
	}
	var itemID string
	if rawID, ok := body["item_id"]; ok && !isNull(rawID) {
		if err := json.Unmarshal(rawID, &itemID); err != nil {
			return bad
		}
	}
	if rawCI, ok := body["content_index"]; ok && !isNull(rawCI) {
		ci, rerr := streamIndex(rawCI)
		if rerr != nil || ci != 0 {
			return bad
		}
	}
	b := s.findBlock(itemID, outIdx)
	if b == nil || b.kind != "text" {
		return bad
	}
	if b.partDone {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream sent a duplicate done marker"}
	}
	rawPart, ok := body["part"]
	if !ok || isNull(rawPart) {
		return bad
	}
	part, rerr := c2gemStrictObject(rawPart, map[string]bool{
		"type": true, "text": true, "annotations": true, "logprobs": true, "refusal": true,
	}, "response.content_part.done.part")
	if rerr != nil {
		return rerr
	}
	var ptype string
	if rawT, ok := part["type"]; !ok || json.Unmarshal(rawT, &ptype) != nil || ptype != "output_text" {
		return unrepresentable("response.content_part.done.part.type")
	}
	rawText, ok := part["text"]
	if !ok || isNull(rawText) {
		return bad
	}
	var text string
	if err := json.Unmarshal(rawText, &text); err != nil {
		return bad
	}
	if rawAnn, ok := part["annotations"]; ok && !isNull(rawAnn) {
		var anns []json.RawMessage
		if err := json.Unmarshal(rawAnn, &anns); err != nil || len(anns) > 0 {
			return unrepresentable("response.content_part.done.part.annotations")
		}
	}
	if rawLP, ok := part["logprobs"]; ok && !isNull(rawLP) {
		var lps []json.RawMessage
		if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
			return unrepresentable("response.content_part.done.part.logprobs")
		}
	}
	if b.textDoneSeen && text != b.textDone {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent contradictory text"}
	}
	b.partDone = true
	return nil
}

func (s *r2gStream) onItemDone(body map[string]json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what)}
	}
	if rerr := s.requireCreated(); rerr != nil {
		return rerr
	}
	if _, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true, "item": true,
	}, "response.output_item.done"); rerr != nil {
		return rerr
	}
	if rerr := s.checkSequence(body); rerr != nil {
		return rerr
	}
	outIdx, rerr := s.outputIndex(body)
	if rerr != nil {
		return rerr
	}
	rawItem, ok := body["item"]
	if !ok || isNull(rawItem) {
		return bad
	}
	var item map[string]json.RawMessage
	if err := json.Unmarshal(rawItem, &item); err != nil || item == nil {
		return bad
	}
	var itype string
	if rawT, ok := item["type"]; !ok || json.Unmarshal(rawT, &itype) != nil || itype == "" {
		return bad
	}
	var itemID string
	if rawID, ok := item["id"]; ok && !isNull(rawID) {
		if err := json.Unmarshal(rawID, &itemID); err != nil || strings.TrimSpace(itemID) == "" {
			return bad
		}
	}
	b := s.findBlock(itemID, outIdx)
	if b == nil {
		return bad
	}
	if b.itemDone {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream sent a duplicate done marker"}
	}
	switch itype {
	case "message":
		if b.kind != "text" {
			return bad
		}
		if _, rerr := c2gemStrictObject(rawItem, map[string]bool{
			"type": true, "id": true, "status": true, "role": true, "content": true,
		}, "response.output_item.done.item"); rerr != nil {
			return rerr
		}
		var role string
		if rawRole, ok := item["role"]; !ok || json.Unmarshal(rawRole, &role) != nil || role != "assistant" {
			return bad
		}
		if rawSt, ok := item["status"]; ok && !isNull(rawSt) {
			var st string
			if err := json.Unmarshal(rawSt, &st); err != nil ||
				(st != "completed" && st != "incomplete") {
				return bad
			}
		}
		rawContent, ok := item["content"]
		if !ok || isNull(rawContent) {
			return bad
		}
		var cparts []json.RawMessage
		if err := json.Unmarshal(rawContent, &cparts); err != nil || cparts == nil {
			return bad
		}
		var sb strings.Builder
		for pi, praw := range cparts {
			part, rerr := c2gemStrictObject(praw, map[string]bool{
				"type": true, "text": true, "annotations": true, "logprobs": true, "refusal": true,
			}, fmt.Sprintf("response.output_item.done.item.content[%d]", pi))
			if rerr != nil {
				return rerr
			}
			var ptype string
			if err := json.Unmarshal(part["type"], &ptype); err != nil {
				return bad
			}
			if ptype != "output_text" {
				return unrepresentable(fmt.Sprintf("response.output_item.done.item.content[%d].type", pi))
			}
			rawT, ok := part["text"]
			if !ok || isNull(rawT) {
				return bad
			}
			var t string
			if err := json.Unmarshal(rawT, &t); err != nil {
				return bad
			}
			if rawAnn, ok := part["annotations"]; ok && !isNull(rawAnn) {
				var anns []json.RawMessage
				if err := json.Unmarshal(rawAnn, &anns); err != nil || len(anns) > 0 {
					return unrepresentable(fmt.Sprintf("response.output_item.done.item.content[%d].annotations", pi))
				}
			}
			if rawLP, ok := part["logprobs"]; ok && !isNull(rawLP) {
				var lps []json.RawMessage
				if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
					return unrepresentable(fmt.Sprintf("response.output_item.done.item.content[%d].logprobs", pi))
				}
			}
			sb.WriteString(t)
		}
		if b.textDoneSeen && sb.String() != b.textDone {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream sent contradictory text"}
		}
	case "function_call":
		if b.kind != "tool" {
			return bad
		}
		if _, rerr := c2gemStrictObject(rawItem, map[string]bool{
			"type": true, "id": true, "call_id": true, "name": true,
			"arguments": true, "status": true, "namespace": true,
			"caller": true, "async": true,
		}, "response.output_item.done.item"); rerr != nil {
			return rerr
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
		if rawSt, ok := item["status"]; ok && !isNull(rawSt) {
			var st string
			if err := json.Unmarshal(rawSt, &st); err != nil ||
				(st != "completed" && st != "incomplete") {
				return bad
			}
		}
		for _, k := range []string{"namespace", "caller"} {
			if rawV, ok := item[k]; ok && !isNull(rawV) {
				return unrepresentable("response.output_item.done.item." + k)
			}
		}
		if rawA, ok := item["async"]; ok && !isNull(rawA) {
			var bAsync bool
			if err := json.Unmarshal(rawA, &bAsync); err != nil {
				return bad
			}
			if bAsync {
				return unrepresentable("response.output_item.done.item.async")
			}
		}
		if rawA, ok := item["arguments"]; ok && !isNull(rawA) {
			var as string
			if err := json.Unmarshal(rawA, &as); err != nil {
				return bad
			}
			if strings.TrimSpace(as) == "" {
				as = "{}"
			}
			if b.argsDoneSeen {
				var itemCompact bytes.Buffer
				if err := json.Compact(&itemCompact, []byte(as)); err != nil {
					return &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: "Upstream stream sent contradictory tool arguments"}
				}
				if itemCompact.String() != b.argsDone {
					return &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: "Upstream stream sent contradictory tool arguments"}
				}
			}
		}
	default:
		return unrepresentable("response.output_item.done.item.type")
	}
	b.itemDone = true
	return nil
}
