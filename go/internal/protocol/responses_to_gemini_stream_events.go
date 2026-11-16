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
func (s *r2gStream) onTextDelta(body map[string]json.RawMessage) ([]any, map[string]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what)}
	}
	if rerr := s.requireCreated(); rerr != nil {
		return nil, nil, rerr
	}
	if _, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true,
		"item_id": true, "content_index": true, "delta": true, "logprobs": true,
	}, "response.output_text.delta"); rerr != nil {
		return nil, nil, rerr
	}
	if rerr := s.checkSequence(body); rerr != nil {
		return nil, nil, rerr
	}
	outIdx, rerr := s.outputIndex(body)
	if rerr != nil {
		return nil, nil, rerr
	}
	var itemID string
	if rawID, ok := body["item_id"]; ok && !isNull(rawID) {
		if err := json.Unmarshal(rawID, &itemID); err != nil {
			return nil, nil, bad
		}
	}
	if rawCI, ok := body["content_index"]; ok && !isNull(rawCI) {
		ci, rerr := streamIndex(rawCI)
		if rerr != nil || ci != 0 {
			return nil, nil, bad
		}
	}
	b := s.findBlock(itemID, outIdx)
	if b == nil || b.kind != "text" {
		return nil, nil, bad
	}
	if b.itemID != "" && itemID != b.itemID {
		return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
	}
	if b.textDoneSeen || b.itemDone {
		return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream sent content after completion"}
	}
	if rawLP, ok := body["logprobs"]; ok && !isNull(rawLP) {
		var lps []json.RawMessage
		if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
			return nil, nil, unrepresentable("response.output_text.delta.logprobs")
		}
	}
	rawDelta, ok := body["delta"]
	if !ok || isNull(rawDelta) {
		return nil, nil, bad
	}
	var delta string
	if err := json.Unmarshal(rawDelta, &delta); err != nil {
		return nil, nil, bad
	}
	if delta == "" {
		return nil, nil, nil
	}
	if b.length+len(delta) > s.lim.MaxStreamArgsChars ||
		s.totalArgs+len(delta) > s.lim.MaxStreamArgsChars {
		return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream response text exceeds the size bound"}
	}
	// Ordered-emission guard: a higher-index text delta arriving while a
	// lower-index tool remains unemitted would reorder downstream if
	// flushed now. Fail closed before any emission (unrepresentable
	// interleaving, never guess). Omitted (malformed+closed) tools never
	// block; already-emitted tools never block.
	if s.lowerToolBlocksText(outIdx) {
		return nil, nil, unrepresentable("response.output_text.delta ordering")
	}
	b.hash.Write([]byte(delta))
	b.length += len(delta)
	s.totalArgs += len(delta)
	b.emitted = true
	s.markEmitted(outIdx)
	return []any{map[string]any{"text": delta}}, nil, nil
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
	if b.itemID != "" && itemID != b.itemID {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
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
	if b.itemID != "" && itemID != b.itemID {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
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
	// Hash+length check only: no full-text retention beyond this frame.
	h := sha256.New()
	h.Write([]byte(text))
	if len(text) != b.length || string(h.Sum(nil)) != string(b.hash.Sum(nil)) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent contradictory text"}
	}
	b.textDoneLen = len(text)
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
	if b.itemID != "" && itemID != b.itemID {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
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
	// Size bounds stay 502 and are never flattened into model bad-args.
	if len(argsStr) > s.lim.MaxArgsChars {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
	}
	markMalformed := func() {
		s.malformed = true
		b.malformed = true
		// Placeholder compact hash for "{}" so terminal consistency can
		// omit without retaining full args.
		h := sha256.New()
		h.Write([]byte("{}"))
		b.argsDoneHash = h.Sum(nil)
		b.argsDoneLen = 2
		b.argsDoneSeen = true
	}
	if b.length > 0 {
		// Deltas must reassemble to the done payload. Compare compact
		// forms so sender whitespace cannot cause a false contradiction;
		// both sides are bounded by MaxArgsChars. Invalid JSON here is
		// model bad-args (MALFORMED), not an envelope contradiction.
		var accCompact, doneCompact bytes.Buffer
		if err := json.Compact(&accCompact, []byte(b.args.String())); err != nil {
			markMalformed()
			return nil
		}
		if err := json.Compact(&doneCompact, []byte(argsStr)); err != nil {
			markMalformed()
			return nil
		}
		if accCompact.String() != doneCompact.String() {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream sent contradictory tool arguments"}
		}
	}
	// Complete arguments must validate as a JSON object. Malformed model
	// output maps to MALFORMED_FUNCTION_CALL at the terminal rather than
	// failing the whole translation: the call is omitted there.
	// Bound safety: len(argsStr) was prechecked against MaxArgsChars above
	// and json.Compact never expands (whitespace only shrinks), so a bound
	// error from the helper is unreachable here; any error is model
	// bad-args and becomes malformed, never a flattened bound.
	compacted, rerr := c2gemCompactArgs("response.function_call_arguments.done.arguments", argsStr, s.lim)
	if rerr != nil {
		markMalformed()
		return nil
	}
	h := sha256.New()
	h.Write(compacted)
	b.argsDoneHash = h.Sum(nil)
	b.argsDoneLen = len(compacted)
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
	if b.itemID != "" && itemID != b.itemID {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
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
	if b.textDoneSeen {
		h := sha256.New()
		h.Write([]byte(text))
		if len(text) != b.length || string(h.Sum(nil)) != string(b.hash.Sum(nil)) {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream sent contradictory text"}
		}
	}
	b.partDone = true
	return nil
}

func (s *r2gStream) onItemDone(body map[string]json.RawMessage) ([]any, map[string]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what)}
	}
	fail := func() ([]any, map[string]any, *RouterError) { return nil, nil, bad }
	if rerr := s.requireCreated(); rerr != nil {
		return nil, nil, rerr
	}
	if _, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true, "item": true,
	}, "response.output_item.done"); rerr != nil {
		return nil, nil, rerr
	}
	if rerr := s.checkSequence(body); rerr != nil {
		return nil, nil, rerr
	}
	outIdx, rerr := s.outputIndex(body)
	if rerr != nil {
		return nil, nil, rerr
	}
	rawItem, ok := body["item"]
	if !ok || isNull(rawItem) {
		return fail()
	}
	var item map[string]json.RawMessage
	if err := json.Unmarshal(rawItem, &item); err != nil || item == nil {
		return fail()
	}
	var itype string
	if rawT, ok := item["type"]; !ok || json.Unmarshal(rawT, &itype) != nil || itype == "" {
		return fail()
	}
	var itemID string
	if rawID, ok := item["id"]; ok && !isNull(rawID) {
		if err := json.Unmarshal(rawID, &itemID); err != nil || strings.TrimSpace(itemID) == "" {
			return fail()
		}
	}
	b := s.findBlock(itemID, outIdx)
	if b == nil {
		return fail()
	}
	if b.itemID != "" && itemID != b.itemID {
		return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
	}
	if b.itemID == "" && itemID != "" {
		b.itemID = itemID
		if _, dup := s.byItem[itemID]; !dup {
			s.byItem[itemID] = b
		}
	}
	if b.itemDone {
		return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream sent a duplicate done marker"}
	}
	switch itype {
	case "message":
		if b.kind != "text" {
			return fail()
		}
		if _, rerr := c2gemStrictObject(rawItem, map[string]bool{
			"type": true, "id": true, "status": true, "role": true, "content": true,
		}, "response.output_item.done.item"); rerr != nil {
			return nil, nil, rerr
		}
		var role string
		if rawRole, ok := item["role"]; !ok || json.Unmarshal(rawRole, &role) != nil || role != "assistant" {
			return fail()
		}
		var st string
		if rawSt, ok := item["status"]; ok && !isNull(rawSt) {
			if err := json.Unmarshal(rawSt, &st); err != nil ||
				(st != "completed" && st != "incomplete") {
				return fail()
			}
		} else {
			return fail()
		}
		rawContent, ok := item["content"]
		if !ok || isNull(rawContent) {
			return fail()
		}
		var cparts []json.RawMessage
		if err := json.Unmarshal(rawContent, &cparts); err != nil || cparts == nil {
			return fail()
		}
		var sb strings.Builder
		for pi, praw := range cparts {
			part, rerr := c2gemStrictObject(praw, map[string]bool{
				"type": true, "text": true, "annotations": true, "logprobs": true, "refusal": true,
			}, fmt.Sprintf("response.output_item.done.item.content[%d]", pi))
			if rerr != nil {
				return nil, nil, rerr
			}
			var ptype string
			if err := json.Unmarshal(part["type"], &ptype); err != nil {
				return fail()
			}
			if ptype != "output_text" {
				return nil, nil, unrepresentable(fmt.Sprintf("response.output_item.done.item.content[%d].type", pi))
			}
			rawT, ok := part["text"]
			if !ok || isNull(rawT) {
				return fail()
			}
			var tt string
			if err := json.Unmarshal(rawT, &tt); err != nil {
				return fail()
			}
			if rawAnn, ok := part["annotations"]; ok && !isNull(rawAnn) {
				var anns []json.RawMessage
				if err := json.Unmarshal(rawAnn, &anns); err != nil || len(anns) > 0 {
					return nil, nil, unrepresentable(fmt.Sprintf("response.output_item.done.item.content[%d].annotations", pi))
				}
			}
			if rawLP, ok := part["logprobs"]; ok && !isNull(rawLP) {
				var lps []json.RawMessage
				if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
					return nil, nil, unrepresentable(fmt.Sprintf("response.output_item.done.item.content[%d].logprobs", pi))
				}
			}
			sb.WriteString(tt)
		}
		if b.textDoneSeen {
			h := sha256.New()
			h.Write([]byte(sb.String()))
			if len(sb.String()) != b.length || string(h.Sum(nil)) != string(b.hash.Sum(nil)) {
				return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream sent contradictory text"}
			}
		}
		b.doneStatus = st
		b.itemDone = true
		// Text close may unblock higher-index tools waiting on this barrier.
		if ready := s.tryEmitReadyTools(); len(ready) > 0 {
			return ready, nil, nil
		}
		return nil, nil, nil
	case "function_call":
		if b.kind != "tool" {
			return fail()
		}
		if _, rerr := c2gemStrictObject(rawItem, map[string]bool{
			"type": true, "id": true, "call_id": true, "name": true,
			"arguments": true, "status": true, "namespace": true,
			"caller": true, "async": true,
		}, "response.output_item.done.item"); rerr != nil {
			return nil, nil, rerr
		}
		var callID, name string
		if rawC, ok := item["call_id"]; !ok || json.Unmarshal(rawC, &callID) != nil || callID != b.callID {
			return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting tool call identities"}
		}
		if rawN, ok := item["name"]; !ok || json.Unmarshal(rawN, &name) != nil || name != b.name {
			return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting tool call identities"}
		}
		var st string
		if rawSt, ok := item["status"]; ok && !isNull(rawSt) {
			if err := json.Unmarshal(rawSt, &st); err != nil ||
				(st != "completed" && st != "incomplete") {
				return fail()
			}
		} else {
			return fail()
		}
		for _, k := range []string{"namespace", "caller"} {
			if rawV, ok := item[k]; ok && !isNull(rawV) {
				return nil, nil, unrepresentable("response.output_item.done.item." + k)
			}
		}
		if rawA, ok := item["async"]; ok && !isNull(rawA) {
			var bAsync bool
			if err := json.Unmarshal(rawA, &bAsync); err != nil {
				return fail()
			}
			if bAsync {
				return nil, nil, unrepresentable("response.output_item.done.item.async")
			}
		}
		var itemArgsCompact []byte
		if rawA, ok := item["arguments"]; ok && !isNull(rawA) {
			var as string
			if err := json.Unmarshal(rawA, &as); err != nil {
				return fail()
			}
			if strings.TrimSpace(as) == "" {
				as = "{}"
			}
			var itemCompact bytes.Buffer
			if err := json.Compact(&itemCompact, []byte(as)); err != nil {
				if b.malformed && b.argsDoneSeen {
					b.doneStatus = st
					b.itemDone = true
					if ready := s.tryEmitReadyTools(); len(ready) > 0 {
						return ready, nil, nil
					}
					return nil, nil, nil
				}
				return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream sent contradictory tool arguments"}
			}
			itemArgsCompact = append([]byte(nil), itemCompact.Bytes()...)
			if b.argsDoneSeen && !b.malformed {
				h := sha256.New()
				h.Write(itemArgsCompact)
				if len(itemArgsCompact) != b.argsDoneLen || string(h.Sum(nil)) != string(b.argsDoneHash) {
					return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: "Upstream stream sent contradictory tool arguments"}
				}
			}
			if b.malformed {
				b.doneStatus = st
				b.itemDone = true
				if ready := s.tryEmitReadyTools(); len(ready) > 0 {
					return ready, nil, nil
				}
				return nil, nil, nil
			}
		} else if b.malformed {
			b.doneStatus = st
			b.itemDone = true
			if ready := s.tryEmitReadyTools(); len(ready) > 0 {
				return ready, nil, nil
			}
			return nil, nil, nil
		} else if b.argsDoneSeen {
			return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream sent contradictory tool arguments"}
		}
		b.doneStatus = st
		b.itemDone = true
		b.pendingCompact = itemArgsCompact
		// Hold until all preceding output items close; emit in index order
		// once the barrier clears (arrival order never implies logical order).
		if ready := s.tryEmitReadyTools(); len(ready) > 0 {
			return ready, nil, nil
		}
		return nil, nil, nil
	default:
		return nil, nil, unrepresentable("response.output_item.done.item.type")
	}
}
