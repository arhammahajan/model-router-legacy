// Responses source stream codec: delta/done/terminal handlers.
//
// This file owns the content-part, text/args delta, done-marker, item-done
// and terminal validation for ResponsesStreamDecoder (see
// response_responses_stream_decode.go for the wire contract, provenance,
// and divergence log). Splitting keeps each module under the migration
// module-map bound; no behavior lives here that the header file does not
// describe.
package protocol

import (
	"crypto/sha256"
	"encoding/json"
)

func (d *ResponsesStreamDecoder) onPartAdded(body map[string]json.RawMessage) ([]ResponseEvent, *RouterError) {
	if _, rerr := responsesStreamObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true,
		"item_id": true, "content_index": true, "part": true,
	}, "response.content_part.added"); rerr != nil {
		return nil, rerr
	}
	if rerr := d.checkSequence(body); rerr != nil {
		return nil, rerr
	}
	rawIdx, ok := body["output_index"]
	if !ok || isNull(rawIdx) {
		return nil, rsBad()
	}
	outIdx, rerr := responseInt(rawIdx)
	if rerr != nil {
		return nil, rsBad()
	}
	s, ok := d.slots[outIdx]
	if !ok || s.kind != "message" {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent a delta for an unknown block"}
	}
	rawIID, ok := body["item_id"]
	if !ok || isNull(rawIID) {
		return nil, rsBad()
	}
	var iid string
	if err := json.Unmarshal(rawIID, &iid); err != nil || iid != s.itemID {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
	}
	// Exactly one part per message item: content_index must be zero and
	// a second part for the same item is a duplicate (merging would
	// silently alter block structure; r2g refused nonzero indices).
	if rawCI, ok := body["content_index"]; !ok || isNull(rawCI) {
		return nil, rsBad()
	} else if ci, rerr := responseInt(rawCI); rerr != nil || ci != 0 {
		return nil, rsBad()
	}
	if s.partKind != "" {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent duplicate done markers"}
	}
	if s.itemDone {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream sent content after the finish marker"}
	}
	rawPart, ok := body["part"]
	if !ok || isNull(rawPart) {
		return nil, rsBad()
	}
	part, rerr := responsesStreamObject(rawPart, map[string]bool{
		"type": true, "text": true, "annotations": true, "logprobs": true, "refusal": true,
	}, "response.content_part.added.part")
	if rerr != nil {
		return nil, rerr
	}
	var ptype string
	if rawT, ok := part["type"]; !ok || json.Unmarshal(rawT, &ptype) != nil {
		return nil, rsBad()
	}
	var kind BlockKind
	switch ptype {
	case "output_text":
		kind = BlockText
		if rawT, ok := part["text"]; ok && !isNull(rawT) {
			var t string
			if err := json.Unmarshal(rawT, &t); err != nil || t != "" {
				return nil, rsBad()
			}
		}
	case "refusal":
		kind = BlockRefusal
		if rawR, ok := part["refusal"]; ok && !isNull(rawR) {
			var t string
			if err := json.Unmarshal(rawR, &t); err != nil || t != "" {
				return nil, rsBad()
			}
		}
	default:
		return nil, rsUnrep("response.content_part.added.part.type")
	}
	for _, k := range []string{"annotations", "logprobs"} {
		if rawV, ok := part[k]; ok && !isNull(rawV) {
			var arr []json.RawMessage
			if err := json.Unmarshal(rawV, &arr); err != nil || len(arr) > 0 {
				return nil, rsUnrep("response.content_part.added.part." + k)
			}
		}
	}
	if kind == BlockText {
		s.partKind = "text"
	} else {
		s.partKind = "refusal"
	}
	open, rerr := NewBlockOpen(ItemID(s.itemID), kind, "", "")
	if rerr != nil {
		return nil, rerr
	}
	return []ResponseEvent{open}, nil
}

// onTextDelta validates one output_text/refusal delta and returns its
// immediate TextFragment event. Text is never retained: bytes fold into
// the per-block hash and length only.
func (d *ResponsesStreamDecoder) onTextDelta(body map[string]json.RawMessage, isRefusal bool) ([]ResponseEvent, *RouterError) {
	ev := "response.output_text.delta"
	wantKind := "text"
	if isRefusal {
		ev = "response.refusal.delta"
		wantKind = "refusal"
	}
	if _, rerr := responsesStreamObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true,
		"content_index": true, "item_id": true, "delta": true,
		"logprobs": true, "annotations": true,
	}, ev); rerr != nil {
		return nil, rerr
	}
	if rerr := d.checkSequence(body); rerr != nil {
		return nil, rerr
	}
	for _, k := range []string{"logprobs", "annotations"} {
		if rawV, ok := body[k]; ok && !isNull(rawV) {
			var arr []json.RawMessage
			if err := json.Unmarshal(rawV, &arr); err != nil || len(arr) > 0 {
				return nil, rsUnrep(ev + "." + k)
			}
		}
	}
	rawIdx, ok := body["output_index"]
	if !ok || isNull(rawIdx) {
		return nil, rsBad()
	}
	outIdx, rerr := responseInt(rawIdx)
	if rerr != nil {
		return nil, rsBad()
	}
	rawIID, ok := body["item_id"]
	if !ok || isNull(rawIID) {
		return nil, rsBad()
	}
	var iid string
	if err := json.Unmarshal(rawIID, &iid); err != nil {
		return nil, rsBad()
	}
	s, rerr := d.slotFor(outIdx, iid)
	if rerr != nil {
		return nil, rerr
	}
	if s.kind != "message" || s.partKind != wantKind {
		return nil, rsBad()
	}
	if s.textDone || s.partDone || s.itemDone {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream sent content after the finish marker"}
	}
	if rawCI, ok := body["content_index"]; ok && !isNull(rawCI) {
		if ci, rerr := responseInt(rawCI); rerr != nil || ci != 0 {
			return nil, rsBad()
		}
	}
	rawD, ok := body["delta"]
	if !ok || isNull(rawD) {
		return nil, rsBad()
	}
	var delta string
	if err := json.Unmarshal(rawD, &delta); err != nil {
		return nil, rsBad()
	}
	if delta == "" {
		return nil, nil // legacy skip policy: empty deltas emit nothing
	}
	s.textHash.Write([]byte(delta))
	s.textLen += len(delta)
	frag, rerr := NewTextFragment(ItemID(s.itemID), delta)
	if rerr != nil {
		return nil, rerr
	}
	return []ResponseEvent{frag}, nil
}

func (d *ResponsesStreamDecoder) onTextDone(body map[string]json.RawMessage, isRefusal bool) *RouterError {
	ev := "response.output_text.done"
	wantKind := "text"
	key := "text"
	if isRefusal {
		ev = "response.refusal.done"
		wantKind = "refusal"
		key = "refusal"
	}
	if _, rerr := responsesStreamObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true,
		"content_index": true, "item_id": true, "text": true,
		"refusal": true, "logprobs": true, "annotations": true,
	}, ev); rerr != nil {
		return rerr
	}
	if rerr := d.checkSequence(body); rerr != nil {
		return rerr
	}
	for _, k := range []string{"logprobs", "annotations"} {
		if rawV, ok := body[k]; ok && !isNull(rawV) {
			var arr []json.RawMessage
			if err := json.Unmarshal(rawV, &arr); err != nil || len(arr) > 0 {
				return rsUnrep(ev + "." + k)
			}
		}
	}
	rawIdx, ok := body["output_index"]
	if !ok || isNull(rawIdx) {
		return rsBad()
	}
	outIdx, rerr := responseInt(rawIdx)
	if rerr != nil {
		return rsBad()
	}
	rawIID, ok := body["item_id"]
	if !ok || isNull(rawIID) {
		return rsBad()
	}
	var iid string
	if err := json.Unmarshal(rawIID, &iid); err != nil {
		return rsBad()
	}
	s, rerr := d.slotFor(outIdx, iid)
	if rerr != nil {
		return rerr
	}
	if s.kind != "message" || s.partKind != wantKind {
		return rsBad()
	}
	if s.itemDone {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream sent content after the finish marker"}
	}
	if s.textDone {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent duplicate done markers"}
	}
	if rawCI, ok := body["content_index"]; ok && !isNull(rawCI) {
		if ci, rerr := responseInt(rawCI); rerr != nil || ci != 0 {
			return rsBad()
		}
	}
	rawDone, ok := body[key]
	if !ok || isNull(rawDone) {
		return rsBad()
	}
	var doneText string
	if err := json.Unmarshal(rawDone, &doneText); err != nil {
		return rsBad()
	}
	// Terminal consistency without retention: the done payload must equal
	// the accumulated deltas (bounded rolling SHA256 plus length).
	h := sha256.Sum256([]byte(doneText))
	var cur [32]byte
	copy(cur[:], s.textHash.Sum(nil))
	if h != cur || len(doneText) != s.textLen {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream terminal output contradicts streamed deltas"}
	}
	s.textDone = true
	s.doneHash, s.doneLen = h, len(doneText)
	return nil
}

func (d *ResponsesStreamDecoder) onArgsDelta(body map[string]json.RawMessage) ([]ResponseEvent, *RouterError) {
	ev := "response.function_call_arguments.delta"
	if _, rerr := responsesStreamObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true,
		"item_id": true, "delta": true,
	}, ev); rerr != nil {
		return nil, rerr
	}
	if rerr := d.checkSequence(body); rerr != nil {
		return nil, rerr
	}
	rawIdx, ok := body["output_index"]
	if !ok || isNull(rawIdx) {
		return nil, rsBad()
	}
	outIdx, rerr := responseInt(rawIdx)
	if rerr != nil {
		return nil, rsBad()
	}
	rawIID, ok := body["item_id"]
	if !ok || isNull(rawIID) {
		return nil, rsBad()
	}
	var iid string
	if err := json.Unmarshal(rawIID, &iid); err != nil {
		return nil, rsBad()
	}
	s, rerr := d.slotFor(outIdx, iid)
	if rerr != nil {
		return nil, rerr
	}
	if s.kind != "tool" {
		return nil, rsBad()
	}
	if s.argsDone || s.itemDone {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent arguments after completion"}
	}
	rawD, ok := body["delta"]
	if !ok || isNull(rawD) {
		return nil, rsBad()
	}
	var frag string
	if err := json.Unmarshal(rawD, &frag); err != nil {
		return nil, rsBad()
	}
	if frag == "" {
		return nil, nil // legacy skip policy
	}
	if s.argsLen+len(frag) > d.lim.MaxArgsChars ||
		d.totalArgs+len(frag) > d.lim.MaxStreamArgsChars {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
	}
	s.args.WriteString(frag)
	s.argsLen += len(frag)
	d.totalArgs += len(frag)
	out, rerr := NewArgsFragment(ItemID(s.itemID), frag)
	if rerr != nil {
		return nil, rerr
	}
	return []ResponseEvent{out}, nil
}

func (d *ResponsesStreamDecoder) onArgsDone(body map[string]json.RawMessage) *RouterError {
	ev := "response.function_call_arguments.done"
	if _, rerr := responsesStreamObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true,
		"item_id": true, "arguments": true,
	}, ev); rerr != nil {
		return rerr
	}
	if rerr := d.checkSequence(body); rerr != nil {
		return rerr
	}
	rawIdx, ok := body["output_index"]
	if !ok || isNull(rawIdx) {
		return rsBad()
	}
	outIdx, rerr := responseInt(rawIdx)
	if rerr != nil {
		return rsBad()
	}
	rawIID, ok := body["item_id"]
	if !ok || isNull(rawIID) {
		return rsBad()
	}
	var iid string
	if err := json.Unmarshal(rawIID, &iid); err != nil {
		return rsBad()
	}
	s, rerr := d.slotFor(outIdx, iid)
	if rerr != nil {
		return rerr
	}
	if s.kind != "tool" {
		return rsBad()
	}
	if s.argsDone || s.itemDone {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent duplicate done markers"}
	}
	rawA, ok := body["arguments"]
	if !ok || isNull(rawA) {
		return rsBad()
	}
	var finalArgs string
	if err := json.Unmarshal(rawA, &finalArgs); err != nil {
		return rsBad()
	}
	// The done arguments must match the accumulated deltas exactly;
	// otherwise the stream contradicts itself.
	if finalArgs != s.args.String() {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent contradictory tool arguments"}
	}
	s.argsDone = true
	return nil
}

func (d *ResponsesStreamDecoder) onPartDone(body map[string]json.RawMessage) *RouterError {
	ev := "response.content_part.done"
	if _, rerr := responsesStreamObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true,
		"content_index": true, "item_id": true, "part": true,
	}, ev); rerr != nil {
		return rerr
	}
	if rerr := d.checkSequence(body); rerr != nil {
		return rerr
	}
	rawIdx, ok := body["output_index"]
	if !ok || isNull(rawIdx) {
		return rsBad()
	}
	outIdx, rerr := responseInt(rawIdx)
	if rerr != nil {
		return rsBad()
	}
	rawIID, ok := body["item_id"]
	if !ok || isNull(rawIID) {
		return rsBad()
	}
	var iid string
	if err := json.Unmarshal(rawIID, &iid); err != nil {
		return rsBad()
	}
	s, rerr := d.slotFor(outIdx, iid)
	if rerr != nil {
		return rerr
	}
	if s.kind != "message" {
		return rsBad()
	}
	if s.itemDone {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream sent content after the finish marker"}
	}
	if s.partDone {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent duplicate done markers"}
	}
	if rawCI, ok := body["content_index"]; ok && !isNull(rawCI) {
		if ci, rerr := responseInt(rawCI); rerr != nil || ci != 0 {
			return rsBad()
		}
	}
	// Validate part payload shape: documented empty annotations/logprobs
	// are harmless defaults; populated semantic content fails closed.
	if rawPart, ok := body["part"]; ok && !isNull(rawPart) {
		partObj, rerr := responsesStreamObject(rawPart, map[string]bool{
			"type": true, "text": true, "refusal": true,
			"annotations": true, "logprobs": true,
		}, ev+".part")
		if rerr != nil {
			return rerr
		}
		for _, k := range []string{"annotations", "logprobs"} {
			if rawV, ok := partObj[k]; ok && !isNull(rawV) {
				var arr []json.RawMessage
				if err := json.Unmarshal(rawV, &arr); err != nil || len(arr) > 0 {
					return rsUnrep(ev + ".part." + k)
				}
			}
		}
	}
	s.partDone = true
	return nil
}

func (d *ResponsesStreamDecoder) onItemDone(body map[string]json.RawMessage) ([]ResponseEvent, *RouterError) {
	if _, rerr := responsesStreamObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true, "item": true,
	}, "response.output_item.done"); rerr != nil {
		return nil, rerr
	}
	if rerr := d.checkSequence(body); rerr != nil {
		return nil, rerr
	}
	rawIdx, ok := body["output_index"]
	if !ok || isNull(rawIdx) {
		return nil, rsBad()
	}
	outIdx, rerr := responseInt(rawIdx)
	if rerr != nil {
		return nil, rsBad()
	}
	s, ok := d.slots[outIdx]
	if !ok {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if s.itemDone {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent duplicate done markers"}
	}
	rawItem, ok := body["item"]
	if !ok || isNull(rawItem) {
		return nil, rsBad()
	}
	var probe struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(rawItem, &probe); err != nil || probe.Type == "" {
		return nil, rsBad()
	}
	switch probe.Type {
	case "message", "function_call":
		// Identity stability: done items must match added identities;
		// full payload agreement is proven at the terminal via hashes.
		var idProbe struct {
			ID     string `json:"id"`
			CallID string `json:"call_id"`
		}
		_ = json.Unmarshal(rawItem, &idProbe)
		if idProbe.ID == "" || idProbe.ID != s.itemID {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		if probe.Type == "function_call" && idProbe.CallID != s.callID {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		var stProbe struct {
			Status *string `json:"status"`
		}
		_ = json.Unmarshal(rawItem, &stProbe)
		if stProbe.Status != nil && *stProbe.Status != "completed" && *stProbe.Status != "incomplete" {
			return nil, rsBad()
		}
	default:
		return nil, rsUnrep("response.output_item.done.item.type")
	}
	// Every opened block must be fully closed before the terminal: an
	// unfinished block contradicts the stream. A message item that never
	// received a content part contributes nothing (the complete row drops
	// empty spans); it closes without events since no block ever opened.
	if s.kind == "message" {
		if s.partKind == "" {
			s.itemDone = true
			return nil, nil
		}
		if !s.textDone || !s.partDone {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream ended with unfinished content"}
		}
	} else {
		if !s.argsDone {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream ended with unfinished content"}
		}
	}
	s.itemDone = true
	var evs []ResponseEvent
	if s.malformedTool() {
		d.malformed++
		evs = append(evs, MalformedToolEvent{Item: ItemID(s.itemID)})
	}
	evs = append(evs, BlockClose{Item: ItemID(s.itemID)})
	return evs, nil
}

func (d *ResponsesStreamDecoder) onTerminal(body map[string]json.RawMessage, kind string) ([]ResponseEvent, *RouterError) {
	ev := "response." + kind
	if _, rerr := responsesStreamObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "response": true,
	}, ev); rerr != nil {
		return nil, rerr
	}
	if rerr := d.checkSequence(body); rerr != nil {
		return nil, rerr
	}
	rawResp, ok := body["response"]
	if !ok || isNull(rawResp) {
		return nil, rsBad()
	}
	// The terminal envelope IS the actual source wire: its status must
	// match the event kind before the shared complete-row validator runs.
	var statusProbe struct {
		Status string `json:"status"`
	}
	if err := json.Unmarshal(rawResp, &statusProbe); err != nil || statusProbe.Status != kind {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent contradictory terminal state"}
	}
	// Reuse the shared complete-response validator: envelope, output,
	// usage, and finish validation stay single-sourced (this is the
	// terminal Responses envelope, not an intermediate).
	resp, rerr := DecodeResponsesResponse([]byte(rawResp), d.lim)
	if rerr != nil {
		return nil, rerr
	}
	if string(resp.ID) != d.respID || resp.Model != d.model {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream changed its response identity"}
	}
	for _, idx := range d.order {
		if !d.slots[idx].itemDone {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream ended with unfinished content"}
		}
	}
	if rerr := d.checkTerminalOutput(resp); rerr != nil {
		return nil, rerr
	}
	var evs []ResponseEvent
	evs = append(evs, UsageEvent{Usage: resp.Usage})
	complete, rerr := NewCompletionEvent(resp.Finish)
	if rerr != nil {
		return nil, rerr
	}
	evs = append(evs, complete)
	d.done = true
	return evs, nil
}

// checkTerminalOutput proves the shared-validator terminal output agrees
// with the streamed blocks: same valid blocks in arrival order (malformed
// tools omitted, empty text spans dropped per the complete-row policy),
// hash/identity/argument agreement, and matching malformed counts.
func (d *ResponsesStreamDecoder) checkTerminalOutput(resp Response) *RouterError {
	contradictory := &RouterError{Status: 502, Code: CodeUpstreamBad,
		Msg: "Upstream stream sent contradictory terminal output"}
	if resp.MalformedTools != d.malformed {
		return contradictory
	}
	pos := 0
	for _, idx := range d.order {
		s := d.slots[idx]
		if s.kind == "tool" && s.malformedTool() {
			continue // omitted from terminal output, counted above
		}
		if s.kind == "message" && s.textLen == 0 {
			continue // complete row drops empty spans
		}
		if pos >= len(resp.Items) {
			return contradictory
		}
		switch s.kind {
		case "message":
			var want string
			if s.partKind == "refusal" {
				ri, ok := resp.Items[pos].(RefusalItem)
				if !ok {
					return contradictory
				}
				want = ri.Text
			} else {
				ti, ok := resp.Items[pos].(TextItem)
				if !ok {
					return contradictory
				}
				want = ti.Text
			}
			h := sha256.Sum256([]byte(want))
			if h != s.doneHash || len(want) != s.doneLen {
				return contradictory
			}
		case "tool":
			tc, ok := resp.Items[pos].(ToolCallItem)
			if !ok || string(tc.CallID) != s.callID || tc.Name != s.name {
				return contradictory
			}
			raw := s.args.String()
			if raw == "" {
				raw = "{}"
			}
			compacted, rerr := CompactArgs(json.RawMessage(raw))
			if rerr != nil || string(compacted) != string(tc.Arguments) {
				return contradictory
			}
		default:
			return contradictory
		}
		pos++
	}
	if pos != len(resp.Items) {
		return contradictory
	}
	return nil
}
