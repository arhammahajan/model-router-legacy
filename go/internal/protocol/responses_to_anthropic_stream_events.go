// Responses -> Anthropic SSE per-event handlers.
package protocol

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"strings"
)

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
	if string(b.hash.Sum(nil)) != string(sum[:]) {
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

