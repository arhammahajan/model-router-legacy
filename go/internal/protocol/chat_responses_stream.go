// Responses -> Chat streaming: bounded incremental SSE event/state machine.
//
// Supported upstream events (text plus ordinary function calls):
//
//	response.created, response.in_progress,
//	response.output_item.added, response.content_part.added,
//	response.output_text.delta, response.output_text.done,
//	response.refusal.delta, response.refusal.done,
//	response.function_call_arguments.delta,
//	response.function_call_arguments.done,
//	response.output_item.done, response.content_part.done,
//	response.completed, response.incomplete, response.failed, error.
//
// Every other semantic event (reasoning, audio/image, service tools,
// annotations, logprobs, namespaces, async calls) is a translation failure
// in both strict and lossy modes. A truncated, contradictory, duplicated or
// out-of-order stream never produces a success marker.
//
// Downstream framing is Chat data-only chunks plus a terminal
// "data: [DONE]". The translator returns promptly after the valid terminal
// without requiring upstream EOF; bytes after the terminal belong to the
// next generation and are left unread. After commitment, downstream write
// failures stop upstream reads immediately; no synthetic [DONE] is emitted
// after a failure.
//
// Bounds: frames MaxFrameBytes (8MB), one call MaxArgsChars (1MB), total
// args MaxStreamArgsChars (8MB), distinct tools/calls+blocks 1024.
package protocol

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"io"
	"strings"
	"time"
)

// ResponsesToChatSSETranslator converts a Responses SSE stream into Chat
// Completions SSE chunks.
type ResponsesToChatSSETranslator struct {
	PublicModel  string
	IncludeUsage bool
	Limits       Limits

	id          string
	created     int64
	started     bool
	sawCreated  bool
	sawComplete bool
	done        bool
	finish      string
	hasUsage    bool
	inTokens    int
	outTokens   int
	cacheRead   int
	frameBytes  int
	nextChatIdx int
	totalArgs   int
	seenOutput  map[int]bool
	seenItem    map[string]bool
	seenCall    map[string]bool
	slots       map[int]*r2csSlot
	msgParts    map[string]string // item_id -> "text" | "refusal"
	textHash    interface {
		Write([]byte) (int, error)
		Sum64() uint64
	}
	textLen     int
	refusalHash interface {
		Write([]byte) (int, error)
		Sum64() uint64
	}
	refusalLen int
}

type r2csSlot struct {
	outputIndex int
	chatIndex   int
	callID      string
	name        string
	itemID      string
	args        strings.Builder
	argsLen     int
	emitted     bool
	done        bool
}

// Translate reads Responses SSE from r and writes Chat SSE chunks to w.
func (t *ResponsesToChatSSETranslator) Translate(r io.Reader, w io.Writer, flush func()) *RouterError {
	t.id = newChatID(true)
	t.created = time.Now().Unix()
	t.seenOutput = map[int]bool{}
	t.seenItem = map[string]bool{}
	t.seenCall = map[string]bool{}
	t.slots = map[int]*r2csSlot{}
	t.msgParts = map[string]string{}
	t.textHash = fnv.New64a()
	t.refusalHash = fnv.New64a()
	br := bufio.NewReaderSize(r, 64*1024)
	var eventName string
	var dataLines []string
	emit := func() *RouterError {
		evName := eventName
		data := strings.Join(dataLines, "\n")
		eventName = ""
		dataLines = nil
		t.frameBytes = 0
		return t.r2csHandleFrame(evName, data, w, flush)
	}
	for {
		line, err := readLineBounded(br, t.Limits.MaxFrameBytes)
		if err != nil {
			if err == io.EOF {
				if len(dataLines) > 0 || eventName != "" {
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
		t.frameBytes += len(line) + 1
		if t.frameBytes > t.Limits.MaxFrameBytes {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream SSE frame exceeds the size bound"}
		}
		if line == "" {
			if eventName == "" && len(dataLines) == 0 {
				t.frameBytes = 0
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
			eventName = value
		case "data":
			dataLines = append(dataLines, value)
		default:
		}
	}
}

func (t *ResponsesToChatSSETranslator) r2csWriteChunk(w io.Writer, flush func(), payload map[string]any) *RouterError {
	var buf bytes.Buffer
	buf.WriteString("data: ")
	data, err := json.Marshal(payload)
	if err != nil {
		return &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream chunk"}
	}
	buf.Write(data)
	buf.WriteString("\n\n")
	if _, err := w.Write(buf.Bytes()); err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	if flush != nil {
		flush()
	}
	return nil
}

func (t *ResponsesToChatSSETranslator) r2csBaseChunk() map[string]any {
	return map[string]any{
		"id": t.id, "object": "chat.completion.chunk", "created": t.created,
		"model": t.PublicModel,
		"choices": []any{map[string]any{
			"index": 0, "delta": map[string]any{}, "finish_reason": nil,
		}},
	}
}

func (t *ResponsesToChatSSETranslator) r2csEnsureStarted(w io.Writer, flush func()) *RouterError {
	if t.started {
		return nil
	}
	t.started = true
	payload := t.r2csBaseChunk()
	choices := payload["choices"].([]any)
	choice := choices[0].(map[string]any)
	choice["delta"] = map[string]any{"role": "assistant", "content": ""}
	return t.r2csWriteChunk(w, flush, payload)
}

func (t *ResponsesToChatSSETranslator) r2csHandleFrame(evName, data string, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if data == "[DONE]" {
		// Responses terminal is response.completed/incomplete, not [DONE].
		// An upstream DONE without a valid terminal is a truncation.
		if t.done {
			return nil
		}
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream ended without completion"}
	}
	var body map[string]json.RawMessage
	if err := json.Unmarshal([]byte(data), &body); err != nil || body == nil {
		return bad
	}
	var typ string
	if rawT, ok := body["type"]; ok && !isNull(rawT) {
		_ = json.Unmarshal(rawT, &typ)
	}
	if evName != "" && typ != "" && evName != typ {
		return bad
	}
	if typ == "" {
		typ = evName
	}
	if typ == "" {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream event is missing its event name"}
	}
	if t.sawComplete && typ != "error" {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent events after completion"}
	}
	switch typ {
	case "response.created":
		return t.r2csHandleCreated(body)
	case "response.in_progress":
		return t.r2csHandleProgress(body)
	case "response.output_item.added":
		return t.r2csHandleItemAdded(body, w, flush)
	case "response.content_part.added":
		return t.r2csHandlePartAdded(body)
	case "response.output_text.delta":
		return t.r2csHandleTextDelta(body, w, flush, false)
	case "response.refusal.delta":
		return t.r2csHandleTextDelta(body, w, flush, true)
	case "response.output_text.done":
		return t.r2csHandleTextDone(body, false)
	case "response.refusal.done":
		return t.r2csHandleTextDone(body, true)
	case "response.function_call_arguments.delta":
		return t.r2csHandleArgsDelta(body, w, flush)
	case "response.function_call_arguments.done":
		return t.r2csHandleArgsDone(body)
	case "response.output_item.done":
		return t.r2csHandleItemDone(body)
	case "response.content_part.done":
		return t.r2csHandlePartDone(body)
	case "response.completed":
		return t.r2csHandleTerminal(body, w, flush, "completed")
	case "response.incomplete":
		return t.r2csHandleTerminal(body, w, flush, "incomplete")
	case "response.failed":
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream reported an error"}
	case "error":
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream reported an error"}
	default:
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stream event %q has no Chat representation", typ)}
	}
}

func (t *ResponsesToChatSSETranslator) r2csRequireCreated() *RouterError {
	if !t.sawCreated {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent content before response.created"}
	}
	return nil
}

func (t *ResponsesToChatSSETranslator) r2csHandleCreated(body map[string]json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if t.sawCreated {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent a duplicate response.created"}
	}
	if _, rerr := strictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true, "response": true,
	}, "response.created"); rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", "response.created")}
	}
	rawResp, ok := body["response"]
	if !ok || isNull(rawResp) {
		return bad
	}
	var resp map[string]json.RawMessage
	if err := json.Unmarshal(rawResp, &resp); err != nil || resp == nil {
		return bad
	}
	if rawID, ok := resp["id"]; !ok || isNull(rawID) {
		return bad
	} else {
		var s string
		if err := json.Unmarshal(rawID, &s); err != nil || strings.TrimSpace(s) == "" {
			return bad
		}
	}
	t.sawCreated = true
	return nil
}

func (t *ResponsesToChatSSETranslator) r2csHandleProgress(body map[string]json.RawMessage) *RouterError {
	if rerr := t.r2csRequireCreated(); rerr != nil {
		return rerr
	}
	if _, rerr := strictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true, "response": true,
	}, "response.in_progress"); rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", "response.in_progress")}
	}
	return nil
}

func (t *ResponsesToChatSSETranslator) r2csOutputIndex(body map[string]json.RawMessage) (int, *RouterError) {
	rawIdx, ok := body["output_index"]
	if !ok || isNull(rawIdx) {
		return 0, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	return streamIndex(rawIdx)
}

func (t *ResponsesToChatSSETranslator) r2csHandleItemAdded(body map[string]json.RawMessage, w io.Writer, flush func()) *RouterError {
	if rerr := t.r2csRequireCreated(); rerr != nil {
		return rerr
	}
	obj, rerr := strictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true, "item": true,
	}, "response.output_item.added")
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", "response.output_item.added")}
	}
	idx, rerr := t.r2csOutputIndex(obj)
	if rerr != nil {
		return rerr
	}
	if t.seenOutput[idx] {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream reused an output index"}
	}
	if len(t.seenOutput) >= t.Limits.MaxStreamBlocks {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream exceeds the content block bound"}
	}
	rawItem, ok := obj["item"]
	if !ok || isNull(rawItem) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	var probe struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(rawItem, &probe); err != nil || probe.Type == "" {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	switch probe.Type {
	case "message":
		item, rerr := strictObject(rawItem, map[string]bool{
			"id": true, "type": true, "role": true, "content": true, "status": true,
		}, "response.output_item.added.item")
		if rerr != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", "response.output_item.added.item")}
		}
		var iid, role string
		if rawID, ok := item["id"]; !ok || json.Unmarshal(rawID, &iid) != nil || strings.TrimSpace(iid) == "" {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		if rawRole, ok := item["role"]; ok && !isNull(rawRole) {
			if err := json.Unmarshal(rawRole, &role); err != nil || role != "assistant" {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
			}
		}
		if t.seenItem[iid] {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting response item identities"}
		}
		t.seenItem[iid] = true
		t.seenOutput[idx] = true
		// Content parts arrive separately; record the carrier for delta checks.
		t.msgParts[iid] = "message"
		return nil
	case "function_call":
		item, rerr := strictObject(rawItem, map[string]bool{
			"type": true, "id": true, "call_id": true, "name": true,
			"arguments": true, "status": true, "namespace": true, "caller": true,
		}, "response.output_item.added.item")
		if rerr != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", "response.output_item.added.item")}
		}
		for _, k := range []string{"namespace", "caller"} {
			if rawV, ok := item[k]; ok && !isNull(rawV) {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", "response.output_item.added.item."+k)}
			}
		}
		var iid, callID, name string
		if rawID, ok := item["id"]; !ok || json.Unmarshal(rawID, &iid) != nil || strings.TrimSpace(iid) == "" {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		if rawC, ok := item["call_id"]; !ok || json.Unmarshal(rawC, &callID) != nil || strings.TrimSpace(callID) == "" {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		if err := validateToolName(callID); err != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		if rawN, ok := item["name"]; !ok || json.Unmarshal(rawN, &name) != nil || strings.TrimSpace(name) == "" {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		if err := validateToolName(name); err != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		if t.seenItem[iid] {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting response item identities"}
		}
		t.seenItem[iid] = true
		if t.seenCall[callID] {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting tool call identities"}
		}
		t.seenCall[callID] = true
		if len(t.slots) >= t.Limits.MaxToolCalls {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
		}
		t.seenOutput[idx] = true
		slot := &r2csSlot{outputIndex: idx, chatIndex: t.nextChatIdx, callID: callID, name: name, itemID: iid}
		t.nextChatIdx++
		t.slots[idx] = slot
		// Identity is known at added time; emit the Chat tool identity
		// chunk now so empty-argument tools are still emitted. Args
		// fragments follow as deltas.
		if rerr := t.r2csEnsureStarted(w, flush); rerr != nil {
			return rerr
		}
		slot.emitted = true
		tc := map[string]any{"index": slot.chatIndex, "id": slot.callID, "type": "function",
			"function": map[string]any{"name": slot.name, "arguments": ""}}
		payload := t.r2csBaseChunk()
		choices := payload["choices"].([]any)
		choice := choices[0].(map[string]any)
		choice["delta"] = map[string]any{"tool_calls": []any{tc}}
		return t.r2csWriteChunk(w, flush, payload)
	default:
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", probe.Type)}
	}
}

func (t *ResponsesToChatSSETranslator) r2csHandlePartAdded(body map[string]json.RawMessage) *RouterError {
	if rerr := t.r2csRequireCreated(); rerr != nil {
		return rerr
	}
	obj, rerr := strictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true,
		"content_index": true, "item_id": true, "part": true,
	}, "response.content_part.added")
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", "response.content_part.added")}
	}
	idx, rerr := t.r2csOutputIndex(obj)
	if rerr != nil {
		return rerr
	}
	if !t.seenOutput[idx] {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent a part for an unknown output index"}
	}
	rawIID, ok := obj["item_id"]
	if !ok || isNull(rawIID) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	var iid string
	if err := json.Unmarshal(rawIID, &iid); err != nil || iid == "" {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if !t.seenItem[iid] {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	rawPart, ok := obj["part"]
	if !ok || isNull(rawPart) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	part, rerr := strictObject(rawPart, map[string]bool{"type": true, "text": true, "refusal": true}, "response.content_part.added.part")
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", "response.content_part.added.part")}
	}
	var ptype string
	if err := json.Unmarshal(part["type"], &ptype); err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	switch ptype {
	case "output_text":
		t.msgParts[iid] = "text"
		return nil
	case "refusal":
		t.msgParts[iid] = "refusal"
		return nil
	default:
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", ptype)}
	}
}

func (t *ResponsesToChatSSETranslator) r2csHandleTextDelta(body map[string]json.RawMessage, w io.Writer, flush func(), isRefusal bool) *RouterError {
	if rerr := t.r2csRequireCreated(); rerr != nil {
		return rerr
	}
	ev := "response.output_text.delta"
	if isRefusal {
		ev = "response.refusal.delta"
	}
	obj, rerr := strictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true,
		"content_index": true, "item_id": true, "delta": true, "logprobs": true,
	}, ev)
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", ev)}
	}
	idx, rerr := t.r2csOutputIndex(obj)
	if rerr != nil {
		return rerr
	}
	if !t.seenOutput[idx] {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent a delta for an unknown block"}
	}
	rawIID, ok := obj["item_id"]
	if !ok || isNull(rawIID) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	var iid string
	if err := json.Unmarshal(rawIID, &iid); err != nil || iid == "" {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if !t.seenItem[iid] {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if rawLP, ok := obj["logprobs"]; ok && !isNull(rawLP) {
		var lps []json.RawMessage
		if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", ev+".logprobs")}
		}
	}
	rawD, ok := obj["delta"]
	if !ok || isNull(rawD) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	var delta string
	if err := json.Unmarshal(rawD, &delta); err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if t.sawComplete {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent events after completion"}
	}
	if rerr := t.r2csEnsureStarted(w, flush); rerr != nil {
		return rerr
	}
	payload := t.r2csBaseChunk()
	choices := payload["choices"].([]any)
	choice := choices[0].(map[string]any)
	if isRefusal {
		t.refusalHash.Write([]byte(delta))
		t.refusalLen += len(delta)
		choice["delta"] = map[string]any{"refusal": delta}
	} else {
		t.textHash.Write([]byte(delta))
		t.textLen += len(delta)
		choice["delta"] = map[string]any{"content": delta}
	}
	return t.r2csWriteChunk(w, flush, payload)
}

func (t *ResponsesToChatSSETranslator) r2csHandleTextDone(body map[string]json.RawMessage, isRefusal bool) *RouterError {
	if rerr := t.r2csRequireCreated(); rerr != nil {
		return rerr
	}
	ev := "response.output_text.done"
	if isRefusal {
		ev = "response.refusal.done"
	}
	obj, rerr := strictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true,
		"content_index": true, "item_id": true, "text": true, "refusal": true, "logprobs": true,
	}, ev)
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", ev)}
	}
	if _, rerr := t.r2csOutputIndex(obj); rerr != nil {
		return rerr
	}
	// Done markers carry no new downstream content; the deltas already
	// streamed are authoritative. Terminal response.completed validates them.
	return nil
}

func (t *ResponsesToChatSSETranslator) r2csHandleArgsDelta(body map[string]json.RawMessage, w io.Writer, flush func()) *RouterError {
	if rerr := t.r2csRequireCreated(); rerr != nil {
		return rerr
	}
	obj, rerr := strictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true, "item_id": true, "delta": true,
	}, "response.function_call_arguments.delta")
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", "response.function_call_arguments.delta")}
	}
	idx, rerr := t.r2csOutputIndex(obj)
	if rerr != nil {
		return rerr
	}
	slot, ok := t.slots[idx]
	if !ok {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent a delta for an unknown block"}
	}
	if slot.done {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent arguments after completion"}
	}
	rawIID, ok := obj["item_id"]
	if !ok || isNull(rawIID) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	var iid string
	if err := json.Unmarshal(rawIID, &iid); err != nil || iid == "" || iid != slot.itemID {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	rawD, ok := obj["delta"]
	if !ok || isNull(rawD) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	var frag string
	if err := json.Unmarshal(rawD, &frag); err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if frag != "" {
		if slot.argsLen+len(frag) > t.Limits.MaxArgsChars ||
			t.totalArgs+len(frag) > t.Limits.MaxStreamArgsChars {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
		}
		slot.args.WriteString(frag)
		slot.argsLen += len(frag)
		t.totalArgs += len(frag)
		if rerr := t.r2csEnsureStarted(w, flush); rerr != nil {
			return rerr
		}
		tc := map[string]any{"index": slot.chatIndex, "function": map[string]any{"arguments": frag}}
		payload := t.r2csBaseChunk()
		choices := payload["choices"].([]any)
		choice := choices[0].(map[string]any)
		choice["delta"] = map[string]any{"tool_calls": []any{tc}}
		return t.r2csWriteChunk(w, flush, payload)
	}
	return nil
}

func (t *ResponsesToChatSSETranslator) r2csHandleArgsDone(body map[string]json.RawMessage) *RouterError {
	if rerr := t.r2csRequireCreated(); rerr != nil {
		return rerr
	}
	obj, rerr := strictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true, "item_id": true, "arguments": true,
	}, "response.function_call_arguments.done")
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", "response.function_call_arguments.done")}
	}
	idx, rerr := t.r2csOutputIndex(obj)
	if rerr != nil {
		return rerr
	}
	slot, ok := t.slots[idx]
	if !ok {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	rawA, ok := obj["arguments"]
	if !ok || isNull(rawA) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	var finalArgs string
	if err := json.Unmarshal(rawA, &finalArgs); err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	// The done arguments must match the accumulated deltas exactly;
	// otherwise the stream contradicts itself.
	if finalArgs != slot.args.String() {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent contradictory tool arguments"}
	}
	raw := finalArgs
	if raw == "" {
		raw = "{}"
	}
	if _, rerr := compactChatArgs("response.function_call_arguments.done", raw, t.Limits); rerr != nil {
		return rerr
	}
	return nil
}

func (t *ResponsesToChatSSETranslator) r2csHandleItemDone(body map[string]json.RawMessage) *RouterError {
	if rerr := t.r2csRequireCreated(); rerr != nil {
		return rerr
	}
	obj, rerr := strictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true, "item": true,
	}, "response.output_item.done")
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", "response.output_item.done")}
	}
	idx, rerr := t.r2csOutputIndex(obj)
	if rerr != nil {
		return rerr
	}
	if !t.seenOutput[idx] {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	rawItem, ok := obj["item"]
	if !ok || isNull(rawItem) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	var probe struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(rawItem, &probe); err != nil || probe.Type == "" {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	switch probe.Type {
	case "message", "function_call":
		// Validate the done item carries the same identities; full
		// payload comparison happens at response.completed via hashes
		// (text) and exact bounded args (tools).
		if slot, ok := t.slots[idx]; ok {
			slot.done = true
			raw := slot.args.String()
			if raw == "" {
				raw = "{}"
			}
			if _, rerr := compactChatArgs("response.output_item.done", raw, t.Limits); rerr != nil {
				return rerr
			}
		}
		return nil
	default:
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", probe.Type)}
	}
}

func (t *ResponsesToChatSSETranslator) r2csHandlePartDone(body map[string]json.RawMessage) *RouterError {
	if rerr := t.r2csRequireCreated(); rerr != nil {
		return rerr
	}
	if _, rerr := strictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true,
		"content_index": true, "item_id": true, "part": true,
	}, "response.content_part.done"); rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", "response.content_part.done")}
	}
	return nil
}

func (t *ResponsesToChatSSETranslator) r2csHandleTerminal(body map[string]json.RawMessage, w io.Writer, flush func(), kind string) *RouterError {
	if rerr := t.r2csRequireCreated(); rerr != nil {
		return rerr
	}
	if t.sawComplete {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent a duplicate terminal"}
	}
	ev := "response." + kind
	allowed := map[string]bool{"type": true, "sequence_number": true, "output_index": true, "response": true}
	obj, rerr := strictObject(mustRaw(body), allowed, ev)
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", ev)}
	}
	rawResp, ok := obj["response"]
	if !ok || isNull(rawResp) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	var resp map[string]json.RawMessage
	if err := json.Unmarshal(rawResp, &resp); err != nil || resp == nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	var status string
	if rawS, ok := resp["status"]; !ok || json.Unmarshal(rawS, &status) != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if (kind == "completed" && status != "completed") || (kind == "incomplete" && status != "incomplete") {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	rawOut, ok := resp["output"]
	if !ok || isNull(rawOut) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	var items []json.RawMessage
	if err := json.Unmarshal(rawOut, &items); err != nil || items == nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	// Validate terminal output against streamed deltas without retaining
	// full text: hash and length for text/refusal, exact bounded compare
	// for tool args.
	termTextHash := fnv.New64a()
	termTextLen := 0
	termRefHash := fnv.New64a()
	termRefLen := 0
	termArgs := map[string]string{} // call_id -> arguments
	termCalls := []string{}
	for oi, raw := range items {
		var probe struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal(raw, &probe); err != nil || probe.Type == "" {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		switch probe.Type {
		case "message":
			msg, rerr := strictObject(raw, map[string]bool{
				"id": true, "type": true, "role": true, "content": true, "status": true,
			}, fmt.Sprintf("response.completed.output[%d]", oi))
			if rerr != nil {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", fmt.Sprintf("response.completed.output[%d]", oi))}
			}
			_ = msg
			var content []json.RawMessage
			if rawC, ok := msg["content"]; !ok || json.Unmarshal(rawC, &content) != nil || content == nil {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
			}
			for _, praw := range content {
				var part struct {
					Type    string `json:"type"`
					Text    string `json:"text"`
					Refusal string `json:"refusal"`
				}
				if err := json.Unmarshal(praw, &part); err != nil {
					return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
				}
				switch part.Type {
				case "output_text":
					termTextHash.Write([]byte(part.Text))
					termTextLen += len(part.Text)
				case "refusal":
					termRefHash.Write([]byte(part.Refusal))
					termRefLen += len(part.Refusal)
				default:
					return &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", part.Type)}
				}
			}
		case "function_call":
			var fc struct {
				CallID    string `json:"call_id"`
				Name      string `json:"name"`
				Arguments string `json:"arguments"`
			}
			if err := json.Unmarshal(raw, &fc); err != nil || fc.CallID == "" || fc.Name == "" {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
			}
			termArgs[fc.CallID] = fc.Arguments
			termCalls = append(termCalls, fc.CallID)
		default:
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", probe.Type)}
		}
	}
	if termTextHash.Sum64() != t.textHash.Sum64() || termTextLen != t.textLen {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream terminal output contradicts streamed deltas"}
	}
	if termRefHash.Sum64() != t.refusalHash.Sum64() || termRefLen != t.refusalLen {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream terminal output contradicts streamed deltas"}
	}
	// Tool args: exact bounded comparison, no duplicate content emission.
	if len(termCalls) != len(t.slots) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream terminal output contradicts streamed tool calls"}
	}
	for _, slot := range t.slots {
		want, ok := termArgs[slot.callID]
		if !ok {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream terminal output contradicts streamed tool calls"}
		}
		if want != slot.args.String() {
			// Empty terminal args mean {}; normalize the comparison.
			normWant := want
			if normWant == "" {
				normWant = "{}"
			}
			normSlot := slot.args.String()
			if normSlot == "" {
				normSlot = "{}"
			}
			if normWant != normSlot {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream terminal output contradicts streamed tool calls"}
			}
		}
	}
	rawUsage, ok := resp["usage"]
	if !ok || isNull(rawUsage) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	inT, outT, cacheR, rerr := r2cParseUsage(rawUsage)
	if rerr != nil {
		return rerr
	}
	finish := "stop"
	hasRefusal := t.refusalLen > 0
	hasTools := len(t.slots) > 0
	if kind == "incomplete" {
		var reason string
		if rawDet, ok := resp["incomplete_details"]; ok && !isNull(rawDet) {
			var det map[string]json.RawMessage
			if err := json.Unmarshal(rawDet, &det); err == nil {
				if rawR, ok := det["reason"]; ok && !isNull(rawR) {
					_ = json.Unmarshal(rawR, &reason)
				}
			}
		}
		switch reason {
		case "max_output_tokens":
			finish = "length"
		case "content_filter":
			finish = "content_filter"
		default:
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream stop reason %q has no Chat representation", reason)}
		}
	} else if hasRefusal {
		finish = "content_filter"
	} else if hasTools {
		finish = "tool_calls"
	}
	// Ensure every opened tool slot has final valid args, including empty.
	for _, slot := range t.slots {
		raw := slot.args.String()
		if raw == "" {
			raw = "{}"
		}
		if _, rerr := compactChatArgs("response.completed", raw, t.Limits); rerr != nil {
			return rerr
		}
	}
	if rerr := t.r2csEnsureStarted(w, flush); rerr != nil {
		return rerr
	}
	payload := t.r2csBaseChunk()
	choices := payload["choices"].([]any)
	choice := choices[0].(map[string]any)
	choice["delta"] = map[string]any{}
	choice["finish_reason"] = finish
	if t.IncludeUsage {
		total := inT + outT
		if total < inT || total < outT {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		usage := map[string]any{
			"prompt_tokens": inT, "completion_tokens": outT, "total_tokens": total,
		}
		if cacheR > 0 {
			usage["prompt_tokens_details"] = map[string]any{"cached_tokens": cacheR}
		}
		payload["usage"] = usage
		t.hasUsage = true
	}
	if rerr := t.r2csWriteChunk(w, flush, payload); rerr != nil {
		return rerr
	}
	if _, err := io.WriteString(w, "data: [DONE]\n\n"); err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	if flush != nil {
		flush()
	}
	t.sawComplete = true
	t.finish = finish
	t.inTokens, t.outTokens, t.cacheRead = inT, outT, cacheR
	t.done = true
	return nil
}
