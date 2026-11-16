// Chat source stream codec: one SSE decoder for the Chat row.
//
// ChatStreamDecoder validates the Chat Completions SSE source ONCE,
// independently of destination, and emits canonical semantic events for the
// shared lifecycle (ResponseLifecycle) and the single pipeline
// (TranslateStream). It performs no downstream writes, mints no downstream
// IDs, and enforces no destination policy: target differences (Anthropic
// start-zero placeholders, refusal rendering, name grammar, usage detail
// breakout) live in target encoders via CheckRepresentable, never here.
//
// Wire contract (proven against the three replaced pair translators in
// chat_to_anthropic_response.go, chat_to_responses_response.go and
// chat_to_gemini_stream.go, which this decoder does NOT call):
//
//   - Framing is owned by FrameSource (NewSSEFrameReader). Frame.Event is
//     preserved but ignored: Chat streams carry no event names and all
//     three legacy translators ignore it. Frame.Data carries one chunk;
//     "[DONE]" is the Chat-source terminal ONLY.
//   - Event-only frames (HasEvent, empty Data; e.g. ping) are keepalives.
//     Empty data-only frames are malformed (legacy JSON-parse failure).
//   - A chunk is a chat.completion.chunk object under the complete-row
//     envelope allowlist; unknown members fail closed with a value-free
//     source path. object must read "chat.completion.chunk" when present
//     (Gemini policy; the other streams skipped the check: tightened here).
//   - Response id/model are tracked for stability: first values define the
//     generation, later differing values conflict. The first chunk must
//     carry both (the other streams ignored upstream id/model entirely:
//     requiring them restores provenance).
//   - choices carries zero or one entries. More than one is a
//     multiple-choices failure (no target renders parallel choices). Zero
//     entries means a usage-only chunk, which is valid only as the terminal
//     accounting chunk (non-null usage after the finish marker).
//   - Text deltas emit immediately as TextFragment events under a single
//     stable "t0" block; text is never retained. Empty content deltas emit
//     nothing (legacy skip policy).
//   - Tool fragments key on tool_calls[].index (sparse/parallel-safe).
//     ItemIDs encode the source index ("c<index>") so sparse order stays
//     explicit; arrival order is preserved, never sorted (the Gemini
//     translator sorted ascending at the terminal; this decoder keeps wire
//     order and leaves any reordering to target encoders).
//   - Call IDs are opaque (validOpaqueID + MaxArgsChars, as the complete
//     row); the legacy streams imposed the 1..64 name grammar on IDs too.
//     Names stay nonempty/bounded; their grammar is a target gate, never a
//     source refusal. Fragmented names are NOT concatenated: a differing
//     non-empty name for a known index conflicts (legacy policy).
//   - BlockOpen emits only once identity (id+name) is complete. Argument
//     fragments arriving before identity are buffered under the per-call
//     (MaxArgsChars) and aggregate (MaxStreamArgsChars) bounds and flushed
//     as ArgsFragment events once the block opens; this is the only
//     retention in the decoder (argument bytes, never text).
//   - Argument JSON validates at the terminal: empty seeds "{}" and the
//     rest must parse as one JSON object via CompactArgs (bigints exact).
//     Truncated/non-object args fail closed. Known divergence: Chat->Gemini
//     rendered malformed args as MALFORMED_FUNCTION_CALL; the shared source
//     decoder fails closed and a future Gemini encoder must re-decide that.
//   - Usage is terminal-only: one object after finish, via shared
//     parseChatUsageBuckets + NewTerminalUsage/chatTextTotal. Scalar
//     reasoning, cache_write and text shares are CARRIED with Chat
//     provenance for the target gate; no target-specific refusal here.
//   - Completion needs finish + authoritative usage + [DONE] in order.
//     [DONE] emits BlockClose events, then UsageEvent, then CompletionEvent,
//     and returns promptly (no EOF read after). Close validates state, reads
//     nothing, returns no events (called BEFORE success encoding). Every
//     other failure returns *RouterError for the pipeline; FailureEvent is
//     never emitted here.
//
// Bounds (inherited, none new): per-call args MaxArgsChars, retained args
// aggregate MaxStreamArgsChars, distinct blocks MaxStreamBlocks, tool calls
// MaxToolCalls. Text is unretained and unbounded here by design (the
// lifecycle counts but never caps text bytes; incremental encoders forward
// without buffering).
package protocol

import (
	"encoding/json"
	"fmt"
	"strings"
)

// ChatStreamDecoder decodes Chat SSE frames into canonical semantic events.
// It owns only upstream source state; it performs no downstream writes, holds
// no reader, spawns no goroutines, and enforces no destination policy. Use it
// with NewSSEFrameReader and TranslateStream.
type ChatStreamDecoder struct {
	lim Limits

	started bool
	respID  string
	model   string

	textOpen bool

	sawFinish bool
	finish    Finish

	hasUsage bool
	usage    ResponseUsage

	done bool

	slots map[int]*chatStreamSlot
	// order records first-seen source indices so emission never depends on
	// Go map iteration order.
	order []int
	// totalArgs counts retained argument bytes across all slots.
	totalArgs int
	// blocks counts emitted BlockOpen events (text block + tool blocks).
	blocks int
}

// chatStreamSlot accumulates one Chat tool call keyed by source index.
// Argument bytes buffer under the Limits bounds (the decoder's only
// retention); pre-identity bytes flush once the block opens.
type chatStreamSlot struct {
	idx     int
	id      string
	name    string
	args    strings.Builder
	argsLen int
	emitted bool
}

// NewChatStreamDecoder creates the Chat source stream decoder for one
// generation.
func NewChatStreamDecoder(lim Limits) *ChatStreamDecoder {
	return &ChatStreamDecoder{lim: lim, slots: map[int]*chatStreamSlot{}}
}

// DecodeFrame decodes one typed SSE frame into semantic events in wire
// order. It returns promptly on [DONE] and never emits FailureEvent (all
// failures are *RouterError for the pipeline to finalize).
func (d *ChatStreamDecoder) DecodeFrame(frame Frame) ([]ResponseEvent, *RouterError) {
	if d.done {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream sent events after completion"}
	}
	data := frame.Data
	if data == "[DONE]" {
		return d.handleDone()
	}
	if data == "" {
		if frame.HasEvent {
			return nil, nil // event-only keepalive (e.g. ping)
		}
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	return d.handleChunk(data)
}

// Close validates trailing state after the source terminal. It performs
// no reads and returns no events: success was already emitted at [DONE].
func (d *ChatStreamDecoder) Close() ([]ResponseEvent, *RouterError) {
	if !d.done {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream ended without completion"}
	}
	return nil, nil
}

func chatStreamBad() *RouterError {
	return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
}

func chatStreamUnrep(what string) *RouterError {
	return &RouterError{Status: 502, Code: CodeUpstreamBad,
		Msg: fmt.Sprintf("Upstream response feature %q has no representation", what)}
}

// handleDone validates the Chat terminal: finish and authoritative usage must
// both have arrived, every tool identity must be complete with exact JSON
// arguments, and then the closing events emit in first-seen order.
func (d *ChatStreamDecoder) handleDone() ([]ResponseEvent, *RouterError) {
	if !d.sawFinish {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream ended without completion"}
	}
	if !d.hasUsage {
		return nil, chatStreamBad()
	}
	seenCalls := map[string]bool{}
	for _, idx := range d.order {
		slot := d.slots[idx]
		if !slot.emitted {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call is not valid JSON"}
		}
		if seenCalls[slot.id] {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned conflicting tool call identities"}
		}
		seenCalls[slot.id] = true
		raw := slot.args.String()
		if raw == "" {
			raw = "{}"
		}
		if _, rerr := CompactArgs(json.RawMessage(raw)); rerr != nil {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call is not valid JSON"}
		}
	}
	var evs []ResponseEvent
	if d.textOpen {
		evs = append(evs, BlockClose{Item: "t0"})
		d.textOpen = false
	}
	for _, idx := range d.order {
		evs = append(evs, BlockClose{Item: chatStreamToolItem(idx)})
	}
	evs = append(evs, UsageEvent{Usage: d.usage})
	complete, rerr := NewCompletionEvent(d.finish)
	if rerr != nil {
		return nil, rerr
	}
	evs = append(evs, complete)
	d.done = true
	return evs, nil
}

// chatStreamToolItem maps a source tool index to a stable ItemID. The index
// stays visible so sparse/parallel arrivals keep explicit order; targets own
// any reordering.
func chatStreamToolItem(idx int) ItemID {
	return ItemID(fmt.Sprintf("c%d", idx))
}

// handleChunk validates one non-[DONE] SSE data payload and returns its
// semantic events in wire order.
func (d *ChatStreamDecoder) handleChunk(data string) ([]ResponseEvent, *RouterError) {
	var chunk map[string]json.RawMessage
	if err := json.Unmarshal([]byte(data), &chunk); err != nil || chunk == nil {
		return nil, chatStreamBad()
	}
	if rawErr, ok := chunk["error"]; ok && !isNull(rawErr) {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream reported an error"}
	}
	for k := range chunk {
		switch k {
		case "id", "object", "created", "model", "choices", "usage", "system_fingerprint", "service_tier":
		default:
			return nil, chatStreamUnrep("chunk." + k)
		}
	}
	var evs []ResponseEvent
	if rerr := d.observeEnvelope(chunk); rerr != nil {
		return nil, rerr
	}
	if !d.started {
		if d.respID == "" || d.model == "" {
			return nil, chatStreamBad()
		}
		evs = append(evs, ResponseStart{ID: ResponseID(d.respID), Model: d.model, Source: DialectChat})
		d.started = true
	}
	rawChoices, hasChoices := chunk["choices"]
	var choices []json.RawMessage
	if hasChoices && !isNull(rawChoices) {
		if err := json.Unmarshal(rawChoices, &choices); err != nil {
			return nil, chatStreamBad()
		}
	}
	rawUsage, hasUsage := chunk["usage"]
	if len(choices) > 1 {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned multiple choices with no representation"}
	}
	if len(choices) == 0 {
		if !hasUsage || isNull(rawUsage) {
			return nil, chatStreamBad()
		}
		if rerr := d.handleUsage(rawUsage); rerr != nil {
			return nil, rerr
		}
		return evs, nil
	}
	choiceEvs, rerr := d.handleChoice(choices[0])
	if rerr != nil {
		return nil, rerr
	}
	evs = append(evs, choiceEvs...)
	if hasUsage && !isNull(rawUsage) {
		if rerr := d.handleUsage(rawUsage); rerr != nil {
			return nil, rerr
		}
	}
	return evs, nil
}

// observeEnvelope type-checks known envelope members and tracks id/model
// stability. Empty id/model fragments are ignored (legacy skip policy);
// differing non-empty values conflict.
func (d *ChatStreamDecoder) observeEnvelope(top map[string]json.RawMessage) *RouterError {
	if rawID, ok := top["id"]; ok && !isNull(rawID) {
		var id string
		if err := json.Unmarshal(rawID, &id); err != nil {
			return chatStreamBad()
		}
		if id != "" {
			if !validOpaqueID(id) {
				return chatStreamBad()
			}
			if len(id) > d.lim.MaxArgsChars {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
			if d.respID == "" {
				d.respID = id
			} else if d.respID != id {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned conflicting response identities"}
			}
		}
	}
	if rawModel, ok := top["model"]; ok && !isNull(rawModel) {
		var m string
		if err := json.Unmarshal(rawModel, &m); err != nil {
			return chatStreamBad()
		}
		if m != "" {
			if strings.TrimSpace(m) == "" {
				return chatStreamBad()
			}
			if d.model == "" {
				d.model = m
			} else if d.model != m {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned conflicting response identities"}
			}
		}
	}
	if rawObj, ok := top["object"]; ok && !isNull(rawObj) {
		var o string
		if err := json.Unmarshal(rawObj, &o); err != nil || o != "chat.completion.chunk" {
			return chatStreamBad()
		}
	}
	if rawCreated, ok := top["created"]; ok && !isNull(rawCreated) {
		if _, rerr := responseInt(rawCreated); rerr != nil {
			return chatStreamBad()
		}
	}
	for _, k := range []string{"system_fingerprint", "service_tier"} {
		if rawV, ok := top[k]; ok && !isNull(rawV) {
			var s string
			if err := json.Unmarshal(rawV, &s); err != nil {
				return chatStreamBad()
			}
		}
	}
	return nil
}

// handleUsage validates terminal accounting exactly once, after the finish
// marker. Buckets are carried with Chat provenance for the target gate; no
// target-specific refusal lives here.
func (d *ChatStreamDecoder) handleUsage(raw json.RawMessage) *RouterError {
	if !d.sawFinish {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream sent usage before completion"}
	}
	if d.hasUsage {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream sent duplicate usage"}
	}
	b, rerr := parseChatUsageBuckets(raw)
	if rerr != nil {
		return rerr
	}
	usage, rerr := NewTerminalUsage(DialectChat, b.prompt, b.completion, b.total)
	if rerr != nil {
		return rerr
	}
	usage.CacheCreation, usage.CacheRead = b.cacheWrite, b.cached
	usage.Reasoning = b.reasoning
	text, rerr := chatTextTotal(b)
	if rerr != nil {
		return rerr
	}
	usage.TextTokens = text
	if rerr := usage.ValidateAuthoritative(); rerr != nil {
		return rerr
	}
	d.usage = usage
	d.hasUsage = true
	return nil
}

// handleChoice validates one choices[0] entry and returns its content events.
// The finish marker, when present, is recorded but its CompletionEvent waits
// for authoritative usage and [DONE].
func (d *ChatStreamDecoder) handleChoice(raw json.RawMessage) ([]ResponseEvent, *RouterError) {
	var choice map[string]json.RawMessage
	if err := json.Unmarshal(raw, &choice); err != nil || choice == nil {
		return nil, chatStreamBad()
	}
	for k := range choice {
		switch k {
		case "index", "delta", "finish_reason", "logprobs":
		default:
			return nil, chatStreamUnrep("chunk.choices[0]." + k)
		}
	}
	if rawIdx, ok := choice["index"]; ok && !isNull(rawIdx) {
		idx, rerr := responseInt(rawIdx)
		if rerr != nil || idx != 0 {
			return nil, chatStreamBad()
		}
	}
	if rawLP, ok := choice["logprobs"]; ok && !isNull(rawLP) {
		return nil, chatStreamUnrep("chunk.choices[0].logprobs")
	}
	var finish *string
	if rawF, ok := choice["finish_reason"]; ok && !isNull(rawF) {
		var f string
		if err := json.Unmarshal(rawF, &f); err != nil {
			return nil, chatStreamBad()
		}
		finish = &f
	}
	rawDelta, ok := choice["delta"]
	if !ok || isNull(rawDelta) {
		if finish == nil {
			return nil, chatStreamBad()
		}
		if rerr := d.handleFinish(*finish); rerr != nil {
			return nil, rerr
		}
		return nil, nil
	}
	delta, rerr := chatStreamObject(rawDelta, "chunk.choices[0].delta", map[string]bool{
		"role": true, "content": true, "tool_calls": true, "refusal": true,
		"function_call": true, "audio": true,
	})
	if rerr != nil {
		return nil, rerr
	}
	if rawRole, ok := delta["role"]; ok && !isNull(rawRole) {
		var role string
		if err := json.Unmarshal(rawRole, &role); err != nil || role != "assistant" {
			return nil, chatStreamBad()
		}
	}
	if rawRef, ok := delta["refusal"]; ok && !isNull(rawRef) {
		var refusal string
		if err := json.Unmarshal(rawRef, &refusal); err != nil {
			return nil, chatStreamBad()
		}
		if refusal != "" {
			return nil, chatStreamUnrep("chunk.choices[0].delta.refusal")
		}
	}
	if rawFn, ok := delta["function_call"]; ok && !isNull(rawFn) {
		return nil, chatStreamUnrep("chunk.choices[0].delta.function_call")
	}
	if rawAudio, ok := delta["audio"]; ok && !isNull(rawAudio) {
		return nil, chatStreamUnrep("chunk.choices[0].delta.audio")
	}
	var evs []ResponseEvent
	if d.sawFinish {
		// Terminal content is closed: only empty deltas may follow; usage
		// arrives in its own chunk.
		for _, k := range []string{"content", "tool_calls"} {
			rawV, ok := delta[k]
			if !ok || isNull(rawV) {
				continue
			}
			if k == "content" {
				var s string
				if err := json.Unmarshal(rawV, &s); err != nil || s != "" {
					return nil, chatStreamBad()
				}
				continue
			}
			var arr []json.RawMessage
			if err := json.Unmarshal(rawV, &arr); err != nil || len(arr) > 0 {
				return nil, chatStreamBad()
			}
		}
	} else {
		if rawC, ok := delta["content"]; ok && !isNull(rawC) {
			var s string
			if err := json.Unmarshal(rawC, &s); err != nil {
				return nil, chatStreamBad()
			}
			if s != "" {
				ev, rerr := d.emitText(s)
				if rerr != nil {
					return nil, rerr
				}
				evs = append(evs, ev...)
			}
		}
		if rawTC, ok := delta["tool_calls"]; ok && !isNull(rawTC) {
			var arr []json.RawMessage
			if err := json.Unmarshal(rawTC, &arr); err != nil {
				return nil, chatStreamBad()
			}
			for _, traw := range arr {
				fevs, rerr := d.handleToolFragment(traw)
				if rerr != nil {
					return nil, rerr
				}
				evs = append(evs, fevs...)
			}
		}
	}
	if finish != nil {
		if rerr := d.handleFinish(*finish); rerr != nil {
			return nil, rerr
		}
	}
	return evs, nil
}

// chatStreamObject decodes a JSON object under an allowlist. Unknown members
// are unrepresentable (value-free source path); non-objects are malformed.
func chatStreamObject(raw json.RawMessage, what string, allowed map[string]bool) (map[string]json.RawMessage, *RouterError) {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		return nil, chatStreamBad()
	}
	for k := range obj {
		if !allowed[k] {
			return nil, chatStreamUnrep(what + "." + k)
		}
	}
	return obj, nil
}

// emitText opens the single text block on first content and appends the
// fragment. Text is never retained.
func (d *ChatStreamDecoder) emitText(s string) ([]ResponseEvent, *RouterError) {
	var evs []ResponseEvent
	if !d.textOpen {
		if d.blocks+1 > d.lim.MaxStreamBlocks {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream exceeds the content block bound"}
		}
		open, rerr := NewBlockOpen("t0", BlockText, "", "")
		if rerr != nil {
			return nil, rerr
		}
		evs = append(evs, open)
		d.textOpen = true
		d.blocks++
	}
	frag, rerr := NewTextFragment("t0", s)
	if rerr != nil {
		return nil, rerr
	}
	return append(evs, frag), nil
}

// handleToolFragment accumulates one tool_calls delta. BlockOpen emits only
// once id+name are complete; earlier argument bytes stay buffered under the
// args bounds and flush once identity resolves.
func (d *ChatStreamDecoder) handleToolFragment(raw json.RawMessage) ([]ResponseEvent, *RouterError) {
	entry, rerr := chatStreamObject(raw, "chunk.choices[0].delta.tool_calls", map[string]bool{
		"index": true, "id": true, "type": true, "function": true,
	})
	if rerr != nil {
		return nil, rerr
	}
	rawIdx, ok := entry["index"]
	if !ok || isNull(rawIdx) {
		return nil, chatStreamBad()
	}
	idx, rerr := streamIndex(rawIdx)
	if rerr != nil {
		return nil, chatStreamBad()
	}
	slot, ok := d.slots[idx]
	if !ok {
		if len(d.slots)+1 > d.lim.MaxToolCalls {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
		}
		slot = &chatStreamSlot{idx: idx}
		d.slots[idx] = slot
		d.order = append(d.order, idx)
	}
	if rawID, ok := entry["id"]; ok && !isNull(rawID) {
		var id string
		if err := json.Unmarshal(rawID, &id); err != nil {
			return nil, chatStreamBad()
		}
		if id != "" {
			if !validOpaqueID(id) {
				return nil, chatStreamBad()
			}
			if len(id) > d.lim.MaxArgsChars {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
			if slot.id == "" {
				slot.id = id
			} else if slot.id != id {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned conflicting tool call identities"}
			}
		}
	}
	var fragName, fragArgs string
	if rawFn, ok := entry["function"]; ok && !isNull(rawFn) {
		fn, rerr := chatStreamObject(rawFn, "chunk.choices[0].delta.tool_calls.function", map[string]bool{
			"name": true, "arguments": true,
		})
		if rerr != nil {
			return nil, rerr
		}
		if rawN, ok := fn["name"]; ok && !isNull(rawN) {
			if err := json.Unmarshal(rawN, &fragName); err != nil {
				return nil, chatStreamBad()
			}
		}
		if rawA, ok := fn["arguments"]; ok && !isNull(rawA) {
			if err := json.Unmarshal(rawA, &fragArgs); err != nil {
				return nil, chatStreamBad()
			}
		}
	}
	if rawT, ok := entry["type"]; ok && !isNull(rawT) {
		var typ string
		if err := json.Unmarshal(rawT, &typ); err != nil || (typ != "" && typ != "function") {
			return nil, chatStreamUnrep("chunk.choices[0].delta.tool_calls.type")
		}
	}
	if fragName != "" {
		// Fragmented names have no mapping: a differing name conflicts.
		if len(fragName) > d.lim.MaxArgsChars {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
		}
		if strings.TrimSpace(fragName) == "" {
			return nil, chatStreamBad()
		}
		if slot.name == "" {
			slot.name = fragName
		} else if slot.name != fragName {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned conflicting tool call identities"}
		}
	}
	var evs []ResponseEvent
	if fragArgs != "" {
		if slot.argsLen+len(fragArgs) > d.lim.MaxArgsChars ||
			d.totalArgs+len(fragArgs) > d.lim.MaxStreamArgsChars {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
		}
		slot.args.WriteString(fragArgs)
		slot.argsLen += len(fragArgs)
		d.totalArgs += len(fragArgs)
		if slot.emitted {
			frag, rerr := NewArgsFragment(chatStreamToolItem(idx), fragArgs)
			if rerr != nil {
				return nil, rerr
			}
			evs = append(evs, frag)
		}
	}
	if slot.id != "" && slot.name != "" && !slot.emitted {
		for _, otherIdx := range d.order {
			other := d.slots[otherIdx]
			if other != slot && other.emitted && other.id == slot.id {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned conflicting tool call identities"}
			}
		}
		if d.blocks+1 > d.lim.MaxStreamBlocks {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream exceeds the content block bound"}
		}
		open, rerr := NewBlockOpen(chatStreamToolItem(idx), BlockTool, CallID(slot.id), slot.name)
		if rerr != nil {
			return nil, rerr
		}
		evs = append(evs, open)
		slot.emitted = true
		d.blocks++
		if buffered := slot.args.String(); buffered != "" {
			frag, rerr := NewArgsFragment(chatStreamToolItem(idx), buffered)
			if rerr != nil {
				return nil, rerr
			}
			evs = append(evs, frag)
		}
	}
	return evs, nil
}

// handleFinish records the terminal finish marker exactly once. Tool blocks
// with incomplete identity are refused here (no guessed identities); argument
// JSON validates at [DONE].
func (d *ChatStreamDecoder) handleFinish(finish string) *RouterError {
	if d.sawFinish {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream sent a duplicate finish marker"}
	}
	var kind FinishKind
	switch finish {
	case "stop":
		kind = FinishStop
	case "length":
		kind = FinishLength
	case "content_filter":
		kind = FinishContentFilter
	case "tool_calls":
		kind = FinishToolCalls
	default:
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no representation", finish)}
	}
	d.sawFinish = true
	d.finish = Finish{Kind: kind, Raw: finish}
	for _, idx := range d.order {
		if !d.slots[idx].emitted {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call is not valid JSON"}
		}
	}
	return nil
}
