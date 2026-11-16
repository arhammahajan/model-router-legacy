// Shared target stream encoder: canonical ResponseEvent -> Anthropic SSE.
//
// AnthropicEventEncoder is source-neutral: it never parses source JSON,
// never calls pair translators, never constructs Chat JSON, and never
// maps semantic IR. It encodes lifecycle-validated ResponseEvents in
// order, owning only downstream framing (commitment, Anthropic block
// index mapping, message_start/message_delta/message_stop framing).
// Every Chat source stream selects it via TranslateStream with
// DialectChat; other sources will select the same encoder later.
//
// Wire contract (proven by the replaced ChatToAnthropicSSETranslator):
//   - message_start carries the public model and a zero usage
//     placeholder (Chat prompt totals arrive only in the terminal
//     chunk). When ResponseStart.InitialUsage is present (future
//     sources), its prompt/completion totals are preserved via the
//     shared Anthropic accounting instead of the placeholder.
//   - Text and tool fragments forward immediately; nothing is retained.
//   - Target block indices are monotonic emission order (0, 1, ...),
//     unique and stable; ItemIDs are never parsed.
//   - Tool names enforce the shared 1..64 grammar at encode (target
//     policy); call/response/item IDs stay opaque and are never run
//     through the name grammar.
//   - Terminal usage arrives late: message_delta carries the
//     authoritative totals with input = prompt - cache shares (shared
//     anthropicResponseUsage), never underreported zeros.
//   - MalformedToolEvent and unrepresentable usage/finish are semantic
//     refusals (EncodeError WriteFailed=false): the pipeline Aborts
//     with exactly one sanitized native event:error when committed,
//     never a message_stop.
//   - Downstream write/flush failures are EncodeError WriteFailed=true:
//     no Abort write follows, state is sticky, and the pipeline stops
//     reading upstream.
//   - Every encoded SSE frame (including deltas) is bounded by
//     lim.MaxFrameBytes on its full encoded bytes. Argument bytes are
//     bounded upstream (decoder + lifecycle); this encoder adds no text
//     retention and no extra text cap.
package protocol

import (
	"bytes"
	"encoding/json"
	"io"
	"sort"
)

// AnthropicEventEncoder encodes semantic stream events as Anthropic
// Messages SSE. Use one per generation with NewSSEFrameReader,
// a source StreamDecoder, and TranslateStream.
type AnthropicEventEncoder struct {
	publicModel string
	lim         Limits

	msgID     string
	committed bool
	aborted   bool
	writeFail bool

	started bool
	source  Dialect
	respID  ResponseID
	model   string
	initial *ResponseUsage

	nextIndex int
	anthIdx   map[ItemID]int
	kinds     map[ItemID]BlockKind
	toolName  map[ItemID]string
	toolCall  map[ItemID]CallID

	malformed int
	usage     *ResponseUsage
	finish    *Finish
}

// NewAnthropicEventEncoder creates the Anthropic target stream encoder
// for one generation. Public model stamps message_start; lim bounds
// encoded frames.
func NewAnthropicEventEncoder(publicModel string, lim Limits) *AnthropicEventEncoder {
	return &AnthropicEventEncoder{
		publicModel: publicModel,
		lim:         lim,
		msgID:       newAnthropicMessageID(),
		anthIdx:     map[ItemID]int{},
		kinds:       map[ItemID]BlockKind{},
		toolName:    map[ItemID]string{},
		toolCall:    map[ItemID]CallID{},
	}
}

// Committed reports whether downstream output was committed.
func (e *AnthropicEventEncoder) Committed() bool { return e.committed }

// Abort emits one sanitized native event:error after commitment, or is
// a no-op before commitment, after a writer failure, or when called
// twice. It never emits a success terminal.
func (e *AnthropicEventEncoder) Abort(w io.Writer, flush func()) {
	if !e.committed || e.aborted || e.writeFail {
		return
	}
	e.aborted = true
	payload := map[string]any{
		"type":  "error",
		"error": map[string]any{"type": "api_error", "message": "Upstream stream reported an error"},
	}
	data, err := json.Marshal(payload)
	if err != nil {
		return
	}
	var buf bytes.Buffer
	buf.WriteString("event: error\n")
	buf.WriteString("data: ")
	buf.Write(data)
	buf.WriteString("\n\n")
	if buf.Len() > e.lim.MaxFrameBytes {
		return
	}
	_, _ = w.Write(buf.Bytes())
	if flush != nil {
		flush()
	}
}

// Encode encodes one lifecycle-validated event. Events must arrive in
// lifecycle order.
func (e *AnthropicEventEncoder) Encode(w io.Writer, flush func(), ev ResponseEvent) *EncodeError {
	if e.writeFail {
		return &EncodeError{Err: &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}, WriteFailed: true}
	}
	switch v := ev.(type) {
	case ResponseStart:
		e.source = v.Source
		e.respID = v.ID
		e.model = v.Model
		e.initial = v.InitialUsage
		return nil
	case BlockOpen:
		return e.encodeBlockOpen(w, flush, v)
	case TextFragment:
		return e.encodeTextDelta(w, flush, v)
	case ArgsFragment:
		return e.encodeArgsDelta(w, flush, v)
	case BlockClose:
		return e.encodeBlockStop(w, flush, v)
	case MalformedToolEvent:
		e.malformed++
		return &EncodeError{Err: &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: `Upstream response feature "response.choices[0].message.tool_calls" has no Anthropic representation`}, WriteFailed: false}
	case UsageEvent:
		if !v.Terminal() {
			return nil
		}
		cp := v.Usage
		e.usage = &cp
		return nil
	case CompletionEvent:
		return e.encodeCompletion(w, flush, v)
	case FailureEvent:
		// The pipeline centralizes failure output in fail() and never
		// passes FailureEvent to Encode. Defensive refusal only.
		return &EncodeError{Err: &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream reported an error"}, WriteFailed: false}
	default:
		return &EncodeError{Err: &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}, WriteFailed: false}
	}
}

func anthropicEncodeFail(msg string) *EncodeError {
	return &EncodeError{Err: &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: msg}, WriteFailed: false}
}

func (e *AnthropicEventEncoder) writeFrame(w io.Writer, flush func(), name string, payload map[string]any) *EncodeError {
	data, err := json.Marshal(payload)
	if err != nil {
		return &EncodeError{Err: &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream event"}, WriteFailed: false}
	}
	var buf bytes.Buffer
	buf.WriteString("event: ")
	buf.WriteString(name)
	buf.WriteString("\ndata: ")
	buf.Write(data)
	buf.WriteString("\n\n")
	if buf.Len() > e.lim.MaxFrameBytes {
		return &EncodeError{Err: &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream SSE frame exceeds the size bound"}, WriteFailed: false}
	}
	if _, err := w.Write(buf.Bytes()); err != nil {
		e.writeFail = true
		return &EncodeError{Err: &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}, WriteFailed: true}
	}
	e.committed = true
	if flush != nil {
		flush()
	}
	return nil
}

// startUsage renders message_start accounting: preserved initial totals
// via the shared Anthropic mapping when the source supplied them, else
// the explicit zero placeholder (Chat: prompt totals arrive only at the
// terminal chunk).
func (e *AnthropicEventEncoder) startUsage() map[string]any {
	if e.initial != nil && e.initial.Prompt != nil && e.initial.Completion != nil {
		prompt, completion := *e.initial.Prompt, *e.initial.Completion
		creation, cached := 0, 0
		if e.initial.CacheCreation != nil {
			creation = *e.initial.CacheCreation
		}
		if e.initial.CacheRead != nil {
			cached = *e.initial.CacheRead
		}
		if prompt >= 0 && completion >= 0 && creation >= 0 && cached >= 0 &&
			creation <= prompt && cached <= prompt {
			if sum := creation + cached; sum >= creation && sum >= cached && sum <= prompt {
				usage := map[string]any{"input_tokens": prompt - sum, "output_tokens": completion}
				if creation > 0 {
					usage["cache_creation_input_tokens"] = creation
				}
				if cached > 0 {
					usage["cache_read_input_tokens"] = cached
				}
				return usage
			}
		}
	}
	return map[string]any{"input_tokens": 0, "output_tokens": 0}
}

func (e *AnthropicEventEncoder) ensureStarted(w io.Writer, flush func()) *EncodeError {
	if e.started {
		return nil
	}
	e.started = true
	return e.writeFrame(w, flush, "message_start", map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id": e.msgID, "type": "message", "role": "assistant",
			"model": e.publicModel, "content": []any{},
			"stop_reason": nil, "stop_sequence": nil,
			"usage": e.startUsage(),
		},
	})
}

func (e *AnthropicEventEncoder) encodeBlockOpen(w io.Writer, flush func(), open BlockOpen) *EncodeError {
	if _, dup := e.anthIdx[open.Item]; dup {
		return anthropicEncodeFail("Upstream opened a duplicate response block")
	}
	switch open.Kind {
	case BlockText, BlockRefusal:
		if open.Call != "" || open.Name != "" {
			return anthropicEncodeFail("Upstream text block carries a tool identity")
		}
	case BlockTool:
		if open.Call == "" || open.Name == "" {
			return anthropicEncodeFail("Upstream tool call is missing its identity")
		}
		if err := validateToolName(open.Name); err != nil {
			return anthropicEncodeFail("Upstream returned an invalid response")
		}
	default:
		return anthropicEncodeFail("Upstream response block has no representation")
	}
	if rerr := e.ensureStarted(w, flush); rerr != nil {
		return rerr
	}
	idx := e.nextIndex
	e.nextIndex++
	e.anthIdx[open.Item] = idx
	e.kinds[open.Item] = open.Kind
	if open.Kind == BlockTool {
		e.toolName[open.Item] = open.Name
		e.toolCall[open.Item] = open.Call
	}
	var block map[string]any
	if open.Kind == BlockTool {
		block = map[string]any{"type": "tool_use", "id": string(open.Call), "name": open.Name, "input": map[string]any{}}
	} else {
		block = map[string]any{"type": "text", "text": ""}
	}
	return e.writeFrame(w, flush, "content_block_start", map[string]any{
		"type": "content_block_start", "index": idx, "content_block": block,
	})
}

func (e *AnthropicEventEncoder) encodeTextDelta(w io.Writer, flush func(), frag TextFragment) *EncodeError {
	idx, ok := e.anthIdx[frag.Item]
	if !ok {
		return anthropicEncodeFail("Upstream sent a delta for a closed or unopened block")
	}
	kind, ok := e.kinds[frag.Item]
	if !ok || (kind != BlockText && kind != BlockRefusal) {
		return anthropicEncodeFail("Upstream sent a delta for a closed or unopened block")
	}
	return e.writeFrame(w, flush, "content_block_delta", map[string]any{
		"type": "content_block_delta", "index": idx,
		"delta": map[string]any{"type": "text_delta", "text": frag.Text},
	})
}

func (e *AnthropicEventEncoder) encodeArgsDelta(w io.Writer, flush func(), frag ArgsFragment) *EncodeError {
	idx, ok := e.anthIdx[frag.Item]
	if !ok {
		return anthropicEncodeFail("Upstream sent a delta for a closed or unopened block")
	}
	if kind, ok := e.kinds[frag.Item]; !ok || kind != BlockTool {
		return anthropicEncodeFail("Upstream sent a delta for a closed or unopened block")
	}
	return e.writeFrame(w, flush, "content_block_delta", map[string]any{
		"type": "content_block_delta", "index": idx,
		"delta": map[string]any{"type": "input_json_delta", "partial_json": frag.Fragment},
	})
}

func (e *AnthropicEventEncoder) encodeBlockStop(w io.Writer, flush func(), close BlockClose) *EncodeError {
	idx, ok := e.anthIdx[close.Item]
	if !ok {
		return anthropicEncodeFail("Upstream closed a block that was not open")
	}
	return e.writeFrame(w, flush, "content_block_stop", map[string]any{
		"type": "content_block_stop", "index": idx,
	})
}

// encodeCompletion validates the truthful event summary against the
// shared destination contract, then emits block stops, the authoritative
// message_delta, and message_stop. The summary reuses CheckRepresentable
// plus the shared stop/usage mapping; argument bytes are never inspected
// by the Anthropic gate, so tool items carry EmptyArgs placeholders
// while identities, kinds, usage, finish, and malformed counts are exact.
func (e *AnthropicEventEncoder) encodeCompletion(w io.Writer, flush func(), complete CompletionEvent) *EncodeError {
	if e.usage == nil {
		return anthropicEncodeFail("Upstream stream ended without authoritative usage")
	}
	items := make([]ResponseItem, 0, len(e.anthIdx))
	seenOrder := make([]ItemID, 0, len(e.anthIdx))
	for item := range e.anthIdx {
		seenOrder = append(seenOrder, item)
	}
	sort.Slice(seenOrder, func(i, j int) bool { return e.anthIdx[seenOrder[i]] < e.anthIdx[seenOrder[j]] })
	for _, item := range seenOrder {
		switch e.kinds[item] {
		case BlockText:
			items = append(items, TextItem{ID: item})
		case BlockRefusal:
			items = append(items, RefusalItem{ID: item})
		case BlockTool:
			items = append(items, ToolCallItem{ID: item, CallID: e.toolCall[item], Name: e.toolName[item], Arguments: EmptyArgs()})
		default:
			return anthropicEncodeFail("Upstream returned an invalid response")
		}
	}
	summary := Response{
		ID:             e.respID,
		Model:          e.model,
		Source:         e.source,
		Items:          items,
		Usage:          *e.usage,
		Finish:         complete.Finish,
		MalformedTools: e.malformed,
	}
	if rerr := CheckRepresentable(summary, DialectAnthropic); rerr != nil {
		return &EncodeError{Err: rerr, WriteFailed: false}
	}
	stop, rerr := anthropicResponseStop(summary)
	if rerr != nil {
		return &EncodeError{Err: rerr, WriteFailed: false}
	}
	usage, rerr := anthropicResponseUsage(summary)
	if rerr != nil {
		return &EncodeError{Err: rerr, WriteFailed: false}
	}
	if rerr := e.ensureStarted(w, flush); rerr != nil {
		return rerr
	}
	if len(seenOrder) == 0 {
		if rerr := e.writeFrame(w, flush, "content_block_start", map[string]any{
			"type": "content_block_start", "index": e.nextIndex,
			"content_block": map[string]any{"type": "text", "text": ""},
		}); rerr != nil {
			return rerr
		}
		seenOrder = append(seenOrder, "__empty__")
		e.anthIdx["__empty__"] = e.nextIndex
		e.nextIndex++
	}
	indices := make([]int, 0, len(seenOrder))
	for _, item := range seenOrder {
		indices = append(indices, e.anthIdx[item])
	}
	sort.Ints(indices)
	for _, idx := range indices {
		if rerr := e.writeFrame(w, flush, "content_block_stop", map[string]any{
			"type": "content_block_stop", "index": idx,
		}); rerr != nil {
			return rerr
		}
	}
	if rerr := e.writeFrame(w, flush, "message_delta", map[string]any{
		"type": "message_delta",
		"delta": map[string]any{
			"stop_reason": stop, "stop_sequence": nil,
		},
		"usage": usage,
	}); rerr != nil {
		return rerr
	}
	return e.writeFrame(w, flush, "message_stop", map[string]any{"type": "message_stop"})
}
