// Responses -> Gemini streaming: bounded incremental event/state machine
// shared by the SSE and JSON-array framings.
//
// Upstream (Responses named SSE): response.created/in_progress,
// response.output_item.added, response.content_part.added,
// response.output_text.delta, response.output_text.done,
// response.function_call_arguments.delta,
// response.function_call_arguments.done, response.content_part.done,
// response.output_item.done, and one terminal response.completed or
// response.incomplete carrying the full response with authoritative
// usage. response.failed and error events are failures. Every other
// semantic event (refusal, reasoning, audio/image, service tools,
// annotations, logprobs, namespaces, async calls) fails closed.
//
// Downstream (Gemini): a sequence of GenerateContentResponse objects —
// as SSE `data: {...}` frames with no [DONE] marker, or as one JSON
// array written incrementally (`[` object (` ,` object)* `]`, never a
// whole-generation buffer). Each object carries candidates[0] with
// content/parts, index 0 and (on the terminal object only)
// finishReason, plus modelVersion, the stable responseId and (terminal
// only) usageMetadata. Thought parts and provider-private signatures
// are never fabricated: only text and complete functionCall parts are
// emitted.
//
// State machine: text deltas flush downstream immediately; only
// bounded hash/length counters are retained for terminal consistency,
// never full text. Tool fragments accumulate under the Limits bounds
// (1 MiB per call, 8 MiB combined text+args, 1024 calls/blocks, 8 MiB
// frames) and each complete validated functionCall is held until all
// preceding output items are closed, then emitted in output-index order
// once the barrier clears (arrival order never implies logical order);
// the terminal object carries only previously unemitted parts (empty
// when all text/tools already streamed) plus the mapped finishReason
// and authoritative usage. done events must hash-match the streamed
// deltas; the terminal output must agree with the done payloads.
// The terminal object is written only after the terminal event with
// authoritative usage. A stream missing done markers, sending
// usage-free terminals, duplicating markers, sending content after
// completion, or ending at EOF cannot close successfully and never
// manufactures STOP.
// Midstream failures are sanitized 502s with no success marker; a
// downstream write failure stops upstream reads immediately. A valid
// terminal returns promptly without requiring EOF.
//
// Ordering policy (small typed emission state, no whole-generation
// buffering): a completed tool (output_item.done) does not emit until
// every preceding output_index block is item-done; once the barrier
// clears, all newly ready tools emit together in index order. A text
// item.done never emits text itself but may unblock higher-index tools.
// A higher-index text delta arriving while a lower-index tool remains
// unemitted (open or held) is an unrepresentable interleaving: emitting
// the text first would reorder [tool, text] into [text, tool] downstream,
// so the stream fails closed with 502 before any reordered emission,
// never guessing. Adding an unseen lower output_index after a higher
// index has already emitted downstream is an index regression and fails
// closed. Both framings (SSE and JSON-array) share this core policy.
//
// Source contracts: GenerateContentResponse/usageMetadata
// (https://ai.google.dev/api/generate-content) and the Responses
// streaming event contract
// (https://developers.openai.com/api/reference/resources/responses/methods/create).
package protocol

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"hash"
	"io"
	"strings"
)

// ResponsesToGeminiSSETranslator converts a Responses SSE stream into
// Gemini SSE `data:` frames with no [DONE] terminator, enforcing the
// typed stream state machine and all buffer bounds documented above.
type ResponsesToGeminiSSETranslator struct {
	PublicModel string
	Limits      Limits

	core r2gStream
}

// Translate reads Responses SSE from r and writes Gemini SSE frames to w,
// calling flush after each frame. It returns nil promptly after a complete
// terminal sequence; EOF is not required after the protocol terminal. Any
// truncation, missing usage, unfinished tool identity, invalid terminal
// consistency, duplicate markers, or unrepresentable event is an error.
func (t *ResponsesToGeminiSSETranslator) Translate(r io.Reader, w io.Writer, flush func()) *RouterError {
	t.core.reset(t.PublicModel, t.Limits)
	br := bufio.NewReaderSize(r, 64*1024)
	var eventName string
	var dataLines []string
	emit := func() *RouterError {
		evName := eventName
		data := strings.Join(dataLines, "\n")
		eventName = ""
		dataLines = nil
		t.core.frameBytes = 0
		return t.handlePayload(evName, data, w, flush)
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
				if t.core.done {
					return nil
				}
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream ended without completion"}
			}
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: err.Error()}
		}
		t.core.frameBytes += len(line) + 1
		if t.core.frameBytes > t.Limits.MaxFrameBytes {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream SSE frame exceeds the size bound"}
		}
		if line == "" {
			if eventName == "" && len(dataLines) == 0 {
				t.core.frameBytes = 0
				continue
			}
			if rerr := emit(); rerr != nil {
				return rerr
			}
			if t.core.done {
				return nil
			}
			continue
		}
		if strings.HasPrefix(line, ":") {
			continue // SSE comment / keepalive
		}
		name, value, _ := strings.Cut(line, ":")
		value = strings.TrimPrefix(value, " ")
		switch name {
		case "event":
			eventName = value
		case "data":
			dataLines = append(dataLines, value)
		default:
			// Unknown SSE field names are framing, not semantics; ignore.
		}
	}
}

func (t *ResponsesToGeminiSSETranslator) writeFrame(w io.Writer, flush func(), payload map[string]any) *RouterError {
	data, err := json.Marshal(payload)
	if err != nil {
		return &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream event"}
	}
	framed := len("data: ") + len(data) + len("\n\n")
	if framed > t.core.lim.MaxFrameBytes {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream frame exceeds the size bound"}
	}
	var buf bytes.Buffer
	buf.WriteString("data: ")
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

func (t *ResponsesToGeminiSSETranslator) handlePayload(evName, data string, w io.Writer, flush func()) *RouterError {
	immediate, terminal, rerr := t.core.handleFrame(evName, data)
	if rerr != nil {
		return rerr
	}
	if len(immediate) > 0 {
		return t.writeFrame(w, flush, t.core.frame(immediate, false, "", nil))
	}
	if terminal != nil {
		return t.writeFrame(w, flush, terminal)
	}
	return nil
}

// --- shared upstream state machine (also used by the JSON-array path) ---

// r2gBlock is one in-flight Responses output item mapped onto Gemini parts.
type r2gBlock struct {
	kind   string // "text" | "tool"
	itemID string
	outIdx int
	hash   hash.Hash // streamed deltas (text bytes or args bytes)
	length int       // streamed delta bytes
	// tool identity and bounded complete-args accumulation
	callID string
	name   string
	args   strings.Builder
	// done markers and terminal consistency (hash+length only, no text retention)
	textDoneSeen bool
	textDoneLen  int
	argsDoneSeen bool
	argsDoneHash []byte
	argsDoneLen  int
	partDone     bool
	itemDone     bool
	doneStatus   string
	emitted      bool // part already emitted downstream (deltas or tool done)
	malformed    bool // model bad args/name: omit, terminal maps MALFORMED
	// pendingCompact holds the validated compacted args for a completed
	// tool awaiting barrier clearance (nil until itemDone validates).
	pendingCompact []byte
}

// r2gStream is the shared Responses-upstream parse state. Text deltas are
// returned for immediate downstream emission; only hash/length counters
// are retained. Tool fragments buffer here until validated, then emit
// in output-index order once all preceding items close; the terminal
// validates and renders only previously unemitted parts.
type r2gStream struct {
	publicModel string
	lim         Limits
	responseID  string
	sawCreated  bool
	malformed   bool
	blocks      map[int]*r2gBlock // by output_index
	byItem      map[string]*r2gBlock
	byCall      map[string]*r2gBlock
	totalArgs   int // text + args bytes under MaxStreamArgsChars
	frameBytes  int
	done        bool
	lastSeq     int64
	hasSeq      bool
	// Ordered-emission watermark: highest output_index already flushed
	// downstream via immediate deltas or tool frames. Any unseen lower
	// index added afterwards is an index regression and fails closed.
	maxEmitted int
	hasEmitted bool
}

func (s *r2gStream) reset(publicModel string, lim Limits) {
	s.publicModel = publicModel
	s.lim = lim
	s.responseID = ""
	s.sawCreated = false
	s.malformed = false
	s.blocks = map[int]*r2gBlock{}
	s.byItem = map[string]*r2gBlock{}
	s.byCall = map[string]*r2gBlock{}
	s.totalArgs = 0
	s.frameBytes = 0
	s.done = false
	s.lastSeq = -1
	s.hasSeq = false
	s.maxEmitted = 0
	s.hasEmitted = false
}

// markEmitted records that output_index idx has flushed downstream.
func (s *r2gStream) markEmitted(idx int) {
	if !s.hasEmitted || idx > s.maxEmitted {
		s.maxEmitted = idx
		s.hasEmitted = true
	}
}

// sortedR2GIndices returns block output indices in ascending order.
func (s *r2gStream) sortedR2GIndices() []int {
	indices := make([]int, 0, len(s.blocks))
	for idx := range s.blocks {
		indices = append(indices, idx)
	}
	for i := 1; i < len(indices); i++ {
		for j := i; j > 0 && indices[j] < indices[j-1]; j-- {
			indices[j], indices[j-1] = indices[j-1], indices[j]
		}
	}
	return indices
}

// r2gToolPart renders one validated tool block as a Gemini functionCall part.
// The caller must have verified argsDone/itemDone consistency; malformed or
// already-emitted blocks never reach here.
func (s *r2gStream) r2gToolPart(b *r2gBlock, compacted []byte) map[string]any {
	args := json.RawMessage("{}")
	if compacted != nil {
		args = json.RawMessage(compacted)
	}
	call := map[string]any{"name": b.name, "args": args}
	if b.callID != "" {
		call["id"] = b.callID
	}
	return map[string]any{"functionCall": call}
}

// tryEmitReadyTools emits completed tools whose barrier has cleared: every
// preceding output_index block (any kind) is item-done. Ready tools emit
// together in ascending index order. A preceding open item blocks all later
// tools; a malformed (omitted) but closed tool never blocks. Emitted blocks
// are marked to enforce the no-regression watermark.
func (s *r2gStream) tryEmitReadyTools() []any {
	var out []any
	for _, idx := range s.sortedR2GIndices() {
		b := s.blocks[idx]
		if b == nil {
			// Nil hole cannot happen (duplicate/add guards), but never panic:
			// treat as a closed barrier gap and keep scanning.
			continue
		}
		if !b.itemDone {
			// This open item blocks itself and every higher index.
			break
		}
		if b.kind != "tool" {
			continue
		}
		if b.malformed || b.emitted {
			continue
		}
		// Item-done carries the full validated args in pendingCompact when
		// present; otherwise fall back to accumulated fragments (empty
		// defaults to "{}"). Hold only when neither source has produced
		// args and no pending compact exists.
		compacted := b.pendingCompact
		if compacted == nil {
			// Fall back to accumulated fragments compacted under bound.
			// json.Compact never expands, so the prechecked bound holds.
			raw := b.args.String()
			if raw == "" {
				raw = "{}"
			}
			var buf bytes.Buffer
			if err := json.Compact(&buf, []byte(raw)); err != nil {
				continue
			}
			compacted = append([]byte(nil), buf.Bytes()...)
		}
		out = append(out, s.r2gToolPart(b, compacted))
		b.emitted = true
		s.markEmitted(idx)
	}
	return out
}

// lowerToolBlocksText reports whether a text delta for output_index idx
// would reorder past an unemitted lower-index tool. Omitted (malformed and
// closed) tools never block; already-emitted tools never block.
func (s *r2gStream) lowerToolBlocksText(idx int) bool {
	for j, b := range s.blocks {
		if j >= idx || b == nil {
			continue
		}
		if b.kind != "tool" {
			continue
		}
		if b.emitted {
			continue
		}
		if b.malformed && b.itemDone {
			continue
		}
		return true
	}
	return false
}

// frame renders one Gemini GenerateContentResponse object. parts are the
// text or functionCall parts for this object; final adds the finishReason
// and the authoritative usageMetadata.
func (s *r2gStream) frame(parts []any, final bool, finishReason string, usage map[string]any) map[string]any {
	if parts == nil {
		parts = []any{}
	}
	candidate := map[string]any{
		"content": map[string]any{"role": "model", "parts": parts},
		"index":   0,
	}
	if final {
		candidate["finishReason"] = finishReason
	}
	out := map[string]any{
		"candidates":   []any{candidate},
		"modelVersion": s.publicModel,
	}
	if s.responseID != "" {
		out["responseId"] = s.responseID
	}
	if final && usage != nil {
		out["usageMetadata"] = usage
	}
	return out
}

// handleFrame processes one upstream SSE frame (event name + data payload).
// It returns immediate parts for downstream emission (text deltas and
// complete validated functionCalls), or the terminal object at the
// protocol terminal (both nil for bookkeeping frames).
func (s *r2gStream) handleFrame(evName, data string) ([]any, map[string]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if data == "[DONE]" {
		// The Responses terminal is response.completed/incomplete, never
		// [DONE]: an upstream DONE without a valid terminal is a truncation.
		return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream ended without completion"}
	}
	var body map[string]json.RawMessage
	if err := json.Unmarshal([]byte(data), &body); err != nil || body == nil {
		return nil, nil, bad
	}
	rawT, hasType := body["type"]
	var typ string
	if hasType && !isNull(rawT) {
		if err := json.Unmarshal(rawT, &typ); err != nil || typ == "" {
			// Supplied malformed type cannot fall back to the event name.
			return nil, nil, bad
		}
	}
	if evName != "" && typ != "" && evName != typ {
		return nil, nil, bad
	}
	if typ == "" {
		typ = evName
	}
	if typ == "" {
		return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream event is missing its event name"}
	}
	if s.done {
		return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent events after completion"}
	}
	switch typ {
	case "response.created":
		return nil, nil, s.onCreated(body)
	case "response.in_progress":
		return nil, nil, s.onProgress(body)
	case "response.output_item.added":
		return nil, nil, s.onItemAdded(body)
	case "response.content_part.added":
		return nil, nil, s.onPartAdded(body)
	case "response.output_text.delta":
		return s.onTextDelta(body)
	case "response.function_call_arguments.delta":
		return nil, nil, s.onArgsDelta(body)
	case "response.output_text.done":
		return nil, nil, s.onTextDone(body)
	case "response.function_call_arguments.done":
		return nil, nil, s.onArgsDone(body)
	case "response.content_part.done":
		return nil, nil, s.onPartDone(body)
	case "response.output_item.done":
		return s.onItemDone(body)
	case "response.completed":
		return s.onTerminal(body, "completed")
	case "response.incomplete":
		return s.onTerminal(body, "incomplete")
	case "response.failed", "error":
		return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream reported an error"}
	default:
		return nil, nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stream event %q has no Gemini representation", typ)}
	}
}

func (s *r2gStream) requireCreated() *RouterError {
	if !s.sawCreated {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent content before response.created"}
	}
	return nil
}

// checkSequence enforces strictly increasing sequence_number when present.
// Absent or null sequence numbers are allowed for senders that omit them.
func (s *r2gStream) checkSequence(body map[string]json.RawMessage) *RouterError {
	raw, ok := body["sequence_number"]
	if !ok || isNull(raw) {
		return nil
	}
	lit := strings.TrimSpace(string(raw))
	if lit == "" {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	for i := 0; i < len(lit); i++ {
		if lit[i] < '0' || lit[i] > '9' {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
	}
	var n json.Number
	if err := json.Unmarshal(raw, &n); err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	v, err := n.Int64()
	if err != nil || v < 0 {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if s.hasSeq && v <= s.lastSeq {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sequence is out of order"}
	}
	s.lastSeq = v
	s.hasSeq = true
	return nil
}

func (s *r2gStream) outputIndex(body map[string]json.RawMessage) (int, *RouterError) {
	rawIdx, ok := body["output_index"]
	if !ok || isNull(rawIdx) {
		return 0, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	return streamIndex(rawIdx)
}

func (s *r2gStream) onItemAdded(body map[string]json.RawMessage) *RouterError {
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
	}, "response.output_item.added"); rerr != nil {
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
		if _, dup := s.byItem[itemID]; dup {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting response item identities"}
		}
	}
	if _, dup := s.blocks[outIdx]; dup {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
	}
	// Index regression: an unseen lower output_index added after a higher
	// index already emitted downstream would reorder. Fail closed instead
	// of guessing; nil holes never panic (map lookup above).
	if s.hasEmitted && outIdx <= s.maxEmitted {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
	}
	switch itype {
	case "message":
		if _, rerr := c2gemStrictObject(rawItem, map[string]bool{
			"type": true, "id": true, "status": true, "role": true, "content": true,
		}, "response.output_item.added.item"); rerr != nil {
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
		b := &r2gBlock{kind: "text", itemID: itemID, outIdx: outIdx, hash: sha256.New()}
		s.blocks[outIdx] = b
		if itemID != "" {
			s.byItem[itemID] = b
		}
	case "function_call":
		if _, rerr := c2gemStrictObject(rawItem, map[string]bool{
			"type": true, "id": true, "call_id": true, "name": true,
			"arguments": true, "status": true, "namespace": true,
			"caller": true, "async": true,
		}, "response.output_item.added.item"); rerr != nil {
			return rerr
		}
		for _, k := range []string{"namespace", "caller"} {
			if rawV, ok := item[k]; ok && !isNull(rawV) {
				return unrepresentable("response.output_item.added.item." + k)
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
		if err := validateCallID(callID, s.lim); err != nil {
			return bad
		}
		if rawN, ok := item["name"]; !ok || json.Unmarshal(rawN, &name) != nil || strings.TrimSpace(name) == "" {
			return bad
		}
		if err := validateToolName(name); err != nil {
			return bad
		}
		if _, dup := s.byCall[callID]; dup {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting tool call identities"}
		}
		if rawArgs, ok := item["arguments"]; ok && !isNull(rawArgs) {
			var as string
			if err := json.Unmarshal(rawArgs, &as); err != nil || as != "" {
				return bad
			}
		}
		b := &r2gBlock{kind: "tool", itemID: itemID, outIdx: outIdx, callID: callID, name: name, hash: sha256.New()}
		s.blocks[outIdx] = b
		if itemID != "" {
			s.byItem[itemID] = b
		}
		s.byCall[callID] = b
		if len(s.byCall) > s.lim.MaxToolCalls {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
		}
	default:
		return unrepresentable("response.output_item.added.item.type")
	}
	if len(s.blocks) > s.lim.MaxStreamBlocks {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream exceeds the content block bound"}
	}
	return nil
}

func (s *r2gStream) findBlock(itemID string, outIdx int) *r2gBlock {
	if itemID != "" {
		if b, ok := s.byItem[itemID]; ok {
			if b.outIdx == outIdx {
				return b
			}
			return nil
		}
	}
	for _, b := range s.blocks {
		if b.outIdx == outIdx && (itemID == "" || b.itemID == itemID || b.itemID == "") {
			return b
		}
	}
	return nil
}

func (s *r2gStream) onPartAdded(body map[string]json.RawMessage) *RouterError {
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
	}, "response.content_part.added"); rerr != nil {
		return rerr
	}
	if rerr := s.checkSequence(body); rerr != nil {
		return rerr
	}
	outIdx, rerr := s.outputIndex(body)
	if rerr != nil {
		return rerr
	}
	rawPart, ok := body["part"]
	if !ok || isNull(rawPart) {
		return bad
	}
	part, rerr := c2gemStrictObject(rawPart, map[string]bool{
		"type": true, "text": true, "annotations": true, "logprobs": true, "refusal": true,
	}, "response.content_part.added.part")
	if rerr != nil {
		return rerr
	}
	var ptype string
	if rawT, ok := part["type"]; !ok || json.Unmarshal(rawT, &ptype) != nil || ptype != "output_text" {
		return unrepresentable("response.content_part.added.part.type")
	}
	if rawT, ok := part["text"]; ok && !isNull(rawT) {
		var t string
		if err := json.Unmarshal(rawT, &t); err != nil || t != "" {
			return bad
		}
	}
	if rawAnn, ok := part["annotations"]; ok && !isNull(rawAnn) {
		var anns []json.RawMessage
		if err := json.Unmarshal(rawAnn, &anns); err != nil || len(anns) > 0 {
			return unrepresentable("response.content_part.added.part.annotations")
		}
	}
	if rawLP, ok := part["logprobs"]; ok && !isNull(rawLP) {
		var lps []json.RawMessage
		if err := json.Unmarshal(rawLP, &lps); err != nil || len(lps) > 0 {
			return unrepresentable("response.content_part.added.part.logprobs")
		}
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
	if itemID != "" && b.itemID != "" && itemID != b.itemID {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
	}
	if b.itemDone {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream sent content after completion"}
	}
	return nil
}
