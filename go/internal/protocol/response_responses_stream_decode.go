// Responses source stream codec: one SSE decoder for the Responses row.
//
// ResponsesStreamDecoder validates the Responses SSE source ONCE,
// independently of destination, and emits canonical semantic events for the
// shared lifecycle (ResponseLifecycle) and the single pipeline
// (TranslateStream). It performs no downstream writes, mints no downstream
// IDs, and enforces no destination policy: target differences (refusal
// rendering, tool-name grammar, usage detail breakout) live in target
// encoders via CheckRepresentable, never here.
//
// Wire contract (proven against the three replaced pair translators in
// chat_responses_stream.go, responses_to_anthropic_stream_state.go and
// responses_to_gemini_stream*.go, which this decoder does NOT call):
//
//   - Framing is owned by FrameSource (NewSSEFrameReader). Frame.Event is
//     checked for coherence with the data body's type: a named event that
//     contradicts data.type fails closed, a malformed data.type cannot fall
//     back to the event name, and data-only frames are supported per the
//     existing contracts (r2gStream.handleFrame precedent).
//   - "[DONE]" is never a Responses terminal: without a valid
//     response.completed/incomplete it is a truncation (chat_responses_stream.go,
//     r2gStream.handleFrame precedent).
//   - Empty data-only frames are malformed (legacy JSON-parse failure);
//     event-only frames have no Responses keepalive contract and fail the
//     same way.
//   - response.created is the required first event and emits ResponseStart.
//     The created response object must carry the actual source id AND model
//     (no fake model/id: ResponseStart needs real provenance and the
//     lifecycle forbids empty models). response.in_progress/response.queued
//     are validated lifecycle no-ops with id/model stability checks.
//   - sequence_number is exact JSON-integer coherence when present
//     (strictly increasing); absent/null is allowed per the existing
//     contracts. It never drives ordering.
//   - output_index is the source-logical position: required exact on item
//     events, unique per generation. Arrival order is canonical (never
//     sorted); tool blocks carry output_index as typed SourceIndex so
//     targets order by provenance instead of reparsing opaque ItemIDs.
//     Text blocks carry no index (current lifecycle forbids it).
//   - Item identity is the source item id (required, opaque, bounded);
//     tool identity is call_id (required, opaque, bounded, never the 1..64
//     name grammar: the complete Responses decoder already superseded that
//     old-stream bug). Item and call identities live in separate namespaces.
//   - Message blocks open at content_part.added (kind from the part type:
//     output_text vs refusal); exactly one part per message item.
//     response.output_text/refusal.delta emits immediate TextFragment events
//     (text never retained: counts plus SHA256 only); empty deltas emit
//     nothing (legacy skip policy). .done payloads must hash-match the
//     streamed deltas; duplicates fail.
//   - Tool arguments buffer under the inherited bounds only (per-call
//     MaxArgsChars, aggregate MaxStreamArgsChars) and emit ArgsFragment
//     events immediately once the block opens. arguments.done must equal
//     the accumulation exactly.
//   - Malformed classification (grammar-invalid nonempty name, non-object
//     argument payload) emits MalformedToolEvent at output_item.done for
//     the target gate (Gemini suppress-and-remap vs Anthropic/Responses
//     refuse), mirroring the complete Responses row. Missing/empty call_id
//     or name cannot open a block and stays a 502 identity failure, as do
//     syntax, size, and envelope violations.
//   - Reasoning OUTPUT items, media parts, hosted tools, namespaces,
//     async calls, and populated annotations/logprobs fail closed.
//     Scalar accounting (reasoning_tokens, cached/cached-write shares)
//     travels in the terminal usage buckets with presence/provenance so
//     the destination gate decides.
//   - The terminal response.completed/incomplete reuses the shared
//     DecodeResponsesResponse validator on its embedded response object:
//     that envelope IS the actual source wire (not an intermediate), so
//     output, usage, and finish validation stay single-sourced. The decoder
//     additionally proves the terminal agrees with the stream (id/model
//     stability, per-block hash/identity/args agreement, malformed counts,
//     unfinished-block refusal). Usage arrives only in the terminal, so
//     exactly one terminal UsageEvent precedes CompletionEvent.
//   - response.failed and error events are 502 failures, never success.
//     FailureEvent is never emitted (source failures are *RouterError for
//     the pipeline; post-commit failure output belongs to the encoder).
//   - The terminal emits UsageEvent then CompletionEvent and returns
//     promptly (no EOF read after). Close validates state, reads nothing,
//     and returns no events.
//
// Divergence log (same-source predecessors differ; classification
// deliberate unless noted):
//
//  1. call_id grammar: old Responses STREAMS applied validateToolName to
//     call_id (chat_responses_stream.go r2cs, r2g onItemAdded) while the
//     unified complete decoder uses validateCallID only. This decoder
//     follows the complete row (opaque + bounded); the 1..64 grammar
//     stays target-side.
//  2. malformed names/args: old streams failed grammar-invalid names and
//     non-object args as destination-specific 502s; the complete row
//     counts them as MalformedTools. This decoder classifies them with
//     MalformedToolEvent (typed provenance), failing only missing/empty
//     identities, syntax, and size as 502.
//  3. item ids: r2g tolerated absent item ids (keying by output_index);
//     r2cs required them. This decoder requires them (opaque block
//     identity for semantic events), matching r2cs.
//  4. message content at added: r2cs ignored it, r2g required []. This
//     decoder tolerates absent/null and requires [] when present;
//     non-empty content at added is invalid.
//  5. role at added: r2cs tolerated absent roles; the complete row
//     requires assistant. This decoder tolerates absent/null and
//     requires assistant when present (r2cs policy kept).
//  6. multi-part messages: r2g refused content_index != 0; r2cs merged
//     silently. This decoder allows exactly one part per message item
//     (a second content_part.added for the same item is a duplicate);
//     merging would silently alter block structure.
//  7. output_index on created/progress/terminal envelopes: r2cs tolerated
//     it; this decoder refuses unknown non-null envelope members
//     (official envelopes carry none).
//  8. delta after args.done: r2cs deferred the contradiction to the
//     terminal compare; this decoder fails fast (same verdict class).
//  9. terminal model stability: old rows compared ids only; this decoder
//     also compares the model (ResponseStart carries real provenance).
//
// Ordering report (no silent reordering; schema limits stated, not
// widened): canonical order is arrival order of output_item.added.
// output_index travels as SourceIndex on tool blocks only; text blocks
// cannot carry it under the current BlockOpen contract, so a (theoretical,
// never observed on official servers which emit added events in output
// order) out-of-order-index arrival preserves arrival order without
// reinterpreting it. No hidden ID conventions are invented: ItemIDs stay
// opaque source handles and SourceIndex stays an explicit int.
//
// Bounds (inherited, none new): per-call args MaxArgsChars, retained args
// aggregate MaxStreamArgsChars, distinct blocks MaxStreamBlocks, tool
// calls MaxToolCalls. Text is unretained and unbounded here by design
// (the lifecycle counts but never caps text bytes; incremental encoders
// forward without buffering).
package protocol

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"hash"
	"strings"
)

// responsesStreamSlot is one in-flight Responses output item keyed by
// output_index. Text bytes are never retained (hash/length only);
// argument bytes buffer under the Limits bounds for done-exactness and
// terminal consistency (the decoder's only retention).
type responsesStreamSlot struct {
	outIdx int
	itemID string
	kind   string // "message" | "tool"

	// message state (kind assigned at content_part.added)
	partKind string // "" | "text" | "refusal"
	textHash hash.Hash
	textLen  int
	textDone bool
	doneHash [32]byte
	doneLen  int
	partDone bool
	itemDone bool

	// tool state (identity complete at output_item.added)
	callID   string
	name     string
	badName  bool // grammar-invalid name: typed malformed provenance
	args     strings.Builder
	argsLen  int
	argsDone bool
}

// malformedTool reports the typed source-fact classification for one tool
// block: a grammar-invalid nonempty name or an accumulated argument
// payload that never formed one JSON object. Source-absent arguments
// (empty accumulation) canonicalize to "{}" and are valid, exactly like
// the complete Responses row.
func (s *responsesStreamSlot) malformedTool() bool {
	if s.kind != "tool" {
		return false
	}
	if s.badName {
		return true
	}
	if s.args.String() == "" {
		return false
	}
	_, rerr := CompactArgs(json.RawMessage(s.args.String()))
	return rerr != nil
}

// ResponsesStreamDecoder decodes Responses SSE frames into canonical
// semantic events. It owns only upstream source state; it performs no
// downstream writes, holds no reader, spawns no goroutines, and enforces
// no destination policy. Use it with NewSSEFrameReader and TranslateStream.
type ResponsesStreamDecoder struct {
	lim Limits

	started bool
	respID  string
	model   string

	hasSeq  bool
	lastSeq int

	slots     map[int]*responsesStreamSlot
	order     []int
	seenItem  map[string]bool
	seenCall  map[string]bool
	tools     int
	totalArgs int
	malformed int

	done bool
}

// NewResponsesStreamDecoder creates the Responses source stream decoder
// for one generation.
func NewResponsesStreamDecoder(lim Limits) *ResponsesStreamDecoder {
	return &ResponsesStreamDecoder{
		lim:      lim,
		slots:    map[int]*responsesStreamSlot{},
		seenItem: map[string]bool{},
		seenCall: map[string]bool{},
	}
}

// DecodeFrame decodes one typed SSE frame into semantic events in wire
// order. It returns promptly at the terminal (no EOF read) and never
// emits FailureEvent (all failures are *RouterError for the pipeline to
// finalize).
func (d *ResponsesStreamDecoder) DecodeFrame(frame Frame) ([]ResponseEvent, *RouterError) {
	if d.done {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream sent events after completion"}
	}
	data := frame.Data
	if data == "[DONE]" {
		// The Responses terminal is response.completed/incomplete, never
		// [DONE]: an upstream DONE without a valid terminal is a truncation.
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream ended without completion"}
	}
	if data == "" {
		// Responses has no ping/keepalive data contract: empty payloads
		// (data-only or event-only) are malformed, matching the legacy
		// JSON-parse failure.
		return nil, rsBad()
	}
	var body map[string]json.RawMessage
	if err := json.Unmarshal([]byte(data), &body); err != nil || body == nil {
		return nil, rsBad()
	}
	var typ string
	if rawT, ok := body["type"]; ok && !isNull(rawT) {
		// A supplied malformed type cannot fall back to the event name.
		if err := json.Unmarshal(rawT, &typ); err != nil || typ == "" {
			return nil, rsBad()
		}
	}
	if frame.Event != "" && typ != "" && frame.Event != typ {
		return nil, rsBad()
	}
	if typ == "" {
		typ = frame.Event
	}
	if typ == "" {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream event is missing its event name"}
	}
	// Terminal failures report the upstream error even before creation.
	switch typ {
	case "response.failed", "error":
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream reported an error"}
	}
	if !d.started && typ != "response.created" {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent content before response.created"}
	}
	switch typ {
	case "response.created":
		return d.onCreated(body)
	case "response.in_progress", "response.queued":
		return nil, d.onProgress(body)
	case "response.output_item.added":
		return d.onItemAdded(body)
	case "response.content_part.added":
		return d.onPartAdded(body)
	case "response.output_text.delta":
		return d.onTextDelta(body, false)
	case "response.refusal.delta":
		return d.onTextDelta(body, true)
	case "response.output_text.done":
		return nil, d.onTextDone(body, false)
	case "response.refusal.done":
		return nil, d.onTextDone(body, true)
	case "response.function_call_arguments.delta":
		return d.onArgsDelta(body)
	case "response.function_call_arguments.done":
		return nil, d.onArgsDone(body)
	case "response.content_part.done":
		return nil, d.onPartDone(body)
	case "response.output_item.done":
		return d.onItemDone(body)
	case "response.completed":
		return d.onTerminal(body, "completed")
	case "response.incomplete":
		return d.onTerminal(body, "incomplete")
	default:
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stream event %q has no representation", typ)}
	}
}

// Close validates trailing state after the source terminal. It performs
// no reads and returns no events: UsageEvent and CompletionEvent were
// already emitted at response.completed/incomplete.
func (d *ResponsesStreamDecoder) Close() ([]ResponseEvent, *RouterError) {
	if !d.done {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream ended without completion"}
	}
	return nil, nil
}

func rsBad() *RouterError {
	return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
}

func rsUnrep(what string) *RouterError {
	return &RouterError{Status: 502, Code: CodeUpstreamBad,
		Msg: fmt.Sprintf("Upstream response feature %q has no representation", what)}
}

// responsesStreamObject decodes a JSON object under an allowlist with the
// same-source null-tolerant policy (r2aCheckEventKeys precedent): unknown
// null members are newer defaults and pass; unknown non-null members fail
// with a neutral value-free path. Non-objects are malformed.
func responsesStreamObject(raw json.RawMessage, allowed map[string]bool, what string) (map[string]json.RawMessage, *RouterError) {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		return nil, rsBad()
	}
	for k, v := range obj {
		if allowed[k] {
			continue
		}
		if isNull(v) {
			continue
		}
		return nil, rsUnrep(what + "." + k)
	}
	return obj, nil
}

// checkSequence enforces strictly increasing sequence_number when present.
// Absent or null sequence numbers are allowed for senders that omit them;
// present values must be exact non-negative JSON integers.
func (d *ResponsesStreamDecoder) checkSequence(body map[string]json.RawMessage) *RouterError {
	raw, ok := body["sequence_number"]
	if !ok || isNull(raw) {
		return nil
	}
	n, rerr := responseInt(raw)
	if rerr != nil {
		return rsBad()
	}
	if d.hasSeq && n <= d.lastSeq {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sequence is out of order"}
	}
	d.lastSeq, d.hasSeq = n, true
	return nil
}

// opaqueBoundedStream reports whether s is an acceptable opaque source
// identity at this boundary: nonempty after trim, valid UTF-8, within
// the per-field byte budget. No character grammar: provider handles may
// contain spaces or colons.
func opaqueBoundedStream(s string, lim Limits) bool {
	if !validOpaqueID(s) {
		return false
	}
	return len(s) <= lim.MaxArgsChars
}

// streamResponseEnvelope validates a streamed (possibly partial) response
// object with the shared complete-envelope member policy, then enforces
// id/model stability against the generation identity.
func (d *ResponsesStreamDecoder) streamResponseEnvelope(raw json.RawMessage, what string) (map[string]json.RawMessage, *RouterError) {
	top, rerr := responsesSourceEnvelope(raw)
	if rerr != nil {
		return nil, rerr
	}
	_ = what
	if rawID, ok := top["id"]; ok && !isNull(rawID) {
		var id string
		if err := json.Unmarshal(rawID, &id); err != nil || !opaqueBoundedStream(id, d.lim) {
			return nil, rsBad()
		}
		if d.respID == "" {
			d.respID = id
		} else if d.respID != id {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream changed its response identity"}
		}
	}
	if rawModel, ok := top["model"]; ok && !isNull(rawModel) {
		var m string
		if err := json.Unmarshal(rawModel, &m); err != nil || strings.TrimSpace(m) == "" {
			return nil, rsBad()
		}
		if d.model == "" {
			d.model = m
		} else if d.model != m {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream changed its response identity"}
		}
	}
	return top, nil
}

func (d *ResponsesStreamDecoder) onCreated(body map[string]json.RawMessage) ([]ResponseEvent, *RouterError) {
	if d.started {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent a duplicate response.created"}
	}
	if _, rerr := responsesStreamObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "response": true,
	}, "response.created"); rerr != nil {
		return nil, rerr
	}
	if rerr := d.checkSequence(body); rerr != nil {
		return nil, rerr
	}
	rawResp, ok := body["response"]
	if !ok || isNull(rawResp) {
		return nil, rsBad()
	}
	if _, rerr := d.streamResponseEnvelope(rawResp, "response.created"); rerr != nil {
		return nil, rerr
	}
	// ResponseStart needs the actual source identity AND model: the
	// terminal never revisits the start, so a missing model here cannot
	// be repaired later without fabricating provenance.
	if d.respID == "" || d.model == "" {
		return nil, rsBad()
	}
	d.started = true
	return []ResponseEvent{ResponseStart{ID: ResponseID(d.respID), Model: d.model, Source: DialectResponses}}, nil
}

func (d *ResponsesStreamDecoder) onProgress(body map[string]json.RawMessage) *RouterError {
	typ := "response.in_progress"
	if rawT, ok := body["type"]; ok && !isNull(rawT) {
		_ = json.Unmarshal(rawT, &typ)
	}
	if _, rerr := responsesStreamObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "response": true,
	}, typ); rerr != nil {
		return rerr
	}
	if rerr := d.checkSequence(body); rerr != nil {
		return rerr
	}
	if rawResp, ok := body["response"]; ok && !isNull(rawResp) {
		if _, rerr := d.streamResponseEnvelope(rawResp, typ); rerr != nil {
			return rerr
		}
	}
	return nil
}

// slotFor resolves the block for an output_index/item_id pair, enforcing
// cross-coherence: the item id must match the added identity.
func (d *ResponsesStreamDecoder) slotFor(outIdx int, itemID string) (*responsesStreamSlot, *RouterError) {
	s, ok := d.slots[outIdx]
	if !ok {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent a delta for an unknown block"}
	}
	if itemID == "" || itemID != s.itemID {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
	}
	return s, nil
}

func (d *ResponsesStreamDecoder) onItemAdded(body map[string]json.RawMessage) ([]ResponseEvent, *RouterError) {
	if _, rerr := responsesStreamObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true, "item": true,
	}, "response.output_item.added"); rerr != nil {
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
	if _, dup := d.slots[outIdx]; dup {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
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
	case "message":
		return nil, d.onMessageAdded(outIdx, rawItem)
	case "function_call":
		return d.onToolAdded(outIdx, rawItem)
	default:
		return nil, rsUnrep("response.output_item.added.item.type")
	}
}

func (d *ResponsesStreamDecoder) onMessageAdded(outIdx int, rawItem json.RawMessage) *RouterError {
	item, rerr := responsesStreamObject(rawItem, map[string]bool{
		"type": true, "id": true, "status": true, "role": true, "content": true,
	}, "response.output_item.added.item")
	if rerr != nil {
		return rerr
	}
	var itemID string
	if rawID, ok := item["id"]; !ok || json.Unmarshal(rawID, &itemID) != nil || !opaqueBoundedStream(itemID, d.lim) {
		return rsBad()
	}
	if d.seenItem[itemID] {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
	}
	if rawSt, ok := item["status"]; !ok || isNull(rawSt) {
		return rsBad()
	} else {
		var st string
		if err := json.Unmarshal(rawSt, &st); err != nil || st != "in_progress" {
			return rsBad()
		}
	}
	// Absent role is tolerated (legacy r2cs policy); a present role must
	// be assistant, matching the complete row.
	if rawRole, ok := item["role"]; ok && !isNull(rawRole) {
		var role string
		if err := json.Unmarshal(rawRole, &role); err != nil || role != "assistant" {
			return rsBad()
		}
	}
	// Absent content is tolerated (legacy r2cs policy); present content
	// must be the empty array: parts arrive separately.
	if rawContent, ok := item["content"]; ok && !isNull(rawContent) {
		var arr []json.RawMessage
		if err := json.Unmarshal(rawContent, &arr); err != nil || arr == nil || len(arr) != 0 {
			return rsBad()
		}
	}
	if len(d.slots)+1 > d.lim.MaxStreamBlocks {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream exceeds the content block bound"}
	}
	d.seenItem[itemID] = true
	d.slots[outIdx] = &responsesStreamSlot{outIdx: outIdx, itemID: itemID, kind: "message", textHash: sha256.New()}
	d.order = append(d.order, outIdx)
	return nil
}

func (d *ResponsesStreamDecoder) onToolAdded(outIdx int, rawItem json.RawMessage) ([]ResponseEvent, *RouterError) {
	item, rerr := responsesStreamObject(rawItem, map[string]bool{
		"type": true, "id": true, "call_id": true, "name": true,
		"arguments": true, "status": true, "namespace": true,
		"caller": true, "async": true,
	}, "response.output_item.added.item")
	if rerr != nil {
		return nil, rerr
	}
	for _, k := range []string{"namespace", "caller"} {
		if rawV, ok := item[k]; ok && !isNull(rawV) {
			return nil, rsUnrep("response.output_item.added.item." + k)
		}
	}
	if rawA, ok := item["async"]; ok && !isNull(rawA) {
		var bAsync bool
		if err := json.Unmarshal(rawA, &bAsync); err != nil {
			return nil, rsBad()
		}
		if bAsync {
			return nil, rsUnrep("response.output_item.added.item.async")
		}
	}
	var itemID string
	if rawID, ok := item["id"]; !ok || json.Unmarshal(rawID, &itemID) != nil || !opaqueBoundedStream(itemID, d.lim) {
		return nil, rsBad()
	}
	if d.seenItem[itemID] {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response item identities"}
	}
	var callID string
	if rawC, ok := item["call_id"]; !ok || json.Unmarshal(rawC, &callID) != nil || strings.TrimSpace(callID) == "" {
		return nil, rsBad()
	}
	if len(callID) > d.lim.MaxArgsChars {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
	}
	if d.seenCall[callID] {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting tool call identities"}
	}
	// The name must be present and nonempty to open a block (identity);
	// its 1..64 grammar is NOT enforced here (recorded for the malformed
	// classification instead: the complete row proves grammar-invalid
	// names are source facts, not destination-specific failures).
	var name string
	if rawN, ok := item["name"]; !ok || json.Unmarshal(rawN, &name) != nil || strings.TrimSpace(name) == "" {
		return nil, rsBad()
	}
	if len(name) > d.lim.MaxArgsChars {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
	}
	if rawSt, ok := item["status"]; !ok || isNull(rawSt) {
		return nil, rsBad()
	} else {
		var st string
		if err := json.Unmarshal(rawSt, &st); err != nil || st != "in_progress" {
			return nil, rsBad()
		}
	}
	// Arguments at added time are source-absent (absent/null/""); deltas
	// carry the payload. A non-string or nonempty seed contradicts the
	// delta contract.
	if rawArgs, ok := item["arguments"]; ok && !isNull(rawArgs) {
		var seed string
		if err := json.Unmarshal(rawArgs, &seed); err != nil || seed != "" {
			return nil, rsBad()
		}
	}
	if len(d.slots)+1 > d.lim.MaxStreamBlocks {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream exceeds the content block bound"}
	}
	if d.tools+1 > d.lim.MaxToolCalls {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
	}
	d.seenItem[itemID] = true
	d.seenCall[callID] = true
	d.tools++
	slot := &responsesStreamSlot{outIdx: outIdx, itemID: itemID, kind: "tool",
		callID: callID, name: name, badName: validateToolName(name) != nil, textHash: sha256.New()}
	d.slots[outIdx] = slot
	d.order = append(d.order, outIdx)
	open, rerr := NewToolBlockOpen(ItemID(itemID), CallID(callID), name, outIdx)
	if rerr != nil {
		return nil, rerr
	}
	return []ResponseEvent{open}, nil
}
