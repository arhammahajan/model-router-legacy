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
// State machine: text deltas flush downstream immediately with no
// retention (bounded hash/length counters keep terminal consistency);
// tool fragments accumulate under the Limits bounds (1 MiB per call,
// 8 MiB combined text+args, 1024 calls/blocks, 8 MiB frames) and are
// emitted exactly once, as complete validated functionCall parts, in
// the terminal object. done events must hash-match the streamed deltas;
// the terminal output must agree with the done payloads. The terminal
// object is written only after the terminal event with authoritative
// usage. A stream missing done markers, sending usage-free terminals,
// duplicating markers, sending content after completion, or ending at
// EOF cannot close successfully and never manufactures STOP.
// Midstream failures are sanitized 502s with no success marker; a
// downstream write failure stops upstream reads immediately. A valid
// terminal returns promptly without requiring EOF; bytes after the
// terminal belong to the next generation and are left unread.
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
	text, terminal, rerr := t.core.handleFrame(evName, data)
	if rerr != nil {
		return rerr
	}
	if text != "" {
		return t.writeFrame(w, flush, t.core.frame([]any{map[string]any{"text": text}}, false, "", nil))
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
	// tool identity and bounded complete-args output
	callID string
	name   string
	args   strings.Builder
	// done payloads for terminal consistency
	textDone     string
	textDoneSeen bool
	argsDone     string
	argsDoneSeen bool
	partDone     bool
	itemDone     bool
}

// r2gStream is the shared Responses-upstream parse state. Text is never
// retained: handleFrame returns it for immediate downstream emission.
// Tool fragments buffer here until the terminal validates and renders them.
type r2gStream struct {
	publicModel string
	lim         Limits
	responseID  string
	sawCreated  bool
	sawTerminal bool
	finish      string
	malformed   bool
	hasUsage    bool
	usage       map[string]any
	blocks      map[int]*r2gBlock // by output_index
	byItem      map[string]*r2gBlock
	byCall      map[string]*r2gBlock
	totalArgs   int // text + args bytes under MaxStreamArgsChars
	frameBytes  int
	done        bool
	lastSeq     int64
	hasSeq      bool
}

func (s *r2gStream) reset(publicModel string, lim Limits) {
	s.publicModel = publicModel
	s.lim = lim
	s.blocks = map[int]*r2gBlock{}
	s.byItem = map[string]*r2gBlock{}
	s.byCall = map[string]*r2gBlock{}
	s.lastSeq = -1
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
// It returns text for immediate downstream emission, or the terminal
// object at the protocol terminal (both nil for bookkeeping frames).
func (s *r2gStream) handleFrame(evName, data string) (string, map[string]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if data == "[DONE]" {
		// The Responses terminal is response.completed/incomplete, never
		// [DONE]: an upstream DONE without a valid terminal is a truncation.
		return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream ended without completion"}
	}
	var body map[string]json.RawMessage
	if err := json.Unmarshal([]byte(data), &body); err != nil || body == nil {
		return "", nil, bad
	}
	var typ string
	if rawT, ok := body["type"]; ok && !isNull(rawT) {
		_ = json.Unmarshal(rawT, &typ)
	}
	if evName != "" && typ != "" && evName != typ {
		return "", nil, bad
	}
	if typ == "" {
		typ = evName
	}
	if typ == "" {
		return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream event is missing its event name"}
	}
	if s.sawTerminal {
		return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent events after completion"}
	}
	switch typ {
	case "response.created":
		return "", nil, s.onCreated(body)
	case "response.in_progress":
		return "", nil, s.onProgress(body)
	case "response.output_item.added":
		return "", nil, s.onItemAdded(body)
	case "response.content_part.added":
		return "", nil, s.onPartAdded(body)
	case "response.output_text.delta":
		return s.onTextDelta(body)
	case "response.function_call_arguments.delta":
		return "", nil, s.onArgsDelta(body)
	case "response.output_text.done":
		return "", nil, s.onTextDone(body)
	case "response.function_call_arguments.done":
		return "", nil, s.onArgsDone(body)
	case "response.content_part.done":
		return "", nil, s.onPartDone(body)
	case "response.output_item.done":
		return "", nil, s.onItemDone(body)
	case "response.completed":
		return s.onTerminal(body, "completed")
	case "response.incomplete":
		return s.onTerminal(body, "incomplete")
	case "response.failed", "error":
		return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream reported an error"}
	default:
		return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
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

func (s *r2gStream) onCreated(body map[string]json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if s.sawCreated {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream sent a duplicate stream start"}
	}
	if _, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true, "response": true,
	}, "response.created"); rerr != nil {
		return rerr
	}
	if rerr := s.checkSequence(body); rerr != nil {
		return rerr
	}
	rawResp, ok := body["response"]
	if !ok || isNull(rawResp) {
		return bad
	}
	var resp map[string]json.RawMessage
	if err := json.Unmarshal(rawResp, &resp); err != nil || resp == nil {
		return bad
	}
	rawID, ok := resp["id"]
	if !ok || isNull(rawID) {
		return bad
	}
	var id string
	if err := json.Unmarshal(rawID, &id); err != nil || strings.TrimSpace(id) == "" {
		return bad
	}
	s.responseID = id
	s.sawCreated = true
	return nil
}

func (s *r2gStream) onProgress(body map[string]json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := s.requireCreated(); rerr != nil {
		return rerr
	}
	if _, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true, "response": true,
	}, "response.in_progress"); rerr != nil {
		return rerr
	}
	if rerr := s.checkSequence(body); rerr != nil {
		return rerr
	}
	if rawResp, ok := body["response"]; ok && !isNull(rawResp) {
		var resp map[string]json.RawMessage
		if err := json.Unmarshal(rawResp, &resp); err != nil || resp == nil {
			return bad
		}
		if rawID, ok := resp["id"]; ok && !isNull(rawID) {
			var id string
			if err := json.Unmarshal(rawID, &id); err != nil || strings.TrimSpace(id) == "" {
				return bad
			}
			if s.responseID != "" && id != s.responseID {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream changed its response identity"}
			}
		}
	}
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
