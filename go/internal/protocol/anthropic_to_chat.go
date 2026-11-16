// Anthropic -> Chat response translation: complete JSON responses and the
// bounded incremental SSE event path with a typed stream state machine.
//
// The guiding rule for unrepresentable upstream features (citations,
// reasoning deltas, unknown stop reasons, unknown accounting fields) is:
// fail the translation with HTTP 502, in both strict and lossy modes. A
// truncated or contradictory stream never produces a success marker. Errors
// are value-free: they name field paths, never content or secrets.
package protocol

import (
	"bufio"
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"time"
)

// maxOpenStreamBlocks bounds concurrently open content blocks in one stream.
// Indices must also be unique per message, so total distinct blocks are
// bounded by MaxToolCalls.
const maxOpenStreamBlocks = 64

// newChatID mints a nondeterministic completion ID. Conformance normalizes it.
func newChatID(stream bool) string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	prefix := "chatcmpl-"
	if stream {
		prefix = "chatcmpl-"
	}
	return prefix + hex.EncodeToString(b[:])
}

// strictObject decodes a JSON object, rejecting non-objects and any member
// outside the allowed set. `what` is a static field path for value-free
// diagnostics.
func strictObject(raw json.RawMessage, allowed map[string]bool, what string) (map[string]json.RawMessage, *RouterError) {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	keys := make([]string, 0, len(obj))
	for k := range obj {
		keys = append(keys, k)
	}
	sortStrings(keys)
	for _, k := range keys {
		if !allowed[k] {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what+"."+k)}
		}
	}
	return obj, nil
}

func sortStrings(s []string) {
	for i := 1; i < len(s); i++ {
		for j := i; j > 0 && s[j] < s[j-1]; j-- {
			s[j], s[j-1] = s[j-1], s[j]
		}
	}
}

// responseInt parses a non-negative JSON integer literal. Fractions,
// exponents, quoted strings and overflow all fail: usage accounting and
// block indices must be exact. (encoding/json would otherwise coerce a JSON
// string into a json.Number.)
func responseInt(raw json.RawMessage) (int, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	lit := strings.TrimSpace(string(raw))
	if lit == "" {
		return 0, bad
	}
	for i := 0; i < len(lit); i++ {
		if lit[i] < '0' || lit[i] > '9' {
			return 0, bad
		}
	}
	var n json.Number
	if err := json.Unmarshal(raw, &n); err != nil {
		return 0, bad
	}
	i, err := n.Int64()
	if err != nil || i < 0 {
		return 0, bad
	}
	return int(i), nil
}

func responseString(obj map[string]json.RawMessage, key string) (string, *RouterError) {
	raw, ok := obj[key]
	if !ok {
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	var s string
	if err := json.Unmarshal(raw, &s); err != nil || s == "" {
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	return s, nil
}

// anthropicUsage is the parsed scalar token accounting from one Anthropic
// usage object (complete Message, message_start or message_delta).
type anthropicUsage struct {
	input, creation, read, output             int
	hasInput, hasCreation, hasRead, hasOutput bool
}

// prompt returns the honest Chat prompt total. Per the Messages API, total
// input tokens are the summation of input_tokens,
// cache_creation_input_tokens and cache_read_input_tokens: reporting only
// input_tokens would underreport cached traffic.
func (u anthropicUsage) prompt() (int, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	p := u.input + u.creation
	if p < u.input || p < u.creation {
		return 0, bad
	}
	p += u.read
	if p < u.input || p < u.creation || p < u.read {
		return 0, bad
	}
	return p, nil
}

// usageNullAbsent lists documented usage members that carry no token
// accounting of their own. An explicit null means the feature is unused and
// is accepted as absent; any non-null value names an unmapped billing
// feature (server tool counts, tier/speed/geo, token breakdown objects) and
// fails closed rather than being silently dropped.
var usageNullAbsent = map[string]bool{
	"cache_creation": true, "output_tokens_details": true,
	"server_tool_use": true, "service_tier": true,
	"speed": true, "inference_geo": true,
}

// parseAnthropicUsage validates one Anthropic usage object and returns its
// scalar components. requireInput/requireOutput select which of
// input_tokens/output_tokens must be present as non-null integers (a complete
// Message needs both; message_start needs input; message_delta needs
// output). The cache scalars are optional everywhere with missing/null
// meaning zero, because plain responses and streams commonly carry them as
// zeros even with no caching. Malformed counters (negative, fractional,
// quoted, overflowing), unknown members and non-null unmapped billing
// members are 502: usage is never underreported or silently trimmed.
func parseAnthropicUsage(raw json.RawMessage, what string, requireInput, requireOutput bool) (anthropicUsage, *RouterError) {
	var u anthropicUsage
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		return u, bad
	}
	keys := make([]string, 0, len(obj))
	for k := range obj {
		keys = append(keys, k)
	}
	sortStrings(keys)
	for _, k := range keys {
		v := obj[k]
		switch k {
		case "input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens":
			if isNull(v) {
				continue // absent
			}
			n, rerr := responseInt(v)
			if rerr != nil {
				return u, rerr
			}
			switch k {
			case "input_tokens":
				u.input, u.hasInput = n, true
			case "output_tokens":
				u.output, u.hasOutput = n, true
			case "cache_creation_input_tokens":
				u.creation, u.hasCreation = n, true
			case "cache_read_input_tokens":
				u.read, u.hasRead = n, true
			}
		default:
			if usageNullAbsent[k] && isNull(v) {
				continue
			}
			return u, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what+"."+k)}
		}
	}
	if requireInput && !u.hasInput {
		return u, bad
	}
	if requireOutput && !u.hasOutput {
		return u, bad
	}
	return u, nil
}

// TranslateAnthropicJSON converts one Anthropic Messages response into a Chat
// Completions response for the public model name.
func TranslateAnthropicJSON(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var top map[string]json.RawMessage
	if err := dec.Decode(&top); err != nil || top == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	// Explicit response contract. stop_sequence is documented harmless
	// metadata and is ignored; anything else unknown fails.
	obj, rerr := strictObject(raw, map[string]bool{
		"id": true, "type": true, "role": true, "model": true,
		"content": true, "stop_reason": true, "stop_sequence": true, "usage": true,
	}, "response")
	if rerr != nil {
		return nil, rerr
	}
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	var typ, role string
	if err := json.Unmarshal(obj["type"], &typ); err != nil || typ != "message" {
		return nil, bad
	}
	if err := json.Unmarshal(obj["role"], &role); err != nil || role != "assistant" {
		return nil, bad
	}
	id, rerr := responseString(obj, "id")
	if rerr != nil {
		return nil, rerr
	}
	if strings.TrimSpace(id) == "" {
		return nil, bad
	}
	if _, rerr := responseString(obj, "model"); rerr != nil {
		return nil, rerr
	}
	rawStop, ok := obj["stop_reason"]
	if !ok || isNull(rawStop) {
		return nil, bad
	}
	var stop string
	if err := json.Unmarshal(rawStop, &stop); err != nil {
		return nil, bad
	}
	finish, rerr := chatFinishReason(stop)
	if rerr != nil {
		return nil, rerr
	}
	if rawSS, ok := obj["stop_sequence"]; ok && !isNull(rawSS) {
		var ss string
		if err := json.Unmarshal(rawSS, &ss); err != nil {
			return nil, bad
		}
	}
	rawUsage, ok := obj["usage"]
	if !ok {
		return nil, bad
	}
	u, rerr := parseAnthropicUsage(rawUsage, "response.usage", true, true)
	if rerr != nil {
		return nil, rerr
	}
	inTokens, rerr := u.prompt()
	if rerr != nil {
		return nil, rerr
	}
	outTokens := u.output
	rawContent, ok := obj["content"]
	if !ok || isNull(rawContent) {
		return nil, bad
	}
	var blocks []json.RawMessage
	if err := json.Unmarshal(rawContent, &blocks); err != nil || blocks == nil {
		return nil, bad
	}
	var content strings.Builder
	var calls []any
	seenIDs := map[string]bool{}
	for bi, braw := range blocks {
		b, rerr := strictObject(braw, map[string]bool{
			"type": true, "text": true, "citations": true,
			"id": true, "name": true, "input": true,
		}, fmt.Sprintf("response.content[%d]", bi))
		if rerr != nil {
			return nil, rerr
		}
		var btype string
		if err := json.Unmarshal(b["type"], &btype); err != nil {
			return nil, bad
		}
		switch btype {
		case "text":
			rawText, ok := b["text"]
			if !ok || isNull(rawText) {
				return nil, bad
			}
			var text string
			if err := json.Unmarshal(rawText, &text); err != nil {
				return nil, bad
			}
			if rawCit, ok := b["citations"]; ok && !isNull(rawCit) {
				var cits []json.RawMessage
				if err := json.Unmarshal(rawCit, &cits); err != nil || len(cits) > 0 {
					// Citations have no Chat representation.
					return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation",
							fmt.Sprintf("response.content[%d].citations", bi))}
				}
			}
			content.WriteString(text)
		case "tool_use":
			rawID, okID := b["id"]
			rawName, okName := b["name"]
			if !okID || !okName {
				return nil, bad
			}
			var toolID, toolName string
			if err := json.Unmarshal(rawID, &toolID); err != nil || strings.TrimSpace(toolID) == "" {
				return nil, bad
			}
			if err := json.Unmarshal(rawName, &toolName); err != nil || strings.TrimSpace(toolName) == "" {
				return nil, bad
			}
			if seenIDs[toolID] {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
			seenIDs[toolID] = true
			args := json.RawMessage("{}")
			if rawInput, ok := b["input"]; ok && !isNull(rawInput) {
				compacted, rerr := compactObject(rawInput)
				if rerr != nil {
					return nil, rerr
				}
				args = compacted
			}
			if len(args) > lim.MaxArgsChars {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
			calls = append(calls, map[string]any{
				"id":   toolID,
				"type": "function",
				"function": map[string]any{
					"name":      toolName,
					"arguments": string(args),
				},
			})
		default:
			// Thinking blocks, server tools and any other unrepresentable
			// response feature fail the translation, including in lossy mode.
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", btype)}
		}
	}
	if len(calls) > lim.MaxToolCalls {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
	}
	if len(calls) > 0 {
		finish = "tool_calls"
	}
	message := map[string]any{"role": "assistant", "content": content.String()}
	if len(calls) > 0 {
		message["tool_calls"] = calls
	}
	total := inTokens + outTokens
	if total < inTokens || total < outTokens {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	usageOut := map[string]any{
		"prompt_tokens":     inTokens,
		"completion_tokens": outTokens,
		"total_tokens":      total,
	}
	if u.read > 0 {
		// Cached input is already inside prompt_tokens; surface the
		// cached share the way Chat readers expect it.
		usageOut["prompt_tokens_details"] = map[string]any{"cached_tokens": u.read}
	}
	out := map[string]any{
		"id":      newChatID(false),
		"object":  "chat.completion",
		"created": time.Now().Unix(),
		"model":   publicModel,
		"choices": []any{map[string]any{
			"index": 0, "message": message, "finish_reason": finish,
		}},
		"usage": usageOut,
	}
	data, err := json.Marshal(out)
	if err != nil {
		return nil, &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream response"}
	}
	return data, nil
}

// compactObject validates that raw is a JSON object and returns its compact
// form without a float64 round-trip, preserving number literals exactly.
func compactObject(raw json.RawMessage) (json.RawMessage, *RouterError) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	var compact bytes.Buffer
	if err := json.Compact(&compact, raw); err != nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	return json.RawMessage(compact.Bytes()), nil
}

func chatFinishReason(stop string) (string, *RouterError) {
	switch stop {
	case "end_turn", "stop_sequence":
		return "stop", nil
	case "max_tokens":
		return "length", nil
	case "tool_use":
		return "tool_calls", nil
	case "refusal":
		return "content_filter", nil
	default:
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Chat representation", stop)}
	}
}

// --- Streaming ---

// SSETranslator converts an Anthropic SSE stream into Chat SSE chunks,
// enforcing the typed event state machine and all buffer bounds. A truncated
// stream (EOF before message_stop), content before message_start, duplicate
// starts, open blocks at message_stop, or any unrepresentable event is a
// failure, never a synthetic success.
type SSETranslator struct {
	PublicModel  string
	IncludeUsage bool
	Limits       Limits

	id            string
	created       int64
	started       bool
	sawStart      bool
	sawDelta      bool
	sawStop       bool
	inputSeen     bool
	outputSeen    bool
	blocks        map[int]*streamBlock
	seenIdx       map[int]bool
	toolOrdinal   map[int]int
	toolCount     int
	totalArgs     int
	frameBytes    int
	inputTokens   int
	inputBase     int
	cacheCreation int
	cacheRead     int
	outputTokens  int
	stopReason    string
}

type streamBlock struct {
	kind     string // "text" | "tool_use"
	toolID   string
	toolName string
	args     strings.Builder
	argsLen  int
	emitted  bool // tool identity already sent downstream
	index    int  // Chat tool_calls ordinal
}

// Translate reads Anthropic SSE from r and writes Chat SSE frames to w,
// calling flush after each frame. It returns nil only after a complete
// message_stop with all blocks closed; any truncation or unrepresentable
// event is an error.
func (t *SSETranslator) Translate(r io.Reader, w io.Writer, flush func()) *RouterError {
	t.id = newChatID(true)
	t.created = time.Now().Unix()
	t.blocks = map[int]*streamBlock{}
	t.seenIdx = map[int]bool{}
	t.toolOrdinal = map[int]int{}
	br := bufio.NewReaderSize(r, 64*1024)
	var eventName string
	var dataLines []string
	emit := func() *RouterError {
		ev := sseEvent{name: eventName, data: strings.Join(dataLines, "\n")}
		eventName = ""
		dataLines = nil
		t.frameBytes = 0
		return t.handleEvent(ev, w, flush)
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
				if t.sawStop {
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
				// A blank, comment-only or leading frame carries no event:
				// drop it and restart frame accounting so keepalives never
				// accumulate toward the frame bound.
				t.frameBytes = 0
				continue
			}
			if rerr := emit(); rerr != nil {
				return rerr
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

type sseEvent struct {
	name string
	data string
}

func (t *SSETranslator) writeChunk(w io.Writer, flush func(), payload map[string]any) *RouterError {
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

func (t *SSETranslator) baseChunk() map[string]any {
	return map[string]any{
		"id": t.id, "object": "chat.completion.chunk", "created": t.created,
		"model": t.PublicModel,
		"choices": []any{map[string]any{
			"index": 0, "delta": map[string]any{}, "finish_reason": nil,
		}},
	}
}

func (t *SSETranslator) ensureStarted(w io.Writer, flush func()) *RouterError {
	if t.started {
		return nil
	}
	t.started = true
	payload := t.baseChunk()
	choices := payload["choices"].([]any)
	choice := choices[0].(map[string]any)
	choice["delta"] = map[string]any{"role": "assistant", "content": ""}
	return t.writeChunk(w, flush, payload)
}

func (t *SSETranslator) handleEvent(ev sseEvent, w io.Writer, flush func()) *RouterError {
	if ev.name == "" {
		// Data-only frames carry no event identity and cannot be placed in
		// the state machine.
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream event is missing its event name"}
	}
	if t.sawStop && ev.name != "ping" {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent events after message_stop"}
	}
	switch ev.name {
	case "message_start":
		return t.handleStart(ev, w, flush)
	case "content_block_start":
		return t.handleBlockStart(ev, w, flush)
	case "content_block_delta":
		return t.handleBlockDelta(ev, w, flush)
	case "content_block_stop":
		return t.handleBlockStop(ev, w, flush)
	case "message_delta":
		return t.handleMessageDelta(ev)
	case "message_stop":
		return t.handleMessageStop(w, flush)
	case "ping":
		return nil
	case "error":
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream reported an error"}
	default:
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stream event %q has no Chat representation", ev.name)}
	}
}

func streamIndex(raw json.RawMessage) (int, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	lit := strings.TrimSpace(string(raw))
	if lit == "" {
		return 0, bad
	}
	for i := 0; i < len(lit); i++ {
		if lit[i] < '0' || lit[i] > '9' {
			return 0, bad
		}
	}
	var n json.Number
	if err := json.Unmarshal(raw, &n); err != nil {
		return 0, bad
	}
	i, err := n.Int64()
	if err != nil || i < 0 {
		return 0, bad
	}
	return int(i), nil
}

func (t *SSETranslator) requireStarted() *RouterError {
	if !t.sawStart {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent content before message_start"}
	}
	return nil
}

func (t *SSETranslator) handleStart(ev sseEvent, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if t.sawStart {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent a duplicate message_start"}
	}
	var body map[string]json.RawMessage
	if ev.data == "" {
		return bad
	}
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		return bad
	}
	if _, rerr := strictObject(mustRaw(body), map[string]bool{"type": true, "message": true}, "message_start"); rerr != nil {
		return rerr
	}
	rawMsg, ok := body["message"]
	if !ok || isNull(rawMsg) {
		return bad
	}
	msg, rerr := strictObject(rawMsg, map[string]bool{
		"id": true, "type": true, "role": true, "model": true,
		"content": true, "stop_reason": true, "stop_sequence": true, "usage": true,
	}, "message_start.message")
	if rerr != nil {
		return rerr
	}
	// The documented message_start shape carries the full Message envelope
	// with empty content and null stop fields. Minimal senders may omit the
	// descriptive members, so those are validated when present; the identity
	// (id) and the accounting (usage) are always required, so an arbitrary
	// envelope never passes as a start.
	if _, rerr := responseString(msg, "id"); rerr != nil {
		return bad
	}
	if rawT, ok := msg["type"]; ok && !isNull(rawT) {
		var typ string
		if err := json.Unmarshal(rawT, &typ); err != nil || typ != "message" {
			return bad
		}
	}
	if rawRole, ok := msg["role"]; ok && !isNull(rawRole) {
		var role string
		if err := json.Unmarshal(rawRole, &role); err != nil || role != "assistant" {
			return bad
		}
	}
	if rawModel, ok := msg["model"]; ok && !isNull(rawModel) {
		if _, rerr := responseString(msg, "model"); rerr != nil {
			return bad
		}
	}
	if rawContent, ok := msg["content"]; ok && !isNull(rawContent) {
		var blocks []json.RawMessage
		if err := json.Unmarshal(rawContent, &blocks); err != nil || len(blocks) != 0 {
			return bad
		}
	}
	for _, k := range []string{"stop_reason", "stop_sequence"} {
		if rawS, ok := msg[k]; ok && !isNull(rawS) {
			return bad
		}
	}
	rawUsage, ok := msg["usage"]
	if !ok || isNull(rawUsage) {
		return bad
	}
	u, rerr := parseAnthropicUsage(rawUsage, "message_start.message.usage", true, false)
	if rerr != nil {
		return rerr
	}
	prompt, rerr := u.prompt()
	if rerr != nil {
		return rerr
	}
	t.inputBase, t.cacheCreation, t.cacheRead = u.input, u.creation, u.read
	t.inputTokens = prompt
	// The start output count is informational only: the terminal
	// message_delta carries the cumulative authoritative total, which
	// overwrites this without summing.
	t.outputTokens = u.output
	t.inputSeen = true
	t.sawStart = true
	return t.ensureStarted(w, flush)
}

func mustRaw(m map[string]json.RawMessage) json.RawMessage {
	out, _ := json.Marshal(m)
	return out
}

func (t *SSETranslator) handleBlockStart(ev sseEvent, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := t.requireStarted(); rerr != nil {
		return rerr
	}
	var body map[string]json.RawMessage
	if ev.data == "" {
		return bad
	}
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		return bad
	}
	if _, rerr := strictObject(mustRaw(body), map[string]bool{"type": true, "index": true, "content_block": true}, "content_block_start"); rerr != nil {
		return rerr
	}
	rawIdx, ok := body["index"]
	if !ok {
		return bad
	}
	idx, rerr := streamIndex(rawIdx)
	if rerr != nil {
		return rerr
	}
	if t.seenIdx[idx] {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream reused a content block index"}
	}
	if len(t.seenIdx) >= t.Limits.MaxStreamBlocks {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream exceeds the content block bound"}
	}
	if len(t.blocks) >= maxOpenStreamBlocks {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream exceeds the open block bound"}
	}
	rawCB, ok := body["content_block"]
	if !ok || isNull(rawCB) {
		return bad
	}
	cb, rerr := strictObject(rawCB, map[string]bool{
		"type": true, "id": true, "name": true, "input": true, "text": true, "citations": true,
	}, "content_block_start.content_block")
	if rerr != nil {
		return rerr
	}
	var cbType string
	if rawT, ok := cb["type"]; !ok || json.Unmarshal(rawT, &cbType) != nil {
		return bad
	}
	switch cbType {
	case "text":
		if rawText, ok := cb["text"]; ok && !isNull(rawText) {
			var text string
			if err := json.Unmarshal(rawText, &text); err != nil {
				return bad
			}
			if rawCit, ok := cb["citations"]; ok && !isNull(rawCit) {
				var cits []json.RawMessage
				if err := json.Unmarshal(rawCit, &cits); err != nil || len(cits) > 0 {
					return &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: "Upstream response feature \"citations\" has no Chat representation"}
				}
			}
			t.seenIdx[idx] = true
			t.blocks[idx] = &streamBlock{kind: "text"}
			if text != "" {
				// Initial block text is content, not framing: emit it
				// instead of silently dropping it.
				if rerr := t.ensureStarted(w, flush); rerr != nil {
					return rerr
				}
				payload := t.baseChunk()
				choices := payload["choices"].([]any)
				choice := choices[0].(map[string]any)
				choice["delta"] = map[string]any{"content": text}
				return t.writeChunk(w, flush, payload)
			}
			return t.ensureStarted(w, flush)
		}
		t.seenIdx[idx] = true
		t.blocks[idx] = &streamBlock{kind: "text"}
		return t.ensureStarted(w, flush)
	case "tool_use":
		rawID, okID := cb["id"]
		rawName, okName := cb["name"]
		if !okID || !okName {
			return bad
		}
		var toolID, toolName string
		if err := json.Unmarshal(rawID, &toolID); err != nil || strings.TrimSpace(toolID) == "" {
			return bad
		}
		if err := json.Unmarshal(rawName, &toolName); err != nil || strings.TrimSpace(toolName) == "" {
			return bad
		}
		for _, b := range t.blocks {
			if b.kind == "tool_use" && b.toolID == toolID {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
		}
		blk := &streamBlock{kind: "tool_use", toolID: toolID, toolName: toolName}
		if rawInput, ok := cb["input"]; ok && !isNull(rawInput) {
			compacted, rerr := compactObject(rawInput)
			if rerr != nil {
				return rerr
			}
			if len(compacted) > t.Limits.MaxArgsChars {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
			blk.args.Write(compacted)
			blk.argsLen = len(compacted)
			t.totalArgs += len(compacted)
			if t.totalArgs > t.Limits.MaxStreamArgsChars {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
		}
		t.toolCount++
		if t.toolCount > t.Limits.MaxToolCalls {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
		}
		ord := len(t.toolOrdinal)
		t.toolOrdinal[idx] = ord
		blk.index = ord
		t.seenIdx[idx] = true
		t.blocks[idx] = blk
	default:
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", cbType)}
	}
	return t.ensureStarted(w, flush)
}

func (t *SSETranslator) handleBlockDelta(ev sseEvent, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := t.requireStarted(); rerr != nil {
		return rerr
	}
	var body map[string]json.RawMessage
	if ev.data == "" {
		return bad
	}
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		return bad
	}
	if _, rerr := strictObject(mustRaw(body), map[string]bool{"type": true, "index": true, "delta": true}, "content_block_delta"); rerr != nil {
		return rerr
	}
	rawIdx, ok := body["index"]
	if !ok {
		return bad
	}
	idx, rerr := streamIndex(rawIdx)
	if rerr != nil {
		return rerr
	}
	blk, ok := t.blocks[idx]
	if !ok {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent a delta for an unknown block"}
	}
	rawDelta, ok := body["delta"]
	if !ok || isNull(rawDelta) {
		return bad
	}
	var deltaType struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(rawDelta, &deltaType); err != nil || deltaType.Type == "" {
		return bad
	}
	switch deltaType.Type {
	case "text_delta":
		delta, rerr := strictObject(rawDelta, map[string]bool{"type": true, "text": true}, "content_block_delta.delta")
		if rerr != nil {
			return rerr
		}
		if blk.kind != "text" {
			return bad
		}
		rawText, ok := delta["text"]
		if !ok || isNull(rawText) {
			return bad
		}
		var text string
		if err := json.Unmarshal(rawText, &text); err != nil {
			return bad
		}
		if rerr := t.ensureStarted(w, flush); rerr != nil {
			return rerr
		}
		payload := t.baseChunk()
		choices := payload["choices"].([]any)
		choice := choices[0].(map[string]any)
		choice["delta"] = map[string]any{"content": text}
		return t.writeChunk(w, flush, payload)
	case "input_json_delta":
		delta, rerr := strictObject(rawDelta, map[string]bool{"type": true, "partial_json": true}, "content_block_delta.delta")
		if rerr != nil {
			return rerr
		}
		if blk.kind != "tool_use" {
			return bad
		}
		rawFrag, ok := delta["partial_json"]
		if !ok || isNull(rawFrag) {
			return bad
		}
		var frag string
		if err := json.Unmarshal(rawFrag, &frag); err != nil {
			return bad
		}
		blk.argsLen += len(frag)
		t.totalArgs += len(frag)
		if blk.argsLen > t.Limits.MaxArgsChars || t.totalArgs > t.Limits.MaxStreamArgsChars {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
		}
		blk.args.WriteString(frag)
		if rerr := t.ensureStarted(w, flush); rerr != nil {
			return rerr
		}
		tc := map[string]any{"index": blk.index, "function": map[string]any{"arguments": frag}}
		if !blk.emitted {
			// First fragment carries identity once, per OpenAI convention.
			blk.emitted = true
			tc["id"] = blk.toolID
			tc["type"] = "function"
			tc["function"].(map[string]any)["name"] = blk.toolName
		}
		payload := t.baseChunk()
		choices := payload["choices"].([]any)
		choice := choices[0].(map[string]any)
		choice["delta"] = map[string]any{"tool_calls": []any{tc}}
		return t.writeChunk(w, flush, payload)
	default:
		// Reasoning, signature and citation deltas have no Chat
		// representation.
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stream delta %q has no Chat representation", deltaType.Type)}
	}
}

func (t *SSETranslator) handleBlockStop(ev sseEvent, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := t.requireStarted(); rerr != nil {
		return rerr
	}
	var body map[string]json.RawMessage
	if ev.data == "" {
		return bad
	}
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		return bad
	}
	if _, rerr := strictObject(mustRaw(body), map[string]bool{"type": true, "index": true}, "content_block_stop"); rerr != nil {
		return rerr
	}
	rawIdx, ok := body["index"]
	if !ok {
		return bad
	}
	idx, rerr := streamIndex(rawIdx)
	if rerr != nil {
		return rerr
	}
	blk, ok := t.blocks[idx]
	if !ok {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream stopped an unknown block"}
	}
	if blk.kind == "tool_use" {
		// Validate the reconstructed call: an unfinished or invalid tool
		// stream is a translation failure, never a fabricated completion.
		raw := blk.args.String()
		if raw == "" {
			raw = "{}"
		}
		if _, rerr := compactObject(json.RawMessage(raw)); rerr != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call is not valid JSON"}
		}
		if !blk.emitted {
			// An empty-arg tool (or one whose identity never rode a
			// fragment) still emits its identity exactly once, now that
			// the arguments are final.
			if rerr := t.ensureStarted(w, flush); rerr != nil {
				return rerr
			}
			tc := map[string]any{
				"id": blk.toolID, "type": "function", "index": blk.index,
				"function": map[string]any{"name": blk.toolName, "arguments": raw},
			}
			blk.emitted = true
			payload := t.baseChunk()
			choices := payload["choices"].([]any)
			choice := choices[0].(map[string]any)
			choice["delta"] = map[string]any{"tool_calls": []any{tc}}
			if rerr := t.writeChunk(w, flush, payload); rerr != nil {
				return rerr
			}
		}
	}
	delete(t.blocks, idx)
	return t.ensureStarted(w, flush)
}

func (t *SSETranslator) handleMessageDelta(ev sseEvent) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := t.requireStarted(); rerr != nil {
		return rerr
	}
	if ev.data == "" {
		return bad
	}
	var body map[string]json.RawMessage
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		return bad
	}
	if _, rerr := strictObject(mustRaw(body), map[string]bool{"type": true, "delta": true, "usage": true}, "message_delta"); rerr != nil {
		return rerr
	}
	rawDelta, ok := body["delta"]
	if !ok || isNull(rawDelta) {
		return bad
	}
	delta, rerr := strictObject(rawDelta, map[string]bool{"stop_reason": true, "stop_sequence": true}, "message_delta.delta")
	if rerr != nil {
		return rerr
	}
	if rawStop, ok := delta["stop_reason"]; ok && !isNull(rawStop) {
		var stop string
		if err := json.Unmarshal(rawStop, &stop); err != nil {
			return bad
		}
		t.stopReason = stop
		t.sawDelta = true
	}
	if rawSS, ok := delta["stop_sequence"]; ok && !isNull(rawSS) {
		var ss string
		if err := json.Unmarshal(rawSS, &ss); err != nil {
			return bad
		}
	}
	rawUsage, ok := body["usage"]
	if !ok || isNull(rawUsage) {
		return bad
	}
	u, rerr := parseAnthropicUsage(rawUsage, "message_delta.usage", false, true)
	if rerr != nil {
		return rerr
	}
	// Delta counts are cumulative authoritative totals, never increments:
	// the output count overwrites, and any input components present refresh
	// the start values rather than adding to them.
	if u.hasInput {
		t.inputBase = u.input
	}
	if u.hasCreation {
		t.cacheCreation = u.creation
	}
	if u.hasRead {
		t.cacheRead = u.read
	}
	prompt, rerr := anthropicUsage{input: t.inputBase, creation: t.cacheCreation, read: t.cacheRead}.prompt()
	if rerr != nil {
		return rerr
	}
	t.inputTokens = prompt
	t.outputTokens = u.output
	t.outputSeen = true
	return nil
}

func (t *SSETranslator) handleMessageStop(w io.Writer, flush func()) *RouterError {
	if rerr := t.requireStarted(); rerr != nil {
		return rerr
	}
	// Terminal success requires the full accounting: a start with usage, a
	// delta carrying the stop reason and usage, and no unfinished blocks.
	if !t.sawDelta || t.stopReason == "" || !t.inputSeen || !t.outputSeen {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream ended without completion"}
	}
	if len(t.blocks) > 0 {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream ended with unfinished blocks"}
	}
	finish, rerr := chatFinishReason(t.stopReason)
	if rerr != nil {
		return rerr
	}
	if len(t.toolOrdinal) > 0 && finish == "stop" {
		// Tool calls were returned; the finish must say so.
		finish = "tool_calls"
	}
	payload := t.baseChunk()
	choices := payload["choices"].([]any)
	choice := choices[0].(map[string]any)
	choice["delta"] = map[string]any{}
	choice["finish_reason"] = finish
	if t.IncludeUsage {
		total := t.inputTokens + t.outputTokens
		if total < t.inputTokens || total < t.outputTokens {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		usage := map[string]any{
			"prompt_tokens":     t.inputTokens,
			"completion_tokens": t.outputTokens,
			"total_tokens":      total,
		}
		if t.cacheRead > 0 {
			usage["prompt_tokens_details"] = map[string]any{"cached_tokens": t.cacheRead}
		}
		payload["usage"] = usage
	}
	if rerr := t.writeChunk(w, flush, payload); rerr != nil {
		return rerr
	}
	if _, err := io.WriteString(w, "data: [DONE]\n\n"); err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	if flush != nil {
		flush()
	}
	t.sawStop = true
	return nil
}

// readLineBounded reads one \n-terminated line, failing when the frame
// exceeds max bytes. overlong frames are refused, never buffered unbounded.
func readLineBounded(br *bufio.Reader, max int) (string, error) {
	var buf []byte
	for {
		frag, isPrefix, err := br.ReadLine()
		if err != nil {
			if err == io.EOF && len(buf) > 0 {
				buf = append(buf, frag...)
				if len(buf) > max {
					return "", fmt.Errorf("Upstream SSE frame exceeds the size bound")
				}
				return string(buf), nil
			}
			return "", err
		}
		if len(buf)+len(frag) > max {
			return "", fmt.Errorf("Upstream SSE frame exceeds the size bound")
		}
		buf = append(buf, frag...)
		if !isPrefix {
			return string(buf), nil
		}
	}
}
