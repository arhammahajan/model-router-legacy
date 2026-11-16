// Anthropic upstream -> Responses ingress translation: complete JSON
// responses and the bounded incremental SSE event path.
//
// The guiding rule for unrepresentable upstream features (thinking and
// redacted-thinking blocks, server tools, citations, unknown stop reasons,
// unknown accounting members, private state) is: fail the translation with
// HTTP 502, in both strict and lossy modes. A truncated or contradictory
// stream never produces a success marker. Errors are value-free: they name
// field paths, never content or secrets.
//
// Streaming accounting limitation (design checkpoint, documented for the
// HTTP layer): the Responses contract repeats the complete response in its
// terminal event, so the translator retains output text plus complete tool
// arguments explicitly under the Limits bounds (text and arguments share
// the MaxStreamArgsChars aggregate, each argument field is capped by
// MaxArgsChars, items by MaxToolCalls/MaxStreamBlocks, frames by
// MaxFrameBytes). Deltas flush downstream immediately; the generation is
// never withheld. The terminal repeats — not duplicates — earlier deltas
// under these caps. Near-limit accumulation can therefore fail before the
// success marker rather than truncate.
//
// Source contracts:
//   - Messages response and usage accounting
//     (https://docs.anthropic.com/en/api/messages): input_tokens excludes
//     the cache buckets (cache_creation_input_tokens,
//     cache_read_input_tokens); the Responses input total includes them,
//     so Responses input is the exact sum and output is unchanged.
//   - Streaming event flow and cumulative delta usage
//     (https://docs.anthropic.com/en/build-with-claude/streaming):
//     message_start carries the input accounting, message_delta carries
//     the cumulative authoritative totals, message_stop terminates.
//   - Responses envelope, output items and streaming events
//     (https://developers.openai.com/api/reference/resources/responses/methods/create,
//     .../streaming-events).
package protocol

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"strings"
)

// TranslateAnthropicJSONToResponses converts one Anthropic Messages response
// into a Responses API response object for the public model name.
func TranslateAnthropicJSONToResponses(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var top map[string]json.RawMessage
	if err := dec.Decode(&top); err != nil || top == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	obj, rerr := responsesStrictObject(raw, map[string]bool{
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
	if _, rerr := responseString(obj, "id"); rerr != nil {
		return nil, rerr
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
	status, incompleteReason, rerr := a2rResponsesStatus(stop)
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
	if !ok || isNull(rawUsage) {
		return nil, bad
	}
	u, rerr := parseAnthropicUsage(rawUsage, "response.usage", true, true)
	if rerr != nil {
		return nil, rerr
	}
	usage, rerr := a2rRenderUsage(u)
	if rerr != nil {
		return nil, rerr
	}
	rawContent, ok := obj["content"]
	if !ok || isNull(rawContent) {
		return nil, bad
	}
	var blocks []json.RawMessage
	if err := json.Unmarshal(rawContent, &blocks); err != nil || blocks == nil {
		return nil, bad
	}
	items, rerr := a2rDecodeContent(blocks, lim)
	if rerr != nil {
		return nil, rerr
	}
	toolCount := 0
	for _, it := range items {
		if it.isTool {
			toolCount++
		}
	}
	if toolCount > lim.MaxToolCalls {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
	}
	if stop == "tool_use" && toolCount == 0 {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned a tool stop with no tool calls"}
	}
	if toolCount > 0 && status == "completed" && stop == "end_turn" {
		// Tool calls were returned; a completed envelope still carries them.
	}
	itemStatus := "completed"
	if status == "incomplete" {
		itemStatus = "incomplete"
	}
	output := make([]any, 0, len(items))
	for _, it := range items {
		if !it.isTool {
			var content []any
			if it.text != "" {
				content = append(content, map[string]any{
					"type": "output_text", "text": it.text,
					"annotations": []any{}, "logprobs": []any{},
				})
			} else {
				content = []any{}
			}
			output = append(output, map[string]any{
				"type": "message", "id": newResponsesID("msg"),
				"status": itemStatus, "role": "assistant", "content": content,
			})
			continue
		}
		c := it.call
		output = append(output, map[string]any{
			"type": "function_call", "id": newResponsesID("fc"),
			"call_id": c.ID, "name": c.Name,
			"arguments": string(c.Arguments), "status": itemStatus,
		})
	}
	if len(items) == 0 {
		output = append(output, map[string]any{
			"type": "message", "id": newResponsesID("msg"),
			"status": itemStatus, "role": "assistant", "content": []any{},
		})
	}
	data, rerr := renderResponsesResponse(publicModel, responsesNowUnix(), status, incompleteReason, output, usage)
	if rerr != nil {
		return nil, rerr
	}
	return data, nil
}

// a2rItem is one ordered Responses output item decoded from an Anthropic
// content block: either a per-block text or a tool call. Block order is
// preserved one-to-one, so a tool-first response keeps its tool item before
// later text.
type a2rItem struct {
	isTool bool
	text   string
	call   a2rToolCall
}

// a2rToolCall is one validated Anthropic tool_use block. ID carries the
// upstream tool identity (restored as call_id); the generated Responses
// item id (fc_...) is always distinct from it.
type a2rToolCall struct {
	ID        string
	Name      string
	Arguments json.RawMessage
}

// a2rResponsesStatus maps an Anthropic stop reason onto the Responses
// status contract. max_tokens truncates to incomplete/max_output_tokens;
// refusal is an explicit incomplete/content_filter marker, never a
// fabricated completed message. tool_use and end_turn complete. Any other
// stop (including stop_sequence, which has no Responses equivalent) fails
// closed rather than inventing a terminal.
func a2rResponsesStatus(stop string) (status, incompleteReason string, rerr *RouterError) {
	switch stop {
	case "end_turn", "tool_use":
		return "completed", "", nil
	case "max_tokens":
		return "incomplete", "max_output_tokens", nil
	case "refusal":
		return "incomplete", "content_filter", nil
	default:
		return "", "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Responses representation", stop)}
	}
}

// a2rRenderUsage renders the Responses usage contract from validated
// Anthropic accounting. Per the Messages API, input_tokens excludes the
// cache buckets, while the Responses input total includes cached tokens:
// Responses input is therefore the exact sum
// (input + cache_creation + cache_read) with no double counting, output is
// unchanged, and total must equal input+output exactly. The cached share is
// reported honestly (read -> cached_tokens, creation -> cache_write_tokens);
// any other nonzero accounting detail fails via parseAnthropicUsage.
func a2rRenderUsage(u anthropicUsage) (map[string]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	input, rerr := u.prompt()
	if rerr != nil {
		return nil, rerr
	}
	total := input + u.output
	if total < input || total < u.output {
		return nil, bad
	}
	return map[string]any{
		"input_tokens": input,
		"input_tokens_details": map[string]any{
			"cached_tokens": u.read, "cache_write_tokens": u.creation,
		},
		"output_tokens": u.output,
		"output_tokens_details": map[string]any{
			"reasoning_tokens": 0,
		},
		"total_tokens": total,
	}, nil
}

// a2rDecodeContent splits Anthropic content blocks into ordered output
// items preserving the upstream block order (so a tool-first response
// keeps its tool item before later text). Only text and tool_use blocks
// are supported; thinking, redacted thinking, server tools and any other
// unrepresentable block type fail closed.
func a2rDecodeContent(blocks []json.RawMessage, lim Limits) ([]a2rItem, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what)}
	}
	var items []a2rItem
	seenIDs := map[string]bool{}
	totalArgs := 0
	for bi, braw := range blocks {
		b, rerr := responsesStrictObject(braw, map[string]bool{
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
					return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation",
							fmt.Sprintf("response.content[%d].citations", bi))}
				}
			}
			items = append(items, a2rItem{text: text})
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
			if err := validateToolName(toolID); err != nil {
				return nil, bad
			}
			if err := json.Unmarshal(rawName, &toolName); err != nil || strings.TrimSpace(toolName) == "" {
				return nil, bad
			}
			if err := validateToolName(toolName); err != nil {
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
			totalArgs += len(args)
			if len(args) > lim.MaxArgsChars || totalArgs > lim.MaxStreamArgsChars {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
			items = append(items, a2rItem{isTool: true, call: a2rToolCall{ID: toolID, Name: toolName, Arguments: args}})
		default:
			return nil, unrepresentable(fmt.Sprintf("response.content[%d].type", bi))
		}
	}
	return items, nil
}

// --- Streaming ---

// AnthropicToResponsesSSETranslator converts an Anthropic Messages SSE
// stream into Responses API SSE events, enforcing a typed stream state
// machine and all buffer bounds. A truncated stream (EOF before
// message_stop), content before message_start, duplicate starts, open
// blocks at message_stop, or any unrepresentable event is a failure, never
// a synthetic success.
//
// Output indices come from one unique monotonic allocator shared by text
// and tool blocks, so a tool-first response cannot collide with later
// text. Response, message-item and function-call identities are stable
// across the start/delta/done/terminal events of one generation.
type AnthropicToResponsesSSETranslator struct {
	PublicModel string
	Limits      Limits

	respID      string
	createdAt   int64
	seq         int
	started     bool
	sawStart    bool
	sawDelta    bool
	stopReason  string
	status      string
	incomplete  string
	inputBase   int
	cacheCreate int
	cacheRead   int
	inputTokens int
	output      int
	outputSeen  bool
	inputSeen   bool
	nextIdx     int
	blocks      map[int]*a2rStreamBlock
	seenIdx     map[int]bool
	seenToolIDs map[string]bool
	outOrder    []int
	byOut       map[int]*a2rStreamBlock
	toolCount   int
	totalArgs   int
	frameBytes  int
	done        bool
}

type a2rStreamBlock struct {
	kind     string // "text" | "tool_use"
	outIdx   int
	msgID    string // text blocks
	fcID     string // tool blocks
	toolID   string // upstream call identity (call_id)
	toolName string
	text     strings.Builder
	textLen  int
	args     strings.Builder
	argsLen  int
	sentLen  int
	emitted  bool
}

// Translate reads Anthropic SSE from r and writes Responses SSE events to
// w, calling flush after each frame. It returns nil promptly after a
// complete message_stop with all blocks closed; EOF is not required after
// the protocol terminal and bytes after the terminal marker belong to the
// next generation and are left unread. Any truncation, missing usage,
// unfinished tool identity, invalid tool arguments, duplicate preterminal
// markers, or unrepresentable event is an error. No second error is
// invented after a successful completion.
func (t *AnthropicToResponsesSSETranslator) Translate(r io.Reader, w io.Writer, flush func()) *RouterError {
	t.respID = newResponsesID("resp")
	t.createdAt = responsesNowUnix()
	t.blocks = map[int]*a2rStreamBlock{}
	t.seenIdx = map[int]bool{}
	t.seenToolIDs = map[string]bool{}
	t.byOut = map[int]*a2rStreamBlock{}
	br := bufio.NewReaderSize(r, 64*1024)
	var eventName string
	var dataLines []string
	emit := func() *RouterError {
		ev := sseEvent{name: eventName, data: strings.Join(dataLines, "\n")}
		eventName = ""
		dataLines = nil
		t.frameBytes = 0
		return t.a2rHandleEvent(ev, w, flush)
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
				// Protocol terminal reached: return without requiring
				// EOF. Bytes after message_stop belong to the next
				// generation.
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

func (t *AnthropicToResponsesSSETranslator) a2rWriteEvent(w io.Writer, flush func(), name string, payload map[string]any) *RouterError {
	payload["type"] = name
	payload["sequence_number"] = t.seq
	t.seq++
	var buf bytes.Buffer
	buf.WriteString("event: ")
	buf.WriteString(name)
	buf.WriteString("\ndata: ")
	data, err := json.Marshal(payload)
	if err != nil {
		return &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream event"}
	}
	buf.Write(data)
	buf.WriteString("\n\n")
	// The terminal repeats the full retained text plus JSON escaping, which
	// can push a near-limit accumulation over the frame cap. Fail before
	// emitting a success marker rather than truncating.
	if buf.Len() > t.Limits.MaxFrameBytes {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream response exceeds the size bound"}
	}
	if _, err := w.Write(buf.Bytes()); err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	if flush != nil {
		flush()
	}
	return nil
}

// a2rSkeleton renders the response object shared by created, in_progress
// and terminal events. Usage is nil until the terminal accounting arrives;
// output carries the items known so far.
func (t *AnthropicToResponsesSSETranslator) a2rSkeleton(status, incompleteReason string, output []any, usage map[string]any) map[string]any {
	var incomplete any
	if status == "incomplete" {
		incomplete = map[string]any{"reason": incompleteReason}
	}
	if output == nil {
		output = []any{}
	}
	return map[string]any{
		"id": t.respID, "object": "response",
		"created_at": t.createdAt, "model": t.PublicModel,
		"status": status, "error": nil,
		"incomplete_details": incomplete,
		"output":             output,
		"usage":              usage,
	}
}

func (t *AnthropicToResponsesSSETranslator) a2rEnsureStarted(w io.Writer, flush func()) *RouterError {
	if t.started {
		return nil
	}
	t.started = true
	if rerr := t.a2rWriteEvent(w, flush, "response.created", map[string]any{
		"response": t.a2rSkeleton("in_progress", "", nil, nil),
	}); rerr != nil {
		return rerr
	}
	return t.a2rWriteEvent(w, flush, "response.in_progress", map[string]any{
		"response": t.a2rSkeleton("in_progress", "", nil, nil),
	})
}

func (t *AnthropicToResponsesSSETranslator) a2rFailAfterCommit(w io.Writer, flush func()) {
	if !t.started {
		return
	}
	_ = t.a2rWriteEvent(w, flush, "response.failed", map[string]any{
		"response": map[string]any{
			"id": t.respID, "object": "response",
			"created_at": t.createdAt, "model": t.PublicModel,
			"status": "failed",
			"error": map[string]any{
				"code": "server_error", "message": "Upstream stream reported an error",
			},
			"incomplete_details": nil,
			"output":             []any{},
			"usage":              nil,
		},
	})
}

func (t *AnthropicToResponsesSSETranslator) a2rHandleEvent(ev sseEvent, w io.Writer, flush func()) *RouterError {
	if ev.name == "" {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream event is missing its event name"}
	}
	if t.done && ev.name != "ping" {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent events after message_stop"}
	}
	switch ev.name {
	case "message_start":
		return t.a2rHandleStart(ev, w, flush)
	case "content_block_start":
		return t.a2rHandleBlockStart(ev, w, flush)
	case "content_block_delta":
		return t.a2rHandleBlockDelta(ev, w, flush)
	case "content_block_stop":
		return t.a2rHandleBlockStop(ev)
	case "message_delta":
		return t.a2rHandleMessageDelta(ev)
	case "message_stop":
		return t.a2rHandleMessageStop(ev, w, flush)
	case "ping":
		return t.a2rHandlePing(ev)
	case "error":
		return t.a2rHandleUpstreamError(ev, w, flush)
	default:
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stream event %q has no Responses representation", ev.name)}
	}
}

func (t *AnthropicToResponsesSSETranslator) a2rRequireStarted() *RouterError {
	if !t.sawStart {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent content before message_start"}
	}
	return nil
}

// a2rCheckEnvelopeType enforces the streaming contract that every event
// body is a JSON object whose nonempty "type" equals the SSE event name
// (https://platform.claude.com/en/docs/en/build-with-claude/streaming).
// A missing, mismatched, or empty type is a contradiction and fails closed
// with a value-free 502; model, text, and error bytes are never echoed.
func a2rCheckEnvelopeType(body map[string]json.RawMessage, want string) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	rawT, ok := body["type"]
	if !ok || isNull(rawT) {
		return bad
	}
	var typ string
	if err := json.Unmarshal(rawT, &typ); err != nil || typ == "" || typ != want {
		return bad
	}
	return nil
}

func (t *AnthropicToResponsesSSETranslator) a2rHandlePing(ev sseEvent) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if strings.TrimSpace(ev.data) == "" {
		return nil
	}
	var body map[string]json.RawMessage
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		return bad
	}
	if _, rerr := strictObject(mustRaw(body), map[string]bool{"type": true}, "ping"); rerr != nil {
		return rerr
	}
	return a2rCheckEnvelopeType(body, "ping")
}

func (t *AnthropicToResponsesSSETranslator) a2rHandleUpstreamError(ev sseEvent, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if strings.TrimSpace(ev.data) == "" {
		t.a2rFailAfterCommit(w, flush)
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream reported an error"}
	}
	var body map[string]json.RawMessage
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		t.a2rFailAfterCommit(w, flush)
		return bad
	}
	if _, rerr := strictObject(mustRaw(body), map[string]bool{"type": true, "error": true}, "error"); rerr != nil {
		t.a2rFailAfterCommit(w, flush)
		return rerr
	}
	if rerr := a2rCheckEnvelopeType(body, "error"); rerr != nil {
		t.a2rFailAfterCommit(w, flush)
		return rerr
	}
	t.a2rFailAfterCommit(w, flush)
	return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream reported an error"}
}

func (t *AnthropicToResponsesSSETranslator) a2rHandleStart(ev sseEvent, w io.Writer, flush func()) *RouterError {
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
	if rerr := a2rCheckEnvelopeType(body, "message_start"); rerr != nil {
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
	t.inputBase, t.cacheCreate, t.cacheRead = u.input, u.creation, u.read
	t.inputTokens = prompt
	t.output = u.output
	t.inputSeen = true
	t.sawStart = true
	return t.a2rEnsureStarted(w, flush)
}

func (t *AnthropicToResponsesSSETranslator) a2rAllocIndex() (int, *RouterError) {
	if t.nextIdx >= t.Limits.MaxStreamBlocks {
		return 0, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream exceeds the content block bound"}
	}
	idx := t.nextIdx
	t.nextIdx++
	return idx, nil
}

func (t *AnthropicToResponsesSSETranslator) a2rHandleBlockStart(ev sseEvent, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := t.a2rRequireStarted(); rerr != nil {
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
	if rerr := a2rCheckEnvelopeType(body, "content_block_start"); rerr != nil {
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
		initial := ""
		if rawText, ok := cb["text"]; ok && !isNull(rawText) {
			var text string
			if err := json.Unmarshal(rawText, &text); err != nil {
				return bad
			}
			initial = text
		}
		if rawCit, ok := cb["citations"]; ok && !isNull(rawCit) {
			var cits []json.RawMessage
			if err := json.Unmarshal(rawCit, &cits); err != nil || len(cits) > 0 {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream response feature \"citations\" has no Responses representation"}
			}
		}
		outIdx, rerr := t.a2rAllocIndex()
		if rerr != nil {
			return rerr
		}
		blk := &a2rStreamBlock{kind: "text", outIdx: outIdx, msgID: newResponsesID("msg")}
		t.seenIdx[idx] = true
		t.blocks[idx] = blk
		if rerr := t.a2rEnsureStarted(w, flush); rerr != nil {
			return rerr
		}
		blk.emitted = true
		if rerr := t.a2rWriteEvent(w, flush, "response.output_item.added", map[string]any{
			"output_index": outIdx,
			"item": map[string]any{
				"type": "message", "id": blk.msgID,
				"status": "in_progress", "role": "assistant", "content": []any{},
			},
		}); rerr != nil {
			return rerr
		}
		if rerr := t.a2rWriteEvent(w, flush, "response.content_part.added", map[string]any{
			"item_id": blk.msgID, "output_index": outIdx, "content_index": 0,
			"part": map[string]any{
				"type": "output_text", "text": "",
				"annotations": []any{}, "logprobs": []any{},
			},
		}); rerr != nil {
			return rerr
		}
		if initial != "" {
			return t.a2rEmitText(blk, initial, w, flush)
		}
		return nil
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
		if err := validateToolName(toolID); err != nil {
			return bad
		}
		if err := json.Unmarshal(rawName, &toolName); err != nil || strings.TrimSpace(toolName) == "" {
			return bad
		}
		if err := validateToolName(toolName); err != nil {
			return bad
		}
		if t.seenToolIDs[toolID] {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting tool call identities"}
		}
		outIdx, rerr := t.a2rAllocIndex()
		if rerr != nil {
			return rerr
		}
		blk := &a2rStreamBlock{kind: "tool_use", outIdx: outIdx, fcID: newResponsesID("fc"), toolID: toolID, toolName: toolName}
		// Seed the argument buffer with a non-empty start input (a block
		// that arrives whole carries its payload here with no deltas to
		// follow). An empty-object start is the streaming placeholder for
		// deltas to come, so it seeds nothing: retaining "{}" verbatim
		// would corrupt the later fragment concatenation.
		if rawInput, ok := cb["input"]; ok && !isNull(rawInput) {
			compacted, rerr := compactObject(rawInput)
			if rerr != nil {
				return rerr
			}
			if string(compacted) != "{}" {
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
		}
		t.toolCount++
		if t.toolCount > t.Limits.MaxToolCalls {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
		}
		t.seenToolIDs[toolID] = true
		t.seenIdx[idx] = true
		t.blocks[idx] = blk
		if rerr := t.a2rEnsureStarted(w, flush); rerr != nil {
			return rerr
		}
		blk.emitted = true
		return t.a2rWriteEvent(w, flush, "response.output_item.added", map[string]any{
			"output_index": outIdx,
			"item": map[string]any{
				"type": "function_call", "id": blk.fcID,
				"call_id": blk.toolID, "name": blk.toolName,
				"arguments": "", "status": "in_progress",
			},
		})
	default:
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", cbType)}
	}
}

func (t *AnthropicToResponsesSSETranslator) a2rEmitText(blk *a2rStreamBlock, s string, w io.Writer, flush func()) *RouterError {
	if t.totalArgs+len(s) > t.Limits.MaxStreamArgsChars {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream response text exceeds the size bound"}
	}
	blk.text.WriteString(s)
	blk.textLen += len(s)
	t.totalArgs += len(s)
	return t.a2rWriteEvent(w, flush, "response.output_text.delta", map[string]any{
		"item_id": blk.msgID, "output_index": blk.outIdx, "content_index": 0,
		"delta": s, "logprobs": []any{},
	})
}

func (t *AnthropicToResponsesSSETranslator) a2rHandleBlockDelta(ev sseEvent, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := t.a2rRequireStarted(); rerr != nil {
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
	if rerr := a2rCheckEnvelopeType(body, "content_block_delta"); rerr != nil {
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
		if rerr := t.a2rEnsureStarted(w, flush); rerr != nil {
			return rerr
		}
		return t.a2rEmitText(blk, text, w, flush)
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
		if frag != "" {
			blk.argsLen += len(frag)
			t.totalArgs += len(frag)
			if blk.argsLen > t.Limits.MaxArgsChars || t.totalArgs > t.Limits.MaxStreamArgsChars {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
			blk.args.WriteString(frag)
		}
		if rerr := t.a2rEnsureStarted(w, flush); rerr != nil {
			return rerr
		}
		if frag == "" {
			return nil
		}
		pending := blk.args.String()[blk.sentLen:]
		blk.sentLen = blk.argsLen
		if pending == "" {
			return nil
		}
		return t.a2rWriteEvent(w, flush, "response.function_call_arguments.delta", map[string]any{
			"item_id": blk.fcID, "output_index": blk.outIdx, "delta": pending,
		})
	default:
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stream delta %q has no Responses representation", deltaType.Type)}
	}
}

func (t *AnthropicToResponsesSSETranslator) a2rHandleBlockStop(ev sseEvent) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := t.a2rRequireStarted(); rerr != nil {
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
	if rerr := a2rCheckEnvelopeType(body, "content_block_stop"); rerr != nil {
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
		raw := blk.args.String()
		if raw == "" {
			raw = "{}"
		}
		if _, rerr := compactObject(json.RawMessage(raw)); rerr != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call is not valid JSON"}
		}
	}
	delete(t.blocks, idx)
	t.outOrder = append(t.outOrder, blk.outIdx)
	t.byOut[blk.outIdx] = blk
	return nil
}

func (t *AnthropicToResponsesSSETranslator) a2rHandleMessageDelta(ev sseEvent) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := t.a2rRequireStarted(); rerr != nil {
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
	if rerr := a2rCheckEnvelopeType(body, "message_delta"); rerr != nil {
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
	// Delta counts are cumulative authoritative totals: the output count
	// overwrites, and any input components present refresh the start values
	// rather than adding to them.
	if u.hasInput {
		t.inputBase = u.input
	}
	if u.hasCreation {
		t.cacheCreate = u.creation
	}
	if u.hasRead {
		t.cacheRead = u.read
	}
	prompt, rerr := anthropicUsage{input: t.inputBase, creation: t.cacheCreate, read: t.cacheRead}.prompt()
	if rerr != nil {
		return rerr
	}
	t.inputTokens = prompt
	t.output = u.output
	t.outputSeen = true
	return nil
}

func (t *AnthropicToResponsesSSETranslator) a2rHandleMessageStop(ev sseEvent, w io.Writer, flush func()) *RouterError {
	if rerr := t.a2rRequireStarted(); rerr != nil {
		return rerr
	}
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	failTerminal := func() *RouterError {
		t.a2rFailAfterCommit(w, flush)
		return bad
	}
	if strings.TrimSpace(ev.data) == "" {
		return failTerminal()
	}
	var body map[string]json.RawMessage
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body == nil {
		return failTerminal()
	}
	if _, rerr := strictObject(mustRaw(body), map[string]bool{"type": true}, "message_stop"); rerr != nil {
		t.a2rFailAfterCommit(w, flush)
		return rerr
	}
	if rerr := a2rCheckEnvelopeType(body, "message_stop"); rerr != nil {
		t.a2rFailAfterCommit(w, flush)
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
	status, incomplete, rerr := a2rResponsesStatus(t.stopReason)
	if rerr != nil {
		t.a2rFailAfterCommit(w, flush)
		return rerr
	}
	toolSeen := false
	for _, blk := range t.byOut {
		if blk.kind != "tool_use" {
			continue
		}
		toolSeen = true
		raw := blk.args.String()
		if raw == "" {
			raw = "{}"
		}
		if _, rerr := compactObject(json.RawMessage(raw)); rerr != nil {
			t.a2rFailAfterCommit(w, flush)
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call is not valid JSON"}
		}
	}
	if t.stopReason == "tool_use" && !toolSeen {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned a tool stop with no tool calls"}
	}
	for i := 1; i < len(t.outOrder); i++ {
		for j := i; j > 0 && t.outOrder[j] < t.outOrder[j-1]; j-- {
			t.outOrder[j], t.outOrder[j-1] = t.outOrder[j-1], t.outOrder[j]
		}
	}
	seenOut := map[int]bool{}
	for _, idx := range t.outOrder {
		if seenOut[idx] {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		seenOut[idx] = true
	}
	if rerr := t.a2rEnsureStarted(w, flush); rerr != nil {
		return rerr
	}
	itemStatus := "completed"
	if status == "incomplete" {
		itemStatus = "incomplete"
	}
	output := []any{}
	for _, idx := range t.outOrder {
		blk := t.byOut[idx]
		if blk == nil {
			continue
		}
		if blk.kind == "text" {
			full := blk.text.String()
			if rerr := t.a2rWriteEvent(w, flush, "response.output_text.done", map[string]any{
				"item_id": blk.msgID, "output_index": idx, "content_index": 0,
				"text": full, "logprobs": []any{},
			}); rerr != nil {
				return rerr
			}
			if rerr := t.a2rWriteEvent(w, flush, "response.content_part.done", map[string]any{
				"item_id": blk.msgID, "output_index": idx, "content_index": 0,
				"part": map[string]any{
					"type": "output_text", "text": full,
					"annotations": []any{}, "logprobs": []any{},
				},
			}); rerr != nil {
				return rerr
			}
			if rerr := t.a2rWriteEvent(w, flush, "response.output_item.done", map[string]any{
				"output_index": idx,
				"item": map[string]any{
					"type": "message", "id": blk.msgID,
					"status": itemStatus, "role": "assistant",
					"content": []any{map[string]any{
						"type": "output_text", "text": full,
						"annotations": []any{}, "logprobs": []any{},
					}},
				},
			}); rerr != nil {
				return rerr
			}
			output = append(output, map[string]any{
				"type": "message", "id": blk.msgID,
				"status": itemStatus, "role": "assistant",
				"content": []any{map[string]any{
					"type": "output_text", "text": full,
					"annotations": []any{}, "logprobs": []any{},
				}},
			})
			continue
		}
		args := blk.args.String()
		if args == "" {
			args = "{}"
		}
		unsent := ""
		if blk.sentLen < len(blk.args.String()) {
			unsent = blk.args.String()[blk.sentLen:]
		}
		if unsent != "" {
			if rerr := t.a2rWriteEvent(w, flush, "response.function_call_arguments.delta", map[string]any{
				"item_id": blk.fcID, "output_index": idx, "delta": unsent,
			}); rerr != nil {
				return rerr
			}
			blk.sentLen = len(blk.args.String())
		}
		if rerr := t.a2rWriteEvent(w, flush, "response.function_call_arguments.done", map[string]any{
			"item_id": blk.fcID, "output_index": idx, "arguments": args,
		}); rerr != nil {
			return rerr
		}
		if rerr := t.a2rWriteEvent(w, flush, "response.output_item.done", map[string]any{
			"output_index": idx,
			"item": map[string]any{
				"type": "function_call", "id": blk.fcID,
				"call_id": blk.toolID, "name": blk.toolName,
				"arguments": args, "status": itemStatus,
			},
		}); rerr != nil {
			return rerr
		}
		output = append(output, map[string]any{
			"type": "function_call", "id": blk.fcID,
			"call_id": blk.toolID, "name": blk.toolName,
			"arguments": args, "status": itemStatus,
		})
	}
	// An empty generation still needs its lifecycle: emit one empty message
	// item so the terminal output is well-formed.
	if len(output) == 0 {
		outIdx, rerr := t.a2rAllocIndex()
		if rerr != nil {
			return rerr
		}
		msgID := newResponsesID("msg")
		if rerr := t.a2rWriteEvent(w, flush, "response.output_item.added", map[string]any{
			"output_index": outIdx,
			"item": map[string]any{
				"type": "message", "id": msgID,
				"status": itemStatus, "role": "assistant", "content": []any{},
			},
		}); rerr != nil {
			return rerr
		}
		if rerr := t.a2rWriteEvent(w, flush, "response.content_part.added", map[string]any{
			"item_id": msgID, "output_index": outIdx, "content_index": 0,
			"part": map[string]any{
				"type": "output_text", "text": "",
				"annotations": []any{}, "logprobs": []any{},
			},
		}); rerr != nil {
			return rerr
		}
		if rerr := t.a2rWriteEvent(w, flush, "response.output_text.done", map[string]any{
			"item_id": msgID, "output_index": outIdx, "content_index": 0,
			"text": "", "logprobs": []any{},
		}); rerr != nil {
			return rerr
		}
		if rerr := t.a2rWriteEvent(w, flush, "response.content_part.done", map[string]any{
			"item_id": msgID, "output_index": outIdx, "content_index": 0,
			"part": map[string]any{
				"type": "output_text", "text": "",
				"annotations": []any{}, "logprobs": []any{},
			},
		}); rerr != nil {
			return rerr
		}
		if rerr := t.a2rWriteEvent(w, flush, "response.output_item.done", map[string]any{
			"output_index": outIdx,
			"item": map[string]any{
				"type": "message", "id": msgID,
				"status": itemStatus, "role": "assistant",
				"content": []any{map[string]any{
					"type": "output_text", "text": "",
					"annotations": []any{}, "logprobs": []any{},
				}},
			},
		}); rerr != nil {
			return rerr
		}
		output = append(output, map[string]any{
			"type": "message", "id": msgID,
			"status": itemStatus, "role": "assistant",
			"content": []any{map[string]any{
				"type": "output_text", "text": "",
				"annotations": []any{}, "logprobs": []any{},
			}},
		})
	}
	usage, rerr := a2rRenderUsage(anthropicUsage{
		input: t.inputBase, creation: t.cacheCreate, read: t.cacheRead,
		output:      t.output,
		hasInput:    true,
		hasOutput:   true,
		hasCreation: t.cacheCreate != 0,
		hasRead:     t.cacheRead != 0,
	})
	if rerr != nil {
		return rerr
	}
	terminal := "response.completed"
	if status == "incomplete" {
		terminal = "response.incomplete"
	}
	if rerr := t.a2rWriteEvent(w, flush, terminal, map[string]any{
		"response": t.a2rSkeleton(status, incomplete, output, usage),
	}); rerr != nil {
		return rerr
	}
	t.done = true
	return nil
}
