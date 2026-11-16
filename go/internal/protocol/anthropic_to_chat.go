// Anthropic -> Chat response translation: complete JSON responses and the
// bounded incremental SSE event path with a typed stream state machine.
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

// TranslateAnthropicJSON converts one Anthropic Messages response into a Chat
// Completions response for the public model name.
func TranslateAnthropicJSON(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	var msg struct {
		ID         string  `json:"id"`
		Type       string  `json:"type"`
		Role       string  `json:"role"`
		Model      string  `json:"model"`
		StopReason *string `json:"stop_reason"`
		Content    []struct {
			Type  string          `json:"type"`
			Text  string          `json:"text"`
			ID    string          `json:"id"`
			Name  string          `json:"name"`
			Input json.RawMessage `json:"input"`
		} `json:"content"`
		Usage *struct {
			InputTokens  *int `json:"input_tokens"`
			OutputTokens *int `json:"output_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(raw, &msg); err != nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if msg.Type != "message" {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if msg.Usage == nil || msg.Usage.InputTokens == nil || msg.Usage.OutputTokens == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if msg.StopReason == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	finish, rerr := chatFinishReason(*msg.StopReason)
	if rerr != nil {
		return nil, rerr
	}
	var content strings.Builder
	var calls []any
	for _, b := range msg.Content {
		switch b.Type {
		case "text":
			content.WriteString(b.Text)
		case "tool_use":
			if strings.TrimSpace(b.ID) == "" || strings.TrimSpace(b.Name) == "" {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
			}
			args := b.Input
			if len(args) == 0 {
				args = json.RawMessage("{}")
			}
			compact := compactJSON(args)
			if compact == nil {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
			}
			if len(compact) > lim.MaxArgsChars {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
			calls = append(calls, map[string]any{
				"id":   b.ID,
				"type": "function",
				"function": map[string]any{
					"name":      b.Name,
					"arguments": string(compact),
				},
			})
		default:
			// Thinking blocks, server tools, citations and any other
			// unrepresentable response feature fail the translation,
			// including in lossy mode.
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", b.Type)}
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
	out := map[string]any{
		"id":      newChatID(false),
		"object":  "chat.completion",
		"created": time.Now().Unix(),
		"model":   publicModel,
		"choices": []any{map[string]any{
			"index": 0, "message": message, "finish_reason": finish,
		}},
		"usage": map[string]any{
			"prompt_tokens":     *msg.Usage.InputTokens,
			"completion_tokens": *msg.Usage.OutputTokens,
			"total_tokens":      *msg.Usage.InputTokens + *msg.Usage.OutputTokens,
		},
	}
	data, err := json.Marshal(out)
	if err != nil {
		return nil, &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream response"}
	}
	return data, nil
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

func compactJSON(raw json.RawMessage) json.RawMessage {
	var v any
	if err := json.Unmarshal(raw, &v); err != nil {
		return nil
	}
	out, err := json.Marshal(v)
	if err != nil {
		return nil
	}
	return out
}

// --- Streaming ---

// SSETranslator converts an Anthropic SSE stream into Chat SSE chunks,
// enforcing the typed event state machine and all buffer bounds. A truncated
// stream (EOF before message_stop) is a failure, never a synthetic success.
type SSETranslator struct {
	PublicModel  string
	IncludeUsage bool
	Limits       Limits

	id           string
	created      int64
	started      bool
	blocks       map[int]*streamBlock
	toolOrdinal  map[int]int
	toolCount    int
	totalArgs    int
	inputTokens  int
	outputTokens int
	stopReason   string
	sawDelta     bool
	sawStop      bool
}

type streamBlock struct {
	kind     string // "text" | "tool_use"
	toolID   string
	toolName string
	args     strings.Builder
	argsLen  int
	index    int // Chat tool_calls ordinal
}

// Translate reads Anthropic SSE from r and writes Chat SSE frames to w,
// calling flush after each frame. It returns nil only after a complete
// message_stop; any truncation or unrepresentable event is an error.
func (t *SSETranslator) Translate(r io.Reader, w io.Writer, flush func()) *RouterError {
	t.id = newChatID(true)
	t.created = time.Now().Unix()
	t.blocks = map[int]*streamBlock{}
	t.toolOrdinal = map[int]int{}
	br := bufio.NewReaderSize(r, 64*1024)
	var eventName string
	var dataLines []string
	emit := func() *RouterError {
		ev := sseEvent{name: eventName, data: strings.Join(dataLines, "\n")}
		eventName = ""
		dataLines = nil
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
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream ended without completion"}
			}
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: err.Error()}
		}
		if line == "" {
			if eventName == "" && len(dataLines) == 0 {
				continue
			}
			if rerr := emit(); rerr != nil {
				return rerr
			}
			if t.sawStop {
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
	switch ev.name {
	case "", "message_start":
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

func (t *SSETranslator) handleStart(ev sseEvent, w io.Writer, flush func()) *RouterError {
	// message_start carries {message: {id, usage}}. Tolerate the message
	// envelope missing fields, but usage drives later accounting.
	var body struct {
		Message *struct {
			Usage *struct {
				InputTokens *int `json:"input_tokens"`
			} `json:"usage"`
		} `json:"message"`
	}
	if ev.data != "" {
		if err := json.Unmarshal([]byte(ev.data), &body); err != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
	}
	if body.Message != nil && body.Message.Usage != nil && body.Message.Usage.InputTokens != nil {
		t.inputTokens = *body.Message.Usage.InputTokens
	}
	return t.ensureStarted(w, flush)
}

func (t *SSETranslator) handleBlockStart(ev sseEvent, w io.Writer, flush func()) *RouterError {
	var body struct {
		Index        *int `json:"index"`
		ContentBlock *struct {
			Type string `json:"type"`
			ID   string `json:"id"`
			Name string `json:"name"`
		} `json:"content_block"`
	}
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body.Index == nil || body.ContentBlock == nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	idx := *body.Index
	switch body.ContentBlock.Type {
	case "text":
		t.blocks[idx] = &streamBlock{kind: "text"}
	case "tool_use":
		if strings.TrimSpace(body.ContentBlock.ID) == "" || strings.TrimSpace(body.ContentBlock.Name) == "" {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		t.toolCount++
		if t.toolCount > t.Limits.MaxToolCalls {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
		}
		ord := len(t.toolOrdinal)
		t.toolOrdinal[idx] = ord
		t.blocks[idx] = &streamBlock{kind: "tool_use", toolID: body.ContentBlock.ID, toolName: body.ContentBlock.Name, index: ord}
	default:
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", body.ContentBlock.Type)}
	}
	return t.ensureStarted(w, flush)
}

func (t *SSETranslator) handleBlockDelta(ev sseEvent, w io.Writer, flush func()) *RouterError {
	var body struct {
		Index *int `json:"index"`
		Delta *struct {
			Type        string `json:"type"`
			Text        string `json:"text"`
			PartialJSON string `json:"partial_json"`
		} `json:"delta"`
	}
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body.Index == nil || body.Delta == nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	blk, ok := t.blocks[*body.Index]
	if !ok {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	switch body.Delta.Type {
	case "text_delta":
		if blk.kind != "text" {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		if rerr := t.ensureStarted(w, flush); rerr != nil {
			return rerr
		}
		payload := t.baseChunk()
		choices := payload["choices"].([]any)
		choice := choices[0].(map[string]any)
		choice["delta"] = map[string]any{"content": body.Delta.Text}
		return t.writeChunk(w, flush, payload)
	case "input_json_delta":
		if blk.kind != "tool_use" {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		frag := body.Delta.PartialJSON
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
		if blk.argsLen == len(frag) {
			// First fragment carries identity once, per OpenAI convention.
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
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stream delta %q has no Chat representation", body.Delta.Type)}
	}
}

func (t *SSETranslator) handleBlockStop(ev sseEvent, w io.Writer, flush func()) *RouterError {
	var body struct {
		Index *int `json:"index"`
	}
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body.Index == nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	blk, ok := t.blocks[*body.Index]
	if !ok {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if blk.kind == "tool_use" {
		// Validate the reconstructed call: an unfinished or invalid tool
		// stream is a translation failure, never a fabricated completion.
		var v any
		raw := blk.args.String()
		if raw == "" {
			raw = "{}"
		}
		if err := json.Unmarshal([]byte(raw), &v); err != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call is not valid JSON"}
		}
	}
	delete(t.blocks, *body.Index)
	return t.ensureStarted(w, flush)
}

func (t *SSETranslator) handleMessageDelta(ev sseEvent) *RouterError {
	var body struct {
		Delta *struct {
			StopReason *string `json:"stop_reason"`
		} `json:"delta"`
		Usage *struct {
			OutputTokens *int `json:"output_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal([]byte(ev.data), &body); err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if body.Delta != nil && body.Delta.StopReason != nil {
		t.stopReason = *body.Delta.StopReason
		t.sawDelta = true
	}
	if body.Usage != nil && body.Usage.OutputTokens != nil {
		t.outputTokens = *body.Usage.OutputTokens
	}
	return nil
}

func (t *SSETranslator) handleMessageStop(w io.Writer, flush func()) *RouterError {
	if !t.sawDelta || t.stopReason == "" {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream ended without completion"}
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
		payload["usage"] = map[string]any{
			"prompt_tokens":     t.inputTokens,
			"completion_tokens": t.outputTokens,
			"total_tokens":      t.inputTokens + t.outputTokens,
		}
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
