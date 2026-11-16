// Responses -> Anthropic SSE translator state and frame loop.
package protocol

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"hash"
	"io"
	"strings"
)

type ResponsesToAnthropicSSETranslator struct {
	PublicModel string
	Limits      Limits

	msgID      string
	upstream   string
	lastSeq    int
	nextIdx    int
	started    bool
	done       bool
	seq        int
	blocks     []*r2aStreamBlock
	byItem     map[string]*r2aStreamBlock
	byCall     map[string]*r2aStreamBlock
	totalArgs  int
	totalText  int
	frameLen   int
	sawCreated bool
}

type r2aStreamBlock struct {
	kind     string // "text" | "tool"
	itemID   string
	outIdx   int
	anthIdx  int
	emitted  bool
	closed   bool
	hash     hash.Hash
	textLen  int
	callID   string
	name     string
	args     strings.Builder
	argsLen  int
	sentLen  int
	textDone bool
	partDone bool
	itemDone bool
	argsDone bool
}

// Translate reads Responses SSE from r and writes Anthropic SSE events to w,
// calling flush after each frame. It returns promptly after the terminal
// sequence (response.completed/incomplete validated, message_delta and
// message_stop emitted): EOF is not required after the protocol terminal
// and bytes after the terminal marker belong to the next generation and are
// left unread. A downstream write failure stops upstream reads immediately.
func (t *ResponsesToAnthropicSSETranslator) Translate(r io.Reader, w io.Writer, flush func()) *RouterError {
	t.msgID = newAnthropicID("msg")
	t.lastSeq = -1
	t.byItem = map[string]*r2aStreamBlock{}
	t.byCall = map[string]*r2aStreamBlock{}
	br := bufio.NewReaderSize(r, 64*1024)
	var dataLines []string
	var frameEvent string
	emit := func() *RouterError {
		data := strings.Join(dataLines, "\n")
		evName := frameEvent
		dataLines = nil
		frameEvent = ""
		t.frameLen = 0
		return t.handlePayload(data, evName, w, flush)
	}
	for {
		line, err := readLineBounded(br, t.Limits.MaxFrameBytes)
		if err != nil {
			if err == io.EOF {
				if len(dataLines) > 0 {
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
		t.frameLen += len(line) + 1
		if t.frameLen > t.Limits.MaxFrameBytes {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream SSE frame exceeds the size bound"}
		}
		if line == "" {
			if len(dataLines) == 0 && frameEvent == "" {
				t.frameLen = 0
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
			// Named SSE event: the data payload's type must match when
			// present. Data-only frames (no event line) remain supported
			// per existing tests.
			if frameEvent != "" && frameEvent != value {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
			}
			frameEvent = value
		case "data":
			dataLines = append(dataLines, value)
		default:
		}
	}
}

func (t *ResponsesToAnthropicSSETranslator) writeEvent(w io.Writer, flush func(), name string, payload map[string]any) *RouterError {
	payload["type"] = name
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

func (t *ResponsesToAnthropicSSETranslator) ensureStarted(w io.Writer, flush func()) *RouterError {
	if t.started {
		return nil
	}
	t.started = true
	return t.writeEvent(w, flush, "message_start", map[string]any{
		"message": map[string]any{
			"id": t.msgID, "type": "message", "role": "assistant",
			"model": t.PublicModel, "content": []any{},
			"stop_reason": nil,
			// Placeholder accounting: the authoritative totals arrive in
			// the terminal message_delta. See the translator doc comment.
			"usage": map[string]any{
				"input_tokens": 0, "output_tokens": 0,
				"cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
			},
		},
	})
}

// checkSeq validates the Responses sequence_number contract: present,
// integer, strictly increasing. Gaps are tolerated (retries may skip), but
// replays and reorders fail closed.
func (t *ResponsesToAnthropicSSETranslator) checkSeq(ev map[string]json.RawMessage) *RouterError {
	raw, ok := ev["sequence_number"]
	if !ok || isNull(raw) {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	n, rerr := responseInt(raw)
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if n <= t.lastSeq {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	t.lastSeq = n
	return nil
}

func (t *ResponsesToAnthropicSSETranslator) checkRespID(ev map[string]json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	raw, ok := ev["response"]
	if !ok || isNull(raw) {
		return nil // not every event carries the response object.
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		return bad
	}
	rawID, ok := obj["id"]
	if !ok || isNull(rawID) {
		return nil
	}
	var id string
	if err := json.Unmarshal(rawID, &id); err != nil || id == "" {
		return bad
	}
	if t.upstream == "" {
		t.upstream = id
		return nil
	}
	if id != t.upstream {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting response identities"}
	}
	return nil
}

// r2aCheckEventKeys rejects unknown semantic members on streaming
// events: unknown non-null members fail, unknown null members are accepted
// as newer defaults (matching the envelope policy).
func r2aCheckEventKeys(ev map[string]json.RawMessage, allowed map[string]bool, what string) *RouterError {
	for k, v := range ev {
		if allowed[k] {
			continue
		}
		if isNull(v) {
			continue
		}
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what+"."+k)}
	}
	return nil
}

// r2aValidateStreamResponse validates a streamed response object with the
// canonical envelope validator. Partial created/progress objects pass (only
// unknown non-null members fail); the terminal object is fully validated by
// the caller afterwards for required members.
func (t *ResponsesToAnthropicSSETranslator) validateStreamResponse(obj map[string]json.RawMessage) *RouterError {
	raw, err := json.Marshal(obj)
	if err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if _, rerr := r2aValidateResponseEnvelope(json.RawMessage(raw)); rerr != nil {
		return rerr
	}
	return nil
}

func (t *ResponsesToAnthropicSSETranslator) handlePayload(data, frameEvent string, w io.Writer, flush func()) *RouterError {
	if data == "[DONE]" {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	var ev map[string]json.RawMessage
	if err := json.Unmarshal([]byte(data), &ev); err != nil || ev == nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	var typ string
	if rawT, ok := ev["type"]; !ok || json.Unmarshal(rawT, &typ) != nil || typ == "" {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if frameEvent != "" && frameEvent != typ {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if rerr := t.checkSeq(ev); rerr != nil {
		return rerr
	}
	if rerr := t.checkRespID(ev); rerr != nil {
		return rerr
	}
	if t.done {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream sent content after completion"}
	}
	// Valid start: the first event must be response.created. Queued and
	// in_progress are lifecycle no-ops only after creation.
	if !t.sawCreated {
		if typ != "response.created" {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream ended without completion"}
		}
	}
	switch typ {
	case "response.created":
		return t.onCreated(ev, w, flush)
	case "response.queued", "response.in_progress":
		if rerr := r2aCheckEventKeys(ev, map[string]bool{"type": true, "sequence_number": true, "response": true}, typ); rerr != nil {
			return rerr
		}
		if rawResp, ok := ev["response"]; ok && !isNull(rawResp) {
			var obj map[string]json.RawMessage
			if err := json.Unmarshal(rawResp, &obj); err != nil || obj == nil {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
			}
			if rerr := t.validateStreamResponse(obj); rerr != nil {
				return rerr
			}
		}
		return nil
	case "response.output_item.added":
		return t.onItemAdded(ev, w, flush)
	case "response.content_part.added":
		return t.onPartAdded(ev)
	case "response.output_text.delta":
		return t.onTextDelta(ev, w, flush)
	case "response.output_text.done":
		return t.onTextDone(ev, w, flush)
	case "response.content_part.done":
		return t.onPartDone(ev)
	case "response.function_call_arguments.delta":
		return t.onArgsDelta(ev, w, flush)
	case "response.function_call_arguments.done":
		return t.onArgsDone(ev, w, flush)
	case "response.output_item.done":
		return t.onItemDone(ev)
	case "response.completed", "response.incomplete":
		return t.onTerminal(ev, typ == "response.incomplete", w, flush)
	case "response.failed":
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream reported an error"}
	case "error":
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream reported an error"}
	default:
		// Refusal deltas, reasoning summaries, media calls and any other
		// upstream feature have no Anthropic representation: fail rather
		// than silently dropping content the client would never see.
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", typ)}
	}
}

func r2aEventObject(ev map[string]json.RawMessage, key string) (map[string]json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	raw, ok := ev[key]
	if !ok || isNull(raw) {
		return nil, bad
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		return nil, bad
	}
	return obj, nil
}
