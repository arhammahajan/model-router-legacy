// Chat -> Anthropic response translation: complete JSON responses. The
// streaming path lives below in ChatToAnthropicSSETranslator.
//
// The guiding rule for unrepresentable upstream features (audio, refusal
// streaming, logprobs, annotations, reasoning accounting, unknown stop
// reasons, unknown usage members) is: fail the translation with HTTP 502.
// A truncated or contradictory response never produces a success marker.
// Errors are value-free: they name field paths, never content or secrets.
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
)

// newAnthropicMessageID mints a nondeterministic Message ID. Conformance
// normalizes it.
func newAnthropicMessageID() string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return "msg_" + hex.EncodeToString(b[:])
}

// TranslateChatJSONToAnthropic converts one Chat Completions response into
// an Anthropic Messages response for the public model name.
func TranslateChatJSONToAnthropic(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var top map[string]json.RawMessage
	if err := dec.Decode(&top); err != nil || top == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	obj, rerr := strictObject(raw, map[string]bool{
		"id": true, "object": true, "created": true, "model": true,
		"choices": true, "usage": true, "system_fingerprint": true,
		"service_tier": true,
	}, "response")
	if rerr != nil {
		return nil, rerr
	}
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
	}
	if _, rerr := responseString(obj, "id"); rerr != nil {
		return nil, rerr
	}
	if _, rerr := responseString(obj, "model"); rerr != nil {
		return nil, rerr
	}
	if rawObj, ok := obj["object"]; ok && !isNull(rawObj) {
		var o string
		if err := json.Unmarshal(rawObj, &o); err != nil || o != "chat.completion" {
			return nil, bad
		}
	}
	if rawCreated, ok := obj["created"]; ok && !isNull(rawCreated) {
		if _, rerr := responseInt(rawCreated); rerr != nil {
			return nil, bad
		}
	}
	for _, k := range []string{"system_fingerprint", "service_tier"} {
		if rawV, ok := obj[k]; ok && !isNull(rawV) {
			var s string
			if err := json.Unmarshal(rawV, &s); err != nil {
				return nil, bad
			}
		}
	}
	rawChoices, ok := obj["choices"]
	if !ok || isNull(rawChoices) {
		return nil, bad
	}
	var choices []json.RawMessage
	if err := json.Unmarshal(rawChoices, &choices); err != nil || len(choices) != 1 {
		// Multiple choices have no single-Message representation.
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned multiple choices with no Anthropic representation"}
	}
	choice, rerr := strictObject(choices[0], map[string]bool{
		"index": true, "message": true, "finish_reason": true, "logprobs": true,
	}, "response.choices[0]")
	if rerr != nil {
		return nil, rerr
	}
	if rawIdx, ok := choice["index"]; ok && !isNull(rawIdx) {
		idx, rerr := responseInt(rawIdx)
		if rerr != nil || idx != 0 {
			return nil, bad
		}
	}
	if rawLP, ok := choice["logprobs"]; ok && !isNull(rawLP) {
		return nil, unrepresentable("response.choices[0].logprobs")
	}
	rawFinish, ok := choice["finish_reason"]
	if !ok || isNull(rawFinish) {
		return nil, bad
	}
	var finish string
	if err := json.Unmarshal(rawFinish, &finish); err != nil {
		return nil, bad
	}
	stop, rerr := anthropicStopReason(finish)
	if rerr != nil {
		return nil, rerr
	}
	rawMsg, ok := choice["message"]
	if !ok || isNull(rawMsg) {
		return nil, bad
	}
	text, calls, rerr := decodeChatResponseMessage(rawMsg, lim)
	if rerr != nil {
		return nil, rerr
	}
	if len(calls) > 0 && stop == "end_turn" {
		// Tool calls were returned; the stop reason must say so.
		stop = "tool_use"
	}
	rawUsage, ok := obj["usage"]
	if !ok || isNull(rawUsage) {
		return nil, bad
	}
	inTokens, outTokens, cacheRead, rerr := parseChatUsage(rawUsage)
	if rerr != nil {
		return nil, rerr
	}
	var content []any
	if text != "" || len(calls) == 0 {
		content = append(content, map[string]any{"type": "text", "text": text})
	} else {
		// Tool-only responses still need ordered content; the calls below
		// carry the payload, so no empty text lead is emitted.
		content = []any{}
	}
	for _, c := range calls {
		content = append(content, map[string]any{
			"type": "tool_use", "id": c.ID, "name": c.Name,
			"input": json.RawMessage(c.Arguments),
		})
	}
	if len(content) == 0 {
		content = []any{map[string]any{"type": "text", "text": ""}}
	}
	usage := map[string]any{"input_tokens": inTokens, "output_tokens": outTokens}
	if cacheRead > 0 {
		usage["cache_read_input_tokens"] = cacheRead
	}
	out := map[string]any{
		"id": newAnthropicMessageID(), "type": "message", "role": "assistant",
		"model": publicModel, "content": content,
		"stop_reason": stop, "stop_sequence": nil, "usage": usage,
	}
	data, err := json.Marshal(out)
	if err != nil {
		return nil, &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream response"}
	}
	return data, nil
}

// anthropicStopReason maps a Chat finish reason to the Anthropic stop
// reason. The deprecated function_call finish and any unknown reason fail
// closed: inventing a stop reason would misreport the generation.
func anthropicStopReason(finish string) (string, *RouterError) {
	switch finish {
	case "stop":
		return "end_turn", nil
	case "length":
		return "max_tokens", nil
	case "tool_calls":
		return "tool_use", nil
	case "content_filter":
		return "refusal", nil
	default:
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Anthropic representation", finish)}
	}
}

// decodeChatResponseMessage validates one Chat assistant message and splits
// it into ordered text and tool-call payloads.
func decodeChatResponseMessage(raw json.RawMessage, lim Limits) (string, []ToolCall, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
	}
	msg, rerr := strictObject(raw, map[string]bool{
		"role": true, "content": true, "tool_calls": true, "refusal": true,
		"audio": true, "function_call": true, "annotations": true, "name": true,
	}, "response.choices[0].message")
	if rerr != nil {
		return "", nil, rerr
	}
	var role string
	if rawRole, ok := msg["role"]; !ok || json.Unmarshal(rawRole, &role) != nil || role != "assistant" {
		return "", nil, bad
	}
	if rawName, ok := msg["name"]; ok && !isNull(rawName) {
		var name string
		if err := json.Unmarshal(rawName, &name); err != nil || name != "" {
			return "", nil, unrepresentable("response.choices[0].message.name")
		}
	}
	if rawAudio, ok := msg["audio"]; ok && !isNull(rawAudio) {
		return "", nil, unrepresentable("response.choices[0].message.audio")
	}
	if rawFn, ok := msg["function_call"]; ok && !isNull(rawFn) {
		return "", nil, unrepresentable("response.choices[0].message.function_call")
	}
	if rawAnn, ok := msg["annotations"]; ok && !isNull(rawAnn) {
		var anns []json.RawMessage
		if err := json.Unmarshal(rawAnn, &anns); err != nil || len(anns) > 0 {
			return "", nil, unrepresentable("response.choices[0].message.annotations")
		}
	}
	text := ""
	if rawC, ok := msg["content"]; ok && !isNull(rawC) {
		var s string
		if err := json.Unmarshal(rawC, &s); err != nil {
			return "", nil, bad
		}
		text = s
	}
	if rawRef, ok := msg["refusal"]; ok && !isNull(rawRef) {
		var refusal string
		if err := json.Unmarshal(rawRef, &refusal); err != nil {
			return "", nil, bad
		}
		if refusal != "" {
			text = refusal
		}
	}
	var calls []ToolCall
	if rawTC, ok := msg["tool_calls"]; ok && !isNull(rawTC) {
		var arr []json.RawMessage
		if err := json.Unmarshal(rawTC, &arr); err != nil {
			return "", nil, bad
		}
		seen := map[string]bool{}
		for ti, traw := range arr {
			tc, rerr := strictObject(traw, map[string]bool{
				"id": true, "type": true, "function": true,
			}, fmt.Sprintf("response.choices[0].message.tool_calls[%d]", ti))
			if rerr != nil {
				return "", nil, rerr
			}
			var id, typ string
			if rawID, ok := tc["id"]; !ok || json.Unmarshal(rawID, &id) != nil || strings.TrimSpace(id) == "" {
				return "", nil, bad
			}
			if rawT, ok := tc["type"]; ok && !isNull(rawT) {
				if err := json.Unmarshal(rawT, &typ); err != nil {
					return "", nil, bad
				}
			}
			if typ != "" && typ != "function" {
				return "", nil, unrepresentable(fmt.Sprintf("response.choices[0].message.tool_calls[%d].type", ti))
			}
			if seen[id] {
				return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
			seen[id] = true
			rawFn, ok := tc["function"]
			if !ok || isNull(rawFn) {
				return "", nil, bad
			}
			fn, rerr := strictObject(rawFn, map[string]bool{
				"name": true, "arguments": true,
			}, fmt.Sprintf("response.choices[0].message.tool_calls[%d].function", ti))
			if rerr != nil {
				return "", nil, rerr
			}
			var name string
			if rawN, ok := fn["name"]; !ok || json.Unmarshal(rawN, &name) != nil || strings.TrimSpace(name) == "" {
				return "", nil, bad
			}
			if err := validateToolName(name); err != nil {
				return "", nil, bad
			}
			args := json.RawMessage("{}")
			if rawArgs, ok := fn["arguments"]; ok && !isNull(rawArgs) {
				var s string
				if err := json.Unmarshal(rawArgs, &s); err != nil {
					return "", nil, bad
				}
				if strings.TrimSpace(s) != "" {
					compacted, rerr := compactChatArgs(
						fmt.Sprintf("response.choices[0].message.tool_calls[%d].function.arguments", ti), s, lim)
					if rerr != nil {
						return "", nil, rerr
					}
					args = compacted
				}
			}
			calls = append(calls, ToolCall{ID: id, Name: name, Arguments: args})
		}
		if len(calls) > lim.MaxToolCalls {
			return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
		}
	}
	return text, calls, nil
}

// compactChatArgs validates a JSON-stringified tool argument value: it must
// decode to a JSON object (never a scalar or array) and is preserved as
// compact raw JSON without a float64 round-trip, so large integers and
// number literals survive exactly.
func compactChatArgs(what, s string, lim Limits) (json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if len(s) > lim.MaxArgsChars {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
	}
	trimmed := bytes.TrimSpace([]byte(s))
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return nil, bad
	}
	var compact bytes.Buffer
	if err := json.Compact(&compact, []byte(s)); err != nil {
		return nil, bad
	}
	return json.RawMessage(compact.Bytes()), nil
}

// parseChatUsage validates one Chat usage object and returns Anthropic
// input, output and cached-input counts. Per the Chat Completions contract,
// prompt_tokens already includes cached tokens, while the Anthropic Messages
// contract excludes the cached bucket from input_tokens and reports it
// separately as cache_read_input_tokens. Returning prompt unchanged would
// double-count cached tokens when a caller sums input+cache_read, so the
// translator returns input = prompt - cached and requires cache <= prompt.
// total_tokens must equal prompt+completion exactly (with overflow check).
// Negative, fractional, quoted, overflowing, mismatched-total and
// cache>prompt counters are 502. Any other non-zero accounting detail
// (audio, image, reasoning, prediction tokens) has no Anthropic
// representation and fails closed. Unknown members fail closed.
//
// Forward relationship preserved: the Chat->Anthropic ingress path computes
// Chat prompt = Anthropic input+cache_creation+cache_read, so this reverse
// mapping (input = prompt-cached, cache_read = cached) round-trips the
// totals without double counting.
func parseChatUsage(raw json.RawMessage) (input, completion, cacheRead int, rerr *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
	}
	obj, rerr := strictObject(raw, map[string]bool{
		"prompt_tokens": true, "completion_tokens": true, "total_tokens": true,
		"prompt_tokens_details": true, "completion_tokens_details": true,
	}, "response.usage")
	if rerr != nil {
		return 0, 0, 0, rerr
	}
	var prompt, total int
	for _, k := range []string{"prompt_tokens", "completion_tokens", "total_tokens"} {
		rawN, ok := obj[k]
		if !ok || isNull(rawN) {
			return 0, 0, 0, bad
		}
		n, rerr := responseInt(rawN)
		if rerr != nil {
			return 0, 0, 0, rerr
		}
		switch k {
		case "prompt_tokens":
			prompt = n
		case "completion_tokens":
			completion = n
		case "total_tokens":
			total = n
		}
	}
	if rawDet, ok := obj["prompt_tokens_details"]; ok && !isNull(rawDet) {
		det, rerr := strictObject(rawDet, map[string]bool{
			"cached_tokens": true, "audio_tokens": true, "image_tokens": true,
			"text_tokens": true, "cache_write_tokens": true,
		}, "response.usage.prompt_tokens_details")
		if rerr != nil {
			return 0, 0, 0, rerr
		}
		for k, v := range det {
			if isNull(v) {
				continue
			}
			n, rerr := responseInt(v)
			if rerr != nil {
				return 0, 0, 0, bad
			}
			if k == "cached_tokens" {
				cacheRead = n
				continue
			}
			if n != 0 {
				return 0, 0, 0, unrepresentable("response.usage.prompt_tokens_details." + k)
			}
		}
	}
	if rawDet, ok := obj["completion_tokens_details"]; ok && !isNull(rawDet) {
		det, rerr := strictObject(rawDet, map[string]bool{
			"accepted_prediction_tokens": true, "audio_tokens": true,
			"reasoning_tokens": true, "rejected_prediction_tokens": true,
			"text_tokens": true,
		}, "response.usage.completion_tokens_details")
		if rerr != nil {
			return 0, 0, 0, rerr
		}
		for k, v := range det {
			if isNull(v) {
				continue
			}
			n, rerr := responseInt(v)
			if rerr != nil {
				return 0, 0, 0, bad
			}
			if n != 0 {
				return 0, 0, 0, unrepresentable("response.usage.completion_tokens_details." + k)
			}
		}
	}
	if prompt < 0 || completion < 0 {
		return 0, 0, 0, bad
	}
	if cacheRead < 0 || cacheRead > prompt {
		return 0, 0, 0, bad
	}
	// total_tokens must be exactly prompt+completion, with overflow check.
	sum := prompt + completion
	if sum < prompt || sum < completion {
		return 0, 0, 0, bad
	}
	if total != sum {
		return 0, 0, 0, bad
	}
	return prompt - cacheRead, completion, cacheRead, nil
}

// --- Streaming ---

// ChatToAnthropicSSETranslator converts a Chat SSE stream into Anthropic
// Messages SSE events, enforcing a typed stream state machine and all
// buffer bounds. A truncated stream (EOF before [DONE]), content before any
// start, duplicate finish markers, or any unrepresentable event is a
// failure, never a synthetic success.
//
// Usage accounting limitation: Chat reports prompt tokens only in the
// terminal usage chunk (OpenAI sends `"usage": null` on every other chunk,
// and the usage chunk may not arrive at all when a stream is interrupted —
// see the Chat streaming reference). The translator therefore cannot know
// input tokens when it must emit `message_start`, so it emits
// `usage: {input_tokens: 0, output_tokens: 0}` as an explicit placeholder
// and streams text and tool input incrementally without buffering the whole
// generation. The terminal `message_delta` carries the authoritative
// cumulative totals, including input tokens. This correction-in-delta is
// the same mechanism Anthropic itself uses when input accounting grows
// mid-stream (the web-search streaming example carries `input_tokens` in
// `message_delta`), and compliant accumulators apply the delta totals to
// the final message. A stream that ends without terminal usage fails
// instead of emitting an underreported total.
type ChatToAnthropicSSETranslator struct {
	PublicModel string
	Limits      Limits

	id           string
	started      bool
	sawFinish    bool
	finishReason string
	textIdx      int
	nextIndex    int
	slots        map[int]*ctaToolCall
	slotTotal    int
	totalArgs    int
	frameBytes   int
	hasUsage     bool
	promptTokens int
	completion   int
	cacheRead    int
	done         bool
}

type ctaToolCall struct {
	id      string
	name    string
	args    strings.Builder
	argsLen int
	sentLen int
	emitted bool
	anthIdx int
}

// Translate reads Chat SSE from r and writes Anthropic SSE events to w,
// calling flush after each frame. It returns nil only after a complete
// terminal sequence (finish_reason, terminal usage, [DONE]) with all blocks
// closed and a clean EOF; any truncation, missing usage, unfinished tool
// identity, invalid tool arguments, duplicate terminal markers, trailing
// data after [DONE], or unrepresentable event is an error. After [DONE] the
// translator drains to EOF so trailing invalid chunks cannot be silently
// accepted as success.
func (t *ChatToAnthropicSSETranslator) Translate(r io.Reader, w io.Writer, flush func()) *RouterError {
	t.id = newAnthropicMessageID()
	t.textIdx = -1
	t.slots = map[int]*ctaToolCall{}
	br := bufio.NewReaderSize(r, 64*1024)
	var dataLines []string
	emit := func() *RouterError {
		data := strings.Join(dataLines, "\n")
		dataLines = nil
		t.frameBytes = 0
		return t.handlePayload(data, w, flush)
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
		t.frameBytes += len(line) + 1
		if t.frameBytes > t.Limits.MaxFrameBytes {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream SSE frame exceeds the size bound"}
		}
		if line == "" {
			if len(dataLines) == 0 {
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
			// Chat streams carry no event names; framing from a proxy is
			// not part of the translated contract.
		case "data":
			dataLines = append(dataLines, value)
		default:
			// Unknown SSE field names are framing, not semantics; ignore.
		}
	}
}

func (t *ChatToAnthropicSSETranslator) writeEvent(w io.Writer, flush func(), name string, payload map[string]any) *RouterError {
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
	if _, err := w.Write(buf.Bytes()); err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	if flush != nil {
		flush()
	}
	return nil
}

func (t *ChatToAnthropicSSETranslator) ensureStarted(w io.Writer, flush func()) *RouterError {
	if t.started {
		return nil
	}
	t.started = true
	return t.writeEvent(w, flush, "message_start", map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id": t.id, "type": "message", "role": "assistant",
			"model": t.PublicModel, "content": []any{},
			"stop_reason": nil, "stop_sequence": nil,
			"usage": map[string]any{"input_tokens": 0, "output_tokens": 0},
		},
	})
}

func (t *ChatToAnthropicSSETranslator) failAfterCommit(w io.Writer, flush func()) {
	if !t.started {
		return
	}
	// Best effort: report the upstream failure in-band, then terminate
	// without a success marker. A write failure here is terminal anyway.
	_ = t.writeEvent(w, flush, "error", map[string]any{
		"type":  "error",
		"error": map[string]any{"type": "api_error", "message": "Upstream stream reported an error"},
	})
}

func (t *ChatToAnthropicSSETranslator) handlePayload(data string, w io.Writer, flush func()) *RouterError {
	if data == "[DONE]" {
		if t.done {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream sent a duplicate terminal marker"}
		}
		return t.handleDone(w, flush)
	}
	if t.done {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent events after completion"}
	}
	var chunk map[string]json.RawMessage
	if err := json.Unmarshal([]byte(data), &chunk); err != nil || chunk == nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if rawErr, ok := chunk["error"]; ok && !isNull(rawErr) {
		t.failAfterCommit(w, flush)
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream reported an error"}
	}
	top, rerr := strictObject(mustRaw(chunk), map[string]bool{
		"id": true, "object": true, "created": true, "model": true,
		"choices": true, "usage": true, "system_fingerprint": true,
		"service_tier": true,
	}, "chunk")
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "chunk")}
	}
	rawChoices, hasChoices := top["choices"]
	var choices []json.RawMessage
	if hasChoices && !isNull(rawChoices) {
		if err := json.Unmarshal(rawChoices, &choices); err != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
	}
	rawUsage, hasUsage := top["usage"]
	if len(choices) > 1 {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned multiple choices with no Anthropic representation"}
	}
	if len(choices) == 0 {
		// A choiceless chunk is only meaningful as the terminal usage
		// chunk; anything else has no ordered event to become.
		if !hasUsage || isNull(rawUsage) {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		return t.handleUsage(rawUsage)
	}
	if rerr := t.handleChoice(choices[0], w, flush); rerr != nil {
		return rerr
	}
	if hasUsage && !isNull(rawUsage) {
		return t.handleUsage(rawUsage)
	}
	return nil
}

func (t *ChatToAnthropicSSETranslator) handleUsage(raw json.RawMessage) *RouterError {
	if t.done {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent events after completion"}
	}
	// Usage is terminal accounting: it must arrive after the finish marker,
	// exactly once. Usage before finish, duplicate usage chunks, or counter
	// regressions never succeed.
	if !t.sawFinish {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent usage before completion"}
	}
	if t.hasUsage {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent duplicate usage"}
	}
	prompt, completion, cacheRead, rerr := parseChatUsage(raw)
	if rerr != nil {
		return rerr
	}
	t.promptTokens, t.completion, t.cacheRead = prompt, completion, cacheRead
	t.hasUsage = true
	return nil
}

func (t *ChatToAnthropicSSETranslator) handleChoice(raw json.RawMessage, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
	}
	choice, rerr := strictObject(raw, map[string]bool{
		"index": true, "delta": true, "finish_reason": true, "logprobs": true,
	}, "chunk.choices[0]")
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "chunk.choices[0]")}
	}
	if rawIdx, ok := choice["index"]; ok && !isNull(rawIdx) {
		idx, rerr := responseInt(rawIdx)
		if rerr != nil || idx != 0 {
			return bad
		}
	}
	if rawLP, ok := choice["logprobs"]; ok && !isNull(rawLP) {
		return unrepresentable("chunk.choices[0].logprobs")
	}
	var finish *string
	if rawF, ok := choice["finish_reason"]; ok && !isNull(rawF) {
		var f string
		if err := json.Unmarshal(rawF, &f); err != nil {
			return bad
		}
		finish = &f
	}
	rawDelta, ok := choice["delta"]
	if !ok || isNull(rawDelta) {
		if finish == nil {
			return bad
		}
		return t.handleFinish(*finish, w, flush)
	}
	delta, rerr := strictObject(rawDelta, map[string]bool{
		"role": true, "content": true, "tool_calls": true, "refusal": true,
		"function_call": true, "audio": true,
	}, "chunk.choices[0].delta")
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "chunk.choices[0].delta")}
	}
	if rawRole, ok := delta["role"]; ok && !isNull(rawRole) {
		var role string
		if err := json.Unmarshal(rawRole, &role); err != nil || role != "assistant" {
			return bad
		}
	}
	if rawRef, ok := delta["refusal"]; ok && !isNull(rawRef) {
		var refusal string
		if err := json.Unmarshal(rawRef, &refusal); err != nil {
			return bad
		}
		if refusal != "" {
			return unrepresentable("chunk.choices[0].delta.refusal")
		}
	}
	if rawFn, ok := delta["function_call"]; ok && !isNull(rawFn) {
		return unrepresentable("chunk.choices[0].delta.function_call")
	}
	if rawAudio, ok := delta["audio"]; ok && !isNull(rawAudio) {
		return unrepresentable("chunk.choices[0].delta.audio")
	}
	if t.sawFinish {
		// Terminal content is closed: anything but usage after the finish
		// marker contradicts the stream.
		for _, k := range []string{"content", "tool_calls"} {
			if rawV, ok := delta[k]; ok && !isNull(rawV) {
				if k == "content" {
					var s string
					if err := json.Unmarshal(rawV, &s); err != nil || s != "" {
						return bad
					}
					continue
				}
				var arr []json.RawMessage
				if err := json.Unmarshal(rawV, &arr); err != nil || len(arr) > 0 {
					return bad
				}
			}
		}
	} else {
		if rawC, ok := delta["content"]; ok && !isNull(rawC) {
			var s string
			if err := json.Unmarshal(rawC, &s); err != nil {
				return bad
			}
			if s != "" {
				if rerr := t.emitText(s, w, flush); rerr != nil {
					return rerr
				}
			}
		}
		if rawTC, ok := delta["tool_calls"]; ok && !isNull(rawTC) {
			var arr []json.RawMessage
			if err := json.Unmarshal(rawTC, &arr); err != nil {
				return bad
			}
			for _, traw := range arr {
				if rerr := t.emitToolFragment(traw, w, flush); rerr != nil {
					return rerr
				}
			}
		}
	}
	if finish != nil {
		return t.handleFinish(*finish, w, flush)
	}
	return nil
}

func (t *ChatToAnthropicSSETranslator) emitText(s string, w io.Writer, flush func()) *RouterError {
	if t.textIdx < 0 {
		if t.nextIndex >= t.Limits.MaxStreamBlocks {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream exceeds the content block bound"}
		}
		if rerr := t.ensureStarted(w, flush); rerr != nil {
			return rerr
		}
		t.textIdx = t.nextIndex
		t.nextIndex++
		if rerr := t.writeEvent(w, flush, "content_block_start", map[string]any{
			"type": "content_block_start", "index": t.textIdx,
			"content_block": map[string]any{"type": "text", "text": ""},
		}); rerr != nil {
			return rerr
		}
	}
	return t.writeEvent(w, flush, "content_block_delta", map[string]any{
		"type": "content_block_delta", "index": t.textIdx,
		"delta": map[string]any{"type": "text_delta", "text": s},
	})
}

func (t *ChatToAnthropicSSETranslator) emitToolFragment(raw json.RawMessage, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	entry, rerr := strictObject(raw, map[string]bool{
		"index": true, "id": true, "type": true, "function": true,
	}, "chunk.choices[0].delta.tool_calls")
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "chunk.choices[0].delta.tool_calls")}
	}
	rawIdx, ok := entry["index"]
	if !ok || isNull(rawIdx) {
		return bad
	}
	idx, rerr := streamIndex(rawIdx)
	if rerr != nil {
		return rerr
	}
	slot, ok := t.slots[idx]
	if !ok {
		if t.slotTotal >= t.Limits.MaxToolCalls {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
		}
		slot = &ctaToolCall{}
		t.slots[idx] = slot
		t.slotTotal++
	}
	if rawID, ok := entry["id"]; ok && !isNull(rawID) {
		var id string
		if err := json.Unmarshal(rawID, &id); err != nil {
			return bad
		}
		if id != "" {
			// Bound the identity buffer by the identity policy (1-64)
			// and the frame bound: unbounded id fragments are refused.
			if len(id) > 64 || len(id) > t.Limits.MaxFrameBytes {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
			if err := validateToolName(id); err != nil {
				return bad
			}
			if slot.id == "" {
				slot.id = id
			} else if slot.id != id {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
		}
	}
	var fragName, fragArgs string
	if rawFn, ok := entry["function"]; ok && !isNull(rawFn) {
		fn, rerr := strictObject(rawFn, map[string]bool{
			"name": true, "arguments": true,
		}, "chunk.choices[0].delta.tool_calls.function")
		if rerr != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "chunk.choices[0].delta.tool_calls.function")}
		}
		if rawN, ok := fn["name"]; ok && !isNull(rawN) {
			if err := json.Unmarshal(rawN, &fragName); err != nil {
				return bad
			}
		}
		if rawA, ok := fn["arguments"]; ok && !isNull(rawA) {
			if err := json.Unmarshal(rawA, &fragArgs); err != nil {
				return bad
			}
		}
	}
	if _, ok := entry["type"]; ok && !isNull(entry["type"]) {
		var typ string
		if err := json.Unmarshal(entry["type"], &typ); err != nil || (typ != "" && typ != "function") {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "chunk.choices[0].delta.tool_calls.type")}
		}
	}
	if fragName != "" {
		// Chat streams carry the function name in the first identity chunk;
		// fragmented names are provider variations with no reviewed mapping
		// and are explicitly rejected. Validate the name and bound the
		// buffer before emitting any identity.
		if len(fragName) > 64 || len(fragName) > t.Limits.MaxFrameBytes {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
		}
		if err := validateToolName(fragName); err != nil {
			return bad
		}
		if len(slot.name)+len(fragName) > 64 {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
		}
		if slot.name == "" {
			slot.name = fragName
		} else if slot.name != fragName {
			// A different non-empty name fragment is either a conflict or
			// an unsupported fragmented name: reject rather than emitting
			// an incomplete identity.
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting tool call identities"}
		}
	}
	if fragArgs != "" {
		if slot.argsLen+len(fragArgs) > t.Limits.MaxArgsChars ||
			t.totalArgs+len(fragArgs) > t.Limits.MaxStreamArgsChars {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
		}
		slot.args.WriteString(fragArgs)
		slot.argsLen += len(fragArgs)
		t.totalArgs += len(fragArgs)
	}
	if slot.id != "" && slot.name != "" && !slot.emitted {
		if t.nextIndex >= t.Limits.MaxStreamBlocks {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream exceeds the content block bound"}
		}
		if err := validateToolName(slot.id); err != nil {
			return bad
		}
		if err := validateToolName(slot.name); err != nil {
			return bad
		}
		for _, other := range t.slots {
			if other != slot && other.emitted && other.id == slot.id {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
		}
		if rerr := t.ensureStarted(w, flush); rerr != nil {
			return rerr
		}
		slot.anthIdx = t.nextIndex
		t.nextIndex++
		slot.emitted = true
		if rerr := t.writeEvent(w, flush, "content_block_start", map[string]any{
			"type": "content_block_start", "index": slot.anthIdx,
			"content_block": map[string]any{
				"type": "tool_use", "id": slot.id, "name": slot.name,
				"input": map[string]any{},
			},
		}); rerr != nil {
			return rerr
		}
	}
	if slot.emitted && slot.sentLen < slot.argsLen {
		pending := slot.args.String()[slot.sentLen:]
		slot.sentLen = slot.argsLen
		if pending != "" {
			return t.writeEvent(w, flush, "content_block_delta", map[string]any{
				"type": "content_block_delta", "index": slot.anthIdx,
				"delta": map[string]any{"type": "input_json_delta", "partial_json": pending},
			})
		}
	}
	return nil
}

func (t *ChatToAnthropicSSETranslator) handleFinish(finish string, w io.Writer, flush func()) *RouterError {
	if t.sawFinish {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent a duplicate finish marker"}
	}
	stop, rerr := anthropicStopReason(finish)
	if rerr != nil {
		t.failAfterCommit(w, flush)
		return rerr
	}
	t.sawFinish = true
	t.finishReason = stop
	// Validate and close every open block now: identities must be complete
	// and valid before any terminal accounting, arguments must already be
	// complete objects, and no further deltas may arrive.
	seenIDs := map[string]bool{}
	for _, slot := range t.slots {
		if !slot.emitted {
			// An incomplete fragment (missing id or name) is rejected
			// rather than emitting a guessed identity.
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream tool call is not valid JSON"}
		}
		if err := validateToolName(slot.id); err != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		if err := validateToolName(slot.name); err != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		if seenIDs[slot.id] {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting tool call identities"}
		}
		seenIDs[slot.id] = true
		raw := slot.args.String()
		if raw == "" {
			raw = "{}"
		}
		if _, rerr := compactChatArgs("chunk.choices[0].delta.tool_calls", raw, t.Limits); rerr != nil {
			t.failAfterCommit(w, flush)
			return rerr
		}
	}
	return nil
}

func (t *ChatToAnthropicSSETranslator) handleDone(w io.Writer, flush func()) *RouterError {
	if !t.sawFinish {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream ended without completion"}
	}
	if !t.hasUsage {
		// Prompt accounting never arrived: emitting zeros would silently
		// underreport, and buffering the generation to wait for it is
		// forbidden. Fail instead.
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	// Close blocks in index order, then report the terminal accounting.
	var order []int
	if t.textIdx >= 0 {
		order = append(order, t.textIdx)
	}
	for _, slot := range t.slots {
		if slot.emitted {
			order = append(order, slot.anthIdx)
		}
	}
	for i := 1; i < len(order); i++ {
		for j := i; j > 0 && order[j] < order[j-1]; j-- {
			order[j], order[j-1] = order[j-1], order[j]
		}
	}
	if len(order) == 0 {
		// An empty generation still needs ordered content.
		if rerr := t.ensureStarted(w, flush); rerr != nil {
			return rerr
		}
		order = append(order, t.nextIndex)
		if rerr := t.writeEvent(w, flush, "content_block_start", map[string]any{
			"type": "content_block_start", "index": t.nextIndex,
			"content_block": map[string]any{"type": "text", "text": ""},
		}); rerr != nil {
			return rerr
		}
		t.nextIndex++
	}
	for _, idx := range order {
		if rerr := t.writeEvent(w, flush, "content_block_stop", map[string]any{
			"type": "content_block_stop", "index": idx,
		}); rerr != nil {
			return rerr
		}
	}
	stop := t.finishReason
	anyTools := false
	for _, slot := range t.slots {
		if slot.emitted {
			anyTools = true
		}
	}
	if anyTools && stop == "end_turn" {
		stop = "tool_use"
	}
	usage := map[string]any{
		"input_tokens": t.promptTokens, "output_tokens": t.completion,
	}
	if t.cacheRead > 0 {
		usage["cache_read_input_tokens"] = t.cacheRead
	}
	if rerr := t.writeEvent(w, flush, "message_delta", map[string]any{
		"type": "message_delta",
		"delta": map[string]any{
			"stop_reason": stop, "stop_sequence": nil,
		},
		"usage": usage,
	}); rerr != nil {
		return rerr
	}
	if rerr := t.writeEvent(w, flush, "message_stop", map[string]any{"type": "message_stop"}); rerr != nil {
		return rerr
	}
	t.done = true
	return nil
}
