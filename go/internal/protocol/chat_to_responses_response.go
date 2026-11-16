// Chat -> Responses response translation: complete JSON responses and the
// bounded incremental SSE event path.
//
// The guiding rule for unrepresentable upstream features (audio, refusal
// streaming, logprobs, annotations, reasoning accounting beyond the native
// Responses reasoning-token bucket, unknown stop reasons, unknown usage
// members, multiple choices) is: fail the translation with HTTP 502, in
// both strict and lossy modes. A truncated or contradictory stream never
// produces a success marker. Errors are value-free: they name field paths,
// never content or secrets.
//
// Streaming design checkpoint: the Responses contract carries the complete
// response in its terminal event, so the translator accumulates the full
// output text and complete tool arguments explicitly under the Limits
// bounds (text state under MaxStreamArgsChars, arguments under the
// MaxArgsChars/MaxStreamArgsChars pair, items under MaxToolCalls). An
// oversize accumulation is a translation failure, never unbounded
// buffering. Usage arrives only in the terminal Chat chunk, so the
// response.created/in_progress events carry usage null and the terminal
// event carries the authoritative accounting.
//
// Source contracts:
//
//	Responses create/streaming (https://developers.openai.com/api/reference/resources/responses/methods/create,
//	.../streaming-events) and Chat completions
//	(https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).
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

// responsesNowUnix is the created_at clock, overridable in tests.
var responsesNowUnix = func() int64 { return time.Now().Unix() }

// newResponsesID mints nondeterministic response/item IDs. Conformance
// normalizes them. Generated item identities (fc_*) are always distinct
// from the upstream call identity (call_id) they restore.
func newResponsesID(prefix string) string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return prefix + "_" + hex.EncodeToString(b[:])
}

// responsesStrictObject decodes a JSON object, rejecting non-objects and
// any member outside the allowed set. `what` is a static field path for
// value-free diagnostics. It is the Responses-direction counterpart of
// strictObject, whose diagnostics name the Chat representation.
func responsesStrictObject(raw json.RawMessage, allowed map[string]bool, what string) (map[string]json.RawMessage, *RouterError) {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	keys := make([]string, 0, len(obj))
	for k := range obj {
		keys = append(keys, k)
	}
	sortResponsesStrings(keys)
	for _, k := range keys {
		if !allowed[k] {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what+"."+k)}
		}
	}
	return obj, nil
}

func sortResponsesStrings(s []string) {
	for i := 1; i < len(s); i++ {
		for j := i; j > 0 && s[j] < s[j-1]; j-- {
			s[j], s[j-1] = s[j-1], s[j]
		}
	}
}

// TranslateChatJSONToResponses converts one Chat Completions response into
// a Responses API response object for the public model name.
func TranslateChatJSONToResponses(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var top map[string]json.RawMessage
	if err := dec.Decode(&top); err != nil || top == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	obj, rerr := responsesStrictObject(raw, map[string]bool{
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
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what)}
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
		// Multiple output choices have no single-Response representation.
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned multiple choices with no Responses representation"}
	}
	choice, rerr := responsesStrictObject(choices[0], map[string]bool{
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
	status, incompleteReason, rerr := responsesTerminalStatus(finish)
	if rerr != nil {
		return nil, rerr
	}
	rawMsg, ok := choice["message"]
	if !ok || isNull(rawMsg) {
		return nil, bad
	}
	text, refusal, calls, rerr := decodeChatResponseMessageForResponses(rawMsg, lim)
	if rerr != nil {
		return nil, rerr
	}
	if status == "completed" && (finish == "tool_calls") && len(calls) == 0 {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned a tool finish with no tool calls"}
	}
	if len(calls) > 0 && status == "completed" && finish == "stop" {
		// Tool calls were returned; a stop marker is still complete.
	}
	rawUsage, ok := obj["usage"]
	if !ok || isNull(rawUsage) {
		return nil, bad
	}
	usage, rerr := parseChatUsageForResponses(rawUsage)
	if rerr != nil {
		return nil, rerr
	}
	itemStatus := "completed"
	if status == "incomplete" {
		itemStatus = "incomplete"
	}
	output := make([]any, 0, 1+len(calls))
	var content []any
	if text != "" {
		content = append(content, map[string]any{
			"type": "output_text", "text": text,
			"annotations": []any{}, "logprobs": []any{},
		})
	}
	if refusal != "" {
		content = append(content, map[string]any{"type": "refusal", "refusal": refusal})
	}
	if len(content) > 0 || len(calls) == 0 {
		if content == nil {
			content = []any{}
		}
		output = append(output, map[string]any{
			"type": "message", "id": newResponsesID("msg"),
			"status": itemStatus, "role": "assistant", "content": content,
		})
	}
	for _, c := range calls {
		output = append(output, map[string]any{
			"type": "function_call", "id": newResponsesID("fc"),
			"call_id": c.ID, "name": c.Name,
			"arguments": string(c.Arguments), "status": itemStatus,
		})
	}
	data, rerr := renderResponsesResponse(publicModel, responsesNowUnix(), status, incompleteReason, output, usage)
	if rerr != nil {
		return nil, rerr
	}
	return data, nil
}

// responsesTerminalStatus maps a Chat finish reason onto the Responses
// status contract. Length truncates to incomplete/max_output_tokens;
// content_filter is an explicit incomplete/content_filter refusal marker,
// never a fabricated completed message. The deprecated function_call
// finish carries no call ID and has no representation.
func responsesTerminalStatus(finish string) (status, incompleteReason string, rerr *RouterError) {
	switch finish {
	case "stop", "tool_calls":
		return "completed", "", nil
	case "length":
		return "incomplete", "max_output_tokens", nil
	case "content_filter":
		return "incomplete", "content_filter", nil
	default:
		return "", "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Responses representation", finish)}
	}
}

// decodeChatResponseMessageForResponses validates one Chat assistant message
// and splits it into ordered text, refusal and tool-call payloads.
func decodeChatResponseMessageForResponses(raw json.RawMessage, lim Limits) (string, string, []ToolCall, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what)}
	}
	msg, rerr := responsesStrictObject(raw, map[string]bool{
		"role": true, "content": true, "tool_calls": true, "refusal": true,
		"audio": true, "function_call": true, "annotations": true, "name": true,
	}, "response.choices[0].message")
	if rerr != nil {
		return "", "", nil, rerr
	}
	var role string
	if rawRole, ok := msg["role"]; !ok || json.Unmarshal(rawRole, &role) != nil || role != "assistant" {
		return "", "", nil, bad
	}
	if rawName, ok := msg["name"]; ok && !isNull(rawName) {
		var name string
		if err := json.Unmarshal(rawName, &name); err != nil || name != "" {
			return "", "", nil, unrepresentable("response.choices[0].message.name")
		}
	}
	if rawAudio, ok := msg["audio"]; ok && !isNull(rawAudio) {
		return "", "", nil, unrepresentable("response.choices[0].message.audio")
	}
	if rawFn, ok := msg["function_call"]; ok && !isNull(rawFn) {
		return "", "", nil, unrepresentable("response.choices[0].message.function_call")
	}
	if rawAnn, ok := msg["annotations"]; ok && !isNull(rawAnn) {
		var anns []json.RawMessage
		if err := json.Unmarshal(rawAnn, &anns); err != nil || len(anns) > 0 {
			return "", "", nil, unrepresentable("response.choices[0].message.annotations")
		}
	}
	text := ""
	if rawC, ok := msg["content"]; ok && !isNull(rawC) {
		var s string
		if err := json.Unmarshal(rawC, &s); err != nil {
			return "", "", nil, bad
		}
		text = s
	}
	refusal := ""
	if rawRef, ok := msg["refusal"]; ok && !isNull(rawRef) {
		var r string
		if err := json.Unmarshal(rawRef, &r); err != nil {
			return "", "", nil, bad
		}
		refusal = r
	}
	var calls []ToolCall
	if rawTC, ok := msg["tool_calls"]; ok && !isNull(rawTC) {
		var arr []json.RawMessage
		if err := json.Unmarshal(rawTC, &arr); err != nil {
			return "", "", nil, bad
		}
		seen := map[string]bool{}
		for ti, traw := range arr {
			tc, rerr := responsesStrictObject(traw, map[string]bool{
				"id": true, "type": true, "function": true,
			}, fmt.Sprintf("response.choices[0].message.tool_calls[%d]", ti))
			if rerr != nil {
				return "", "", nil, rerr
			}
			var id, typ string
			if rawID, ok := tc["id"]; !ok || json.Unmarshal(rawID, &id) != nil || strings.TrimSpace(id) == "" {
				return "", "", nil, bad
			}
			if rawT, ok := tc["type"]; ok && !isNull(rawT) {
				if err := json.Unmarshal(rawT, &typ); err != nil {
					return "", "", nil, bad
				}
			}
			if typ != "" && typ != "function" {
				return "", "", nil, unrepresentable(fmt.Sprintf("response.choices[0].message.tool_calls[%d].type", ti))
			}
			if err := validateCallID(id, lim); err != nil {
				return "", "", nil, bad
			}
			if seen[id] {
				return "", "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
			seen[id] = true
			rawFn, ok := tc["function"]
			if !ok || isNull(rawFn) {
				return "", "", nil, bad
			}
			fn, rerr := responsesStrictObject(rawFn, map[string]bool{
				"name": true, "arguments": true,
			}, fmt.Sprintf("response.choices[0].message.tool_calls[%d].function", ti))
			if rerr != nil {
				return "", "", nil, rerr
			}
			var name string
			if rawN, ok := fn["name"]; !ok || json.Unmarshal(rawN, &name) != nil || strings.TrimSpace(name) == "" {
				return "", "", nil, bad
			}
			if err := validateToolName(name); err != nil {
				return "", "", nil, bad
			}
			args := json.RawMessage("{}")
			if rawArgs, ok := fn["arguments"]; ok && !isNull(rawArgs) {
				var s string
				if err := json.Unmarshal(rawArgs, &s); err != nil {
					return "", "", nil, bad
				}
				if strings.TrimSpace(s) != "" {
					compacted, rerr := compactChatArgs(
						fmt.Sprintf("response.choices[0].message.tool_calls[%d].function.arguments", ti), s, lim)
					if rerr != nil {
						return "", "", nil, rerr
					}
					args = compacted
				}
			}
			calls = append(calls, ToolCall{ID: id, Name: name, Arguments: args})
		}
		if len(calls) > lim.MaxToolCalls {
			return "", "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
		}
	}
	return text, refusal, calls, nil
}

// parseChatUsageForResponses validates one Chat usage object and renders
// the Responses usage contract. Unlike the Anthropic bridge (which
// excludes the cached bucket from input_tokens), the Responses contract
// reports input_tokens as the full prompt total and breaks cached tokens
// out in input_tokens_details, so input = prompt with no subtraction and
// total must equal prompt+completion exactly. Reasoning tokens have a
// native Responses bucket and are carried over; any other nonzero
// accounting detail (audio, image, prediction tokens) has no Responses
// representation and fails closed. Unknown members fail closed.
func parseChatUsageForResponses(raw json.RawMessage) (map[string]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what)}
	}
	obj, rerr := responsesStrictObject(raw, map[string]bool{
		"prompt_tokens": true, "completion_tokens": true, "total_tokens": true,
		"prompt_tokens_details": true, "completion_tokens_details": true,
	}, "response.usage")
	if rerr != nil {
		return nil, rerr
	}
	var prompt, completion, total int
	for _, k := range []string{"prompt_tokens", "completion_tokens", "total_tokens"} {
		rawN, ok := obj[k]
		if !ok || isNull(rawN) {
			return nil, bad
		}
		n, rerr := responseInt(rawN)
		if rerr != nil {
			return nil, rerr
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
	cached, cacheWrite, reasoning := 0, 0, 0
	if rawDet, ok := obj["prompt_tokens_details"]; ok && !isNull(rawDet) {
		det, rerr := responsesStrictObject(rawDet, map[string]bool{
			"cached_tokens": true, "audio_tokens": true, "image_tokens": true,
			"text_tokens": true, "cache_write_tokens": true,
		}, "response.usage.prompt_tokens_details")
		if rerr != nil {
			return nil, rerr
		}
		for k, v := range det {
			if isNull(v) {
				continue
			}
			n, rerr := responseInt(v)
			if rerr != nil {
				return nil, bad
			}
			switch k {
			case "cached_tokens":
				cached = n
			case "cache_write_tokens":
				cacheWrite = n
			case "text_tokens":
				// Harmless accounting detail: the prompt total already
				// carries it, and Responses has no text-token bucket.
				continue
			default:
				if n != 0 {
					return nil, unrepresentable("response.usage.prompt_tokens_details." + k)
				}
			}
		}
	}
	if rawDet, ok := obj["completion_tokens_details"]; ok && !isNull(rawDet) {
		det, rerr := responsesStrictObject(rawDet, map[string]bool{
			"accepted_prediction_tokens": true, "audio_tokens": true,
			"reasoning_tokens": true, "rejected_prediction_tokens": true,
			"text_tokens": true,
		}, "response.usage.completion_tokens_details")
		if rerr != nil {
			return nil, rerr
		}
		for k, v := range det {
			if isNull(v) {
				continue
			}
			n, rerr := responseInt(v)
			if rerr != nil {
				return nil, bad
			}
			switch k {
			case "reasoning_tokens":
				reasoning = n
			case "text_tokens":
				// Harmless accounting detail: subsumed in the output total.
				continue
			default:
				if n != 0 {
					return nil, unrepresentable("response.usage.completion_tokens_details." + k)
				}
			}
		}
	}
	if cached < 0 || cached > prompt {
		return nil, bad
	}
	// Exact counter relationships from the Chat usage contract: cached and
	// written prompt buckets are subsets of the prompt total, reasoning is
	// a subset of the completion total. responseInt already rejects
	// negative, fractional, quoted and overflowing literals.
	if cacheWrite < 0 || cacheWrite > prompt {
		return nil, bad
	}
	if reasoning < 0 || reasoning > completion {
		return nil, bad
	}
	sum := prompt + completion
	if sum < prompt || sum < completion {
		return nil, bad
	}
	if total != sum {
		return nil, bad
	}
	return map[string]any{
		"input_tokens": prompt,
		"input_tokens_details": map[string]any{
			"cached_tokens": cached, "cache_write_tokens": cacheWrite,
		},
		"output_tokens":         completion,
		"output_tokens_details": map[string]any{"reasoning_tokens": reasoning},
		"total_tokens":          total,
	}, nil
}

// renderResponsesResponse renders the Responses envelope for one terminal
// response. usage may be nil (pre-commit events carry usage null); output
// items carry their final content.
func renderResponsesResponse(publicModel string, createdAt int64, status, incompleteReason string, output []any, usage map[string]any) ([]byte, *RouterError) {
	var incomplete any
	incomplete = nil
	if status == "incomplete" {
		incomplete = map[string]any{"reason": incompleteReason}
	}
	if output == nil {
		output = []any{}
	}
	out := map[string]any{
		"id": newResponsesID("resp"), "object": "response",
		"created_at": createdAt, "model": publicModel,
		"status": status, "error": nil,
		"incomplete_details": incomplete,
		"output":             output,
		"usage":              usage,
	}
	data, err := json.Marshal(out)
	if err != nil {
		return nil, &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream response"}
	}
	return data, nil
}

// --- Streaming ---

// ChatToResponsesSSETranslator converts a Chat SSE stream into Responses
// API SSE events, enforcing a typed stream state machine and all buffer
// bounds. A truncated stream (EOF before [DONE]), content before any
// start, duplicate finish markers, or any unrepresentable event is a
// failure, never a synthetic success.
//
// Accounting limitation mirrors the reverse path: Chat reports prompt
// tokens only in the terminal usage chunk, so response.created and
// response.in_progress carry usage null and the terminal completed event
// carries the authoritative totals. A stream that ends without terminal
// usage fails instead of emitting an underreported total.
type ChatToResponsesSSETranslator struct {
	PublicModel string
	Limits      Limits

	respID       string
	createdAt    int64
	seq          int
	started      bool
	sawFinish    bool
	finishReason string
	status       string
	incomplete   string
	text         strings.Builder
	textLen      int
	msgID        string
	textIdx      int
	nextIdx      int
	slots        map[int]*ctrToolCall
	slotTotal    int
	totalArgs    int
	frameBytes   int
	hasUsage     bool
	usage        map[string]any
	done         bool
}

type ctrToolCall struct {
	fcID      string
	callID    string
	name      string
	args      strings.Builder
	argsLen   int
	sentLen   int
	emitted   bool
	outIdx    int
	finished  bool
	finalArgs string
}

// Translate reads Chat SSE from r and writes Responses SSE events to w,
// calling flush after each frame. It returns nil promptly after a complete
// terminal sequence (finish_reason, terminal usage, [DONE]) with all blocks
// closed; EOF is not required after the protocol terminal and bytes after
// the terminal marker belong to the next generation and are left unread.
// Any truncation, missing usage, unfinished tool identity, invalid tool
// arguments, duplicate preterminal markers, or unrepresentable event is an
// error. No second error is invented after a successful completion.
func (t *ChatToResponsesSSETranslator) Translate(r io.Reader, w io.Writer, flush func()) *RouterError {
	t.respID = newResponsesID("resp")
	t.createdAt = responsesNowUnix()
	t.msgID = newResponsesID("msg")
	t.textIdx = -1
	t.nextIdx = 0
	t.slots = map[int]*ctrToolCall{}
	br := bufio.NewReaderSize(r, 64*1024)
	var dataLines []string
	emit := func() *RouterError {
		data := strings.Join(dataLines, "\n")
		dataLines = nil
		t.frameBytes = 0
		return t.handleResponsesPayload(data, w, flush)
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
			if t.done {
				// Protocol terminal reached: return without requiring
				// EOF. Bytes after [DONE] belong to the next generation.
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
			// Chat streams carry no event names; framing from a proxy is
			// not part of the translated contract.
		case "data":
			dataLines = append(dataLines, value)
		default:
			// Unknown SSE field names are framing, not semantics; ignore.
		}
	}
}

func (t *ChatToResponsesSSETranslator) writeResponsesEvent(w io.Writer, flush func(), name string, payload map[string]any) *RouterError {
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
	// The terminal response repeats the full text plus JSON escaping, which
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

// responsesSkeleton renders the response object shared by created,
// in_progress and terminal events. Usage is nil until the terminal
// accounting arrives; output carries the items known so far.
func (t *ChatToResponsesSSETranslator) responsesSkeleton(status string, incompleteReason string, output []any, usage map[string]any) map[string]any {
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

func (t *ChatToResponsesSSETranslator) ensureResponsesStarted(w io.Writer, flush func()) *RouterError {
	if t.started {
		return nil
	}
	t.started = true
	if rerr := t.writeResponsesEvent(w, flush, "response.created", map[string]any{
		"response": t.responsesSkeleton("in_progress", "", nil, nil),
	}); rerr != nil {
		return rerr
	}
	return t.writeResponsesEvent(w, flush, "response.in_progress", map[string]any{
		"response": t.responsesSkeleton("in_progress", "", nil, nil),
	})
}

func (t *ChatToResponsesSSETranslator) failResponsesAfterCommit(w io.Writer, flush func()) {
	if !t.started {
		return
	}
	// Best effort: report the upstream failure in-band, then terminate
	// without a success marker. A write failure here is terminal anyway.
	_ = t.writeResponsesEvent(w, flush, "response.failed", map[string]any{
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

func (t *ChatToResponsesSSETranslator) handleResponsesPayload(data string, w io.Writer, flush func()) *RouterError {
	if data == "[DONE]" {
		return t.handleResponsesDone(w, flush)
	}
	var chunk map[string]json.RawMessage
	if err := json.Unmarshal([]byte(data), &chunk); err != nil || chunk == nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if rawErr, ok := chunk["error"]; ok && !isNull(rawErr) {
		t.failResponsesAfterCommit(w, flush)
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream reported an error"}
	}
	top, rerr := responsesStrictObject(mustRaw(chunk), map[string]bool{
		"id": true, "object": true, "created": true, "model": true,
		"choices": true, "usage": true, "system_fingerprint": true,
		"service_tier": true,
	}, "chunk")
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", "chunk")}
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
			Msg: "Upstream returned multiple choices with no Responses representation"}
	}
	if len(choices) == 0 {
		// A choiceless chunk is only meaningful as the terminal usage
		// chunk; anything else has no ordered event to become.
		if !hasUsage || isNull(rawUsage) {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		return t.handleResponsesUsage(rawUsage)
	}
	if rerr := t.handleResponsesChoice(choices[0], w, flush); rerr != nil {
		return rerr
	}
	if hasUsage && !isNull(rawUsage) {
		return t.handleResponsesUsage(rawUsage)
	}
	return nil
}

func (t *ChatToResponsesSSETranslator) handleResponsesUsage(raw json.RawMessage) *RouterError {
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
	usage, rerr := parseChatUsageForResponses(raw)
	if rerr != nil {
		return rerr
	}
	t.usage = usage
	t.hasUsage = true
	return nil
}

func (t *ChatToResponsesSSETranslator) handleResponsesChoice(raw json.RawMessage, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what)}
	}
	choice, rerr := responsesStrictObject(raw, map[string]bool{
		"index": true, "delta": true, "finish_reason": true, "logprobs": true,
	}, "chunk.choices[0]")
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", "chunk.choices[0]")}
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
		return t.handleResponsesFinish(*finish, w, flush)
	}
	delta, rerr := responsesStrictObject(rawDelta, map[string]bool{
		"role": true, "content": true, "tool_calls": true, "refusal": true,
		"function_call": true, "audio": true,
	}, "chunk.choices[0].delta")
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", "chunk.choices[0].delta")}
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
				if rerr := t.emitResponsesText(s, w, flush); rerr != nil {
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
				if rerr := t.emitResponsesToolFragment(traw, w, flush); rerr != nil {
					return rerr
				}
			}
		}
	}
	if finish != nil {
		return t.handleResponsesFinish(*finish, w, flush)
	}
	return nil
}

func (t *ChatToResponsesSSETranslator) emitResponsesText(s string, w io.Writer, flush func()) *RouterError {
	// Aggregate state (retained text plus all tool args) stays bounded:
	// the terminal response repeats the full text, so unbounded retention
	// would be unbounded buffering.
	if t.textLen+len(s) > t.Limits.MaxStreamArgsChars ||
		t.textLen+t.totalArgs+len(s) > t.Limits.MaxStreamArgsChars {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream response text exceeds the size bound"}
	}
	if t.textIdx < 0 {
		if t.nextIdx >= t.Limits.MaxStreamBlocks {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream exceeds the content block bound"}
		}
		if rerr := t.ensureResponsesStarted(w, flush); rerr != nil {
			return rerr
		}
		t.textIdx = t.nextIdx
		t.nextIdx++
		if rerr := t.writeResponsesEvent(w, flush, "response.output_item.added", map[string]any{
			"output_index": t.textIdx,
			"item": map[string]any{
				"type": "message", "id": t.msgID,
				"status": "in_progress", "role": "assistant", "content": []any{},
			},
		}); rerr != nil {
			return rerr
		}
		if rerr := t.writeResponsesEvent(w, flush, "response.content_part.added", map[string]any{
			"item_id": t.msgID, "output_index": t.textIdx, "content_index": 0,
			"part": map[string]any{
				"type": "output_text", "text": "",
				"annotations": []any{}, "logprobs": []any{},
			},
		}); rerr != nil {
			return rerr
		}
	}
	t.text.WriteString(s)
	t.textLen += len(s)
	return t.writeResponsesEvent(w, flush, "response.output_text.delta", map[string]any{
		"item_id": t.msgID, "output_index": t.textIdx, "content_index": 0,
		"delta": s, "logprobs": []any{},
	})
}

func (t *ChatToResponsesSSETranslator) emitResponsesToolFragment(raw json.RawMessage, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	entry, rerr := responsesStrictObject(raw, map[string]bool{
		"index": true, "id": true, "type": true, "function": true,
	}, "chunk.choices[0].delta.tool_calls")
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", "chunk.choices[0].delta.tool_calls")}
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
		slot = &ctrToolCall{fcID: newResponsesID("fc")}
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
			if slot.callID == "" {
				slot.callID = id
			} else if slot.callID != id {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
		}
	}
	var fragName, fragArgs string
	if rawFn, ok := entry["function"]; ok && !isNull(rawFn) {
		fn, rerr := responsesStrictObject(rawFn, map[string]bool{
			"name": true, "arguments": true,
		}, "chunk.choices[0].delta.tool_calls.function")
		if rerr != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", "chunk.choices[0].delta.tool_calls.function")}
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
				Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", "chunk.choices[0].delta.tool_calls.type")}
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
			t.totalArgs+len(fragArgs) > t.Limits.MaxStreamArgsChars ||
			t.textLen+t.totalArgs+len(fragArgs) > t.Limits.MaxStreamArgsChars {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
		}
		slot.args.WriteString(fragArgs)
		slot.argsLen += len(fragArgs)
		t.totalArgs += len(fragArgs)
	}
	if slot.callID != "" && slot.name != "" && !slot.emitted {
		if t.nextIdx >= t.Limits.MaxStreamBlocks {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream exceeds the content block bound"}
		}
		if err := validateToolName(slot.callID); err != nil {
			return bad
		}
		if err := validateToolName(slot.name); err != nil {
			return bad
		}
		for _, other := range t.slots {
			if other != slot && other.emitted && other.callID == slot.callID {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
		}
		if rerr := t.ensureResponsesStarted(w, flush); rerr != nil {
			return rerr
		}
		slot.outIdx = t.nextIdx
		t.nextIdx++
		slot.emitted = true
		if rerr := t.writeResponsesEvent(w, flush, "response.output_item.added", map[string]any{
			"output_index": slot.outIdx,
			"item": map[string]any{
				"type": "function_call", "id": slot.fcID,
				"call_id": slot.callID, "name": slot.name,
				"arguments": "", "status": "in_progress",
			},
		}); rerr != nil {
			return rerr
		}
	}
	if slot.emitted && slot.sentLen < slot.argsLen {
		pending := slot.args.String()[slot.sentLen:]
		slot.sentLen = slot.argsLen
		if pending != "" {
			return t.writeResponsesEvent(w, flush, "response.function_call_arguments.delta", map[string]any{
				"item_id": slot.fcID, "output_index": slot.outIdx, "delta": pending,
			})
		}
	}
	return nil
}

// handleResponsesFinish validates and closes every open block
func (t *ChatToResponsesSSETranslator) handleResponsesFinish(finish string, w io.Writer, flush func()) *RouterError {
	if t.sawFinish {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent a duplicate finish marker"}
	}
	status, incomplete, rerr := responsesTerminalStatus(finish)
	if rerr != nil {
		t.failResponsesAfterCommit(w, flush)
		return rerr
	}
	t.sawFinish = true
	t.finishReason = finish
	t.status = status
	t.incomplete = incomplete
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
		if err := validateToolName(slot.callID); err != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		if err := validateToolName(slot.name); err != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		if seenIDs[slot.callID] {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting tool call identities"}
		}
		seenIDs[slot.callID] = true
		raw := slot.args.String()
		if raw == "" {
			raw = "{}"
		}
		if _, rerr := compactChatArgs("chunk.choices[0].delta.tool_calls", raw, t.Limits); rerr != nil {
			t.failResponsesAfterCommit(w, flush)
			return rerr
		}
		slot.finished = true
		slot.finalArgs = raw
	}
	return nil
}

func (t *ChatToResponsesSSETranslator) handleResponsesDone(w io.Writer, flush func()) *RouterError {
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
	// Ensure the stream committed even for empty generations: an empty
	// completion still needs its lifecycle events.
	if rerr := t.ensureResponsesStarted(w, flush); rerr != nil {
		return rerr
	}
	itemStatus := "completed"
	if t.status == "incomplete" {
		itemStatus = "incomplete"
	}
	output := []any{}
	var order []int
	if t.textIdx >= 0 {
		order = append(order, t.textIdx)
	}
	for _, slot := range t.slots {
		if slot.emitted {
			order = append(order, slot.outIdx)
		}
	}
	for i := 1; i < len(order); i++ {
		for j := i; j > 0 && order[j] < order[j-1]; j-- {
			order[j], order[j-1] = order[j-1], order[j]
		}
	}
	// Output indices must be unique across text and tools; a collision
	// means an allocator bug and must never silently drop a tool.
	seenIdx := map[int]bool{}
	for _, idx := range order {
		if seenIdx[idx] {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		seenIdx[idx] = true
	}
	byIdx := map[int]*ctrToolCall{}
	for _, slot := range t.slots {
		if slot.emitted {
			if _, dup := byIdx[slot.outIdx]; dup {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
			}
			byIdx[slot.outIdx] = slot
		}
	}
	fullText := t.text.String()
	for _, idx := range order {
		if t.textIdx >= 0 && idx == t.textIdx {
			if rerr := t.writeResponsesEvent(w, flush, "response.output_text.done", map[string]any{
				"item_id": t.msgID, "output_index": t.textIdx, "content_index": 0,
				"text": fullText, "logprobs": []any{},
			}); rerr != nil {
				return rerr
			}
			if rerr := t.writeResponsesEvent(w, flush, "response.content_part.done", map[string]any{
				"item_id": t.msgID, "output_index": t.textIdx, "content_index": 0,
				"part": map[string]any{
					"type": "output_text", "text": fullText,
					"annotations": []any{}, "logprobs": []any{},
				},
			}); rerr != nil {
				return rerr
			}
			if rerr := t.writeResponsesEvent(w, flush, "response.output_item.done", map[string]any{
				"output_index": t.textIdx,
				"item": map[string]any{
					"type": "message", "id": t.msgID,
					"status": itemStatus, "role": "assistant",
					"content": []any{map[string]any{
						"type": "output_text", "text": fullText,
						"annotations": []any{}, "logprobs": []any{},
					}},
				},
			}); rerr != nil {
				return rerr
			}
			output = append(output, map[string]any{
				"type": "message", "id": t.msgID,
				"status": itemStatus, "role": "assistant",
				"content": []any{map[string]any{
					"type": "output_text", "text": fullText,
					"annotations": []any{}, "logprobs": []any{},
				}},
			})
			continue
		}
		slot := byIdx[idx]
		if slot == nil {
			continue
		}
		args := slot.finalArgs
		if args == "" {
			args = "{}"
		}
		if rerr := t.writeResponsesEvent(w, flush, "response.function_call_arguments.done", map[string]any{
			"item_id": slot.fcID, "output_index": slot.outIdx, "arguments": args,
		}); rerr != nil {
			return rerr
		}
		if rerr := t.writeResponsesEvent(w, flush, "response.output_item.done", map[string]any{
			"output_index": slot.outIdx,
			"item": map[string]any{
				"type": "function_call", "id": slot.fcID,
				"call_id": slot.callID, "name": slot.name,
				"arguments": args, "status": itemStatus,
			},
		}); rerr != nil {
			return rerr
		}
		output = append(output, map[string]any{
			"type": "function_call", "id": slot.fcID,
			"call_id": slot.callID, "name": slot.name,
			"arguments": args, "status": itemStatus,
		})
	}
	terminal := "response.completed"
	if t.status == "incomplete" {
		terminal = "response.incomplete"
	}
	if rerr := t.writeResponsesEvent(w, flush, terminal, map[string]any{
		"response": t.responsesSkeleton(t.status, t.incomplete, output, t.usage),
	}); rerr != nil {
		return rerr
	}
	t.done = true
	return nil
}
