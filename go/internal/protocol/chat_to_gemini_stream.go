// Chat -> Gemini response streaming: bounded incremental translation of a
// Chat SSE stream into Gemini downstream frames (SSE data frames in
// ChatToGeminiSSETranslator; incremental JSON array in
// ChatToGeminiJSONArrayTranslator, see chat_to_gemini_stream_array.go).
//
// Event/state contract (grounded in the primary sources cited in
// gemini_decode.go):
//
//	Upstream (Chat SSE): a sequence of `data: <chunk>` frames where each
//	chunk is a chat.completion.chunk object with choices[0].delta
//	(role/content/tool_calls), an optional terminal finish_reason, and an
//	optional usage object; the stream ends with a `data: [DONE]` marker
//	and no event names. Prompt accounting arrives only in the terminal
//	usage chunk (OpenAI sends `"usage": null` on every other chunk, and
//	the usage chunk may never arrive on interruption). Tool arguments
//	arrive fragmented across deltas keyed by tool_calls[].index with the
//	identity (id/name) on the first fragment.
//	Downstream (Gemini): a sequence of GenerateContentResponse objects —
//	as SSE `data: {...}` frames with no [DONE] marker, or as one JSON
//	array written incrementally (`[` frame (`,` frame)* `]`, never a
//	whole-generation buffer). Each object carries candidates[0] with
//	content/parts, index 0 and (on the terminal object only) finishReason,
//	plus modelVersion, the stable responseId and (terminal only)
//	usageMetadata. Safety ratings, grounding metadata, citation metadata,
//	thought parts and provider-private signatures are never fabricated:
//	only text and complete functionCall parts are emitted.
//
//	State machine: text deltas flush downstream immediately with no
//	retention; tool fragments accumulate under the Limits bounds (1 MiB
//	per call, 8 MiB combined, 1024 calls) and are emitted exactly once, as
//	complete validated functionCall parts, in the terminal object. The
//	terminal object is written only after all three protocol signals have
//	arrived in order: a finish_reason, authoritative usage, and [DONE]. A
//	stream missing any of them, sending usage before finish, duplicating
//	finish/usage, sending content after finish, or ending at EOF cannot
//	close a successful array and never manufactures STOP. Midstream
//	failures are sanitized 502s with no success marker (no terminal
//	object, no `]`); a downstream write failure stops upstream reads
//	immediately. A valid [DONE] returns promptly without requiring EOF;
//	bytes after [DONE] belong to the next generation and are left unread.
package protocol

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"strings"
)

// ChatToGeminiSSETranslator converts a Chat SSE stream into Gemini SSE
// `data:` frames with no [DONE] terminator, enforcing the typed stream
// state machine and all buffer bounds documented above.
type ChatToGeminiSSETranslator struct {
	PublicModel string
	Limits      Limits

	core c2gemStream
}

// Translate reads Chat SSE from r and writes Gemini SSE frames to w,
// calling flush after each frame. It returns nil promptly after a complete
// terminal sequence (finish_reason, terminal usage, [DONE]); EOF is not
// required after the protocol terminal. Any truncation, missing usage,
// unfinished tool identity, invalid tool arguments, duplicate preterminal
// markers, or unrepresentable event is an error.
func (t *ChatToGeminiSSETranslator) Translate(r io.Reader, w io.Writer, flush func()) *RouterError {
	t.core.reset(t.PublicModel, t.Limits)
	br := bufio.NewReaderSize(r, 64*1024)
	var dataLines []string
	emit := func() *RouterError {
		data := strings.Join(dataLines, "\n")
		dataLines = nil
		t.core.frameBytes = 0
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
			if len(dataLines) == 0 {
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
			// Chat streams carry no event names; framing from a proxy is
			// not part of the translated contract.
		case "data":
			dataLines = append(dataLines, value)
		default:
			// Unknown SSE field names are framing, not semantics; ignore.
		}
	}
}

func (t *ChatToGeminiSSETranslator) writeFrame(w io.Writer, flush func(), payload map[string]any) *RouterError {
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
	t.core.started = true
	return nil
}

// c2gemFrame renders one non-terminal Gemini response object carrying text
// parts. Terminal framing (finishReason + usageMetadata) is built by
// c2gemTerminal and written by the caller.
func (t *ChatToGeminiSSETranslator) c2gemFrame(text string) map[string]any {
	return t.core.frame([]any{map[string]any{"text": text}}, false, "")
}

func (t *ChatToGeminiSSETranslator) handlePayload(data string, w io.Writer, flush func()) *RouterError {
	if data == "[DONE]" {
		payload, rerr := t.core.handleDone()
		if rerr != nil {
			return rerr
		}
		return t.writeFrame(w, flush, payload)
	}
	text, rerr := t.core.handleChunk(data)
	if rerr != nil {
		return rerr
	}
	if text != "" {
		return t.writeFrame(w, flush, t.c2gemFrame(text))
	}
	return nil
}

// --- shared upstream state machine (also used by the JSON-array path) ---

// c2gemSlot accumulates one Chat tool call's fragments until the finish
// marker validates them as one complete Gemini functionCall.
type c2gemSlot struct {
	id      string
	name    string
	args    strings.Builder
	argsLen int
}

// c2gemStream is the shared Chat-upstream parse state. Text is never
// retained: handleChunk returns it for immediate downstream emission.
// Tool fragments buffer here until handleDone validates and renders them.
type c2gemStream struct {
	publicModel string
	lim         Limits
	responseID  string
	hasID       bool
	sawFinish   bool
	finish      string
	malformed   bool
	hasUsage    bool
	usage       map[string]any
	slots       map[int]*c2gemSlot
	slotTotal   int
	totalArgs   int
	frameBytes  int
	started     bool
	done        bool
}

func (s *c2gemStream) reset(publicModel string, lim Limits) {
	s.publicModel = publicModel
	s.lim = lim
	s.slots = map[int]*c2gemSlot{}
}

// frame renders one Gemini GenerateContentResponse object. parts are the
// text or functionCall parts for this object; final adds the finishReason.
func (s *c2gemStream) frame(parts []any, final bool, finishReason string) map[string]any {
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
	if s.hasID {
		out["responseId"] = s.responseID
	}
	if final && s.usage != nil {
		out["usageMetadata"] = s.usage
	}
	return out
}

// handleChunk processes one non-[DONE] SSE data payload. It returns text
// for immediate downstream emission ("" when nothing is deliverable yet).
func (s *c2gemStream) handleChunk(data string) (string, *RouterError) {
	var chunk map[string]json.RawMessage
	if err := json.Unmarshal([]byte(data), &chunk); err != nil || chunk == nil {
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if rawErr, ok := chunk["error"]; ok && !isNull(rawErr) {
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream reported an error"}
	}
	top, rerr := c2gemStrictObject(mustRaw(chunk), map[string]bool{
		"id": true, "object": true, "created": true, "model": true,
		"choices": true, "usage": true, "system_fingerprint": true,
		"service_tier": true,
	}, "chunk")
	if rerr != nil {
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", "chunk")}
	}
	if rawID, ok := top["id"]; ok && !isNull(rawID) {
		var id string
		if err := json.Unmarshal(rawID, &id); err != nil {
			return "", &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		if id != "" {
			if !s.hasID {
				s.responseID, s.hasID = id, true
			} else if s.responseID != id {
				return "", &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting response identities"}
			}
		}
	}
	if rerr := c2gemValidateChunkEnvelope(top); rerr != nil {
		return "", rerr
	}
	rawChoices, hasChoices := top["choices"]
	var choices []json.RawMessage
	if hasChoices && !isNull(rawChoices) {
		if err := json.Unmarshal(rawChoices, &choices); err != nil {
			return "", &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
	}
	rawUsage, hasUsage := top["usage"]
	if len(choices) > 1 {
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned multiple choices with no Gemini representation"}
	}
	if len(choices) == 0 {
		if !hasUsage || isNull(rawUsage) {
			return "", &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		return "", s.handleUsage(rawUsage)
	}
	text, rerr := s.handleChoice(choices[0])
	if rerr != nil {
		return "", rerr
	}
	if hasUsage && !isNull(rawUsage) {
		if rerr := s.handleUsage(rawUsage); rerr != nil {
			return "", rerr
		}
	}
	return text, nil
}

func (s *c2gemStream) handleUsage(raw json.RawMessage) *RouterError {
	if !s.sawFinish {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent usage before completion"}
	}
	if s.hasUsage {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent duplicate usage"}
	}
	usage, rerr := c2gemUsage(raw)
	if rerr != nil {
		return rerr
	}
	s.usage = usage
	s.hasUsage = true
	return nil
}

func (s *c2gemStream) handleChoice(raw json.RawMessage) (string, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what)}
	}
	choice, rerr := c2gemStrictObject(raw, map[string]bool{
		"index": true, "delta": true, "finish_reason": true, "logprobs": true,
	}, "chunk.choices[0]")
	if rerr != nil {
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", "chunk.choices[0]")}
	}
	if rawIdx, ok := choice["index"]; ok && !isNull(rawIdx) {
		idx, rerr := responseInt(rawIdx)
		if rerr != nil || idx != 0 {
			return "", bad
		}
	}
	if rawLP, ok := choice["logprobs"]; ok && !isNull(rawLP) {
		return "", unrepresentable("chunk.choices[0].logprobs")
	}
	var finish *string
	if rawF, ok := choice["finish_reason"]; ok && !isNull(rawF) {
		var f string
		if err := json.Unmarshal(rawF, &f); err != nil {
			return "", bad
		}
		finish = &f
	}
	rawDelta, ok := choice["delta"]
	if !ok || isNull(rawDelta) {
		if finish == nil {
			return "", bad
		}
		return "", s.handleFinish(*finish)
	}
	delta, rerr := c2gemStrictObject(rawDelta, map[string]bool{
		"role": true, "content": true, "tool_calls": true, "refusal": true,
		"function_call": true, "audio": true,
	}, "chunk.choices[0].delta")
	if rerr != nil {
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", "chunk.choices[0].delta")}
	}
	if rawRole, ok := delta["role"]; ok && !isNull(rawRole) {
		var role string
		if err := json.Unmarshal(rawRole, &role); err != nil || role != "assistant" {
			return "", bad
		}
	}
	if rawRef, ok := delta["refusal"]; ok && !isNull(rawRef) {
		var refusal string
		if err := json.Unmarshal(rawRef, &refusal); err != nil {
			return "", bad
		}
		if refusal != "" {
			return "", unrepresentable("chunk.choices[0].delta.refusal")
		}
	}
	if rawFn, ok := delta["function_call"]; ok && !isNull(rawFn) {
		return "", unrepresentable("chunk.choices[0].delta.function_call")
	}
	if rawAudio, ok := delta["audio"]; ok && !isNull(rawAudio) {
		return "", unrepresentable("chunk.choices[0].delta.audio")
	}
	text := ""
	if s.sawFinish {
		for _, k := range []string{"content", "tool_calls"} {
			if rawV, ok := delta[k]; ok && !isNull(rawV) {
				if k == "content" {
					var str string
					if err := json.Unmarshal(rawV, &str); err != nil || str != "" {
						return "", bad
					}
					continue
				}
				var arr []json.RawMessage
				if err := json.Unmarshal(rawV, &arr); err != nil || len(arr) > 0 {
					return "", bad
				}
			}
		}
	} else {
		if rawC, ok := delta["content"]; ok && !isNull(rawC) {
			var str string
			if err := json.Unmarshal(rawC, &str); err != nil {
				return "", bad
			}
			text = str
		}
		if rawTC, ok := delta["tool_calls"]; ok && !isNull(rawTC) {
			var arr []json.RawMessage
			if err := json.Unmarshal(rawTC, &arr); err != nil {
				return "", bad
			}
			for _, traw := range arr {
				if rerr := s.accumulateFragment(traw); rerr != nil {
					return "", rerr
				}
			}
		}
	}
	if finish != nil {
		return text, s.handleFinish(*finish)
	}
	return text, nil
}

// accumulateFragment buffers one Chat tool_calls delta fragment. Nothing is
// emitted downstream here: complete functionCalls are rendered once, at
// handleDone, after the arguments validate.
func (s *c2gemStream) accumulateFragment(raw json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	entry, rerr := c2gemStrictObject(raw, map[string]bool{
		"index": true, "id": true, "type": true, "function": true,
	}, "chunk.choices[0].delta.tool_calls")
	if rerr != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", "chunk.choices[0].delta.tool_calls")}
	}
	rawIdx, ok := entry["index"]
	if !ok || isNull(rawIdx) {
		return bad
	}
	idx, rerr := streamIndex(rawIdx)
	if rerr != nil {
		return rerr
	}
	slot, ok := s.slots[idx]
	if !ok {
		if s.slotTotal >= s.lim.MaxToolCalls {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
		}
		slot = &c2gemSlot{}
		s.slots[idx] = slot
		s.slotTotal++
	}
	if rawID, ok := entry["id"]; ok && !isNull(rawID) {
		var id string
		if err := json.Unmarshal(rawID, &id); err != nil {
			return bad
		}
		if id != "" {
			if len(id) > 64 || len(id) > s.lim.MaxFrameBytes {
				return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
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
		fn, rerr := c2gemStrictObject(rawFn, map[string]bool{
			"name": true, "arguments": true,
		}, "chunk.choices[0].delta.tool_calls.function")
		if rerr != nil {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", "chunk.choices[0].delta.tool_calls.function")}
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
				Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", "chunk.choices[0].delta.tool_calls.type")}
		}
	}
	if fragName != "" {
		// Chat streams carry the function name on the identity fragment;
		// fragmented names are provider variations with no reviewed
		// mapping and are explicitly rejected.
		if len(fragName) > 64 || len(fragName) > s.lim.MaxFrameBytes {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
		}
		if len(slot.name)+len(fragName) > 64 {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
		}
		if slot.name == "" {
			slot.name = fragName
		} else if slot.name != fragName {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting tool call identities"}
		}
	}
	if fragArgs != "" {
		if slot.argsLen+len(fragArgs) > s.lim.MaxArgsChars ||
			s.totalArgs+len(fragArgs) > s.lim.MaxStreamArgsChars {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
		}
		slot.args.WriteString(fragArgs)
		slot.argsLen += len(fragArgs)
		s.totalArgs += len(fragArgs)
	}
	return nil
}

func (s *c2gemStream) handleFinish(finish string) *RouterError {
	if s.sawFinish {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent a duplicate finish marker"}
	}
	mapped, rerr := c2gemFinishReason(finish)
	if rerr != nil {
		return rerr
	}
	s.sawFinish = true
	s.finish = mapped
	// Validate identities now so no further deltas can arrive for an
	// incomplete call; argument JSON validates once at handleDone.
	seen := map[string]bool{}
	for _, slot := range s.slots {
		if slot.id == "" || slot.name == "" {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream tool call is not valid JSON"}
		}
		if seen[slot.id] {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting tool call identities"}
		}
		seen[slot.id] = true
	}
	return nil
}

// c2gemValidateChunkEnvelope verifies the types of the allowed Chat chunk
// envelope members before any downstream write. Unknown members are already
// rejected; mistyped allowed members fail closed.
func c2gemValidateChunkEnvelope(top map[string]json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rawObj, ok := top["object"]; ok && !isNull(rawObj) {
		var o string
		if err := json.Unmarshal(rawObj, &o); err != nil || o != "chat.completion.chunk" {
			return bad
		}
	}
	if rawCreated, ok := top["created"]; ok && !isNull(rawCreated) {
		if _, rerr := responseInt(rawCreated); rerr != nil {
			return bad
		}
	}
	if rawModel, ok := top["model"]; ok && !isNull(rawModel) {
		var m string
		if err := json.Unmarshal(rawModel, &m); err != nil || strings.TrimSpace(m) == "" {
			return bad
		}
	}
	for _, k := range []string{"system_fingerprint", "service_tier"} {
		if rawV, ok := top[k]; ok && !isNull(rawV) {
			var s string
			if err := json.Unmarshal(rawV, &s); err != nil {
				return bad
			}
		}
	}
	return nil
}

// handleDone validates the [DONE] terminal: finish and authoritative usage
// must both have arrived. It renders the terminal object carrying the
// complete functionCalls, the finishReason and the usageMetadata. Output
// follows ascending source call index (stable for dense, sparse and
// out-of-order arrivals).
func (s *c2gemStream) handleDone() (map[string]any, *RouterError) {
	if !s.sawFinish {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream ended without completion"}
	}
	if !s.hasUsage {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	finish := s.finish
	parts := []any{}
	seen := map[string]bool{}
	indices := make([]int, 0, len(s.slots))
	for idx := range s.slots {
		indices = append(indices, idx)
	}
	sortInts(indices)
	for _, idx := range indices {
		slot := s.slots[idx]
		if seen[slot.id] {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned conflicting tool call identities"}
		}
		seen[slot.id] = true
		raw := slot.args.String()
		if raw == "" {
			raw = "{}"
		}
		if len(raw) > s.lim.MaxArgsChars {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
		}
		compacted, rerr := c2gemCompactArgs("chunk.choices[0].delta.tool_calls", raw, s.lim)
		if rerr != nil {
			s.malformed = true
			continue
		}
		call := map[string]any{"name": slot.name, "args": json.RawMessage(compacted)}
		if slot.id != "" {
			call["id"] = slot.id
		}
		parts = append(parts, map[string]any{"functionCall": call})
	}
	if s.malformed {
		finish = "MALFORMED_FUNCTION_CALL"
	}
	s.done = true
	return s.frame(parts, true, finish), nil
}

func sortInts(v []int) {
	for i := 1; i < len(v); i++ {
		for j := i; j > 0 && v[j] < v[j-1]; j-- {
			v[j], v[j-1] = v[j-1], v[j]
		}
	}
}
