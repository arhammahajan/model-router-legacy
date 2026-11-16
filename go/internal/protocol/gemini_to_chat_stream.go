// Gemini -> Chat streaming: bounded incremental event/state machine shared
// by the SSE and JSON-array framings.
//
// Event/state contract (grounded in the current official Gemini REST
// contract; verify before broadening):
//
//   - Framings: `POST ...:streamGenerateContent` returns a streamed JSON
//     array by default; `?alt=sse` returns SSE `data:` frames with no
//     `event:`/`id:` fields and no `[DONE]` sentinel. Each frame/element is
//     one partial GenerateContentResponse.
//     (https://aistudio.google.com/api-reference/generate-content/stream-generate-content)
//   - Chunk = partial GenerateContentResponse: `usageMetadata` is present on
//     every chunk (running candidatesTokenCount; the last chunk is
//     authoritative); `modelVersion`/`responseId` repeat per chunk with a
//     constant responseId; `finishReason` appears only once, on the last
//     chunk; text deltas concatenate; the final chunk may carry an empty-text
//     part (parsers must not drop empty parts, and must keep reading until
//     finishReason appears).
//     (https://aistudio.google.com/api-reference/generate-content/stream-generate-content)
//   - Content parts: `text`, `functionCall{name,args,id?}`,
//     `functionResponse{name,response,id?}`, media, `thought`/`thoughtSignature`,
//     `executableCode`/`codeExecutionResult`.
//     (https://aistudio.google.com/api-reference/generate-content/generate-content)
//   - FunctionCall id is optional (v1beta1, Gemini 3+); the client echoes it
//     back in the matching functionResponse id. Parallel calls in one
//     response carry distinct ids; sequential steps repeat the contract per
//     turn.
//     (https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/models/function-calling)
//   - Partial-arg streaming (`partialArgs`/`willContinue`) is a separate
//     incremental-arg contract with JSON-Path deltas.
//     (https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/rest/Shared.Types/Content)
//     Initial scope supports only complete args objects; partialArgs and
//     willContinue=true are explicitly refused until reviewed.
//   - Thought signatures preserve reasoning state across turns and must be
//     returned verbatim in their original part; merging or dropping them
//     breaks multi-step tool use.
//     (https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/thought-signatures)
//     Initial scope has no reviewed thought mapping: any thought part,
//     thoughtSignature, or opaque signature fails closed (502), never
//     stripped or merged into ordinary text.
//   - Token accounting: promptTokenCount already includes the cached share;
//     totalTokenCount = prompt + candidates + tool-use prompt + thoughts.
//     (https://aistudio.google.com/api-reference/generate-content)
//     Initial scope supports only zero thought/tool-use accounting (nonzero
//     fails closed); totals and the cache subset are exact with overflow
//     checks, and Chat prompt_tokens never double-counts the cache.
//   - Finish reasons: STOP (natural/stop sequence), MAX_TOKENS,
//     SAFETY/RECITATION/BLOCKLIST/PROHIBITED_CONTENT/SPII and image-safety
//     variants, MALFORMED_FUNCTION_CALL, and others.
//     (https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/rest/v1/GenerateContentResponse)
//     Safety-family reasons map to Chat `content_filter`, never to an
//     ordinary stop; anything else without a reviewed mapping fails closed.
//   - Terminal rules are framing-distinct: SSE ends with the finishReason
//     chunk (no sentinel; return promptly without requiring EOF); the JSON
//     array ends with the finishReason element followed by the closing `]`
//     (EOF before `]` is truncation). Neither framing fabricates a finish or
//     `[DONE]` on truncation, and no events are accepted after the terminal.
//
// Downstream framing is Chat data-only chunks plus a terminal
// `data: [DONE]`. The translator returns promptly at the protocol terminal
// without requiring upstream EOF; bytes after the terminal belong to the
// next generation and are left unread. After commitment, downstream write
// failures stop upstream reads immediately; no synthetic `[DONE]` is emitted
// after a failure.
//
// Bounds: frames/elements MaxFrameBytes (8MB), one call MaxArgsChars (1MB),
// total args MaxStreamArgsChars (8MB), distinct tool calls 1024. Text deltas
// flush immediately with bounded hash/length counters; full text is never
// retained.
package protocol

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"hash"
	"io"
	"strings"
	"time"
)

// g2cStreamState is the shared Gemini->Chat stream translator state. Both
// framings drive it with one complete GenerateContentResponse object per
// frame/element; it emits Chat deltas immediately and the Chat terminal
// exactly once at the protocol terminal.
type g2cStreamState struct {
	publicModel  string
	includeUsage bool
	limits       Limits

	id        string
	created   int64
	started   bool
	response  string
	sawFinish bool
	finish    string
	blocked   bool
	done      bool

	promptTokens int
	candTokens   int
	cacheRead    int
	hasUsage     bool
	// chunkUsage tracks whether the chunk currently being handled carried
	// its own usageMetadata. Terminal chunks must carry authoritative
	// usage; intermediate counts are never borrowed at the terminal.
	chunkUsage bool

	textHash hash.Hash
	textLen  int

	slots       map[string]*g2cStreamCall
	slotOrder   []string
	nextChatIdx int
	totalArgs   int
}

// g2cStreamCall is one in-flight Gemini functionCall mapped onto a Chat
// tool_call index.
type g2cStreamCall struct {
	geminiID string
	chatID   string
	name     string
	args     string
	chatIdx  int
	emitted  bool
}

func newG2CStreamState(publicModel string, includeUsage bool, lim Limits) *g2cStreamState {
	return &g2cStreamState{
		publicModel:  publicModel,
		includeUsage: includeUsage,
		limits:       lim,
		id:           newChatID(true),
		created:      time.Now().Unix(),
		textHash:     sha256.New(),
		slots:        map[string]*g2cStreamCall{},
	}
}

func (s *g2cStreamState) writeChunk(w io.Writer, flush func(), payload map[string]any) *RouterError {
	var buf bytes.Buffer
	buf.WriteString("data: ")
	data, err := json.Marshal(payload)
	if err != nil {
		return &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream chunk"}
	}
	buf.Write(data)
	buf.WriteString("\n\n")
	// Bound the full downstream frame before writing: JSON escaping and
	// the Chat envelope can inflate a legal input frame, so the encoded
	// bytes (including framing) are checked, not the input size.
	if buf.Len() > s.limits.MaxFrameBytes {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream frame exceeds the size bound"}
	}
	if _, err := w.Write(buf.Bytes()); err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	if flush != nil {
		flush()
	}
	return nil
}

func (s *g2cStreamState) baseChunk() map[string]any {
	return map[string]any{
		"id": s.id, "object": "chat.completion.chunk", "created": s.created,
		"model": s.publicModel,
		"choices": []any{map[string]any{
			"index": 0, "delta": map[string]any{}, "finish_reason": nil,
		}},
	}
}

func (s *g2cStreamState) ensureStarted(w io.Writer, flush func()) *RouterError {
	if s.started {
		return nil
	}
	s.started = true
	payload := s.baseChunk()
	choices := payload["choices"].([]any)
	choice := choices[0].(map[string]any)
	choice["delta"] = map[string]any{"role": "assistant", "content": ""}
	return s.writeChunk(w, flush, payload)
}

// handleChunk processes one complete GenerateContentResponse object. It
// returns (terminal, rerr): terminal is true when this chunk carried the
// finishReason and the caller should complete the framing terminal
// (immediately for SSE; after the closing bracket for JSON arrays).
func (s *g2cStreamState) handleChunk(data []byte, w io.Writer, flush func()) (bool, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what)}
	}
	if s.sawFinish {
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream sent events after completion"}
	}
	s.chunkUsage = false
	var top map[string]json.RawMessage
	if err := json.Unmarshal(data, &top); err != nil || top == nil {
		return false, bad
	}
	if _, rerr := g2cValidateResponseEnvelope(data); rerr != nil {
		return false, rerr
	}
	// Response identity must stay constant across chunks.
	if rawRID, ok := top["responseId"]; ok && !isNull(rawRID) {
		var rid string
		if err := json.Unmarshal(rawRID, &rid); err != nil || rid == "" {
			return false, bad
		}
		if s.response == "" {
			s.response = rid
		} else if s.response != rid {
			return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream changed its response identity"}
		}
	}
	if rawPF, ok := top["promptFeedback"]; ok && !isNull(rawPF) {
		blocked, rerr := g2cPromptBlocked(rawPF)
		if rerr != nil {
			return false, rerr
		}
		if blocked {
			s.blocked = true
		}
	}
	rawCands, hasCands := top["candidates"]
	if !hasCands || isNull(rawCands) {
		// A candidacy-less chunk is only meaningful as a blocked-prompt
		// signal — and for a blocked prompt it IS the terminal: there is
		// no finishReason chunk to wait for. Usage rides the same chunk.
		if s.blocked {
			if len(s.slots) > 0 {
				return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned a contradictory blocked response"}
			}
			// Terminal usage is authoritative: this chunk must carry the
			// final counts. Borrowing earlier intermediate counts would
			// silently underreport the generation.
			chunkUsage := false
			if rawU, ok := top["usageMetadata"]; ok && !isNull(rawU) {
				p, c, cache, rerr := g2cParseUsage(rawU)
				if rerr != nil {
					return false, rerr
				}
				s.promptTokens, s.candTokens, s.cacheRead = p, c, cache
				s.hasUsage = true
				chunkUsage = true
			}
			if !chunkUsage {
				return false, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
			}
			s.sawFinish = true
			s.finish = "content_filter"
			return true, nil
		}
		return false, bad
	}
	var cands []json.RawMessage
	if err := json.Unmarshal(rawCands, &cands); err != nil || len(cands) != 1 {
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned multiple choices with no Chat representation"}
	}
	cand, rerr := strictObject(cands[0], map[string]bool{
		"content": true, "finishReason": true, "finishMessage": true,
		"safetyRatings": true, "citationMetadata": true, "groundingMetadata": true,
		"avgLogprobs": true, "logprobsResult": true, "index": true,
		"tokenCountMetadata": true, "continuationToken": true,
	}, "chunk.candidates[0]")
	if rerr != nil {
		return false, rerr
	}
	if rawIdx, ok := cand["index"]; ok && !isNull(rawIdx) {
		idx, rerr := responseInt(rawIdx)
		if rerr != nil || idx != 0 {
			return false, bad
		}
	}
	if rawSR, ok := cand["safetyRatings"]; ok && !isNull(rawSR) {
		if rerr := g2cAcceptEmptyRatings(rawSR); rerr != nil {
			return false, rerr
		}
	}
	for _, k := range []string{"citationMetadata", "groundingMetadata", "logprobsResult", "tokenCountMetadata"} {
		if rawV, ok := cand[k]; ok && !isNull(rawV) {
			return false, unrepresentable("chunk.candidates[0]." + k)
		}
	}
	if rawLP, ok := cand["avgLogprobs"]; ok && !isNull(rawLP) {
		var f float64
		if err := json.Unmarshal(rawLP, &f); err != nil || f != 0 {
			if err != nil {
				return false, bad
			}
			return false, unrepresentable("chunk.candidates[0].avgLogprobs")
		}
	}
	if rawCT, ok := cand["continuationToken"]; ok && !isNull(rawCT) {
		return false, unrepresentable("chunk.candidates[0].continuationToken")
	}
	if rawFM, ok := cand["finishMessage"]; ok && !isNull(rawFM) {
		var m string
		if err := json.Unmarshal(rawFM, &m); err != nil {
			return false, bad
		}
		if m != "" {
			return false, unrepresentable("chunk.candidates[0].finishMessage")
		}
	}
	var finish *string
	if rawF, ok := cand["finishReason"]; ok && !isNull(rawF) {
		var f string
		if err := json.Unmarshal(rawF, &f); err != nil {
			return false, bad
		}
		finish = &f
	}
	rawContent, ok := cand["content"]
	if !ok || isNull(rawContent) {
		if finish != nil && g2cIsFilterFinish(*finish) {
			rawContent = json.RawMessage(`{"parts":[]}`)
		} else {
			return false, bad
		}
	}
	if rerr := s.handleParts(rawContent, w, flush); rerr != nil {
		return false, rerr
	}
	if rawU, ok := top["usageMetadata"]; ok && !isNull(rawU) {
		p, c, cache, rerr := g2cParseUsage(rawU)
		if rerr != nil {
			return false, rerr
		}
		s.promptTokens, s.candTokens, s.cacheRead = p, c, cache
		s.hasUsage = true
		s.chunkUsage = true
	}
	if finish != nil {
		mapped, rerr := g2cFinishReason(*finish, len(s.slots) > 0)
		if rerr != nil {
			return false, rerr
		}
		// The terminal chunk carries the authoritative final counts.
		// Intermediate chunks may carry running counts, but a terminal
		// chunk without its own usageMetadata is incomplete: emitting
		// stale counts (or zeros) would silently misreport the
		// generation, so fail instead.
		if !s.chunkUsage {
			return false, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		if s.blocked && !g2cIsFilterFinish(*finish) {
			return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned a contradictory blocked response"}
		}
		if s.blocked && len(s.slots) > 0 {
			return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned a contradictory blocked response"}
		}
		if g2cIsFilterFinish(*finish) && len(s.slots) > 0 {
			return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream returned a contradictory blocked response"}
		}
		s.sawFinish = true
		s.finish = mapped
		// Every opened call must carry a complete args object now;
		// partial-arg streaming was already refused at arrival.
		for _, key := range s.slotOrder {
			slot := s.slots[key]
			args := slot.args
			if args == "" {
				args = "{}"
			}
			if _, rerr := g2cCompactArgsObject("chunk.functionCall.args", json.RawMessage(args), s.limits); rerr != nil {
				return false, rerr
			}
		}
		return true, nil
	}
	if s.blocked {
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned a contradictory blocked response"}
	}
	return false, nil
}

// handleParts validates one candidate content and emits Chat deltas
// immediately in parts order. Empty text parts are parsed (never dropped)
// and contribute no characters.
func (s *g2cStreamState) handleParts(raw json.RawMessage, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what)}
	}
	content, rerr := strictObject(raw, map[string]bool{
		"role": true, "parts": true,
	}, "chunk.candidates[0].content")
	if rerr != nil {
		return rerr
	}
	if rawRole, ok := content["role"]; ok && !isNull(rawRole) {
		var role string
		if err := json.Unmarshal(rawRole, &role); err != nil || (role != "model" && role != "assistant") {
			return bad
		}
	}
	rawParts, ok := content["parts"]
	if !ok || isNull(rawParts) {
		return bad
	}
	var parts []json.RawMessage
	if err := json.Unmarshal(rawParts, &parts); err != nil || parts == nil {
		return bad
	}
	if len(parts) > s.limits.MaxStreamBlocks+len(s.slots)+8 {
		// Cheap pre-check against part-count explosions; the exact per-call
		// and block bounds are enforced as identities materialize below.
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream exceeds the content block bound"}
	}
	for pi, praw := range parts {
		part, rerr := strictObject(praw, map[string]bool{
			"text": true, "functionCall": true, "functionResponse": true,
			"thought": true, "thoughtSignature": true, "inlineData": true,
			"fileData": true, "executableCode": true, "codeExecutionResult": true,
			"toolCall": true, "toolResponse": true, "mediaResolution": true,
			"videoMetadata": true, "partMetadata": true, "mediaProcessing": true,
		}, fmt.Sprintf("chunk.candidates[0].content.parts[%d]", pi))
		if rerr != nil {
			return rerr
		}
		// Part.data is a oneof union: at most one content payload may be
		// set per part. Multiple payloads are malformed upstream data.
		payloads := 0
		for _, k := range []string{"text", "inlineData", "fileData", "functionCall",
			"functionResponse", "executableCode", "codeExecutionResult"} {
			if rawV, ok := part[k]; ok && !isNull(rawV) {
				payloads++
			}
		}
		if payloads > 1 {
			return bad
		}
		if rawT, ok := part["thought"]; ok && !isNull(rawT) {
			var b bool
			if err := json.Unmarshal(rawT, &b); err != nil {
				return bad
			}
			if b {
				return unrepresentable(fmt.Sprintf("chunk.candidates[0].content.parts[%d].thought", pi))
			}
		}
		for _, k := range []string{"thoughtSignature", "inlineData", "fileData", "executableCode",
			"codeExecutionResult", "toolCall", "toolResponse", "mediaResolution", "videoMetadata",
			"partMetadata", "mediaProcessing", "functionResponse"} {
			if rawV, ok := part[k]; ok && !isNull(rawV) {
				return unrepresentable(fmt.Sprintf("chunk.candidates[0].content.parts[%d].%s", pi, k))
			}
		}
		if rawText, ok := part["text"]; ok && !isNull(rawText) {
			var t string
			if err := json.Unmarshal(rawText, &t); err != nil {
				return bad
			}
			if t != "" {
				if rerr := s.ensureStarted(w, flush); rerr != nil {
					return rerr
				}
				s.textHash.Write([]byte(t))
				s.textLen += len(t)
				payload := s.baseChunk()
				choices := payload["choices"].([]any)
				choice := choices[0].(map[string]any)
				choice["delta"] = map[string]any{"content": t}
				if rerr := s.writeChunk(w, flush, payload); rerr != nil {
					return rerr
				}
			}
		}
		if rawFC, ok := part["functionCall"]; ok && !isNull(rawFC) {
			if rerr := s.handleStreamCall(rawFC, pi, w, flush); rerr != nil {
				return rerr
			}
		}
	}
	return nil
}

// handleStreamCall validates one streamed functionCall (complete args only)
// and emits the Chat tool_call identity plus the args fragment immediately.
func (s *g2cStreamState) handleStreamCall(raw json.RawMessage, pi int, w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what)}
	}
	fc, rerr := strictObject(raw, map[string]bool{
		"name": true, "args": true, "id": true,
		"partialArgs": true, "willContinue": true, "thoughtSignature": true,
	}, fmt.Sprintf("chunk.candidates[0].content.parts[%d].functionCall", pi))
	if rerr != nil {
		return rerr
	}
	if rawPA, ok := fc["partialArgs"]; ok && !isNull(rawPA) {
		var arr []json.RawMessage
		if err := json.Unmarshal(rawPA, &arr); err != nil || len(arr) > 0 {
			return unrepresentable(fmt.Sprintf("chunk.candidates[0].content.parts[%d].functionCall.partialArgs", pi))
		}
	}
	if rawWC, ok := fc["willContinue"]; ok && !isNull(rawWC) {
		var b bool
		if err := json.Unmarshal(rawWC, &b); err != nil {
			return bad
		}
		if b {
			return unrepresentable(fmt.Sprintf("chunk.candidates[0].content.parts[%d].functionCall.willContinue", pi))
		}
	}
	if rawTS, ok := fc["thoughtSignature"]; ok && !isNull(rawTS) {
		return unrepresentable(fmt.Sprintf("chunk.candidates[0].content.parts[%d].functionCall.thoughtSignature", pi))
	}
	var name string
	if rawN, ok := fc["name"]; !ok || json.Unmarshal(rawN, &name) != nil || strings.TrimSpace(name) == "" {
		return bad
	}
	if err := validateToolName(name); err != nil {
		return bad
	}
	var key string
	if rawID, ok := fc["id"]; ok && !isNull(rawID) {
		var id string
		if err := json.Unmarshal(rawID, &id); err != nil || strings.TrimSpace(id) == "" {
			return bad
		}
		// Call IDs are opaque provider handles, never tool names:
		// preserve any bounded nonempty string exactly.
		if err := validateCallID(id, s.limits); err != nil {
			return bad
		}
		key = "id:" + id
	} else {
		// Router-owned compatibility identity, scoped to this stream.
		// Future chunks are unpredictable, so later collisions with a
		// supplied id fail closed at arrival; the suffix loop below
		// only avoids ids already seen.
		key = fmt.Sprintf("compat:%d", len(s.slotOrder))
	}
	args := "{}"
	if rawArgs, ok := fc["args"]; ok && !isNull(rawArgs) {
		compacted, rerr := g2cCompactArgsObject(
			fmt.Sprintf("chunk.candidates[0].content.parts[%d].functionCall.args", pi), rawArgs, s.limits)
		if rerr != nil {
			return rerr
		}
		args = string(compacted)
	}
	// Chat tool arguments must reassemble to a valid object, so the
	// (possibly empty) object is always emitted exactly once below and
	// its bytes always count toward the bounds — even "{}".
	if len(args) > s.limits.MaxArgsChars || s.totalArgs+len(args) > s.limits.MaxStreamArgsChars {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
	}
	slot, ok := s.slots[key]
	if ok {
		// Standard calls are complete objects arriving once; a repeated
		// call part restates an identity and contradicts the stream.
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned conflicting tool call identities"}
	}
	if len(s.slots) >= s.limits.MaxToolCalls {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
	}
	chatID := strings.TrimPrefix(key, "id:")
	if strings.HasPrefix(key, "compat:") {
		chatID = fmt.Sprintf("g2c-call-%d", len(s.slotOrder))
		// Avoid ids already seen in this stream. A later supplied id
		// colliding with a minted one fails closed at arrival (the
		// supplied branch above); no claim about future chunks is made.
		for dup := true; dup; {
			dup = false
			for _, other := range s.slots {
				if other.chatID == chatID {
					dup = true
					break
				}
			}
			if dup {
				chatID += "_r"
			}
		}
	} else {
		for _, other := range s.slots {
			if other.chatID == chatID {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
		}
	}
	if s.nextChatIdx >= s.limits.MaxStreamBlocks {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream exceeds the content block bound"}
	}
	slot = &g2cStreamCall{geminiID: key, chatID: chatID, name: name, chatIdx: s.nextChatIdx}
	s.nextChatIdx++
	s.slots[key] = slot
	s.slotOrder = append(s.slotOrder, key)
	if rerr := s.ensureStarted(w, flush); rerr != nil {
		return rerr
	}
	tc := map[string]any{"index": slot.chatIdx, "id": slot.chatID, "type": "function",
		"function": map[string]any{"name": slot.name, "arguments": ""}}
	payload := s.baseChunk()
	choices := payload["choices"].([]any)
	choice := choices[0].(map[string]any)
	choice["delta"] = map[string]any{"tool_calls": []any{tc}}
	if rerr := s.writeChunk(w, flush, payload); rerr != nil {
		return rerr
	}
	slot.emitted = true
	// The args object is emitted exactly once per call, even when it is
	// the empty object: downstream Chat arguments must reassemble to a
	// valid object, never to the empty string.
	slot.args = args
	s.totalArgs += len(args)
	tc = map[string]any{"index": slot.chatIdx, "function": map[string]any{"arguments": args}}
	payload = s.baseChunk()
	choices = payload["choices"].([]any)
	choice = choices[0].(map[string]any)
	choice["delta"] = map[string]any{"tool_calls": []any{tc}}
	return s.writeChunk(w, flush, payload)
}

// emitTerminal writes the Chat finish chunk (with usage when requested)
// followed by `data: [DONE]`. Callers invoke it exactly once at the
// framing-distinct protocol terminal; truncation paths never call it.
func (s *g2cStreamState) emitTerminal(w io.Writer, flush func()) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if !s.sawFinish {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream stream ended without completion"}
	}
	if !s.hasUsage {
		// Prompt accounting never arrived: emitting zeros would silently
		// underreport. Fail instead of guessing.
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if rerr := s.ensureStarted(w, flush); rerr != nil {
		return rerr
	}
	payload := s.baseChunk()
	choices := payload["choices"].([]any)
	choice := choices[0].(map[string]any)
	choice["delta"] = map[string]any{}
	choice["finish_reason"] = s.finish
	if s.includeUsage {
		total := s.promptTokens + s.candTokens
		if total < s.promptTokens || total < s.candTokens {
			return bad
		}
		usage := map[string]any{
			"prompt_tokens": s.promptTokens, "completion_tokens": s.candTokens, "total_tokens": total,
		}
		if s.cacheRead > 0 {
			usage["prompt_tokens_details"] = map[string]any{"cached_tokens": s.cacheRead}
		}
		payload["usage"] = usage
	}
	if rerr := s.writeChunk(w, flush, payload); rerr != nil {
		return rerr
	}
	if _, err := io.WriteString(w, "data: [DONE]\n\n"); err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	if flush != nil {
		flush()
	}
	s.done = true
	return nil
}
