// Gemini -> Anthropic response translation: complete JSON responses. The
// streaming translators share the part/content validators below and live
// in gemini_to_anthropic_stream*.go.
//
// Guiding rule for unrepresentable upstream features (thought parts and
// thought signatures, opaque signatures, inline/file media, executable code
// and code execution results, server tool parts, function responses,
// grounding and citation payloads, logprobs, unknown finish reasons,
// nonzero reasoning or tool-use accounting, unknown usage members) is: fail
// the translation with HTTP 502. A truncated or contradictory response never
// produces a success marker. Blocked/refusal/safety semantics never become
// an ordinary completed response: prompt blocks and safety-family finish
// reasons map to refusal. Errors are value-free: they name field paths,
// never content or secrets.
//
// Call identity policy: Gemini functionCall.id (optional) is preserved
// exactly when supplied; every id must be a bounded nonempty string,
// unique within the response, and missing/duplicate/conflicting identities
// fail. Tool-name grammar is never imposed on these opaque handles. When
// the provider omits id for a call, the router mints a response-scoped
// compatibility id `g2a-call-<n>` (first free suffix after reserving all
// supplied ids, so minting never collides with a supplied id). Minted ids
// are router-owned, stable and unique only within this translated response;
// they are never claimed to be provider-issued.
//
// Usage accounting: per the REST contract, promptTokenCount already
// includes the cached share (cachedContentTokenCount), and totalTokenCount
// equals prompt + tool-use prompt + thoughts + candidates. The translatable
// scope supports only generations with zero thought and tool-use
// accounting: nonzero shares fail closed (there is no provable exact
// Anthropic bucket for them here), so total must equal
// prompt+candidates exactly. The Anthropic input_tokens bucket excludes
// cached traffic, so input equals prompt minus cache (subset-checked);
// the cached share is reported separately as cache_read_input_tokens.
// Totals and subsets use exact integer arithmetic with overflow checks.
// Unknown members fail closed, matching the reviewed bridges (null
// tolerance applies only at the envelope level). Usage is never
// underreported.
//
// Source contracts (verified November 2026, primary Google/Anthropic docs):
//
//	GenerateContentResponse/Candidate/usageMetadata (promptTokenCount still
//	includes cached content; totalTokenCount covers prompt + tool-use +
//	thoughts + candidates):
//	https://ai.google.dev/api/generate-content
//	Anthropic Messages (message object, stop reasons, tool_use blocks,
//	usage buckets including cache_read_input_tokens):
//	https://docs.anthropic.com/en/api/messages
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// g2aToolCall is one validated Gemini functionCall for Anthropic rendering.
type g2aToolCall struct {
	ID        string
	Name      string
	Arguments json.RawMessage
}

// g2aOrderedBlock is one Anthropic content block in upstream order: text
// runs stay text-first and calls ride in position, so a tool-first turn
// renders [tool_use, message] and an interleaved text->call->text turn
// renders [message, tool_use, message].
type g2aOrderedBlock struct {
	IsCall bool
	Text   string
	Call   g2aToolCall
}

// TranslateGeminiJSONToAnthropic converts one Gemini generateContent
// response into an Anthropic Messages response object for the public model
// name.
//
// Envelope policy: the standard envelope (candidates/content/parts/
// finishReason/usageMetadata/modelVersion/responseId, plus the harmless
// Vertex createTime default) is accepted. Documented request-echo-free
// responses carry nothing else; unknown null members are accepted as newer
// defaults, unknown non-null members fail closed.
func TranslateGeminiJSONToAnthropic(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var top map[string]json.RawMessage
	if err := dec.Decode(&top); err != nil || top == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	obj, rerr := g2aValidateResponseEnvelope(raw)
	if rerr != nil {
		return nil, rerr
	}
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}

	// Prompt blocks never become an ordinary message. Absent, null and
	// empty-array candidates are all coherent blocked shapes; a malformed
	// member or any nonempty candidates/content contradicts the block.
	rawCands, hasCands := obj["candidates"]
	cands, absent, malformed := geminiNormalizeCandidates(rawCands, hasCands)
	if malformed {
		return nil, bad
	}
	if rawPF, ok := obj["promptFeedback"]; ok && !isNull(rawPF) {
		blocked, rerr := g2aPromptBlocked(rawPF)
		if rerr != nil {
			return nil, rerr
		}
		if blocked {
			if !absent {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned a contradictory blocked response"}
			}
			return g2aBlockedResponse(publicModel, obj)
		}
	}

	if absent {
		return nil, bad
	}
	if len(cands) != 1 {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned multiple choices with no Anthropic representation"}
	}
	cand, rerr := r2aStrictObject(cands[0], map[string]bool{
		"content": true, "finishReason": true, "finishMessage": true,
		"safetyRatings": true, "citationMetadata": true, "groundingMetadata": true,
		"avgLogprobs": true, "logprobsResult": true, "index": true,
		"tokenCountMetadata": true, "continuationToken": true,
	}, "response.candidates[0]")
	if rerr != nil {
		return nil, rerr
	}
	if rawIdx, ok := cand["index"]; ok && !isNull(rawIdx) {
		idx, rerr := responseInt(rawIdx)
		if rerr != nil || idx != 0 {
			return nil, bad
		}
	}
	// Safety/citation/grounding/logprobs payloads have no Anthropic mapping.
	// Documented empty/absent members are harmless defaults; any populated
	// semantic content fails closed rather than being stripped.
	if rawSR, ok := cand["safetyRatings"]; ok && !isNull(rawSR) {
		if rerr := g2aAcceptEmptyRatings(rawSR); rerr != nil {
			return nil, rerr
		}
	}
	for _, k := range []string{"citationMetadata", "groundingMetadata", "logprobsResult", "tokenCountMetadata"} {
		if rawV, ok := cand[k]; ok && !isNull(rawV) {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.candidates[0]."+k)}
		}
	}
	if rawLP, ok := cand["avgLogprobs"]; ok && !isNull(rawLP) {
		var f float64
		if err := json.Unmarshal(rawLP, &f); err != nil || f != 0 {
			if err != nil {
				return nil, bad
			}
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.candidates[0].avgLogprobs")}
		}
	}
	if rawCT, ok := cand["continuationToken"]; ok && !isNull(rawCT) {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.candidates[0].continuationToken")}
	}
	if rawFM, ok := cand["finishMessage"]; ok && !isNull(rawFM) {
		var s string
		if err := json.Unmarshal(rawFM, &s); err != nil {
			return nil, bad
		}
		if s != "" {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", "response.candidates[0].finishMessage")}
		}
	}
	rawFinish, ok := cand["finishReason"]
	if !ok || isNull(rawFinish) {
		// An empty finish reason means the model has not stopped; a
		// complete response without one is invalid.
		return nil, bad
	}
	var finish string
	if err := json.Unmarshal(rawFinish, &finish); err != nil {
		return nil, bad
	}
	rawContent, ok := cand["content"]
	if !ok || isNull(rawContent) {
		// Safety-filtered candidates carry empty content with a filter
		// finish reason; otherwise content is required.
		if g2cIsFilterFinish(finish) {
			rawContent = json.RawMessage(`{"parts":[]}`)
		} else {
			return nil, bad
		}
	}
	blocks, rerr := g2aDecodeContent(rawContent, lim)
	if rerr != nil {
		return nil, rerr
	}
	stop, rerr := g2aFinishReason(finish)
	if rerr != nil {
		return nil, rerr
	}
	// A safety-filter terminal with tool calls contradicts the blocked
	// contract. Fail closed rather than emitting a filter+calls message.
	if stop == "refusal" {
		for _, b := range blocks {
			if b.IsCall {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned a contradictory blocked response"}
			}
		}
	}
	rawUsage, ok := obj["usageMetadata"]
	if !ok || isNull(rawUsage) {
		return nil, bad
	}
	input, completion, cacheRead, rerr := g2aParseUsage(rawUsage)
	if rerr != nil {
		return nil, rerr
	}
	hasCalls := false
	for _, b := range blocks {
		if b.IsCall {
			hasCalls = true
		}
	}
	if hasCalls && stop == "end_turn" {
		// Tool calls were returned; the stop reason must say so.
		stop = "tool_use"
	}

	content := g2aBuildContent(blocks)
	usage := map[string]any{"input_tokens": input, "output_tokens": completion}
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

// g2aFinishReason maps a Gemini finish reason onto the Anthropic stop
// contract. Length truncates to max_tokens; the safety family is an
// explicit refusal marker, never a fabricated completion; anything else
// without a reviewed mapping fails closed.
func g2aFinishReason(finish string) (string, *RouterError) {
	switch finish {
	case "STOP":
		return "end_turn", nil
	case "MAX_TOKENS":
		return "max_tokens", nil
	default:
		if g2cIsFilterFinish(finish) {
			return "refusal", nil
		}
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Anthropic representation", finish)}
	}
}

// g2aDecodeContent validates one candidate content into ordered blocks
// preserving upstream part order. Only text and complete functionCall
// parts are supported; thought parts and signatures, opaque signatures,
// media, executable code, server tools, function responses and partial-arg
// streaming all fail closed. Consecutive text parts coalesce into one
// message block so text->call->text keeps three blocks instead of
// collapsing to text-before-call.
func g2aDecodeContent(raw json.RawMessage, lim Limits) ([]g2aOrderedBlock, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	content, rerr := r2aStrictObject(raw, map[string]bool{
		"role": true, "parts": true,
	}, "response.candidates[0].content")
	if rerr != nil {
		return nil, rerr
	}
	if rerr := g2rCheckRole(content); rerr != nil {
		return nil, rerr
	}
	rawParts, ok := content["parts"]
	if !ok || isNull(rawParts) {
		return nil, bad
	}
	var parts []json.RawMessage
	if err := json.Unmarshal(rawParts, &parts); err != nil || parts == nil {
		return nil, bad
	}
	seenIDs := map[string]bool{}
	// Reserve every provider-supplied id before minting compatibility
	// ids, so a minted `g2a-call-n` never collides with a supplied one
	// regardless of part order. Duplicates are still diagnosed in the
	// main loop below; reservation only steers minting.
	reserved := map[string]bool{}
	for _, praw := range parts {
		var peek map[string]json.RawMessage
		if err := json.Unmarshal(praw, &peek); err != nil {
			continue // The main loop reports malformed parts.
		}
		rawFC, ok := peek["functionCall"]
		if !ok || isNull(rawFC) {
			continue
		}
		var fcPeek map[string]json.RawMessage
		if err := json.Unmarshal(rawFC, &fcPeek); err != nil {
			continue
		}
		rawID, ok := fcPeek["id"]
		if !ok || isNull(rawID) {
			continue
		}
		var id string
		if err := json.Unmarshal(rawID, &id); err != nil {
			continue
		}
		reserved[id] = true
	}
	// Router-owned compatibility ids for calls the provider left
	// unidentified. First free `g2a-call-<n>` suffix wins, skipping both
	// already-seen and reserved (later-supplied) ids.
	nextCompat := 0
	mintID := func() string {
		for {
			id := fmt.Sprintf("g2a-call-%d", nextCompat)
			nextCompat++
			if !seenIDs[id] && !reserved[id] {
				return id
			}
		}
	}
	var blocks []g2aOrderedBlock
	totalArgs := 0
	callCount := 0
	for pi, praw := range parts {
		part, rerr := r2aStrictObject(praw, map[string]bool{
			"text": true, "functionCall": true, "functionResponse": true,
			"thought": true, "thoughtSignature": true, "inlineData": true,
			"fileData": true, "executableCode": true, "codeExecutionResult": true,
			"toolCall": true, "toolResponse": true, "mediaResolution": true,
			"videoMetadata": true, "partMetadata": true, "mediaProcessing": true,
		}, fmt.Sprintf("response.candidates[0].content.parts[%d]", pi))
		if rerr != nil {
			return nil, rerr
		}
		if rerr := checkGeminiPartPayloads(part, pi, "response.candidates[0].content", "Anthropic"); rerr != nil {
			return nil, rerr
		}
		if rawText, ok := part["text"]; ok && !isNull(rawText) {
			var s string
			if err := json.Unmarshal(rawText, &s); err != nil {
				return nil, bad
			}
			// Empty text parts carry no characters and create no block;
			// nonempty runs coalesce so text->call->text keeps three
			// blocks instead of collapsing to text-before-call.
			if s != "" {
				if len(blocks) > 0 && !blocks[len(blocks)-1].IsCall {
					blocks[len(blocks)-1].Text += s
				} else {
					blocks = append(blocks, g2aOrderedBlock{Text: s})
				}
			}
		}
		if rawFC, ok := part["functionCall"]; ok && !isNull(rawFC) {
			name, id, hasID, args, rerr := parseGeminiFunctionCall(rawFC, pi, lim, "response.candidates[0].content", "Anthropic")
			if rerr != nil {
				return nil, rerr
			}
			if !hasID {
				id = mintID()
			}
			if seenIDs[id] {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
			seenIDs[id] = true
			totalArgs += len(args)
			if totalArgs > lim.MaxStreamArgsChars {
				return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
			callCount++
			blocks = append(blocks, g2aOrderedBlock{IsCall: true, Call: g2aToolCall{ID: id, Name: name, Arguments: args}})
		}
	}
	if callCount > lim.MaxToolCalls {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
	}
	return blocks, nil
}

// g2aBuildContent renders the Anthropic content array preserving upstream
// part order: each text run becomes one text block and each call becomes
// one tool_use block in order. A calls-only turn emits just the tool_use
// blocks; an empty turn emits one empty text block so content is never
// empty.
func g2aBuildContent(blocks []g2aOrderedBlock) []any {
	content := make([]any, 0, len(blocks)+1)
	for _, b := range blocks {
		if b.IsCall {
			c := b.Call
			content = append(content, map[string]any{
				"type": "tool_use", "id": c.ID, "name": c.Name,
				"input": json.RawMessage(append(json.RawMessage(nil), c.Arguments...)),
			})
			continue
		}
		if b.Text == "" {
			continue
		}
		content = append(content, map[string]any{"type": "text", "text": b.Text})
	}
	if len(content) == 0 {
		content = append(content, map[string]any{"type": "text", "text": ""})
	}
	return content
}

// g2aAcceptEmptyRatings accepts documented empty safety rating defaults.
// Any populated rating (blocked or probability-bearing) carries filter
// semantics and fails closed rather than being stripped.
func g2aAcceptEmptyRatings(raw json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
	}
	var arr []json.RawMessage
	if err := json.Unmarshal(raw, &arr); err != nil {
		return bad
	}
	for i, rraw := range arr {
		rating, rerr := r2aStrictObject(rraw, map[string]bool{
			"category": true, "probability": true, "blocked": true, "severity": true,
		}, fmt.Sprintf("response.candidates[0].safetyRatings[%d]", i))
		if rerr != nil {
			return rerr
		}
		if rawB, ok := rating["blocked"]; ok && !isNull(rawB) {
			var b bool
			if err := json.Unmarshal(rawB, &b); err != nil {
				return bad
			}
			if b {
				return unrepresentable("response.candidates[0].safetyRatings")
			}
		}
		if rawP, ok := rating["probability"]; ok && !isNull(rawP) {
			var p string
			if err := json.Unmarshal(rawP, &p); err != nil {
				return bad
			}
			switch p {
			case "NEGLIGIBLE", "HARM_PROBABILITY_UNSPECIFIED":
			default:
				return unrepresentable("response.candidates[0].safetyRatings")
			}
		}
		for _, k := range []string{"category", "severity"} {
			if rawV, ok := rating[k]; ok && !isNull(rawV) {
				var s string
				if err := json.Unmarshal(rawV, &s); err != nil || s == "" {
					return bad
				}
			}
		}
	}
	return nil
}

// g2aBlockedResponse renders a prompt-blocked generation as an Anthropic
// refusal message with one empty text block. Usage is still required and
// validated; totals must be exact.
func g2aBlockedResponse(publicModel string, obj map[string]json.RawMessage) ([]byte, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	rawUsage, ok := obj["usageMetadata"]
	if !ok || isNull(rawUsage) {
		return nil, bad
	}
	input, completion, cacheRead, rerr := g2aParseUsage(rawUsage)
	if rerr != nil {
		return nil, rerr
	}
	usage := map[string]any{"input_tokens": input, "output_tokens": completion}
	if cacheRead > 0 {
		usage["cache_read_input_tokens"] = cacheRead
	}
	out := map[string]any{
		"id": newAnthropicMessageID(), "type": "message", "role": "assistant",
		"model":       publicModel,
		"content":     []any{map[string]any{"type": "text", "text": ""}},
		"stop_reason": "refusal", "stop_sequence": nil, "usage": usage,
	}
	data, err := json.Marshal(out)
	if err != nil {
		return nil, &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream response"}
	}
	return data, nil
}

// g2aPromptBlocked reports whether promptFeedback carries a blocking
// reason. UNSPECIFIED/absent/null means not blocked.
func g2aPromptBlocked(raw json.RawMessage) (bool, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	pf, rerr := r2aStrictObject(raw, map[string]bool{
		"blockReason": true, "safetyRatings": true,
	}, "response.promptFeedback")
	if rerr != nil {
		return false, rerr
	}
	if rawSR, ok := pf["safetyRatings"]; ok && !isNull(rawSR) {
		var arr []json.RawMessage
		if err := json.Unmarshal(rawSR, &arr); err != nil {
			return false, bad
		}
	}
	rawBR, ok := pf["blockReason"]
	if !ok || isNull(rawBR) {
		return false, nil
	}
	var reason string
	if err := json.Unmarshal(rawBR, &reason); err != nil {
		return false, bad
	}
	switch reason {
	case "", "BLOCK_REASON_UNSPECIFIED", "BLOCK_REASON_UNKNOWN":
		return false, nil
	case "SAFETY", "OTHER", "BLOCKLIST", "PROHIBITED_CONTENT", "IMAGE_SAFETY":
		return true, nil
	default:
		return false, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Anthropic representation", "response.promptFeedback.blockReason")}
	}
}

// g2aParseUsage validates one Gemini usageMetadata object and returns the
// Anthropic input/output/cache_read totals. Per the REST contract,
// promptTokenCount already includes the cached share
// (cachedContentTokenCount), while the Anthropic Messages contract
// excludes the cached bucket from input_tokens and reports it separately
// as cache_read_input_tokens. Returning prompt unchanged would
// double-count cached tokens when a caller sums input+cache_read, so the
// translator returns input = prompt - cached and requires cache <=
// prompt. The translatable scope supports only generations with zero
// thought and tool-use accounting: nonzero shares fail closed, so total
// must equal prompt+candidates exactly. Totals and subsets use exact
// integer arithmetic with overflow checks. Unknown members fail closed,
// matching the reviewed bridges (null tolerance applies only at the
// envelope level).
func g2aParseUsage(raw json.RawMessage) (input, completion, cacheRead int, rerr *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
	}
	obj, rerr := r2aStrictObject(raw, map[string]bool{
		"promptTokenCount": true, "candidatesTokenCount": true, "totalTokenCount": true,
		"cachedContentTokenCount": true, "thoughtsTokenCount": true, "toolUsePromptTokenCount": true,
		"promptTokensDetails": true, "cacheTokensDetails": true, "candidatesTokensDetails": true,
		"toolUsePromptTokensDetails": true, "trafficType": true,
	}, "response.usageMetadata")
	if rerr != nil {
		return 0, 0, 0, rerr
	}
	var prompt, total int
	for _, k := range []string{"promptTokenCount", "candidatesTokenCount", "totalTokenCount"} {
		rawN, ok := obj[k]
		if !ok || isNull(rawN) {
			return 0, 0, 0, bad
		}
		n, rerr := responseInt(rawN)
		if rerr != nil {
			return 0, 0, 0, rerr
		}
		switch k {
		case "promptTokenCount":
			prompt = n
		case "candidatesTokenCount":
			completion = n
		case "totalTokenCount":
			total = n
		}
	}
	cache := 0
	if rawC, ok := obj["cachedContentTokenCount"]; ok && !isNull(rawC) {
		n, rerr := responseInt(rawC)
		if rerr != nil {
			return 0, 0, 0, rerr
		}
		cache = n
	}
	for _, k := range []string{"thoughtsTokenCount", "toolUsePromptTokenCount"} {
		if rawV, ok := obj[k]; ok && !isNull(rawV) {
			n, rerr := responseInt(rawV)
			if rerr != nil {
				return 0, 0, 0, rerr
			}
			if n != 0 {
				return 0, 0, 0, unrepresentable("response.usageMetadata." + k)
			}
		}
	}
	for _, k := range []string{"promptTokensDetails", "cacheTokensDetails", "candidatesTokensDetails", "toolUsePromptTokensDetails"} {
		if rawV, ok := obj[k]; ok && !isNull(rawV) {
			var arr []json.RawMessage
			if err := json.Unmarshal(rawV, &arr); err != nil {
				return 0, 0, 0, bad
			}
			if len(arr) > 0 {
				return 0, 0, 0, unrepresentable("response.usageMetadata." + k)
			}
		}
	}
	if rawT, ok := obj["trafficType"]; ok && !isNull(rawT) {
		var s string
		if err := json.Unmarshal(rawT, &s); err != nil || s == "" {
			return 0, 0, 0, bad
		}
	}
	if prompt < 0 || completion < 0 {
		return 0, 0, 0, bad
	}
	if cache < 0 || cache > prompt {
		return 0, 0, 0, bad
	}
	// No double counting: prompt already includes the cached share, so
	// Anthropic input_tokens equals prompt minus cache and the cached
	// share is detailed separately.
	sum := prompt + completion
	if sum < prompt || sum < completion {
		return 0, 0, 0, bad
	}
	if total != sum {
		return 0, 0, 0, bad
	}
	return prompt - cache, completion, cache, nil
}

// g2aValidateResponseEnvelope validates the full Gemini response envelope,
// allowing documented harmless metadata defaults while failing
// unrepresentable features and unknown non-null members.
func g2aValidateResponseEnvelope(raw json.RawMessage) (map[string]json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what)}
	}
	var top map[string]json.RawMessage
	if err := json.Unmarshal(raw, &top); err != nil || top == nil {
		return nil, bad
	}
	for k, v := range top {
		switch k {
		case "candidates", "promptFeedback", "usageMetadata":
		case "modelVersion", "responseId", "createTime":
			if isNull(v) {
				continue
			}
			var s string
			if err := json.Unmarshal(v, &s); err != nil || strings.TrimSpace(s) == "" {
				return nil, bad
			}
		default:
			if isNull(v) {
				continue
			}
			return nil, unrepresentable("response." + k)
		}
	}
	return top, nil
}
