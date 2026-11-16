// Gemini -> Chat response translation: complete JSON responses. The
// streaming paths live in gemini_to_chat_stream*.go.
//
// Guiding rule for unrepresentable upstream features (thought parts and
// thought signatures, opaque signatures, inline/file media, executable code
// and code execution results, server tool calls/responses, grounding and
// citation payloads, logprobs, unknown finish reasons, non-zero reasoning or
// tool-use accounting, unknown usage members) is: fail the translation with
// HTTP 502. A truncated or contradictory response never produces a success
// marker. Blocked/refusal/safety semantics never become an ordinary stop:
// prompt blocks and safety-family finish reasons map to `content_filter`.
// Errors are value-free: they name field paths, never content or secrets.
//
// Call identity policy: Gemini functionCall.id (optional, v1beta1 Gemini 3+)
// is preserved exactly when supplied; every id must be a bounded nonempty
// string, unique within the response, and missing/duplicate/conflicting
// identities fail. Tool-name grammar is never imposed on these opaque
// handles. When the provider omits id for a call, the router mints a
// response-scoped compatibility id `g2c-call-<n>` (first free suffix after
// reserving all supplied ids, so minting never collides with a supplied
// id). Minted ids are router-owned, stable and unique only within this
// translated response; they are never claimed to be provider-issued.
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"time"
)

// TranslateGeminiJSONToChat converts one Gemini generateContent response
// into a Chat Completions response for the public model name.
//
// Envelope policy: the standard envelope (candidates/content/parts/
// finishReason/usageMetadata/modelVersion/responseId, plus the harmless
// Vertex createTime default) is accepted. Documented request-echo-free
// responses carry nothing else; unknown null members are accepted as newer
// defaults, unknown non-null members fail closed.
func TranslateGeminiJSONToChat(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var top map[string]json.RawMessage
	if err := dec.Decode(&top); err != nil || top == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	obj, rerr := g2cValidateResponseEnvelope(raw)
	if rerr != nil {
		return nil, rerr
	}
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what)}
	}

	// Prompt blocks never become an ordinary stop.
	if rawPF, ok := obj["promptFeedback"]; ok && !isNull(rawPF) {
		blocked, rerr := g2cPromptBlocked(rawPF)
		if rerr != nil {
			return nil, rerr
		}
		if blocked {
			if rawC, ok := obj["candidates"]; ok && !isNull(rawC) {
				var cands []json.RawMessage
				if err := json.Unmarshal(rawC, &cands); err != nil || len(cands) > 0 {
					return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
						Msg: "Upstream returned a contradictory blocked response"}
				}
			}
			return g2cBlockedResponse(publicModel, obj, lim)
		}
	}

	rawCands, ok := obj["candidates"]
	if !ok || isNull(rawCands) {
		return nil, bad
	}
	var cands []json.RawMessage
	if err := json.Unmarshal(rawCands, &cands); err != nil || len(cands) != 1 {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned multiple choices with no Chat representation"}
	}
	cand, rerr := strictObject(cands[0], map[string]bool{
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
	// Safety/citation/grounding/logprobs payloads have no Chat mapping.
	// Documented empty/absent members are harmless defaults; any populated
	// semantic content fails closed rather than being stripped.
	if rawSR, ok := cand["safetyRatings"]; ok && !isNull(rawSR) {
		if rerr := g2cAcceptEmptyRatings(rawSR); rerr != nil {
			return nil, rerr
		}
	}
	for _, k := range []string{"citationMetadata", "groundingMetadata", "logprobsResult", "tokenCountMetadata"} {
		if rawV, ok := cand[k]; ok && !isNull(rawV) {
			return nil, unrepresentable("response.candidates[0]." + k)
		}
	}
	if rawLP, ok := cand["avgLogprobs"]; ok && !isNull(rawLP) {
		var f float64
		if err := json.Unmarshal(rawLP, &f); err != nil || f != 0 {
			if err != nil {
				return nil, bad
			}
			return nil, unrepresentable("response.candidates[0].avgLogprobs")
		}
	}
	if rawCT, ok := cand["continuationToken"]; ok && !isNull(rawCT) {
		return nil, unrepresentable("response.candidates[0].continuationToken")
	}
	if rawFM, ok := cand["finishMessage"]; ok && !isNull(rawFM) {
		var s string
		if err := json.Unmarshal(rawFM, &s); err != nil {
			return nil, bad
		}
		if s != "" {
			return nil, unrepresentable("response.candidates[0].finishMessage")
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
	text, calls, rerr := g2cDecodeContent(rawContent, lim)
	if rerr != nil {
		return nil, rerr
	}
	chatFinish, rerr := g2cFinishReason(finish, len(calls) > 0)
	if rerr != nil {
		return nil, rerr
	}
	rawUsage, ok := obj["usageMetadata"]
	if !ok || isNull(rawUsage) {
		return nil, bad
	}
	inTokens, outTokens, cacheRead, rerr := g2cParseUsage(rawUsage)
	if rerr != nil {
		return nil, rerr
	}

	message := map[string]any{"role": "assistant", "content": text}
	if len(calls) > 0 {
		wire := make([]any, 0, len(calls))
		for _, c := range calls {
			wire = append(wire, map[string]any{
				"id":   c.ID,
				"type": "function",
				"function": map[string]any{
					"name":      c.Name,
					"arguments": string(c.Arguments),
				},
			})
		}
		message["tool_calls"] = wire
	}
	total := inTokens + outTokens
	if total < inTokens || total < outTokens {
		return nil, bad
	}
	usageOut := map[string]any{
		"prompt_tokens": inTokens, "completion_tokens": outTokens, "total_tokens": total,
	}
	if cacheRead > 0 {
		usageOut["prompt_tokens_details"] = map[string]any{"cached_tokens": cacheRead}
	}
	out := map[string]any{
		"id": newChatID(false), "object": "chat.completion", "created": time.Now().Unix(),
		"model": publicModel,
		"choices": []any{map[string]any{
			"index": 0, "message": message, "finish_reason": chatFinish,
		}},
		"usage": usageOut,
	}
	data, err := json.Marshal(out)
	if err != nil {
		return nil, &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream response"}
	}
	return data, nil
}

// g2cToolCall is one validated Gemini functionCall for Chat rendering.
type g2cToolCall struct {
	ID        string
	Name      string
	Arguments json.RawMessage
}

// g2cFinishReason maps a Gemini finish reason onto Chat. Safety-family
// reasons map to content_filter, never to an ordinary stop; anything else
// without a reviewed mapping fails closed.
func g2cFinishReason(finish string, hasCalls bool) (string, *RouterError) {
	switch finish {
	case "STOP":
		if hasCalls {
			return "tool_calls", nil
		}
		return "stop", nil
	case "MAX_TOKENS":
		return "length", nil
	case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
		"IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION", "IMAGE_OTHER",
		"LANGUAGE", "NO_IMAGE", "IMAGE_NO_IMAGE", "SPII_MODEL", "BLOCKLIST_MODEL":
		return "content_filter", nil
	default:
		return "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Chat representation", finish)}
	}
}

// g2cIsFilterFinish reports whether a finish reason maps to content_filter.
func g2cIsFilterFinish(finish string) bool {
	switch finish {
	case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
		"IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION", "IMAGE_OTHER",
		"LANGUAGE", "NO_IMAGE", "IMAGE_NO_IMAGE", "SPII_MODEL", "BLOCKLIST_MODEL":
		return true
	}
	return false
}

// g2cDecodeContent validates one candidate content and splits it into
// concatenated text and ordered function calls. Only text and complete
// functionCall parts are supported initially; thought parts and signatures,
// opaque signatures, media, executable code, server tools and partial-arg
// streaming all fail closed.
func g2cDecodeContent(raw json.RawMessage, lim Limits) (string, []g2cToolCall, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what)}
	}
	content, rerr := strictObject(raw, map[string]bool{
		"role": true, "parts": true,
	}, "response.candidates[0].content")
	if rerr != nil {
		return "", nil, rerr
	}
	if rawRole, ok := content["role"]; ok && !isNull(rawRole) {
		var role string
		if err := json.Unmarshal(rawRole, &role); err != nil || (role != "model" && role != "assistant") {
			return "", nil, bad
		}
	}
	rawParts, ok := content["parts"]
	if !ok || isNull(rawParts) {
		return "", nil, bad
	}
	var parts []json.RawMessage
	if err := json.Unmarshal(rawParts, &parts); err != nil || parts == nil {
		return "", nil, bad
	}
	var sb strings.Builder
	var calls []g2cToolCall
	seenIDs := map[string]bool{}
	// Reserve every provider-supplied id before minting compatibility
	// ids, so a minted `g2c-call-n` never collides with a supplied one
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
	// unidentified. First free `g2c-call-<n>` suffix wins, skipping both
	// already-seen and reserved (later-supplied) ids.
	nextCompat := 0
	mintID := func() string {
		for {
			id := fmt.Sprintf("g2c-call-%d", nextCompat)
			nextCompat++
			if !seenIDs[id] && !reserved[id] {
				return id
			}
		}
	}
	totalArgs := 0
	for pi, praw := range parts {
		part, rerr := strictObject(praw, map[string]bool{
			"text": true, "functionCall": true, "functionResponse": true,
			"thought": true, "thoughtSignature": true, "inlineData": true,
			"fileData": true, "executableCode": true, "codeExecutionResult": true,
			"toolCall": true, "toolResponse": true, "mediaResolution": true,
			"videoMetadata": true, "partMetadata": true, "mediaProcessing": true,
		}, fmt.Sprintf("response.candidates[0].content.parts[%d]", pi))
		if rerr != nil {
			return "", nil, rerr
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
			return "", nil, bad
		}
		// Thought and opaque-signature semantics require a reviewed
		// mapping; never stripped, never merged into ordinary text.
		if rawT, ok := part["thought"]; ok && !isNull(rawT) {
			var b bool
			if err := json.Unmarshal(rawT, &b); err != nil {
				return "", nil, bad
			}
			if b {
				return "", nil, unrepresentable(fmt.Sprintf("response.candidates[0].content.parts[%d].thought", pi))
			}
		}
		for _, k := range []string{"thoughtSignature", "inlineData", "fileData", "executableCode",
			"codeExecutionResult", "toolCall", "toolResponse", "mediaResolution", "videoMetadata",
			"partMetadata", "mediaProcessing", "functionResponse"} {
			if rawV, ok := part[k]; ok && !isNull(rawV) {
				if k == "mediaResolution" || k == "mediaProcessing" || k == "videoMetadata" || k == "partMetadata" {
					// Metadata alongside otherwise supported parts
					// still carries unreviewed semantics.
				}
				return "", nil, unrepresentable(fmt.Sprintf("response.candidates[0].content.parts[%d].%s", pi, k))
			}
		}
		if rawText, ok := part["text"]; ok && !isNull(rawText) {
			var s string
			if err := json.Unmarshal(rawText, &s); err != nil {
				return "", nil, bad
			}
			// Empty text parts are preserved (they may carry the turn's
			// signature position); they simply contribute no characters.
			// A non-empty signature alongside any part already failed above.
			sb.WriteString(s)
		}
		if rawFC, ok := part["functionCall"]; ok && !isNull(rawFC) {
			fc, rerr := strictObject(rawFC, map[string]bool{
				"name": true, "args": true, "id": true,
				"partialArgs": true, "willContinue": true, "thoughtSignature": true,
			}, fmt.Sprintf("response.candidates[0].content.parts[%d].functionCall", pi))
			if rerr != nil {
				return "", nil, rerr
			}
			// Partial-arg streaming requires an explicit reviewed
			// mapping; standard calls carry complete args objects.
			if rawPA, ok := fc["partialArgs"]; ok && !isNull(rawPA) {
				var arr []json.RawMessage
				if err := json.Unmarshal(rawPA, &arr); err != nil || len(arr) > 0 {
					return "", nil, unrepresentable(fmt.Sprintf("response.candidates[0].content.parts[%d].functionCall.partialArgs", pi))
				}
			}
			if rawWC, ok := fc["willContinue"]; ok && !isNull(rawWC) {
				var b bool
				if err := json.Unmarshal(rawWC, &b); err != nil {
					return "", nil, bad
				}
				if b {
					return "", nil, unrepresentable(fmt.Sprintf("response.candidates[0].content.parts[%d].functionCall.willContinue", pi))
				}
			}
			if rawTS, ok := fc["thoughtSignature"]; ok && !isNull(rawTS) {
				return "", nil, unrepresentable(fmt.Sprintf("response.candidates[0].content.parts[%d].functionCall.thoughtSignature", pi))
			}
			var name string
			if rawN, ok := fc["name"]; !ok || json.Unmarshal(rawN, &name) != nil || strings.TrimSpace(name) == "" {
				return "", nil, bad
			}
			if err := validateToolName(name); err != nil {
				return "", nil, bad
			}
			var id string
			if rawID, ok := fc["id"]; ok && !isNull(rawID) {
				if err := json.Unmarshal(rawID, &id); err != nil || strings.TrimSpace(id) == "" {
					return "", nil, bad
				}
				// Call IDs are opaque provider handles, never tool
				// names: preserve any bounded nonempty string exactly.
				if err := validateCallID(id, lim); err != nil {
					return "", nil, bad
				}
			} else {
				id = mintID()
			}
			if seenIDs[id] {
				return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream returned conflicting tool call identities"}
			}
			seenIDs[id] = true
			args := json.RawMessage("{}")
			if rawArgs, ok := fc["args"]; ok && !isNull(rawArgs) {
				compacted, rerr := g2cCompactArgsObject(
					fmt.Sprintf("response.candidates[0].content.parts[%d].functionCall.args", pi), rawArgs, lim)
				if rerr != nil {
					return "", nil, rerr
				}
				args = compacted
			}
			totalArgs += len(args)
			if totalArgs > lim.MaxStreamArgsChars {
				return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
			}
			calls = append(calls, g2cToolCall{ID: id, Name: name, Arguments: args})
		}
	}
	if len(calls) > lim.MaxToolCalls {
		return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
	}
	return sb.String(), calls, nil
}

// g2cCompactArgsObject validates a Gemini functionCall args value: it must
// be a JSON object (never a scalar or array) and is preserved as compact
// raw JSON without a float64 round-trip, so large integers and number
// literals survive exactly.
func g2cCompactArgsObject(what string, raw json.RawMessage, lim Limits) (json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if len(raw) > lim.MaxArgsChars {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return nil, bad
	}
	var compact bytes.Buffer
	if err := json.Compact(&compact, raw); err != nil {
		return nil, bad
	}
	// Confirm the compacted value decodes to an object (guards `{}`
	//-shaped scalars and trailing garbage the compactor tolerates).
	var v any
	dec := json.NewDecoder(bytes.NewReader(compact.Bytes()))
	dec.UseNumber()
	if err := dec.Decode(&v); err != nil {
		return nil, bad
	}
	if _, isObj := v.(map[string]any); !isObj {
		return nil, bad
	}
	_ = what
	return json.RawMessage(compact.Bytes()), nil
}

// g2cAcceptEmptyRatings accepts documented empty safety rating defaults.
// Any populated rating (blocked or probability-bearing) carries filter
// semantics and fails closed rather than being stripped.
func g2cAcceptEmptyRatings(raw json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what)}
	}
	var arr []json.RawMessage
	if err := json.Unmarshal(raw, &arr); err != nil {
		return bad
	}
	for i, rraw := range arr {
		rating, rerr := strictObject(rraw, map[string]bool{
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

// g2cPromptBlocked reports whether promptFeedback carries a blocking reason.
// UNSPECIFIED/absent/null means not blocked.
func g2cPromptBlocked(raw json.RawMessage) (bool, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	pf, rerr := strictObject(raw, map[string]bool{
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
			Msg: fmt.Sprintf("Upstream stop reason %q has no Chat representation", "response.promptFeedback.blockReason")}
	}
}

// g2cBlockedResponse renders a prompt-blocked generation as a Chat
// content_filter completion with empty content. Usage is still required and
// validated; totals must be exact.
func g2cBlockedResponse(publicModel string, obj map[string]json.RawMessage, lim Limits) ([]byte, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	rawUsage, ok := obj["usageMetadata"]
	if !ok || isNull(rawUsage) {
		return nil, bad
	}
	inTokens, outTokens, cacheRead, rerr := g2cParseUsage(rawUsage)
	if rerr != nil {
		return nil, rerr
	}
	_ = lim
	total := inTokens + outTokens
	if total < inTokens || total < outTokens {
		return nil, bad
	}
	usageOut := map[string]any{
		"prompt_tokens": inTokens, "completion_tokens": outTokens, "total_tokens": total,
	}
	if cacheRead > 0 {
		usageOut["prompt_tokens_details"] = map[string]any{"cached_tokens": cacheRead}
	}
	out := map[string]any{
		"id": newChatID(false), "object": "chat.completion", "created": time.Now().Unix(),
		"model": publicModel,
		"choices": []any{map[string]any{
			"index":         0,
			"message":       map[string]any{"role": "assistant", "content": ""},
			"finish_reason": "content_filter",
		}},
		"usage": usageOut,
	}
	data, err := json.Marshal(out)
	if err != nil {
		return nil, &RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream response"}
	}
	return data, nil
}

// g2cParseUsage validates one Gemini usageMetadata object. Per the REST
// contract, promptTokenCount already includes the cached share
// (cachedContentTokenCount), and totalTokenCount equals prompt +
// candidates + tool-use prompt + thoughts. The initial scope supports only
// generations with zero tool-use and thought accounting: nonzero
// thoughtsTokenCount/toolUsePromptTokenCount fail closed (remaining limit),
// so total must equal prompt+candidates exactly here. Cached share maps to
// Chat cached_tokens with a subset check (cache <= prompt). Totals and
// subsets use exact integer arithmetic with overflow checks. Unknown
// non-null members fail closed; unknown null members are accepted as newer
// defaults.
func g2cParseUsage(raw json.RawMessage) (prompt, completion, cacheRead int, rerr *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what)}
	}
	obj, rerr := strictObject(raw, map[string]bool{
		"promptTokenCount": true, "candidatesTokenCount": true, "totalTokenCount": true,
		"cachedContentTokenCount": true, "thoughtsTokenCount": true, "toolUsePromptTokenCount": true,
		"promptTokensDetails": true, "cacheTokensDetails": true, "candidatesTokensDetails": true,
		"toolUsePromptTokensDetails": true, "trafficType": true,
	}, "response.usageMetadata")
	if rerr != nil {
		return 0, 0, 0, rerr
	}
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
			// checked below against prompt+completion.
			_ = n
		}
	}
	var total int
	{
		n, rerr := responseInt(obj["totalTokenCount"])
		if rerr != nil {
			return 0, 0, 0, rerr
		}
		total = n
	}
	if rawC, ok := obj["cachedContentTokenCount"]; ok && !isNull(rawC) {
		n, rerr := responseInt(rawC)
		if rerr != nil {
			return 0, 0, 0, rerr
		}
		cacheRead = n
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
	if cacheRead < 0 || cacheRead > prompt {
		return 0, 0, 0, bad
	}
	// No double counting: prompt already includes the cached share, so
	// Chat prompt_tokens equals promptTokenCount verbatim and the cached
	// share is detailed separately.
	sum := prompt + completion
	if sum < prompt || sum < completion {
		return 0, 0, 0, bad
	}
	if total != sum {
		return 0, 0, 0, bad
	}
	return prompt, completion, cacheRead, nil
}

// g2cValidateResponseEnvelope validates the full Gemini response envelope,
// allowing documented harmless metadata defaults while failing
// unrepresentable features and unknown non-null members.
func g2cValidateResponseEnvelope(raw json.RawMessage) (map[string]json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Chat representation", what)}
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
			if err := json.Unmarshal(v, &s); err != nil || s == "" {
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
