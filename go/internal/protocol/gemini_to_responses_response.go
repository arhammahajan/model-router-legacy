// Gemini -> Responses response translation: complete JSON responses. The
// streaming paths live in gemini_to_responses_stream*.go.
//
// Guiding rule for unrepresentable upstream features (thought parts and
// thought signatures, opaque signatures, inline/file media, executable code
// and code execution results, server tool parts, function responses,
// grounding and citation payloads, logprobs, unknown finish reasons,
// nonzero reasoning or tool-use accounting, unknown usage members) is: fail
// the translation with HTTP 502. A truncated or contradictory response never
// produces a success marker. Blocked/refusal/safety semantics never become
// an ordinary completed response: prompt blocks and safety-family finish
// reasons map to incomplete/content_filter. Errors are value-free: they
// name field paths, never content or secrets.
//
// Call identity policy: Gemini functionCall.id (optional) is preserved
// exactly when supplied; every id must be a bounded nonempty string,
// unique within the response, and missing/duplicate/conflicting identities
// fail. Tool-name grammar is never imposed on these opaque handles. When
// the provider omits id for a call, the router mints a response-scoped
// compatibility id `g2r-call-<n>` (first free suffix after reserving all
// supplied ids, so minting never collides with a supplied id). Minted ids
// are router-owned, stable and unique only within this translated response;
// they are never claimed to be provider-issued.
//
// Source contracts (verified November 2026, primary Google/OpenAI docs):
//
//	GenerateContentResponse/Candidate/usageMetadata (promptTokenCount still
//	includes cached content; totalTokenCount covers prompt + tool-use +
//	thoughts + candidates):
//	https://ai.google.dev/api/generate-content
//	Responses create/streaming events (output item shapes, incomplete
//	reasons, usage buckets):
//	https://developers.openai.com/api/reference/resources/responses/methods/create
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// TranslateGeminiJSONToResponses converts one Gemini generateContent
// response into a Responses API response object for the public model name.
//
// Envelope policy: the standard envelope (candidates/content/parts/
// finishReason/usageMetadata/modelVersion/responseId, plus the harmless
// Vertex createTime default) is accepted. Documented request-echo-free
// responses carry nothing else; unknown null members are accepted as newer
// defaults, unknown non-null members fail closed.
func TranslateGeminiJSONToResponses(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var top map[string]json.RawMessage
	if err := dec.Decode(&top); err != nil || top == nil {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	obj, rerr := g2rValidateResponseEnvelope(raw)
	if rerr != nil {
		return nil, rerr
	}
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what)}
	}

	// Prompt blocks never become a completed response.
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
			return g2rBlockedResponse(publicModel, obj)
		}
	}

	rawCands, ok := obj["candidates"]
	if !ok || isNull(rawCands) {
		return nil, bad
	}
	var cands []json.RawMessage
	if err := json.Unmarshal(rawCands, &cands); err != nil || len(cands) != 1 {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream returned multiple choices with no Responses representation"}
	}
	cand, rerr := responsesStrictObject(cands[0], map[string]bool{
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
	// Safety/citation/grounding/logprobs payloads have no Responses mapping.
	// Documented empty/absent members are harmless defaults; any populated
	// semantic content fails closed rather than being stripped.
	if rawSR, ok := cand["safetyRatings"]; ok && !isNull(rawSR) {
		if rerr := g2rAcceptEmptyRatings(rawSR); rerr != nil {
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
	text, calls, rerr := g2rDecodeContent(rawContent, lim)
	if rerr != nil {
		return nil, rerr
	}
	status, incompleteReason, rerr := g2rFinishReason(finish)
	if rerr != nil {
		return nil, rerr
	}
	rawUsage, ok := obj["usageMetadata"]
	if !ok || isNull(rawUsage) {
		return nil, bad
	}
	usage, rerr := g2rParseUsage(rawUsage)
	if rerr != nil {
		return nil, rerr
	}

	output := g2rBuildOutput(text, calls, status)
	data, rerr := renderResponsesResponse(publicModel, responsesNowUnix(), status, incompleteReason, output, usage)
	if rerr != nil {
		return nil, rerr
	}
	return data, nil
}

// g2rToolCall is one validated Gemini functionCall for Responses rendering.
type g2rToolCall struct {
	ID        string
	Name      string
	Arguments json.RawMessage
}

// g2rFinishReason maps a Gemini finish reason onto the Responses status
// contract. Length truncates to incomplete/max_output_tokens; the safety
// family is an explicit incomplete/content_filter marker, never a
// fabricated completion; anything else without a reviewed mapping fails
// closed.
func g2rFinishReason(finish string) (status, incompleteReason string, rerr *RouterError) {
	switch finish {
	case "STOP":
		return "completed", "", nil
	case "MAX_TOKENS":
		return "incomplete", "max_output_tokens", nil
	default:
		if g2cIsFilterFinish(finish) {
			return "incomplete", "content_filter", nil
		}
		return "", "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Responses representation", finish)}
	}
}

// g2rDecodeContent validates one candidate content and splits it into
// concatenated text and ordered function calls. Only text and complete
// functionCall parts are supported; thought parts and signatures,
// opaque signatures, media, executable code, server tool parts,
// function responses and partial-arg streaming all fail closed.
func g2rDecodeContent(raw json.RawMessage, lim Limits) (string, []g2rToolCall, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what)}
	}
	content, rerr := responsesStrictObject(raw, map[string]bool{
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
	var calls []g2rToolCall
	seenIDs := map[string]bool{}
	// Reserve every provider-supplied id before minting compatibility
	// ids, so a minted `g2r-call-n` never collides with a supplied one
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
	// unidentified. First free `g2r-call-<n>` suffix wins, skipping both
	// already-seen and reserved (later-supplied) ids.
	nextCompat := 0
	mintID := func() string {
		for {
			id := fmt.Sprintf("g2r-call-%d", nextCompat)
			nextCompat++
			if !seenIDs[id] && !reserved[id] {
				return id
			}
		}
	}
	totalArgs := 0
	for pi, praw := range parts {
		part, rerr := responsesStrictObject(praw, map[string]bool{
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
			sb.WriteString(s)
		}
		if rawFC, ok := part["functionCall"]; ok && !isNull(rawFC) {
			fc, rerr := responsesStrictObject(rawFC, map[string]bool{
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
				// The shared Gemini args validator preserves the object
				// exactly (no float64 round-trip) and enforces the
				// per-call size bound with 502 diagnostics.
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
			calls = append(calls, g2rToolCall{ID: id, Name: name, Arguments: args})
		}
	}
	if len(calls) > lim.MaxToolCalls {
		return "", nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call count exceeds the size bound"}
	}
	return sb.String(), calls, nil
}

// g2rBuildOutput renders the terminal Responses output array: one assistant
// message item (carrying the concatenated text, or an empty content list
// when the turn carried no text) followed by one function_call item per
// validated call, preserving call order.
func g2rBuildOutput(text string, calls []g2rToolCall, status string) []any {
	itemStatus := "completed"
	if status == "incomplete" {
		itemStatus = "incomplete"
	}
	output := make([]any, 0, 1+len(calls))
	// Mirror the Chat bridge: the message item carries text when the turn
	// produced any, and an empty content list only when the turn produced
	// no calls at all. A calls-only turn emits just the function_call
	// items, never a spurious empty message.
	if text != "" || len(calls) == 0 {
		var content []any
		if text != "" {
			content = append(content, map[string]any{
				"type": "output_text", "text": text,
				"annotations": []any{}, "logprobs": []any{},
			})
		} else {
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
	return output
}

// g2rAcceptEmptyRatings accepts documented empty safety-rating defaults.
// Any populated rating (blocked or probability-bearing) carries filter
// semantics and fails closed rather than being stripped.
func g2rAcceptEmptyRatings(raw json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what)}
	}
	var arr []json.RawMessage
	if err := json.Unmarshal(raw, &arr); err != nil {
		return bad
	}
	for i, rraw := range arr {
		rating, rerr := responsesStrictObject(rraw, map[string]bool{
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

// g2rBlockedResponse renders a prompt-blocked generation as an
// incomplete/content_filter Responses object with an empty message item.
// Usage is still required and validated; totals must be exact.
func g2rBlockedResponse(publicModel string, obj map[string]json.RawMessage) ([]byte, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	rawUsage, ok := obj["usageMetadata"]
	if !ok || isNull(rawUsage) {
		return nil, bad
	}
	usage, rerr := g2rParseUsage(rawUsage)
	if rerr != nil {
		return nil, rerr
	}
	output := []any{map[string]any{
		"type": "message", "id": newResponsesID("msg"),
		"status": "incomplete", "role": "assistant", "content": []any{},
	}}
	return renderResponsesResponse(publicModel, responsesNowUnix(), "incomplete", "content_filter", output, usage)
}

// g2rParseUsage validates one Gemini usageMetadata object and renders the
// Responses usage contract. Per the REST contract, promptTokenCount already
// includes the cached share (cachedContentTokenCount), and totalTokenCount
// equals prompt + tool-use prompt + thoughts + candidates. The translatable
// scope supports only generations with zero thought and tool-use
// accounting: nonzero shares fail closed (there is no provable exact
// Responses bucket for them here), so total must equal
// prompt+candidates exactly. The cached share maps to cached_tokens with a
// subset check (cache <= prompt); cache_write has no Gemini counterpart
// and is reported as zero. Totals and subsets use exact integer arithmetic
// with overflow checks. Unknown non-null members fail closed; unknown null
// members are accepted as newer defaults. Usage is never underreported.
func g2rParseUsage(raw json.RawMessage) (map[string]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what)}
	}
	obj, rerr := responsesStrictObject(raw, map[string]bool{
		"promptTokenCount": true, "candidatesTokenCount": true, "totalTokenCount": true,
		"cachedContentTokenCount": true, "thoughtsTokenCount": true, "toolUsePromptTokenCount": true,
		"promptTokensDetails": true, "cacheTokensDetails": true, "candidatesTokensDetails": true,
		"toolUsePromptTokensDetails": true, "trafficType": true,
	}, "response.usageMetadata")
	if rerr != nil {
		return nil, rerr
	}
	var prompt, completion, total int
	for _, k := range []string{"promptTokenCount", "candidatesTokenCount", "totalTokenCount"} {
		rawN, ok := obj[k]
		if !ok || isNull(rawN) {
			return nil, bad
		}
		n, rerr := responseInt(rawN)
		if rerr != nil {
			return nil, rerr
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
	cacheRead := 0
	if rawC, ok := obj["cachedContentTokenCount"]; ok && !isNull(rawC) {
		n, rerr := responseInt(rawC)
		if rerr != nil {
			return nil, rerr
		}
		cacheRead = n
	}
	for _, k := range []string{"thoughtsTokenCount", "toolUsePromptTokenCount"} {
		if rawV, ok := obj[k]; ok && !isNull(rawV) {
			n, rerr := responseInt(rawV)
			if rerr != nil {
				return nil, rerr
			}
			if n != 0 {
				return nil, unrepresentable("response.usageMetadata." + k)
			}
		}
	}
	for _, k := range []string{"promptTokensDetails", "cacheTokensDetails", "candidatesTokensDetails", "toolUsePromptTokensDetails"} {
		if rawV, ok := obj[k]; ok && !isNull(rawV) {
			var arr []json.RawMessage
			if err := json.Unmarshal(rawV, &arr); err != nil {
				return nil, bad
			}
			if len(arr) > 0 {
				return nil, unrepresentable("response.usageMetadata." + k)
			}
		}
	}
	if rawT, ok := obj["trafficType"]; ok && !isNull(rawT) {
		var s string
		if err := json.Unmarshal(rawT, &s); err != nil || s == "" {
			return nil, bad
		}
	}
	if prompt < 0 || completion < 0 {
		return nil, bad
	}
	if cacheRead < 0 || cacheRead > prompt {
		return nil, bad
	}
	// No double counting: prompt already includes the cached share, so
	// Responses input_tokens equals promptTokenCount verbatim and the
	// cached share is detailed separately.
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
			"cached_tokens": cacheRead, "cache_write_tokens": 0,
		},
		"output_tokens": completion,
		"output_tokens_details": map[string]any{
			"reasoning_tokens": 0,
		},
		"total_tokens": total,
	}, nil
}

// g2rValidateResponseEnvelope validates the full Gemini response envelope,
// allowing documented harmless metadata defaults while failing
// unrepresentable features and unknown non-null members.
func g2rValidateResponseEnvelope(raw json.RawMessage) (map[string]json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Responses representation", what)}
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
