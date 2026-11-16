// Chat row target encoder: canonical Response -> Responses API.
//
// EncodeResponsesResponse renders WITHOUT reparsing the original Chat
// bytes: every source fact comes from resp, every destination
// difference from CheckRepresentable plus the target-owned framing
// below (message/refusal/function_call items, detail breakout,
// terminal envelope). It replaces the target-framing half of
// TranslateChatJSONToResponses; the source-validation half now lives
// in DecodeChatResponse. The request-echo enrichment (tools,
// tool_choice) stays server-side in responses_to_chat.go.
package protocol

// EncodeResponsesResponse renders a Chat-source canonical Response as
// a Responses API response object for the public model name.
func EncodeResponsesResponse(resp Response, publicModel string) ([]byte, *RouterError) {
	if rerr := CheckRepresentable(resp, DialectResponses); rerr != nil {
		return nil, rerr
	}
	status, incompleteReason, rerr := responsesResponseStatus(resp.Finish)
	if rerr != nil {
		return nil, rerr
	}
	itemStatus := "completed"
	if status == "incomplete" {
		itemStatus = "incomplete"
	}
	var texts, refusals []string
	var calls []ToolCallItem
	for _, it := range resp.Items {
		switch v := it.(type) {
		case TextItem:
			texts = append(texts, v.Text)
		case RefusalItem:
			refusals = append(refusals, v.Text)
		case ToolCallItem:
			calls = append(calls, v)
		default:
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
	}
	output := make([]any, 0, 1+len(calls))
	// The former decoder skipped empty text spans but still emitted
	// the message item when content stayed empty; concatenation below
	// preserves single-span wire shape exactly (one text part per
	// generation) while tolerating hand-built multi-span Responses.
	var content []any
	joinedText := joinTexts(texts)
	if joinedText != "" {
		content = append(content, map[string]any{
			"type": "output_text", "text": joinedText,
			"annotations": []any{}, "logprobs": []any{},
		})
	}
	for _, r := range refusals {
		if r == "" {
			continue
		}
		content = append(content, map[string]any{"type": "refusal", "refusal": r})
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
			"call_id": string(c.CallID), "name": c.Name,
			"arguments": string(c.Arguments), "status": itemStatus,
		})
	}
	usage := responsesResponseUsage(resp)
	data, rerr := renderResponsesResponse(publicModel, responsesNowUnix(), status, incompleteReason, output, usage)
	if rerr != nil {
		return nil, rerr
	}
	return data, nil
}

// responsesResponseStatus maps the canonical finish onto the Responses
// status contract: length and content_filter truncate to incomplete
// with their reviewed reason; stop and tool_calls complete. A refusal
// finish has no mapping here (Chat refusal travels as content, never
// as a finish).
func responsesResponseStatus(finish Finish) (status, incompleteReason string, rerr *RouterError) {
	switch finish.Kind {
	case FinishStop, FinishToolCalls:
		return "completed", "", nil
	case FinishLength:
		return "incomplete", "max_output_tokens", nil
	case FinishContentFilter:
		return "incomplete", "content_filter", nil
	default:
		return "", "", &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stop reason has no Responses representation"}
	}
}

// responsesResponseUsage renders the Responses usage contract: unlike
// the Anthropic bridge, input_tokens keeps the full prompt total and
// cached shares break out in input_tokens_details; reasoning has a
// native bucket. Details always carry both keys (zero when absent),
// matching the former decoder exactly.
func responsesResponseUsage(resp Response) map[string]any {
	prompt, completion, total := *resp.Usage.Prompt, *resp.Usage.Completion, *resp.Usage.Total
	cached, cacheWrite, reasoning := 0, 0, 0
	if resp.Usage.CacheRead != nil {
		cached = *resp.Usage.CacheRead
	}
	if resp.Usage.CacheCreation != nil {
		cacheWrite = *resp.Usage.CacheCreation
	}
	if resp.Usage.Reasoning != nil {
		reasoning = *resp.Usage.Reasoning
	}
	return map[string]any{
		"input_tokens": prompt,
		"input_tokens_details": map[string]any{
			"cached_tokens": cached, "cache_write_tokens": cacheWrite,
		},
		"output_tokens":         completion,
		"output_tokens_details": map[string]any{"reasoning_tokens": reasoning},
		"total_tokens":          total,
	}
}

// TranslateChatJSONToResponses converts one Chat Completions response
// into a Responses API response object. Compatibility wrapper selecting
// (Chat source decoder, Responses target encoder); it retains no pair
// semantics of its own.
func TranslateChatJSONToResponses(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	resp, rerr := DecodeChatResponse(raw, lim)
	if rerr != nil {
		return nil, rerr
	}
	return EncodeResponsesResponse(resp, publicModel)
}
