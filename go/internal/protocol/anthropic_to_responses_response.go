// Anthropic upstream -> Responses JSON translation: complete Messages
// responses into the Responses envelope with exact usage accounting.
//
// The guiding rule for unrepresentable upstream features (thinking and
// redacted-thinking blocks, server tools, citations, unknown stop reasons,
// unknown accounting members, private state) is: fail the translation with
// HTTP 502, in both strict and lossy modes. Errors are value-free: they name
// field paths, never content or secrets.
//
// Source contracts:
//   - Messages response and usage accounting
//     (https://docs.anthropic.com/en/api/messages): input_tokens excludes
//     the cache buckets (cache_creation_input_tokens,
//     cache_read_input_tokens); the Responses input total includes them,
//     so Responses input is the exact sum and output is unchanged. The
//     cached share is reported honestly (read -> cached_tokens,
//     creation -> cache_write_tokens per openai-python response_usage.py).
package protocol

import (
	"fmt"
)

// TranslateAnthropicJSONToResponses converts one Anthropic Messages response
// into a Responses API response object for the public model name.
// Compatibility wrapper selecting (Anthropic source decoder, Responses
// target encoder); it retains no pair semantics of its own.
func TranslateAnthropicJSONToResponses(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	resp, rerr := DecodeAnthropicResponse(raw, lim)
	if rerr != nil {
		return nil, rerr
	}
	return EncodeResponsesResponse(resp, publicModel)
}

// a2rResponsesStatus maps an Anthropic stop reason onto the Responses
// status contract. max_tokens truncates to incomplete/max_output_tokens;
// refusal is an explicit incomplete/content_filter marker, never a
// fabricated completed message. tool_use and end_turn complete. Any other
// stop (including stop_sequence, which has no Responses equivalent) fails
// closed rather than inventing a terminal.
func a2rResponsesStatus(stop string) (status, incompleteReason string, rerr *RouterError) {
	switch stop {
	case "end_turn", "tool_use":
		return "completed", "", nil
	case "max_tokens":
		return "incomplete", "max_output_tokens", nil
	case "refusal":
		return "incomplete", "content_filter", nil
	default:
		return "", "", &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream stop reason %q has no Responses representation", stop)}
	}
}

// a2rRenderUsage renders the Responses usage contract from validated
// Anthropic accounting. Per the Messages API, input_tokens excludes the
// cache buckets, while the Responses input total includes cached tokens:
// Responses input is therefore the exact sum
// (input + cache_creation + cache_read) with no double counting, output is
// unchanged, and total must equal input+output exactly. The cached share is
// reported honestly (read -> cached_tokens, creation -> cache_write_tokens);
// any other nonzero accounting detail fails via parseAnthropicUsage.
func a2rRenderUsage(u anthropicUsage) (map[string]any, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	input, rerr := u.prompt()
	if rerr != nil {
		return nil, rerr
	}
	total := input + u.output
	if total < input || total < u.output {
		return nil, bad
	}
	return map[string]any{
		"input_tokens": input,
		"input_tokens_details": map[string]any{
			"cached_tokens": u.read, "cache_write_tokens": u.creation,
		},
		"output_tokens": u.output,
		"output_tokens_details": map[string]any{
			"reasoning_tokens": 0,
		},
		"total_tokens": total,
	}, nil
}
