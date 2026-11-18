// Chat source private-reasoning compatibility: provider-private
// reasoning_content handling for the Chat complete and SSE decoders.
//
// Wire contract (observed gateway shape for deepseek-class Chat
// upstreams): a Chat assistant message may carry `reasoning_content`
// alongside `content`, and a Chat delta may carry
// `delta.reasoning_content` alongside `delta.content`. The field is
// provider-private chain-of-thought: it must never be echoed, logged,
// projected to public text, or invented as continuation state. The
// decoders below drop it without retention; diagnostics name the field
// path only, never content.
//
// Policy (narrow propagation, destination-independent):
//   - Absent, null, or empty-string reasoning_content is exact: it
//     carries no reasoning and decodes identically in both modes.
//   - Malformed reasoning_content (non-string, non-null JSON) is a 502
//     "Upstream returned an invalid response" in both modes, before any
//     downstream commit.
//   - Substantive (nonempty string) reasoning_content is strict-502 with
//     a value-free `has no representation` path in the default
//     decoder, and an explicitly dropped compatibility in the policy
//     decoder when allowPrivateDrop is true. The strict constructor
//     and translators keep the 502; the WithPolicy constructor and
//     WithPolicy translators drop. The caller threads the provider
//     compatibility (lossy) as allowPrivateDrop; request-path losses
//     are untouched. Dropped bytes are never buffered, never emitted
//     as TextFragment, never added to usage, and never used to invent
//     tool or continuation state.
//   - The same lossy flag also drops the known gateway usage extensions
//     (usage.cost, usage.opencode) after bounded validation; see
//     response_chat_usage_gateway.go. Gateway bytes never enter the IR
//     and never affect authoritative totals.
//   - Terminal gating is unchanged: finish plus authoritative usage
//     plus [DONE] remain required; truncation or contradictory state
//     never becomes a synthetic success.
package protocol

import (
	"encoding/json"
)

// validateChatReasoningContent classifies one reasoning_content value.
// ok is false only for malformed JSON types (non-string, non-null).
// empty reports absent/null/"" (exact, no reasoning). nonempty reports
// a substantive private string to drop-or-refuse per policy. Errors
// are value-free and never carry content.
func validateChatReasoningContent(raw json.RawMessage, what string) (empty, nonempty bool, rerr *RouterError) {
	if isNull(raw) {
		return true, false, nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err != nil {
		return false, false, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	}
	if s == "" {
		return true, false, nil
	}
	return false, true, nil
}
