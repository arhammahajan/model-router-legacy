// Responses -> Anthropic JSON response translation: complete JSON
// responses decode once via DecodeResponsesResponse and render via
// EncodeAnthropicResponse. The streaming path lives in
// responses_to_anthropic_stream_events.go and the terminal helpers in
// responses_to_anthropic_usage_envelope.go /
// responses_to_anthropic_stream_terminal.go.
package protocol

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
)

// Conformance normalizes it. Streaming-row owner: the Responses streaming
// state machine (responses_to_anthropic_stream_state.go) still mints IDs
// with this helper; it stays until the streaming row migrates.
func newAnthropicID(prefix string) string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return prefix + "_" + hex.EncodeToString(b[:])
}

// r2aStrictObject decodes a JSON object, rejecting non-objects and any
// member outside the allowed set. `what` is a static field path for
// value-free diagnostics.
//
// Shared helper: the Responses streaming terminal/events and the
// Gemini->Anthropic complete/stream translators still call it. It stays
// until those rows migrate; do not duplicate it.
func r2aStrictObject(raw json.RawMessage, allowed map[string]bool, what string) (map[string]json.RawMessage, *RouterError) {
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
				Msg: fmt.Sprintf("Upstream response feature %q has no Anthropic representation", what+"."+k)}
		}
	}
	return obj, nil
}

// TranslateResponsesJSONToAnthropic converts one Responses response into an
// Anthropic Messages response object for the public model name.
//
// Compatibility wrapper selecting (Responses source decoder,
// Anthropic target encoder); it retains no pair semantics of its own.
func TranslateResponsesJSONToAnthropic(raw []byte, publicModel string, lim Limits) ([]byte, *RouterError) {
	resp, rerr := DecodeResponsesResponse(raw, lim)
	if rerr != nil {
		return nil, rerr
	}
	return EncodeAnthropicResponse(resp, publicModel)
}
