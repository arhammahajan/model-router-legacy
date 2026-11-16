// Chat -> Anthropic response translation: complete JSON responses. The
// streaming path lives below in ChatToAnthropicSSETranslator.
//
// The guiding rule for unrepresentable upstream features (audio, refusal
// streaming, logprobs, annotations, reasoning accounting, unknown stop
// reasons, unknown usage members) is: fail the translation with HTTP 502.
// A truncated or contradictory response never produces a success marker.
// Errors are value-free: they name field paths, never content or secrets.
package protocol

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"io"
)

// newAnthropicMessageID mints a nondeterministic Message ID. Conformance
// normalizes it.
func newAnthropicMessageID() string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return "msg_" + hex.EncodeToString(b[:])
}

// compactChatArgs validates a JSON-stringified tool argument value: it must
// decode to a JSON object (never a scalar or array) and is preserved as
// compact raw JSON without a float64 round-trip, so large integers and
// number literals survive exactly.
func compactChatArgs(what, s string, lim Limits) (json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if len(s) > lim.MaxArgsChars {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream tool call exceeds the size bound"}
	}
	trimmed := bytes.TrimSpace([]byte(s))
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return nil, bad
	}
	var compact bytes.Buffer
	if err := json.Compact(&compact, []byte(s)); err != nil {
		return nil, bad
	}
	return json.RawMessage(compact.Bytes()), nil
}

// ChatToAnthropicSSETranslator converts a Chat SSE stream into Anthropic
// Messages SSE via the shared pipeline (SSE framing, Chat source stream
// decoder, shared lifecycle, Anthropic target event encoder). It retains
// no parsing state: every Translate call builds fresh pipeline objects,
// so one translator value is reusable across generations.
//
// The pipeline stops reading upstream as soon as the source terminal is
// observed: Translate returns promptly after the Chat [DONE] marker with
// all blocks closed and terminal usage validated. Trailing bytes after the
// terminal are the same HTTP body's unread remainder (body closed, never
// another generation). Truncation, missing usage, duplicate markers, or
// unrepresentable events fail without a synthetic success marker.
type ChatToAnthropicSSETranslator struct {
	PublicModel string
	Limits      Limits
}

// Translate reads Chat SSE from r and writes Anthropic SSE events to w,
// calling flush after each frame. See the type comment for terminal and
// truncation behavior.
func (t *ChatToAnthropicSSETranslator) Translate(r io.Reader, w io.Writer, flush func()) *RouterError {
	frames := NewSSEFrameReader(r, t.Limits)
	dec := NewChatStreamDecoder(t.Limits)
	enc := NewAnthropicEventEncoder(t.PublicModel, t.Limits)
	return TranslateStream(frames, dec, enc, w, flush, t.Limits, DialectChat)
}
