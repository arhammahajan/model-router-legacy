// SSE framing tests: event metadata preserved, [DONE] passed through,
// truncation strict, reads strict, bounds enforced.
package protocol

import (
	"strings"
	"testing"
)

func TestResponseIRFrameReaderSSE(t *testing.T) {
	lim := testRespLimits()
	// Coalesced multi-line data, event names preserved, comments and
	// keepalives skipped, [DONE] passed through as ordinary data (it is
	// Chat termination only; the SOURCE decoder decides).
	raw := ": keepalive\n\nevent: message_start\ndata: {\"a\":1}\n\ndata: line1\ndata: line2\n\ndata: [DONE]\n\n"
	fr := NewSSEFrameReader(strings.NewReader(raw), lim)
	f1, rerr := fr.Next()
	if rerr != nil || !f1.HasEvent || f1.Event != "message_start" || f1.Data != `{"a":1}` {
		t.Fatalf("frame1 = %+v %v", f1, rerr)
	}
	f2, rerr := fr.Next()
	if rerr != nil || f2.HasEvent || f2.Data != "line1\nline2" {
		t.Fatalf("frame2 = %+v %v", f2, rerr)
	}
	// [DONE] is NOT a framing terminal: it arrives as a data-only frame.
	f3, rerr := fr.Next()
	if rerr != nil || f3.HasEvent || f3.Data != "[DONE]" {
		t.Fatalf("frame3 ([DONE] passthrough) = %+v %v", f3, rerr)
	}
	// Clean EOF with no semantic terminal is truncation, never success.
	if _, rerr := fr.Next(); rerr == nil {
		t.Error("clean EOF accepted as a frame")
	}
	// Strict reader: errors on extra reads keep erroring, never hang
	// or succeed.
	if _, rerr := fr.Next(); rerr == nil {
		t.Error("extra read past EOF accepted")
	}
}

func TestResponseIRFrameReaderEventOnly(t *testing.T) {
	lim := testRespLimits()
	// Event-only frames (ping) are returned; the source decoder owns
	// ping handling (Anthropic ignores ping; others decide per contract).
	fr := NewSSEFrameReader(strings.NewReader("event: ping\n\n"), lim)
	f, rerr := fr.Next()
	if rerr != nil {
		t.Fatalf("ping frame: %v", rerr)
	}
	if !f.HasEvent || f.Event != "ping" || f.Data != "" {
		t.Fatalf("ping frame mangled: %+v", f)
	}
	// Event/type mismatch is NOT checked here: framing preserves both
	// for the source decoder (Responses->Chat r2csHandleFrame proves
	// the coherence check belongs downstream of framing).
	fr2 := NewSSEFrameReader(strings.NewReader("event: response.created\ndata: {\"type\":\"other\"}\n\n"), lim)
	f2, rerr := fr2.Next()
	if rerr != nil {
		t.Fatalf("mismatched frame: %v", rerr)
	}
	if f2.Event != "response.created" || f2.Data != `{"type":"other"}` {
		t.Fatalf("event/data not preserved verbatim: %+v", f2)
	}
}

func TestResponseIRFrameReaderBounds(t *testing.T) {
	lim := testRespLimits()
	// Oversize frame fails.
	fr := NewSSEFrameReader(strings.NewReader("data: "+strings.Repeat("z", 2048)+"\n\n"), lim)
	if _, rerr := fr.Next(); rerr == nil {
		t.Error("oversize SSE frame accepted")
	}
	// Mid-frame EOF is truncation.
	fr2 := NewSSEFrameReader(strings.NewReader("data: {\"a\":1}\n"), lim)
	if _, rerr := fr2.Next(); rerr == nil {
		t.Error("mid-frame EOF accepted")
	}
	// Keepalives never accumulate toward the bound.
	var sb strings.Builder
	for i := 0; i < 100; i++ {
		sb.WriteString(": keepalive\n\n")
	}
	sb.WriteString("data: ok\n\n")
	fr3 := NewSSEFrameReader(strings.NewReader(sb.String()), lim)
	f, rerr := fr3.Next()
	if rerr != nil || f.Data != "ok" {
		t.Fatalf("keepalive-skipped frame = %+v %v", f, rerr)
	}
}
