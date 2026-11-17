package protocol

import "testing"

// Audit probe for Chat -> Anthropic/Gemini emulated custom family
// collisions between orphan histories (no definitions).
//
// Expected: any function/custom history pair sharing one tool name must
// fail closed with 400 regardless of message/call order, since upstream
// renders both families as one function name with one
// {"content":string} schema. Order must not decide the verdict, and both
// destinations must agree.
//
// Actual (base 38a79f8): validation is order-dependent. A function orphan
// appearing before a custom orphan with the same name is admitted, while
// the reverse order correctly refuses. This silently mints an ambiguous
// upstream identity (one name, two families) and an emulated plan that
// claims the name for custom restoration.

func TestProbeAuditOrphanFamilyOrderAnthropic(t *testing.T) {
	// Same assistant message: function orphan first, custom orphan second.
	raw := `{"model":"m","messages":[{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"ghost","arguments":"{}"}},{"id":"c2","type":"custom","custom":{"name":"ghost","input":"x"}}]}]}`
	if _, _, rerr := DecodeChatRequest([]byte(raw), DefaultLimits()); rerr == nil {
		t.Fatalf("anthropic f-then-c orphan collision admitted (want 400 conflicting tool identity)")
	}
	// Control: reverse order must also refuse (currently does).
	rev := `{"model":"m","messages":[{"role":"assistant","tool_calls":[{"id":"c2","type":"custom","custom":{"name":"ghost","input":"x"}},{"id":"c1","type":"function","function":{"name":"ghost","arguments":"{}"}}]}]}`
	if _, _, rerr := DecodeChatRequest([]byte(rev), DefaultLimits()); rerr == nil {
		t.Fatalf("anthropic c-then-f orphan collision admitted (want 400)")
	}
}

func TestProbeAuditOrphanFamilyOrderGemini(t *testing.T) {
	raw := `{"model":"m","messages":[{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"ghost","arguments":"{}"}},{"id":"c2","type":"custom","custom":{"name":"ghost","input":"x"}}]}]}`
	if _, _, rerr := DecodeChatForGemini([]byte(raw), DefaultLimits()); rerr == nil {
		t.Fatalf("gemini f-then-c orphan collision admitted (want 400 conflicting tool identity)")
	}
	rev := `{"model":"m","messages":[{"role":"assistant","tool_calls":[{"id":"c2","type":"custom","custom":{"name":"ghost","input":"x"}},{"id":"c1","type":"function","function":{"name":"ghost","arguments":"{}"}}]}]}`
	if _, _, rerr := DecodeChatForGemini([]byte(rev), DefaultLimits()); rerr == nil {
		t.Fatalf("gemini c-then-f orphan collision admitted (want 400)")
	}
}

func TestProbeAuditOrphanFamilyOrderCrossMessage(t *testing.T) {
	// Across messages: function orphan in message 0, custom orphan in message 1.
	raw := `{"model":"m","messages":[{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"ghost","arguments":"{}"}}]},{"role":"assistant","tool_calls":[{"id":"c2","type":"custom","custom":{"name":"ghost","input":"x"}}]}]}`
	if _, _, rerr := DecodeChatRequest([]byte(raw), DefaultLimits()); rerr == nil {
		t.Fatalf("anthropic cross-message f-then-c orphan collision admitted (want 400)")
	}
	if _, _, rerr := DecodeChatForGemini([]byte(raw), DefaultLimits()); rerr == nil {
		t.Fatalf("gemini cross-message f-then-c orphan collision admitted (want 400)")
	}
	// Control: reverse cross-message order must also refuse (currently does).
	rev := `{"model":"m","messages":[{"role":"assistant","tool_calls":[{"id":"c2","type":"custom","custom":{"name":"ghost","input":"x"}}]},{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"ghost","arguments":"{}"}}]}]}`
	if _, _, rerr := DecodeChatRequest([]byte(rev), DefaultLimits()); rerr == nil {
		t.Fatalf("anthropic cross-message c-then-f admitted (want 400)")
	}
	if _, _, rerr := DecodeChatForGemini([]byte(rev), DefaultLimits()); rerr == nil {
		t.Fatalf("gemini cross-message c-then-f admitted (want 400)")
	}
}
