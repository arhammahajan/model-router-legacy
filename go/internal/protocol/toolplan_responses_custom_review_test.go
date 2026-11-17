package protocol

import (
	"encoding/json"
	"strings"
	"testing"
)

// Review for 313b38f: Responses ingress custom emulation.
// Each test below reproduces a divergence from the tracked contract
// (docs/go-tool-expansion-contract.md) and stable Python
// (git show HEAD:model_router/tools.py).

// 1. Missing/null custom_tool_call input must be 400.
// Stable Python: item["arguments"] = _encode(item.pop("input", None))
// _encode(None) raises invalid (requires str). Go currently defaults
// missing/null to "" and accepts.
func TestReviewCustomMissingInputMust400(t *testing.T) {
	for _, raw := range []string{
		`{"model":"m","input":[{"type":"custom_tool_call","call_id":"c1","name":"patch"}],"tools":[{"type":"custom","name":"patch"}]}`,
		`{"model":"m","input":[{"type":"custom_tool_call","call_id":"c1","name":"patch","input":null}],"tools":[{"type":"custom","name":"patch"}]}`,
	} {
		if _, _, rerr := decodeResponsesSource([]byte(raw), DefaultLimits(), responsesDestChat); rerr == nil || rerr.Status != 400 {
			t.Fatalf("missing/null custom input must 400, got %v for %s", rerr, raw)
		}
	}
	// Empty string is valid in both (exact empty freeform).
	rawEmpty := `{"model":"m","input":[{"type":"custom_tool_call","call_id":"c1","name":"patch","input":""}],"tools":[{"type":"custom","name":"patch"}]}`
	if _, _, rerr := decodeResponsesSource([]byte(rawEmpty), DefaultLimits(), responsesDestChat); rerr != nil {
		t.Fatalf("empty string custom input must be accepted, got %v", rerr)
	}
}

// 2. RestoreResponse must respect the caller's Limits, like the stream
// path does (emulatedStreamDecoder uses d.lim). Currently it uses
// DefaultLimits internally, so a small caller bound is ignored for
// complete JSON while the equivalent SSE/array stream correctly 502s.
func TestReviewCustomRestoreRespectsLimits(t *testing.T) {
	rawReq := `{"model":"m-resp","input":"hi","tools":[{"type":"custom","name":"patch"}]}`
	gen, _, rerr := decodeResponsesSource([]byte(rawReq), DefaultLimits(), responsesDestChat)
	if rerr != nil {
		t.Fatalf("decode: %v", rerr)
	}
	bigInput := strings.Repeat("x", 100)
	args, _ := json.Marshal(map[string]string{"content": bigInput})
	id, rerr2 := NewItemID("item_1")
	if rerr2 != nil {
		t.Fatalf("id: %v", rerr2)
	}
	call, rerr2 := NewCallID("call_1")
	if rerr2 != nil {
		t.Fatalf("call: %v", rerr2)
	}
	item, rerr2 := NewToolCallItem(id, call, "patch", json.RawMessage(args))
	if rerr2 != nil {
		t.Fatalf("item: %v", rerr2)
	}
	resp := Response{Source: DialectChat, Items: []ResponseItem{item}}
	smallLim := DefaultLimits()
	smallLim.MaxArgsChars = 5
	// Direct RestoreResponse has no lim parameter today; it must gain one
	// (or otherwise honor the decode/translate lim) so this 100-char
	// emulated input fails under a 5-char bound instead of succeeding.
	if _, rerr := gen.ToolPlan.RestoreResponse(resp); rerr == nil {
		t.Fatalf("RestoreResponse ignored caller limits: 100-char emulated input restored under MaxArgsChars=5 (uses DefaultLimits internally)")
	}
}

// 3. Call-ID grammar must be consistent across families (opaque).
// Stable Python accepts any str for both function_call and
// custom_tool_call history (only isinstance str). The response IR
// already canonicalized to validateCallID only (opaque, may contain
// colons/spaces). Currently function history uses validateToolName
// (1..64 [A-Za-z0-9_-]) while new custom history correctly uses
// validateCallID, so the same opaque ID is accepted for custom but
// rejected for function.
func TestReviewCustomCallIDConsistentOpaque(t *testing.T) {
	opaque := "has:colon and space"
	rawFn := `{"model":"m","input":[{"type":"function_call","call_id":"` + opaque + `","name":"lookup","arguments":"{}"}],"tools":[{"type":"function","name":"lookup","strict":false,"parameters":{"type":"object"}}]}`
	rawCus := `{"model":"m","input":[{"type":"custom_tool_call","call_id":"` + opaque + `","name":"patch","input":"hi"}],"tools":[{"type":"custom","name":"patch"}]}`
	_, _, rerrFn := decodeResponsesSource([]byte(rawFn), DefaultLimits(), responsesDestChat)
	_, _, rerrCus := decodeResponsesSource([]byte(rawCus), DefaultLimits(), responsesDestChat)
	if (rerrFn == nil) != (rerrCus == nil) {
		t.Fatalf("call-ID grammar diverges: function=%v custom=%v for opaque %q (both must be opaque per contract/stable)", rerrFn, rerrCus, opaque)
	}
	if rerrFn != nil || rerrCus != nil {
		t.Fatalf("opaque call IDs must both be accepted per stable Python/contract: function=%v custom=%v", rerrFn, rerrCus)
	}
}
