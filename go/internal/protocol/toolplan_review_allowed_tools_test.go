package protocol

import (
	"testing"
)

// Review: allowed_tools members carrying a Responses namespace must flatten
// through the request plan like any other function reference, then report
// the unbridged set as a diagnosed loss (strict refuses, lossy drops).
// Python flatten_namespaces recurses into allowed_tools members; the Go
// decoder currently rejects the namespace key as an unsupported field.
func TestReviewAllowedToolsNamespaceFlattensToLoss(t *testing.T) {
	raw := `{"model":"m","input":"hi","tools":[{"type":"namespace","name":"muse","tools":[{"type":"function","name":"lookup","parameters":{"type":"object"},"strict":false}]}],"tool_choice":{"type":"allowed_tools","mode":"auto","tools":[{"type":"function","name":"lookup","namespace":"muse"}]}}`
	for _, dest := range []responsesDestination{responsesDestChat, responsesDestAnthropic, responsesDestGemini} {
		_, losses, rerr := decodeResponsesSource([]byte(raw), DefaultLimits(), dest)
		if rerr != nil {
			t.Fatalf("dest %d: namespaced allowed_tools member must validate then drop as loss, got hard error %v", dest, rerr)
		}
		if len(losses) == 0 {
			t.Fatalf("dest %d: expected tool_choice loss, got none", dest)
		}
	}
}
