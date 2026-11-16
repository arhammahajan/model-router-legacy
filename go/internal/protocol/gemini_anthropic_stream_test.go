package protocol

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

// RED: Anthropic upstream SSE translated to Gemini downstream framing.

func sseInput(lines ...string) string {
	return strings.Join(lines, "\n") + "\n"
}

func startEvent() string {
	return `event: message_start` + "\n" + `data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-x","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}` + "\n"
}

func translateSSE(t *testing.T, input string) string {
	t.Helper()
	tr := &AnthropicToGeminiSSETranslator{PublicModel: "public-model", Limits: DefaultLimits()}
	var buf bytes.Buffer
	if rerr := tr.Translate(strings.NewReader(input), &buf, nil); rerr != nil {
		t.Fatalf("translate: %v", rerr)
	}
	return buf.String()
}

func sseFrames(t *testing.T, out string) []map[string]any {
	t.Helper()
	var frames []map[string]any
	for _, chunk := range strings.Split(out, "data: ") {
		chunk = strings.TrimSpace(chunk)
		if chunk == "" {
			continue
		}
		var obj map[string]any
		if err := json.Unmarshal([]byte(chunk), &obj); err != nil {
			t.Fatalf("frame must be JSON: %q: %v", chunk, err)
		}
		frames = append(frames, obj)
	}
	return frames
}

// Text streams immediately; the terminal carries finish + usage only.
func TestAnthropicSSEToGeminiText(t *testing.T) {
	in := sseInput(
		startEvent(),
		`event: content_block_start`,
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
		``,
		`event: content_block_delta`,
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hel"}}`,
		``,
		`event: content_block_delta`,
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"lo"}}`,
		``,
		`event: content_block_stop`,
		`data: {"type":"content_block_stop","index":0}`,
		``,
		`event: message_delta`,
		`data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":7}}`,
		``,
		`event: message_stop`,
		`data: {"type":"message_stop"}`,
		``,
	)
	out := translateSSE(t, in)
	if strings.Contains(out, "[DONE]") {
		t.Fatalf("Gemini SSE must not use DONE: %q", out)
	}
	frames := sseFrames(t, out)
	if len(frames) != 3 {
		t.Fatalf("two text frames plus terminal required, got %d: %q", len(frames), out)
	}
	first := frames[0]["candidates"].([]any)[0].(map[string]any)
	parts := first["content"].(map[string]any)["parts"].([]any)
	if len(parts) != 1 || parts[0].(map[string]any)["text"] != "Hel" {
		t.Fatalf("first text must flush immediately: %q", out)
	}
	if _, hasFinish := first["finishReason"]; hasFinish {
		t.Fatalf("non-terminal frames carry no finish: %q", out)
	}
	last := frames[2]
	cand := last["candidates"].([]any)[0].(map[string]any)
	if cand["finishReason"] != "STOP" {
		t.Fatalf("terminal must carry STOP: %q", out)
	}
	if len(cand["content"].(map[string]any)["parts"].([]any)) != 0 {
		t.Fatalf("terminal must not duplicate text: %q", out)
	}
	usage := last["usageMetadata"].(map[string]any)
	if usage["promptTokenCount"] != float64(10) || usage["candidatesTokenCount"] != float64(7) ||
		usage["totalTokenCount"] != float64(17) {
		t.Fatalf("terminal usage must be authoritative: %q", out)
	}
	if last["modelVersion"] != "public-model" || last["responseId"] != "msg_1" {
		t.Fatalf("terminal must stamp model and response identity: %q", out)
	}
}

// A tool_use emits exactly once, complete, at block stop.
func TestAnthropicSSEToGeminiTool(t *testing.T) {
	in := sseInput(
		startEvent(),
		`event: content_block_start`,
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{}}}`,
		``,
		`event: content_block_delta`,
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"loc\":"}}`,
		``,
		`event: content_block_delta`,
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"1,\"unit\":\"c\"}"}}`,
		``,
		`event: content_block_stop`,
		`data: {"type":"content_block_stop","index":0}`,
		``,
		`event: message_delta`,
		`data: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":20}}`,
		``,
		`event: message_stop`,
		`data: {"type":"message_stop"}`,
		``,
	)
	frames := sseFrames(t, translateSSE(t, in))
	if len(frames) != 2 {
		t.Fatalf("one tool frame plus terminal required, got %d", len(frames))
	}
	call := frames[0]["candidates"].([]any)[0].(map[string]any)["content"].(map[string]any)["parts"].([]any)[0].(map[string]any)["functionCall"].(map[string]any)
	if call["id"] != "toolu_1" || call["name"] != "get_weather" {
		t.Fatalf("complete call identity required: %v", call)
	}
	args, _ := json.Marshal(call["args"])
	var decoded map[string]any
	if err := json.Unmarshal(args, &decoded); err != nil || decoded["unit"] != "c" || decoded["loc"] != float64(1) {
		t.Fatalf("complete args required once: %v", call["args"])
	}
	last := frames[1]["candidates"].([]any)[0].(map[string]any)
	if last["finishReason"] != "STOP" || len(last["content"].(map[string]any)["parts"].([]any)) != 0 {
		t.Fatalf("terminal carries finish only: %v", last)
	}
}

// Parallel complete calls release by logical index.
func TestAnthropicSSEToGeminiParallelOrder(t *testing.T) {
	in := sseInput(
		startEvent(),
		`event: content_block_start`,
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_0","name":"a","input":{}}}`,
		``,
		`event: content_block_start`,
		`data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"b","input":{}}}`,
		``,
		`event: content_block_stop`,
		`data: {"type":"content_block_stop","index":1}`,
		``,
		`event: content_block_stop`,
		`data: {"type":"content_block_stop","index":0}`,
		``,
		`event: message_delta`,
		`data: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":3}}`,
		``,
		`event: message_stop`,
		`data: {"type":"message_stop"}`,
		``,
	)
	frames := sseFrames(t, translateSSE(t, in))
	if len(frames) != 3 {
		t.Fatalf("two ordered tool frames plus terminal required, got %d", len(frames))
	}
	first := frames[0]["candidates"].([]any)[0].(map[string]any)["content"].(map[string]any)["parts"].([]any)[0].(map[string]any)["functionCall"].(map[string]any)
	second := frames[1]["candidates"].([]any)[0].(map[string]any)["content"].(map[string]any)["parts"].([]any)[0].(map[string]any)["functionCall"].(map[string]any)
	if first["id"] != "toolu_0" || second["id"] != "toolu_1" {
		t.Fatalf("calls must release by logical index: %v %v", first["id"], second["id"])
	}
}

// A block that arrives whole (seeded args, no deltas) is preserved.
func TestAnthropicSSEToGeminiSeededTool(t *testing.T) {
	in := sseInput(
		startEvent(),
		`event: content_block_start`,
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_9","name":"calc","input":{"n":9007199254740993}}}`,
		``,
		`event: content_block_stop`,
		`data: {"type":"content_block_stop","index":0}`,
		``,
		`event: message_delta`,
		`data: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":9}}`,
		``,
		`event: message_stop`,
		`data: {"type":"message_stop"}`,
		``,
	)
	out := translateSSE(t, in)
	if !strings.Contains(out, "9007199254740993") {
		t.Fatalf("seeded args must survive raw: %q", out)
	}
	frames := sseFrames(t, out)
	if len(frames) != 2 {
		t.Fatalf("one tool frame plus terminal required, got %d: %q", len(frames), out)
	}
}

// Later text while an earlier call is incomplete fails closed.
func TestAnthropicSSEToGeminiReorderFails(t *testing.T) {
	in := sseInput(
		startEvent(),
		`event: content_block_start`,
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_0","name":"a","input":{}}}`,
		``,
		`event: content_block_start`,
		`data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":"late"}}`,
		``,
	)
	tr := &AnthropicToGeminiSSETranslator{PublicModel: "p", Limits: DefaultLimits()}
	var buf bytes.Buffer
	if rerr := tr.Translate(strings.NewReader(in), &buf, nil); rerr == nil || rerr.Status != 502 {
		t.Fatalf("later text before an incomplete call must fail closed, got %v", rerr)
	}
}

// Strict event/type agreement and mandatory terminal accounting.
func TestAnthropicSSEToGeminiStrictness(t *testing.T) {
	cases := []struct {
		name  string
		lines []string
	}{
		{"data only frame", []string{"data: {}", ""}},
		{"unknown event", []string{"event: bogus", `data: {"type":"bogus"}`, ""}},
		{"thinking delta", []string{
			startEvent(),
			`event: content_block_start`,
			`data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}`,
			``,
		}},
		{"duplicate start", []string{startEvent(), startEvent()}},
		{"delta unknown block", []string{
			startEvent(),
			`event: content_block_delta`,
			`data: {"type":"content_block_delta","index":3,"delta":{"type":"text_delta","text":"x"}}`,
			``,
		}},
		{"truncated", []string{startEvent()}},
		{"stop without accounting", []string{
			startEvent(),
			`event: message_stop`,
			`data: {"type":"message_stop"}`,
			``,
		}},
		{"refusal stop", []string{
			startEvent(),
			`event: message_delta`,
			`data: {"type":"message_delta","delta":{"stop_reason":"refusal","stop_sequence":null},"usage":{"output_tokens":1}}`,
			``,
			`event: message_stop`,
			`data: {"type":"message_stop"}`,
			``,
		}},
		{"unfinished block at stop", []string{
			startEvent(),
			`event: content_block_start`,
			`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"x"}}`,
			``,
			`event: message_delta`,
			`data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}`,
			``,
			`event: message_stop`,
			`data: {"type":"message_stop"}`,
			``,
		}},
		{"error event", []string{
			startEvent(),
			`event: error`,
			`data: {"type":"error","error":{"type":"overloaded_error","message":"busy"}}`,
			``,
		}},
	}
	for _, tc := range cases {
		tr := &AnthropicToGeminiSSETranslator{PublicModel: "p", Limits: DefaultLimits()}
		var buf bytes.Buffer
		if rerr := tr.Translate(strings.NewReader(sseInput(tc.lines...)), &buf, nil); rerr == nil || rerr.Status != 502 {
			t.Fatalf("%s must fail closed, got %v", tc.name, rerr)
		}
	}
}

// The JSON-array framer writes one incremental array; failures after the
// first frame leave it unclosed, and usage rides on the terminal object.
func TestAnthropicJSONArrayToGemini(t *testing.T) {
	in := sseInput(
		startEvent(),
		`event: content_block_start`,
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"hi"}}`,
		``,
		`event: content_block_stop`,
		`data: {"type":"content_block_stop","index":0}`,
		``,
		`event: message_delta`,
		`data: {"type":"message_delta","delta":{"stop_reason":"max_tokens","stop_sequence":null},"usage":{"output_tokens":4}}`,
		``,
		`event: message_stop`,
		`data: {"type":"message_stop"}`,
		``,
	)
	tr := &AnthropicToGeminiJSONArrayTranslator{PublicModel: "p", Limits: DefaultLimits()}
	var buf bytes.Buffer
	if rerr := tr.Translate(strings.NewReader(in), &buf, nil); rerr != nil {
		t.Fatalf("translate: %v", rerr)
	}
	out := strings.TrimSpace(buf.String())
	if !strings.HasPrefix(out, "[") || !strings.HasSuffix(out, "]") {
		t.Fatalf("array must open and close: %q", out)
	}
	var arr []map[string]any
	if err := json.Unmarshal([]byte(out), &arr); err != nil || len(arr) != 2 {
		t.Fatalf("two incremental objects required: %q: %v", out, err)
	}
	last := arr[1]["candidates"].([]any)[0].(map[string]any)
	if last["finishReason"] != "MAX_TOKENS" {
		t.Fatalf("terminal finish must map: %q", out)
	}
	if _, ok := arr[1]["usageMetadata"]; !ok {
		t.Fatalf("terminal usage required: %q", out)
	}

	// Mid-array failure leaves the array unclosed and carries no success.
	bad := sseInput(
		startEvent(),
		`event: content_block_start`,
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"hi"}}`,
		``,
		`event: content_block_delta`,
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"nope"}}`,
		``,
	)
	tr2 := &AnthropicToGeminiJSONArrayTranslator{PublicModel: "p", Limits: DefaultLimits()}
	var buf2 bytes.Buffer
	if rerr := tr2.Translate(strings.NewReader(bad), &buf2, nil); rerr == nil || rerr.Status != 502 {
		t.Fatalf("mid-array failure must be 502, got %v", rerr)
	}
	partial := strings.TrimSpace(buf2.String())
	if !strings.HasPrefix(partial, "[") || strings.HasSuffix(partial, "]") {
		t.Fatalf("failed array must stay unclosed: %q", partial)
	}
}
