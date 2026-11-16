package protocol

import (
	"encoding/json"
	"strings"
	"testing"
)

func mustDecode(t *testing.T, raw string) (*Generation, []Loss) {
	t.Helper()
	g, losses, rerr := DecodeChatRequest([]byte(raw), DefaultLimits())
	if rerr != nil {
		t.Fatalf("decode failed: %v", rerr)
	}
	return g, losses
}

func TestDecodeTextRequest(t *testing.T) {
	g, losses := mustDecode(t, `{"model":"m","messages":[
		{"role":"system","content":"You are helpful."},
		{"role":"user","content":"Hi"}],
		"temperature":0.5,"max_tokens":64,"stop":["END"],"stream":false}`)
	if len(losses) != 0 {
		t.Fatalf("unexpected losses: %v", losses)
	}
	if g.Model != "m" || len(g.Messages) != 2 {
		t.Fatalf("bad decode: %+v", g)
	}
	if g.Temperature == nil || *g.Temperature != 0.5 {
		t.Fatalf("bad temperature: %+v", g.Temperature)
	}
	out, rerr := EncodeAnthropicRequest(g, "upstream-model")
	if rerr != nil {
		t.Fatalf("encode failed: %v", rerr)
	}
	var body map[string]any
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatal(err)
	}
	if body["model"] != "upstream-model" {
		t.Fatalf("model not replaced: %v", body["model"])
	}
	sys, ok := body["system"].([]any)
	if !ok || len(sys) != 1 {
		t.Fatalf("system not hoisted: %v", body["system"])
	}
	msgs := body["messages"].([]any)
	if len(msgs) != 1 || msgs[0].(map[string]any)["role"] != "user" {
		t.Fatalf("messages wrong: %v", body["messages"])
	}
	if body["max_tokens"] != float64(64) {
		t.Fatalf("max_tokens wrong: %v", body["max_tokens"])
	}
	if _, ok := body["stream"]; !ok {
		t.Fatalf("stream must be explicit: %v", body)
	}
}

func TestDecodeRejectsUnknownField(t *testing.T) {
	_, _, rerr := DecodeChatRequest([]byte(`{"model":"m","messages":[],"nonsense_field":1}`), DefaultLimits())
	if rerr == nil || rerr.Status != 400 {
		t.Fatalf("expected 400, got %v", rerr)
	}
}

func TestStrictRejectsUnmappedKnownField(t *testing.T) {
	_, losses := mustDecode(t, `{"model":"m","messages":[{"role":"user","content":"hi"}],"seed":7}`)
	if len(losses) == 0 {
		t.Fatalf("expected losses, got none")
	}
	if _, rerr := EnforcePolicy(losses, false); rerr == nil || rerr.Code != CodeTranslationLoss {
		t.Fatalf("strict must refuse, got %v", rerr)
	}
	kept, rerr := EnforcePolicy(losses, true)
	if rerr != nil {
		t.Fatalf("lossy must allow: %v", rerr)
	}
	hdr := EncodeLosses(kept)
	var decoded []Loss
	if err := json.Unmarshal([]byte(hdr), &decoded); err != nil || len(decoded) == 0 {
		t.Fatalf("bad loss header: %q", hdr)
	}
	if strings.Contains(hdr, "hi") {
		t.Fatalf("loss header must not carry values: %q", hdr)
	}
}

func TestMetadataAlwaysRejected(t *testing.T) {
	_, _, rerr := DecodeChatRequest([]byte(`{"model":"m","messages":[],"metadata":{"user_id":"x"}}`), DefaultLimits())
	if rerr == nil || rerr.Status != 400 {
		t.Fatalf("expected 400, got %v", rerr)
	}
}

func TestToolsRoundTrip(t *testing.T) {
	g, losses := mustDecode(t, `{"model":"m","messages":[
		{"role":"user","content":"What time?"},
		{"role":"assistant","content":"","tool_calls":[
			{"id":"call_1","type":"function","function":{"name":"get_time","arguments":"{\"tz\":\"UTC\"}"}}]},
		{"role":"tool","tool_call_id":"call_1","content":"noon"}],
		"tools":[{"type":"function","function":{"name":"get_time","description":"clock",
			"parameters":{"type":"object","properties":{"tz":{"type":"string"}}}}}],
		"tool_choice":{"type":"function","function":{"name":"get_time"}},
		"parallel_tool_calls":false}`)
	if len(losses) != 0 {
		t.Fatalf("unexpected losses: %v", losses)
	}
	out, rerr := EncodeAnthropicRequest(g, "up")
	if rerr != nil {
		t.Fatalf("encode failed: %v", rerr)
	}
	var body struct {
		Tools []struct {
			Name        string         `json:"name"`
			InputSchema map[string]any `json:"input_schema"`
		} `json:"tools"`
		ToolChoice map[string]any `json:"tool_choice"`
		Messages   []struct {
			Role    string `json:"role"`
			Content []struct {
				Type      string `json:"type"`
				ID        string `json:"id"`
				Name      string `json:"name"`
				ToolUseID string `json:"tool_use_id"`
			} `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatal(err)
	}
	if len(body.Tools) != 1 || body.Tools[0].Name != "get_time" {
		t.Fatalf("tools wrong: %v", body.Tools)
	}
	if body.ToolChoice["type"] != "tool" || body.ToolChoice["name"] != "get_time" {
		t.Fatalf("choice wrong: %v", body.ToolChoice)
	}
	if body.ToolChoice["disable_parallel_tool_use"] != true {
		t.Fatalf("parallel mapping wrong: %v", body.ToolChoice)
	}
	// Identity preserved across history.
	found := false
	for _, m := range body.Messages {
		for _, c := range m.Content {
			if c.Type == "tool_use" && c.ID == "call_1" && c.Name == "get_time" {
				found = true
			}
			if c.Type == "tool_result" && c.ToolUseID == "call_1" {
				found = found && true
			}
		}
	}
	if !found {
		t.Fatalf("identities lost: %s", out)
	}
}

func TestResponseJSON(t *testing.T) {
	raw := `{"id":"msg_1","type":"message","role":"assistant","model":"up",
		"content":[{"type":"text","text":"Hi "},{"type":"text","text":"there"},
			{"type":"tool_use","id":"to_1","name":"get_time","input":{"tz":"UTC"}}],
		"stop_reason":"tool_use","usage":{"input_tokens":10,"output_tokens":5}}`
	out, rerr := TranslateAnthropicJSON([]byte(raw), "public", DefaultLimits())
	if rerr != nil {
		t.Fatalf("translate failed: %v", rerr)
	}
	var body struct {
		Model   string `json:"model"`
		Choices []struct {
			Message struct {
				Content   string `json:"content"`
				ToolCalls []struct {
					ID       string `json:"id"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
			Completion   int `json:"completion_tokens"`
			Total        int `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatal(err)
	}
	if body.Model != "public" {
		t.Fatalf("public model not restored: %q", body.Model)
	}
	if body.Choices[0].Message.Content != "Hi there" {
		t.Fatalf("content wrong: %q", body.Choices[0].Message.Content)
	}
	if body.Choices[0].FinishReason != "tool_calls" {
		t.Fatalf("finish wrong: %q", body.Choices[0].FinishReason)
	}
	tc := body.Choices[0].Message.ToolCalls[0]
	if tc.ID != "to_1" || tc.Function.Name != "get_time" {
		t.Fatalf("identity lost: %+v", tc)
	}
	var args map[string]string
	if err := json.Unmarshal([]byte(tc.Function.Arguments), &args); err != nil || args["tz"] != "UTC" {
		t.Fatalf("args wrong: %q", tc.Function.Arguments)
	}
	if body.Usage.Total != 15 {
		t.Fatalf("usage wrong: %+v", body.Usage)
	}
}

func TestResponseJSONRejectsThinking(t *testing.T) {
	raw := `{"id":"m","type":"message","role":"assistant","model":"up",
		"content":[{"type":"thinking","thinking":"hmm"}],
		"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`
	if _, rerr := TranslateAnthropicJSON([]byte(raw), "public", DefaultLimits()); rerr == nil || rerr.Status != 502 {
		t.Fatalf("expected 502, got %v", rerr)
	}
	// Same in lossy mode: response losses are failures, not header diagnostics.
}

func TestSSETextStream(t *testing.T) {
	upstream := "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"usage\":{\"input_tokens\":8}}}\n\n" +
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}\n\n" +
		"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":3}}\n\n" +
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
	var sb strings.Builder
	tr := &SSETranslator{PublicModel: "public", IncludeUsage: true, Limits: DefaultLimits()}
	if rerr := tr.Translate(strings.NewReader(upstream), &sb, nil); rerr != nil {
		t.Fatalf("stream failed: %v", rerr)
	}
	out := sb.String()
	if !strings.Contains(out, `"content":"Hello"`) {
		t.Fatalf("missing text delta: %s", out)
	}
	if !strings.Contains(out, `"finish_reason":"stop"`) {
		t.Fatalf("missing finish: %s", out)
	}
	if !strings.Contains(out, `"prompt_tokens":8`) {
		t.Fatalf("missing usage: %s", out)
	}
	if !strings.HasSuffix(out, "data: [DONE]\n\n") {
		t.Fatalf("missing terminator: %s", out)
	}
}

func TestSSETruncationFails(t *testing.T) {
	upstream := "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\"}}\n\n" +
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n"
	var sb strings.Builder
	tr := &SSETranslator{PublicModel: "public", Limits: DefaultLimits()}
	if rerr := tr.Translate(strings.NewReader(upstream), &sb, nil); rerr == nil {
		t.Fatalf("truncated stream must fail")
	}
	if strings.Contains(sb.String(), "[DONE]") {
		t.Fatalf("truncated stream must not emit success marker")
	}
}

func TestSSEUnknownEventFails(t *testing.T) {
	upstream := "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\"}}\n\n" +
		"event: citational_dance\ndata: {}\n\n"
	var sb strings.Builder
	tr := &SSETranslator{PublicModel: "public", Limits: DefaultLimits()}
	if rerr := tr.Translate(strings.NewReader(upstream), &sb, nil); rerr == nil {
		t.Fatalf("unknown event must fail")
	}
}
