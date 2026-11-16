package protocol

import (
	"encoding/json"
	"strings"
	"testing"
)

func mustDecodeAnthropic(t *testing.T, raw string) (*Generation, []Loss) {
	t.Helper()
	g, losses, rerr := DecodeAnthropicRequest([]byte(raw), DefaultLimits())
	if rerr != nil {
		t.Fatalf("decode failed: %v", rerr)
	}
	return g, losses
}

func decodeAnthropicExpect(t *testing.T, raw string, wantStatus int) {
	t.Helper()
	_, _, rerr := DecodeAnthropicRequest([]byte(raw), DefaultLimits())
	if rerr == nil {
		t.Fatalf("expected status %d, got success for %s", wantStatus, raw)
	}
	if rerr.Status != wantStatus {
		t.Fatalf("expected status %d, got %d (%s) for %s", wantStatus, rerr.Status, rerr.Msg, raw)
	}
}

func TestAnthropicDecodeTextRequest(t *testing.T) {
	g, losses := mustDecodeAnthropic(t, `{"model":"m","max_tokens":64,
		"system":"You are helpful.",
		"messages":[{"role":"user","content":"Hi"}],
		"temperature":0.5,"top_p":0.9,"top_k":5,
		"stop_sequences":["END"],"stream":false}`)
	if len(losses) != 0 {
		t.Fatalf("unexpected losses: %v", losses)
	}
	if g.Model != "m" || len(g.Messages) != 2 {
		t.Fatalf("bad decode: %+v", g)
	}
	if g.Messages[0].Role != RoleSystem || g.Messages[1].Role != RoleUser {
		t.Fatalf("roles wrong: %+v", g.Messages)
	}
	if g.Temperature == nil || *g.Temperature != 0.5 {
		t.Fatalf("bad temperature: %+v", g.Temperature)
	}
	if g.ExtraTopK == nil || *g.ExtraTopK != 5 {
		t.Fatalf("bad top_k: %+v", g.ExtraTopK)
	}
	if g.MaxTokens == nil || *g.MaxTokens != 64 {
		t.Fatalf("bad max_tokens: %+v", g.MaxTokens)
	}
	if len(g.Stop) != 1 || g.Stop[0] != "END" {
		t.Fatalf("bad stop: %+v", g.Stop)
	}
}

func TestAnthropicDecodeRequiresMaxTokens(t *testing.T) {
	decodeAnthropicExpect(t, `{"model":"m","messages":[{"role":"user","content":"hi"}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":null,"messages":[{"role":"user","content":"hi"}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":0,"messages":[{"role":"user","content":"hi"}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":-1,"messages":[{"role":"user","content":"hi"}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":1.5,"messages":[{"role":"user","content":"hi"}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":"64","messages":[{"role":"user","content":"hi"}]}`, 400)
}

func TestAnthropicDecodeRejectsUnknownField(t *testing.T) {
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"nonsense_field":1}`, 400)
}

func TestAnthropicDecodeStreamBool(t *testing.T) {
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"stream":null}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"stream":"yes"}`, 400)
}

func TestAnthropicDecodeToolsRoundTrip(t *testing.T) {
	g, losses := mustDecodeAnthropic(t, `{"model":"m","max_tokens":64,
		"messages":[
			{"role":"user","content":"What time?"},
			{"role":"assistant","content":[
				{"type":"text","text":"Let me check."},
				{"type":"tool_use","id":"call_1","name":"get_time","input":{"tz":"UTC"}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_1","content":"noon"}]}],
		"tools":[{"name":"get_time","description":"clock",
			"input_schema":{"type":"object","properties":{"tz":{"type":"string"}}}}],
		"tool_choice":{"type":"tool","name":"get_time","disable_parallel_tool_use":true}}`)
	if len(losses) != 0 {
		t.Fatalf("unexpected losses: %v", losses)
	}
	if !g.HasTools || len(g.Tools) != 1 || g.Tools[0].Name != "get_time" {
		t.Fatalf("tools wrong: %+v", g.Tools)
	}
	if g.Choice == nil || g.Choice.Mode != "specific" || g.Choice.Name != "get_time" {
		t.Fatalf("choice wrong: %+v", g.Choice)
	}
	if g.ParallelToolCalls == nil || *g.ParallelToolCalls {
		t.Fatalf("parallel mapping wrong: %+v", g.ParallelToolCalls)
	}
	if len(g.Messages) != 3 {
		t.Fatalf("messages wrong: %+v", g.Messages)
	}
	// Identity preserved across history.
	foundCall, foundResult := false, false
	for _, m := range g.Messages {
		for _, tc := range m.ToolCalls {
			if tc.ID == "call_1" && tc.Name == "get_time" && string(tc.Arguments) == `{"tz":"UTC"}` {
				foundCall = true
			}
		}
		for _, r := range m.Results {
			if r.CallID == "call_1" && r.Content == "noon" && !r.IsError {
				foundResult = true
			}
		}
	}
	if !foundCall || !foundResult {
		t.Fatalf("identities lost: %+v", g.Messages)
	}
}

func TestAnthropicDecodeChoiceModes(t *testing.T) {
	tools := `"tools":[{"name":"a","input_schema":{"type":"object"}}]`
	for tc, mode := range map[string]string{
		`{"type":"auto"}`: "auto", `{"type":"any"}`: "any", `{"type":"none"}`: "none",
	} {
		g, _ := mustDecodeAnthropic(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],`+tools+`,"tool_choice":`+tc+`}`)
		if g.Choice == nil || g.Choice.Mode != mode {
			t.Fatalf("%s mapped to %+v", tc, g.Choice)
		}
	}
	// disable_parallel_tool_use=false is the default: no control emitted.
	g, losses := mustDecodeAnthropic(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],`+tools+`,"tool_choice":{"type":"auto","disable_parallel_tool_use":false}}`)
	if len(losses) != 0 || g.ParallelToolCalls != nil {
		t.Fatalf("false disable must be exact default: %+v %v", g.ParallelToolCalls, losses)
	}
	// A dangling auto choice without tools is dropped with a diagnostic.
	g, losses = mustDecodeAnthropic(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"tool_choice":{"type":"auto"}}`)
	if len(losses) != 1 || g.Choice != nil {
		t.Fatalf("dangling choice must be dropped with a loss: %+v %v", g.Choice, losses)
	}
	if _, rerr := EnforcePolicy(losses, false); rerr == nil || rerr.Code != CodeTranslationLoss {
		t.Fatalf("strict must refuse, got %v", rerr)
	}
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],`+tools+`,"tool_choice":{"type":"tool","name":"ghost"}}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"tool_choice":{"type":"tool","name":"ghost"}}`, 400)
}

func TestAnthropicDecodeRejectsMixedOrder(t *testing.T) {
	// Text after a tool_use cannot be preserved by the Chat destination.
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[
		{"role":"assistant","content":[
			{"type":"tool_use","id":"c1","name":"a","input":{}},
			{"type":"text","text":"late"}]}]}`, 400)
	// Text mixed with tool results cannot be split in a guessed order.
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[
		{"role":"user","content":[
			{"type":"text","text":"here"},
			{"type":"tool_result","tool_use_id":"c1","content":"x"}]},
		{"role":"assistant","content":[{"type":"tool_use","id":"c1","name":"a","input":{}}]}]}`, 400)
	// ... even in lossy mode: mixed order is a validation error, not a loss.
	raw := `{"model":"m","max_tokens":8,"messages":[
		{"role":"assistant","content":[
			{"type":"text","text":"first"},
			{"type":"tool_use","id":"c1","name":"a","input":{}},
			{"type":"text","text":"second"}]}]}`
	_, losses, rerr := DecodeAnthropicRequest([]byte(raw), DefaultLimits())
	if rerr == nil || rerr.Status != 400 {
		t.Fatalf("mixed order must 400 in lossy-capable decode, got %v (%v)", rerr, losses)
	}
}

func TestAnthropicDecodeHistoryIdentity(t *testing.T) {
	call := `{"role":"assistant","content":[{"type":"tool_use","id":"call-1","name":"a","input":{}}]}`
	hist := func(body string) string {
		return `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"},` + call + `,` + body + `]}`
	}
	decodeAnthropicExpect(t, hist(`{"role":"user","content":[{"type":"tool_result","tool_use_id":"call-9","content":"x"}]}`), 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"assistant","content":[
		{"type":"tool_use","id":"call-1","name":"a","input":{}},
		{"type":"tool_use","id":"call-1","name":"b","input":{}}]}]}`, 400)
	decodeAnthropicExpect(t, hist(`{"role":"user","content":[{"type":"tool_result","tool_use_id":"call-1","content":"x"},{"type":"tool_result","tool_use_id":"call-1","content":"y"}]}`), 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"assistant","content":[
		{"type":"tool_use","name":"a","input":{}}]}]}`, 400)
}

func TestAnthropicDecodeLossyRejectsMalformed(t *testing.T) {
	base := `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]`
	decodeAnthropicExpect(t, base+`,"service_tier":7}`, 400)
	decodeAnthropicExpect(t, base+`,"service_tier":"priority"}`, 400)
	decodeAnthropicExpect(t, base+`,"metadata":{"user_id":7}}`, 400)
	decodeAnthropicExpect(t, base+`,"metadata":{"unknown":{}}}`, 400)
	decodeAnthropicExpect(t, base+`,"output_config":{"format":{"type":"json_object"}}}`, 400)
	decodeAnthropicExpect(t, base+`,"thinking":{"type":"enabled","budget_tokens":1024}}`, 400)
	decodeAnthropicExpect(t, base+`,"thinking":{"type":"mystery"}}`, 400)
	// Well-formed unbridged fields are diagnosed losses, not errors.
	g, losses := mustDecodeAnthropic(t, base+`,"service_tier":"auto","metadata":{"user_id":"u1"},"thinking":{"type":"disabled"}}`)
	if len(losses) != 2 {
		t.Fatalf("expected 2 losses, got %v", losses)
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
	if strings.Contains(hdr, "u1") {
		t.Fatalf("loss header must not carry values: %q", hdr)
	}
	_ = g
}

func TestAnthropicDecodeNativeToolsRejected(t *testing.T) {
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],
		"tools":[{"type":"bash_20250124","name":"bash"}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],
		"tools":[{"type":"web_search_20250305","name":"web_search"}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],
		"messages2":[]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":[
		{"type":"image","source":{"type":"base64","data":"eA==","media_type":"image/png"}}]}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":[
		{"type":"thinking","thinking":"h","signature":"s"}]}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":[
		{"type":"text","text":"x","citations":[{"type":"char_location","cited_text":"y"}]}]}]}`, 400)
}

func TestAnthropicDecodeNestedValidation(t *testing.T) {
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi","bogus":1}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":[{"type":"text","text":"x","bogus":[]}]}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user"}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":null}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":""}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"system","content":"hi"}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"assistant","content":[
		{"type":"tool_use","id":"c1","name":"a","input":[1]}]}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"assistant","content":[
		{"type":"tool_use","id":"c1","name":"a","input":"x"}]}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"assistant","content":[
		{"type":"tool_use","id":"c1","name":"a","input":{},"zzz":1}]}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"x"}],
		"tools":[{"name":"a","input_schema":{"type":"object"}}],"tool_choice":{"type":"tool"}}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"x"}],
		"tools":[{"name":"a","input_schema":{"type":"object"}}],"tool_choice":{"type":"auto","name":"a"}}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"x"}],
		"tools":[{"name":"has space","input_schema":{"type":"object"}}]}`, 400)
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"x"}],
		"tools":[{"name":"a","input_schema":{"type":"object"}}],"tool_choice":{"type":"auto","disable_parallel_tool_use":"yes"}}`, 400)
}

func TestAnthropicDecodeNumberPreservation(t *testing.T) {
	g, _ := mustDecodeAnthropic(t, `{"model":"m","max_tokens":8,"messages":[
		{"role":"assistant","content":[{"type":"tool_use","id":"c1","name":"calc","input":{"n":9007199254740993,"f":1.10}}]}]}`)
	args := string(g.Messages[0].ToolCalls[0].Arguments)
	if !strings.Contains(args, "9007199254740993") {
		t.Fatalf("large integer not preserved: %s", args)
	}
	if !strings.Contains(args, "1.10") {
		t.Fatalf("number literal not preserved: %s", args)
	}
}

func TestAnthropicDecodeResultLosses(t *testing.T) {
	// is_error has no Chat representation: strict refuses, lossy drops.
	raw := `{"model":"m","max_tokens":8,"messages":[
		{"role":"assistant","content":[{"type":"tool_use","id":"c1","name":"a","input":{}}]},
		{"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":"boom","is_error":true}]}]}`
	_, losses, rerr := DecodeAnthropicRequest([]byte(raw), DefaultLimits())
	if rerr != nil {
		t.Fatalf("decode: %v", rerr)
	}
	if len(losses) != 1 || !strings.Contains(losses[0].Field, "is_error") {
		t.Fatalf("is_error must be a single loss: %v", losses)
	}
	if _, rerr := EnforcePolicy(losses, false); rerr == nil {
		t.Fatalf("strict must refuse is_error")
	}
	g, kept, rerr := func() (*Generation, []Loss, *RouterError) {
		g, l, r := DecodeAnthropicRequest([]byte(raw), DefaultLimits())
		if r != nil {
			return nil, nil, r
		}
		k, r := EnforcePolicy(l, true)
		return g, k, r
	}()
	if rerr != nil {
		t.Fatalf("lossy must allow: %v", rerr)
	}
	_ = kept
	if g.Messages[1].Results[0].Content != "boom" || g.Messages[1].Results[0].IsError {
		t.Fatalf("lossy result wrong: %+v", g.Messages[1].Results[0])
	}
	// Malformed is_error is a 400 even in lossy mode.
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[
		{"role":"assistant","content":[{"type":"tool_use","id":"c1","name":"a","input":{}}]},
		{"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":"x","is_error":"yes"}]}]}`, 400)
}

func TestAnthropicDecodeToolStrictLoss(t *testing.T) {
	g, losses := mustDecodeAnthropic(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],
		"tools":[{"name":"a","input_schema":{"type":"object"},"strict":true}]}`)
	if len(losses) != 1 || !strings.Contains(losses[0].Field, "strict") {
		t.Fatalf("strict:true must be a loss: %v", losses)
	}
	_ = g
	decodeAnthropicExpect(t, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],
		"tools":[{"name":"a","input_schema":{"type":"object"},"strict":"yes"}]}`, 400)
}

func TestAnthropicEncodeChatWire(t *testing.T) {
	g, _ := mustDecodeAnthropic(t, `{"model":"public","max_tokens":64,
		"system":[{"type":"text","text":"Be helpful."}],
		"messages":[
			{"role":"user","content":"What time?"},
			{"role":"assistant","content":[
				{"type":"text","text":"Checking."},
				{"type":"tool_use","id":"call_1","name":"get_time","input":{"tz":"UTC"}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_1","content":"noon"}]}],
		"temperature":0.5,"top_p":0.9,"top_k":3,"stop_sequences":["END"],"stream":true,
		"tools":[{"name":"get_time","description":"clock",
			"input_schema":{"type":"object","properties":{"tz":{"type":"string"}}}}],
		"tool_choice":{"type":"tool","name":"get_time","disable_parallel_tool_use":true}}`)
	out, rerr := EncodeChatRequest(g, "upstream-model")
	if rerr != nil {
		t.Fatalf("encode failed: %v", rerr)
	}
	var body struct {
		Model    string `json:"model"`
		Stream   bool   `json:"stream"`
		Messages []struct {
			Role      string `json:"role"`
			Content   any    `json:"content"`
			ToolCalls []struct {
				ID       string `json:"id"`
				Type     string `json:"type"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
			ToolCallID string `json:"tool_call_id"`
		} `json:"messages"`
		MaxTokens   *int     `json:"max_tokens"`
		Temperature *float64 `json:"temperature"`
		TopP        *float64 `json:"top_p"`
		Stop        []string `json:"stop"`
		Tools       []struct {
			Type     string `json:"type"`
			Function struct {
				Name       string          `json:"name"`
				Parameters json.RawMessage `json:"parameters"`
			} `json:"function"`
		} `json:"tools"`
		ToolChoice        map[string]any `json:"tool_choice"`
		ParallelToolCalls *bool          `json:"parallel_tool_calls"`
		StreamOptions     map[string]any `json:"stream_options"`
		ExtraBody         map[string]any `json:"extra_body"`
	}
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatal(err)
	}
	if body.Model != "upstream-model" {
		t.Fatalf("model not replaced: %v", body.Model)
	}
	if !body.Stream || body.StreamOptions["include_usage"] != true {
		t.Fatalf("streaming must request upstream usage: %+v", body.StreamOptions)
	}
	if len(body.Messages) != 4 {
		t.Fatalf("messages wrong: %s", out)
	}
	if body.Messages[0].Role != "system" {
		t.Fatalf("system first: %s", out)
	}
	if body.Messages[2].Role != "assistant" || len(body.Messages[2].ToolCalls) != 1 {
		t.Fatalf("assistant calls wrong: %s", out)
	}
	tc := body.Messages[2].ToolCalls[0]
	if tc.ID != "call_1" || tc.Type != "function" || tc.Function.Name != "get_time" {
		t.Fatalf("call identity lost: %+v", tc)
	}
	var args map[string]string
	if err := json.Unmarshal([]byte(tc.Function.Arguments), &args); err != nil || args["tz"] != "UTC" {
		t.Fatalf("args wrong: %q", tc.Function.Arguments)
	}
	if body.Messages[3].Role != "tool" || body.Messages[3].ToolCallID != "call_1" {
		t.Fatalf("tool result wrong: %s", out)
	}
	if body.ToolChoice["type"] != "function" || body.ToolChoice["function"].(map[string]any)["name"] != "get_time" {
		t.Fatalf("choice wrong: %v", body.ToolChoice)
	}
	if body.ParallelToolCalls == nil || *body.ParallelToolCalls {
		t.Fatalf("parallel mapping wrong: %v", body.ParallelToolCalls)
	}
	if body.ExtraBody["top_k"] != float64(3) {
		t.Fatalf("top_k wrong: %v", body.ExtraBody)
	}
	if body.MaxTokens == nil || *body.MaxTokens != 64 {
		t.Fatalf("max_tokens wrong: %s", out)
	}
}

func TestAnthropicEncodeNonStreamOmitsUsage(t *testing.T) {
	g, _ := mustDecodeAnthropic(t, `{"model":"m","max_tokens":8,
		"messages":[{"role":"user","content":"hi"}]}`)
	out, rerr := EncodeChatRequest(g, "up")
	if rerr != nil {
		t.Fatalf("encode: %v", rerr)
	}
	if strings.Contains(string(out), "stream_options") {
		t.Fatalf("non-streaming must not request usage: %s", out)
	}
	var body map[string]any
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatal(err)
	}
	if _, ok := body["tools"]; ok {
		t.Fatalf("no tools must mean no tools key: %s", out)
	}
}
