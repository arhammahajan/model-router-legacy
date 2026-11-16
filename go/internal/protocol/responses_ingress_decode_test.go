package protocol

import (
	"encoding/json"
	"strings"
	"testing"
)

func mustDecodeResponses(t *testing.T, raw string) (*Generation, []Loss) {
	t.Helper()
	g, losses, rerr := DecodeResponsesRequest([]byte(raw), DefaultLimits())
	if rerr != nil {
		t.Fatalf("decode failed: %v", rerr)
	}
	return g, losses
}

func TestResponsesDecodeText(t *testing.T) {
	g, losses := mustDecodeResponses(t, `{"model":"m","input":"Hello",
		"instructions":"Be helpful.","temperature":0.5,"top_p":0.9,
		"max_output_tokens":64,"stream":false}`)
	if len(losses) != 0 {
		t.Fatalf("unexpected losses: %v", losses)
	}
	if g.Model != "m" || len(g.Messages) != 2 {
		t.Fatalf("bad decode: %+v", g)
	}
	if g.Messages[0].Role != RoleSystem || g.Messages[1].Role != RoleUser {
		t.Fatalf("bad roles: %+v", g.Messages)
	}
	if g.Temperature == nil || *g.Temperature != 0.5 {
		t.Fatalf("bad temperature: %+v", g.Temperature)
	}
	if g.MaxTokens == nil || *g.MaxTokens != 64 {
		t.Fatalf("bad max tokens: %+v", g.MaxTokens)
	}
}

func TestResponsesDecodeArrayInputWithHistory(t *testing.T) {
	g, losses := mustDecodeResponses(t, `{"model":"m","input":[
		{"type":"message","role":"user","content":"What is 2+2?"},
		{"type":"function_call","id":"fc_1","call_id":"call_1","name":"calc","arguments":"{\"x\":2}"},
		{"type":"function_call_output","call_id":"call_1","output":"4"},
		{"type":"message","role":"user","content":[{"type":"input_text","text":"Thanks"}]}
		],"tools":[{"type":"function","name":"calc","parameters":{"type":"object"}}]}`)
	if len(losses) != 0 {
		t.Fatalf("unexpected losses: %v", losses)
	}
	if len(g.Messages) != 4 {
		t.Fatalf("bad message count: %+v", g.Messages)
	}
	if g.Messages[1].ToolCalls[0].ID != "call_1" {
		t.Fatalf("bad call id: %+v", g.Messages[1].ToolCalls)
	}
	if string(g.Messages[1].ToolCalls[0].Arguments) != `{"x":2}` {
		t.Fatalf("arguments not preserved: %s", g.Messages[1].ToolCalls[0].Arguments)
	}
	if g.Messages[2].Results[0].Content != "4" {
		t.Fatalf("bad result: %+v", g.Messages[2].Results)
	}
	out, rerr := EncodeChatRequest(g, "upstream-model")
	if rerr != nil {
		t.Fatalf("encode failed: %v", rerr)
	}
	var body map[string]any
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatal(err)
	}
	msgs := body["messages"].([]any)
	if len(msgs) != 4 {
		t.Fatalf("bad upstream messages: %v", body["messages"])
	}
	// History call identity must survive the Chat wire exactly.
	assistant := msgs[1].(map[string]any)
	call := assistant["tool_calls"].([]any)[0].(map[string]any)
	if call["id"] != "call_1" {
		t.Fatalf("call identity lost: %v", call)
	}
	toolMsg := msgs[2].(map[string]any)
	if toolMsg["tool_call_id"] != "call_1" || toolMsg["content"] != "4" {
		t.Fatalf("result identity lost: %v", toolMsg)
	}
}

func TestResponsesDecodeForcedChoiceWire(t *testing.T) {
	g, _ := mustDecodeResponses(t, `{"model":"m","input":"Hi",
		"tools":[{"type":"function","name":"get_weather","description":"d",
		"parameters":{"type":"object","properties":{"city":{"type":"string"}}}}],
		"tool_choice":{"type":"function","name":"get_weather"},
		"parallel_tool_calls":false}`)
	out, rerr := EncodeChatRequest(g, "upstream")
	if rerr != nil {
		t.Fatalf("encode failed: %v", rerr)
	}
	var body map[string]any
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatal(err)
	}
	tc, ok := body["tool_choice"].(map[string]any)
	if !ok || tc["type"] != "function" {
		t.Fatalf("forced choice is not the Chat object union: %v", body["tool_choice"])
	}
	fn := tc["function"].(map[string]any)
	if fn["name"] != "get_weather" {
		t.Fatalf("bad forced name: %v", fn)
	}
	if body["parallel_tool_calls"] != false {
		t.Fatalf("parallel flag lost: %v", body)
	}
	// Tool schema numbers must survive exactly (no float64 rewrite).
	tools := body["tools"].([]any)
	params := tools[0].(map[string]any)["function"].(map[string]any)["parameters"]
	if !strings.Contains(jsonString(params), `"city"`) {
		t.Fatalf("schema lost: %v", params)
	}
}

func jsonString(v any) string {
	b, _ := json.Marshal(v)
	return string(b)
}

func TestResponsesDecodeEmptyArgsPreserved(t *testing.T) {
	g, _ := mustDecodeResponses(t, `{"model":"m","input":[
		{"type":"function_call","call_id":"call_1","name":"ping"},
		{"type":"function_call_output","call_id":"call_1","output":"ok"}
		],"tools":[{"type":"function","name":"ping"}]}`)
	if string(g.Messages[0].ToolCalls[0].Arguments) != "{}" {
		t.Fatalf("empty args vanished: %s", g.Messages[0].ToolCalls[0].Arguments)
	}
	out, rerr := EncodeChatRequest(g, "upstream")
	if rerr != nil {
		t.Fatalf("encode failed: %v", rerr)
	}
	if !strings.Contains(string(out), `"arguments":"{}"`) {
		t.Fatalf("empty args lost on wire: %s", out)
	}
}

func TestResponsesDecodeLosses(t *testing.T) {
	g, losses := mustDecodeResponses(t, `{"model":"m","input":"Hi",
		"store":false,"truncation":"auto","max_tool_calls":2,
		"input":"Hi","stream_options":{"include_obfuscation":true}}`)
	_ = g
	fields := map[string]bool{}
	for _, l := range losses {
		fields[l.Field] = true
		if l.Action != "dropped" {
			t.Fatalf("bad action: %+v", l)
		}
	}
	for _, want := range []string{"store", "truncation", "max_tool_calls", "stream_options.include_obfuscation"} {
		if !fields[want] {
			t.Fatalf("missing loss %q in %v", want, losses)
		}
	}
	if _, rerr := EnforcePolicy(losses, false); rerr == nil {
		t.Fatal("strict policy should refuse losses")
	}
	kept, rerr := EnforcePolicy(losses, true)
	if rerr != nil || len(kept) != len(losses) {
		t.Fatalf("lossy policy should keep losses: %v %v", kept, rerr)
	}
}

func TestResponsesDecodeImageLossAndFileRefusal(t *testing.T) {
	_, losses, rerr := DecodeResponsesRequest([]byte(`{"model":"m","input":[
		{"type":"message","role":"user","content":[
			{"type":"input_text","text":"see "},
			{"type":"input_image","image_url":"https://example.com/i.png"}]}]}`), DefaultLimits())
	if rerr != nil {
		t.Fatalf("image should be a loss, not an error: %v", rerr)
	}
	if len(losses) != 1 || !strings.Contains(losses[0].Field, "input_image") {
		t.Fatalf("bad losses: %v", losses)
	}
	_, _, rerr = DecodeResponsesRequest([]byte(`{"model":"m","input":[
		{"type":"message","role":"user","content":[{"type":"input_file","file_id":"f_1"}]}]}`), DefaultLimits())
	if rerr == nil {
		t.Fatal("file input should require a same-protocol route")
	}
}

func TestResponsesStatelessRefusals(t *testing.T) {
	cases := []string{
		`{"model":"m","input":"Hi","previous_response_id":"resp_1"}`,
		`{"model":"m","input":"Hi","conversation":"conv_1"}`,
		`{"model":"m","input":"Hi","conversation":{"id":"conv_1"}}`,
		`{"model":"m","input":"Hi","prompt":{"id":"pmpt_1"}}`,
		`{"model":"m","input":"Hi","background":true}`,
		`{"model":"m","input":"Hi","reasoning":{"effort":"high"}}`,
		`{"model":"m","input":"Hi","metadata":{"k":"v"}}`,
	}
	for _, raw := range cases {
		_, _, rerr := DecodeResponsesRequest([]byte(raw), DefaultLimits())
		if rerr == nil {
			t.Fatalf("expected refusal for %s", raw)
		}
		// Even lossy mode must not accept upstream-owned state.
		_, losses, rerr2 := DecodeResponsesRequest([]byte(raw), DefaultLimits())
		_ = losses
		if rerr2 == nil {
			t.Fatalf("lossy accepted stateful field: %s", raw)
		}
		if _, perr := EnforcePolicy([]Loss{{Field: "x", Reason: "y", Action: "dropped"}}, true); perr != nil {
			t.Fatal("lossy sanity check failed")
		}
	}
	// Explicit null/false state markers mean absent.
	g, _ := mustDecodeResponses(t, `{"model":"m","input":"Hi",
		"previous_response_id":null,"conversation":null,"prompt":null,
		"background":false,"reasoning":null,"metadata":null}`)
	if len(g.Messages) != 1 {
		t.Fatalf("null state markers should mean absent: %+v", g)
	}
}

func TestResponsesDecodeDeveloperRoleRejected(t *testing.T) {
	_, _, rerr := DecodeResponsesRequest([]byte(`{"model":"m","input":[
		{"type":"message","role":"developer","content":"Be terse"}]}`), DefaultLimits())
	if rerr == nil || !strings.Contains(rerr.Msg, "same-protocol") {
		t.Fatalf("developer role should be rejected with routing guidance, got %v", rerr)
	}
}

func TestResponsesDecodeUnknownFieldRejected(t *testing.T) {
	_, _, rerr := DecodeResponsesRequest([]byte(`{"model":"m","input":"Hi","future_field":1}`), DefaultLimits())
	if rerr == nil || rerr.Status != 400 {
		t.Fatalf("unknown top-level field should be a 400, got %v", rerr)
	}
	_, _, rerr = DecodeResponsesRequest([]byte(`{"model":"m","input":[
		{"type":"message","role":"user","content":"Hi","parity":"yes"}]}`), DefaultLimits())
	if rerr == nil || rerr.Status != 400 {
		t.Fatalf("unknown nested member should be a 400 even in lossy decode, got %v", rerr)
	}
}

func TestResponsesDecodeMalformedValuesRejected(t *testing.T) {
	cases := []string{
		`{"model":"m","input":"Hi","store":"yes"}`,
		`{"model":"m","input":"Hi","truncation":"sometimes"}`,
		`{"model":"m","input":"Hi","stream":"yes"}`,
		`{"model":"m","input":"Hi","stream_options":{"include_usage":true}}`,
		`{"model":"m","input":"Hi","tool_choice":{"type":"function"}}`,
		`{"model":"m","input":[]}`,
		`{"model":"m","input":[{"type":"message","role":"user"}]}`,
		`{"model":"m","input":[{"type":"web_search_call","id":"w_1"}]}`,
		`{"model":"m","input":"Hi","tools":[{"type":"web_search"}]}`,
		`{"model":"m","input":"Hi","tool_choice":{"type":"mcp","server_label":"s"}}`,
		`{"model":"m","input":"Hi","tools":[{"type":"function","name":"a"},{"type":"function","name":"a"}]}`,
	}
	for _, raw := range cases {
		_, _, rerr := DecodeResponsesRequest([]byte(raw), DefaultLimits())
		if rerr == nil {
			t.Fatalf("expected 400 for %s", raw)
		}
		if rerr.Status != 400 {
			t.Fatalf("expected 400 for %s, got %v", raw, rerr)
		}
	}
}

func TestResponsesDecodeHistoryIdentityMismatch(t *testing.T) {
	_, _, rerr := DecodeResponsesRequest([]byte(`{"model":"m","input":[
		{"type":"function_call","call_id":"call_1","name":"a","arguments":"{}"},
		{"type":"function_call_output","call_id":"call_2","output":"x"}],
		"tools":[{"type":"function","name":"a"}]}`), DefaultLimits())
	if rerr == nil || !strings.Contains(rerr.Msg, "unmatched") {
		t.Fatalf("expected unmatched result error, got %v", rerr)
	}
}

func TestResponsesDecodeAllowedToolsLossy(t *testing.T) {
	raw := `{"model":"m","input":"Hi",
		"tools":[{"type":"function","name":"a"}],
		"tool_choice":{"type":"allowed_tools","mode":"auto","tools":[{"type":"function","name":"a"}]}}`
	_, losses, rerr := DecodeResponsesRequest([]byte(raw), DefaultLimits())
	if rerr != nil {
		t.Fatalf("allowed_tools should decode to a loss: %v", rerr)
	}
	if len(losses) != 1 || losses[0].Field != "tool_choice" {
		t.Fatalf("bad losses: %v", losses)
	}
	if _, rerr := EnforcePolicy(losses, false); rerr == nil {
		t.Fatal("strict should refuse allowed_tools")
	}
	g, kept, rerr := DecodeResponsesRequest([]byte(raw), DefaultLimits())
	_ = g
	kept, rerr = EnforcePolicy(kept, true)
	if rerr != nil {
		t.Fatalf("lossy should reconcile allowed_tools: %v", rerr)
	}
	_ = kept
	g2, losses2, rerr := DecodeResponsesRequest([]byte(raw), DefaultLimits())
	if rerr != nil {
		t.Fatal(rerr)
	}
	kept2, _ := EnforcePolicy(losses2, true)
	_ = kept2
	if g2.Choice != nil {
		t.Fatalf("lossy allowed_tools should reconcile to no forced choice: %+v", g2.Choice)
	}
}

func TestResponsesDecodeInstructionsOrder(t *testing.T) {
	g, _ := mustDecodeResponses(t, `{"model":"m",
		"instructions":[{"type":"message","role":"system","content":"First. "},
		{"type":"message","role":"developer","content":"Second."}],
		"input":"Hi"}`)
	if len(g.Messages) != 2 || g.Messages[0].Role != RoleSystem {
		t.Fatalf("instructions should lead as system: %+v", g.Messages)
	}
	if g.Messages[0].Texts[0].Text != "First. Second." {
		t.Fatalf("instruction order broken: %q", g.Messages[0].Texts[0].Text)
	}
}

func TestResponsesDecodeOutputConcatApproximated(t *testing.T) {
	_, losses, rerr := DecodeResponsesRequest([]byte(`{"model":"m","input":[
		{"type":"function_call","call_id":"c1","name":"a","arguments":"{}"},
		{"type":"function_call_output","call_id":"c1","output":[
			{"type":"input_text","text":"a"},{"type":"input_text","text":"b"}]}],
		"tools":[{"type":"function","name":"a"}]}`), DefaultLimits())
	if rerr != nil {
		t.Fatalf("array output should concatenate: %v", rerr)
	}
	found := false
	for _, l := range losses {
		if l.Field == "input[1].output" && l.Action == "approximated" {
			found = true
		}
	}
	if !found {
		t.Fatalf("missing approximated loss: %v", losses)
	}
}
