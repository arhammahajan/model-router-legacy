package protocol

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

func runR2CStream(t *testing.T, upstream string, includeUsage bool, lim Limits) (string, *RouterError) {
	t.Helper()
	var sb strings.Builder
	tr := &ResponsesToChatSSETranslator{PublicModel: "public", IncludeUsage: includeUsage, Limits: lim}
	rerr := tr.Translate(strings.NewReader(upstream), &sb, nil)
	return sb.String(), rerr
}

func r2cCreated() string {
	return "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"status\":\"in_progress\"}}\n\n"
}

func r2cItemAddedMsg() string {
	return "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"in_progress\"}}\n\n"
}

func r2cPartAdded() string {
	return "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"output_index\":0,\"content_index\":0,\"item_id\":\"msg_1\",\"part\":{\"type\":\"output_text\"}}\n\n"
}

func r2cTextDelta(s string) string {
	return "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"content_index\":0,\"item_id\":\"msg_1\",\"delta\":" + quoteForR2C(s) + "}\n\n"
}

func quoteForR2C(s string) string {
	q, _ := json.Marshal(s)
	return string(q)
}

func r2cFuncAdded() string {
	return "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":\"call_abc\",\"name\":\"get_time\",\"arguments\":\"\"}}\n\n"
}

func r2cArgsDelta(s string) string {
	return "event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":1,\"item_id\":\"fc_1\",\"delta\":" + quoteForR2C(s) + "}\n\n"
}

func r2cArgsDone(s string) string {
	return "event: response.function_call_arguments.done\ndata: {\"type\":\"response.function_call_arguments.done\",\"output_index\":1,\"item_id\":\"fc_1\",\"arguments\":" + quoteForR2C(s) + "}\n\n"
}

func r2cTerminalCompleted(text, args string) string {
	return "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\"," +
		"\"output\":[{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":" + quoteForR2C(text) + ",\"annotations\":[]}]}," +
		"{\"id\":\"fc_1\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\"call_abc\",\"name\":\"get_time\",\"arguments\":" + quoteForR2C(args) + "}]," +
		"\"usage\":{\"input_tokens\":100,\"input_tokens_details\":{\"cached_tokens\":10},\"output_tokens\":12,\"total_tokens\":112}}}\n\n"
}

func TestR2CStreamTextAndTool(t *testing.T) {
	upstream := r2cCreated() + r2cItemAddedMsg() + r2cPartAdded() +
		r2cTextDelta("Hello") + r2cFuncAdded() + r2cArgsDelta(`{"tz":"`) + r2cArgsDelta(`UTC"}`) +
		r2cArgsDone(`{"tz":"UTC"}`) + r2cTerminalCompleted("Hello", `{"tz":"UTC"}`)
	out, rerr := runR2CStream(t, upstream, true, DefaultLimits())
	if rerr != nil {
		t.Fatalf("stream failed: %v", rerr)
	}
	if !strings.Contains(out, `"content":"Hello"`) {
		t.Fatalf("missing text delta: %s", out)
	}
	if !strings.Contains(out, `"id":"call_abc"`) || !strings.Contains(out, `"name":"get_time"`) {
		t.Fatalf("tool identity must be call_id: %s", out)
	}
	if !strings.Contains(out, `"finish_reason":"tool_calls"`) {
		t.Fatalf("missing finish: %s", out)
	}
	if !strings.Contains(out, `"prompt_tokens":100`) || !strings.Contains(out, `"cached_tokens":10`) {
		t.Fatalf("usage/cache wrong: %s", out)
	}
	if !strings.HasSuffix(out, "data: [DONE]\n\n") {
		t.Fatalf("missing terminator: %s", out)
	}
	// Terminal repeats whole output: it must validate, not duplicate content.
	if strings.Count(out, "Hello") != 1 {
		t.Fatalf("terminal must not duplicate content: %s", out)
	}
}

func TestR2CStreamFailures(t *testing.T) {
	// Unknown semantic event fails.
	if _, rerr := runR2CStream(t, r2cCreated()+r2cItemAddedMsg()+
		"event: response.reasoning.delta\ndata: {\"type\":\"response.reasoning.delta\"}\n\n", true, DefaultLimits()); rerr == nil {
		t.Fatalf("reasoning event must fail")
	}
	// Contradictory terminal fails, no success marker.
	upstream := r2cCreated() + r2cItemAddedMsg() + r2cPartAdded() + r2cTextDelta("Hello") +
		r2cFuncAdded() + r2cArgsDelta(`{}`) + r2cArgsDone(`{}`) +
		r2cTerminalCompleted("DIFFERENT", `{}`)
	out, rerr := runR2CStream(t, upstream, true, DefaultLimits())
	if rerr == nil || rerr.Status != 502 {
		t.Fatalf("contradictory terminal must fail, got %v", rerr)
	}
	if strings.Contains(out, "[DONE]") {
		t.Fatalf("failure must not emit success: %s", out)
	}
	// Truncated stream fails.
	if _, rerr := runR2CStream(t, r2cCreated()+r2cItemAddedMsg(), true, DefaultLimits()); rerr == nil {
		t.Fatalf("truncated stream must fail")
	}
	// Duplicate output index fails.
	if _, rerr := runR2CStream(t, r2cCreated()+r2cItemAddedMsg()+r2cItemAddedMsg(), true, DefaultLimits()); rerr == nil {
		t.Fatalf("duplicate output index must fail")
	}
	// Bounds: overlong frame.
	lim := DefaultLimits()
	lim.MaxFrameBytes = 64
	big := r2cCreated() + "event: response.output_text.delta\ndata: " + strings.Repeat("x", 100) + "\n\n"
	if _, rerr := runR2CStream(t, big, true, lim); rerr == nil {
		t.Fatalf("overlong frame must fail")
	}
	// Empty-arg tool still emits identity.
	upstream = r2cCreated() + r2cFuncAdded() +
		"event: response.function_call_arguments.done\ndata: {\"type\":\"response.function_call_arguments.done\",\"output_index\":1,\"item_id\":\"fc_1\",\"arguments\":\"\"}\n\n" +
		"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\"," +
		"\"output\":[{\"id\":\"fc_1\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\"call_abc\",\"name\":\"get_time\",\"arguments\":\"\"}]," +
		"\"usage\":{\"input_tokens\":5,\"output_tokens\":2,\"total_tokens\":7}}}\n\n"
	out, rerr = runR2CStream(t, upstream, false, DefaultLimits())
	if rerr != nil {
		t.Fatalf("empty-arg tool must succeed: %v", rerr)
	}
	if !strings.Contains(out, `"id":"call_abc"`) {
		t.Fatalf("empty tool identity missing: %s", out)
	}
	if strings.Contains(out, "prompt_tokens") {
		t.Fatalf("usage must be omitted when include_usage=false: %s", out)
	}
}

func TestR2CStreamWriteFailureStops(t *testing.T) {
	upstream := r2cCreated() + r2cItemAddedMsg() + r2cPartAdded() + r2cTextDelta("Hello")
	tr := &ResponsesToChatSSETranslator{PublicModel: "public", Limits: DefaultLimits()}
	w := &r2cFailWriter{failAfter: 1}
	rerr := tr.Translate(strings.NewReader(upstream), w, nil)
	if rerr == nil || !errors.Is(rerr, errR2CFail) && rerr.Msg != "Downstream write failed" {
		t.Fatalf("write failure must stop reads: %v", rerr)
	}
}

type r2cFailWriter struct {
	n         int
	failAfter int
}

var errR2CFail = errors.New("r2c downstream fail")

func (w *r2cFailWriter) Write(p []byte) (int, error) {
	w.n++
	if w.n > w.failAfter {
		return 0, errR2CFail
	}
	return len(p), nil
}
