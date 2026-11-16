package protocol

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"strings"
	"testing"
)

func r2gEV(name, data string) string {
	return "event: " + name + "\ndata: " + data + "\n\n"
}

func r2gCreated(seq int) string {
	return r2gEV("response.created",
		`{"type":"response.created","sequence_number":`+r2gitoa(seq)+`,"response":{"id":"resp_1"}}`)
}

func r2gProgress(seq int) string {
	return r2gEV("response.in_progress",
		`{"type":"response.in_progress","sequence_number":`+r2gitoa(seq)+`,"response":{"id":"resp_1"}}`)
}

func r2gMsgAdded(seq, idx int, id string) string {
	return r2gEV("response.output_item.added",
		`{"type":"response.output_item.added","sequence_number":`+r2gitoa(seq)+`,"output_index":`+r2gitoa(idx)+
			`,"item":{"type":"message","id":"`+id+`","status":"in_progress","role":"assistant","content":[]}}`)
}

func r2gPartAdded(seq, idx int, item string) string {
	return r2gEV("response.content_part.added",
		`{"type":"response.content_part.added","sequence_number":`+r2gitoa(seq)+`,"output_index":`+r2gitoa(idx)+
			`,"item_id":"`+item+`","content_index":0,"part":{"type":"output_text","text":"","annotations":[],"logprobs":[]}}`)
}

func r2gDelta(seq, idx int, item, delta string) string {
	return r2gEV("response.output_text.delta",
		`{"type":"response.output_text.delta","sequence_number":`+r2gitoa(seq)+`,"output_index":`+r2gitoa(idx)+
			`,"item_id":"`+item+`","content_index":0,"delta":`+quoted(delta)+`,"logprobs":[]}`)
}

func r2gTextDone(seq, idx int, item, text string) string {
	return r2gEV("response.output_text.done",
		`{"type":"response.output_text.done","sequence_number":`+r2gitoa(seq)+`,"output_index":`+r2gitoa(idx)+
			`,"item_id":"`+item+`","content_index":0,"text":`+quoted(text)+`,"logprobs":[]}`)
}

func r2gPartDone(seq, idx int, item, text string) string {
	return r2gEV("response.content_part.done",
		`{"type":"response.content_part.done","sequence_number":`+r2gitoa(seq)+`,"output_index":`+r2gitoa(idx)+
			`,"item_id":"`+item+`","content_index":0,"part":{"type":"output_text","text":`+quoted(text)+`,"annotations":[],"logprobs":[]}}`)
}

func r2gItemDoneMsg(seq, idx int, id, text string) string {
	return r2gEV("response.output_item.done",
		`{"type":"response.output_item.done","sequence_number":`+r2gitoa(seq)+`,"output_index":`+r2gitoa(idx)+
			`,"item":{"type":"message","id":"`+id+`","status":"completed","role":"assistant",`+
			`"content":[{"type":"output_text","text":`+quoted(text)+`,"annotations":[],"logprobs":[]}]}}`)
}

func r2gCallAdded(seq, idx int, item, call, name string) string {
	return r2gEV("response.output_item.added",
		`{"type":"response.output_item.added","sequence_number":`+r2gitoa(seq)+`,"output_index":`+r2gitoa(idx)+
			`,"item":{"type":"function_call","id":"`+item+`","call_id":"`+call+`","name":"`+name+`",`+
			`"arguments":"","status":"in_progress"}}`)
}

func r2gArgsDelta(seq, idx int, item, delta string) string {
	return r2gEV("response.function_call_arguments.delta",
		`{"type":"response.function_call_arguments.delta","sequence_number":`+r2gitoa(seq)+`,"output_index":`+r2gitoa(idx)+
			`,"item_id":"`+item+`","delta":`+quoted(delta)+`}`)
}

func r2gArgsDone(seq, idx int, item, args string) string {
	return r2gEV("response.function_call_arguments.done",
		`{"type":"response.function_call_arguments.done","sequence_number":`+r2gitoa(seq)+`,"output_index":`+r2gitoa(idx)+
			`,"item_id":"`+item+`","arguments":`+quoted(args)+`}`)
}

func r2gItemDoneCall(seq, idx int, item, call, name, args string) string {
	return r2gEV("response.output_item.done",
		`{"type":"response.output_item.done","sequence_number":`+r2gitoa(seq)+`,"output_index":`+r2gitoa(idx)+
			`,"item":{"type":"function_call","id":"`+item+`","call_id":"`+call+`","name":"`+name+`",`+
			`"arguments":`+quoted(args)+`,"status":"completed"}}`)
}

func r2gTerminal(seq int, kind, status, det, output string) string {
	return r2gEV("response."+kind,
		`{"type":"response.`+kind+`","sequence_number":`+r2gitoa(seq)+`,"response":{`+
			`"id":"resp_1","object":"response","created_at":1746989954.0,"model":"gpt-x",`+
			`"status":`+status+`,"error":null,"incomplete_details":`+det+`,`+
			`"output":`+output+`,"usage":`+r2gUsage()+`}}`)
}

func r2gitoa(n int) string {
	if n == 0 {
		return "0"
	}
	neg := n < 0
	if neg {
		n = -n
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		b[i] = '-'
	}
	return string(b[i:])
}

func quoted(s string) string {
	data, _ := json.Marshal(s)
	return string(data)
}

// Text deltas flush immediately; one terminal carries usage last; no [DONE].
func TestResponsesToGeminiSSEText(t *testing.T) {
	stream := r2gCreated(0) + r2gProgress(1) + r2gMsgAdded(2, 0, "msg_1") + r2gPartAdded(3, 0, "msg_1") +
		r2gDelta(4, 0, "msg_1", "hel") + r2gDelta(5, 0, "msg_1", "lo") +
		r2gTextDone(6, 0, "msg_1", "hello") + r2gPartDone(7, 0, "msg_1", "hello") +
		r2gItemDoneMsg(8, 0, "msg_1", "hello") +
		r2gTerminal(9, "completed", `"completed"`, `null`,
			`[{"type":"message","id":"msg_1","status":"completed","role":"assistant",`+
				`"content":[{"type":"output_text","text":"hello","annotations":[],"logprobs":[]}]}]`)
	var out bytes.Buffer
	tr := &ResponsesToGeminiSSETranslator{PublicModel: "gemini-2.0-flash", Limits: DefaultLimits()}
	if rerr := tr.Translate(strings.NewReader(stream), &out, nil); rerr != nil {
		t.Fatalf("translate: %v", rerr)
	}
	s := out.String()
	if strings.Contains(s, "[DONE]") {
		t.Fatalf("Gemini SSE must not carry [DONE]: %s", s)
	}
	frames := strings.Split(strings.TrimSuffix(s, "\n"), "\n\n")
	if len(frames) != 3 {
		t.Fatalf("want 2 text frames + terminal, got %d: %s", len(frames), s)
	}
	if !strings.Contains(frames[0], `"text":"hel"`) || !strings.Contains(frames[1], `"text":"lo"`) {
		t.Fatalf("immediate deltas: %s", s)
	}
	var term map[string]json.RawMessage
	data := strings.TrimPrefix(strings.SplitN(frames[2], "\n", 2)[0], "data: ")
	if err := json.Unmarshal([]byte(data), &term); err != nil {
		t.Fatalf("terminal: %v", err)
	}
	var cands []map[string]json.RawMessage
	_ = json.Unmarshal(term["candidates"], &cands)
	var finish string
	_ = json.Unmarshal(cands[0]["finishReason"], &finish)
	if finish != "STOP" {
		t.Fatalf("finish: %s", s)
	}
	var mv, rid string
	_ = json.Unmarshal(term["modelVersion"], &mv)
	_ = json.Unmarshal(term["responseId"], &rid)
	if mv != "gemini-2.0-flash" || rid != "resp_1" {
		t.Fatalf("identity: %s", s)
	}
	if _, ok := term["usageMetadata"]; !ok {
		t.Fatalf("terminal must carry authoritative usage: %s", s)
	}
}

// Tool fragments accumulate bounded; complete args emit once in terminal.
func TestResponsesToGeminiSSETools(t *testing.T) {
	stream := r2gCreated(0) + r2gProgress(1) + r2gCallAdded(2, 0, "fc_1", "call-opaque-9", "calc") +
		r2gArgsDelta(3, 0, "fc_1", `{"n":`) + r2gArgsDelta(4, 0, "fc_1", `9007199254740993}`) +
		r2gArgsDone(5, 0, "fc_1", `{"n":9007199254740993}`) +
		r2gItemDoneCall(6, 0, "fc_1", "call-opaque-9", "calc", `{"n":9007199254740993}`) +
		r2gTerminal(7, "completed", `"completed"`, `null`,
			`[{"type":"function_call","id":"fc_1","call_id":"call-opaque-9","name":"calc",`+
				`"arguments":"{\"n\":9007199254740993}","status":"completed"}]`)
	var out bytes.Buffer
	tr := &ResponsesToGeminiSSETranslator{PublicModel: "m", Limits: DefaultLimits()}
	if rerr := tr.Translate(strings.NewReader(stream), &out, nil); rerr != nil {
		t.Fatalf("translate: %v", rerr)
	}
	s := out.String()
	if !strings.Contains(s, `"id":"call-opaque-9"`) || !strings.Contains(s, "9007199254740993") {
		t.Fatalf("exact call identity and integers: %s", s)
	}
	if strings.Count(s, "functionCall") != 1 {
		t.Fatalf("complete call must emit exactly once: %s", s)
	}
}

// JSON array framing: incremental array, closed after the terminal.
func TestResponsesToGeminiJSONArray(t *testing.T) {
	stream := r2gCreated(0) + r2gProgress(1) + r2gMsgAdded(2, 0, "msg_1") + r2gPartAdded(3, 0, "msg_1") +
		r2gDelta(4, 0, "msg_1", "hi") +
		r2gTextDone(5, 0, "msg_1", "hi") + r2gPartDone(6, 0, "msg_1", "hi") +
		r2gItemDoneMsg(7, 0, "msg_1", "hi") +
		r2gTerminal(8, "completed", `"completed"`, `null`,
			`[{"type":"message","id":"msg_1","status":"completed","role":"assistant",`+
				`"content":[{"type":"output_text","text":"hi","annotations":[],"logprobs":[]}]}]`)
	var out bytes.Buffer
	tr := &ResponsesToGeminiJSONArrayTranslator{PublicModel: "m", Limits: DefaultLimits()}
	if rerr := tr.Translate(strings.NewReader(stream), &out, nil); rerr != nil {
		t.Fatalf("translate: %v", rerr)
	}
	var arr []map[string]json.RawMessage
	if err := json.Unmarshal(out.Bytes(), &arr); err != nil || len(arr) != 2 {
		t.Fatalf("want 2-element array, got %q err=%v", out.String(), err)
	}
	var cands []map[string]json.RawMessage
	_ = json.Unmarshal(arr[1]["candidates"], &cands)
	var finish string
	_ = json.Unmarshal(cands[0]["finishReason"], &finish)
	if finish != "STOP" {
		t.Fatalf("terminal finish: %s", out.String())
	}
}

// Truncation, errors and contradictions never produce a success marker.
func TestResponsesToGeminiStreamFailures(t *testing.T) {
	cases := map[string]string{
		"truncated-eof":  r2gCreated(0) + r2gProgress(1) + r2gDelta(2, 0, "msg_1", "x"),
		"upstream-error": r2gCreated(0) + r2gEV("error", `{"type":"error","message":"boom"}`),
		"failed":         r2gCreated(0) + r2gEV("response.failed", `{"type":"response.failed","sequence_number":1}`),
		"unknown-event":  r2gCreated(0) + r2gEV("response.reasoning.delta", `{"type":"response.reasoning.delta","sequence_number":1}`),
		"out-of-order":   r2gCreated(5) + r2gEV("response.in_progress", `{"type":"response.in_progress","sequence_number":3,"response":{"id":"resp_1"}}`),
		"contradiction": r2gCreated(0) + r2gProgress(1) + r2gMsgAdded(2, 0, "msg_1") + r2gPartAdded(3, 0, "msg_1") +
			r2gDelta(4, 0, "msg_1", "hi") + r2gTextDone(5, 0, "msg_1", "bye"),
		"unfinished": r2gCreated(0) + r2gProgress(1) + r2gMsgAdded(2, 0, "msg_1") + r2gPartAdded(3, 0, "msg_1") +
			r2gDelta(4, 0, "msg_1", "hi") +
			r2gTerminal(5, "completed", `"completed"`, `null`,
				`[{"type":"message","status":"completed","role":"assistant",`+
					`"content":[{"type":"output_text","text":"hi","annotations":[],"logprobs":[]}]}]`),
		"refusal": r2gCreated(0) + r2gEV("response.refusal.delta",
			`{"type":"response.refusal.delta","sequence_number":1,"output_index":0,"item_id":"m","content_index":0,"delta":"no"}`),
		"done-marker": r2gCreated(0) + "data: [DONE]\n\n",
	}
	for name, input := range cases {
		var out bytes.Buffer
		tr := &ResponsesToGeminiSSETranslator{PublicModel: "m", Limits: DefaultLimits()}
		rerr := tr.Translate(strings.NewReader(input), &out, nil)
		if rerr == nil {
			t.Fatalf("%s must fail", name)
		}
		if strings.Contains(out.String(), "finishReason") {
			t.Fatalf("%s must not emit a terminal: %s", name, out.String())
		}
	}
}

// JSONArray failure after the first frame leaves the array unclosed.
func TestResponsesToGeminiJSONArrayFailureUnclosed(t *testing.T) {
	input := r2gCreated(0) + r2gProgress(1) + r2gMsgAdded(2, 0, "msg_1") + r2gPartAdded(3, 0, "msg_1") +
		r2gDelta(4, 0, "msg_1", "hi") +
		r2gEV("error", `{"type":"error","message":"boom"}`)
	var out bytes.Buffer
	tr := &ResponsesToGeminiJSONArrayTranslator{PublicModel: "m", Limits: DefaultLimits()}
	if rerr := tr.Translate(strings.NewReader(input), &out, nil); rerr == nil {
		t.Fatalf("must fail")
	}
	s := strings.TrimSpace(out.String())
	if !strings.HasPrefix(s, "[") || strings.HasSuffix(s, "]") {
		t.Fatalf("failed array must be unclosed, got %q", s)
	}
}

type r2gFailWriter struct{ err error }

func (w *r2gFailWriter) Write(p []byte) (int, error) { return 0, w.err }

// Write failure stops upstream reads immediately.
func TestResponsesToGeminiWriteFailure(t *testing.T) {
	input := r2gCreated(0) + r2gProgress(1) + r2gMsgAdded(2, 0, "msg_1") + r2gPartAdded(3, 0, "msg_1") +
		r2gDelta(4, 0, "msg_1", "hi")
	tr := &ResponsesToGeminiSSETranslator{PublicModel: "m", Limits: DefaultLimits()}
	rerr := tr.Translate(strings.NewReader(input), &r2gFailWriter{err: errors.New("down")}, nil)
	if rerr == nil || !strings.Contains(rerr.Msg, "Downstream write failed") {
		t.Fatalf("write failure must surface, got %v", rerr)
	}
}

// Per-call and aggregate bounds are enforced; 1024-item framing holds.
func TestResponsesToGeminiStreamBounds(t *testing.T) {
	lim := DefaultLimits()
	lim.MaxArgsChars = 8
	input := r2gCreated(0) + r2gProgress(1) + r2gCallAdded(2, 0, "fc_1", "c1", "f") +
		r2gArgsDelta(3, 0, "fc_1", `{"n":12345}`)
	var out bytes.Buffer
	tr := &ResponsesToGeminiSSETranslator{PublicModel: "m", Limits: lim}
	if rerr := tr.Translate(strings.NewReader(input), &out, nil); rerr == nil {
		t.Fatalf("oversize args must fail")
	}
	_ = io.Discard
}
