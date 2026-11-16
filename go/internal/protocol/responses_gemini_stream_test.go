// Gemini -> Responses streaming tests: SSE and JSON-array upstream
// framings into Responses named SSE downstream.
package protocol

import (
	"encoding/json"
	"strconv"
	"strings"
	"testing"
)

type g2rEvent struct {
	name string
	data map[string]any
}

func parseG2REvents(t *testing.T, out string) []g2rEvent {
	t.Helper()
	var events []g2rEvent
	for _, frame := range strings.Split(out, "\n\n") {
		frame = strings.TrimSpace(frame)
		if frame == "" {
			continue
		}
		var name, data string
		for _, line := range strings.Split(frame, "\n") {
			if v, ok := strings.CutPrefix(line, "event: "); ok {
				name = v
			} else if v, ok := strings.CutPrefix(line, "data: "); ok {
				data = v
			}
		}
		if name == "" || data == "" {
			t.Fatalf("malformed downstream frame: %q", frame)
		}
		var payload map[string]any
		if err := json.Unmarshal([]byte(data), &payload); err != nil {
			t.Fatalf("downstream data not JSON: %v", err)
		}
		events = append(events, g2rEvent{name: name, data: payload})
	}
	return events
}

func g2rSSEUpstream(frames ...string) string {
	var sb strings.Builder
	for _, f := range frames {
		sb.WriteString("data: " + f + "\n\n")
	}
	return sb.String()
}

func g2rUsageJSON(prompt, cand int) string {
	total := prompt + cand
	return `{"promptTokenCount":` + strconv.Itoa(prompt) + `,"candidatesTokenCount":` + strconv.Itoa(cand) +
		`,"totalTokenCount":` + strconv.Itoa(total) + `}`
}

func g2rTextChunk(text, finish, usage string) string {
	part := `{"text":` + strconvQuote(text) + `}`
	return g2rPartsChunk([]string{part}, finish, usage)
}

func g2rPartsChunk(parts []string, finish, usage string) string {
	chunk := `{"candidates":[{"content":{"role":"model","parts":[`
	chunk += strings.Join(parts, ",")
	chunk += `]}`
	if finish != "" {
		chunk += `,"finishReason":"` + finish + `"`
	}
	chunk += `}]`
	if usage != "" {
		chunk += `,"usageMetadata":` + usage
	}
	return chunk + `}`
}

func strconvQuote(s string) string {
	q, _ := json.Marshal(s)
	return string(q)
}

func TestGeminiToResponsesSSETextStream(t *testing.T) {
	upstream := g2rSSEUpstream(
		g2rTextChunk("Hello ", "", ""),
		g2rTextChunk("world", "STOP", g2rUsageJSON(10, 5)),
	)
	var out strings.Builder
	tr := &GeminiToResponsesSSETranslator{PublicModel: "m", Limits: DefaultLimits()}
	if rerr := tr.Translate(strings.NewReader(upstream), &out, nil); rerr != nil {
		t.Fatalf("translate: %v", rerr)
	}
	events := parseG2REvents(t, out.String())
	names := make([]string, 0, len(events))
	for i, e := range events {
		names = append(names, e.name)
		if seq, ok := e.data["sequence_number"].(float64); !ok || int(seq) != i {
			t.Fatalf("event %d (%s): sequence_number = %v, want %d", i, e.name, e.data["sequence_number"], i)
		}
	}
	want := []string{"response.created", "response.in_progress",
		"response.output_item.added", "response.content_part.added",
		"response.output_text.delta", "response.output_text.delta",
		"response.output_text.done", "response.content_part.done",
		"response.output_item.done", "response.completed"}
	if strings.Join(names, ",") != strings.Join(want, ",") {
		t.Fatalf("events = %v", names)
	}
	// Stable identities across added/done/terminal.
	msgID := events[2].data["item"].(map[string]any)["id"].(string)
	if events[7].data["item_id"] != msgID || events[8].data["item"].(map[string]any)["id"] != msgID {
		t.Fatalf("item ids unstable")
	}
	terminal := events[len(events)-1].data["response"].(map[string]any)
	if terminal["status"] != "completed" || terminal["model"] != "m" {
		t.Fatalf("terminal = %v", terminal)
	}
	output := terminal["output"].([]any)
	text := output[0].(map[string]any)["content"].([]any)[0].(map[string]any)["text"]
	if text != "Hello world" {
		t.Fatalf("terminal text = %q", text)
	}
	usage := terminal["usage"].(map[string]any)
	if usage["input_tokens"] != float64(10) || usage["output_tokens"] != float64(5) ||
		usage["total_tokens"] != float64(15) {
		t.Fatalf("usage = %v", usage)
	}
	for _, e := range events[:len(events)-1] {
		if e.name == "response.failed" {
			t.Fatalf("no failed event allowed on success")
		}
	}
}

func TestGeminiToResponsesSSEToolStream(t *testing.T) {
	upstream := g2rSSEUpstream(
		g2rPartsChunk([]string{`{"functionCall":{"name":"lookup","args":{"n":9007199254740993},"id":"call-9"}}`}, "", ""),
		g2rPartsChunk([]string{`{"functionCall":{"name":"other","args":{}}}`}, "STOP", g2rUsageJSON(4, 6)),
	)
	var out strings.Builder
	tr := &GeminiToResponsesSSETranslator{PublicModel: "m", Limits: DefaultLimits()}
	if rerr := tr.Translate(strings.NewReader(upstream), &out, nil); rerr != nil {
		t.Fatalf("translate: %v", rerr)
	}
	events := parseG2REvents(t, out.String())
	var added []g2rEvent
	indices := map[float64]bool{}
	for i, e := range events {
		if e.name == "response.output_item.added" {
			added = append(added, e)
		}
		if seq := e.data["sequence_number"].(float64); int(seq) != i {
			t.Fatalf("event %d: sequence_number = %v", i, seq)
		}
	}
	if len(added) != 2 {
		t.Fatalf("added events = %d", len(added))
	}
	// Explicit monotonic output_index across added items.
	first := added[0].data["output_index"].(float64)
	second := added[1].data["output_index"].(float64)
	if second != first+1 {
		t.Fatalf("output_index not monotonic: %v then %v", first, second)
	}
	indices[first] = true
	indices[second] = true
	// Stable call_id across added/delta/done/terminal.
	callID := added[0].data["item"].(map[string]any)["call_id"].(string)
	if callID != "call-9" {
		t.Fatalf("call_id = %q", callID)
	}
	terminal := events[len(events)-1]
	if terminal.name != "response.completed" {
		t.Fatalf("terminal = %s", terminal.name)
	}
	resp := terminal.data["response"].(map[string]any)
	output := resp["output"].([]any)
	if len(output) != 2 {
		t.Fatalf("terminal output = %v", resp["output"])
	}
	call := output[0].(map[string]any)
	if call["call_id"] != "call-9" || !strings.Contains(call["arguments"].(string), "9007199254740993") {
		t.Fatalf("terminal call = %v", call)
	}
	minted := output[1].(map[string]any)["call_id"].(string)
	if minted == "call-9" || minted == "" {
		t.Fatalf("minted call_id collides: %q", minted)
	}
}

func TestGeminiToResponsesSSEFailures(t *testing.T) {
	// Invalid first chunk emits no bytes (pre-commit).
	var out strings.Builder
	tr := &GeminiToResponsesSSETranslator{PublicModel: "m", Limits: DefaultLimits()}
	rerr := tr.Translate(strings.NewReader(g2rSSEUpstream(`{"bogus":true}`)), &out, nil)
	if rerr == nil || rerr.Status != 502 {
		t.Fatalf("expected 502, got %v", rerr)
	}
	if out.Len() != 0 {
		t.Fatalf("pre-commit failure must emit no bytes, got %q", out.String())
	}
	// Upstream [DONE] before finish is truncation, never a terminal.
	out.Reset()
	rerr = tr.Translate(strings.NewReader(g2rSSEUpstream(
		g2rTextChunk("hi", "", ""), `[DONE]`)), &out, nil)
	if rerr == nil || rerr.Status != 502 {
		t.Fatalf("expected 502 for early DONE, got %v", rerr)
	}
	events := parseG2REvents(t, out.String())
	failed := 0
	for _, e := range events {
		if e.name == "response.failed" {
			failed++
		}
		if e.name == "response.completed" || e.name == "response.incomplete" {
			t.Fatalf("no success marker allowed after truncation")
		}
	}
	if failed != 1 {
		t.Fatalf("post-commit failure must emit exactly one response.failed, got %d", failed)
	}
	// Terminal chunk without authoritative usage fails.
	out.Reset()
	rerr = tr.Translate(strings.NewReader(g2rSSEUpstream(
		g2rTextChunk("hi", "STOP", ""))), &out, nil)
	if rerr == nil || rerr.Status != 502 {
		t.Fatalf("expected 502 for missing terminal usage, got %v", rerr)
	}
	// EOF before finish is truncation.
	out.Reset()
	rerr = tr.Translate(strings.NewReader(g2rSSEUpstream(
		g2rTextChunk("hi", "", ""))), &out, nil)
	if rerr == nil || rerr.Status != 502 {
		t.Fatalf("expected 502 for truncation, got %v", rerr)
	}
	// Thought parts fail closed mid-stream.
	out.Reset()
	rerr = tr.Translate(strings.NewReader(g2rSSEUpstream(
		g2rPartsChunk([]string{`{"thought":true}`}, "STOP", g2rUsageJSON(1, 1)))), &out, nil)
	if rerr == nil || rerr.Status != 502 {
		t.Fatalf("expected 502 for thought part, got %v", rerr)
	}
	if out.Len() != 0 {
		t.Fatalf("thought failure precedes commitment: no bytes allowed, got %q", out.String())
	}
}

func TestGeminiToResponsesArrayStreams(t *testing.T) {
	// Valid array closes with ] and succeeds without EOF.
	upstream := "[" + g2rTextChunk("Hello ", "", "") + "," +
		g2rTextChunk("world", "STOP", g2rUsageJSON(10, 5)) + "]"
	var out strings.Builder
	tr := &GeminiToResponsesJSONArrayTranslator{PublicModel: "m", Limits: DefaultLimits()}
	if rerr := tr.Translate(strings.NewReader(upstream), &out, nil); rerr != nil {
		t.Fatalf("translate: %v", rerr)
	}
	events := parseG2REvents(t, out.String())
	if events[len(events)-1].name != "response.completed" {
		t.Fatalf("terminal = %s", events[len(events)-1].name)
	}
	resp := events[len(events)-1].data["response"].(map[string]any)
	text := resp["output"].([]any)[0].(map[string]any)["content"].([]any)[0].(map[string]any)["text"]
	if text != "Hello world" {
		t.Fatalf("terminal text = %q", text)
	}
	// Bytes after the valid terminal belong to the next generation: trailing
	// garbage is left unprocessed and still succeeds.
	out.Reset()
	if rerr := tr.Translate(strings.NewReader(upstream+`{"evil":true}`), &out, nil); rerr != nil {
		t.Fatalf("trailing bytes must not fail the terminal: %v", rerr)
	}
	// Trailing comma is invalid JSON, never a terminal.
	out.Reset()
	if rerr := tr.Translate(strings.NewReader("["+g2rTextChunk("x", "STOP", g2rUsageJSON(1, 1))+`,]`), &out, nil); rerr == nil {
		t.Fatalf("trailing comma must fail")
	} else if rerr.Status != 502 {
		t.Fatalf("trailing comma: status = %d", rerr.Status)
	}
	// EOF before ] is truncation.
	out.Reset()
	if rerr := tr.Translate(strings.NewReader("["+g2rTextChunk("x", "STOP", g2rUsageJSON(1, 1))), &out, nil); rerr == nil {
		t.Fatalf("EOF before ] must fail")
	}
	// A late element after the finish element never succeeds.
	out.Reset()
	late := "[" + g2rTextChunk("x", "STOP", g2rUsageJSON(1, 1)) + "," +
		g2rTextChunk("late", "", "") + "]"
	if rerr := tr.Translate(strings.NewReader(late), &out, nil); rerr == nil {
		t.Fatalf("late element must fail")
	} else if rerr.Status != 502 {
		t.Fatalf("late element: status = %d", rerr.Status)
	}
	events = parseG2REvents(t, out.String())
	for _, e := range events {
		if e.name == "response.completed" || e.name == "response.incomplete" {
			t.Fatalf("late element must never produce a success marker")
		}
	}
}

func TestGeminiToResponsesStreamBlockedPrompt(t *testing.T) {
	blocked := `{"promptFeedback":{"blockReason":"SAFETY"},"usageMetadata":` + g2rUsageJSON(4, 0) + `}`
	var out strings.Builder
	tr := &GeminiToResponsesSSETranslator{PublicModel: "m", Limits: DefaultLimits()}
	if rerr := tr.Translate(strings.NewReader(g2rSSEUpstream(blocked)), &out, nil); rerr != nil {
		t.Fatalf("translate: %v", rerr)
	}
	events := parseG2REvents(t, out.String())
	last := events[len(events)-1]
	if last.name != "response.incomplete" {
		t.Fatalf("terminal = %s", last.name)
	}
	resp := last.data["response"].(map[string]any)
	if resp["incomplete_details"].(map[string]any)["reason"] != "content_filter" {
		t.Fatalf("details = %v", resp["incomplete_details"])
	}
}

func TestGeminiToResponsesStreamBounds(t *testing.T) {
	lim := DefaultLimits()
	lim.MaxArgsChars = 16
	big := `{"functionCall":{"name":"f","args":{"k":"0123456789abcdef"}}}`
	var out strings.Builder
	tr := &GeminiToResponsesSSETranslator{PublicModel: "m", Limits: lim}
	rerr := tr.Translate(strings.NewReader(g2rSSEUpstream(
		g2rPartsChunk([]string{big}, "STOP", g2rUsageJSON(1, 1)))), &out, nil)
	if rerr == nil || rerr.Status != 502 {
		t.Fatalf("oversize args must fail, got %v", rerr)
	}
}
