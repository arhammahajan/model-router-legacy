package server

import (
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
)

// Responses ingress -> Chat upstream: JSON text translates into the Responses
// envelope with the public model and restored usage.
func TestResponsesToChatJSONText(t *testing.T) {
	h := newResponsesBridgeHarness(t, responsesBridgeCfg(t))
	h.handler = func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-up","object":"chat.completion","created":1,"model":"gpt-4o-mini","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}`))
	}
	status, _, data := postResponsesBridge(t, h.router.URL+"/v1/responses",
		`{"model":"bridge-resp","input":"Hi","instructions":"Be brief.","max_output_tokens":16,"temperature":0.5}`, nil)
	if status != 200 {
		t.Fatalf("status=%d body=%s", status, data)
	}
	var v map[string]any
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatal(err)
	}
	if v["status"] != "completed" {
		t.Fatalf("status=%v body=%s", v["status"], data)
	}
	up := h.upstreamBody(t)
	if up["model"] != "gpt-4o-mini" {
		t.Fatalf("upstream model=%v", up["model"])
	}
	msgs, _ := up["messages"].([]any)
	if len(msgs) < 2 {
		t.Fatalf("upstream messages=%v", up["messages"])
	}
}

// Responses ingress -> Chat upstream: stateful references are refused before
// any upstream I/O.
//
// EXPECTED: the reviewed contract (shared with the Python baseline) reports
// code unsupported_responses_state. The Responses request codec currently
// reports invalid_generation_parameter. KNOWN PENDING codec dependency: fails
// until the protocol correction lands; do not weaken the expectation.
func TestResponsesToChatStateRefusal(t *testing.T) {
	h := newResponsesBridgeHarness(t, responsesBridgeCfg(t))
	status, _, data := postResponsesBridge(t, h.router.URL+"/v1/responses",
		`{"model":"bridge-resp","input":"Hi","previous_response_id":"resp_prev"}`, nil)
	if status != 400 {
		t.Fatalf("status=%d body=%s", status, data)
	}
	if !strings.Contains(string(data), "unsupported_responses_state") {
		t.Fatalf("body lacks unsupported_responses_state: %s", data)
	}
	h.mu.Lock()
	calls := h.calls
	h.mu.Unlock()
	if calls != 0 {
		t.Fatalf("upstream calls=%d, want 0 (pre-I/O refusal)", calls)
	}
}

// Responses ingress -> Chat upstream: strict mode refuses a diagnosed loss
// before any upstream I/O.
func TestResponsesToChatStrictLoss(t *testing.T) {
	h := newResponsesBridgeHarness(t, responsesBridgeCfg(t))
	status, _, data := postResponsesBridge(t, h.router.URL+"/v1/responses",
		`{"model":"bridge-resp","input":"Hi","store":true}`, nil)
	if status != 400 {
		t.Fatalf("status=%d body=%s", status, data)
	}
	if !strings.Contains(string(data), "translation_loss") {
		t.Fatalf("body lacks translation_loss: %s", data)
	}
	h.mu.Lock()
	calls := h.calls
	h.mu.Unlock()
	if calls != 0 {
		t.Fatalf("upstream calls=%d, want 0 (pre-I/O refusal)", calls)
	}
}

// Responses ingress -> Chat upstream: lossy mode reconciles the diagnosed
// loss with a loss header instead of refusing.
func TestResponsesToChatLossyStore(t *testing.T) {
	h := newResponsesBridgeHarness(t, responsesBridgeCfg(t))
	h.handler = func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-up","object":"chat.completion","created":1,"model":"gpt-4o-mini","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}`))
	}
	status, headers, _ := postResponsesBridge(t, h.router.URL+"/v1/responses",
		`{"model":"bridge-resp-lossy","input":"Hi","store":true}`, nil)
	if status != 200 {
		t.Fatalf("status=%d, want 200", status)
	}
	if headers.Get("X-Model-Router-Loss") == "" {
		t.Fatalf("lossy must carry loss header")
	}
}

// Responses ingress -> Chat upstream: client credentials never become
// upstream credentials.
func TestResponsesToChatCredentialIsolation(t *testing.T) {
	h := newResponsesBridgeHarness(t, responsesBridgeCfg(t))
	h.handler = func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-up","object":"chat.completion","created":1,"model":"gpt-4o-mini","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}`))
	}
	status, _, _ := postResponsesBridge(t, h.router.URL+"/v1/responses",
		`{"model":"bridge-resp","input":"Hi"}`,
		map[string]string{"X-Api-Key": "client-key", "Authorization": "Bearer upstream-secret"})
	if status != 200 {
		t.Fatalf("status=%d", status)
	}
	h.mu.Lock()
	hdr := h.lastHdr
	h.mu.Unlock()
	if got := hdr.Get("Authorization"); got != "Bearer upstream-secret" {
		t.Fatalf("upstream Authorization=%q", got)
	}
	if got := hdr.Get("X-Api-Key"); got != "" {
		t.Fatalf("client X-Api-Key leaked upstream: %q", got)
	}
}

// Responses ingress -> Chat upstream: SSE text carries lifecycle events with
// sequence numbers and ends with response.completed.
func TestResponsesToChatSSEText(t *testing.T) {
	h := newResponsesBridgeHarness(t, responsesBridgeCfg(t))
	h.handler = func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		frames := []string{
			"data: {\"id\": \"chatcmpl-up\", \"object\": \"chat.completion.chunk\", \"created\": 1, \"model\": \"gpt-4o-mini\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\"}, \"finish_reason\": null}]}\n\n",
			"data: {\"id\": \"chatcmpl-up\", \"object\": \"chat.completion.chunk\", \"created\": 1, \"model\": \"gpt-4o-mini\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"hel\"}, \"finish_reason\": null}]}\n\n",
			"data: {\"id\": \"chatcmpl-up\", \"object\": \"chat.completion.chunk\", \"created\": 1, \"model\": \"gpt-4o-mini\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"lo\"}, \"finish_reason\": null}]}\n\n",
			"data: {\"id\": \"chatcmpl-up\", \"object\": \"chat.completion.chunk\", \"created\": 1, \"model\": \"gpt-4o-mini\", \"choices\": [{\"index\": 0, \"delta\": {}, \"finish_reason\": \"stop\"}]}\n\n",
			"data: {\"id\": \"chatcmpl-up\", \"object\": \"chat.completion.chunk\", \"created\": 1, \"model\": \"gpt-4o-mini\", \"choices\": [], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10}}\n\n",
			"data: [DONE]\n\n",
		}
		for _, f := range frames {
			_, _ = io.WriteString(w, f)
		}
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
	}
	status, _, data := postResponsesBridge(t, h.router.URL+"/v1/responses",
		`{"model":"bridge-resp","input":"Hi","stream":true}`, nil)
	if status != 200 {
		t.Fatalf("status=%d body=%s", status, data)
	}
	text := string(data)
	if !strings.Contains(text, "event: response.completed") {
		t.Fatalf("missing terminal response.completed: %s", text)
	}
	if !strings.Contains(text, `"sequence_number":9`) {
		t.Fatalf("missing terminal sequence_number: %s", text)
	}
	if strings.Contains(text, "[DONE]") {
		t.Fatalf("Responses stream must not contain [DONE]: %s", text)
	}
	if !strings.Contains(text, `"delta":"hel"`) || !strings.Contains(text, `"text":"hello"`) {
		t.Fatalf("missing delta/terminal text: %s", text)
	}
}

// Responses ingress -> Chat upstream: pre-commit invalid stream is an
// ordinary 502, never an empty 200.
func TestResponsesToChatEarlyInvalidStream(t *testing.T) {
	h := newResponsesBridgeHarness(t, responsesBridgeCfg(t))
	h.handler = func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"mystery\":1}\n\n")
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
	}
	status, _, data := postResponsesBridge(t, h.router.URL+"/v1/responses",
		`{"model":"bridge-resp","input":"Hi","stream":true}`, nil)
	if status != 502 {
		t.Fatalf("status=%d body=%s, want 502", status, data)
	}
	if strings.Contains(string(data), "response.completed") {
		t.Fatalf("pre-commit failure must not emit completed: %s", data)
	}
}

// Responses ingress -> Chat upstream: post-commit truncation keeps 200,
// emits one response.failed with the committed response ID, and never
// fabricates response.completed.
func TestResponsesToChatMidstreamTruncation(t *testing.T) {
	h := newResponsesBridgeHarness(t, responsesBridgeCfg(t))
	h.handler = func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		frames := []string{
			"data: {\"id\": \"chatcmpl-up\", \"object\": \"chat.completion.chunk\", \"created\": 1, \"model\": \"gpt-4o-mini\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\"}, \"finish_reason\": null}]}\n\n",
			"data: {\"id\": \"chatcmpl-up\", \"object\": \"chat.completion.chunk\", \"created\": 1, \"model\": \"gpt-4o-mini\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"par\"}, \"finish_reason\": null}]}\n\n",
		}
		for _, f := range frames {
			_, _ = io.WriteString(w, f)
		}
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		// Truncate: close without finish, usage or [DONE].
	}
	status, _, data := postResponsesBridge(t, h.router.URL+"/v1/responses",
		`{"model":"bridge-resp","input":"Hi","stream":true}`, nil)
	if status != 200 {
		t.Fatalf("status=%d body=%s, want 200 (headers committed)", status, data)
	}
	text := string(data)
	if !strings.Contains(text, `"delta":"par"`) {
		t.Fatalf("committed delta missing before EOF: %s", text)
	}
	if !strings.Contains(text, "event: response.failed") {
		t.Fatalf("post-commit failure must emit response.failed: %s", text)
	}
	if strings.Contains(text, "event: response.completed") {
		t.Fatalf("truncated stream must not fabricate completed: %s", text)
	}
	if strings.Contains(text, "[DONE]") {
		t.Fatalf("Responses stream must not contain [DONE]: %s", text)
	}
	if got := strings.Count(text, "event: response.failed"); got != 1 {
		t.Fatalf("response.failed emitted %d times, want exactly 1: %s", got, text)
	}
	// The fallback failure reuses the committed response ID and the next
	// sequence number (2 events committed: created=0, in_progress=1).
	var failedID string
	var failedSeq = -1
	for _, block := range strings.Split(text, "\n\n") {
		if !strings.Contains(block, "event: response.failed") {
			continue
		}
		for _, line := range strings.Split(block, "\n") {
			if rest, ok := strings.CutPrefix(line, "data: "); ok {
				var payload struct {
					Response struct {
						ID string `json:"id"`
					} `json:"response"`
					SequenceNumber int `json:"sequence_number"`
				}
				if err := json.Unmarshal([]byte(rest), &payload); err != nil {
					t.Fatalf("response.failed data not JSON: %v", err)
				}
				failedID = payload.Response.ID
				failedSeq = payload.SequenceNumber
			}
		}
	}
	if !strings.HasPrefix(failedID, "resp_") || failedID == "" {
		t.Fatalf("response.failed id=%q, want the committed resp_ ID", failedID)
	}
	var createdID string
	for _, block := range strings.Split(text, "\n\n") {
		if !strings.Contains(block, "event: response.created") {
			continue
		}
		for _, line := range strings.Split(block, "\n") {
			if rest, ok := strings.CutPrefix(line, "data: "); ok {
				var payload struct {
					Response struct {
						ID string `json:"id"`
					} `json:"response"`
				}
				if err := json.Unmarshal([]byte(rest), &payload); err != nil {
					t.Fatalf("response.created data not JSON: %v", err)
				}
				createdID = payload.Response.ID
			}
		}
	}
	if failedID != createdID {
		t.Fatalf("response.failed id=%q != created id=%q", failedID, createdID)
	}
	if failedSeq != 5 {
		t.Fatalf("response.failed sequence_number=%d, want 5 (created,in_progress,added,part-added,delta precede)", failedSeq)
	}
}
