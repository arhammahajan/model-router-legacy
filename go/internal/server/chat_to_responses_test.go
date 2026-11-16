package server

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/model-router/model-router-go/internal/config"
)

// responsesBridgeCfg builds a router with Chat ingress models routed to a
// Responses upstream (strict + lossy) and Responses ingress models routed to
// a Chat upstream (strict + lossy), plus native controls.
func responsesBridgeCfg(t *testing.T) *config.Config {
	t.Helper()
	dir := t.TempDir()
	p := filepath.Join(dir, "router.toml")
	body := `
[server]
auth_mode = "none"
allow_dynamic_routes = false
max_generations = 8

[retry]
max_attempts = 1

[providers.respup]
dialect = "openai-responses"
base_url = "http://127.0.0.1:9"
api_key = "resp-secret"

[providers.lossyresp]
dialect = "openai-responses"
base_url = "http://127.0.0.1:9"
api_key = "resp-secret"
compatibility = "lossy"

[providers.chatup]
dialect = "openai-chat"
base_url = "http://127.0.0.1:9"
api_key = "upstream-secret"

[providers.lossychat]
dialect = "openai-chat"
base_url = "http://127.0.0.1:9"
api_key = "upstream-secret"
compatibility = "lossy"

[[models]]
name = "bridge-chat"
provider = "respup"
model = "gpt-4.1"

[[models]]
name = "bridge-chat-lossy"
provider = "lossyresp"
model = "gpt-4.1"

[[models]]
name = "bridge-resp"
provider = "chatup"
model = "gpt-4o-mini"

[[models]]
name = "bridge-resp-lossy"
provider = "lossychat"
model = "gpt-4o-mini"
`
	if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg, err := config.Load(p)
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

type responsesBridgeHarness struct {
	upstream *httptest.Server
	router   *httptest.Server
	mu       sync.Mutex
	lastPath string
	lastBody []byte
	lastHdr  http.Header
	calls    int
	handler  func(w http.ResponseWriter, r *http.Request)
}

func newResponsesBridgeHarness(t *testing.T, cfg *config.Config) *responsesBridgeHarness {
	t.Helper()
	h := &responsesBridgeHarness{}
	h.handler = func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"resp_up","object":"response","created_at":1,"status":"completed","model":"gpt-4.1","output":[{"id":"msg_up","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"hello","annotations":[]}]}],"usage":{"input_tokens":7,"output_tokens":3,"total_tokens":10}}`))
	}
	h.upstream = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		h.mu.Lock()
		h.lastPath = r.URL.Path
		h.lastBody = body
		h.lastHdr = r.Header.Clone()
		h.calls++
		fn := h.handler
		h.mu.Unlock()
		fn(w, r)
	}))
	t.Cleanup(h.upstream.Close)
	for _, prov := range cfg.Providers {
		prov.BaseURL = h.upstream.URL
	}
	srv := New(cfg)
	h.router = httptest.NewServer(srv.Handler())
	t.Cleanup(h.router.Close)
	return h
}

func postResponsesBridge(t *testing.T, url, body string, headers map[string]string) (int, http.Header, []byte) {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, url, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, resp.Header, data
}

func (h *responsesBridgeHarness) upstreamBody(t *testing.T) map[string]any {
	t.Helper()
	h.mu.Lock()
	defer h.mu.Unlock()
	var v map[string]any
	if err := json.Unmarshal(h.lastBody, &v); err != nil {
		t.Fatalf("upstream body not JSON: %v", err)
	}
	return v
}

// Chat ingress -> Responses upstream: JSON text translates and restores the
// public model downstream while sending the upstream ID upstream.
func TestChatToResponsesJSONText(t *testing.T) {
	h := newResponsesBridgeHarness(t, responsesBridgeCfg(t))
	status, _, data := postResponsesBridge(t, h.router.URL+"/v1/chat/completions",
		`{"model":"bridge-chat","messages":[{"role":"user","content":"Hi"}],"max_tokens":16,"temperature":0.5}`, nil)
	if status != 200 {
		t.Fatalf("status=%d body=%s", status, data)
	}
	var v map[string]any
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatal(err)
	}
	choices, _ := v["choices"].([]any)
	if len(choices) != 1 {
		t.Fatalf("choices=%v", v["choices"])
	}
	msg, _ := choices[0].(map[string]any)["message"].(map[string]any)
	if msg["content"] != "hello" {
		t.Fatalf("content=%v", msg["content"])
	}
	up := h.upstreamBody(t)
	if up["model"] != "gpt-4.1" {
		t.Fatalf("upstream model=%v", up["model"])
	}
	if up["store"] != false {
		t.Fatalf("upstream store=%v, want explicit false", up["store"])
	}
	if up["max_output_tokens"] != float64(16) {
		t.Fatalf("upstream max_output_tokens=%v", up["max_output_tokens"])
	}
}

// Chat ingress -> Responses upstream: strict mode refuses a diagnosed loss
// before any upstream I/O.
func TestChatToResponsesStrictLoss(t *testing.T) {
	h := newResponsesBridgeHarness(t, responsesBridgeCfg(t))
	status, _, data := postResponsesBridge(t, h.router.URL+"/v1/chat/completions",
		`{"model":"bridge-chat","messages":[{"role":"user","content":"Hi"}],"seed":7}`, nil)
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

// Chat ingress -> Responses upstream: lossy mode drops the diagnosed loss
// with a loss header instead of refusing.
func TestChatToResponsesLossyDrop(t *testing.T) {
	h := newResponsesBridgeHarness(t, responsesBridgeCfg(t))
	status, headers, _ := postResponsesBridge(t, h.router.URL+"/v1/chat/completions",
		`{"model":"bridge-chat-lossy","messages":[{"role":"user","content":"Hi"}],"seed":7}`, nil)
	if status != 200 {
		t.Fatalf("status=%d, want 200", status)
	}
	if headers.Get("X-Model-Router-Loss") == "" {
		t.Fatalf("lossy must carry loss header")
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if strings.Contains(string(h.lastBody), "seed") {
		t.Fatalf("lossy must not forward seed: %s", h.lastBody)
	}
}

// Chat ingress -> Responses upstream: client credentials never become
// upstream credentials.
func TestChatToResponsesCredentialIsolation(t *testing.T) {
	h := newResponsesBridgeHarness(t, responsesBridgeCfg(t))
	status, _, _ := postResponsesBridge(t, h.router.URL+"/v1/chat/completions",
		`{"model":"bridge-chat","messages":[{"role":"user","content":"Hi"}]}`,
		map[string]string{"X-Api-Key": "client-key", "Authorization": "Bearer resp-secret"})
	if status != 200 {
		t.Fatalf("status=%d", status)
	}
	h.mu.Lock()
	hdr := h.lastHdr
	h.mu.Unlock()
	if got := hdr.Get("Authorization"); got != "Bearer resp-secret" {
		t.Fatalf("upstream Authorization=%q", got)
	}
	if got := hdr.Get("X-Api-Key"); got != "" {
		t.Fatalf("client X-Api-Key leaked upstream: %q", got)
	}
}

// Chat ingress -> Responses upstream: SSE text terminates with [DONE] and a
// terminal finish reason.
func TestChatToResponsesSSEText(t *testing.T) {
	h := newResponsesBridgeHarness(t, responsesBridgeCfg(t))
	h.handler = func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		frames := []string{
			"event: response.created\ndata: {\"type\": \"response.created\", \"response\": {\"id\": \"resp_up\", \"object\": \"response\", \"created_at\": 1, \"status\": \"in_progress\", \"model\": \"gpt-4.1\", \"output\": []}, \"sequence_number\": 0}\n\n",
			"event: response.in_progress\ndata: {\"type\": \"response.in_progress\", \"response\": {\"id\": \"resp_up\", \"object\": \"response\", \"created_at\": 1, \"status\": \"in_progress\", \"model\": \"gpt-4.1\", \"output\": []}, \"sequence_number\": 1}\n\n",
			"event: response.output_item.added\ndata: {\"type\": \"response.output_item.added\", \"output_index\": 0, \"item\": {\"id\": \"msg_up\", \"type\": \"message\", \"status\": \"in_progress\"}, \"sequence_number\": 2}\n\n",
			"event: response.content_part.added\ndata: {\"type\": \"response.content_part.added\", \"item_id\": \"msg_up\", \"output_index\": 0, \"content_index\": 0, \"part\": {\"type\": \"output_text\", \"text\": \"\"}, \"sequence_number\": 3}\n\n",
			"event: response.output_text.delta\ndata: {\"type\": \"response.output_text.delta\", \"item_id\": \"msg_up\", \"output_index\": 0, \"content_index\": 0, \"delta\": \"hello\", \"sequence_number\": 4}\n\n",
			"event: response.output_text.done\ndata: {\"type\": \"response.output_text.done\", \"item_id\": \"msg_up\", \"output_index\": 0, \"content_index\": 0, \"text\": \"hello\", \"sequence_number\": 5}\n\n",
			"event: response.content_part.done\ndata: {\"type\": \"response.content_part.done\", \"item_id\": \"msg_up\", \"output_index\": 0, \"content_index\": 0, \"part\": {\"type\": \"output_text\", \"text\": \"hello\"}, \"sequence_number\": 6}\n\n",
			"event: response.output_item.done\ndata: {\"type\": \"response.output_item.done\", \"output_index\": 0, \"item\": {\"id\": \"msg_up\", \"type\": \"message\", \"status\": \"completed\", \"role\": \"assistant\", \"content\": [{\"type\": \"output_text\", \"text\": \"hello\", \"annotations\": []}]}, \"sequence_number\": 7}\n\n",
			"event: response.completed\ndata: {\"type\": \"response.completed\", \"response\": {\"id\": \"resp_up\", \"object\": \"response\", \"created_at\": 1, \"status\": \"completed\", \"model\": \"gpt-4.1\", \"output\": [{\"id\": \"msg_up\", \"type\": \"message\", \"status\": \"completed\", \"role\": \"assistant\", \"content\": [{\"type\": \"output_text\", \"text\": \"hello\", \"annotations\": []}]}], \"usage\": {\"input_tokens\": 7, \"output_tokens\": 3, \"total_tokens\": 10}}, \"sequence_number\": 8}\n\n",
		}
		for _, f := range frames {
			_, _ = io.WriteString(w, f)
		}
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
	}
	status, _, data := postResponsesBridge(t, h.router.URL+"/v1/chat/completions",
		`{"model":"bridge-chat","messages":[{"role":"user","content":"Hi"}],"stream":true}`, nil)
	if status != 200 {
		t.Fatalf("status=%d body=%s", status, data)
	}
	text := string(data)
	if !strings.Contains(text, "data: [DONE]") {
		t.Fatalf("missing terminal [DONE]: %s", text)
	}
	if !strings.Contains(text, `"finish_reason":"stop"`) {
		t.Fatalf("missing terminal finish_reason: %s", text)
	}
	if !strings.Contains(text, `"content":"hello"`) {
		t.Fatalf("missing delta text: %s", text)
	}
}

// Chat ingress -> Responses upstream: pre-commit invalid stream is an
// ordinary 502, never an empty 200.
func TestChatToResponsesEarlyInvalidStream(t *testing.T) {
	h := newResponsesBridgeHarness(t, responsesBridgeCfg(t))
	h.handler = func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"mystery\":1}\n\n")
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
	}
	status, _, data := postResponsesBridge(t, h.router.URL+"/v1/chat/completions",
		`{"model":"bridge-chat","messages":[{"role":"user","content":"Hi"}],"stream":true}`, nil)
	if status != 502 {
		t.Fatalf("status=%d body=%s, want 502", status, data)
	}
	if strings.Contains(string(data), "data: [DONE]") {
		t.Fatalf("pre-commit failure must not emit [DONE]: %s", data)
	}
}

// Chat ingress -> Responses upstream: post-commit truncation keeps 200 and
// terminates without [DONE] or a fabricated finish.
func TestChatToResponsesMidstreamTruncation(t *testing.T) {
	h := newResponsesBridgeHarness(t, responsesBridgeCfg(t))
	h.handler = func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		// Valid prefix (created/in_progress/added/part-added/delta),
		// then EOF without terminal events: truncation after commit.
		valid := []string{
			"event: response.created\ndata: {\"type\": \"response.created\", \"response\": {\"id\": \"resp_up\", \"object\": \"response\", \"created_at\": 1, \"status\": \"in_progress\", \"model\": \"gpt-4.1\", \"output\": []}, \"sequence_number\": 0}\n\n",
			"event: response.in_progress\ndata: {\"type\": \"response.in_progress\", \"response\": {\"id\": \"resp_up\", \"object\": \"response\", \"created_at\": 1, \"status\": \"in_progress\", \"model\": \"gpt-4.1\", \"output\": []}, \"sequence_number\": 1}\n\n",
			"event: response.output_item.added\ndata: {\"type\": \"response.output_item.added\", \"output_index\": 0, \"item\": {\"id\": \"msg_up\", \"type\": \"message\", \"status\": \"in_progress\"}, \"sequence_number\": 2}\n\n",
			"event: response.content_part.added\ndata: {\"type\": \"response.content_part.added\", \"item_id\": \"msg_up\", \"output_index\": 0, \"content_index\": 0, \"part\": {\"type\": \"output_text\", \"text\": \"\"}, \"sequence_number\": 3}\n\n",
			"event: response.output_text.delta\ndata: {\"type\": \"response.output_text.delta\", \"item_id\": \"msg_up\", \"output_index\": 0, \"content_index\": 0, \"delta\": \"par\", \"sequence_number\": 4}\n\n",
		}
		for _, f := range valid {
			_, _ = io.WriteString(w, f)
		}
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		// Truncate: close without terminal events.
	}
	status, _, data := postResponsesBridge(t, h.router.URL+"/v1/chat/completions",
		`{"model":"bridge-chat","messages":[{"role":"user","content":"Hi"}],"stream":true}`, nil)
	if status != 200 {
		t.Fatalf("status=%d body=%s, want 200 (headers committed)", status, data)
	}
	text := string(data)
	if strings.Contains(text, "data: [DONE]") {
		t.Fatalf("truncated stream must not contain [DONE]: %s", text)
	}
	if strings.Contains(text, `"finish_reason":"stop"`) {
		t.Fatalf("truncated stream must not fabricate finish: %s", text)
	}
	if !strings.Contains(text, `"content":"par"`) {
		t.Fatalf("committed delta missing before EOF: %s", text)
	}
}
