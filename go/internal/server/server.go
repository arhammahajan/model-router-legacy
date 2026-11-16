// Package server owns the HTTP boundary: client auth, admission, body
// limits, ingress routing, downstream commitment and cleanup.
package server

import (
	"compress/gzip"
	"context"
	"crypto/subtle"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strings"
	"sync/atomic"
	"time"

	"github.com/model-router/model-router-go/internal/config"
	"github.com/model-router/model-router-go/internal/protocol"
	"github.com/model-router/model-router-go/internal/transport"
)

// Server is the configured HTTP router.
type Server struct {
	cfg   *config.Config
	up    *transport.Client
	mux   *http.ServeMux
	conns chan struct{}
	gens  chan struct{}
	ready atomic.Bool
}

// New builds a Server from validated config.
func New(cfg *config.Config) *Server {
	s := &Server{
		cfg:   cfg,
		up:    transport.NewClient(),
		mux:   http.NewServeMux(),
		conns: make(chan struct{}, cfg.Server.MaxConnections),
		gens:  make(chan struct{}, cfg.Server.MaxGenerations),
	}
	s.mux.HandleFunc("/v1/chat/completions", s.handleChat)
	s.mux.HandleFunc("/chat/completions", s.handleChat)
	s.mux.HandleFunc("/v1/models", s.handleModels)
	s.mux.HandleFunc("/livez", s.handleLive)
	s.mux.HandleFunc("/health", s.handleLive)
	s.mux.HandleFunc("/healthz", s.handleLive)
	s.mux.HandleFunc("/readyz", s.handleReady)
	s.mux.HandleFunc("/", s.handleNotFound)
	if len(cfg.Models) > 0 {
		s.ready.Store(true)
	}
	return s
}

// Handler returns the instrumented mux with connection admission.
func (s *Server) Handler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case s.conns <- struct{}{}:
			defer func() { <-s.conns }()
		default:
			writeChatError(w, protocol.RouterError{Status: 503, Code: protocol.CodeOverloaded,
				Msg: "Server is overloaded, try again later"})
			return
		}
		s.mux.ServeHTTP(w, r)
	})
}

// HTTPServer builds the net/http server with header timeouts. Body and
// write deadlines are enforced per request, not via server-wide timeouts
// that would kill long SSE streams.
func (s *Server) HTTPServer(addr string) *http.Server {
	return &http.Server{
		Addr:              addr,
		Handler:           s.Handler(),
		ReadHeaderTimeout: time.Duration(s.cfg.Server.HeaderReadTimeout * float64(time.Second)),
	}
}

// --- helpers ---

func (s *Server) authed(r *http.Request) bool {
	if s.cfg.Server.AuthMode == "none" {
		return true
	}
	given := clientKey(r.Header)
	for _, k := range s.cfg.Server.APIKeys {
		if subtle.ConstantTimeCompare([]byte(given), []byte(k)) == 1 && given != "" {
			return true
		}
	}
	return false
}

func clientKey(h http.Header) string {
	if v := h.Get("Authorization"); v != "" {
		if rest, ok := strings.CutPrefix(v, "Bearer "); ok {
			return strings.TrimSpace(rest)
		}
		if rest, ok := strings.CutPrefix(v, "bearer "); ok {
			return strings.TrimSpace(rest)
		}
		return ""
	}
	if v := h.Get("X-Api-Key"); v != "" {
		return strings.TrimSpace(v)
	}
	return strings.TrimSpace(h.Get("Api-Key"))
}

func writeChatError(w http.ResponseWriter, rerr protocol.RouterError) {
	typ := "invalid_request_error"
	if rerr.Status >= 500 {
		typ = "api_error"
	}
	body, _ := json.Marshal(map[string]any{
		"error": map[string]any{
			"message": sanitize(rerr.Msg),
			"type":    typ,
			"param":   nil,
			"code":    rerr.Code,
		},
	})
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(rerr.Status)
	_, _ = w.Write(body)
}

// upstreamDetail renders a non-retried upstream error status with a bounded,
// sanitized excerpt of the upstream body (sanitized again at write time).
func upstreamDetail(status int, body []byte) *protocol.RouterError {
	code := "api_error"
	if status < 500 {
		code = "invalid_request_error"
	}
	msg := fmt.Sprintf("Upstream returned HTTP %d", status)
	if len(body) > 0 {
		excerpt := body
		if len(excerpt) > 1024 {
			excerpt = excerpt[:1024]
		}
		msg += ": " + string(excerpt)
	}
	return &protocol.RouterError{Status: status, Code: code, Msg: msg}
}

func sanitize(s string) string {
	if len(s) > 1024 {
		s = s[:1024]
	}
	return strings.Map(func(r rune) rune {
		if r < 0x20 && r != '\n' && r != '\t' {
			return -1
		}
		return r
	}, s)
}

// readBody reads the request body bounded before and after decompression.
// The body_read_timeout applies to the whole read; the connection deadline
// is reset afterwards so keep-alive reuse is unaffected.
func (s *Server) readBody(w http.ResponseWriter, r *http.Request) ([]byte, *protocol.RouterError) {
	max := s.cfg.Server.MaxBodyBytes
	rc := http.NewResponseController(w)
	rc.SetReadDeadline(time.Now().Add(
		time.Duration(s.cfg.Server.BodyReadTimeout * float64(time.Second))))
	defer rc.SetReadDeadline(time.Time{})
	r.Body = http.MaxBytesReader(w, r.Body, max+1)
	var reader io.Reader = r.Body
	switch strings.ToLower(strings.TrimSpace(r.Header.Get("Content-Encoding"))) {
	case "", "identity":
	case "gzip":
		gr, err := gzip.NewReader(r.Body)
		if err != nil {
			return nil, &protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest,
				Msg: "Request body is not valid gzip"}
		}
		defer gr.Close()
		reader = gr
	default:
		return nil, &protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest,
			Msg: "Unsupported Content-Encoding; supported: identity, gzip"}
	}
	data, err := io.ReadAll(io.LimitReader(reader, max+1))
	if err != nil {
		if os.IsTimeout(err) {
			return nil, &protocol.RouterError{Status: 408, Code: protocol.CodeInvalidRequest,
				Msg: "Request body read exceeded the deadline"}
		}
		if strings.Contains(err.Error(), "request body too large") {
			return nil, &protocol.RouterError{Status: 413, Code: protocol.CodeInvalidRequest,
				Msg: "Request body exceeds the size bound"}
		}
		return nil, &protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest,
			Msg: "Request body could not be read"}
	}
	if int64(len(data)) > max {
		return nil, &protocol.RouterError{Status: 413, Code: protocol.CodeInvalidRequest,
			Msg: "Request body exceeds the size bound"}
	}
	return data, nil
}

// resolveModel maps a public model name to its provider route, supporting
// dynamic "provider/model-id" routes when enabled.
func (s *Server) resolveModel(name string) (*config.Model, *config.Provider, *protocol.RouterError) {
	if m, p, ok := s.cfg.LookupModel(name); ok {
		return m, p, nil
	}
	if s.cfg.Server.AllowDynamicRoutes {
		if prov, id, ok := strings.Cut(name, "/"); ok {
			if p, exists := s.cfg.Providers[prov]; exists && id != "" {
				return &config.Model{Name: name, Provider: prov, Upstream: id}, p, nil
			}
		}
	}
	return nil, nil, &protocol.RouterError{Status: 404, Code: "model_not_found",
		Msg: fmt.Sprintf("Model %q is not served by this router", name)}
}

// --- endpoints ---

func (s *Server) handleLive(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(`{"status":"ok"}`))
}

func (s *Server) handleReady(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if !s.ready.Load() {
		w.WriteHeader(503)
		_, _ = w.Write([]byte(`{"status":"not ready"}`))
		return
	}
	_, _ = w.Write([]byte(`{"status":"ok"}`))
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeChatError(w, protocol.RouterError{Status: 405, Code: protocol.CodeInvalidRequest, Msg: "Method not allowed"})
		return
	}
	data := []any{}
	for _, m := range s.cfg.Models {
		data = append(data, map[string]any{"id": m.Name, "object": "model", "owned_by": "model-router"})
	}
	body, _ := json.Marshal(map[string]any{"object": "list", "data": data})
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(body)
}

func (s *Server) handleNotFound(w http.ResponseWriter, r *http.Request) {
	if strings.HasPrefix(r.URL.Path, "/v1/messages") || r.URL.Path == "/messages" {
		writeAnthropicError(w, 404, "not_found", "Not implemented in this build (milestone 2: Chat ingress only)")
		return
	}
	writeChatError(w, protocol.RouterError{Status: 404, Code: "not_found",
		Msg: "Not implemented in this build (milestone 2: Chat ingress only)"})
}

func writeAnthropicError(w http.ResponseWriter, status int, typ, msg string) {
	body, _ := json.Marshal(map[string]any{
		"type":  "error",
		"error": map[string]any{"type": typ, "message": msg},
	})
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(body)
}

// handleChat serves POST /v1/chat/completions (and the unversioned alias).
func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	status := 0
	defer func() {
		log.Printf("route=chat status=%d duration_ms=%d", status, time.Since(start).Milliseconds())
	}()
	if r.Method != http.MethodPost {
		status = 405
		writeChatError(w, protocol.RouterError{Status: 405, Code: protocol.CodeInvalidRequest, Msg: "Method not allowed"})
		return
	}
	if !s.authed(r) {
		status = 401
		writeChatError(w, protocol.RouterError{Status: 401, Code: protocol.CodeUnauthorized, Msg: "Invalid API key"})
		return
	}
	// Generation slot: no waiting queue; overload is an immediate 503.
	select {
	case s.gens <- struct{}{}:
		defer func() { <-s.gens }()
	default:
		status = 503
		writeChatError(w, protocol.RouterError{Status: 503, Code: protocol.CodeOverloaded,
			Msg: "Server is overloaded, try again later"})
		return
	}
	body, rerr := s.readBody(w, r)
	if rerr != nil {
		status = rerr.Status
		writeChatError(w, *rerr)
		return
	}
	var probe map[string]json.RawMessage
	if err := json.Unmarshal(body, &probe); err != nil {
		status = 400
		writeChatError(w, protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest,
			Msg: "'body' must be a JSON object"})
		return
	}
	var modelName string
	_ = json.Unmarshal(probe["model"], &modelName)
	model, provider, rerr := s.resolveModel(modelName)
	if rerr != nil {
		status = rerr.Status
		writeChatError(w, *rerr)
		return
	}
	if provider.Dialect == config.DialectOpenAIChat {
		status = s.serveNative(w, r, provider, model, body)
		return
	}
	if provider.Dialect == config.DialectAnthropic {
		status = s.serveTranslated(w, r, provider, model, body)
		return
	}
	status = 400
	writeChatError(w, protocol.RouterError{Status: 400, Code: "unsupported_route",
		Msg: fmt.Sprintf("Upstream dialect %q is not implemented in this build; use a same-protocol route", provider.Dialect)})
}

// serveNative forwards a Chat request to an openai-chat upstream, preserving
// unknown native fields. The body is forwarded byte-identical unless the
// public model alias differs from the upstream ID (documented rewrite).
func (s *Server) serveNative(w http.ResponseWriter, r *http.Request, p *config.Provider,
	model *config.Model, body []byte) int {
	upstreamBody := body
	var probe map[string]json.RawMessage
	if err := json.Unmarshal(body, &probe); err != nil {
		writeChatError(w, protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest,
			Msg: "'body' must be a JSON object"})
		return 400
	}
	var modelName string
	_ = json.Unmarshal(probe["model"], &modelName)
	if modelName == "" {
		writeChatError(w, protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest,
			Msg: "A model ID is required"})
		return 400
	}
	if modelName != model.Upstream {
		var obj map[string]any
		if err := json.Unmarshal(body, &obj); err != nil {
			writeChatError(w, protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest,
				Msg: "'body' must be a JSON object"})
			return 400
		}
		obj["model"] = model.Upstream
		rewritten, err := json.Marshal(obj)
		if err != nil {
			writeChatError(w, protocol.RouterError{Status: 500, Code: "encoding_error",
				Msg: "failed to encode upstream request"})
			return 500
		}
		upstreamBody = rewritten
	}
	var wantStream bool
	_ = json.Unmarshal(probe["stream"], &wantStream)
	url, rerr := transport.UpstreamURL(p.BaseURL, p.Dialect)
	if rerr != nil {
		writeChatError(w, *rerr)
		return rerr.Status
	}
	headers := transport.OutboundHeaders(r.Header, p, "chat")
	deadline := time.Now().Add(time.Duration(s.cfg.Retry.Deadline * float64(time.Second)))
	ctx, cancel := context.WithDeadline(r.Context(), deadline)
	defer cancel()
	res, rerr := s.up.Do(ctx, p, s.cfg.Retry, url, headers, upstreamBody, wantStream, s.cfg.Server.MaxBodyBytes)
	if rerr != nil {
		if res != nil && res.Failed {
			// Native upstream errors keep their status and body; only
			// framing/credential headers are filtered.
			return s.copyNativeBody(w, res)
		}
		writeChatError(w, *rerr)
		return rerr.Status
	}
	if wantStream {
		defer res.Stream.Close()
		return s.copyNativeStream(w, r, res)
	}
	return s.copyNativeBody(w, res)
}

func filteredResponseHeaders(h http.Header) map[string]string {
	drop := map[string]bool{
		"connection": true, "keep-alive": true, "proxy-authenticate": true,
		"proxy-authorization": true, "te": true, "trailer": true,
		"transfer-encoding": true, "upgrade": true,
		"content-length": true, "content-encoding": true, "set-cookie": true,
	}
	out := map[string]string{}
	for name, values := range h {
		if drop[strings.ToLower(name)] || len(values) == 0 {
			continue
		}
		out[name] = values[0]
	}
	return out
}

func (s *Server) copyNativeBody(w http.ResponseWriter, res *transport.Result) int {
	data := res.Body
	if int64(len(data)) > s.cfg.Server.MaxBodyBytes {
		writeChatError(w, protocol.RouterError{Status: 502, Code: protocol.CodeUpstreamBad,
			Msg: "Upstream response exceeds the size bound"})
		return 502
	}
	for name, value := range filteredResponseHeaders(res.Header) {
		w.Header().Set(name, value)
	}
	if w.Header().Get("Content-Type") == "" {
		w.Header().Set("Content-Type", "application/json")
	}
	w.WriteHeader(res.Status)
	_, _ = w.Write(data)
	return res.Status
}

func (s *Server) copyNativeStream(w http.ResponseWriter, r *http.Request, res *transport.Result) int {
	for name, value := range filteredResponseHeaders(res.Header) {
		w.Header().Set(name, value)
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(res.Status)
	rc := http.NewResponseController(w)
	dw := &deadlineWriter{w: w, rc: rc,
		timeout: time.Duration(s.cfg.Server.WriteTimeout * float64(time.Second))}
	buf := make([]byte, 32*1024)
	for {
		n, err := res.Stream.Read(buf)
		if n > 0 {
			if _, werr := dw.Write(buf[:n]); werr != nil {
				// Downstream gone: cancel upstream and stop without markers.
				return 200
			}
			rc.Flush()
		}
		if err != nil {
			// EOF ends the stream as the upstream framed it; a truncation
			// simply stops without a synthetic success marker.
			return 200
		}
		select {
		case <-r.Context().Done():
			return 200
		default:
		}
	}
}

// serveTranslated decodes Chat, plans losses, encodes Anthropic, dispatches
// under the absolute deadline and translates the response.
func (s *Server) serveTranslated(w http.ResponseWriter, r *http.Request, p *config.Provider,
	model *config.Model, body []byte) int {
	lim := protocol.DefaultLimits()
	gen, losses, rerr := protocol.DecodeChatRequest(body, lim)
	if rerr != nil {
		writeChatError(w, *rerr)
		return rerr.Status
	}
	kept, rerr := protocol.EnforcePolicy(losses, p.IsLossy())
	if rerr != nil {
		writeChatError(w, *rerr)
		return rerr.Status
	}
	upstreamBody, rerr := protocol.EncodeAnthropicRequest(gen, model.Upstream)
	if rerr != nil {
		writeChatError(w, *rerr)
		return rerr.Status
	}
	url, rerr := transport.UpstreamURL(p.BaseURL, p.Dialect)
	if rerr != nil {
		writeChatError(w, *rerr)
		return rerr.Status
	}
	headers := transport.OutboundHeaders(r.Header, p, "chat")
	deadline := time.Now().Add(time.Duration(s.cfg.Retry.Deadline * float64(time.Second)))
	ctx, cancel := context.WithDeadline(r.Context(), deadline)
	defer cancel()
	res, rerr := s.up.Do(ctx, p, s.cfg.Retry, url, headers, upstreamBody, gen.Stream, s.cfg.Server.MaxBodyBytes)
	if rerr != nil {
		if res != nil && res.Failed {
			rerr = upstreamDetail(res.Status, res.Body)
		}
		writeChatError(w, *rerr)
		return rerr.Status
	}
	defer func() {
		if res.Stream != nil {
			res.Stream.Close()
		}
	}()
	lossHeader := protocol.EncodeLosses(kept)
	if !gen.Stream {
		translated, rerr := protocol.TranslateAnthropicJSON(res.Body, model.Name, lim)
		if rerr != nil {
			writeChatError(w, *rerr)
			return rerr.Status
		}
		w.Header().Set("Content-Type", "application/json")
		if lossHeader != "" {
			w.Header().Set("x-model-router-loss", lossHeader)
		}
		w.WriteHeader(200)
		_, _ = w.Write(translated)
		return 200
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	if lossHeader != "" {
		w.Header().Set("x-model-router-loss", lossHeader)
	}
	w.WriteHeader(200)
	rc := http.NewResponseController(w)
	dw := &deadlineWriter{w: w, rc: rc,
		timeout: time.Duration(s.cfg.Server.WriteTimeout * float64(time.Second))}
	tr := &protocol.SSETranslator{PublicModel: model.Name,
		IncludeUsage: gen.StreamIncludeUsage, Limits: lim}
	if rerr := tr.Translate(res.Stream, dw, func() { rc.Flush() }); rerr != nil {
		// Headers are committed (or the downstream write failed):
		// terminate without a synthetic success marker. The client sees
		// a truncated stream, never a fake finish.
		return 200
	}
	return 200
}

// deadlineWriter enforces the per-write downstream deadline: a slow client
// cannot stall a generation indefinitely.
type deadlineWriter struct {
	w       http.ResponseWriter
	rc      *http.ResponseController
	timeout time.Duration
}

func (d *deadlineWriter) Write(p []byte) (int, error) {
	d.rc.SetWriteDeadline(time.Now().Add(d.timeout))
	return d.w.Write(p)
}
