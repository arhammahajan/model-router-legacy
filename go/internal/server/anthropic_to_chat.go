// Package server Anthropic ingress -> OpenAI Chat upstream translation.
//
// The request path is decode -> plan -> enforce policy -> encode once: the
// Anthropic body is decoded into the typed IR, losses are enforced against
// the provider compatibility only (the client cannot select lossy), and the
// plan is encoded once as a Chat request for the upstream model. No upstream
// I/O happens before the policy decision.
//
// The response path reuses the shared transport with the upstream
// /chat/completions endpoint. JSON responses translate to Anthropic Messages
// with the public model name; SSE streams translate incrementally with
// commitment awareness: before the first encoder write no downstream headers
// are committed, so early upstream truncation/invalid/error surfaces as an
// ordinary Anthropic HTTP 502. After commitment the status is kept, an
// Anthropic error event is emitted once, and the stream terminates without a
// synthetic message_stop.
package server

import (
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/model-router/model-router-go/internal/config"
	"github.com/model-router/model-router-go/internal/protocol"
	"github.com/model-router/model-router-go/internal/transport"
)

// serveAnthropicTranslated bridges POST /v1/messages to an openai-chat
// upstream. The caller owns the preamble (deadline, generation slot) and
// passes its context via r.
func (s *Server) serveAnthropicTranslated(w http.ResponseWriter, r *http.Request, p *config.Provider, model *config.Model, body []byte) int {
	lim := protocol.DefaultLimits()
	gen, losses, rerr := protocol.DecodeAnthropicRequest(body, lim)
	if rerr != nil {
		s.writeIngressError(w, config.DialectAnthropic, *rerr)
		return rerr.Status
	}
	kept, rerr := protocol.EnforcePolicy(losses, p.IsLossy())
	if rerr != nil {
		s.writeIngressError(w, config.DialectAnthropic, *rerr)
		return rerr.Status
	}
	upstreamBody, rerr := protocol.EncodeChatRequest(gen, model.Upstream)
	if rerr != nil {
		s.writeIngressError(w, config.DialectAnthropic, *rerr)
		return rerr.Status
	}
	url, rerr := transport.UpstreamURL(p.BaseURL, p.Dialect)
	if rerr != nil {
		s.writeIngressError(w, config.DialectAnthropic, *rerr)
		return rerr.Status
	}
	// Destination is OpenAI Chat: only openai-beta may cross. Anthropic
	// version/beta headers are dropped by the shared transport, and client
	// credentials never become upstream credentials.
	headers := transport.OutboundHeaders(r.Header, p, config.DialectAnthropic)
	res, rerr := s.up.Do(r.Context(), p, s.cfg.Retry, url, headers, upstreamBody, gen.Stream, s.cfg.Server.MaxBodyBytes)
	if rerr != nil {
		if res != nil && res.Failed {
			forwardRetryHints(w, res.Header)
			rerr = anthropicUpstreamDetail(res.Status)
		}
		s.writeIngressError(w, config.DialectAnthropic, *rerr)
		return rerr.Status
	}
	// Every exit closes the upstream body. For streams ownership moves to
	// the copy loop below, which closes on return; the deferred close is a
	// safety net for the JSON path and pre-commit stream failures.
	defer func() {
		if res.Stream != nil {
			res.Stream.Close()
		}
	}()
	lossHeader := protocol.EncodeLosses(kept)
	if !gen.Stream {
		translated, rerr := protocol.TranslateChatJSONToAnthropic(res.Body, model.Name, lim)
		if rerr != nil {
			s.writeIngressError(w, config.DialectAnthropic, *rerr)
			return rerr.Status
		}
		forwardRetryHints(w, res.Header)
		w.Header().Set("Content-Type", "application/json")
		if lossHeader != "" {
			w.Header().Set("X-Model-Router-Loss", lossHeader)
		}
		s.writeJSON(w, 200, translated)
		return 200
	}
	return s.copyAnthropicTranslatedStream(w, r, res, model.Name, lossHeader)
}

// anthropicUpstreamDetail renders a non-retried translated upstream error
// status. The message is a stable sanitized status only: raw upstream bodies
// can echo secrets or prompt text, so they are never copied into translated
// errors. Status is preserved; only safe retry hints are forwarded.
func anthropicUpstreamDetail(status int) *protocol.RouterError {
	code := "api_error"
	if status < 500 {
		code = "invalid_request_error"
	}
	return &protocol.RouterError{Status: status, Code: code,
		Msg: fmt.Sprintf("Upstream returned HTTP %d", status)}
}

// anthropicStreamCommitter is a minimal explicit lazy writer/commit wrapper
// for the translated SSE path. No headers are committed before the first
// valid encoder write: WriteHeader(200) plus the SSE framing, loss header
// and safe retry hints are set on the first Write. Before commitment a
// translator failure maps to an ordinary Anthropic HTTP 502; after
// commitment the status is kept and the boundary emits a single Anthropic
// error event.
type anthropicStreamCommitter struct {
	w           http.ResponseWriter
	rc          *http.ResponseController
	timeout     time.Duration
	lossHeader  string
	retryHeader http.Header
	committed   bool
	failed      bool
	errorSent   bool
}

func (c *anthropicStreamCommitter) Write(p []byte) (int, error) {
	if c.failed {
		return 0, fmt.Errorf("downstream write failed")
	}
	if !c.committed {
		c.w.Header().Set("Content-Type", "text/event-stream")
		c.w.Header().Set("Cache-Control", "no-cache")
		if c.lossHeader != "" {
			c.w.Header().Set("X-Model-Router-Loss", c.lossHeader)
		}
		forwardRetryHints(c.w, c.retryHeader)
		c.w.WriteHeader(200)
		c.committed = true
	}
	if c.timeout > 0 {
		c.rc.SetWriteDeadline(time.Now().Add(c.timeout))
	}
	n, err := c.w.Write(p)
	if err != nil {
		c.failed = true
		return n, err
	}
	if detectsAnthropicErrorEvent(p) {
		c.errorSent = true
	}
	return n, nil
}

// detectsAnthropicErrorEvent reports whether a downstream frame carries the
// Anthropic error event, so the boundary does not emit a second one.
func detectsAnthropicErrorEvent(p []byte) bool {
	return strings.Contains(string(p), "event: error")
}

// copyAnthropicTranslatedStream translates an upstream Chat SSE stream into
// Anthropic Messages SSE with commitment awareness and bounded downstream
// writes. It never buffers the whole generation and never repairs/retries.
func (s *Server) copyAnthropicTranslatedStream(w http.ResponseWriter, r *http.Request, res *transport.Result, publicModel, lossHeader string) int {
	timeout := time.Duration(s.cfg.Server.WriteTimeout * float64(time.Second))
	rc := http.NewResponseController(w)
	committer := &anthropicStreamCommitter{
		w: w, rc: rc, timeout: timeout,
		lossHeader: lossHeader, retryHeader: res.Header,
	}
	flushFailed := false
	tr := &protocol.ChatToAnthropicSSETranslator{PublicModel: publicModel, Limits: protocol.DefaultLimits()}
	rerr := tr.Translate(res.Stream, committer, func() {
		if timeout > 0 {
			rc.SetWriteDeadline(time.Now().Add(timeout))
		}
		if ferr := rc.Flush(); ferr != nil {
			// Downstream gone: fail fast, close upstream synchronously so
			// a blocked upstream Read unblocks, and release the slot via
			// the deferred preamble cancel. No goroutine.
			flushFailed = true
			committer.failed = true
			res.Stream.Close()
		} else if timeout > 0 {
			rc.SetWriteDeadline(time.Now().Add(timeout))
		}
	})
	// Reset for keep-alive reuse.
	if timeout > 0 {
		rc.SetWriteDeadline(time.Time{})
	}
	if rerr != nil || flushFailed || committer.failed {
		if !committer.committed {
			// Pre-commit: ordinary Anthropic HTTP 502, never an empty 200.
			res.Stream.Close()
			s.writeIngressError(w, config.DialectAnthropic, *rerrOrUpstream(rerr))
			if rerr != nil {
				return rerr.Status
			}
			return 502
		}
		// Post-commit: keep 200, emit one error event, terminate without a
		// synthetic message_stop. The translator emits the error event on
		// several paths; the boundary emits it once when missing.
		if !committer.errorSent {
			emitAnthropicStreamError(committer, rc, timeout)
		}
		res.Stream.Close()
		return 200
	}
	return 200
}

func rerrOrUpstream(rerr *protocol.RouterError) *protocol.RouterError {
	if rerr != nil {
		return rerr
	}
	return &protocol.RouterError{Status: 502, Code: protocol.CodeUpstreamBad, Msg: "Upstream stream failed"}
}

// emitAnthropicStreamError best-effort writes one Anthropic error event
// after commitment. A write failure here is terminal.
func emitAnthropicStreamError(c *anthropicStreamCommitter, rc *http.ResponseController, timeout time.Duration) {
	payload := "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"Upstream stream reported an error\"}}\n\n"
	if timeout > 0 {
		rc.SetWriteDeadline(time.Now().Add(timeout))
	}
	_, _ = c.w.Write([]byte(payload))
	c.errorSent = true
	_ = rc.Flush()
}
