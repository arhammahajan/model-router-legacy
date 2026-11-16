package server

import (
	"net/http"
	"time"

	"github.com/model-router/model-router-go/internal/config"
	"github.com/model-router/model-router-go/internal/protocol"
	"github.com/model-router/model-router-go/internal/transport"
)

// serveGeminiToResponses bridges a Gemini ingress path
// (/v1beta/models/{name}:generateContent or :streamGenerateContent, plus the
// /v1, version-less and tunedModels forms) to an openai-responses upstream.
// The request path is decode -> plan -> enforce policy -> encode once: the
// Gemini body is decoded into the typed IR under the Responses-destination
// policy (the public model and streaming mode come from the parsed URL and
// method, never the body), losses are enforced against the provider
// compatibility only (the client cannot select lossy), and the plan is
// encoded once as a Responses request for the upstream model. No upstream
// I/O happens before the policy decision.
//
// The upstream URL is the plain Responses /responses endpoint: no forwarded
// alt and no client ?key= credential ever travel upstream, and
// EncodeResponsesRequest forces store:false so no upstream conversation
// state is reused. JSON responses translate to a proper
// GenerateContentResponse with the public model version; streams translate
// incrementally with commitment awareness into the framing the client asked
// for: ?alt=sse yields text/event-stream data-only frames, a missing alt or
// alt=json yields one incremental JSON array (application/json). Before the
// first encoder write no downstream headers are committed, so early upstream
// truncation/invalid/error surfaces as an ordinary Gemini HTTP 502/504.
// After commitment the status is kept: SSE terminates with one sanitized
// data:{error:google.rpc.Status} frame (no [DONE], no invented STOP or
// usage), and the array terminates without the closing ']' so the client
// detects truncation instead of reading a manufactured success.
func (s *Server) serveGeminiToResponses(w http.ResponseWriter, r *http.Request, p *config.Provider, model *config.Model, body []byte, call geminiCall, alt string) int {
	lim := protocol.DefaultLimits()
	stream := call.method == "streamGenerateContent"
	gen, losses, rerr := protocol.DecodeGeminiForResponses(body, call.name, stream, lim)
	if rerr != nil {
		s.writeIngressError(w, config.DialectGemini, *rerr)
		return rerr.Status
	}
	kept, rerr := protocol.EnforcePolicy(losses, p.IsLossy())
	if rerr != nil {
		s.writeIngressError(w, config.DialectGemini, *rerr)
		return rerr.Status
	}
	upstreamBody, rerr := protocol.EncodeResponsesRequest(gen, model.Upstream)
	if rerr != nil {
		s.writeIngressError(w, config.DialectGemini, *rerr)
		return rerr.Status
	}
	url, rerr := transport.UpstreamURL(p.BaseURL, p.Dialect)
	if rerr != nil {
		s.writeIngressError(w, config.DialectGemini, *rerr)
		return rerr.Status
	}
	// Destination is OpenAI Responses: only openai-beta crosses. Client
	// Gemini credentials (headers and ?key=) are auth-only and never
	// forwarded.
	headers := transport.OutboundHeaders(r.Header, p, config.DialectGemini)
	res, rerr := s.up.Do(r.Context(), p, s.cfg.Retry, url, headers, upstreamBody, gen.Stream, s.cfg.Server.MaxBodyBytes)
	if rerr != nil {
		if res != nil && res.Failed {
			forwardRetryHints(w, res.Header)
			rerr = upstreamDetail(res.Status, res.Body)
		}
		s.writeIngressError(w, config.DialectGemini, *rerr)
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
		translated, rerr := protocol.TranslateResponsesJSONToGemini(res.Body, model.Name, lim)
		if rerr != nil {
			s.writeIngressError(w, config.DialectGemini, *rerr)
			return rerr.Status
		}
		if int64(len(translated)) > s.cfg.Server.MaxBodyBytes {
			s.writeIngressError(w, config.DialectGemini, protocol.RouterError{Status: 502,
				Code: protocol.CodeUpstreamBad, Msg: "Upstream response exceeds the size bound"})
			return 502
		}
		forwardRetryHints(w, res.Header)
		w.Header().Set("Content-Type", "application/json")
		if lossHeader != "" {
			w.Header().Set("X-Model-Router-Loss", lossHeader)
		}
		s.writeJSON(w, 200, translated)
		return 200
	}
	return s.copyGeminiToResponsesStream(w, r, res, call.name, alt == "sse", lossHeader)
}

// copyGeminiToResponsesStream translates an upstream Responses SSE stream
// into the requested Gemini downstream framing with commitment awareness
// and bounded downstream writes. It never buffers the whole generation and
// never repairs/retries. Post-commit failures keep 200: SSE emits one
// sanitized error frame, the array ends without ']' so the client detects
// truncation. Neither framing fabricates a finish, usage or success marker.
func (s *Server) copyGeminiToResponsesStream(w http.ResponseWriter, r *http.Request, res *transport.Result, publicModel string, sse bool, lossHeader string) int {
	timeout := time.Duration(s.cfg.Server.WriteTimeout * float64(time.Second))
	rc := http.NewResponseController(w)
	// The write deadline always resets for keep-alive reuse, including the
	// best-effort post-commit error path below.
	if timeout > 0 {
		defer rc.SetWriteDeadline(time.Time{})
	}
	committer := &geminiDownstreamCommitter{
		w: w, rc: rc, timeout: timeout,
		lossHeader: lossHeader, retryHeader: res.Header, sse: sse,
	}
	tracker := &anthropicStreamReadTracker{src: res.Stream}
	flushFailed := false
	flush := func() {
		if timeout > 0 {
			rc.SetWriteDeadline(time.Now().Add(timeout))
		}
		if ferr := rc.Flush(); ferr != nil {
			// Downstream gone: fail fast, close upstream synchronously so
			// a blocked upstream Read unblocks, and release the slot via
			// the deferred preamble cancel. No goroutine.
			flushFailed = true
			committer.failed = true
			tracker.Close()
		} else if timeout > 0 {
			rc.SetWriteDeadline(time.Now().Add(timeout))
		}
	}
	lim := protocol.DefaultLimits()
	var rerr *protocol.RouterError
	if sse {
		tr := &protocol.ResponsesToGeminiSSETranslator{PublicModel: publicModel, Limits: lim}
		rerr = tr.Translate(tracker, committer, flush)
	} else {
		tr := &protocol.ResponsesToGeminiJSONArrayTranslator{PublicModel: publicModel, Limits: lim}
		rerr = tr.Translate(tracker, committer, flush)
	}
	if rerr != nil || flushFailed || committer.failed {
		if !committer.committed {
			// Pre-commit: ordinary Gemini HTTP error, never an empty 200.
			// A stalled body past the absolute or provider deadline is a
			// 504; truncation, invalid frames and client cancellation keep
			// the existing 502 semantics.
			tracker.Close()
			if isPrecommitStreamTimeout(tracker, r.Context()) {
				s.writeIngressError(w, config.DialectGemini, protocol.RouterError{Status: 504,
					Code: "request_deadline_exceeded",
					Msg:  "Overall upstream request deadline exceeded; generation may have been accepted and billed."})
				return 504
			}
			s.writeIngressError(w, config.DialectGemini, *rerrOrUpstream(rerr))
			if rerr != nil {
				return rerr.Status
			}
			return 502
		}
		// Post-commit: keep 200. When the downstream already failed, never
		// attempt another raw write that could stall; close upstream
		// promptly instead.
		if committer.failed || flushFailed {
			tracker.Close()
			return 200
		}
		if sse {
			// Best effort: one sanitized error frame in the google.rpc
			// shape. No [DONE], no invented STOP or usage.
			emitGeminiStreamError(committer, rc, timeout)
		}
		// Array framing ends without ']' or a terminal object so the
		// client detects truncation; never repair or retry.
		tracker.Close()
		return 200
	}
	return 200
}
