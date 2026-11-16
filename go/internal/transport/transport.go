// Package transport owns upstream HTTP: credential/header rules, deadlines,
// retry decisions and response validation. One component performs retries;
// no other layer replays a generation.
package transport

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand"
	"net"
	"net/http"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/model-router/model-router-go/internal/config"
	"github.com/model-router/model-router-go/internal/protocol"
)

// Version is the User-Agent product token.
const Version = "model-router-go/0.1.0"

// dropRequestHeaders are never forwarded upstream: client credentials,
// transport framing and representation metadata.
var dropRequestHeaders = map[string]bool{
	"connection": true, "keep-alive": true, "proxy-authenticate": true,
	"proxy-authorization": true, "te": true, "trailer": true,
	"transfer-encoding": true, "upgrade": true, "host": true,
	"content-length": true, "authorization": true, "x-api-key": true,
	"api-key": true, "x-goog-api-key": true,
	"x-model-router-reasoning-effort": true,
	"x-goog-user-project":             true, "x-goog-quota-user": true,
	"cookie":       true,
	"content-type": true, "content-encoding": true, "content-md5": true,
	"content-digest": true, "repr-digest": true, "digest": true,
	"content-range": true, "content-location": true, "content-language": true,
	"etag": true, "last-modified": true, "signature": true,
	"signature-input": true,
}

// UpstreamURL joins base_url and the generation path for a dialect,
// mirroring the Python router's suffix-tolerant rules.
func UpstreamURL(baseURL, dialect string) (string, *protocol.RouterError) {
	base := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	switch dialect {
	case config.DialectAnthropic:
		if strings.HasSuffix(base, "/v1/messages") {
			return base, nil
		}
		if strings.HasSuffix(base, "/v1") {
			return base + "/messages", nil
		}
		return base + "/v1/messages", nil
	case config.DialectOpenAIChat:
		if strings.HasSuffix(base, "/chat/completions") {
			return base, nil
		}
		return base + "/chat/completions", nil
	default:
		return "", &protocol.RouterError{Status: 500, Code: "internal",
			Msg: fmt.Sprintf("unsupported upstream dialect %q in this build", dialect)}
	}
}

// AuthHeaders returns the upstream credential headers. The key always comes
// from provider config; client credentials never become upstream credentials.
func AuthHeaders(p *config.Provider) map[string]string {
	key := p.EffectiveKey()
	switch strings.ToLower(p.AuthHeader) {
	case "bearer":
		return map[string]string{"Authorization": "Bearer " + key}
	case "x-api-key", "api-key":
		return map[string]string{p.AuthHeader: key}
	}
	if p.Dialect == config.DialectAnthropic {
		return map[string]string{"x-api-key": key}
	}
	return map[string]string{"Authorization": "Bearer " + key}
}

// OutboundHeaders builds the upstream request headers from inbound client
// headers plus trusted provider headers and auth. Client auth, hop-by-hop
// and representation headers are dropped; provider headers win over inbound
// opt-ins; auth wins last.
func OutboundHeaders(inbound http.Header, p *config.Provider, ingress string) map[string]string {
	out := map[string]string{}
	for name, values := range inbound {
		lower := strings.ToLower(name)
		if dropRequestHeaders[lower] || lower == "user-agent" {
			continue
		}
		if len(values) > 0 && values[0] != "" {
			out[http.CanonicalHeaderKey(name)] = values[0]
		}
	}
	out["Accept-Encoding"] = "identity"
	if _, ok := out["User-Agent"]; !ok {
		out["User-Agent"] = "litellm-model-router/" + Version
	}
	for name, value := range p.Headers {
		out[http.CanonicalHeaderKey(name)] = value
	}
	for name, value := range AuthHeaders(p) {
		out[http.CanonicalHeaderKey(name)] = value
	}
	if ingress == "chat" || p.Dialect == config.DialectAnthropic {
		found := false
		for name := range out {
			if strings.ToLower(name) == "anthropic-version" {
				found = true
				break
			}
		}
		if p.Dialect == config.DialectAnthropic && !found {
			out["Anthropic-Version"] = protocol.AnthropicVersion
		}
	}
	out["Content-Type"] = "application/json"
	return out
}

// Client is an upstream HTTP client with redirects disabled and the
// deadline/retry policy. Transport is immutable during a request.
type Client struct {
	http *http.Client
}

// NewClient builds the shared upstream client. Redirects are disabled:
// a redirect must never provide an alternate path around credential,
// URL and retry rules.
func NewClient() *Client {
	return &Client{http: &http.Client{
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}}
}

// Result is one completed upstream attempt. For non-2xx statuses that
// are not retried, Failed is true and Body carries the bounded upstream
// error body so the server can preserve the upstream status.
type Result struct {
	Status int
	Header http.Header
	Body   []byte // nil for streams; the caller consumes Stream instead
	Stream io.ReadCloser
	Failed bool
}

// Do sends body under the absolute deadline, retrying only eligible failures
// before any output commitment. Retry-After is honored as a minimum wait
// within the deadline. An ambiguous send/read failure, a truncated response
// or started downstream output is never retried.
func (c *Client) Do(ctx context.Context, p *config.Provider, retry config.Retry,
	url string, headers map[string]string, body []byte, stream bool, maxBytes int64,
) (*Result, *protocol.RouterError) {
	deadline := time.Now().Add(time.Duration(retry.Deadline * float64(time.Second)))
	attempt := 0
	for {
		attempt++
		res, retryable, rerr := c.attempt(ctx, p, retry, url, headers, body, stream, deadline, maxBytes)
		if rerr == nil {
			return res, nil
		}
		if !retryable || attempt >= retry.MaxAttempts {
			// Non-retried HTTP error statuses still carry their bounded
			// body so the server can preserve the upstream status.
			if res != nil {
				return res, rerr.RouterError
			}
			return nil, rerr.RouterError
		}
		wait := backoff(retry, attempt)
		if ra := rerr.retryAfter; ra > 0 && ra > wait {
			wait = ra
		}
		if time.Now().Add(wait).After(deadline) {
			return nil, &protocol.RouterError{Status: 504, Code: "request_deadline_exceeded",
				Msg: "Overall upstream request deadline exceeded; generation may have been accepted and billed."}
		}
		select {
		case <-ctx.Done():
			return nil, ctxErr(ctx)
		case <-time.After(wait):
		}
	}
}

type attemptError struct {
	*protocol.RouterError
	retryAfter time.Duration
}

func (c *Client) attempt(ctx context.Context, p *config.Provider, retry config.Retry,
	url string, headers map[string]string, body []byte, stream bool, deadline time.Time,
	maxBytes int64,
) (*Result, bool, *attemptError) {
	timeout := time.Until(deadline)
	if timeout <= 0 {
		return nil, false, &attemptError{RouterError: &protocol.RouterError{Status: 504,
			Code: "request_deadline_exceeded",
			Msg:  "Overall upstream request deadline exceeded; generation may have been accepted and billed."}}
	}
	// Per-attempt socket timeout is the smaller of provider timeout and the
	// remaining absolute deadline. For streams the request carries the
	// parent context directly: cancelling a derived context on return
	// would close the streaming connection (the body outlives this
	// function). The absolute deadline and client disconnect still apply.
	reqCtx := ctx
	var cancel context.CancelFunc = func() {}
	if !stream {
		var c context.Context
		c, cancel = context.WithTimeout(ctx, timeout)
		reqCtx = c
	}
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, false, &attemptError{RouterError: &protocol.RouterError{Status: 502,
			Code: protocol.CodeUpstreamBad, Msg: "Upstream request failed"}}
	}
	for name, value := range headers {
		req.Header.Set(name, value)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		// Only failures where nothing was sent are eligible for retry, and
		// only when connect_errors is enabled; anything after the request
		// left is ambiguous and never replayed.
		return nil, retry.ConnectErrors && isPreSend(err), &attemptError{RouterError: &protocol.RouterError{Status: 502,
			Code: protocol.CodeUpstreamBad, Msg: "Upstream request failed"}}
	}
	if isRedirect(resp.StatusCode) {
		resp.Body.Close()
		return nil, false, &attemptError{RouterError: &protocol.RouterError{Status: 502,
			Code: protocol.CodeUpstreamBad, Msg: "Upstream redirect refused"}}
	}
	if resp.StatusCode == 429 || resp.StatusCode >= 500 {
		ra := parseRetryAfter(resp.Header.Get("Retry-After"))
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
		resp.Body.Close()
		if retryableStatus(retry, resp.StatusCode) {
			return nil, true, &attemptError{
				RouterError: upErr(resp.StatusCode),
				retryAfter:  ra,
			}
		}
		if stream {
			// Error statuses never stream: materialize the bounded body.
			return &Result{Status: resp.StatusCode, Header: resp.Header,
					Body: b, Failed: true}, false,
				&attemptError{RouterError: upErr(resp.StatusCode), retryAfter: ra}
		}
		return &Result{Status: resp.StatusCode, Header: resp.Header,
				Body: b, Failed: true}, false,
			&attemptError{RouterError: upErr(resp.StatusCode), retryAfter: ra}
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
		resp.Body.Close()
		return &Result{Status: resp.StatusCode, Header: resp.Header,
				Body: b, Failed: true}, false,
			&attemptError{RouterError: upErr(resp.StatusCode)}
	}
	if stream {
		return &Result{Status: resp.StatusCode, Header: resp.Header, Stream: resp.Body}, false, nil
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, maxBytes+1))
	resp.Body.Close()
	if err != nil {
		// A truncated response is never retried: the generation might have
		// been accepted and billed.
		return nil, false, &attemptError{RouterError: &protocol.RouterError{Status: 502,
			Code: protocol.CodeUpstreamBad, Msg: "Upstream response was truncated"}}
	}
	if int64(len(b)) > maxBytes {
		return nil, false, &attemptError{RouterError: &protocol.RouterError{Status: 502,
			Code: protocol.CodeUpstreamBad, Msg: "Upstream response exceeds the size bound"}}
	}
	return &Result{Status: resp.StatusCode, Header: resp.Header, Body: b}, false, nil
}

func isRedirect(status int) bool {
	return status == 301 || status == 302 || status == 303 || status == 307 || status == 308
}

// retryableStatus reports whether a status is configured for replay.
func retryableStatus(r config.Retry, status int) bool {
	for _, s := range r.Statuses {
		if s == status {
			return true
		}
	}
	return false
}

// isPreSend reports whether a transport error happened before anything was
// sent (refused connection, DNS failure). Only those are safe to replay;
// timeouts and mid-request failures are ambiguous and never retried.
func isPreSend(err error) bool {
	var dns *net.DNSError
	if errors.As(err, &dns) {
		return true
	}
	var opErr *net.OpError
	if errors.As(err, &opErr) {
		var sysErrno syscall.Errno
		if errors.As(opErr.Err, &sysErrno) {
			return sysErrno == syscall.ECONNREFUSED
		}
	}
	return false
}

func upErr(status int) *protocol.RouterError {
	code := "api_error"
	if status < 500 {
		code = "invalid_request_error"
	}
	return &protocol.RouterError{Status: status, Code: code,
		Msg: fmt.Sprintf("Upstream returned HTTP %d", status)}
}

func ctxErr(ctx context.Context) *protocol.RouterError {
	if ctx.Err() == context.DeadlineExceeded {
		return &protocol.RouterError{Status: 504, Code: "request_deadline_exceeded",
			Msg: "Overall upstream request deadline exceeded; generation may have been accepted and billed."}
	}
	return &protocol.RouterError{Status: 502, Code: protocol.CodeUpstreamBad, Msg: "Upstream request failed"}
}

func backoff(r config.Retry, attempt int) time.Duration {
	cap := r.BackoffMax
	base := r.BackoffBase * math.Pow(2, float64(attempt-1))
	if base > cap {
		base = cap
	}
	// Full jitter in [cap/2, cap], mirroring the Python router.
	half := base / 2
	return time.Duration((half + rand.Float64()*half) * float64(time.Second))
}

func parseRetryAfter(v string) time.Duration {
	if v == "" {
		return 0
	}
	if secs, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && secs >= 0 {
		return time.Duration(secs) * time.Second
	}
	if t, err := http.ParseTime(v); err == nil {
		if d := time.Until(t); d > 0 {
			return d
		}
	}
	return 0
}
