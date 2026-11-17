// Llama refresh worker: parallel per-server probes, transactional
// publication, stale retention and idempotent shutdown. The worker owns
// the only llama publication path. It mirrors the catalog Worker
// lifecycle protections (single-attempt TryLock, scheduled
// success/failure backoff, restartable start, idempotent stop joining
// in-flight probes) without sharing its network path.
package discovery

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"math"
	"math/rand"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/model-router/model-router-go/internal/catalog"
	"github.com/model-router/model-router-go/internal/config"
	"github.com/model-router/model-router-go/internal/router"
)

// Static llama failures. All are value-free sentinels: ordinary logs
// carry static reasons and counts only, never payloads, IDs, URLs,
// headers, bodies or raw errors.
var (
	ErrLlamaHTTP   = errors.New("llama: probe failed")
	ErrLlamaHealth = errors.New("llama: health check failed")
	ErrLlamaModels = errors.New("llama: models fetch failed")
	ErrLlamaShape  = errors.New("llama: response has no model list")
)

// llamaAuthScrubbed mirrors the credential header names: provider static
// headers can never leave a second credential beside the selected Bearer
// key on a probe. Catalog/client auth is never emitted here.
var llamaAuthScrubbed = map[string]bool{
	"authorization": true, "x-api-key": true, "api-key": true,
	"x-goog-api-key": true,
}

// llamaServer is the worker's private copy of one configured server.
type llamaServer struct {
	url     string
	name    string
	key     string
	headers map[string]string
}

// LlamaWorker refreshes one Registry from one [llama_cpp] table. Static
// providers and the trusted generated inventory are read-only and never
// mutated; per-request network discovery never happens (read paths serve
// the cached snapshot).
type LlamaWorker struct {
	probeTimeout  float64
	refresh       float64
	prefix        string
	exposeAliases bool
	servers       []llamaServer
	reg           *router.Registry
	client        *http.Client

	attemptMu sync.Mutex // TryLock: overlapping refreshes return immediately
	stateMu   sync.Mutex
	failures  int
	lastErr   string // static sentinel text only, value-free
	models    int    // last published total, for static log lines
	active    map[string]bool
	retained  map[string][]router.LlamaEntry
	cache     *CacheStore

	stopCh   chan struct{}
	stopOnce sync.Once
	loopDone chan struct{}
	started  bool // one periodic-loop lifetime; canceled loops cannot restart
}

// NewLlamaWorker builds the worker. It performs no I/O; the composition
// root owns the first bounded RefreshOnce.
func NewLlamaWorker(cfg *config.LlamaConfig, reg *router.Registry) *LlamaWorker {
	w := &LlamaWorker{
		probeTimeout:  cfg.ProbeTimeout,
		refresh:       cfg.RefreshSeconds,
		prefix:        cfg.Prefix,
		exposeAliases: cfg.ExposeAliases,
		reg:           reg,
		client:        fetchClient(0), // no client bound: each server owns a whole-probe context timeout
		active:        map[string]bool{},
		retained:      map[string][]router.LlamaEntry{},
		stopCh:        make(chan struct{}),
		loopDone:      make(chan struct{}),
	}
	for _, s := range cfg.Servers {
		// Trusted global+server headers seed both probe and generated
		// headers; the server table wins on conflict.
		merged := http.Header{}
		for k, v := range cfg.Headers {
			merged.Set(k, v)
		}
		for k, v := range s.Headers {
			merged.Set(k, v)
		}
		headers := make(map[string]string, len(merged))
		for k := range merged {
			headers[k] = merged.Get(k)
		}
		w.servers = append(w.servers, llamaServer{
			url:     s.URL,
			name:    s.Name,
			key:     s.APIKey,
			headers: headers,
		})
	}
	return w
}

// LlamaFleetBound covers every wave of one fleet sweep: waves =
// ceil(n/workers) whole-probe timeouts plus one second for scheduling and
// publication. An equal parent/child deadline would cancel the sweep as
// its last timed-out server returns, discarding successful peers.
// The bound saturates at the largest duration without shortening valid
// per-server timeouts.
// There is no separate shared bound that cancels later waves when the
// first workers use one interval; explicit ctx cancellation still stops
// everything promptly.
func LlamaFleetBound(cfg *config.LlamaConfig) time.Duration {
	n := len(cfg.Servers)
	if n < 1 {
		n = 1
	}
	workers := min(8, n)
	waves := 1 + (n-1)/workers
	sec := cfg.ProbeTimeout * float64(waves)
	if math.IsNaN(sec) || math.IsInf(sec, 0) || sec <= 0 {
		sec = cfg.ProbeTimeout
	}
	const maxBound = time.Duration(1<<63 - 1)
	if sec >= float64(maxBound)/float64(time.Second)-1 {
		return maxBound
	}
	return time.Duration(sec*float64(time.Second)) + time.Second
}

// Failures reports consecutive failures (for tests and future status).
func (w *LlamaWorker) Failures() int {
	w.stateMu.Lock()
	defer w.stateMu.Unlock()
	return w.failures
}

// LastError returns the static failure reason, or "" when healthy.
func (w *LlamaWorker) LastError() string {
	w.stateMu.Lock()
	defer w.stateMu.Unlock()
	return w.lastErr
}

// RefreshOnce performs a single fleet attempt. Overlapping calls return
// immediately, even forced ones (matching Python). Each server probes
// under its own whole-probe timeout; a canceled sweep publishes nothing
// and changes no state. On success it publishes one new complete layer:
// a valid empty model list activates its provider, a later failure
// retains that server's last good routes as stale, and an initial failure
// leaves the provider inactive. A failed publication changes nothing.
func (w *LlamaWorker) RefreshOnce(ctx context.Context) {
	if !w.attemptMu.TryLock() {
		return
	}
	defer w.attemptMu.Unlock()
	select {
	case <-w.stopCh:
		return
	default:
	}
	if ctx.Err() != nil {
		return
	}

	// Stop cancels in-flight probes: link the worker lifetime into the
	// attempt without taking ownership of the caller's context.
	reqCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	stopReq := make(chan struct{})
	defer close(stopReq)
	go func() {
		select {
		case <-w.stopCh:
			cancel()
		case <-stopReq:
		}
	}()

	type outcome struct {
		entries []router.LlamaEntry
		err     error
	}
	n := len(w.servers)
	outcomes := make([]outcome, n)
	if n > 0 {
		// Fixed pool of min(8,n) workers over a job queue: later waves
		// are never cancelled by an earlier wave's probe bound.
		jobs := make(chan int, n)
		for i := range w.servers {
			jobs <- i
		}
		close(jobs)
		var wg sync.WaitGroup
		for k := 0; k < min(8, n); k++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for i := range jobs {
					entries, err := w.probeServer(reqCtx, w.servers[i])
					outcomes[i] = outcome{entries: entries, err: err}
				}
			}()
		}
		wg.Wait()
	}

	w.stateMu.Lock()
	defer w.stateMu.Unlock()
	select {
	case <-w.stopCh:
		return
	default:
	}
	if reqCtx.Err() != nil {
		return // explicit cancellation: no partial publication
	}

	layer := router.LlamaLayer{Servers: make(map[string]router.LlamaServerSnapshot, n)}
	failed := 0
	total := 0
	for i, srv := range w.servers {
		out := outcomes[i]
		if out.err != nil {
			failed++
			if w.active[srv.name] {
				layer.Servers[srv.name] = router.LlamaServerSnapshot{
					State:   router.LlamaUnreachableStale,
					Entries: append([]router.LlamaEntry(nil), w.retained[srv.name]...),
				}
				total += len(w.retained[srv.name])
			} else {
				layer.Servers[srv.name] = router.LlamaServerSnapshot{}
			}
			continue
		}
		layer.Servers[srv.name] = router.LlamaServerSnapshot{
			State:   router.LlamaReachable,
			Entries: append([]router.LlamaEntry(nil), out.entries...),
		}
		total += len(out.entries)
	}
	if perr := w.reg.PublishLlama(layer, wallNow()); perr != nil {
		w.failures++
		w.lastErr = perr.Error()
		log.Printf("llama refresh failed: %v (models=%d failures=%d)", perr, w.models, w.failures)
		return
	}
	// Retained worker state commits with the validated registry layer.
	// A rejected publication must not activate a provider for later retries.
	cache := w.cache
	reachable := 0
	for i, srv := range w.servers {
		if outcomes[i].err == nil {
			w.active[srv.name] = true
			w.retained[srv.name] = append([]router.LlamaEntry(nil), outcomes[i].entries...)
			reachable++
		}
	}
	if cache != nil && (reachable > 0 || n == 0) {
		cache.NotifyDirty()
	}
	if failed > 0 {
		w.failures++
		w.lastErr = ErrLlamaHTTP.Error()
		w.models = total
		log.Printf("llama refresh partial: %d of %d servers unreachable (models=%d failures=%d)",
			failed, n, total, w.failures)
		return
	}
	w.failures = 0
	w.lastErr = ""
	w.models = total
	log.Printf("llama refresh succeeded (servers=%d models=%d)", n, total)
}

// probeServer runs the exact probe order under one whole-probe context:
// GET {base}/health (3xx never followed and never itself a failure,
// >=400 fails), then GET {base}/v1/models (2xx only with a model list),
// then GET {base}/props?autoload=false (optional: <400 JSON objects only,
// anything else is {} and the attempt continues).
func (w *LlamaWorker) probeServer(parent context.Context, srv llamaServer) ([]router.LlamaEntry, error) {
	ctx, cancel := context.WithTimeout(parent, time.Duration(w.probeTimeout*float64(time.Second)))
	defer cancel()
	if ctx.Err() != nil {
		return nil, ErrLlamaHTTP
	}
	headers := llamaProbeHeaders(srv)
	base := strings.TrimRight(srv.url, "/")
	health, err := llamaGet(ctx, w.client, base+"/health", headers)
	if err != nil {
		return nil, ErrLlamaHTTP
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(health.Body, 1024))
	health.Body.Close()
	if health.StatusCode >= 400 {
		return nil, ErrLlamaHealth
	}
	models, err := llamaGet(ctx, w.client, base+"/v1/models", headers)
	if err != nil {
		return nil, ErrLlamaHTTP
	}
	defer models.Body.Close()
	if models.StatusCode < 200 || models.StatusCode > 299 {
		return nil, ErrLlamaModels
	}
	raw, err := readBoundedBody(models)
	if err != nil {
		return nil, errLlamaBody(err)
	}
	rows, err := decodeLlamaRows(raw)
	if err != nil {
		return nil, ErrLlamaShape
	}
	// Props are optional enrichment input only in this slice: the attempt
	// continues on any props failure with {}.
	_ = w.fetchProps(ctx, base, headers)
	if ctx.Err() != nil {
		return nil, ErrLlamaHTTP
	}
	entries := w.mapRows(rows)
	if ctx.Err() != nil {
		return nil, ErrLlamaHTTP
	}
	return entries, nil
}

// fetchProps attempts GET {base}/props?autoload=false and returns a JSON
// object or {}. Failures never fail the attempt.
func (w *LlamaWorker) fetchProps(ctx context.Context, base string, headers map[string]string) map[string]any {
	resp, err := llamaGet(ctx, w.client, base+"/props?autoload=false", headers)
	if err != nil {
		return map[string]any{}
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 1024))
		return map[string]any{}
	}
	raw, err := readBoundedBody(resp)
	if err != nil {
		return map[string]any{}
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var payload any
	if err := dec.Decode(&payload); err != nil {
		return map[string]any{}
	}
	if m, ok := payload.(map[string]any); ok {
		return m
	}
	return map[string]any{}
}

// mapRows maps valid rows to canonical entries in fetch order. All
// statuses publish: the loaded/sleeping filter gates only the deferred
// optional per-model props fan-out, never publication here. Unknown,
// blank or duplicate IDs are skipped by the registry's first-wins build.
func (w *LlamaWorker) mapRows(rows []any) []router.LlamaEntry {
	var out []router.LlamaEntry
	for _, row := range rows {
		m, ok := row.(map[string]any)
		if !ok {
			continue
		}
		rawID, ok := m["id"].(string)
		if !ok {
			continue
		}
		id := catalog.StripModelID(rawID)
		if id == "" {
			continue
		}
		public := id
		if id == "local" {
			public = "local-llama"
		}
		public = w.prefix + public
		aliases := llamaRowAliases(m)
		if !w.exposeAliases {
			aliases = nil
		} else {
			prefixed := make([]string, 0, len(aliases))
			for _, a := range aliases {
				if a == "" {
					continue
				}
				prefixed = append(prefixed, w.prefix+a)
			}
			aliases = prefixed
		}
		entry := router.LlamaEntry{Name: public, Upstream: id, Aliases: aliases}
		if meta, ok := m["metadata"].(map[string]any); ok {
			if raw, err := json.Marshal(meta); err == nil {
				entry.Metadata = raw
			}
		}
		out = append(out, entry)
	}
	return out
}

// llamaRowAliases prefers nested meta.llamaswap aliases only when it is a
// list; otherwise it falls back to row aliases. A bare string means one
// alias. Non-string payload aliases are skipped, never coerced.
func llamaRowAliases(row map[string]any) []string {
	var candidates any
	if meta, ok := row["meta"].(map[string]any); ok {
		if swap, ok := meta["llamaswap"].(map[string]any); ok {
			if list, ok := swap["aliases"].([]any); ok {
				candidates = list
			}
		}
	}
	if candidates == nil {
		candidates = row["aliases"]
	}
	if s, ok := candidates.(string); ok {
		candidates = []any{s}
	}
	list, ok := candidates.([]any)
	if !ok {
		return nil
	}
	var out []string
	for _, item := range list {
		s, ok := item.(string)
		if !ok {
			continue
		}
		if trimmed := catalog.StripModelID(s); trimmed != "" {
			out = append(out, trimmed)
		}
	}
	return out
}

// llamaProbeHeaders seeds trusted global/server headers, scrubs auth
// names, then emits the configured non-empty server key as Bearer. No
// placeholder is emitted when empty; catalog/client auth never applies.
func llamaProbeHeaders(srv llamaServer) map[string]string {
	out := make(map[string]string, len(srv.headers)+2)
	out["User-Agent"] = "model-router-go/" + routerVersion
	for k, v := range srv.headers {
		if llamaAuthScrubbed[strings.ToLower(k)] {
			continue
		}
		out[k] = v
	}
	if key := strings.TrimSpace(srv.key); key != "" {
		delete(out, "Authorization")
		out["Authorization"] = "Bearer " + key
	}
	return out
}

func llamaGet(ctx context.Context, client *http.Client, url string, headers map[string]string) (*http.Response, error) {
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	names := make([]string, 0, len(headers))
	for k := range headers {
		names = append(names, k)
	}
	for _, k := range names {
		req.Header.Set(k, headers[k])
	}
	return client.Do(req)
}

// decodeLlamaRows enforces the JSON shape: a mapping yields
// payload["data"] else payload["models"] else the bare value, and the
// result must be a list.
func decodeLlamaRows(raw []byte) ([]any, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber() // preserve raw numeric literals in verbatim metadata
	var payload any
	if err := dec.Decode(&payload); err != nil {
		return nil, ErrLlamaShape
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return nil, ErrLlamaShape
	}
	rows := payload
	if m, ok := payload.(map[string]any); ok {
		rows = m["data"]
		if _, ok := rows.([]any); !ok {
			rows = m["models"]
		}
	}
	list, ok := rows.([]any)
	if !ok {
		return nil, ErrLlamaShape
	}
	return list, nil
}

// errLlamaBody maps the shared bounded-body failures onto static llama
// sentinels without copying their allowlists.
func errLlamaBody(err error) error {
	switch err {
	case ErrCatalogTooLarge:
		return ErrLlamaModels
	case ErrCatalogEncoding:
		return ErrLlamaModels
	case ErrCatalogBody:
		return ErrLlamaModels
	default:
		return ErrLlamaModels
	}
}

// seedRetained installs restored per-server retention under the worker's
// existing stateMu, marked UnreachableStale, never Reachable. Only called
// after an accepted restore and before the first probe. Unseeded, the
// first failed probe would see active=false and drop restored routes.
func (w *LlamaWorker) seedRetained(inv router.DiscoveryInventory) {
	w.stateMu.Lock()
	defer w.stateMu.Unlock()
	for name, unit := range inv.Llama {
		cp := make([]router.LlamaEntry, 0, len(unit.Entries))
		for _, e := range unit.Entries {
			ec := router.LlamaEntry{Name: e.Name, Upstream: e.Upstream}
			if e.Aliases != nil {
				ec.Aliases = append([]string(nil), e.Aliases...)
			}
			cp = append(cp, ec)
		}
		w.active[name] = true
		w.retained[name] = cp
	}
}

// CacheAttach sets the persistence owner notified after accepted
// publications. A nil store disables notifications.
func (w *LlamaWorker) CacheAttach(s *CacheStore) {
	w.stateMu.Lock()
	defer w.stateMu.Unlock()
	w.cache = s
}

// Start begins periodic refresh after the startup attempt. It is a no-op
// when RefreshSeconds==0 and idempotent otherwise: a second call while
// started returns without spawning, even after the first loop is canceled.
func (w *LlamaWorker) Start(ctx context.Context) {
	w.stateMu.Lock()
	if w.refresh == 0 || w.started {
		w.stateMu.Unlock()
		return
	}
	select {
	case <-w.stopCh:
		w.stateMu.Unlock()
		return
	default:
	}
	w.started = true
	w.stateMu.Unlock()
	go w.loop(ctx)
}

func (w *LlamaWorker) loop(ctx context.Context) {
	defer close(w.loopDone)
	for {
		delay := w.nextDelay()
		timer := time.NewTimer(time.Duration(delay * float64(time.Second)))
		select {
		case <-w.stopCh:
			timer.Stop()
			return
		case <-ctx.Done():
			timer.Stop()
			return
		case <-timer.C:
		}
		w.RefreshOnce(ctx)
	}
}

// nextDelay computes the wait after the last outcome, in seconds:
// RefreshSeconds on success (or before the first run),
// uniform(ceiling/2, ceiling) after failure with
// ceiling=min(300, 5*2^(n-1)).
func (w *LlamaWorker) nextDelay() float64 {
	w.stateMu.Lock()
	defer w.stateMu.Unlock()
	if w.failures == 0 {
		return w.refresh
	}
	ceil := BackoffCeiling(w.failures)
	return ceil/2 + rand.Float64()*(ceil/2)
}

// Stop is idempotent: it cancels in-flight startup/periodic probes and
// joins the loop and the current attempt before returning, so no
// publication races shutdown. It never touches the registry pointer
// beyond what RefreshOnce already published.
func (w *LlamaWorker) Stop() {
	w.stopOnce.Do(func() { close(w.stopCh) })
	w.stateMu.Lock()
	started := w.started
	w.stateMu.Unlock()
	if started {
		<-w.loopDone
	}
	// Join an in-flight attempt; its request context is already canceled
	// above, so the per-server probe bounds (not the drain bound) release
	// promptly.
	w.attemptMu.Lock()
	w.attemptMu.Unlock()
}

// CloseIdleConnections releases the llama client's idle keep-alive pool
// (readiness probes and shutdown paths).
func (w *LlamaWorker) CloseIdleConnections() {
	w.client.CloseIdleConnections()
}
