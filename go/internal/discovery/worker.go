// Catalog refresh worker: single-attempt TryLock, startup inventory,
// scheduled success/failure backoff, stale retention and idempotent
// shutdown. The worker owns the only catalog publication path.
package discovery

import (
	"context"
	"log"
	"math"
	"math/rand"
	"net/http"
	"sync"
	"time"

	"github.com/model-router/model-router-go/internal/config"
	"github.com/model-router/model-router-go/internal/router"
)

// Backoff bounds (adopted from the compat doc, not the [retry]
// generation policy): base 5s, max 300s.
const (
	backoffBase = 5.0
	backoffMax  = 300.0
)

// BackoffCeiling is the jitter ceiling for consecutive failure count n
// (n>=1): min(300, 5*2^(n-1)). The scheduled delay draws uniform from
// [ceiling/2, ceiling].
func BackoffCeiling(n int) float64 {
	if n < 1 {
		n = 1
	}
	shift := n - 1
	if shift > 16 {
		shift = 16
	}
	return math.Min(backoffMax, backoffBase*math.Pow(2, float64(shift)))
}

// Worker refreshes one Registry from one [catalog] table. Static
// providers are read-only and never mutated; per-request network
// discovery never happens (read paths serve the cached snapshot).
type Worker struct {
	cat       *config.Catalog
	providers map[string]*config.Provider
	reg       *router.Registry
	client    *http.Client

	attemptMu sync.Mutex // TryLock: overlapping refreshes return immediately
	stateMu   sync.Mutex
	failures  int
	lastErr   string // static sentinel text only, value-free
	models    int    // last published counts, for static log lines
	unmapped  int
	cache     *CacheStore

	stopCh   chan struct{}
	stopOnce sync.Once
	loopDone chan struct{}
	started  bool // one periodic-loop lifetime; canceled loops cannot restart
}

// NewCatalogWorker builds the worker. It performs no I/O; the
// composition root owns the first bounded RefreshOnce.
func NewCatalogWorker(cat *config.Catalog, providers map[string]*config.Provider, reg *router.Registry) *Worker {
	return &Worker{
		cat:       cat,
		providers: providers,
		reg:       reg,
		client:    fetchClient(time.Duration(cat.Timeout * float64(time.Second))),
		stopCh:    make(chan struct{}),
		loopDone:  make(chan struct{}),
	}
}

// Failures reports consecutive failures (for tests and future status).
func (w *Worker) Failures() int {
	w.stateMu.Lock()
	defer w.stateMu.Unlock()
	return w.failures
}

// LastError returns the static failure reason, or "" when healthy.
func (w *Worker) LastError() string {
	w.stateMu.Lock()
	defer w.stateMu.Unlock()
	return w.lastErr
}

// RefreshOnce performs a single attempt. Overlapping calls return
// immediately, even forced ones (matching Python). On success it
// publishes a new complete Snapshot; on failure it retains stale routes
// and records sanitized static state only. A valid empty catalog
// replaces: emptiness is success, staleness is not.
func (w *Worker) RefreshOnce(ctx context.Context) {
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

	entries, unmapped, err := FetchMapped(reqCtx, w.client, w.cat, w.providers)
	w.stateMu.Lock()
	defer w.stateMu.Unlock()
	select {
	case <-w.stopCh:
		return
	default:
	}
	if err != nil {
		w.failures++
		w.lastErr = err.Error()
		log.Printf("catalog refresh failed: %v (models=%d unmapped=%d failures=%d)",
			err, w.models, w.unmapped, w.failures)
		return
	}
	if perr := w.reg.PublishCatalog(entries, unmapped, wallNow()); perr != nil {
		w.failures++
		w.lastErr = perr.Error()
		log.Printf("catalog refresh failed: %v (models=%d unmapped=%d failures=%d)",
			perr, w.models, w.unmapped, w.failures)
		return
	}
	w.failures = 0
	w.lastErr = ""
	w.models, w.unmapped = len(entries), len(unmapped)
	// Notify outside registry locks: NotifyDirty only does a non-blocking
	// coalesced channel send and performs no I/O itself.
	if w.cache != nil {
		w.cache.NotifyDirty()
	}
	log.Printf("catalog refresh succeeded (models=%d unmapped=%d)", len(entries), len(unmapped))
}

// CacheAttach sets the persistence owner notified after accepted
// publications. A nil store disables notifications.
func (w *Worker) CacheAttach(s *CacheStore) {
	w.stateMu.Lock()
	defer w.stateMu.Unlock()
	w.cache = s
}

// Start begins periodic refresh after the startup attempt. It is a no-op
// when RefreshSeconds==0 and idempotent otherwise: a second call while
// started returns without spawning, even after the first loop is canceled.
func (w *Worker) Start(ctx context.Context) {
	w.stateMu.Lock()
	if w.cat.RefreshSeconds == 0 || w.started {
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

func (w *Worker) loop(ctx context.Context) {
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
func (w *Worker) nextDelay() float64 {
	w.stateMu.Lock()
	defer w.stateMu.Unlock()
	if w.failures == 0 {
		return w.cat.RefreshSeconds
	}
	ceil := BackoffCeiling(w.failures)
	return ceil/2 + rand.Float64()*(ceil/2)
}

// Stop is idempotent: it cancels in-flight startup/periodic probes and
// joins the loop and the current attempt before returning, so no
// publication races shutdown. It never touches the registry pointer
// beyond what RefreshOnce already published.
func (w *Worker) Stop() {
	w.stopOnce.Do(func() { close(w.stopCh) })
	w.stateMu.Lock()
	started := w.started
	w.stateMu.Unlock()
	if started {
		<-w.loopDone
	}
	// Join an in-flight attempt; its request context is already canceled
	// above, so the client bound (not the drain bound) releases promptly.
	w.attemptMu.Lock()
	w.attemptMu.Unlock()
}

// CloseIdleConnections releases the catalog client's idle keep-alive
// pool (readiness probes and shutdown paths).
func (w *Worker) CloseIdleConnections() {
	w.client.CloseIdleConnections()
}
