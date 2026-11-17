// Package router registry: the immutable-snapshot publication paths for
// catalog and llama routes.
//
// A Registry is built once from validated config (the static seed plus the
// trusted llama-generated provider inventory) and then only ever swaps in
// fully built immutable Snapshots through PublishCatalog/PublishLlama,
// which atomically rebuild from the staged layers. Readers pin one
// Snapshot per request with Current and never observe a half-published
// table. Only the short publish mutex serializes writers; there are no
// locks on the read path.
package router

import (
	"math"
	"sync"
	"sync/atomic"

	"github.com/model-router/model-router-go/internal/config"
	"github.com/model-router/model-router-go/internal/redact"
)

// ResolveFault names the resolve outcome. Callers map faults to ingress
// envelopes; there is no boolean-compat path.
type ResolveFault int

const (
	// Found means the name resolved to a usable route.
	Found ResolveFault = iota
	// DisabledReserved means an explicit (possibly aliased) name is
	// configured but disabled: reserved, never routed, no fallthrough.
	DisabledReserved
	// UnmappedCatalog means the catalog lists the ID but no trusted
	// provider mapping covers it: 404 model_endpoint_unknown.
	UnmappedCatalog
	// NotFound means no explicit, llama, catalog or dynamic route matched.
	NotFound
)

// CatalogEntry is one mapped catalog route in fetch order. Provider names
// a trusted configured provider; the payload never supplies endpoints,
// keys or capabilities. Metadata is the raw row metadata copy.
type CatalogEntry struct {
	Name     string
	Provider string
	Upstream string
	Metadata []byte
}

// LlamaState is the per-server publication state. Reachable (even with a
// valid empty model list) and UnreachableStale activate their generated
// provider; NeverSucceeded never does.
type LlamaState uint8

const (
	// LlamaNeverSucceeded means the server never probed successfully:
	// no provider, no routes.
	LlamaNeverSucceeded LlamaState = iota
	// LlamaReachable means the last probe succeeded: provider active.
	LlamaReachable
	// LlamaUnreachableStale means a later probe failed: the provider
	// stays active with retained routes, excluded only from readiness.
	LlamaUnreachableStale
)

// LlamaEntry is one canonical llama route in fetch order. Aliases are
// candidates published after the server's canonicals; canonical rows win
// within each server, first-wins across servers.
type LlamaEntry struct {
	Name     string
	Upstream string
	Aliases  []string
	Metadata []byte
}

// LlamaServerSnapshot is one server's validated publication: the state
// plus its canonical entries in fetch order. NeverSucceeded requires an
// empty entry list.
type LlamaServerSnapshot struct {
	State   LlamaState
	Entries []LlamaEntry
}

// LlamaLayer is the validated llama publication keyed by generated
// provider name. Keys must reference the registry's trusted
// generated-provider inventory; the registry walks configured server order.
type LlamaLayer struct {
	Servers map[string]LlamaServerSnapshot
}

// Registry holds the current immutable Snapshot. The static seed owns the
// trusted explicit-route and provider state; CommitCatalog/CommitLlama are
// the only live mutation paths and each rebuilds from the staged layers,
// so concurrent catalog and llama publications never lose the other
// source. Failed publications update status while keeping the cached
// layers: routes, wall times and unmapped IDs are retained. RestoreCached
// is the startup-only transactional restore path: it validates both
// layers and swaps them atomically.
type Registry struct {
	static *Snapshot
	mu     sync.Mutex // short publish mutex only
	clock  Clock
	// corpus is the expanded app-owned secret corpus for diagnostic
	// redaction, built once from validated config.
	corpus []string
	// trustedLlama is the config-built generated-provider inventory,
	// copied from trusted config, never from payloads.
	trustedLlama map[string]*config.Provider
	// llamaOrder is the configured server (provider) walk order.
	llamaOrder []string
	// catE/catU/llama are the cached independent route layers.
	catE  []CatalogEntry
	catU  []string
	llama LlamaLayer
	// catAt/catOK and llamaAt are the source-owned wall success times.
	// Catalog has one unit; llama is keyed by trusted provider name.
	catAt   Wall
	catOK   bool
	llamaAt map[string]Wall
	// catEv/llamaAggEv/llamaEv are the staged source status layers.
	catEv      SourceEvent
	llamaAggEv SourceEvent
	llamaEv    map[string]ServerEvent
	// cacheEv is the staged discovery-cache event.
	cacheEv CacheEvent
	// livePublished marks any committed live discovery publication.
	// Restore is startup-only and rejects after this flips. Status-only
	// cache outcomes (missing/invalid/skipped) never set it.
	livePublished bool
	ptr           atomic.Pointer[Snapshot]
}

// NewRegistry builds the static seed from validated config and publishes
// it. It performs no I/O.
func NewRegistry(cfg *config.Config) *Registry {
	return NewRegistryWithClock(cfg, SystemClock{})
}

// NewRegistryWithClock builds the registry with an injected clock for
// hermetic tests. Production uses SystemClock.
func NewRegistryWithClock(cfg *config.Config, clock Clock) *Registry {
	if clock == nil {
		clock = SystemClock{}
	}
	trusted := map[string]*config.Provider{}
	var order []string
	if cfg.Llama != nil {
		trusted = cfg.LlamaProviders()
		order = make([]string, 0, len(cfg.Llama.Servers))
		for _, s := range cfg.Llama.Servers {
			order = append(order, s.Name)
		}
	}
	s := New(cfg)
	r := &Registry{
		static:       s,
		clock:        clock,
		corpus:       redact.ExpandCorpus(config.ConfigSecrets(cfg)),
		trustedLlama: trusted,
		llamaOrder:   order,
		llama:        LlamaLayer{Servers: map[string]LlamaServerSnapshot{}},
		llamaAt:      map[string]Wall{},
		llamaEv:      map[string]ServerEvent{},
		cacheEv:      CacheEvent{Enabled: cfg.DiscoveryCache != nil, Load: initialCacheLoad(cfg)},
	}
	// Pin the seed with zero statuses so Current never returns nil.
	r.ptr.Store(r.buildSeedLocked())
	return r
}

// initialCacheLoad is the pre-restore cache load value.
func initialCacheLoad(cfg *config.Config) string {
	if cfg.DiscoveryCache == nil {
		return "disabled"
	}
	return "missing"
}

// Sanitize redacts one diagnostic string with the registry-owned
// app-secret corpus. Read paths use it for URLs and errors.
func (r *Registry) Sanitize(s string) string {
	return redact.Redact(s, r.corpus)
}

// SanitizeReport recursively sanitizes report keys and values with the
// registry-owned corpus, mirroring Python _sanitize_details.
func (r *Registry) SanitizeReport(v any) any {
	return redact.SanitizeDetails(v, r.corpus)
}

// CacheStatus returns a copy of the registry-owned cache event: the thin
// selector over canonical status, never a mutable mirror.
func (r *Registry) CacheStatus() CacheEvent {
	r.mu.Lock()
	defer r.mu.Unlock()
	return copyCacheEvent(r.cacheEv)
}

// buildSeedLocked rebuilds the seed snapshot with the staged statuses.
// Callers hold mu.
func (r *Registry) buildSeedLocked() *Snapshot {
	snap, err := buildSnapshot(r.static, r.trustedLlama, r.llamaOrder,
		r.catE, r.catU, r.llama,
		r.catEv, r.llamaAggEv, r.llamaEv, r.cacheEv,
		r.catAt, r.catOK, r.llamaAt)
	if err != nil {
		// Seed layers are empty and always build; fall back to static.
		return r.static
	}
	return snap
}

// Current pins the latest complete Snapshot for one request. It never
// returns nil: the constructor stores the static seed before sharing.
func (r *Registry) Current() *Snapshot {
	if s := r.ptr.Load(); s != nil {
		return s
	}
	return r.static
}

// CommitCatalog stages one catalog attempt and swaps one complete snapshot.
// Success (non-nil) validates and stages entries/unmapped plus the wall
// time; failure (nil) keeps routes, wall times and unmapped IDs while
// updating status. Both publish atomically under the publish mutex.
func (r *Registry) CommitCatalog(attempt CatalogAttempt) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	stagedE := r.catE
	stagedU := r.catU
	catAt, catOK := r.catAt, r.catOK
	if attempt.Success != nil {
		stagedE = copyCatalogEntries(attempt.Success.Entries)
		stagedU = append([]string(nil), attempt.Success.Unmapped...)
		catAt, catOK = attempt.Success.Wall, true
	}
	snap, err := buildSnapshot(r.static, r.trustedLlama, r.llamaOrder, stagedE, stagedU, r.llama,
		attempt.Event, r.llamaAggEv, r.llamaEv, r.cacheEv, catAt, catOK, r.llamaAt)
	if err != nil {
		return err
	}
	if attempt.Success != nil {
		r.catE, r.catU = stagedE, stagedU
		r.catAt, r.catOK = catAt, catOK
	}
	r.catEv = copySourceEvent(attempt.Event)
	r.livePublished = true
	r.ptr.Store(snap)
	return nil
}

// CommitLlama stages one complete fleet attempt and swaps one complete
// snapshot. The layer carries every configured server; reachable servers
// advance to the fleet wall time while stale servers retain theirs. A
// partial fleet (some servers up, some down) publishes routes, aggregate
// status and per-server facts in one publication. Failures retain prior
// per-server times; only the status changes.
func (r *Registry) CommitLlama(attempt LlamaAttempt) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	staged := copyLlamaLayer(attempt.Layer)
	if err := checkLlamaLayer(staged, r.trustedLlama); err != nil {
		return err
	}
	nextAt := make(map[string]Wall, len(r.llamaAt)+len(staged.Servers))
	for k, v := range r.llamaAt {
		nextAt[k] = v
	}
	for name, s := range staged.Servers {
		switch s.State {
		case LlamaReachable:
			nextAt[name] = attempt.AtWall
		case LlamaUnreachableStale:
			// Retain the original time; a stale unit without a prior
			// time carries none (restores always supply one).
			if _, ok := nextAt[name]; !ok {
				delete(nextAt, name)
			}
		default:
			delete(nextAt, name)
		}
	}
	// Absent servers are inactive and carry no time.
	for name := range nextAt {
		if _, ok := staged.Servers[name]; !ok {
			delete(nextAt, name)
		} else if staged.Servers[name].State == LlamaNeverSucceeded {
			delete(nextAt, name)
		}
	}
	snap, err := buildSnapshot(r.static, r.trustedLlama, r.llamaOrder, r.catE, r.catU, staged,
		r.catEv, attempt.Aggregate, attempt.Servers, r.cacheEv, r.catAt, r.catOK, nextAt)
	if err != nil {
		return err
	}
	r.llama = staged
	r.llamaAt = nextAt
	r.llamaAggEv = copySourceEvent(attempt.Aggregate)
	r.llamaEv = copyServerEvents(attempt.Servers)
	r.livePublished = true
	r.ptr.Store(snap)
	return nil
}

func copyWallTimes(in map[string]Wall) map[string]Wall {
	out := make(map[string]Wall, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}

// checkLlamaLayer rejects unknown providers, unknown states and malformed
// entries before any build. Collision skipping is not fatal and happens
// at build time.
func checkLlamaLayer(layer LlamaLayer, trusted map[string]*config.Provider) error {
	for name, snap := range layer.Servers {
		if trusted[name] == nil {
			return errLlamaEntry("llama layer: unknown provider")
		}
		if snap.State != LlamaNeverSucceeded && snap.State != LlamaReachable &&
			snap.State != LlamaUnreachableStale {
			return errLlamaEntry("llama layer: unknown server state")
		}
		if snap.State == LlamaNeverSucceeded && len(snap.Entries) > 0 {
			return errLlamaEntry("llama layer: unreached server must publish no entries")
		}
		for _, e := range snap.Entries {
			if e.Name == "" || e.Upstream == "" {
				return errLlamaEntry("llama layer: entry with empty name or upstream")
			}
		}
	}
	return nil
}

// buildSnapshot stages a complete immutable Snapshot from the static seed
// plus both layers and the staged statuses. It copies everything it keeps:
// callers cannot mutate the result through the inputs afterwards. Alias
// totals, provider activation and wall-time copies are pinned here so one
// request derives readiness and diagnostics from one snapshot alone.
func buildSnapshot(static *Snapshot, trusted map[string]*config.Provider, order []string,
	catE []CatalogEntry, catU []string, layer LlamaLayer,
	catEv SourceEvent, llamaAggEv SourceEvent, llamaEv map[string]ServerEvent, cacheEv CacheEvent,
	catAt Wall, catOK bool, llamaAt map[string]Wall) (*Snapshot, error) {
	s := &Snapshot{
		index:           make(map[string]int, len(static.index)),
		providers:       make(map[string]*config.Provider, len(static.providers)+len(trusted)),
		models:          make([]config.Model, 0, len(static.models)),
		allowDynamic:    static.allowDynamic,
		llamaIndex:      map[string]int{},
		unreachable:     map[string]struct{}{},
		catalogIndex:    map[string]int{},
		unmapped:        map[string]struct{}{},
		cat:             copySourceEvent(catEv),
		llamaAgg:        copySourceEvent(llamaAggEv),
		llamaServers:    copyServerEvents(llamaEv),
		llamaProviders:  map[string]struct{}{},
		cache:           copyCacheEvent(cacheEv),
		explicitAliases: map[string]int{},
		llamaAliases:    map[string]int{},
		catAt:           catAt,
		catOK:           catOK,
		llamaAt:         copyWallTimes(llamaAt),
	}
	for k, v := range static.index {
		s.index[k] = v
	}
	for name, p := range static.providers {
		s.providers[name] = copyProvider(p)
	}
	for _, m := range static.models {
		cp := copyModel(m)
		pos := len(s.models)
		s.models = append(s.models, cp)
		s.index[cp.Name] = pos
		for _, a := range cp.Aliases {
			s.index[a] = pos
		}
		if !cp.Disabled {
			s.explicitAliases[cp.Provider] += len(cp.Aliases)
		}
	}
	// Activate llama providers in configured order: reachable and stale
	// both activate (stale is excluded from readiness only); never-succeeded
	// servers (or servers absent from the layer) contribute nothing.
	active := map[string]bool{}
	for _, name := range order {
		snap, ok := layer.Servers[name]
		if !ok || snap.State == LlamaNeverSucceeded {
			continue
		}
		p, known := trusted[name]
		if !known {
			return nil, errLlamaEntry("llama layer: unknown provider")
		}
		s.providers[name] = copyProvider(p)
		active[name] = true
		s.llamaProviders[name] = struct{}{}
		if snap.State == LlamaUnreachableStale {
			s.unreachable[name] = struct{}{}
		}
	}
	// Walk configured server order, each server's canonicals then aliases.
	seen := map[string]struct{}{}
	for _, name := range order {
		if !active[name] {
			continue
		}
		snap := layer.Servers[name]
		// Only the exact rows accepted in this pass may contribute aliases.
		// A name alone cannot distinguish a winning row from a duplicate
		// canonical or a row shadowed by an earlier server's alias.
		publishedRows := map[int]int{}
		for row, e := range snap.Entries {
			if _, reserved := s.index[e.Name]; reserved {
				continue // explicit (even disabled) reserves the name
			}
			if _, dup := seen[e.Name]; dup {
				continue // first wins across servers
			}
			m := config.Model{Name: e.Name, Provider: name, Upstream: e.Upstream}
			if len(e.Metadata) > 0 {
				m.Metadata = append([]byte(nil), e.Metadata...)
			}
			publishedRows[row] = len(s.llama)
			seen[e.Name] = struct{}{}
			s.llamaIndex[e.Name] = len(s.llama)
			s.llama = append(s.llama, m)
		}
		for row, e := range snap.Entries {
			pos, published := publishedRows[row]
			if !published {
				continue // a filtered canonical publishes no aliases
			}
			for _, alias := range e.Aliases {
				if alias == "" {
					continue
				}
				if _, reserved := s.index[alias]; reserved {
					continue
				}
				if _, dup := seen[alias]; dup {
					continue
				}
				seen[alias] = struct{}{}
				s.llamaIndex[alias] = pos
				s.llamaAliases[name]++
			}
		}
	}
	// Catalog below llama: explicit wins, llama wins over catalog.
	seenCat := map[string]int{}
	for _, e := range catE {
		if e.Name == "" {
			return nil, errCatalogEntry("catalog entry: empty model name")
		}
		if _, known := s.providers[e.Provider]; !known {
			return nil, errCatalogEntry("catalog entry: unknown provider")
		}
		if _, reserved := s.index[e.Name]; reserved {
			continue // explicit (even disabled) reserves the name
		}
		if _, dup := seen[e.Name]; dup {
			continue // llama (canonical or alias) reserves the name
		}
		m := config.Model{Name: e.Name, Provider: e.Provider, Upstream: e.Upstream}
		if len(e.Metadata) > 0 {
			m.Metadata = append([]byte(nil), e.Metadata...)
		}
		if prev, dup := seenCat[e.Name]; dup {
			s.catalog[prev] = m // last value wins, first position kept
			continue
		}
		seenCat[e.Name] = len(s.catalog)
		s.catalogIndex[e.Name] = len(s.catalog)
		s.catalog = append(s.catalog, m)
	}
	for _, id := range catU {
		if id == "" {
			continue
		}
		if _, reserved := s.index[id]; reserved {
			continue
		}
		if _, dup := seen[id]; dup {
			continue
		}
		if _, dup := seenCat[id]; dup {
			continue
		}
		s.unmapped[id] = struct{}{}
	}
	return s, nil
}

func copyCatalogEntries(entries []CatalogEntry) []CatalogEntry {
	out := make([]CatalogEntry, 0, len(entries))
	for _, e := range entries {
		cp := e
		if e.Metadata != nil {
			cp.Metadata = append([]byte(nil), e.Metadata...)
		}
		out = append(out, cp)
	}
	return out
}

func copyLlamaLayer(layer LlamaLayer) LlamaLayer {
	out := LlamaLayer{Servers: make(map[string]LlamaServerSnapshot, len(layer.Servers))}
	for name, snap := range layer.Servers {
		cp := LlamaServerSnapshot{State: snap.State}
		for _, e := range snap.Entries {
			ec := LlamaEntry{Name: e.Name, Upstream: e.Upstream}
			if e.Aliases != nil {
				ec.Aliases = append([]string(nil), e.Aliases...)
			}
			if e.Metadata != nil {
				ec.Metadata = append([]byte(nil), e.Metadata...)
			}
			cp.Entries = append(cp.Entries, ec)
		}
		out.Servers[name] = cp
	}
	return out
}

// CatalogInventory is one validated catalog unit: staged entries plus the
// original wall success time. A nil Catalog means never succeeded.
type CatalogInventory struct {
	Entries     []CatalogEntry
	SucceededAt Wall
}

// LlamaInventory is one validated per-server llama unit: staged entries
// plus the original wall success time.
type LlamaInventory struct {
	Entries     []LlamaEntry
	SucceededAt Wall
}

// DiscoveryInventory is the coherent staged source pair for restore and
// save. Catalog is nil when never succeeded; Llama is keyed by trusted
// provider name and holds only restored servers.
type DiscoveryInventory struct {
	Catalog *CatalogInventory
	Llama   map[string]LlamaInventory
}

// ExportDiscovery returns deep copies of the staged source layers plus
// their original wall success times, copied under the short publish mutex.
// It never reads Snapshot.Models(): the public list merges servers, drops
// hidden per-server routes, aliases and collision detail, and carries no
// timestamps. Saves use the exported times verbatim and never advance TTL.
func (r *Registry) ExportDiscovery() DiscoveryInventory {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := DiscoveryInventory{Llama: map[string]LlamaInventory{}}
	if r.catOK {
		out.Catalog = &CatalogInventory{
			Entries:     copyCatalogEntries(r.catE),
			SucceededAt: r.catAt,
		}
	}
	for name, at := range r.llamaAt {
		snap, ok := r.llama.Servers[name]
		if !ok || snap.State == LlamaNeverSucceeded {
			continue
		}
		cp := make([]LlamaEntry, 0, len(snap.Entries))
		for _, e := range snap.Entries {
			ec := LlamaEntry{Name: e.Name, Upstream: e.Upstream}
			if e.Aliases != nil {
				ec.Aliases = append([]string(nil), e.Aliases...)
			}
			if e.Metadata != nil {
				ec.Metadata = append([]byte(nil), e.Metadata...)
			}
			cp = append(cp, ec)
		}
		out.Llama[name] = LlamaInventory{Entries: cp, SucceededAt: at}
	}
	return out
}

// RestoreCached validates both layers, runs one build and only then
// assigns the staged layers, cached facts, per-layer success times and
// snapshot pointer together under the publish mutex. It is startup-only:
// it rejects if any live discovery publication already committed. Any
// validation or build failure leaves the pointer and both staged layers
// unchanged. The cache load derives loaded (any valid unexpired unit,
// even with zero rows) versus empty (no units); expired info is absent.
// Cache-enabled restores go through RestoreCachedWithStatus so the expired
// count publishes atomically with the routes.
func (r *Registry) RestoreCached(inv DiscoveryInventory) error {
	load := "empty"
	if inv.Catalog != nil || len(inv.Llama) > 0 {
		load = "loaded"
	}
	return r.restoreLocked(inv, load, nil)
}

// RestoreCachedWithStatus is the CacheStore restore path: one atomic
// publication of routes, cached facts, wall times and the cache event
// including the expired-source count. Missing/invalid outcomes must use
// NoteCacheStatus instead: they are status-only and never set
// livePublished.
func (r *Registry) RestoreCachedWithStatus(inv DiscoveryInventory, load string, expired *int) error {
	return r.restoreLocked(inv, load, expired)
}

func (r *Registry) restoreLocked(inv DiscoveryInventory, load string, expired *int) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.livePublished {
		return errCatalogEntry("discovery restore: live publication already committed")
	}
	var stagedE []CatalogEntry
	var stagedU []string
	var catAt Wall
	var catOK bool
	if inv.Catalog != nil {
		if !finiteWall(float64(inv.Catalog.SucceededAt)) {
			return errCatalogEntry("discovery restore: invalid catalog time")
		}
		stagedE = copyCatalogEntries(inv.Catalog.Entries)
		catAt, catOK = inv.Catalog.SucceededAt, true
		for _, e := range stagedE {
			if e.Name == "" || e.Upstream == "" {
				return errCatalogEntry("discovery restore: invalid catalog entry")
			}
		}
	}
	staged := LlamaLayer{Servers: map[string]LlamaServerSnapshot{}}
	nextAt := map[string]Wall{}
	if inv.Llama != nil {
		for name, unit := range inv.Llama {
			if r.trustedLlama[name] == nil {
				return errLlamaEntry("discovery restore: unknown provider")
			}
			if !finiteWall(float64(unit.SucceededAt)) {
				return errLlamaEntry("discovery restore: invalid llama time")
			}
			cp := make([]LlamaEntry, 0, len(unit.Entries))
			for _, e := range unit.Entries {
				if e.Name == "" || e.Upstream == "" {
					return errLlamaEntry("discovery restore: invalid llama entry")
				}
				ec := LlamaEntry{Name: e.Name, Upstream: e.Upstream}
				if e.Aliases != nil {
					ec.Aliases = append([]string(nil), e.Aliases...)
				}
				if e.Metadata != nil {
					ec.Metadata = append([]byte(nil), e.Metadata...)
				}
				cp = append(cp, ec)
			}
			staged.Servers[name] = LlamaServerSnapshot{State: LlamaUnreachableStale, Entries: cp}
			nextAt[name] = unit.SucceededAt
		}
	}
	// Fill configured but unrestored servers as never-succeeded so the
	// build sees a complete layer.
	for _, name := range r.llamaOrder {
		if _, ok := staged.Servers[name]; !ok {
			staged.Servers[name] = LlamaServerSnapshot{State: LlamaNeverSucceeded}
		}
	}
	if err := checkLlamaLayer(staged, r.trustedLlama); err != nil {
		return err
	}
	// One clock read maps every wall age onto mono: catalog mono success
	// is nowMono-(wall-at); the llama aggregate stays unknown even with
	// cached per-server times.
	now := r.clock.Sample()
	const cachedErr = "cached discovery; live availability unverified"
	var catEv SourceEvent
	if catOK {
		ms := now.Mono - Mono(float64(now.Wall)-float64(catAt))
		catEv = SourceEvent{LastSuccess: &ms, Failures: 0, Err: cachedErr, Cached: true}
	}
	llamaEv := map[string]ServerEvent{}
	for name, at := range nextAt {
		ms := now.Mono - Mono(float64(now.Wall)-float64(at))
		n := len(staged.Servers[name].Entries)
		var u string
		if p := r.trustedLlama[name]; p != nil {
			u = p.BaseURL
		}
		llamaEv[name] = ServerEvent{URL: u, Models: n,
			SourceEvent: SourceEvent{LastSuccess: &ms, Failures: 0, Err: cachedErr, Cached: true}}
	}
	var llamaAggEv SourceEvent
	if len(nextAt) > 0 {
		llamaAggEv = SourceEvent{Err: cachedErr}
	}
	cacheEv := CacheEvent{Load: load, Expired: expired, Enabled: r.cacheEv.Enabled}
	snap, err := buildSnapshot(r.static, r.trustedLlama, r.llamaOrder, stagedE, stagedU, staged,
		catEv, llamaAggEv, llamaEv, cacheEv, catAt, catOK, nextAt)
	if err != nil {
		return err
	}
	r.catE, r.catU = stagedE, stagedU
	r.catAt, r.catOK = catAt, catOK
	r.llama = staged
	r.llamaAt = nextAt
	r.catEv = catEv
	r.llamaAggEv = llamaAggEv
	r.llamaEv = llamaEv
	r.cacheEv = cacheEv
	r.ptr.Store(snap)
	return nil
}

// NoteCacheStatus publishes a status-only cache outcome (missing, invalid,
// incompatible, configuration_changed, disabled, skipped): routes, source
// layers and wall times are untouched and livePublished never flips, so a
// later valid-startup-restore guard still works. A canceled restore may
// publish only this skipped status; it never restores routes.
func (r *Registry) NoteCacheStatus(load string, expired *int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.cacheEv = CacheEvent{Load: load, Expired: expired, Enabled: r.cacheEv.Enabled,
		WriteErr: r.cacheEv.WriteErr}
	r.ptr.Store(r.buildSeedLocked())
}

// NoteCacheWriteErr records an async cache write outcome, preserving
// source layers, wall times and the expired-sources presence. A nil error
// clears the write error.
func (r *Registry) NoteCacheWriteErr(err *string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.cacheEv = CacheEvent{Load: r.cacheEv.Load, Expired: r.cacheEv.Expired,
		Enabled: r.cacheEv.Enabled, WriteErr: err}
	r.ptr.Store(r.buildSeedLocked())
}

// NoteLlamaFailure records a rejected fleet publication without touching
// routes or wall times: the attempted layer was invalid, so only the
// aggregate status and per-server facts update. Current layers always
// rebuild, so this never fails.
func (r *Registry) NoteLlamaFailure(agg SourceEvent, servers map[string]ServerEvent) {
	r.mu.Lock()
	defer r.mu.Unlock()
	snap, err := buildSnapshot(r.static, r.trustedLlama, r.llamaOrder, r.catE, r.catU, r.llama,
		r.catEv, agg, servers, r.cacheEv, r.catAt, r.catOK, r.llamaAt)
	if err != nil {
		return
	}
	r.llamaAggEv = copySourceEvent(agg)
	r.llamaEv = copyServerEvents(servers)
	r.livePublished = true
	r.ptr.Store(snap)
}

// CatalogEvent returns a copy of the staged catalog source event.
func (r *Registry) CatalogEvent() SourceEvent {
	return copySourceEvent(r.Current().cat)
}

// LlamaAggregate returns a copy of the staged llama aggregate event.
func (r *Registry) LlamaAggregate() SourceEvent {
	return copySourceEvent(r.Current().llamaAgg)
}

// ServerEvents returns a copy of the staged per-server facts.
func (r *Registry) ServerEvents() map[string]ServerEvent {
	return copyServerEvents(r.Current().llamaServers)
}

// LlamaOrder returns the configured server walk order.
func (r *Registry) LlamaOrder() []string {
	return append([]string(nil), r.llamaOrder...)
}

// Clock returns the registry-owned injectable clock.
func (r *Registry) Clock() Clock {
	return r.clock
}

func finiteWall(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v >= 0
}

// NewWithCatalog builds a new immutable Snapshot from a static seed plus
// catalog entries in fetch order. Providers and explicit routes are
// deep-copied from the seed; callers cannot mutate the result through the
// inputs. Unknown entry providers are a validation error. Llama layers are
// empty here; use CommitLlama on a Registry for the merged build.
func NewWithCatalog(static *Snapshot, entries []CatalogEntry, unmapped []string) (*Snapshot, error) {
	return buildSnapshot(static, nil, nil, copyCatalogEntries(entries),
		append([]string(nil), unmapped...), LlamaLayer{Servers: map[string]LlamaServerSnapshot{}},
		SourceEvent{}, SourceEvent{}, map[string]ServerEvent{}, CacheEvent{}, 0, false, map[string]Wall{})
}

// catalogEntryError is a static validation failure: it never carries the
// entry name or provider, so ordinary logs stay value-free.
type catalogEntryError struct{ msg string }

func (e *catalogEntryError) Error() string { return e.msg }

func errCatalogEntry(msg string) error { return &catalogEntryError{msg} }

func errLlamaEntry(msg string) error { return &catalogEntryError{msg} }
