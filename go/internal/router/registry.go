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
// trusted explicit-route and provider state; PublishCatalog/PublishLlama
// are the only live mutation paths and each rebuilds from the staged
// layers, so concurrent catalog and llama publications never lose the other
// source. Failed publications change neither the cached layers nor the
// pinned pointer. RestoreCached is the startup-only transactional restore
// path: it validates both layers and swaps them atomically.
type Registry struct {
	static *Snapshot
	mu     sync.Mutex // short publish mutex only
	// trustedLlama is the config-built generated-provider inventory,
	// copied from trusted config, never from payloads.
	trustedLlama map[string]*config.Provider
	// llamaOrder is the configured server (provider) walk order.
	llamaOrder []string
	// catE/catU/llama are the cached independent layers.
	catE  []CatalogEntry
	catU  []string
	llama LlamaLayer
	// catAt/catOK and llamaAt are the source-owned wall success times.
	// Catalog has one unit; llama is keyed by trusted provider name.
	catAt   float64
	catOK   bool
	llamaAt map[string]float64
	// livePublished marks any committed live discovery publication.
	// Restore is startup-only and rejects after this flips.
	livePublished bool
	ptr           atomic.Pointer[Snapshot]
}

// NewRegistry builds the static seed from validated config and publishes
// it. It performs no I/O.
func NewRegistry(cfg *config.Config) *Registry {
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
		trustedLlama: trusted,
		llamaOrder:   order,
		llama:        LlamaLayer{Servers: map[string]LlamaServerSnapshot{}},
		llamaAt:      map[string]float64{},
	}
	r.ptr.Store(s)
	return r
}

// Current pins the latest complete Snapshot for one request. It never
// returns nil: the constructor stores the static seed before sharing.
func (r *Registry) Current() *Snapshot {
	if s := r.ptr.Load(); s != nil {
		return s
	}
	return r.static
}

// PublishCatalog validates the mapped entries against the trusted static
// providers and atomically publishes a new complete Snapshot rebuilt with
// the cached llama layer. On validation failure nothing is published.
// Entries in fetch order keep first position on duplicates (last value
// wins); entries colliding with explicit names/aliases (including
// disabled ones) or published llama routes are dropped: explicit routes
// reserve those names and llama wins over catalog. successAt is the live
// probe completion wall time and replaces the catalog unit time; failures
// retain the previous time by publishing nothing.
func (r *Registry) PublishCatalog(entries []CatalogEntry, unmapped []string, successAt float64) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	stagedE := copyCatalogEntries(entries)
	stagedU := append([]string(nil), unmapped...)
	snap, err := buildSnapshot(r.static, r.trustedLlama, r.llamaOrder, stagedE, stagedU, r.llama)
	if err != nil {
		return err
	}
	r.catE, r.catU = stagedE, stagedU
	r.catAt, r.catOK = successAt, true
	r.livePublished = true
	r.ptr.Store(snap)
	return nil
}

// PublishLlama validates one llama layer against the trusted
// generated-provider inventory and atomically publishes a new complete
// Snapshot rebuilt with the cached catalog layer. Unknown providers or
// states reject the whole layer; explicit collisions are skipped, not
// fatal; aliases cannot claim a filtered canonical. Only after a
// successful build are the cached layer and the pointer assigned: failed
// publications change neither. successAt is the live fleet completion wall
// time: only reachable servers advance to it; stale servers keep their
// original times; never-succeeded or absent servers carry no time.
func (r *Registry) PublishLlama(layer LlamaLayer, successAt float64) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	staged := copyLlamaLayer(layer)
	if err := checkLlamaLayer(staged, r.trustedLlama); err != nil {
		return err
	}
	snap, err := buildSnapshot(r.static, r.trustedLlama, r.llamaOrder, r.catE, r.catU, staged)
	if err != nil {
		return err
	}
	nextAt := make(map[string]float64, len(r.llamaAt)+len(staged.Servers))
	for k, v := range r.llamaAt {
		nextAt[k] = v
	}
	for name, s := range staged.Servers {
		switch s.State {
		case LlamaReachable:
			nextAt[name] = successAt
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
	r.llama = staged
	r.llamaAt = nextAt
	r.livePublished = true
	r.ptr.Store(snap)
	return nil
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
// plus both layers. It copies everything it keeps: callers cannot mutate
// the result through the inputs afterwards.
func buildSnapshot(static *Snapshot, trusted map[string]*config.Provider, order []string,
	catE []CatalogEntry, catU []string, layer LlamaLayer) (*Snapshot, error) {
	s := &Snapshot{
		index:        make(map[string]int, len(static.index)),
		providers:    make(map[string]*config.Provider, len(static.providers)+len(trusted)),
		models:       make([]config.Model, 0, len(static.models)),
		allowDynamic: static.allowDynamic,
		llamaIndex:   map[string]int{},
		unreachable:  map[string]struct{}{},
		catalogIndex: map[string]int{},
		unmapped:     map[string]struct{}{},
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
	SucceededAt float64
}

// LlamaInventory is one validated per-server llama unit: staged entries
// plus the original wall success time.
type LlamaInventory struct {
	Entries     []LlamaEntry
	SucceededAt float64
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
// assigns the staged layers, per-layer success times and snapshot pointer
// together under the publish mutex. It is startup-only: it rejects if any
// live discovery publication already committed. Any validation or build
// failure leaves the pointer and both staged layers unchanged.
func (r *Registry) RestoreCached(inv DiscoveryInventory) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.livePublished {
		return errCatalogEntry("discovery restore: live publication already committed")
	}
	var stagedE []CatalogEntry
	var stagedU []string
	var catAt float64
	var catOK bool
	if inv.Catalog != nil {
		if !finiteWall(inv.Catalog.SucceededAt) {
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
	nextAt := map[string]float64{}
	if inv.Llama != nil {
		for name, unit := range inv.Llama {
			if r.trustedLlama[name] == nil {
				return errLlamaEntry("discovery restore: unknown provider")
			}
			if !finiteWall(unit.SucceededAt) {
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
	snap, err := buildSnapshot(r.static, r.trustedLlama, r.llamaOrder, stagedE, stagedU, staged)
	if err != nil {
		return err
	}
	r.catE, r.catU = stagedE, stagedU
	r.catAt, r.catOK = catAt, catOK
	r.llama = staged
	r.llamaAt = nextAt
	r.ptr.Store(snap)
	return nil
}

func finiteWall(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v >= 0
}

// NewWithCatalog builds a new immutable Snapshot from a static seed plus
// catalog entries in fetch order. Providers and explicit routes are
// deep-copied from the seed; callers cannot mutate the result through the
// inputs. Unknown entry providers are a validation error. Llama layers are
// empty here; use PublishLlama on a Registry for the merged build.
func NewWithCatalog(static *Snapshot, entries []CatalogEntry, unmapped []string) (*Snapshot, error) {
	return buildSnapshot(static, nil, nil, copyCatalogEntries(entries),
		append([]string(nil), unmapped...), LlamaLayer{Servers: map[string]LlamaServerSnapshot{}})
}

// catalogEntryError is a static validation failure: it never carries the
// entry name or provider, so ordinary logs stay value-free.
type catalogEntryError struct{ msg string }

func (e *catalogEntryError) Error() string { return e.msg }

func errCatalogEntry(msg string) error { return &catalogEntryError{msg} }

func errLlamaEntry(msg string) error { return &catalogEntryError{msg} }
