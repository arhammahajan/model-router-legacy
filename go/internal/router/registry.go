// Package router registry: the single immutable-snapshot publication path
// for catalog routes.
//
// A Registry is built once from validated config (the static seed) and
// then only ever grows catalog entries through PublishCatalog, which
// atomically swaps in a fully built immutable Snapshot. Readers pin one
// Snapshot per request with Current and never observe a half-published
// table. No locks on the read path.
package router

import (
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
	// NotFound means no explicit, catalog or dynamic route matched.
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

// Registry holds the current immutable Snapshot. The static seed owns the
// trusted provider and explicit-route state; PublishCatalog is the only
// mutation path and it rebuilds from that seed, so callers can never
// replace provider or explicit-route state.
type Registry struct {
	static *Snapshot
	ptr    atomic.Pointer[Snapshot]
}

// NewRegistry builds the static seed from validated config and publishes
// it. It performs no I/O.
func NewRegistry(cfg *config.Config) *Registry {
	s := New(cfg)
	r := &Registry{static: s}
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
// providers and atomically publishes a new complete Snapshot built from
// the static seed. On validation failure nothing is published. Entries in
// fetch order keep first position on duplicates (last value wins);
// entries colliding with explicit names/aliases (including disabled ones)
// are dropped: explicit routes reserve those names.
func (r *Registry) PublishCatalog(entries []CatalogEntry, unmapped []string) error {
	snap, err := NewWithCatalog(r.static, entries, unmapped)
	if err != nil {
		return err
	}
	r.ptr.Store(snap)
	return nil
}

// NewWithCatalog builds a new immutable Snapshot from a static seed plus
// catalog entries in fetch order. Providers and explicit routes are
// deep-copied from the seed; callers cannot mutate the result through the
// inputs. Unknown entry providers are a validation error.
//
// Intentional delta from the contract sketch: the constructor returns an
// error instead of publishing invalid provider references.
func NewWithCatalog(static *Snapshot, entries []CatalogEntry, unmapped []string) (*Snapshot, error) {
	s := &Snapshot{
		index:        make(map[string]int, len(static.index)),
		providers:    make(map[string]*config.Provider, len(static.providers)),
		models:       make([]config.Model, len(static.models)),
		allowDynamic: static.allowDynamic,
		usable:       static.usable,
		catalogIndex: map[string]int{},
		unmapped:     map[string]struct{}{},
	}
	for k, v := range static.index {
		s.index[k] = v
	}
	for name, p := range static.providers {
		s.providers[name] = copyProvider(p)
	}
	copy(s.models, static.models)
	// Repair the model slice aliasing: copyModel each entry so the new
	// snapshot shares no backing arrays with the seed.
	for i := range s.models {
		s.models[i] = copyModel(static.models[i])
	}
	seen := map[string]int{}
	for _, e := range entries {
		if e.Name == "" {
			return nil, errCatalogEntry("catalog entry: empty model name")
		}
		if _, known := s.providers[e.Provider]; !known {
			return nil, errCatalogEntry("catalog entry: unknown provider")
		}
		if _, reserved := s.index[e.Name]; reserved {
			continue // explicit (even disabled) reserves the name
		}
		m := config.Model{Name: e.Name, Provider: e.Provider, Upstream: e.Upstream}
		if len(e.Metadata) > 0 {
			m.Metadata = append([]byte(nil), e.Metadata...)
		}
		if pos, dup := seen[e.Name]; dup {
			s.catalog[pos] = m // last value wins, first position kept
			continue
		}
		seen[e.Name] = len(s.catalog)
		s.catalogIndex[e.Name] = len(s.catalog)
		s.catalog = append(s.catalog, m)
	}
	for _, id := range unmapped {
		if id == "" {
			continue
		}
		if _, reserved := s.index[id]; reserved {
			continue
		}
		if _, dup := seen[id]; dup {
			continue
		}
		s.unmapped[id] = struct{}{}
	}
	s.usable += len(s.catalog)
	return s, nil
}

// catalogEntryError is a static validation failure: it never carries the
// entry name or provider, so ordinary logs stay value-free.
type catalogEntryError struct{ msg string }

func (e *catalogEntryError) Error() string { return e.msg }

func errCatalogEntry(msg string) error { return &catalogEntryError{msg: msg} }
