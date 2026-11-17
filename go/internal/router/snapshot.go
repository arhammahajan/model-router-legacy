// Package router owns the immutable static route snapshot: validated
// explicit [[models]] routes plus request-time dynamic provider/model
// resolution. One Snapshot is built per process from defensive copies and
// never mutated afterwards, so concurrent ingress handlers share it
// without locks. Returned values are fresh copies; callers cannot mutate
// stored state through inputs or outputs.
package router

import (
	"strings"

	"github.com/model-router/model-router-go/internal/catalog"
	"github.com/model-router/model-router-go/internal/config"
)

// Snapshot is the immutable routing table: explicit static routes plus
// catalog entries in fetch order and the catalog-unmapped ID set.
type Snapshot struct {
	// index resolves explicit public name or alias -> models position.
	index map[string]int
	// models holds all explicit routes in config order (enabled and
	// disabled); disabled entries stay reserved and never route.
	models []config.Model
	// providers holds defensive copies keyed by provider name.
	providers map[string]*config.Provider
	// allowDynamic mirrors server.allow_dynamic_routes for provider/model
	// fallback after explicit (including disabled) names are checked.
	allowDynamic bool
	// usable counts enabled explicit routes plus catalog entries.
	usable int
	// catalog holds mapped catalog routes in fetch order (all enabled).
	catalog []config.Model
	// catalogIndex resolves catalog name -> catalog position.
	catalogIndex map[string]int
	// unmapped holds catalog IDs with no trusted provider mapping.
	unmapped map[string]struct{}
}

// New builds an immutable snapshot from validated config. It deep-copies
// models (aliases, metadata bytes), providers (headers map, source-header
// slice, count_tokens flag) and the name/alias index, so later mutation of
// the source config cannot alter the snapshot.
func New(cfg *config.Config) *Snapshot {
	s := &Snapshot{
		index:        make(map[string]int, len(cfg.Models)*2),
		providers:    make(map[string]*config.Provider, len(cfg.Providers)),
		allowDynamic: cfg.Server.AllowDynamicRoutes,
		catalogIndex: map[string]int{},
		unmapped:     map[string]struct{}{},
	}
	for name, p := range cfg.Providers {
		s.providers[name] = copyProvider(p)
	}
	for _, m := range cfg.Models {
		cp := copyModel(m)
		pos := len(s.models)
		s.models = append(s.models, cp)
		s.index[cp.Name] = pos
		for _, a := range cp.Aliases {
			s.index[a] = pos
		}
		if !cp.Disabled {
			s.usable++
		}
	}
	return s
}

// copyModel deep-copies one model entry.
func copyModel(m config.Model) config.Model {
	out := m
	if m.Aliases != nil {
		out.Aliases = append([]string(nil), m.Aliases...)
	}
	if m.Metadata != nil {
		out.Metadata = append([]byte(nil), m.Metadata...)
	}
	return out
}

// copyProvider deep-copies one provider entry.
func copyProvider(p *config.Provider) *config.Provider {
	if p == nil {
		return nil
	}
	out := *p
	if p.Headers != nil {
		out.Headers = make(map[string]string, len(p.Headers))
		for k, v := range p.Headers {
			out.Headers[k] = v
		}
	}
	if p.TranslatedHeaders != nil {
		out.TranslatedHeaders = make(map[string]string, len(p.TranslatedHeaders))
		for k, v := range p.TranslatedHeaders {
			out.TranslatedHeaders[k] = v
		}
	}
	if p.SessionSourceHeaders != nil {
		out.SessionSourceHeaders = append([]string{}, p.SessionSourceHeaders...)
	}
	if p.CountTokens != nil {
		b := *p.CountTokens
		out.CountTokens = &b
	}
	return &out
}

// Resolve maps a public model name to its provider route.
//
// Precedence: explicit name/alias first (a disabled explicit name is
// reserved and never falls through to catalog or dynamic routing), then
// catalog hit, then catalog-unmapped fault, then dynamic
// "provider/model-id" when enabled. It returns fresh copies on success;
// the fault selects the caller's ingress envelope.
func (s *Snapshot) Resolve(name string) (*config.Model, *config.Provider, ResolveFault) {
	if pos, found := s.index[name]; found {
		stored := &s.models[pos]
		if stored.Disabled {
			return nil, nil, DisabledReserved
		}
		p, ok := s.providers[stored.Provider]
		if !ok {
			return nil, nil, NotFound
		}
		m := copyModel(*stored)
		return &m, copyProvider(p), Found
	}
	if pos, found := s.catalogIndex[name]; found {
		stored := &s.catalog[pos]
		p, ok := s.providers[stored.Provider]
		if !ok {
			return nil, nil, NotFound
		}
		m := copyModel(*stored)
		return &m, copyProvider(p), Found
	}
	if _, found := s.unmapped[name]; found {
		return nil, nil, UnmappedCatalog
	}
	if s.allowDynamic {
		if prov, id, ok := strings.Cut(name, "/"); ok {
			id = catalog.StripModelID(id)
			if p, exists := s.providers[prov]; exists && id != "" {
				m := config.Model{Name: name, Provider: prov, Upstream: id}
				return &m, copyProvider(p), Found
			}
		}
	}
	return nil, nil, NotFound
}

// UsableCount reports the number of enabled explicit routes plus catalog
// entries. Dynamic-only configurations count as zero: readiness requires
// at least one usable named route. Catalog staleness never removes usable
// routes.
func (s *Snapshot) UsableCount() int {
	return s.usable
}

// Ready reports whether at least one enabled explicit or catalog route
// exists.
func (s *Snapshot) Ready() bool {
	return s.usable > 0
}

// Models returns deep copies of the enabled explicit routes in config
// order followed by catalog routes in fetch order, for the /v1/models
// listing. Each call allocates fresh slices so callers cannot mutate
// snapshot state.
func (s *Snapshot) Models() []config.Model {
	out := make([]config.Model, 0, s.usable)
	for _, m := range s.models {
		if m.Disabled {
			continue
		}
		out = append(out, copyModel(m))
	}
	for _, m := range s.catalog {
		out = append(out, copyModel(m))
	}
	return out
}
