package router

import (
	"github.com/model-router/model-router-go/internal/capability"
	"github.com/model-router/model-router-go/internal/config"
)

// CanonicalBase returns a caller-owned copy of the private per-route base
// for one canonical route name: catalog base, llama base, or Empty with the
// effective dialect for static/dynamic routes. It shares the base selection
// used by listing rendering and request planning.
func (s *Snapshot) CanonicalBase(canonicalName string, effDialect string) capability.Contract {
	if s == nil {
		return capability.Empty(effDialect)
	}
	if _, ok := s.catalogIndex[canonicalName]; ok {
		if stored, ok := s.CatalogBase(canonicalName); ok {
			return stored
		}
		return capability.Empty(effDialect)
	}
	if _, ok := s.llamaIndex[canonicalName]; ok {
		if stored, ok := s.LlamaBase(canonicalName); ok {
			return stored
		}
		return capability.Empty(effDialect)
	}
	return capability.Empty(effDialect)
}

// RequestCapability builds the private canonical capability contract for one
// already-resolved route from the same pinned snapshot: base plus trusted
// operator overrides plus Normalize. Freshness is neutral for planning.
// Raw metadata.router is never read. The result is caller-owned.
func (s *Snapshot) RequestCapability(model *config.Model, provider *config.Provider) capability.Contract {
	if s == nil || model == nil {
		return capability.Empty("")
	}
	eff := model.EffectiveDialect(provider)
	base := s.CanonicalBase(model.Name, eff)
	overrides := s.CapabilityOverrides(model.Name)
	result := base.Clone()
	capability.ApplyOverrides(&result, overrides)
	result.Normalize()
	return result
}
