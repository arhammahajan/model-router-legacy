package router

import (
	"sync"
	"testing"
)

func TestListedOrderAndSource(t *testing.T) {
	reg := NewRegistry(testConfig())
	listed := reg.Current().ListedModels()
	if len(listed) != 1 || listed[0].Model.Name != "a" || listed[0].Source != "static" {
		t.Fatalf("static listing: %+v", listed)
	}
	if got := listed[0].Model.EffectiveDialect(listed[0].Provider); got != "anthropic" {
		t.Fatalf("effective dialect: %q", got)
	}
	// Canonical rows only: alias adds no row.
	if len(reg.Current().Models()) != 1 {
		t.Fatalf("canonical rows only")
	}
}

func TestListedEffectiveOverride(t *testing.T) {
	cfg := testConfig()
	cfg.Models[0].Dialect = "gemini"
	reg := NewRegistry(cfg)
	l := reg.Current().ListedModels()
	if got := l[0].Model.EffectiveDialect(l[0].Provider); got != "gemini" {
		t.Fatalf("override dialect: %q", got)
	}
}

func TestListedImmutableRace(t *testing.T) {
	reg := NewRegistry(testConfig())
	var wg sync.WaitGroup
	for i := 0; i < 32; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			snap := reg.Current()
			listed := snap.ListedModels()
			if len(listed) != 1 {
				t.Errorf("listed len: %d", len(listed))
			}
			listed[0].Model.Name = "mut"
			_ = snap.CatalogDiscovery(10, 1)
			_ = snap.LlamaDiscovery("x", 10, 1)
		}()
	}
	wg.Wait()
}
