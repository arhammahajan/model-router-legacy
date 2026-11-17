package discovery

import (
	"context"
	"log"
	"time"
)

// Restore runs the startup read+validate helper with a 2s handoff
// deadline and selects on ctx. Cancellation abandons the result and the
// load is skipped; a canceled or late helper never publishes.
func (s *CacheStore) Restore(ctx context.Context, llamaW *LlamaWorker) CacheStatus {
	if s.cfg.DiscoveryCache == nil {
		return CacheStatus{Load: CacheSkipped}
	}
	if ctx != nil && ctx.Err() != nil {
		s.setStatus(CacheStatus{Load: CacheSkipped})
		return s.Status()
	}
	type loaded struct {
		inv   CachedInventory
		ident string
		st    CacheStatus
		err   error
	}
	ch := make(chan loaded, 1)
	go func() {
		nowWall := wallNow()
		inv, ident, st, err := loadWithIdentity(s.path, s.maxAge, nowWall)
		select {
		case ch <- loaded{inv, ident, st, err}:
		default:
		}
	}()
	timer := time.NewTimer(2 * time.Second)
	defer timer.Stop()
	var r loaded
	select {
	case r = <-ch:
	case <-timer.C:
		s.setStatus(CacheStatus{Load: CacheSkipped})
		return s.Status()
	case <-ctx.Done():
		s.setStatus(CacheStatus{Load: CacheSkipped})
		return s.Status()
	}
	if r.err != nil {
		s.setStatus(r.st)
		return r.st
	}
	if r.st.Load == CacheIncompatible || r.st.Load == CacheMissing {
		s.setStatus(r.st)
		return r.st
	}
	if r.ident == "" || r.ident != s.identity {
		bad := CacheStatus{Load: CacheConfigurationChanged, ExpiredSources: r.st.ExpiredSources}
		s.setStatus(bad)
		return bad
	}
	nowWall := wallNow()
	restored, rst, extra := s.buildRestore(r.inv, nowWall)
	if rst.Load == CacheInvalid {
		rst.ExpiredSources += r.st.ExpiredSources
		s.setStatus(rst)
		return rst
	}
	if ctx != nil && ctx.Err() != nil {
		s.setStatus(CacheStatus{Load: CacheSkipped})
		return s.Status()
	}
	if err := s.reg.RestoreCached(restored); err != nil {
		invalid := CacheStatus{Load: CacheInvalid, ExpiredSources: r.st.ExpiredSources + extra}
		s.setStatus(invalid)
		return invalid
	}
	if llamaW != nil {
		llamaW.seedRetained(restored)
	}
	out := CacheStatus{Load: CacheLoaded, ExpiredSources: r.st.ExpiredSources + extra}
	if restored.Catalog == nil && len(restored.Llama) == 0 {
		out.Load = CacheEmpty
	}
	s.setStatus(out)
	log.Printf("discovery cache: %s", out.Load)
	return out
}
