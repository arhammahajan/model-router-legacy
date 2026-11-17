package discovery

import (
	"github.com/model-router/model-router-go/internal/router"
)

// Test shims migrating old Publish* call sites to typed attempts.
func commitCatalogShim(reg *router.Registry, entries []router.CatalogEntry, unmapped []string, at float64) error {
	return reg.CommitCatalog(router.CatalogAttempt{
		Event: router.SourceEvent{
			LastSuccess: router.MonoPtr(router.Mono(at)),
			LastAttempt: router.MonoPtr(router.Mono(at)),
		},
		Success: &router.CatalogSuccess{Entries: entries, Unmapped: unmapped, Wall: router.Wall(at)},
	})
}

func commitLlamaShim(reg *router.Registry, layer router.LlamaLayer, at float64) error {
	agg := router.SourceEvent{LastAttempt: router.MonoPtr(router.Mono(at))}
	servers := make(map[string]router.ServerEvent, len(layer.Servers))
	for name, snap := range layer.Servers {
		switch snap.State {
		case router.LlamaReachable:
			agg.LastSuccess = router.MonoPtr(router.Mono(at))
			servers[name] = router.ServerEvent{
				Models: len(snap.Entries),
				SourceEvent: router.SourceEvent{
					LastSuccess: router.MonoPtr(router.Mono(at)),
					LastAttempt: router.MonoPtr(router.Mono(at)),
				},
			}
		case router.LlamaUnreachableStale:
			servers[name] = router.ServerEvent{
				Models: len(snap.Entries),
				SourceEvent: router.SourceEvent{
					LastAttempt: router.MonoPtr(router.Mono(at)),
					Failures:    1,
				},
			}
		default:
			servers[name] = router.ServerEvent{
				SourceEvent: router.SourceEvent{LastAttempt: router.MonoPtr(router.Mono(at))},
			}
		}
	}
	return reg.CommitLlama(router.LlamaAttempt{Layer: layer, AtWall: router.Wall(at), Aggregate: agg, Servers: servers})
}
