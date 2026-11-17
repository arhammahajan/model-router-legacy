package discovery

import (
	"context"
	"net/http/httptest"
	"testing"

	"github.com/model-router/model-router-go/internal/config"
	"github.com/model-router/model-router-go/internal/router"
)

func TestLlamaPublicationFailureDoesNotActivateWorkerState(t *testing.T) {
	srv := httptest.NewServer((&llamaProbe{propsOn: true, props: `{}`}).handler())
	defer srv.Close()
	cfg := llamaWorkerCfg(srv.URL, "untrusted")
	// Deliberately mismatched trusted inventory exercises publication rejection.
	reg := router.NewRegistry(&config.Config{})
	before := reg.Current()
	w := NewLlamaWorker(cfg.Llama, reg)
	defer w.CloseIdleConnections()
	defer w.Stop()
	w.RefreshOnce(context.Background())
	if reg.Current() != before {
		t.Fatal("rejected publication changed the snapshot")
	}
	if len(w.active) != 0 || len(w.retained) != 0 {
		t.Fatalf("rejected publication changed retained state: active=%v entries=%d", w.active, len(w.retained))
	}
	if w.Failures() != 1 || w.LastError() == "" {
		t.Fatal("publication rejection must still report failure")
	}
}
