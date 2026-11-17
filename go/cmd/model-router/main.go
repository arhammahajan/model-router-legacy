// Command model-router: the Go router executable.
//
// Usage:
//
//	model-router [--config PATH]                 serve (default)
//	model-router --validate-config [--config P]
//	model-router --check-readiness [--config P]
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"net"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/model-router/model-router-go/internal/config"
	"github.com/model-router/model-router-go/internal/discovery"
	"github.com/model-router/model-router-go/internal/server"
)

const version = "0.1.0"

// drainTimeout bounds graceful shutdown: in-flight requests may complete
// within the bound, then remaining connections and idle upstream pools are
// force-closed so the process cannot hang on a long generation.
const drainTimeout = 10 * time.Second

func main() {
	os.Exit(run(os.Args[1:]))
}

func run(args []string) int {
	fs := flag.NewFlagSet("model-router", flag.ContinueOnError)
	cfgPath := fs.String("config", "router.toml", "path to router.toml")
	hostOverride := fs.String("host", "", "override server.host")
	portOverride := fs.Int("port", 0, "override server.port")
	validate := fs.Bool("validate-config", false, "validate configuration and exit")
	checkReady := fs.Bool("check-readiness", false, "validate configuration and route availability and exit")
	showVersion := fs.Bool("version", false, "print version and exit")
	fs.Usage = func() {
		fmt.Fprintf(os.Stderr, "Usage: model-router [--config PATH] [--validate-config] [--check-readiness] [--version]\n\n")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *showVersion {
		fmt.Println("model-router-go", version)
		return 0
	}
	cfg, err := config.Load(*cfgPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "model-router: %v\n", err)
		return 1
	}
	if *hostOverride != "" {
		cfg.Server.Host = *hostOverride
	}
	if *portOverride != 0 {
		cfg.Server.Port = *portOverride
	}
	if *validate {
		// Offline: no worker, no catalog attempt.
		fmt.Printf("config %s: OK (%d providers, %d models)\n", *cfgPath,
			len(cfg.Providers), len(cfg.Models))
		return 0
	}
	srv := server.New(cfg)
	// The worker performs no I/O until the composition root below runs
	// the first bounded refresh. Server construction stays I/O-free.
	var worker *discovery.Worker
	if cfg.Catalog != nil {
		worker = discovery.NewCatalogWorker(cfg.Catalog, cfg.Providers, srv.Registry())
		// Covers readiness and startup/listen failures too. Stop is idempotent;
		// serve also stops early enough to precede draining active requests.
		defer worker.CloseIdleConnections()
		defer worker.Stop()
	}
	if *checkReady {
		// One bounded catalog attempt when configured, then the
		// existing 0/1 exit/payload shapes.
		if worker != nil {
			ctx, cancel := context.WithTimeout(context.Background(), catalogBound(cfg))
			worker.RefreshOnce(ctx)
			cancel()
		}
		usable := srv.Registry().Current().UsableCount()
		if usable == 0 {
			fmt.Fprintf(os.Stderr, "model-router: not ready: no models configured\n")
			return 1
		}
		fmt.Printf("ready (%d models)\n", usable)
		return 0
	}
	// Signal cancellation is installed BEFORE any startup I/O so a
	// shutdown signal cancels the first probe too. Both the channel
	// (serve/drain) and the context (startup/periodic probes) fire.
	ch := make(chan os.Signal, 1)
	signal.Notify(ch, syscall.SIGINT, syscall.SIGTERM)
	defer signal.Stop(ch)
	sigCtx, sigStop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer sigStop()
	if worker != nil {
		// Startup inventory: exactly one attempt, even when
		// refresh_seconds is 0. Failure retains (empty) routes and
		// still serves; the error is logged with static reasons.
		ctx, cancel := context.WithTimeout(sigCtx, catalogBound(cfg))
		worker.RefreshOnce(ctx)
		cancel()
	}
	if sigCtx.Err() != nil {
		return 0
	}
	addr := fmt.Sprintf("%s:%d", cfg.Server.Host, cfg.Server.Port)
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		fmt.Fprintf(os.Stderr, "model-router: listen: %v\n", err)
		return 1
	}
	// Periodic refresh starts only after bind, and never when
	// refresh_seconds is 0 (Start is itself a no-op then).
	if worker != nil {
		worker.Start(sigCtx)
	}
	return serve(ln, srv, worker, drainTimeout, ch)
}

// catalogBound is the whole-attempt bound for startup/readiness probes:
// the configured catalog timeout (finite positive by validation).
func catalogBound(cfg *config.Config) time.Duration {
	return time.Duration(cfg.Catalog.Timeout * float64(time.Second))
}

// serve blocks serving ln until stop fires, then stops the catalog
// worker (canceling in-flight probes and joining before the drain
// bound), drains bounded by timeout, and force-closes remaining
// connections and idle upstream pools. A nil worker means no catalog.
// It returns the process exit code.
func serve(ln net.Listener, srv *server.Server, worker *discovery.Worker, timeout time.Duration, stop <-chan os.Signal) int {
	defer srv.CloseIdleConnections()
	if worker != nil {
		defer worker.CloseIdleConnections()
		defer worker.Stop()
	}
	ln = srv.LimitListener(ln)
	httpSrv := srv.HTTPServer(ln.Addr().String())
	defer httpSrv.Close()
	serveErr := make(chan error, 1)
	go func() {
		fmt.Fprintf(os.Stderr, "model-router-go %s listening on %s\n", version, ln.Addr())
		serveErr <- httpSrv.Serve(ln)
	}()
	select {
	case <-stop:
		fmt.Fprintf(os.Stderr, "model-router: shutting down\n")
	case err := <-serveErr:
		if err != nil && err.Error() != "http: Server closed" {
			fmt.Fprintf(os.Stderr, "model-router: %v\n", err)
			return 1
		}
		return 0
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	// Stop admission before waiting for refresh cancellation. Shutdown below
	// still drains accepted connections under the same absolute bound.
	_ = ln.Close()
	if worker != nil {
		worker.Stop()
	}
	_ = httpSrv.Shutdown(ctx)
	// Forced bound: close anything still open and idle upstream pools.
	_ = httpSrv.Close()
	srv.CloseIdleConnections()
	select {
	case err := <-serveErr:
		if err != nil && err.Error() != "http: Server closed" && !errors.Is(err, net.ErrClosed) {
			fmt.Fprintf(os.Stderr, "model-router: %v\n", err)
			return 1
		}
	case <-time.After(timeout + 2*time.Second):
		fmt.Fprintf(os.Stderr, "model-router: shutdown timed out\n")
		return 1
	}
	return 0
}
