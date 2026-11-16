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
	"flag"
	"fmt"
	"net"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/model-router/model-router-go/internal/config"
	"github.com/model-router/model-router-go/internal/router"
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
		fmt.Printf("config %s: OK (%d providers, %d models)\n", *cfgPath,
			len(cfg.Providers), len(cfg.Models))
		return 0
	}
	if *checkReady {
		usable := router.New(cfg).UsableCount()
		if usable == 0 {
			fmt.Fprintf(os.Stderr, "model-router: not ready: no models configured\n")
			return 1
		}
		fmt.Printf("ready (%d models)\n", usable)
		return 0
	}
	srv := server.New(cfg)
	addr := fmt.Sprintf("%s:%d", cfg.Server.Host, cfg.Server.Port)
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		fmt.Fprintf(os.Stderr, "model-router: listen: %v\n", err)
		return 1
	}
	ch := make(chan os.Signal, 1)
	signal.Notify(ch, syscall.SIGINT, syscall.SIGTERM)
	defer signal.Stop(ch)
	return serve(ln, srv, drainTimeout, ch)
}

// serve blocks serving ln until stop fires, then drains bounded by timeout.
// After the bound it force-closes remaining connections and idle upstream
// pools. It returns the process exit code.
func serve(ln net.Listener, srv *server.Server, timeout time.Duration, stop <-chan os.Signal) int {
	ln = srv.LimitListener(ln)
	httpSrv := srv.HTTPServer(ln.Addr().String())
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
	_ = httpSrv.Shutdown(ctx)
	// Forced bound: close anything still open and idle upstream pools.
	_ = httpSrv.Close()
	srv.CloseIdleConnections()
	select {
	case err := <-serveErr:
		if err != nil && err.Error() != "http: Server closed" {
			fmt.Fprintf(os.Stderr, "model-router: %v\n", err)
			return 1
		}
	case <-time.After(timeout + 2*time.Second):
		fmt.Fprintf(os.Stderr, "model-router: shutdown timed out\n")
		return 1
	}
	return 0
}
