package main

import (
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/model-router/model-router-go/internal/config"
	"github.com/model-router/model-router-go/internal/server"
)

func writeAdmissionCfg(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	p := filepath.Join(dir, "router.toml")
	body := `
[server]
auth_mode = "none"
allow_dynamic_routes = false
max_connections = 2
max_generations = 2
[retry]
max_attempts = 1
[providers.anth]
dialect = "anthropic"
base_url = "http://127.0.0.1:9"
[[models]]
name = "m"
provider = "anth"
model = "x"
`
	if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

func waitServeReady(t *testing.T, addr string) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		c, err := net.DialTimeout("tcp", addr, 500*time.Millisecond)
		if err == nil {
			fmt.Fprintf(c, "GET /livez HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
			_ = c.SetReadDeadline(time.Now().Add(2 * time.Second))
			data, _ := io.ReadAll(c)
			_ = c.Close()
			if strings.Contains(string(data), "200") {
				return
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("serve never became ready")
		}
		time.Sleep(50 * time.Millisecond)
	}
}

// TestServeUsesAdmissionListener proves the executable path wraps the raw
// listener: with both raw slots held idle, the next socket gets an immediate
// minimal 503 before sending valid headers; closing one slot reclaims it.
func TestServeUsesAdmissionListener(t *testing.T) {
	os.Unsetenv("MODEL_ROUTER_API_KEY")
	os.Unsetenv("MODEL_ROUTER_API_KEYS")
	cfg, err := config.Load(writeAdmissionCfg(t))
	if err != nil {
		t.Fatal(err)
	}
	srv := server.New(cfg)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	stop := make(chan os.Signal, 1)
	done := make(chan int, 1)
	go func() { done <- serve(ln, srv, nil, nil, nil, 3*time.Second, stop) }()
	defer func() {
		stop <- os.Interrupt
		select {
		case <-done:
		case <-time.After(6 * time.Second):
		}
	}()
	addr := ln.Addr().String()
	waitServeReady(t, addr)

	// Fill both raw slots with idle sockets (no request bytes).
	idle1, err := net.DialTimeout("tcp", addr, 2*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer idle1.Close()
	idle2, err := net.DialTimeout("tcp", addr, 2*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer idle2.Close()
	time.Sleep(200 * time.Millisecond)

	// Next socket must get an immediate minimal 503 without valid headers.
	over, err := net.DialTimeout("tcp", addr, 2*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer over.Close()
	_ = over.SetReadDeadline(time.Now().Add(3 * time.Second))
	data, _ := io.ReadAll(over)
	got := string(data)
	if !strings.HasPrefix(got, "HTTP/1.1 503") {
		t.Fatalf("expected serve-level 503 while full, got %q", got)
	}
	if !strings.Contains(got, "Retry-After: 1") || !strings.Contains(got, "Content-Length: 0") {
		t.Fatalf("serve 503 should be minimal with Retry-After, got %q", got)
	}

	// Reclaim: close one idle socket, next raw socket must be admitted
	// (no immediate 503) and serve a real request.
	_ = idle1.Close()
	time.Sleep(200 * time.Millisecond)
	next, err := net.DialTimeout("tcp", addr, 2*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer next.Close()
	_ = next.SetReadDeadline(time.Now().Add(3 * time.Second))
	fmt.Fprintf(next, "GET /livez HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
	resp, _ := io.ReadAll(next)
	if !strings.Contains(string(resp), "200") {
		t.Fatalf("expected reclaimed slot to serve 200, got %q", string(resp))
	}
}
