package config

import (
	"os"
	"path/filepath"
	"testing"
)

func TestMain(m *testing.M) {
	// The developer shell may export router keys; the fixtures below use
	// auth_mode=none, which forbids ambient client keys.
	os.Unsetenv("MODEL_ROUTER_API_KEY")
	os.Unsetenv("MODEL_ROUTER_API_KEYS")
	os.Exit(m.Run())
}

func writeCfg(t *testing.T, body string) string {
	t.Helper()
	dir := t.TempDir()
	p := filepath.Join(dir, "router.toml")
	if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

const minimal = `
[server]
auth_mode = "none"
allow_dynamic_routes = false

[retry]
max_attempts = 1

[providers.up]
dialect = "anthropic"
base_url = "https://api.anthropic.com"
api_key_env = "TEST_UP_KEY_M2"

[[models]]
name = "claude-haiku"
provider = "up"
model = "claude-haiku-4-5"
aliases = ["haiku"]
`

func TestLoadMinimal(t *testing.T) {
	t.Setenv("TEST_UP_KEY_M2", " secret ")
	cfg, err := Load(writeCfg(t, minimal))
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if cfg.Providers["up"].APIKey != " secret " {
		t.Fatalf("key not preserved raw: %q", cfg.Providers["up"].APIKey)
	}
	if cfg.Providers["up"].EffectiveKey() != "secret" {
		t.Fatalf("key not stripped: %q", cfg.Providers["up"].EffectiveKey())
	}
	m, p, ok := cfg.LookupModel("haiku")
	if !ok || p.Dialect != DialectAnthropic || m.Upstream != "claude-haiku-4-5" {
		t.Fatalf("lookup failed: %+v %+v %v", m, p, ok)
	}
}

func TestRejectsLitellmKwargs(t *testing.T) {
	body := minimal + "\n[providers.up.litellm_kwargs]\nfoo = 1\n"
	// nested provider tables are rejected explicitly
	if _, err := Load(writeCfg(t, body)); err == nil {
		t.Fatalf("expected rejection of nested provider table")
	}
}

func TestRejectsUnsupportedProviderKey(t *testing.T) {
	body := `
[server]
auth_mode = "none"
[providers.up]
dialect = "anthropic"
base_url = "https://api.anthropic.com"
litellm_kwargs = { foo = 1 }
[[models]]
name = "m"
provider = "up"
model = "x"
`
	if _, err := Load(writeCfg(t, body)); err == nil {
		t.Fatalf("expected rejection of litellm_kwargs")
	}
}

func TestRejectsSessionAffinity(t *testing.T) {
	body := `
[server]
auth_mode = "none"
[providers.up]
dialect = "anthropic"
base_url = "https://api.anthropic.com"
session_header = "x-sess"
[[models]]
name = "m"
provider = "up"
model = "x"
`
	if _, err := Load(writeCfg(t, body)); err == nil {
		t.Fatalf("expected session affinity rejection")
	}
}

func TestCountTokensDialectGate(t *testing.T) {
	body := `
[server]
auth_mode = "none"
[providers.local]
dialect = "openai-chat"
base_url = "http://127.0.0.1:11434/v1"
count_tokens = true
[[models]]
name = "m"
provider = "local"
model = "x"
`
	if _, err := Load(writeCfg(t, body)); err == nil {
		t.Fatalf("expected count_tokens dialect rejection")
	}
}

func TestExampleConfigLoads(t *testing.T) {
	// The shipped example must load with dummy credentials: it exercises
	// the full supported surface (headers, timeouts, aliases, metadata).
	t.Setenv("ANTHROPIC_API_KEY", "dummy")
	t.Setenv("OPENAI_API_KEY", "dummy")
	cfg, err := Load("../../../config.example.toml")
	if err != nil {
		t.Fatalf("example config: %v", err)
	}
	if len(cfg.Providers) < 3 || len(cfg.Models) == 0 {
		t.Fatalf("thin parse: %+v", cfg)
	}
}
