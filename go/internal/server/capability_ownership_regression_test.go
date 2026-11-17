package server

import "testing"

func TestCapabilityOverridesOwnedByPinnedSnapshot(t *testing.T) {
	configFor := func(value string) string {
		return writeStaticCfg(t, staticBase+`
[[models]]
name = "a"
provider = "up"
model = "x"
[capabilities.overrides.a.tools]
supported = `+value+"\n")
	}
	cfg := mustLoad(t, configFor("true"))
	replacement := mustLoad(t, configFor("false"))
	s := New(cfg)
	assertSupported := func() {
		t.Helper()
		body := listedBody(t, s, nil)
		row := body["data"].([]any)[0].(map[string]any)
		contract := rowRouter(t, row)
		fact := contract["tools"].(map[string]any)["supported"].(map[string]any)
		if fact["value"] != true || fact["kind"] != "override" {
			t.Fatalf("caller config changed snapshot-owned capability: %v", fact)
		}
	}
	assertSupported()
	cfg.CapabilityOverrides["a"] = replacement.CapabilityOverrides["a"]
	assertSupported()
}
