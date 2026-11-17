package capability

import (
	"encoding/json"
	"strings"
	"sync"
	"testing"
)

func mustJSON(t *testing.T, c Contract) map[string]any {
	t.Helper()
	raw, err := json.Marshal(c)
	if err != nil {
		t.Fatal(err)
	}
	var out map[string]any
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatal(err)
	}
	return out
}

func leaf(t *testing.T, root map[string]any, path string) map[string]any {
	t.Helper()
	cur := map[string]any(root)
	for _, p := range strings.Split(path, ".") {
		next, ok := cur[p].(map[string]any)
		if !ok {
			t.Fatalf("missing path %s", path)
		}
		if p == strings.Split(path, ".")[len(strings.Split(path, "."))-1] {
			return next
		}
		cur = next
	}
	return cur
}

func TestGoldenUnknownShape(t *testing.T) {
	c := Empty("openai-chat")
	out := mustJSON(t, c)
	if out["schema_version"] != float64(1) {
		t.Fatalf("schema_version: %v", out["schema_version"])
	}
	for _, p := range []string{"reasoning.supported", "tools.supported", "streaming", "modalities.input.text"} {
		parts := strings.Split(p, ".")
		cur := out
		for _, part := range parts[:len(parts)-1] {
			cur = cur[part].(map[string]any)
		}
		fact := cur[parts[len(parts)-1]].(map[string]any)
		if fact["value"] != nil || fact["source"] != nil || fact["kind"] != "unknown" {
			t.Fatalf("%s not unknown: %v", p, fact)
		}
	}
	// Configured transport claims.
	native := out["protocols"].(map[string]any)["native"].(map[string]any)["openai-chat"].(map[string]any)
	if native["value"] != true || native["kind"] != "configured" {
		t.Fatalf("native dialect claim: %v", native)
	}
	trans := out["protocols"].(map[string]any)["translated"].(map[string]any)
	for _, p := range Protocols {
		f := trans[p].(map[string]any)
		want := p != "openai-chat"
		if f["value"] != want {
			t.Fatalf("translated %s: %v", p, f)
		}
	}
}

func TestFalseVsNull(t *testing.T) {
	base := Empty("openai-chat")
	rendered := Render(base, map[string]any{"reasoning.supported": false}, StaticDiscovery(), 1000)
	out := mustJSON(t, rendered)
	rs := out["reasoning"].(map[string]any)["supported"].(map[string]any)
	if rs["value"] != false || rs["kind"] != "override" {
		t.Fatalf("explicit false: %v", rs)
	}
	// Unknown stays null, never false.
	if out["tools"].(map[string]any)["supported"].(map[string]any)["value"] != nil {
		t.Fatalf("unknown must be null")
	}
	// Explicit null withdraws to unknown.
	base2 := Empty("openai-chat")
	r2 := Render(base2, map[string]any{"tools.supported": nil}, StaticDiscovery(), 1000)
	o2 := mustJSON(t, r2)
	if o2["tools"].(map[string]any)["supported"].(map[string]any)["value"] != nil {
		t.Fatalf("null withdraw must be null")
	}
	if o2["tools"].(map[string]any)["supported"].(map[string]any)["kind"] != "override" {
		t.Fatalf("null withdraw kind: %v", o2["tools"])
	}
}

func TestFullFieldShape(t *testing.T) {
	if len(FIELDS) < 100 {
		t.Fatalf("FIELDS too small: %d", len(FIELDS))
	}
	// Every sampling key has 4 leaves.
	for _, k := range Sampling {
		for _, leaf := range []string{"supported", "default", "native_parameter", "constraints"} {
			if _, ok := FIELDS["sampling."+k+"."+leaf]; !ok {
				t.Fatalf("missing sampling.%s.%s", k, leaf)
			}
		}
	}
	for _, k := range Limits {
		if k == "" {
			t.Fatalf("empty limit")
		}
	}
	c := Empty("anthropic")
	out := mustJSON(t, c)
	if _, ok := out["limits"]; !ok {
		t.Fatalf("limits missing")
	}
	if _, ok := out["freshness"]; ok {
		t.Fatalf("pre-render must have no freshness")
	}
	r := Render(c, map[string]any{}, StaticDiscovery(), 1000)
	ro := mustJSON(t, r)
	if _, ok := ro["freshness"]; !ok {
		t.Fatalf("post-render must have freshness")
	}
	disc := ro["freshness"].(map[string]any)["discovery"].(map[string]any)
	if disc["stale"] != nil {
		t.Fatalf("static stale must be null")
	}
}

func TestOverrideBoundaries(t *testing.T) {
	bad := []struct {
		name string
		raw  map[string]any
	}{
		{"unknown", map[string]any{"nope.supported": true}},
		{"dotted", map[string]any{"reasoning.supported.x": true}},
		{"empty", map[string]any{}},
		{"badtype", map[string]any{"reasoning.supported": "yes"}},
		{"badnative", map[string]any{"reasoning.toggle.native_parameter": map[string]any{"protocol": "nope", "path": "x"}}},
	}
	for _, tc := range bad {
		_, err := ValidateOverrides(map[string]any{"m": tc.raw})
		if err == nil {
			t.Fatalf("%s must reject", tc.name)
		}
		if strings.Contains(err.Error(), "yes") || strings.Contains(err.Error(), "nope.supported: true") {
			t.Fatalf("error carries value: %v", err)
		}
	}
	// Broken budget relation.
	_, err := ValidateOverrides(map[string]any{"m": map[string]any{"reasoning": map[string]any{"budget": map[string]any{"min_tokens": 10, "max_tokens": 5}}}})
	if err == nil {
		t.Fatalf("budget relation must reject")
	}
	// Effort default outside values.
	_, err = ValidateOverrides(map[string]any{"m": map[string]any{"reasoning": map[string]any{"effort": map[string]any{"values": []any{"low"}, "default": "high"}}}})
	if err == nil {
		t.Fatalf("effort default must reject")
	}
	// Unknown model names validate without warnings.
	ok, err := ValidateOverrides(map[string]any{"absent-model": map[string]any{"tools": map[string]any{"supported": true}}})
	if err != nil || ok["absent-model"]["tools.supported"] != true {
		t.Fatalf("unknown names must validate: %v %v", ok, err)
	}
	// Untrimmed / blank model keys reject.
	for _, k := range []string{"", "  ", " bad"} {
		if _, err := ValidateOverrides(map[string]any{k: map[string]any{"tools": map[string]any{"supported": true}}}); err == nil {
			t.Fatalf("bad key %q must reject", k)
		}
	}
}

func TestConflictsRetained(t *testing.T) {
	base := Empty("openai-chat")
	// Simulate inherited positive then sparse disable.
	base.Put("reasoning.effort.values", []string{"low", "high"}, strPtr("inherited"), KindReported)
	base.Put("reasoning.effort.default", "low", strPtr("inherited"), KindReported)
	rendered := Render(base, map[string]any{"reasoning.supported": false}, StaticDiscovery(), 1000)
	out := mustJSON(t, rendered)
	effVals := out["reasoning"].(map[string]any)["effort"].(map[string]any)["values"].(map[string]any)
	if effVals["value"] != nil {
		t.Fatalf("effort values must suppress to null: %v", effVals)
	}
	if _, ok := effVals["conflicts"]; !ok {
		t.Fatalf("conflicts must be retained: %v", effVals)
	}
	// Cross-layer budget repair prefers explicit.
	base2 := Empty("openai-chat")
	base2.Put("reasoning.budget.min_tokens", int64(10), strPtr("inherited"), KindReported)
	base2.Put("reasoning.budget.max_tokens", int64(20), strPtr("inherited"), KindReported)
	r2 := Render(base2, map[string]any{"reasoning.budget.default_tokens": int64(99)}, StaticDiscovery(), 1000)
	o2 := mustJSON(t, r2)
	def := o2["reasoning"].(map[string]any)["budget"].(map[string]any)["default_tokens"].(map[string]any)
	// Explicit default kept, bound withdrawn with conflict evidence.
	if def["value"] != float64(99) {
		t.Fatalf("explicit default kept: %v", def)
	}
	maxF := o2["reasoning"].(map[string]any)["budget"].(map[string]any)["max_tokens"].(map[string]any)
	if maxF["value"] != nil || maxF["kind"] != "conflict" {
		t.Fatalf("bound conflict: %v", maxF)
	}
}

func TestRenderIsolationAndRace(t *testing.T) {
	base := Empty("openai-chat")
	over := map[string]any{"tools.supported": true}
	disc := map[string]any{"stale": false, "age_seconds": float64(1)}
	r1 := Render(base, over, disc, 1000)
	// Mutate outputs must not affect inputs or later renders.
	over["tools.supported"] = false
	disc["stale"] = true
	r1.Facts["tools.supported"] = Fact{Value: false}
	r2 := Render(base, map[string]any{"tools.supported": true}, map[string]any{"stale": false}, 1000)
	if r2.Facts["tools.supported"].Value != true {
		t.Fatalf("render mutated input")
	}
	if base.Facts["tools.supported"].Value != nil {
		t.Fatalf("base mutated")
	}
	var wg sync.WaitGroup
	for i := 0; i < 32; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_ = Render(base, map[string]any{"tools.supported": true}, StaticDiscovery(), 1000)
		}()
	}
	wg.Wait()
}
