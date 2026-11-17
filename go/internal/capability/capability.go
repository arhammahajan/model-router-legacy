// Boundary sketch (U1-U4 first slice, read path only):
//
//	Owns: typed capability facts ({value,source,kind} + conflicts), the
//	closed FIELDS/LIMITS vocabulary, sparse override validation
//	(flatten/validate/apply/check-relations/normalize) and the pure
//	render (deep-copy base, apply overrides, normalize, attach
//	freshness.discovery, derive source age/stale at read time).
//	Inputs: an effective-dialect base from Empty(), trusted flattened
//	overrides from config, one discovery freshness map per route, one wall
//	timestamp per report. Outputs: a fresh immutable Contract for one
//	listing row (JSON: schema_version/sources/nested facts/limits/
//	freshness). No network, filesystem, clock, store lock, worker or
//	registry access here; callers pin one snapshot + one Clock.Sample.
//	Never mutates its inputs: Clone on entry, copy on put/render.
//	Does NOT own: go/llama acquisition constructors, effort admission,
//	generation/transport/session/persistence, display-name enrichment,
//	cache projection (route-only v2 persists no facts).
package capability

import (
	"encoding/json"
	"math"
	"reflect"
)

// Dialect vocabulary (routing truth, never upstream capability).
var Protocols = []string{"openai-chat", "openai-responses", "anthropic", "gemini"}

// Modalities covered by the frozen vocabulary.
var Modalities = []string{"text", "image", "audio", "video", "pdf", "embedding"}

// Sampling keys covered by the frozen vocabulary.
var Sampling = []string{
	"temperature", "top_p", "top_k", "min_p", "typical_p", "seed",
	"frequency_penalty", "presence_penalty", "repeat_penalty", "repeat_last_n",
	"dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n",
	"mirostat", "mirostat_tau", "mirostat_eta", "dynatemp_range", "dynatemp_exponent",
	"xtc_probability", "xtc_threshold", "samplers",
	"top_n_sigma", "adaptive_target", "adaptive_decay", "dry_sequence_breakers",
}

// Limits vocabulary (typed facts under top-level "limits").
var Limits = []string{"context_window", "trained_context_window", "max_input_tokens", "max_output_tokens", "default_output_tokens"}

// Fact kinds.
const (
	KindUnknown    = "unknown"
	KindReported   = "reported"
	KindInferred   = "inferred"
	KindConfigured = "configured"
	KindOverride   = "override"
	KindReviewed   = "reviewed"
	KindConflict   = "conflict"
	KindFallback   = "fallback"
	KindConstraint = "constraint"
)

// NativeParam is the typed native-parameter descriptor.
type NativeParam struct {
	Protocol string
	Path     string
	Values   map[string]any
}

// Fact is one typed leaf: value + provenance + conflict evidence.
type Fact struct {
	Value     any
	Source    *string
	Kind      string
	Conflicts []Fact
}

// Source is typed provenance for one layer.
type Source struct {
	RetrievedAt       any
	StaleAfterSeconds *float64
	Verification      *string
	Endpoint          *string
	Available         *bool
	Applicable        *bool
	AgeSeconds        *float64
	Stale             *bool
}

// Contract is the private per-route capability value.
type Contract struct {
	Sources   map[string]*Source
	Facts     map[string]Fact
	Limits    map[string]Fact
	Freshness map[string]any
}

// --- validators (exact port of Python _boolean/_number/_strings/_native) ---

func isBool(v any) bool {
	_, ok := v.(bool)
	return ok
}

func isFiniteNumber(v any) bool {
	switch n := v.(type) {
	case int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64:
		return true
	case float32:
		f := float64(n)
		return !math.IsNaN(f) && !math.IsInf(f, 0)
	case float64:
		return !math.IsNaN(n) && !math.IsInf(n, 0)
	case json.Number:
		f, err := n.Float64()
		return err == nil && !math.IsNaN(f) && !math.IsInf(f, 0)
	}
	return false
}

func isNonNegInt(v any) bool {
	switch n := v.(type) {
	case int:
		return n >= 0
	case int8:
		return n >= 0
	case int16:
		return n >= 0
	case int32:
		return n >= 0
	case int64:
		return n >= 0
	}
	return false
}

func isNonEmptyString(v any) bool {
	s, ok := v.(string)
	return ok && s != ""
}

func toStringSlice(v any) ([]string, bool) {
	rv := reflect.ValueOf(v)
	if rv.Kind() != reflect.Slice && rv.Kind() != reflect.Array {
		return nil, false
	}
	out := make([]string, 0, rv.Len())
	seen := map[string]bool{}
	for i := 0; i < rv.Len(); i++ {
		e := rv.Index(i).Interface()
		s, ok := e.(string)
		if !ok || s == "" || seen[s] {
			return nil, false
		}
		seen[s] = true
		out = append(out, s)
	}
	return out, true
}

func isStringList(v any) bool {
	_, ok := toStringSlice(v)
	return ok
}

func asStrMap(v any) (map[string]any, bool) {
	if m, ok := v.(map[string]any); ok {
		return m, true
	}
	rv := reflect.ValueOf(v)
	if rv.Kind() != reflect.Map || rv.Type().Key().Kind() != reflect.String {
		return nil, false
	}
	out := make(map[string]any, rv.Len())
	iter := rv.MapRange()
	for iter.Next() {
		out[iter.Key().String()] = iter.Value().Interface()
	}
	return out, true
}

func validNativeValue(v any) bool {
	switch n := v.(type) {
	case string:
		return true
	case bool:
		return true
	case int, int8, int16, int32, int64:
		_ = n
		return true
	}
	return false
}

func isNative(v any) bool {
	m, ok := asStrMap(v)
	if !ok {
		return false
	}
	for k := range m {
		if k != "protocol" && k != "path" && k != "values" {
			return false
		}
	}
	proto, _ := m["protocol"].(string)
	found := false
	for _, p := range Protocols {
		if p == proto {
			found = true
			break
		}
	}
	if !found {
		return false
	}
	path, ok := m["path"].(string)
	if !ok || path == "" {
		return false
	}
	if raw, has := m["values"]; has {
		vm, ok := asStrMap(raw)
		if !ok {
			return false
		}
		for k, val := range vm {
			if k == "" {
				return false
			}
			if !validNativeValue(val) {
				return false
			}
		}
	}
	return true
}

// FIELDS is the closed vocabulary: path -> exact per-field validator.
var FIELDS = map[string]func(any) bool{}

func init() {
	FIELDS["reasoning.supported"] = isBool
	FIELDS["reasoning.toggle.supported"] = isBool
	FIELDS["reasoning.toggle.default"] = isBool
	FIELDS["reasoning.toggle.native_parameter"] = isNative
	FIELDS["reasoning.effort.supported"] = isBool
	FIELDS["reasoning.effort.values"] = isStringList
	FIELDS["reasoning.effort.default"] = isNonEmptyString
	FIELDS["reasoning.effort.native_parameter"] = isNative
	FIELDS["reasoning.budget.supported"] = isBool
	FIELDS["reasoning.budget.native_parameter"] = isNative
	for _, k := range []string{"min_tokens", "max_tokens", "default_tokens"} {
		FIELDS["reasoning.budget."+k] = isNonNegInt
	}
	FIELDS["tools.supported"] = isBool
	FIELDS["tools.parallel"] = isBool
	FIELDS["structured_output.supported"] = isBool
	FIELDS["structured_output.json_object"] = isBool
	FIELDS["structured_output.json_schema"] = isBool
	FIELDS["streaming"] = isBool
	FIELDS["protocols.known_lossy_features"] = isStringList
	for _, dir := range []string{"input", "output"} {
		for _, mod := range Modalities {
			FIELDS["modalities."+dir+"."+mod] = isBool
		}
	}
	for _, p := range Protocols {
		FIELDS["protocols.native."+p] = isBool
		FIELDS["protocols.translated."+p] = isBool
	}
	for _, key := range Sampling {
		FIELDS["sampling."+key+".supported"] = isBool
		if key == "samplers" || key == "dry_sequence_breakers" {
			FIELDS["sampling."+key+".default"] = isStringList
		} else {
			FIELDS["sampling."+key+".default"] = isFiniteNumber
		}
		FIELDS["sampling."+key+".native_parameter"] = isNative
		FIELDS["sampling."+key+".constraints"] = isStringList
	}
}

func isValidDialect(d string) bool {
	for _, p := range Protocols {
		if p == d {
			return true
		}
	}
	return false
}

// StaticDiscovery is the freshness for explicit static routes.
func StaticDiscovery() map[string]any {
	return map[string]any{"stale": nil, "age_seconds": nil}
}
