package capability

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
)

// --- value copy / normalization ---

func copyAny(v any) any {
	switch n := v.(type) {
	case nil:
		return nil
	case bool, string, int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64, float32, float64, json.Number:
		return n
	case []string:
		return append([]string(nil), n...)
	case NativeParam:
		cp := NativeParam{Protocol: n.Protocol, Path: n.Path}
		if n.Values != nil {
			cp.Values = make(map[string]any, len(n.Values))
			for k, val := range n.Values {
				cp.Values[k] = copyAny(val)
			}
		}
		return cp
	case *NativeParam:
		if n == nil {
			return nil
		}
		cp := NativeParam{Protocol: n.Protocol, Path: n.Path}
		if n.Values != nil {
			cp.Values = make(map[string]any, len(n.Values))
			for k, val := range n.Values {
				cp.Values[k] = copyAny(val)
			}
		}
		return cp
	case []any:
		out := make([]any, len(n))
		for i, e := range n {
			out[i] = copyAny(e)
		}
		return out
	case map[string]any:
		out := make(map[string]any, len(n))
		for k, e := range n {
			out[k] = copyAny(e)
		}
		return out
	default:
		rv := reflect.ValueOf(v)
		switch rv.Kind() {
		case reflect.Slice, reflect.Array:
			out := make([]any, rv.Len())
			for i := 0; i < rv.Len(); i++ {
				out[i] = copyAny(rv.Index(i).Interface())
			}
			return out
		case reflect.Map:
			if rv.Type().Key().Kind() == reflect.String {
				out := make(map[string]any, rv.Len())
				iter := rv.MapRange()
				for iter.Next() {
					out[iter.Key().String()] = copyAny(iter.Value().Interface())
				}
				return out
			}
		}
		return v
	}
}

func toNativeParam(v any) (NativeParam, bool) {
	m, ok := asStrMap(v)
	if !ok || !isNative(v) {
		return NativeParam{}, false
	}
	proto, _ := m["protocol"].(string)
	path, _ := m["path"].(string)
	var vals map[string]any
	if raw, has := m["values"]; has {
		vm, _ := asStrMap(raw)
		vals = make(map[string]any, len(vm))
		for k, val := range vm {
			switch n := val.(type) {
			case int:
				vals[k] = int64(n)
			case int8:
				vals[k] = int64(n)
			case int16:
				vals[k] = int64(n)
			case int32:
				vals[k] = int64(n)
			case int64:
				vals[k] = n
			default:
				vals[k] = val
			}
		}
	}
	return NativeParam{Protocol: proto, Path: path, Values: vals}, true
}

// normalizeStorage converts validated raw values to typed storage.
func normalizeStorage(path string, v any) any {
	if v == nil {
		return nil
	}
	val, ok := FIELDS[path]
	if !ok {
		if strings.HasPrefix(path, "limits.") {
			switch n := v.(type) {
			case int:
				return int64(n)
			case int8:
				return int64(n)
			case int16:
				return int64(n)
			case int32:
				return int64(n)
			default:
				return copyAny(v)
			}
		}
		return copyAny(v)
	}
	_ = val
	if strings.HasSuffix(path, ".native_parameter") {
		if np, ok := toNativeParam(v); ok {
			return np
		}
		if np, ok := v.(NativeParam); ok {
			cp := np
			if np.Values != nil {
				cp.Values = make(map[string]any, len(np.Values))
				for k, e := range np.Values {
					cp.Values[k] = copyAny(e)
				}
			}
			return cp
		}
		return copyAny(v)
	}
	if strings.HasSuffix(path, ".values") || strings.HasSuffix(path, ".constraints") || path == "protocols.known_lossy_features" {
		if ss, ok := toStringSlice(v); ok {
			return append([]string(nil), ss...)
		}
		return copyAny(v)
	}
	switch n := v.(type) {
	case int:
		return int64(n)
	case int8:
		return int64(n)
	case int16:
		return int64(n)
	case int32:
		return int64(n)
	default:
		return copyAny(v)
	}
}

func valuesEqual(a, b any) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	return reflect.DeepEqual(normalizeCompare(a), normalizeCompare(b))
}

func normalizeCompare(v any) any {
	switch n := v.(type) {
	case int:
		return int64(n)
	case int8:
		return int64(n)
	case int16:
		return int64(n)
	case int32:
		return int64(n)
	case NativeParam:
		out := map[string]any{"protocol": n.Protocol, "path": n.Path}
		if n.Values != nil {
			out["values"] = n.Values
		}
		return out
	default:
		return v
	}
}

// --- Contract construction ---

// Empty returns the unknown skeleton plus configured transport claims.
func Empty(dialect string) Contract {
	c := Contract{
		Sources: map[string]*Source{},
		Facts:   map[string]Fact{},
		Limits:  map[string]Fact{},
	}
	for path := range FIELDS {
		c.Facts[path] = Fact{Value: nil, Source: nil, Kind: KindUnknown}
	}
	for _, k := range Limits {
		c.Limits[k] = Fact{Value: nil, Source: nil, Kind: KindUnknown}
	}
	if isValidDialect(dialect) {
		c.Put("protocols.native."+dialect, true, strPtr("routing.dialect"), KindConfigured)
		for _, p := range Protocols {
			c.Put("protocols.translated."+p, p != dialect, strPtr("routing.adapters"), KindConfigured)
		}
	}
	ver := "configured transport and adapter paths only"
	c.Sources["routing"] = &Source{Verification: &ver}
	return c
}

func strPtr(s string) *string { v := s; return &v }

// Put keeps displaced evidence for conflicts, including explicit nulls.
func (c *Contract) Put(path string, value any, source *string, kind string) {
	typed := normalizeStorage(path, value)
	var prev Fact
	var isLimit bool
	var limitKey string
	if strings.HasPrefix(path, "limits.") {
		isLimit = true
		limitKey = strings.TrimPrefix(path, "limits.")
		if f, ok := c.Limits[limitKey]; ok {
			prev = f
		} else {
			prev = Fact{Kind: KindUnknown}
		}
	} else {
		if f, ok := c.Facts[path]; ok {
			prev = f
		} else {
			prev = Fact{Kind: KindUnknown}
		}
	}
	var srcCopy *string
	if source != nil {
		v := *source
		srcCopy = &v
	}
	result := Fact{Value: typed, Source: srcCopy, Kind: kind}
	var conflicts []Fact
	conflicts = append(conflicts, prev.Conflicts...)
	if prev.Value != nil && !valuesEqual(prev.Value, typed) {
		ev := Fact{Value: copyAny(prev.Value), Kind: prev.Kind}
		if prev.Source != nil {
			v := *prev.Source
			ev.Source = &v
		}
		conflicts = append(conflicts, ev)
	}
	if len(conflicts) > 0 {
		result.Conflicts = conflicts
	}
	if isLimit {
		c.Limits[limitKey] = result
		return
	}
	c.Facts[path] = result
}

// Get returns the leaf value (nil when unknown).
func (c *Contract) Get(path string) any {
	if strings.HasPrefix(path, "limits.") {
		if f, ok := c.Limits[strings.TrimPrefix(path, "limits.")]; ok {
			return f.Value
		}
		return nil
	}
	if f, ok := c.Facts[path]; ok {
		return f.Value
	}
	return nil
}

func getAsInt(v any) (int64, bool) {
	switch n := v.(type) {
	case int:
		return int64(n), true
	case int8:
		return int64(n), true
	case int16:
		return int64(n), true
	case int32:
		return int64(n), true
	case int64:
		return n, true
	}
	return 0, false
}

// CheckRelations validates budget and effort relations.
func (c *Contract) CheckRelations() error {
	var lo, hi *int64
	if v := c.Get("reasoning.budget.min_tokens"); v != nil {
		if n, ok := getAsInt(v); ok {
			lo = &n
		}
	}
	if v := c.Get("reasoning.budget.max_tokens"); v != nil {
		if n, ok := getAsInt(v); ok {
			hi = &n
		}
	}
	if lo != nil && hi != nil && *lo > *hi {
		return fmt.Errorf("reasoning.budget: min_tokens exceeds max_tokens")
	}
	if v := c.Get("reasoning.budget.default_tokens"); v != nil {
		if n, ok := getAsInt(v); ok {
			if (lo != nil && n < *lo) || (hi != nil && n > *hi) {
				return fmt.Errorf("reasoning.budget.default_tokens: outside the budget range")
			}
		}
	}
	values := c.Get("reasoning.effort.values")
	def := c.Get("reasoning.effort.default")
	if values != nil && def != nil {
		if ss, ok := toStringSlice(values); ok {
			if ds, ok := def.(string); ok {
				found := false
				for _, s := range ss {
					if s == ds {
						found = true
						break
					}
				}
				if !found {
					return fmt.Errorf("reasoning.effort.default: absent from effort values")
				}
			}
		}
	}
	return nil
}

// Normalize suppresses dependents of an explicit false and repairs
// sparse-override cross-layer conflicts toward the explicit assertion.
func (c *Contract) Normalize() {
	roots := []string{"reasoning", "reasoning.toggle", "reasoning.effort", "reasoning.budget", "tools", "structured_output"}
	for _, k := range Sampling {
		roots = append(roots, "sampling."+k)
	}
	for _, root := range roots {
		sup, ok := c.Facts[root+".supported"]
		if !ok || sup.Value != false {
			continue
		}
		for path := range FIELDS {
			if !strings.HasPrefix(path, root+".") || path == root+".supported" {
				continue
			}
			var negative any
			if strings.HasSuffix(path, ".supported") || path == "tools.parallel" ||
				path == "structured_output.json_object" || path == "structured_output.json_schema" {
				negative = false
			}
			c.Put(path, negative, sup.Source, sup.Kind)
		}
	}
	loRaw, hiRaw := c.Get("reasoning.budget.min_tokens"), c.Get("reasoning.budget.max_tokens")
	lo, loOK := getAsInt(loRaw)
	hi, hiOK := getAsInt(hiRaw)
	if loOK && hiOK && loRaw != nil && hiRaw != nil && lo > hi {
		lowFact := c.Facts["reasoning.budget.min_tokens"]
		key := "reasoning.budget.min_tokens"
		if lowFact.Kind == KindOverride {
			key = "reasoning.budget.max_tokens"
		}
		c.Put(key, nil, strPtr("validation.budget_range"), KindConflict)
	}
	defRaw := c.Get("reasoning.budget.default_tokens")
	if defRaw != nil {
		if def, ok := getAsInt(defRaw); ok {
			lo2, lo2OK := getAsInt(c.Get("reasoning.budget.min_tokens"))
			hi2, hi2OK := getAsInt(c.Get("reasoning.budget.max_tokens"))
			hasLo := c.Get("reasoning.budget.min_tokens") != nil && lo2OK
			hasHi := c.Get("reasoning.budget.max_tokens") != nil && hi2OK
			if hasLo && def < lo2 {
				key := "reasoning.budget.default_tokens"
				if c.Facts["reasoning.budget.default_tokens"].Kind != KindOverride {
					key = "reasoning.budget.min_tokens"
					// Python prefers the explicit assertion: if default is
					// override keep default, withdraw the bound; else
					// withdraw default. Recompute per actual rule below.
				}
				if c.Facts["reasoning.budget.default_tokens"].Kind == KindOverride {
					c.Put("reasoning.budget.min_tokens", nil, strPtr("validation.budget_default"), KindConflict)
				} else {
					_ = key
					c.Put("reasoning.budget.default_tokens", nil, strPtr("validation.budget_default"), KindConflict)
				}
			} else if hasHi && def > hi2 {
				if c.Facts["reasoning.budget.default_tokens"].Kind == KindOverride {
					c.Put("reasoning.budget.max_tokens", nil, strPtr("validation.budget_default"), KindConflict)
				} else {
					c.Put("reasoning.budget.default_tokens", nil, strPtr("validation.budget_default"), KindConflict)
				}
			}
		}
	}
	values, def := c.Get("reasoning.effort.values"), c.Get("reasoning.effort.default")
	if values != nil && def != nil {
		if ss, ok := toStringSlice(values); ok {
			if ds, ok := def.(string); ok && ds != "" {
				found := false
				for _, s := range ss {
					if s == ds {
						found = true
						break
					}
				}
				if !found {
					if c.Facts["reasoning.effort.default"].Kind == KindOverride {
						c.Put("reasoning.effort.values", nil, strPtr("validation.effort_default"), KindConflict)
					} else {
						c.Put("reasoning.effort.default", nil, strPtr("validation.effort_default"), KindConflict)
					}
				}
			}
		}
	}
}

// Clone deep-copies the contract.
func (c Contract) Clone() Contract {
	out := Contract{
		Sources: make(map[string]*Source, len(c.Sources)),
		Facts:   make(map[string]Fact, len(c.Facts)),
		Limits:  make(map[string]Fact, len(c.Limits)),
	}
	for k, s := range c.Sources {
		cp := *s
		if s.Verification != nil {
			v := *s.Verification
			cp.Verification = &v
		}
		if s.Endpoint != nil {
			v := *s.Endpoint
			cp.Endpoint = &v
		}
		if s.Available != nil {
			v := *s.Available
			cp.Available = &v
		}
		if s.Applicable != nil {
			v := *s.Applicable
			cp.Applicable = &v
		}
		if s.StaleAfterSeconds != nil {
			v := *s.StaleAfterSeconds
			cp.StaleAfterSeconds = &v
		}
		if s.AgeSeconds != nil {
			v := *s.AgeSeconds
			cp.AgeSeconds = &v
		}
		if s.Stale != nil {
			v := *s.Stale
			cp.Stale = &v
		}
		var ra any = s.RetrievedAt
		if s.RetrievedAt != nil {
			ra = copyAny(s.RetrievedAt)
		}
		cp.RetrievedAt = ra
		out.Sources[k] = &cp
	}
	for k, f := range c.Facts {
		out.Facts[k] = copyFact(f)
	}
	for k, f := range c.Limits {
		out.Limits[k] = copyFact(f)
	}
	if c.Freshness != nil {
		out.Freshness = deepCopyMap(c.Freshness)
	}
	return out
}

func copyFact(f Fact) Fact {
	out := Fact{Value: copyAny(normalizeStorageKeep(f.Value)), Kind: f.Kind}
	if f.Source != nil {
		v := *f.Source
		out.Source = &v
	}
	if len(f.Conflicts) > 0 {
		out.Conflicts = make([]Fact, len(f.Conflicts))
		for i, e := range f.Conflicts {
			ec := Fact{Value: copyAny(e.Value), Kind: e.Kind}
			if e.Source != nil {
				v := *e.Source
				ec.Source = &v
			}
			out.Conflicts[i] = ec
		}
	}
	// Re-wrap typed values that copyAny flattened (NativeParam stays).
	if np, ok := f.Value.(NativeParam); ok {
		cp := np
		if np.Values != nil {
			cp.Values = make(map[string]any, len(np.Values))
			for k, v := range np.Values {
				cp.Values[k] = copyAny(v)
			}
		}
		out.Value = cp
	}
	return out
}

func normalizeStorageKeep(v any) any { return v }

func deepCopyMap(m map[string]any) map[string]any {
	out := make(map[string]any, len(m))
	for k, v := range m {
		out[k] = deepCopyAny(v)
	}
	return out
}

func deepCopyAny(v any) any {
	switch n := v.(type) {
	case map[string]any:
		return deepCopyMap(n)
	case []any:
		out := make([]any, len(n))
		for i, e := range n {
			out[i] = deepCopyAny(e)
		}
		return out
	case []string:
		return append([]string(nil), n...)
	default:
		return copyAny(v)
	}
}
