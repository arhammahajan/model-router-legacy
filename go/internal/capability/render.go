package capability

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strings"
	"time"
)

// --- flatten / validate / apply / render ---

func flatten(raw any, prefix string) (map[string]any, error) {
	if prefix != "" {
		if _, isLeaf := FIELDS[prefix]; isLeaf {
			if raw != nil && !FIELDS[prefix](raw) {
				return nil, fmt.Errorf("%s: invalid capability value", prefix)
			}
			return map[string]any{prefix: raw}, nil
		}
	}
	m, ok := asStrMap(raw)
	if !ok || len(m) == 0 {
		if prefix == "" {
			return nil, fmt.Errorf("override: expected a nonempty capability object")
		}
		return nil, fmt.Errorf("%s: expected a nonempty capability object", prefix)
	}
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	result := map[string]any{}
	for _, key := range keys {
		if strings.Contains(key, ".") {
			if prefix == "" {
				return nil, fmt.Errorf("%s: capability keys must be simple field names", prefix)
			}
			return nil, fmt.Errorf("%s: capability keys must be simple field names", prefix)
		}
		path := key
		if prefix != "" {
			path = prefix + "." + key
		}
		if _, isLeaf := FIELDS[path]; !isLeaf {
			isPrefix := false
			for p := range FIELDS {
				if strings.HasPrefix(p, path+".") {
					isPrefix = true
					break
				}
			}
			if !isPrefix {
				return nil, fmt.Errorf("%s: unknown capability field", path)
			}
		}
		sub, err := flatten(m[key], path)
		if err != nil {
			return nil, err
		}
		for k, v := range sub {
			result[k] = v
		}
	}
	return result, nil
}

// ValidateOverrides ports router_metadata.validate_overrides exactly.
func ValidateOverrides(raw any) (map[string]map[string]any, error) {
	m, ok := asStrMap(raw)
	if !ok {
		return nil, fmt.Errorf("capabilities.overrides: must be a table/object")
	}
	// nil map (absent) yields empty result.
	if m == nil {
		return map[string]map[string]any{}, nil
	}
	result := make(map[string]map[string]any, len(m))
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, model := range keys {
		if model == "" || model != strings.TrimSpace(model) {
			return nil, fmt.Errorf("capabilities.overrides: expected exact nonempty public model IDs")
		}
		flat, err := flatten(m[model], "")
		if err != nil {
			return nil, fmt.Errorf("capabilities.overrides[%q]: %v", model, err)
		}
		probe := Empty("openai-chat")
		ApplyOverrides(&probe, flat)
		if err := probe.CheckRelations(); err != nil {
			return nil, fmt.Errorf("capabilities.overrides[%q]: %v", model, err)
		}
		result[model] = flat
	}
	return result, nil
}

// CloneOverrides copies validated overrides across the snapshot ownership boundary.
func CloneOverrides(values map[string]map[string]any) map[string]map[string]any {
	out := make(map[string]map[string]any, len(values))
	for name, fields := range values {
		cp := make(map[string]any, len(fields))
		for path, value := range fields {
			cp[path] = copyAny(value)
		}
		out[name] = cp
	}
	return out
}

// ApplyOverrides ports router_metadata.apply_overrides.
func ApplyOverrides(c *Contract, values map[string]any) {
	keys := make([]string, 0, len(values))
	for k := range values {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, path := range keys {
		src := "override." + path
		c.Put(path, values[path], &src, KindOverride)
	}
	if len(values) > 0 {
		ver := "operator assertion"
		c.Sources["override"] = &Source{Verification: &ver}
	}
}

// Render ports router_metadata.render: deep-copy, apply, normalize,
// attach freshness.discovery, derive source age/stale at read time.
func Render(base Contract, overrides map[string]any, discovery map[string]any, nowWall float64) Contract {
	result := base.Clone()
	if overrides == nil {
		overrides = map[string]any{}
	}
	ApplyOverrides(&result, overrides)
	result.Normalize()
	discCopy := map[string]any{}
	if discovery != nil {
		discCopy = deepCopyMap(discovery)
	}
	result.Freshness = map[string]any{"discovery": discCopy}
	discStale, _ := discCopy["stale"]
	for _, src := range result.Sources {
		var age *float64
		hasRetrieved := false
		var retrieved float64
		switch r := src.RetrievedAt.(type) {
		case nil:
		case int:
			retrieved, hasRetrieved = float64(r), true
		case int8:
			retrieved, hasRetrieved = float64(r), true
		case int16:
			retrieved, hasRetrieved = float64(r), true
		case int32:
			retrieved, hasRetrieved = float64(r), true
		case int64:
			retrieved, hasRetrieved = float64(r), true
		case uint, uint8, uint16, uint32, uint64:
			if f, ok := toFloat(src.RetrievedAt); ok {
				retrieved, hasRetrieved = f, true
			}
		case float32:
			f := float64(r)
			if !math.IsNaN(f) && !math.IsInf(f, 0) {
				retrieved, hasRetrieved = f, true
			}
		case float64:
			if !math.IsNaN(r) && !math.IsInf(r, 0) {
				retrieved, hasRetrieved = r, true
			}
		case json.Number:
			if f, err := r.Float64(); err == nil && !math.IsNaN(f) && !math.IsInf(f, 0) {
				retrieved, hasRetrieved = f, true
			}
		case string:
			if ts, ok := parseRetrievedTime(r); ok {
				retrieved, hasRetrieved = ts, true
			}
		}
		if hasRetrieved {
			a := nowWall - retrieved
			if a < 0 {
				a = 0
			}
			age = &a
		}
		src.AgeSeconds = age
		if age == nil {
			src.Stale = nil
		} else if src.StaleAfterSeconds != nil {
			b := *age >= *src.StaleAfterSeconds
			src.Stale = &b
		} else {
			if b, ok := discStale.(bool); ok {
				bb := b
				src.Stale = &bb
			} else {
				src.Stale = nil
			}
		}
	}
	return result
}

func toFloat(v any) (float64, bool) {
	switch n := v.(type) {
	case uint:
		return float64(n), true
	case uint8:
		return float64(n), true
	case uint16:
		return float64(n), true
	case uint32:
		return float64(n), true
	case uint64:
		return float64(n), true
	}
	return 0, false
}

func parseRetrievedTime(s string) (float64, bool) {
	tStr := s
	if strings.HasSuffix(tStr, "Z") {
		tStr = tStr[:len(tStr)-1] + "+00:00"
	}
	layouts := []string{
		time.RFC3339Nano, time.RFC3339,
		"2006-01-02T15:04:05.99999999907:00",
		"2006-01-02T15:04:05.999999999",
		"2006-01-02 15:04:05.99999999907:00",
		"2006-01-02 15:04:05.999999999",
		"2006-01-02T15:04:05",
		"2006-01-02",
	}
	for _, l := range layouts {
		if t, err := time.Parse(l, tStr); err == nil {
			return float64(t.UnixNano()) / 1e9, true
		}
	}
	return 0, false
}

// --- JSON rendering (nested shape mirrors Python) ---

func setNested(root map[string]any, path string, value any) {
	parts := strings.Split(path, ".")
	cur := root
	for _, p := range parts[:len(parts)-1] {
		next, ok := cur[p].(map[string]any)
		if !ok {
			next = map[string]any{}
			cur[p] = next
		}
		cur = next
	}
	cur[parts[len(parts)-1]] = value
}

func marshalValue(v any) any {
	switch n := v.(type) {
	case NativeParam:
		m := map[string]any{"protocol": n.Protocol, "path": n.Path}
		if n.Values != nil {
			m["values"] = n.Values
		}
		return m
	case *NativeParam:
		if n == nil {
			return nil
		}
		return marshalValue(*n)
	default:
		return v
	}
}

func (f Fact) toMap() map[string]any {
	m := map[string]any{
		"value":  marshalValue(f.Value),
		"source": nil,
		"kind":   f.Kind,
	}
	if f.Source != nil {
		m["source"] = *f.Source
	}
	if len(f.Conflicts) > 0 {
		arr := make([]any, 0, len(f.Conflicts))
		for _, e := range f.Conflicts {
			em := map[string]any{
				"value":  marshalValue(e.Value),
				"source": nil,
				"kind":   e.Kind,
			}
			if e.Source != nil {
				em["source"] = *e.Source
			}
			arr = append(arr, em)
		}
		m["conflicts"] = arr
	}
	return m
}

func (s *Source) toMap(includeAge bool) map[string]any {
	m := map[string]any{}
	if s.RetrievedAt != nil {
		m["retrieved_at"] = s.RetrievedAt
	}
	if s.StaleAfterSeconds != nil {
		m["stale_after_seconds"] = *s.StaleAfterSeconds
	}
	if s.Verification != nil {
		m["verification"] = *s.Verification
	}
	if s.Endpoint != nil {
		m["endpoint"] = *s.Endpoint
	}
	if s.Available != nil {
		m["available"] = *s.Available
	}
	if s.Applicable != nil {
		m["applicable"] = *s.Applicable
	}
	if includeAge {
		if s.AgeSeconds != nil {
			m["age_seconds"] = *s.AgeSeconds
		} else {
			m["age_seconds"] = nil
		}
		if s.Stale != nil {
			m["stale"] = *s.Stale
		} else {
			m["stale"] = nil
		}
	}
	return m
}

// MarshalJSON renders the nested contract shape.
func (c Contract) MarshalJSON() ([]byte, error) {
	root := map[string]any{"schema_version": 1}
	srcMap := make(map[string]any, len(c.Sources))
	includeAge := c.Freshness != nil
	for name, src := range c.Sources {
		srcMap[name] = src.toMap(includeAge)
	}
	root["sources"] = srcMap
	paths := make([]string, 0, len(c.Facts))
	for p := range c.Facts {
		paths = append(paths, p)
	}
	sort.Strings(paths)
	for _, p := range paths {
		setNested(root, p, c.Facts[p].toMap())
	}
	limMap := make(map[string]any, len(c.Limits))
	for k, f := range c.Limits {
		limMap[k] = f.toMap()
	}
	root["limits"] = limMap
	if c.Freshness != nil {
		root["freshness"] = c.Freshness
	}
	return json.Marshal(root)
}
