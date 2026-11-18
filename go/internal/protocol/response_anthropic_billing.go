// Gateway billing metadata: narrow validated exclusion for Anthropic usage.
//
// An external gateway in front of Anthropic may attach two usage members
// that have no representation on any downstream dialect:
//
//   - usage.cost: numeric gateway cost (observed as 0).
//   - usage.opencode: object {
//       billing_source:string, list_cost:number, allowance:number,
//       tokens:{input:int, output:int, reasoning:int,
//               cache_read:int, cache_write:int,
//               cache_write_5m:int, cache_write_1h:int}
//     }
//
// Original output/cache counters remain authoritative: this validator never
// invents, adjusts, or extrapolates token accounting, and never forwards
// gateway cost or allowance state. Complete and stream terminal verification
// (required input/output/cache members) is unchanged; only the two known
// gateway members are optionally excluded.
//
// Policy: allowDrop=false (strict, default, native) fails closed with a
// value-free "has no representation" diagnostic when either member is
// present non-null. allowDrop=true (operator compatibility=lossy) validates
// the shape strictly and then deletes the members so translated responses
// carry only authoritative Anthropic accounting. Malformed shapes fail
// closed (invalid response) in both modes; unknown nested members fail
// closed even when dropping, so opaque private data is never silently
// trimmed. Null means absent and is tolerated in both modes.
//
// Shared and reusable: the same shape appears on other upstream rows, so
// Chat/Responses source decoders reuse this validator instead of carrying
// a duplicate.
package protocol

import (
	"encoding/json"
	"math"
	"strings"
)

// validateGatewayBillingMetadata validates the two known gateway billing
// members inside an Anthropic usage object and optionally excludes them.
// obj is the decoded usage map (mutated only to delete validated members
// when allowDrop is true, including explicit nulls). path is the static
// value-free field prefix for diagnostics (for example "response.usage"
// or "message_delta.usage").
func validateGatewayBillingMetadata(obj map[string]json.RawMessage, path string, allowDrop bool) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrep := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream response feature " + gatewayQuotePath(what) + " has no representation"}
	}

	// usage.cost: numeric gateway cost.
	if raw, ok := obj["cost"]; ok {
		if isNull(raw) {
			delete(obj, "cost")
		} else {
			if !isGatewayNumber(raw) {
				return bad
			}
			if !allowDrop {
				return unrep(path + ".cost")
			}
			delete(obj, "cost")
		}
	}

	// usage.opencode: gateway billing object.
	raw, ok := obj["opencode"]
	if !ok {
		return nil
	}
	if isNull(raw) {
		delete(obj, "opencode")
		return nil
	}
	var outer map[string]json.RawMessage
	if err := json.Unmarshal(raw, &outer); err != nil || outer == nil {
		return bad
	}
	for k := range outer {
		switch k {
		case "billing_source", "list_cost", "allowance", "tokens":
		default:
			return unrep(path + ".opencode." + k)
		}
	}
	// billing_source: required string.
	rawBS, ok := outer["billing_source"]
	if !ok || isNull(rawBS) {
		return bad
	}
	var bs string
	if err := json.Unmarshal(rawBS, &bs); err != nil {
		return bad
	}
	// list_cost / allowance: required finite numbers.
	for _, k := range []string{"list_cost", "allowance"} {
		rawN, ok := outer[k]
		if !ok || isNull(rawN) {
			return bad
		}
		if !isGatewayNumber(rawN) {
			return bad
		}
	}
	// tokens: required closed object of non-negative ints.
	rawTokens, ok := outer["tokens"]
	if !ok || isNull(rawTokens) {
		return bad
	}
	var tokens map[string]json.RawMessage
	if err := json.Unmarshal(rawTokens, &tokens); err != nil || tokens == nil {
		return bad
	}
	wantTokens := []string{"input", "output", "reasoning", "cache_read", "cache_write", "cache_write_5m", "cache_write_1h"}
	for k := range tokens {
		known := false
		for _, w := range wantTokens {
			if k == w {
				known = true
				break
			}
		}
		if !known {
			return unrep(path + ".opencode.tokens." + k)
		}
	}
	for _, k := range wantTokens {
		rawN, ok := tokens[k]
		if !ok || isNull(rawN) {
			return bad
		}
		if _, rerr := responseInt(rawN); rerr != nil {
			return bad
		}
	}
	if !allowDrop {
		return unrep(path + ".opencode")
	}
	delete(obj, "opencode")
	return nil
}

// isGatewayNumber reports whether raw is a finite JSON number literal
// (integer or float, quoted strings rejected). Sign and magnitude are not
// otherwise interpreted: the value is never carried into accounting.
func isGatewayNumber(raw json.RawMessage) bool {
	lit := strings.TrimSpace(string(raw))
	if lit == "" || lit[0] == '"' {
		return false
	}
	var n json.Number
	if err := json.Unmarshal(raw, &n); err != nil {
		return false
	}
	f, err := n.Float64()
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
		return false
	}
	return true
}

// gatewayQuotePath quotes a field path for value-free diagnostics without
// importing strconv at call sites that already format elsewhere.
func gatewayQuotePath(s string) string {
	return "\"" + s + "\""
}
