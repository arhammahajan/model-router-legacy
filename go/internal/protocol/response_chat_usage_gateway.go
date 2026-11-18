// Chat gateway usage extensions: bounded lossy validation for DeepSeek-class
// gateway accounting members observed on a native live terminal frame.
//
// Observed wire shape (Chat usage object):
//   {"prompt_tokens":36,"completion_tokens":18,"total_tokens":54,
//    "prompt_tokens_details":{"cached_tokens":0},
//    "completion_tokens_details":{"reasoning_tokens":15},
//    "cost":0,
//    "opencode":{"billing_source":string,"list_cost":number,
//      "allowance":number,
//      "tokens":{"input":36,"output":18,"reasoning":15,
//        "cache_read":0,"cache_write_5m":0,"cache_write_1h":0}}}
//
// Policy (narrow lossy, decoder-side only):
//   - Strict decoders (DecodeChatResponse, NewChatStreamDecoder) reject
//     cost/opencode as unknown members (502 has-no-representation). The
//     WithPolicy decoders (DecodeChatResponseWithPolicy,
//     NewChatStreamDecoderWithPolicy) accept and drop them after bounded
//     validation when allowPrivateDrop (lossy compat) is true.
//   - Validation is bounded and safe: objects are closed (unknown members
//     fail even in lossy), numbers are finite non-negative with literal
//     bounds, strings are bounded UTF-8. Diagnostics are value-free field
//     paths only; upstream values are never echoed.
//   - Dropped bytes never enter the IR: authoritative top scalar equations
//     (total == prompt+completion, cached <= prompt, reasoning <=
//     completion) are enforced from the top scalars only. Gateway
//     accounting (opencode.tokens, cost, list_cost, allowance) is never
//     used to derive, satisfy, or cross-check totals. Mismatched gateway
//     numbers still decode as long as the top scalars are exact.
//   - Nonzero media shares (audio_tokens, image_tokens, prediction shares)
//     and any other unknown usage members still fail closed even in lossy;
//     only the two known gateway members (cost, opencode with the closed
//     shape below) are dropped.
package protocol

import (
	"encoding/json"
	"math"
	"strings"
	"unicode/utf8"
)

// validateChatGatewayUsage validates the two known gateway members of a
// Chat usage object in lossy mode and drops them. rawCost/rawOpencode are
// the member values (nil when absent). Null reads as absent. Non-null
// values are validated for bounded safe shape/number types; failures are
// 502s with value-free paths, never echoing upstream data.
func validateChatGatewayUsage(rawCost, rawOpencode json.RawMessage, lim Limits) *RouterError {
	if len(rawCost) != 0 && !isNull(rawCost) {
		if rerr := validateChatGatewayNumber(rawCost, "response.usage.cost", lim); rerr != nil {
			return rerr
		}
	}
	if len(rawOpencode) != 0 && !isNull(rawOpencode) {
		if rerr := validateChatGatewayOpencode(rawOpencode, lim); rerr != nil {
			return rerr
		}
	}
	return nil
}

// validateChatGatewayNumber validates one gateway float/int counter:
// finite JSON number >= 0 with a bounded literal. Malformed types
// (strings, bools, objects, arrays, fractions for int contexts are handled
// by callers) fail as invalid responses; negative/non-finite fail the same
// way. Diagnostics never echo the value.
func validateChatGatewayNumber(raw json.RawMessage, what string, lim Limits) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if len(raw) > 1024 {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream response exceeds the size bound"}
	}
	_ = lim
	_ = what
	lit := strings.TrimSpace(string(raw))
	if lit == "" {
		return bad
	}
	// Reject quoted literals explicitly: encoding/json would otherwise
	// need a type error, but the literal check keeps diagnostics
	// value-free and stable.
	if lit[0] == '"' || lit[0] == '\'' {
		return bad
	}
	var n json.Number
	if err := json.Unmarshal(raw, &n); err != nil {
		return bad
	}
	f, err := n.Float64()
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) || f < 0 {
		return bad
	}
	return nil
}

// validateChatGatewayOpencode validates the closed opencode object:
// {billing_source:string, list_cost:number, allowance:number,
//  tokens:{input,output,reasoning,cache_read,cache_write_5m,cache_write_1h:int}}.
// Unknown members fail closed even in lossy; present numbers are bounded;
// strings are bounded UTF-8. All failures are value-free.
func validateChatGatewayOpencode(raw json.RawMessage, lim Limits) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if len(raw) > lim.MaxArgsChars {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream response exceeds the size bound"}
	}
	obj, rerr := chatResponseObject(raw, map[string]bool{
		"billing_source": true, "list_cost": true, "allowance": true, "tokens": true,
	}, "response.usage.opencode")
	if rerr != nil {
		return rerr
	}
	if rawBS, ok := obj["billing_source"]; ok && !isNull(rawBS) {
		var s string
		if err := json.Unmarshal(rawBS, &s); err != nil {
			return bad
		}
		if !utf8.ValidString(s) {
			return bad
		}
		if len(s) > 1024 {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream response exceeds the size bound"}
		}
		// Value never echoed; only shape validated.
		_ = s
	}
	for _, k := range []string{"list_cost", "allowance"} {
		if rawN, ok := obj[k]; ok && !isNull(rawN) {
			if rerr := validateChatGatewayNumber(rawN, "response.usage.opencode."+k, lim); rerr != nil {
				return rerr
			}
		}
	}
	if rawTokens, ok := obj["tokens"]; ok && !isNull(rawTokens) {
		if len(rawTokens) > lim.MaxArgsChars {
			return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream response exceeds the size bound"}
		}
		tobj, rerr := chatResponseObject(rawTokens, map[string]bool{
			"input": true, "output": true, "reasoning": true,
			"cache_read": true, "cache_write_5m": true, "cache_write_1h": true,
		}, "response.usage.opencode.tokens")
		if rerr != nil {
			return rerr
		}
		for _, k := range []string{"input", "output", "reasoning", "cache_read", "cache_write_5m", "cache_write_1h"} {
			rawN, ok := tobj[k]
			if !ok || isNull(rawN) {
				continue
			}
			// Gateway token shares are integers; fractions/quoted/negatives
			// fail as invalid, never silently coerced. Values are dropped
			// after validation, never cross-checked against top totals.
			if _, rerr := responseInt(rawN); rerr != nil {
				return bad
			}
		}
		// Explicitly distinguish unknown structures: chatResponseObject
		// above already failed unknown token members with a value-free
		// has-no-representation path. Nonzero values here are allowed
		// (they are gateway accounting, not media); media shares live in
		// prompt/completion details and still fail there when nonzero.
		_ = tobj
	}
	// Unknown opencode members already failed via chatResponseObject with a
	// value-free path. Dropped bytes never enter the IR.
	return nil
}
