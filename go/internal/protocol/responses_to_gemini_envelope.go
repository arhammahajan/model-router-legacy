// Responses -> Gemini envelope validation: the full Responses response
// object with documented request echoes and Gemini diagnostics.
// See responses_to_gemini_json.go for the translation entry point.

package protocol

import (
	"encoding/json"
	"fmt"
	"strings"
)

// r2gValidateResponseEnvelope validates the full Responses response
// envelope, allowing documented request echoes with defaults while
// failing unrepresentable non-default features and unknown non-null
// members. Diagnostics name the Gemini representation.
func r2gValidateResponseEnvelope(raw json.RawMessage) (map[string]json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	unrepresentable := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no Gemini representation", what)}
	}
	var top map[string]json.RawMessage
	if err := json.Unmarshal(raw, &top); err != nil || top == nil {
		return nil, bad
	}
	core := map[string]bool{
		"id": true, "object": true, "created_at": true, "model": true,
		"status": true, "output": true, "usage": true,
		"error": true, "incomplete_details": true,
	}
	for k, v := range top {
		if core[k] {
			continue
		}
		if isNull(v) {
			continue
		}
		switch k {
		case "background":
			var b bool
			if err := json.Unmarshal(v, &b); err != nil {
				return nil, bad
			}
			if b {
				return nil, unrepresentable("response.background")
			}
		case "instructions":
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return nil, bad
			}
		case "max_output_tokens":
			if _, rerr := responseInt(v); rerr != nil {
				return nil, bad
			}
		case "parallel_tool_calls":
			var b bool
			if err := json.Unmarshal(v, &b); err != nil {
				return nil, bad
			}
		case "previous_response_id":
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return nil, bad
			}
		case "reasoning":
			var obj map[string]json.RawMessage
			if err := json.Unmarshal(v, &obj); err != nil || obj == nil {
				return nil, bad
			}
			for rk, rv := range obj {
				switch rk {
				case "effort":
					if isNull(rv) {
						continue
					}
					var s string
					if err := json.Unmarshal(rv, &s); err != nil {
						return nil, bad
					}
					switch s {
					case "none", "minimal", "low", "medium", "high", "xhigh", "max":
					default:
						return nil, bad
					}
				case "summary":
					if isNull(rv) {
						continue
					}
					// Top-level reasoning.summary is an echo of the request
					// control (auto|concise|detailed), not the output
					// reasoning-item summary array. See Responses create:
					// https://developers.openai.com/api/reference/resources/responses/methods/create
					var s string
					if err := json.Unmarshal(rv, &s); err != nil {
						return nil, bad
					}
					switch s {
					case "auto", "concise", "detailed":
					default:
						return nil, bad
					}
				case "generate_summary":
					if isNull(rv) {
						continue
					}
					var s string
					if err := json.Unmarshal(rv, &s); err != nil {
						return nil, bad
					}
					switch s {
					case "auto", "concise", "detailed":
					default:
						return nil, bad
					}
				case "context":
					if isNull(rv) {
						continue
					}
					var s string
					if err := json.Unmarshal(rv, &s); err != nil {
						return nil, bad
					}
					switch s {
					case "auto", "current_turn", "all_turns":
					default:
						return nil, bad
					}
				case "mode":
					if isNull(rv) {
						continue
					}
					var s string
					if err := json.Unmarshal(rv, &s); err != nil {
						return nil, bad
					}
					switch s {
					case "standard", "pro":
					default:
						return nil, bad
					}
				default:
					if isNull(rv) {
						continue
					}
					return nil, unrepresentable("response.reasoning." + rk)
				}
			}
		case "store":
			var b bool
			if err := json.Unmarshal(v, &b); err != nil {
				return nil, bad
			}
		case "temperature", "top_p":
			lit := strings.TrimSpace(string(v))
			if lit == "" || lit[0] == '"' || lit[0] == '\'' {
				return nil, bad
			}
			var n json.Number
			if err := json.Unmarshal(v, &n); err != nil {
				return nil, bad
			}
			if _, err := n.Float64(); err != nil {
				return nil, bad
			}
		case "text":
			var obj map[string]json.RawMessage
			if err := json.Unmarshal(v, &obj); err != nil || obj == nil {
				return nil, bad
			}
			for tk, tv := range obj {
				if tk != "format" {
					if isNull(tv) {
						continue
					}
					return nil, unrepresentable("response.text." + tk)
				}
				var fmtObj map[string]json.RawMessage
				if err := json.Unmarshal(tv, &fmtObj); err != nil || fmtObj == nil {
					return nil, bad
				}
				for fk, fv := range fmtObj {
					if fk != "type" {
						if isNull(fv) {
							continue
						}
						return nil, unrepresentable("response.text.format." + fk)
					}
					var t string
					if err := json.Unmarshal(fv, &t); err != nil || t != "text" {
						if err != nil {
							return nil, bad
						}
						return nil, unrepresentable("response.text.format.type")
					}
				}
			}
		case "tool_choice":
			var s string
			if err := json.Unmarshal(v, &s); err == nil {
				if s != "auto" && s != "none" && s != "required" {
					return nil, bad
				}
			} else {
				var obj map[string]json.RawMessage
				if err := json.Unmarshal(v, &obj); err != nil || obj == nil {
					return nil, bad
				}
			}
		case "tools":
			var arr []json.RawMessage
			if err := json.Unmarshal(v, &arr); err != nil {
				return nil, bad
			}
		case "truncation":
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return nil, bad
			}
			if s != "auto" && s != "disabled" {
				return nil, unrepresentable("response.truncation")
			}
		case "user":
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return nil, bad
			}
		case "metadata":
			var obj map[string]json.RawMessage
			if err := json.Unmarshal(v, &obj); err != nil || obj == nil {
				return nil, bad
			}
		case "service_tier":
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return nil, bad
			}
		case "completed_at":
			if rerr := r2cValidateCreatedAt(v); rerr != nil {
				return nil, bad
			}
		default:
			return nil, unrepresentable("response." + k)
		}
	}
	return top, nil
}

func (s *r2gStream) onCreated(body map[string]json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if s.sawCreated {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream sent a duplicate stream start"}
	}
	if _, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true, "response": true,
	}, "response.created"); rerr != nil {
		return rerr
	}
	if rerr := s.checkSequence(body); rerr != nil {
		return rerr
	}
	rawResp, ok := body["response"]
	if !ok || isNull(rawResp) {
		return bad
	}
	// Full envelope echo validation: unknown non-null members and
	// unrepresentable request echoes (background:true, etc.) fail here,
	// not bypassed by the streaming start. Legacy minimal id-only start
	// remains allowed; any provided member must validate.
	if _, rerr := r2gValidateResponseEnvelope(rawResp); rerr != nil {
		return rerr
	}
	var resp map[string]json.RawMessage
	if err := json.Unmarshal(rawResp, &resp); err != nil || resp == nil {
		return bad
	}
	rawID, ok := resp["id"]
	if !ok || isNull(rawID) {
		return bad
	}
	var id string
	if err := json.Unmarshal(rawID, &id); err != nil || strings.TrimSpace(id) == "" {
		return bad
	}
	if rerr := r2gValidateStreamCore(resp, "response.created.response", "in_progress"); rerr != nil {
		return rerr
	}
	s.responseID = id
	s.sawCreated = true
	return nil
}

func (s *r2gStream) onProgress(body map[string]json.RawMessage) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rerr := s.requireCreated(); rerr != nil {
		return rerr
	}
	if _, rerr := c2gemStrictObject(mustRaw(body), map[string]bool{
		"type": true, "sequence_number": true, "output_index": true, "response": true,
	}, "response.in_progress"); rerr != nil {
		return rerr
	}
	if rerr := s.checkSequence(body); rerr != nil {
		return rerr
	}
	if rawResp, ok := body["response"]; ok && !isNull(rawResp) {
		if _, rerr := r2gValidateResponseEnvelope(rawResp); rerr != nil {
			return rerr
		}
		var resp map[string]json.RawMessage
		if err := json.Unmarshal(rawResp, &resp); err != nil || resp == nil {
			return bad
		}
		if rerr := r2gValidateStreamCore(resp, "response.in_progress.response", "in_progress"); rerr != nil {
			return rerr
		}
		if rawID, ok := resp["id"]; ok && !isNull(rawID) {
			var id string
			if err := json.Unmarshal(rawID, &id); err != nil || strings.TrimSpace(id) == "" {
				return bad
			}
			if s.responseID != "" && id != s.responseID {
				return &RouterError{Status: 502, Code: CodeUpstreamBad,
					Msg: "Upstream stream changed its response identity"}
			}
		}
	}
	return nil
}

// r2gValidateStreamCore validates core response members when present in a
// streaming start/progress payload. Absent members are allowed (legacy
// minimal id-only start); provided members must match the canonical
// envelope semantics. expectedStatus constrains status when present.
func r2gValidateStreamCore(resp map[string]json.RawMessage, what, expectedStatus string) *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if rawObj, ok := resp["object"]; ok && !isNull(rawObj) {
		var o string
		if err := json.Unmarshal(rawObj, &o); err != nil || o != "response" {
			return bad
		}
	}
	if rawModel, ok := resp["model"]; ok && !isNull(rawModel) {
		var m string
		if err := json.Unmarshal(rawModel, &m); err != nil || strings.TrimSpace(m) == "" {
			return bad
		}
	}
	if rawSt, ok := resp["status"]; ok && !isNull(rawSt) {
		var st string
		if err := json.Unmarshal(rawSt, &st); err != nil {
			return bad
		}
		if expectedStatus != "" && st != expectedStatus {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream sent contradictory terminal state"}
		}
		switch st {
		case "in_progress", "completed", "incomplete":
		default:
			return bad
		}
	}
	if rawCreated, ok := resp["created_at"]; ok && !isNull(rawCreated) {
		if rerr := r2cValidateCreatedAt(rawCreated); rerr != nil {
			return bad
		}
	}
	if rawErr, ok := resp["error"]; ok && !isNull(rawErr) {
		var errObj map[string]json.RawMessage
		if err := json.Unmarshal(rawErr, &errObj); err != nil {
			return bad
		}
		if len(errObj) > 0 {
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: "Upstream stream reported an error"}
		}
	}
	if rawDet, ok := resp["incomplete_details"]; ok && !isNull(rawDet) {
		var det map[string]json.RawMessage
		if err := json.Unmarshal(rawDet, &det); err != nil || det == nil {
			return bad
		}
	}
	if rawOut, ok := resp["output"]; ok && !isNull(rawOut) {
		var arr []json.RawMessage
		if err := json.Unmarshal(rawOut, &arr); err != nil || arr == nil {
			return bad
		}
	}
	_ = what
	return nil
}

