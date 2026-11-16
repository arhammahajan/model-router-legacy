// Anthropic ingress for the Responses upstream: destination-specific decode
// of a Messages API request into the shared semantic IR.
//
// This decoder is destination-specific. DecodeAnthropicRequest targets Chat
// and diagnoses losses that are wrong for Responses (for example a tool
// `strict` flag that has no Chat IR slot but maps exactly onto the Responses
// contract, or generation controls that must be preserved or refused
// exactly). Do not compose a serialize-then-decode pipeline through
// DecodeAnthropicRequest and do not accept its loss plan here: every admitted
// source field is represented, diagnosed, or rejected by this file.
//
// Source validation (message shapes, history identities, numeric literals,
// schema fidelity) is shared with anthropic_decode.go through the
// destination-neutral helpers there; only the loss plan is
// Responses-specific. Protocol code performs no network I/O and reads no
// process environment.
//
// Reviewed contracts:
//   - Anthropic Messages
//     (https://docs.anthropic.com/en/api/messages)
//   - OpenAI Responses create
//     (https://developers.openai.com/api/reference/resources/responses/methods/create)
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// DecodeAnthropicForResponses decodes raw JSON Anthropic Messages request
// bytes into the IR plus the Responses-destination loss plan. It performs no
// I/O.
func DecodeAnthropicForResponses(raw []byte, lim Limits) (*Generation, []Loss, *RouterError) {
	var top map[string]json.RawMessage
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(&top); err != nil {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'body' must be a JSON object"}
	}
	if top == nil {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'body' must be a JSON object"}
	}
	var losses []Loss
	lose := func(field, reason string, approx bool) {
		action := "dropped"
		if approx {
			action = "approximated"
		}
		losses = append(losses, Loss{Field: field, Reason: reason, Action: action})
	}
	loseDrop := func(field, reason string) { lose(field, reason, false) }

	g := &Generation{}

	rawModel, ok := top["model"]
	if !ok {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "A model ID is required"}
	}
	var model string
	if err := json.Unmarshal(rawModel, &model); err != nil || strings.TrimSpace(model) == "" {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "A model ID is required"}
	}
	g.Model = model

	if rawStream, ok := top["stream"]; ok {
		if isNull(rawStream) {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'stream' must be bool"}
		}
		var b bool
		if err := json.Unmarshal(rawStream, &b); err != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'stream' must be bool"}
		}
		g.Stream = b
	}

	// Closed field gate. Thinking is validated separately (explicit opt-out
	// is a diagnosed loss; any reasoning configuration needs a
	// same-protocol route). Known-but-unbridged fields are validated for
	// shape first; a malformed value is a 400 even in lossy mode.
	for key := range top {
		switch key {
		case "model", "messages", "system", "max_tokens",
			"temperature", "top_p", "top_k", "stop_sequences",
			"stream", "tools", "tool_choice":
			// handled below
		case "thinking":
			if rerr := validateAnthropicThinking(top[key], loseDrop); rerr != nil {
				return nil, nil, rerr
			}
		default:
			if knownAnthropicField(key) {
				if isNull(top[key]) {
					continue // explicit null means absent.
				}
				if rerr := validateAnthropicLossField(key, top[key], loseDrop); rerr != nil {
					return nil, nil, rerr
				}
				continue
			}
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", key)}
		}
	}

	// temperature / top_p: the Anthropic contract range is 0..1, which the
	// Responses contract (0..2 / 0..1) carries exactly. Explicit null means
	// absent; quoted strings are type errors.
	num := func(key string, min, max float64) (*float64, *RouterError) {
		raw, ok := top[key]
		if !ok || isNull(raw) {
			return nil, nil
		}
		if trimmed := bytes.TrimSpace(raw); len(trimmed) > 0 && trimmed[0] == '"' {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s' must be a number", key)}
		}
		f, rerr := jsonFinite(raw, fmt.Sprintf("'%s' must be a number", key))
		if rerr != nil {
			return nil, rerr
		}
		if f < min || f > max {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s' is outside the supported numeric range", key)}
		}
		v := f
		return &v, nil
	}
	var rerr *RouterError
	if g.Temperature, rerr = num("temperature", 0, 1); rerr != nil {
		return nil, nil, rerr
	}
	if g.TopP, rerr = num("top_p", 0, 1); rerr != nil {
		return nil, nil, rerr
	}
	if rawTopK, ok := top["top_k"]; ok && !isNull(rawTopK) {
		i, rerr := jsonInt(rawTopK, "'top_k' must be an integer")
		if rerr != nil || i < 0 {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'top_k' must be a non-negative integer"}
		}
		// No reviewed Responses top_k contract: a well-formed value is a
		// diagnosed unsupported loss, never forwarded.
		loseDrop("top_k", "no reviewed bridge mapping")
	}

	rawMax, ok := top["max_tokens"]
	if !ok || isNull(rawMax) {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'max_tokens' is required"}
	}
	maxTok, rerr := jsonInt(rawMax, "'max_tokens' must be a positive integer")
	if rerr != nil || maxTok <= 0 {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'max_tokens' must be a positive integer"}
	}
	mt := int(maxTok)
	g.MaxTokens = &mt

	// stop_sequences: the reviewed Responses scope has no stop-sequence
	// contract, so a well-formed non-empty list is a diagnosed loss and is
	// never forwarded. An empty list is equivalent to absent.
	if rawStop, ok := top["stop_sequences"]; ok && !isNull(rawStop) {
		var arr []json.RawMessage
		if err := json.Unmarshal(rawStop, &arr); err != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'stop_sequences' must be an array of strings"}
		}
		for _, e := range arr {
			var s string
			if err := json.Unmarshal(e, &s); err != nil {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: "'stop_sequences' must be an array of strings"}
			}
		}
		if len(arr) > 0 {
			loseDrop("stop_sequences", "no reviewed bridge mapping")
		}
	}

	if rawSys, ok := top["system"]; ok && !isNull(rawSys) {
		var s string
		if err := json.Unmarshal(rawSys, &s); err == nil {
			if s != "" {
				g.Messages = append(g.Messages, Message{Role: RoleSystem, Texts: []TextContent{{Text: s}}})
			}
		} else {
			var blocks []map[string]json.RawMessage
			if err := json.Unmarshal(rawSys, &blocks); err != nil {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: "'system' must be a string or an array of text blocks"}
			}
			sys := Message{Role: RoleSystem}
			for bi, b := range blocks {
				if b == nil {
					return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
						Msg: "'system' must contain text block objects"}
				}
				t, rerr := decodeAnthropicTextBlock(fmt.Sprintf("system[%d]", bi), b, lose)
				if rerr != nil {
					return nil, nil, rerr
				}
				sys.Texts = append(sys.Texts, *t)
			}
			if len(sys.Texts) > 0 {
				g.Messages = append(g.Messages, sys)
			}
		}
	}

	rawMsgs, ok := top["messages"]
	if !ok || isNull(rawMsgs) {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'messages' must be an array"}
	}
	var msgArr []map[string]json.RawMessage
	if err := json.Unmarshal(rawMsgs, &msgArr); err != nil {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'messages' must be an array"}
	}
	if len(msgArr) == 0 {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'messages' must contain at least one message"}
	}
	for i, item := range msgArr {
		if item == nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'messages' must contain objects with string roles"}
		}
		ms, rerr := decodeAnthropicMessage(i, item, lose, lim)
		if rerr != nil {
			return nil, nil, rerr
		}
		g.Messages = append(g.Messages, ms...)
	}
	if len(g.Messages) == 0 {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'messages' must contain at least one translatable message"}
	}

	if rawTools, ok := top["tools"]; ok && !isNull(rawTools) {
		var arr []map[string]json.RawMessage
		if err := json.Unmarshal(rawTools, &arr); err != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'tools' must contain objects"}
		}
		names := map[string]bool{}
		for i, item := range arr {
			if item == nil {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: "'tools' must contain objects"}
			}
			def, rerr := afrDecodeTool(i, item, lose, lim)
			if rerr != nil {
				return nil, nil, rerr
			}
			if names[def.Name] {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: fmt.Sprintf("'tools[%d].name' conflicts with another tool definition", i)}
			}
			names[def.Name] = true
			g.Tools = append(g.Tools, *def)
		}
		g.HasTools = true
	}

	if rawTC, ok := top["tool_choice"]; ok && !isNull(rawTC) {
		choice, parallel, rerr := decodeAnthropicToolChoice(rawTC)
		if rerr != nil {
			return nil, nil, rerr
		}
		g.Choice = choice
		g.ParallelToolCalls = parallel
	}

	if g.Choice != nil && !g.HasTools {
		switch g.Choice.Mode {
		case "specific", "any":
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'tool_choice' requires 'tools'"}
		default:
			loseDrop("tool_choice", "tool_choice requires tools")
			g.Choice = nil
		}
	}
	if g.Choice != nil && g.Choice.Mode == "specific" {
		found := false
		for _, t := range g.Tools {
			if t.Name == g.Choice.Name {
				found = true
				break
			}
		}
		if !found {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'tool_choice' names an unknown tool"}
		}
	}
	if g.ParallelToolCalls != nil && !g.HasTools {
		loseDrop("tool_choice", "parallel control requires tools")
		g.ParallelToolCalls = nil
	}

	callIDs := map[string]bool{}
	for mi, m := range g.Messages {
		for ci, tc := range m.ToolCalls {
			if callIDs[tc.ID] {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: fmt.Sprintf("'messages[%d].tool_calls[%d]' uses a conflicting call identity", mi, ci)}
			}
			callIDs[tc.ID] = true
		}
	}
	seenResults := map[string]bool{}
	for mi, m := range g.Messages {
		for _, r := range m.Results {
			if !callIDs[r.CallID] {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: fmt.Sprintf("'messages[%d]' references an unmatched tool call identity", mi)}
			}
			if seenResults[r.CallID] {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: fmt.Sprintf("'messages[%d]' has a conflicting tool result identity", mi)}
			}
			seenResults[r.CallID] = true
		}
	}

	return g, boundLosses(losses), nil
}

// afrDecodeTool validates one ordinary function tool for the Responses
// destination. The Anthropic contract defaults to non-strict (strict is
// opt-in: https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use),
// and EncodeResponsesRequest emits an explicit strict:false for that default,
// so omitted/null maps exactly with no semantic loss and no diagnosed loss.
// Explicit true/false are retained exactly. The encoder prevents the
// Responses implicit-strict normalization (which only applies when strict
// is omitted downstream) by always sending an explicit flag.
// Provider-native and versioned client tools have no bridge mapping and are
// rejected specifically, in both modes.
func afrDecodeTool(i int, item map[string]json.RawMessage, lose func(string, string, bool), lim Limits) (*ToolDef, *RouterError) {
	prefix := fmt.Sprintf("tools[%d]", i)
	for k := range item {
		switch k {
		case "type", "name", "description", "input_schema", "strict",
			"cache_control", "allowed_callers", "defer_loading",
			"eager_input_streaming", "input_examples":
		default:
			return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", prefix+"."+k)}
		}
	}
	if rawT, ok := item["type"]; ok && !isNull(rawT) {
		var typ string
		if err := json.Unmarshal(rawT, &typ); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", prefix+".type")}
		}
		if typ != "custom" {
			return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: fmt.Sprintf("Tool type %q has no Responses bridge mapping; ordinary function tools only", typ)}
		}
	}
	var name string
	if rawN, ok := item["name"]; ok && !isNull(rawN) {
		_ = json.Unmarshal(rawN, &name)
	}
	if err := validateToolName(name); err != nil {
		return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: fmt.Sprintf("'%s.name' %s", prefix, err.Error())}
	}
	var desc string
	if rawD, ok := item["description"]; ok && !isNull(rawD) {
		if err := json.Unmarshal(rawD, &desc); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s.description' must be a string", prefix)}
		}
	}
	schema := json.RawMessage(`{"type":"object"}`)
	if rawS, ok := item["input_schema"]; ok && !isNull(rawS) {
		compacted, rerr := compactAnthropicToolSchema(prefix, "input_schema", rawS, lim)
		if rerr != nil {
			return nil, rerr
		}
		schema = compacted
	}
	// Strict retention: Anthropic omits strict for ordinary non-strict
	// tools and strict:true is opt-in, so omitted/null is the known
	// non-strict default. The Responses encoder always emits an explicit
	// flag (false for this default), which is an exact mapping with no
	// semantic loss and no diagnosed loss. Explicit true/false are
	// retained exactly. This differs from a Responses *source* omitted
	// strict, which is legitimately diagnosed when crossing to non-strict
	// destinations because the implicit normalization differs.
	var strictPtr *bool
	if rawS, ok := item["strict"]; !ok || isNull(rawS) {
		v := false
		strictPtr = &v
	} else {
		var b bool
		if err := json.Unmarshal(rawS, &b); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s.strict' must be bool", prefix)}
		}
		v := b
		strictPtr = &v
	}
	if rawCC, ok := item["cache_control"]; ok && !isNull(rawCC) {
		var cc map[string]json.RawMessage
		if err := json.Unmarshal(rawCC, &cc); err != nil || cc == nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s.cache_control' must be an object", prefix)}
		}
		lose(prefix+".cache_control", "no reviewed bridge mapping", false)
	}
	if rawAC, ok := item["allowed_callers"]; ok && !isNull(rawAC) {
		var callers []json.RawMessage
		if err := json.Unmarshal(rawAC, &callers); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s.allowed_callers' must be an array of strings", prefix)}
		}
		for _, c := range callers {
			var s string
			if err := json.Unmarshal(c, &s); err != nil || s == "" {
				return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: fmt.Sprintf("'%s.allowed_callers' must be an array of strings", prefix)}
			}
		}
		lose(prefix+".allowed_callers", "no reviewed bridge mapping", false)
	}
	for _, k := range []string{"defer_loading", "eager_input_streaming"} {
		if rawB, ok := item[k]; ok && !isNull(rawB) {
			var b bool
			if err := json.Unmarshal(rawB, &b); err != nil {
				return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: fmt.Sprintf("'%s.%s' must be bool", prefix, k)}
			}
			if b {
				lose(prefix+"."+k, "no reviewed bridge mapping", false)
			}
		}
	}
	if rawE, ok := item["input_examples"]; ok && !isNull(rawE) {
		var arr []json.RawMessage
		if err := json.Unmarshal(rawE, &arr); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s.input_examples' must be an array", prefix)}
		}
		lose(prefix+".input_examples", "no reviewed bridge mapping", false)
	}
	return &ToolDef{Name: name, Description: desc, Schema: schema, Strict: strictPtr}, nil
}
