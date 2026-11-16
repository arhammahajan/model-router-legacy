// Responses ingress for the Anthropic destination: closed, typed validation
// of a Responses API request into the semantic IR with an
// Anthropic-destination loss plan. It performs no I/O and reads no
// environment.
//
// This decoder reuses the shared Responses source validation helpers in
// responses_decode.go (state refusal, known-field validation, input items,
// tool choice) and differs from DecodeResponsesRequest only where the
// Anthropic destination contract differs:
//
//   - temperature: Responses allows 0..2, Anthropic allows 0..1
//     (https://docs.anthropic.com/en/api/messages). A valid source
//     temperature above 1 has no exact mapping: it is diagnosed as a loss
//     and dropped (never silently clamped), so strict policy refuses it.
//   - tool strict: the Responses implicit-strict normalization has no
//     Anthropic equivalent (omitted/null is diagnosed); explicit false is
//     exact; explicit true is refused because Anthropic strict guarantees
//     are not reviewed. Strictness is never silently weakened.
//   - max_tokens: Anthropic requires max_tokens; an absent Responses cap is
//     left absent here and the existing EncodeAnthropicRequest bridge
//     default (4096, see DefaultAnthropicMaxTokens) applies. No
//     model-detection is performed.
//
// Scope: text plus ordinary flat function tools, history and results, and
// forced choice. Anything else follows the shared validation (known shape
// becomes a loss, unknown/malformed is a validation error in both modes).
// Stateless references and background execution are refused before any
// upstream I/O in both modes.
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
)

// DecodeResponsesForAnthropic decodes raw JSON Responses request bytes into
// the IR plus the Anthropic-destination loss plan. It performs no I/O.
func DecodeResponsesForAnthropic(raw []byte, lim Limits) (*Generation, []Loss, *RouterError) {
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

	// Closed field gate: identical source contract to DecodeResponsesRequest.
	if rawPrev, ok := top["previous_response_id"]; ok && !isNull(rawPrev) {
		if rawConv, ok := top["conversation"]; ok && !isNull(rawConv) {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'previous_response_id' cannot be combined with 'conversation'"}
		}
	}
	for key := range top {
		switch key {
		case "model", "input", "instructions", "temperature", "top_p",
			"max_output_tokens", "stream", "stream_options",
			"tools", "tool_choice", "parallel_tool_calls":
			// handled below
		case "previous_response_id", "conversation", "prompt", "background":
			if rerr := refuseResponsesStateful(key, top[key]); rerr != nil {
				return nil, nil, rerr
			}
		case "metadata":
			if !isNull(top[key]) {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
					Msg: "OpenAI metadata requires a same-protocol route"}
			}
		case "reasoning":
			if !isNull(top[key]) {
				if _, isObj := responsesNullableObject(top[key]); !isObj {
					return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
						Msg: "'reasoning' must be an object or null"}
				}
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
					Msg: "Responses reasoning requires a same-protocol route"}
			}
		default:
			if knownResponsesField(key) {
				if isNull(top[key]) {
					continue
				}
				if rerr := validateResponsesLossField(key, top[key], loseDrop); rerr != nil {
					return nil, nil, rerr
				}
				continue
			}
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", key)}
		}
	}

	num := func(key string, min, max float64) (*float64, *RouterError) {
		raw, ok := top[key]
		if !ok || isNull(raw) {
			return nil, nil
		}
		trimmed := bytes.TrimSpace(raw)
		if len(trimmed) > 0 && trimmed[0] == '"' {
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
	// Source contract is 0..2 (Responses create reference). Values above the
	// Anthropic 0..1 maximum are valid source input with no exact mapping:
	// diagnose and drop rather than clamp.
	if g.Temperature, rerr = num("temperature", 0, 2); rerr != nil {
		return nil, nil, rerr
	}
	if g.Temperature != nil && *g.Temperature > 1 {
		loseDrop("temperature", "temperature above 1 has no Anthropic representation")
		g.Temperature = nil
	}
	if g.TopP, rerr = num("top_p", 0, 1); rerr != nil {
		return nil, nil, rerr
	}
	if rawMax, ok := top["max_output_tokens"]; ok && !isNull(rawMax) {
		i, rerr := jsonInt(rawMax, "'max_output_tokens' must be a positive integer")
		if rerr != nil || i <= 0 {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'max_output_tokens' must be a positive integer"}
		}
		mt := int(i)
		g.MaxTokens = &mt
	}
	// Absent cap: EncodeAnthropicRequest applies DefaultAnthropicMaxTokens.

	if rawSO, ok := top["stream_options"]; ok && !isNull(rawSO) {
		var so map[string]json.RawMessage
		if err := json.Unmarshal(rawSO, &so); err != nil || so == nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'stream_options' must be an object"}
		}
		for k, v := range so {
			if k != "include_obfuscation" {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
					Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", "stream_options."+k)}
			}
			if isNull(v) {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: "'stream_options.include_obfuscation' must be bool"}
			}
			var b bool
			if err := json.Unmarshal(v, &b); err != nil {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: "'stream_options.include_obfuscation' must be bool"}
			}
			loseDrop("stream_options."+k, "no reviewed bridge mapping")
		}
	}

	if rawInstr, ok := top["instructions"]; ok && !isNull(rawInstr) {
		var single string
		if err := json.Unmarshal(rawInstr, &single); err != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'instructions' must be a string"}
		}
		if single != "" {
			g.Messages = append(g.Messages, Message{Role: RoleSystem, Texts: []TextContent{{Text: single}}})
		}
	}

	if rawInput, ok := top["input"]; ok && !isNull(rawInput) {
		var single string
		if err := json.Unmarshal(rawInput, &single); err == nil {
			if single != "" {
				g.Messages = append(g.Messages, Message{Role: RoleUser, Texts: []TextContent{{Text: single}}})
			}
		} else {
			var items []json.RawMessage
			if err := json.Unmarshal(rawInput, &items); err != nil {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: "'input' must be a string or an array of input items"}
			}
			for i, item := range items {
				if len(bytes.TrimSpace(item)) == 0 || isNull(item) {
					return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
						Msg: fmt.Sprintf("'input[%d]' must be an input item object", i)}
				}
				m, rerr := decodeResponsesInputItem(i, item, lose, lim)
				if rerr != nil {
					return nil, nil, rerr
				}
				g.Messages = append(g.Messages, *m)
			}
		}
	}
	if len(g.Messages) == 0 {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'input' must contain at least one translatable message"}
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
			def, rerr := rfaDecodeTool(i, item, lose, lim)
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
		choice, dropped, rerr := decodeResponsesToolChoice(rawTC, lose)
		if rerr != nil {
			return nil, nil, rerr
		}
		if !dropped {
			g.Choice = choice
		}
	}

	if rawPTC, ok := top["parallel_tool_calls"]; ok && !isNull(rawPTC) {
		var b bool
		if err := json.Unmarshal(rawPTC, &b); err != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'parallel_tool_calls' must be bool"}
		}
		g.ParallelToolCalls = &b
	}

	if (g.Choice != nil && (g.Choice.Mode == "specific" || g.Choice.Mode == "any")) && !g.HasTools {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'tool_choice' requires 'tools'"}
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

	callIDs := map[string]bool{}
	for mi, m := range g.Messages {
		for _, tc := range m.ToolCalls {
			if callIDs[tc.ID] {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: fmt.Sprintf("'input[%d]' uses a conflicting call identity", mi)}
			}
			callIDs[tc.ID] = true
		}
	}
	seenResults := map[string]bool{}
	for mi, m := range g.Messages {
		for _, r := range m.Results {
			if !callIDs[r.CallID] {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: fmt.Sprintf("'input[%d]' references an unmatched tool call identity", mi)}
			}
			if seenResults[r.CallID] {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: fmt.Sprintf("'input[%d]' has a conflicting tool result identity", mi)}
			}
			seenResults[r.CallID] = true
		}
	}

	sort.SliceStable(losses, func(i, j int) bool { return losses[i].Field < losses[j].Field })
	return g, boundResponsesLosses(losses), nil
}

// rfaDecodeTool validates one ordinary function tool for the Anthropic
// destination. It shares the source shape validation with the Chat
// destination and differs only in the strict plan: omitted/null is an
// implicit-normalization loss, explicit false is exact, and explicit true
// is refused because Anthropic strict guarantees are not reviewed.
func rfaDecodeTool(i int, item map[string]json.RawMessage, lose func(string, string, bool), lim Limits) (*ToolDef, *RouterError) {
	prefix := fmt.Sprintf("tools[%d]", i)
	for k := range item {
		switch k {
		case "type", "name", "description", "parameters", "strict":
		default:
			return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", prefix+"."+k)}
		}
	}
	var typ string
	if raw, ok := item["type"]; ok && !isNull(raw) {
		if err := json.Unmarshal(raw, &typ); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", prefix+".type")}
		}
	}
	if typ != "" && typ != "function" {
		return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
			Msg: fmt.Sprintf("Tool type %q has no Anthropic bridge mapping; ordinary function tools only", typ)}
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
	if rawP, ok := item["parameters"]; ok && !isNull(rawP) {
		if len(rawP) > lim.MaxArgsChars {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s.parameters' exceeds the size bound", prefix)}
		}
		var v any
		dec := json.NewDecoder(bytes.NewReader(rawP))
		dec.UseNumber()
		if err := dec.Decode(&v); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s.parameters' must be valid JSON", prefix)}
		}
		if _, isObj := v.(map[string]any); !isObj {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s.parameters' must be a JSON object", prefix)}
		}
		var compact bytes.Buffer
		if err := json.Compact(&compact, rawP); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s.parameters' must be valid JSON", prefix)}
		}
		schema = append(json.RawMessage(nil), compact.Bytes()...)
	}
	// Anthropic-destination strict plan: the Responses implicit-strict
	// normalization (falling back to non-strict when the schema cannot be
	// made compatible) has no Anthropic equivalent, so omitted/null is a
	// diagnosed loss. Explicit false is exact. Explicit true would need
	// reviewed Anthropic strict guarantees, so it is refused in both modes
	// rather than silently weakened.
	var strictPtr *bool
	if rawS, ok := item["strict"]; !ok || isNull(rawS) {
		lose(prefix+".strict", "implicit strict default differs across protocols; no reviewed normalization", false)
	} else {
		var b bool
		if err := json.Unmarshal(rawS, &b); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s.strict' must be bool", prefix)}
		}
		if b {
			return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: fmt.Sprintf("'%s.strict' true requires a same-protocol route; Anthropic strict guarantees are not reviewed", prefix)}
		}
		v := false
		strictPtr = &v
	}
	return &ToolDef{Name: name, Description: desc, Schema: schema, Strict: strictPtr}, nil
}
