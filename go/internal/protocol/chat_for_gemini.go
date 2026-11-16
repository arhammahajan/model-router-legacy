// Chat ingress for Gemini upstream: narrow typed decode of a Chat
// Completions request into the shared Generation IR with a
// Gemini-destination loss plan. It performs no I/O and reads no environment.
//
// This decoder reuses the closed Chat source validators in chat_decode.go
// (decodeChatMessages, decodeChatToolChoice, validateToolName, knownChatField,
// validateLossField, boundLosses, jsonInt, jsonFinite, isNull) and differs
// from DecodeChatRequest only where the Gemini destination contract differs:
//
//   - stop: Chat stop sequences map exactly onto Gemini
//     generationConfig.stopSequences (camelCase per the REST contract).
//     Gemini supports at most 5 entries; more than 5 has no exact mapping
//     and is diagnosed as a loss (never silently truncated).
//   - extra_body.top_k: diagnosed as a loss, never forwarded as Gemini topK.
//     The Chat extra_body extension is an Anthropic-native control; carrying
//     it to Gemini topK would be capability inference.
//   - store: Gemini generateContent is stateless with no store parameter.
//     Explicit false matches exactly; true is a diagnosed loss.
//   - tools strict: Gemini FunctionDeclaration has no strict guarantee.
//     Omitted or explicit false is exact (no guarantee requested); explicit
//     true is a diagnosed loss, never silently weakened.
//   - parallel_tool_calls=false: no Gemini mapping, diagnosed as a loss;
//     true or omitted is exact (Gemini default allows parallel calls).
//   - temperature/top_p/max_tokens: exact when portable (0..2, 0..1,
//     positive int to maxOutputTokens). n>1 is a loss (Gemini
//     candidateCount>1 is a preview feature unsupported on
//     streamGenerateContent and never requested here).
//   - metadata: same-protocol route; explicit null means absent, any present
//     value is rejected.
//
// Null policy mirrors the sibling decoders: explicit null on an optional
// field means absent, except for `stream` (explicit bool) and nested bool
// controls (null is a type error). Malformed known fields and unknown
// nested members are validation errors in both modes.
//
// Source: GenerateContentRequest
// (https://ai.google.dev/api/generate-content#method:-models.generateContent);
// FunctionDeclaration parameters/parametersJsonSchema mutual exclusivity and
// ToolConfig FunctionCallingConfig modes
// (https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/rest/v1beta1/FunctionDeclaration).
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// DecodeChatForGemini decodes a Chat Completions request body into the IR
// plus the Gemini-destination loss plan. It performs no I/O.
func DecodeChatForGemini(raw []byte, lim Limits) (*Generation, []Loss, *RouterError) {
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
		if strings.TrimSpace(string(rawStream)) == "null" {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'stream' must be bool"}
		}
		var b bool
		if err := json.Unmarshal(rawStream, &b); err != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'stream' must be bool"}
		}
		g.Stream = b
	}

	// Closed top-level gate. Admitted fields are handled below; known
	// Chat fields without a reviewed Gemini mapping become diagnosed
	// losses when well-formed; anything else is a validation error.
	for key := range top {
		switch key {
		case "model", "messages", "temperature", "top_p", "max_tokens",
			"max_completion_tokens", "stop", "stream", "stream_options",
			"tools", "tool_choice", "parallel_tool_calls", "extra_body":
			continue
		default:
		}
		if key == "metadata" {
			// Same-protocol route: never silently dropped. Null means
			// absent; any present value is rejected.
			if rawM, ok := top[key]; ok && !isNull(rawM) {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
					Msg: "OpenAI metadata requires a same-protocol route"}
			}
			continue
		}
		if knownChatField(key) {
			if key == "n" {
				continue
			}
			if key == "store" {
				// Gemini has no store parameter. Explicit false matches
				// the stateless wire exactly; true would change the
				// request and is a diagnosed loss. Malformed is 400.
				rawS := top[key]
				if isNull(rawS) {
					continue
				}
				var b bool
				if err := json.Unmarshal(rawS, &b); err != nil {
					return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
						Msg: "'store' must be bool"}
				}
				if b {
					loseDrop("store", "stateless Gemini translation carries no stored state")
				}
				continue
			}
			if isNull(top[key]) {
				continue
			}
			if rerr := validateLossField(key, top[key], loseDrop); rerr != nil {
				return nil, nil, rerr
			}
			continue
		}
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
			Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", key)}
	}

	num := func(key string, min, max float64) (*float64, *RouterError) {
		raw, ok := top[key]
		if !ok || isNull(raw) {
			return nil, nil
		}
		// Reject quoted numerics: encoding/json coerces some quoted
		// values into json.Number, so check the literal first.
		lit := strings.TrimSpace(string(raw))
		if lit == "" {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s' must be a number", key)}
		}
		if lit[0] == '"' || lit[0] == '\'' {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s' must be a number", key)}
		}
		if lit[0] != '-' && lit[0] != '+' && (lit[0] < '0' || lit[0] > '9') && lit[0] != '.' {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s' must be a number", key)}
		}
		f, rerr := jsonFinite(raw, fmt.Sprintf("'%s' must be a number", key))
		if rerr != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s' must be a number", key)}
		}
		if f < min || f > max {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s' is outside the supported numeric range", key)}
		}
		return &f, nil
	}
	intPos := func(key string) (*int, *RouterError) {
		raw, ok := top[key]
		if !ok || isNull(raw) {
			return nil, nil
		}
		i, rerr := jsonInt(raw, fmt.Sprintf("'%s' must be a positive integer", key))
		if rerr != nil || i <= 0 {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s' must be a positive integer", key)}
		}
		v := int(i)
		return &v, nil
	}
	var rerr *RouterError
	if g.Temperature, rerr = num("temperature", 0, 2); rerr != nil {
		return nil, nil, rerr
	}
	if g.TopP, rerr = num("top_p", 0, 1); rerr != nil {
		return nil, nil, rerr
	}
	maxTok, rerr := intPos("max_tokens")
	if rerr != nil {
		return nil, nil, rerr
	}
	maxComp, rerr := intPos("max_completion_tokens")
	if rerr != nil {
		return nil, nil, rerr
	}
	if maxTok != nil && maxComp != nil {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'max_tokens' cannot be combined with 'max_completion_tokens'"}
	}
	g.MaxTokens = maxTok
	if g.MaxTokens == nil {
		g.MaxTokens = maxComp
	}
	if rawN, ok := top["n"]; ok && !isNull(rawN) {
		i, rerr := jsonInt(rawN, "'n' must be a positive integer")
		if rerr != nil || i <= 0 {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'n' must be a positive integer"}
		}
		if i != 1 {
			// Gemini candidateCount>1 is a preview feature unsupported
			// on streamGenerateContent; never requested here.
			loseDrop("n", "no reviewed bridge mapping")
		}
	}

	// stop maps exactly onto Gemini generationConfig.stopSequences
	// (camelCase per the REST contract, at most 5 entries). More than 5
	// entries has no exact mapping: diagnosed, never truncated.
	if rawStop, ok := top["stop"]; ok && !isNull(rawStop) {
		var single string
		if err := json.Unmarshal(rawStop, &single); err == nil {
			g.Stop = []string{single}
		} else {
			var arr []json.RawMessage
			if err := json.Unmarshal(rawStop, &arr); err != nil {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: "'stop' must be a string or array of strings"}
			}
			for _, e := range arr {
				var s string
				if err := json.Unmarshal(e, &s); err != nil {
					return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
						Msg: "'stop' must be a string or array of strings"}
				}
				g.Stop = append(g.Stop, s)
			}
		}
		if len(g.Stop) > 5 {
			loseDrop("stop", "Gemini stopSequences supports at most 5 entries")
			g.Stop = nil
		}
	}

	if rawSO, ok := top["stream_options"]; ok && !isNull(rawSO) {
		var so map[string]json.RawMessage
		if err := json.Unmarshal(rawSO, &so); err != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'stream_options' must be an object"}
		}
		for k, v := range so {
			if isNull(v) {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: fmt.Sprintf("'stream_options.%s' must be bool", k)}
			}
			var b bool
			if err := json.Unmarshal(v, &b); err != nil {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: fmt.Sprintf("'stream_options.%s' must be bool", k)}
			}
			switch k {
			case "include_usage":
				g.StreamIncludeUsage = b
			case "include_obfuscation":
				loseDrop("stream_options."+k, "no reviewed bridge mapping")
			default:
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
					Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", "stream_options."+k)}
			}
		}
	}

	if rawEB, ok := top["extra_body"]; ok && !isNull(rawEB) {
		var eb map[string]json.RawMessage
		if err := json.Unmarshal(rawEB, &eb); err != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: "Unsupported or invalid extra_body generation extension"}
		}
		for k, v := range eb {
			switch k {
			case "top_k":
				// Anthropic-native control: diagnosed, never forwarded
				// as Gemini topK (capability inference).
				i, rerr := jsonInt(v, "Unsupported or invalid extra_body generation extension")
				if rerr != nil || i < 0 {
					return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
						Msg: "Unsupported or invalid extra_body generation extension"}
				}
				loseDrop("extra_body."+k, "no reviewed bridge mapping")
			case "min_p", "repetition_penalty":
				if _, rerr := jsonFinite(v, "Unsupported or invalid extra_body generation extension"); rerr != nil {
					return nil, nil, rerr
				}
				loseDrop("extra_body."+k, "no reviewed bridge mapping")
			case "thinking":
				if rerr := validateThinking(v); rerr != nil {
					return nil, nil, rerr
				}
				loseDrop("extra_body."+k, "no reviewed bridge mapping")
			default:
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
					Msg: "Unsupported or invalid extra_body generation extension"}
			}
		}
	}

	rawMsgs, ok := top["messages"]
	if !ok || isNull(rawMsgs) {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'messages' must be an array"}
	}
	// Message and history validation is destination-neutral for the
	// text-plus-ordinary-tools scope: reuse the closed Chat source helper.
	// Top-level losses are destination-specific and stay in this file.
	msgs, rerr := decodeChatMessages(rawMsgs, loseDrop, lim)
	if rerr != nil {
		return nil, nil, rerr
	}
	g.Messages = msgs

	if rawTools, ok := top["tools"]; ok && !isNull(rawTools) {
		var arr []map[string]json.RawMessage
		if err := json.Unmarshal(rawTools, &arr); err != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'tools' must contain objects"}
		}
		names := map[string]bool{}
		for i, item := range arr {
			def, rerr := c2gDecodeTool(i, item, lim, loseDrop)
			if rerr != nil {
				return nil, nil, rerr
			}
			if names[def.Name] {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: fmt.Sprintf("'tools[%d].function.name' conflicts with another tool definition", i)}
			}
			names[def.Name] = true
			g.Tools = append(g.Tools, *def)
		}
		g.HasTools = true
	}

	if rawTC, ok := top["tool_choice"]; ok && !isNull(rawTC) {
		choice, rerr := decodeChatToolChoice(rawTC)
		if rerr != nil {
			return nil, nil, rerr
		}
		g.Choice = choice
	}

	if rawPTC, ok := top["parallel_tool_calls"]; ok && !isNull(rawPTC) {
		var b bool
		if err := json.Unmarshal(rawPTC, &b); err != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'parallel_tool_calls' must be bool"}
		}
		if !b {
			// Gemini has no parallel-disable mapping in the reviewed
			// contract: diagnosed, never silently ignored.
			loseDrop("parallel_tool_calls", "no reviewed bridge mapping")
		} else {
			v := b
			g.ParallelToolCalls = &v
		}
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

	// Historical call/result identities must match: every tool result must
	// reference a known assistant call ID, and IDs must not collide.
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

// c2gDecodeTool validates one ordinary function tool for the Gemini
// destination. Omitted or explicit false strict is exact (Gemini carries no
// strict guarantee, so no guarantee requested means no loss); explicit true
// claims an unreviewed guarantee and is a diagnosed loss, never silently
// weakened. The returned ToolDef carries no Strict slot: the Gemini wire
// has no strict member.
func c2gDecodeTool(i int, item map[string]json.RawMessage, lim Limits, lose func(string, string)) (*ToolDef, *RouterError) {
	for k := range item {
		switch k {
		case "type", "function":
		default:
			return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: fmt.Sprintf("Unsupported or invalid request field for translation: tools[%d].%s", i, k)}
		}
	}
	var typ string
	if raw, ok := item["type"]; ok && !isNull(raw) {
		if err := json.Unmarshal(raw, &typ); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: fmt.Sprintf("Unsupported or invalid request field for translation: tools[%d].type", i)}
		}
	}
	// Milestone scope supports ordinary JSON-schema function tools only.
	if typ != "" && typ != "function" {
		return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
			Msg: fmt.Sprintf("Tool type %q has no Chat bridge mapping; ordinary function tools only", typ)}
	}
	rawFn, ok := item["function"]
	if !ok || isNull(rawFn) {
		return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: fmt.Sprintf("'tools[%d].function' is required", i)}
	}
	var fn map[string]json.RawMessage
	if err := json.Unmarshal(rawFn, &fn); err != nil {
		return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: fmt.Sprintf("'tools[%d].function' must be an object", i)}
	}
	var name string
	if rawN, ok := fn["name"]; ok && !isNull(rawN) {
		_ = json.Unmarshal(rawN, &name)
	}
	if err := validateToolName(name); err != nil {
		return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: fmt.Sprintf("'tools[%d].function.name' %s", i, err.Error())}
	}
	var desc string
	if rawD, ok := fn["description"]; ok && !isNull(rawD) {
		if err := json.Unmarshal(rawD, &desc); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'tools[%d].function.description' must be a string", i)}
		}
	}
	schema := json.RawMessage(`{"type":"object"}`)
	if rawP, ok := fn["parameters"]; ok && !isNull(rawP) {
		if len(rawP) > lim.MaxArgsChars {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'tools[%d].function.parameters' exceeds the size bound", i)}
		}
		var v any
		dec := json.NewDecoder(bytes.NewReader(rawP))
		dec.UseNumber()
		if err := dec.Decode(&v); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'tools[%d].function.parameters' must be valid JSON", i)}
		}
		if _, isObj := v.(map[string]any); !isObj {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'tools[%d].function.parameters' must be a JSON object", i)}
		}
		var compact bytes.Buffer
		if err := json.Compact(&compact, rawP); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'tools[%d].function.parameters' must be valid JSON", i)}
		}
		schema = append(json.RawMessage(nil), compact.Bytes()...)
	}
	for k := range fn {
		switch k {
		case "name", "description", "parameters", "strict":
		default:
			return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: fmt.Sprintf("Unsupported or invalid request field for translation: tools[%d].function.%s", i, k)}
		}
	}
	if rawS, ok := fn["strict"]; ok && !isNull(rawS) {
		var b bool
		if err := json.Unmarshal(rawS, &b); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'tools[%d].function.strict' must be bool", i)}
		}
		if b {
			lose(fmt.Sprintf("tools[%d].function.strict", i), "Gemini carries no strict schema guarantee")
		}
	}
	return &ToolDef{Name: name, Description: desc, Schema: schema}, nil
}
