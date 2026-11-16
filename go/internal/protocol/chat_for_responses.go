// Chat ingress for Responses upstream: narrow typed decode of a Chat
// Completions request into the shared Generation IR.
//
// This decoder is destination-specific. DecodeChatRequest targets Anthropic
// and diagnoses losses that are wrong for Responses (for example store or
// reasoning controls that have an exact Responses mapping, or generation
// controls that must be preserved exactly). Do not compose a
// serialize-then-decode pipeline through DecodeChatRequest and do not accept
// its loss plan here: every admitted source field is represented, diagnosed,
// or rejected by this file.
//
// Null policy: explicit null on an optional field means absent and is
// skipped, except for `stream`, whose contract is an explicit bool, and for
// nested bool controls, where null is a type error. Omitted, null, zero and
// false are distinguished explicitly. Malformed known fields and unknown
// nested members are validation errors in both strict and lossy modes.
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
)

// DecodeChatForResponses decodes a Chat Completions request body into the IR
// plus the Responses-destination loss plan. It performs no I/O.
func DecodeChatForResponses(raw []byte, lim Limits) (*Generation, []Loss, *RouterError) {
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
	// Chat fields without a reviewed Responses bridge become diagnosed
	// losses when well-formed; anything else is a validation error.
	for key := range top {
		switch key {
		case "model", "messages", "temperature", "top_p", "max_tokens",
			"max_completion_tokens", "stop", "stream", "stream_options",
			"tools", "tool_choice", "parallel_tool_calls", "extra_body":
			continue
		default:
		}
		if knownChatField(key) {
			if key == "n" {
				continue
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
			if key == "store" {
				// Responses is forced stateless (store:false) by the
				// encoder. An explicit false matches exactly; true would
				// be changed, so it is a diagnosed loss. Malformed is 400.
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
					loseDrop("store", "stateless Responses translation forces store=false")
				}
				continue
			}
			if isNull(top[key]) {
				continue
			}
			if rerr := cfrValidateLossField(key, top[key], loseDrop); rerr != nil {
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
		// Reject quoted numerics: encoding/json coerces "0.5" into
		// json.Number, so check the literal first. Bools/objects/arrays
		// are rejected by jsonFinite below; quoted strings must fail here.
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
			loseDrop("n", "no reviewed bridge mapping")
		}
	}

	if rawStop, ok := top["stop"]; ok && !isNull(rawStop) {
		// Responses has no stop-sequence contract in the reviewed scope:
		// a well-formed value is a diagnosed loss, never forwarded.
		var single string
		if err := json.Unmarshal(rawStop, &single); err == nil {
			loseDrop("stop", "no reviewed bridge mapping")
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
			}
			loseDrop("stop", "no reviewed bridge mapping")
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

	var extraTopK *int
	if rawEB, ok := top["extra_body"]; ok && !isNull(rawEB) {
		var eb map[string]json.RawMessage
		if err := json.Unmarshal(rawEB, &eb); err != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: "Unsupported or invalid extra_body generation extension"}
		}
		for k, v := range eb {
			switch k {
			case "top_k":
				i, rerr := jsonInt(v, "Unsupported or invalid extra_body generation extension")
				if rerr != nil || i < 0 {
					return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
						Msg: "Unsupported or invalid extra_body generation extension"}
				}
				tk := int(i)
				extraTopK = &tk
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
	// text-plus-ordinary-tools scope: reuse the lower helper. Top-level
	// losses are destination-specific and stay in this file.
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
			def, rerr := cfrDecodeTool(i, item, lim, loseDrop)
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

	if extraTopK != nil {
		// No Responses top_k contract in the reviewed scope: diagnosed
		// above and never forwarded. Kept off the IR on purpose.
		_ = extraTopK
	}
	sort.SliceStable(losses, func(i, j int) bool { return losses[i].Field < losses[j].Field })
	return g, boundLosses(losses), nil
}

// cfrDecodeTool validates one ordinary function tool for the Responses
// destination. Unlike the Anthropic-target decoder, an explicit strict flag
// has no IR slot and is therefore a diagnosed loss, never a silent drop.
func cfrDecodeTool(i int, item map[string]json.RawMessage, lim Limits, lose func(string, string)) (*ToolDef, *RouterError) {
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
	if rawS, ok := fn["strict"]; ok {
		if isNull(rawS) {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'tools[%d].function.strict' must be bool", i)}
		}
		var b bool
		if err := json.Unmarshal(rawS, &b); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'tools[%d].function.strict' must be bool", i)}
		}
		// No IR slot for strict in the reviewed scope: diagnose, never drop.
		// The encoder emits strict:false as the portable non-strict fallback;
		// a source true is a diagnosed weakening, enforced by strict policy.
		lose(fmt.Sprintf("tools[%d].function.strict", i), "no reviewed bridge mapping")
	}
	return &ToolDef{Name: name, Description: desc, Schema: schema}, nil
}

// cfrValidateLossField strictly validates a known-but-unbridged Chat field
// for the Responses destination. Well-formed values become losses; malformed
// values are 400 in both modes.
func cfrValidateLossField(key string, raw json.RawMessage, lose func(string, string)) *RouterError {
	bad := func(msg string) *RouterError {
		return &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: msg}
	}
	loss := func(reason string) *RouterError {
		lose(key, reason)
		return nil
	}
	mustStr := func(nonEmpty bool) *RouterError {
		var s string
		if err := json.Unmarshal(raw, &s); err != nil || (nonEmpty && s == "") {
			return bad(fmt.Sprintf("'%s' must be a string", key))
		}
		return loss("no reviewed bridge mapping")
	}
	mustBool := func() *RouterError {
		var b bool
		if err := json.Unmarshal(raw, &b); err != nil {
			return bad(fmt.Sprintf("'%s' must be bool", key))
		}
		return loss("no reviewed bridge mapping")
	}
	mustNum := func() *RouterError {
		lit := strings.TrimSpace(string(raw))
		if lit == "" || lit[0] == '"' || lit[0] == '\'' {
			return bad(fmt.Sprintf("'%s' must be a number", key))
		}
		if _, rerr := jsonFinite(raw, ""); rerr != nil {
			return bad(fmt.Sprintf("'%s' must be a number", key))
		}
		// jsonFinite accepts quoted strings via json.Number coercion;
		// the literal guard above rejects them explicitly.
		return loss("no reviewed bridge mapping")
	}
	mustInt := func() *RouterError {
		if _, rerr := jsonInt(raw, ""); rerr != nil {
			return bad(fmt.Sprintf("'%s' must be an integer", key))
		}
		return loss("no reviewed bridge mapping")
	}
	mustObj := func() (map[string]json.RawMessage, *RouterError) {
		var obj map[string]json.RawMessage
		if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
			return nil, bad(fmt.Sprintf("'%s' must be an object", key))
		}
		return obj, nil
	}
	mustStrArray := func() *RouterError {
		var arr []json.RawMessage
		if err := json.Unmarshal(raw, &arr); err != nil {
			return bad(fmt.Sprintf("'%s' must be an array of strings", key))
		}
		for _, e := range arr {
			var s string
			if err := json.Unmarshal(e, &s); err != nil {
				return bad(fmt.Sprintf("'%s' must be an array of strings", key))
			}
		}
		return loss("no reviewed bridge mapping")
	}
	switch key {
	case "audio":
		obj, rerr := mustObj()
		if rerr != nil {
			return rerr
		}
		// Reviewed shape per Chat Completions audio param:
		// {"voice":..., "format":...}. Unknown members or malformed
		// nested values are 400 even in lossy mode; well-formed is a
		// diagnosed loss, never forwarded.
		for k, v := range obj {
			switch k {
			case "voice", "format":
				if isNull(v) {
					return bad(fmt.Sprintf("'%s.%s' must be a string", key, k))
				}
				var s string
				if err := json.Unmarshal(v, &s); err != nil || s == "" {
					return bad(fmt.Sprintf("'%s.%s' must be a non-empty string", key, k))
				}
			default:
				return bad(fmt.Sprintf("Unsupported or invalid request field for translation: %q", key+"."+k))
			}
		}
		if len(obj) == 0 {
			return bad(fmt.Sprintf("'%s' must be an object", key))
		}
		return loss("no reviewed bridge mapping")
	case "prediction":
		obj, rerr := mustObj()
		if rerr != nil {
			return rerr
		}
		// Reviewed shape: {"type":"content","content":...}.
		for k, v := range obj {
			switch k {
			case "type":
				var t string
				if err := json.Unmarshal(v, &t); err != nil || t != "content" {
					return bad("'prediction.type' must be 'content'")
				}
			case "content":
				if isNull(v) {
					return bad("'prediction.content' must be a string")
				}
				var s string
				if err := json.Unmarshal(v, &s); err == nil {
					if s == "" {
						return bad("'prediction.content' must be a non-empty string")
					}
				} else {
					// Allow array-of-strings content, but validate strictly.
					var arr []json.RawMessage
					if err := json.Unmarshal(v, &arr); err != nil || len(arr) == 0 {
						return bad("'prediction.content' must be a string")
					}
					for _, e := range arr {
						var es string
						if err := json.Unmarshal(e, &es); err != nil {
							return bad("'prediction.content' must be a string")
						}
					}
				}
			default:
				return bad(fmt.Sprintf("Unsupported or invalid request field for translation: %q", key+"."+k))
			}
		}
		if len(obj) == 0 {
			return bad(fmt.Sprintf("'%s' must be an object", key))
		}
		return loss("no reviewed bridge mapping")
	case "frequency_penalty", "presence_penalty":
		return mustNum()
	case "function_call":
		var s string
		if err := json.Unmarshal(raw, &s); err == nil {
			if s != "none" && s != "auto" {
				return bad("'function_call' must be 'none', 'auto' or a function reference")
			}
			return loss("no reviewed bridge mapping")
		}
		obj, rerr := mustObj()
		if rerr != nil {
			return bad("'function_call' must be 'none', 'auto' or a function reference")
		}
		for k, v := range obj {
			if k != "name" {
				return bad(fmt.Sprintf("Unsupported or invalid request field for translation: %q", "function_call."+k))
			}
			var name string
			if err := json.Unmarshal(v, &name); err != nil || name == "" {
				return bad("'function_call.name' must be a non-empty string")
			}
		}
		return loss("no reviewed bridge mapping")
	case "functions":
		var arr []map[string]json.RawMessage
		if err := json.Unmarshal(raw, &arr); err != nil {
			return bad("'functions' must contain objects")
		}
		for i, fn := range arr {
			for k, v := range fn {
				switch k {
				case "name":
					var name string
					if err := json.Unmarshal(v, &name); err != nil || name == "" {
						return bad(fmt.Sprintf("'functions[%d]'.name' must be a non-empty string", i))
					}
				case "description":
					var s string
					if err := json.Unmarshal(v, &s); err != nil {
						return bad(fmt.Sprintf("'functions[%d]'.description' must be a string", i))
					}
				case "parameters":
					var obj map[string]json.RawMessage
					if err := json.Unmarshal(v, &obj); err != nil || obj == nil {
						return bad(fmt.Sprintf("'functions[%d]'.parameters' must be an object", i))
					}
				default:
					return bad(fmt.Sprintf("Unsupported or invalid request field for translation: %q", fmt.Sprintf("functions[%d].%s", i, k)))
				}
			}
		}
		return loss("no reviewed bridge mapping")
	case "logit_bias":
		obj, rerr := mustObj()
		if rerr != nil {
			return rerr
		}
		for _, v := range obj {
			lit := strings.TrimSpace(string(v))
			if lit == "" || lit[0] == '"' || lit[0] == '\'' {
				return bad("'logit_bias' values must be numbers")
			}
			if _, rerr := jsonFinite(v, ""); rerr != nil {
				return bad("'logit_bias' values must be numbers")
			}
		}
		return loss("no reviewed bridge mapping")
	case "logprobs":
		return mustBool()
	case "modalities":
		return mustStrArray()
	case "reasoning_effort", "verbosity", "prompt_cache_key", "prompt_cache_retention",
		"safety_identifier", "service_tier", "user":
		return mustStr(true)
	case "response_format":
		obj, rerr := mustObj()
		if rerr != nil {
			return rerr
		}
		var typ string
		rawT, ok := obj["type"]
		if !ok {
			return bad("'response_format.type' is required")
		}
		if err := json.Unmarshal(rawT, &typ); err != nil ||
			(typ != "text" && typ != "json_object" && typ != "json_schema") {
			return bad("'response_format.type' must be 'text', 'json_object' or 'json_schema'")
		}
		for k, v := range obj {
			switch k {
			case "type":
			case "json_schema":
				var schema map[string]json.RawMessage
				if err := json.Unmarshal(v, &schema); err != nil || schema == nil {
					return bad("'response_format.json_schema' must be an object")
				}
			default:
				return bad(fmt.Sprintf("Unsupported or invalid request field for translation: %q", "response_format."+k))
			}
		}
		return loss("no reviewed bridge mapping")
	case "seed", "top_logprobs":
		return mustInt()
	case "store":
		// Handled by the caller for exact false-match policy; reaching
		// here means a direct call, so validate strictly.
		var b bool
		if err := json.Unmarshal(raw, &b); err != nil {
			return bad("'store' must be bool")
		}
		return loss("stateless Responses translation forces store=false")
	case "web_search_options":
		obj, rerr := mustObj()
		if rerr != nil {
			return rerr
		}
		for k, v := range obj {
			switch k {
			case "search_context_size":
				var s string
				if err := json.Unmarshal(v, &s); err != nil ||
					(s != "low" && s != "medium" && s != "high") {
					return bad("'web_search_options.search_context_size' must be 'low', 'medium' or 'high'")
				}
			case "user_location":
				var loc map[string]json.RawMessage
				if err := json.Unmarshal(v, &loc); err != nil || loc == nil {
					return bad("'web_search_options.user_location' must be an object")
				}
			default:
				return bad(fmt.Sprintf("Unsupported or invalid request field for translation: %q", "web_search_options."+k))
			}
		}
		return loss("no reviewed bridge mapping")
	default:
		lose(key, "no reviewed bridge mapping")
		return nil
	}
}
