// Chat ingress decoding: closed, typed validation of a Chat Completions
// request into the semantic IR. Unknown fields are validation errors, never
// silent accepts. Known fields without a milestone-2 bridge mapping become
// Loss records for the strict/lossy policy.
package protocol

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
)

// DecodeChatRequest decodes raw JSON Chat request bytes into the IR plus the
// planned losses. It performs no I/O.
func DecodeChatRequest(raw []byte, lim Limits) (*Generation, []Loss, *RouterError) {
	var top map[string]json.RawMessage
	dec := json.NewDecoder(strings.NewReader(string(raw)))
	dec.UseNumber()
	if err := dec.Decode(&top); err != nil {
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
	// model: required.
	rawModel, ok := top["model"]
	if !ok {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "A model ID is required"}
	}
	var model string
	if err := json.Unmarshal(rawModel, &model); err != nil || strings.TrimSpace(model) == "" {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "A model ID is required"}
	}
	g.Model = model

	// stream: explicit bool only.
	if rawStream, ok := top["stream"]; ok {
		var b bool
		if err := json.Unmarshal(rawStream, &b); err != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'stream' must be bool"}
		}
		g.Stream = b
	}

	// metadata: same-protocol only (mirrors Python); not overridable by lossy.
	if _, ok := top["metadata"]; ok {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
			Msg: "OpenAI metadata requires a same-protocol route"}
	}

	// Closed field gate: every admitted field is represented, diagnosed, or rejected.
	for key := range top {
		switch key {
		case "model", "messages", "temperature", "top_p", "max_tokens",
			"max_completion_tokens", "stop", "stream", "stream_options",
			"tools", "tool_choice", "parallel_tool_calls", "extra_body":
			// handled below
		default:
			if knownChatField(key) {
				if key == "n" && isOne(top[key]) {
					continue // n=1 is an identity; nothing is discarded.
				}
				loseDrop(key, "no reviewed bridge mapping")
				continue
			}
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", key)}
		}
	}

	num := func(key string, min, max float64) (*float64, *RouterError) {
		raw, ok := top[key]
		if !ok || string(raw) == "null" {
			return nil, nil
		}
		var n json.Number
		if err := json.Unmarshal(raw, &n); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s' must be a number", key)}
		}
		f, err := n.Float64()
		if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'body' must contain finite JSON numbers"}
		}
		if f < min || f > max {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s' is outside the supported numeric range", key)}
		}
		return &f, nil
	}
	intPos := func(key string) (*int, *RouterError) {
		raw, ok := top[key]
		if !ok || string(raw) == "null" {
			return nil, nil
		}
		var n json.Number
		if err := json.Unmarshal(raw, &n); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s' must be a positive integer", key)}
		}
		i, err := n.Int64()
		if err != nil || i <= 0 {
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

	// stop: string or array of strings.
	if rawStop, ok := top["stop"]; ok && string(rawStop) != "null" {
		var single string
		if err := json.Unmarshal(rawStop, &single); err == nil {
			g.Stop = []string{single}
		} else {
			var arr []string
			if err := json.Unmarshal(rawStop, &arr); err != nil {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: "'stop' must be a string or array of strings"}
			}
			g.Stop = arr
		}
	}

	// stream_options: only include_usage is bridged.
	if rawSO, ok := top["stream_options"]; ok && string(rawSO) != "null" {
		var so map[string]json.RawMessage
		if err := json.Unmarshal(rawSO, &so); err != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'stream_options' must be an object"}
		}
		for k, v := range so {
			var b bool
			if err := json.Unmarshal(v, &b); err != nil {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: fmt.Sprintf("'stream_options.%s' must be bool", k)}
			}
			switch k {
			case "include_usage":
				g.StreamIncludeUsage = b
			default:
				loseDrop("stream_options."+k, "no reviewed bridge mapping")
			}
		}
	}

	// extra_body: closed generation extension.
	var extraTopK *int
	if rawEB, ok := top["extra_body"]; ok && string(rawEB) != "null" {
		var eb map[string]json.RawMessage
		if err := json.Unmarshal(rawEB, &eb); err != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: "Unsupported or invalid extra_body generation extension"}
		}
		for k, v := range eb {
			switch k {
			case "top_k":
				var n json.Number
				if err := json.Unmarshal(v, &n); err != nil {
					return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
						Msg: "Unsupported or invalid extra_body generation extension"}
				}
				i, err := n.Int64()
				if err != nil || i < 0 {
					return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
						Msg: "Unsupported or invalid extra_body generation extension"}
				}
				tk := int(i)
				extraTopK = &tk
			case "min_p", "repetition_penalty", "thinking":
				loseDrop("extra_body."+k, "no reviewed bridge mapping")
			default:
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
					Msg: "Unsupported or invalid extra_body generation extension"}
			}
		}
	}

	// messages.
	rawMsgs, ok := top["messages"]
	if !ok {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'messages' is required"}
	}
	msgs, rerr := decodeChatMessages(rawMsgs, loseDrop, lim)
	if rerr != nil {
		return nil, nil, rerr
	}
	g.Messages = msgs

	// tools: ordinary function tools only in milestone 2.
	if rawTools, ok := top["tools"]; ok && string(rawTools) != "null" {
		var arr []map[string]json.RawMessage
		if err := json.Unmarshal(rawTools, &arr); err != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'tools' must contain objects"}
		}
		kept := make([]bool, len(arr))
		for i, item := range arr {
			def, drop, rerr := decodeChatTool(i, item, lim)
			if rerr != nil {
				return nil, nil, rerr
			}
			if drop != "" {
				lose(fmt.Sprintf("tools[%d]", i), drop, false)
				continue
			}
			kept[i] = true
			g.Tools = append(g.Tools, *def)
		}
		g.HasTools = true
		_ = kept
	}

	// tool_choice.
	if rawTC, ok := top["tool_choice"]; ok && string(rawTC) != "null" {
		choice, rerr := decodeChatToolChoice(rawTC)
		if rerr != nil {
			return nil, nil, rerr
		}
		g.Choice = choice
	}

	// parallel_tool_calls.
	if rawPTC, ok := top["parallel_tool_calls"]; ok && string(rawPTC) != "null" {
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

	// Reconcile a named choice against tools dropped by the lossy plan: the
	// choice cannot name a tool that will not be sent.
	if g.Choice != nil && g.Choice.Mode == "specific" {
		found := false
		for _, t := range g.Tools {
			if t.Name == g.Choice.Name {
				found = true
				break
			}
		}
		if !found {
			if g.HasTools && len(g.Tools) > 0 {
				lose("tool_choice", "named tool was removed by the translation plan; reconciled to auto", true)
				g.Choice = &ToolChoice{Mode: "auto"}
			} else {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: "'tool_choice' names an unknown tool"}
			}
		}
	}

	// Stash extra top_k for the encoder via a synthetic loss-free channel.
	if extraTopK != nil {
		g.ExtraTopK = extraTopK
	}
	return g, losses, nil
}

// knownChatField is the closed universe of Chat request fields recognized by
// the Python router's generation contract. Fields here without a milestone-2
// bridge become diagnosed losses; anything else is a validation error.
func knownChatField(key string) bool {
	switch key {
	case "messages", "audio", "frequency_penalty", "function_call", "functions",
		"logit_bias", "logprobs", "max_completion_tokens", "max_tokens",
		"modalities", "n", "parallel_tool_calls", "prediction",
		"presence_penalty", "reasoning_effort", "response_format", "seed",
		"stop", "store", "stream", "stream_options", "temperature", "tools",
		"tool_choice", "top_logprobs", "top_p", "verbosity",
		"web_search_options", "extra_body", "model",
		"prompt_cache_key", "prompt_cache_retention", "safety_identifier",
		"service_tier", "user":
		return true
	}
	return false
}

func isOne(raw json.RawMessage) bool {
	var n json.Number
	if err := json.Unmarshal(raw, &n); err != nil {
		return false
	}
	return n.String() == "1"
}

func decodeChatMessages(raw json.RawMessage, lose func(string, string), lim Limits) ([]Message, *RouterError) {
	var arr []map[string]json.RawMessage
	if err := json.Unmarshal(raw, &arr); err != nil {
		return nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'messages' must be an array"}
	}
	var out []Message
	for i, item := range arr {
		m, rerr := decodeChatMessage(i, item, lose, lim)
		if rerr != nil {
			return nil, rerr
		}
		out = append(out, *m)
	}
	return out, nil
}

func chatStringField(item map[string]json.RawMessage, key string) (string, bool, *RouterError) {
	raw, ok := item[key]
	if !ok || string(raw) == "null" {
		return "", false, nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err != nil {
		return "", false, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: fmt.Sprintf("'messages.%s' must be a string", key)}
	}
	return s, true, nil
}

func decodeChatMessage(i int, item map[string]json.RawMessage, lose func(string, string), lim Limits) (*Message, *RouterError) {
	role, ok, rerr := chatStringField(item, "role")
	if rerr != nil {
		return nil, rerr
	}
	if !ok || strings.TrimSpace(role) == "" {
		return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'messages' must contain objects with string roles"}
	}
	for key := range item {
		switch key {
		case "role", "content", "tool_calls", "tool_call_id", "name":
		default:
			return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: fmt.Sprintf("Unsupported or invalid request field for translation: messages[%d].%s", i, key)}
		}
	}
	m := &Message{}
	switch role {
	case "system":
		m.Role = RoleSystem
	case "user":
		m.Role = RoleUser
	case "assistant":
		m.Role = RoleAssistant
	case "tool":
		m.Role = RoleTool
	case "developer", "function":
		return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
			Msg: fmt.Sprintf("messages[%d].role %q requires a same-protocol route", i, role)}
	default:
		return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'messages' must contain objects with string roles"}
	}
	if _, ok := item["name"]; ok {
		lose(fmt.Sprintf("messages[%d].name", i), "no reviewed bridge mapping")
	}

	// content: string | array of blocks | null.
	if rawC, ok := item["content"]; ok && string(rawC) != "null" {
		var s string
		if err := json.Unmarshal(rawC, &s); err == nil {
			if s != "" || m.Role == RoleUser || m.Role == RoleSystem {
				m.Texts = append(m.Texts, TextContent{Text: s})
			} else if m.Role == RoleAssistant && s != "" {
				m.Texts = append(m.Texts, TextContent{Text: s})
			}
		} else {
			var blocks []map[string]json.RawMessage
			if err := json.Unmarshal(rawC, &blocks); err != nil {
				return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: "'messages.content' must be a string, array or null"}
			}
			for bi, b := range blocks {
				t, rerr := decodeChatContentBlock(i, bi, b, m.Role, lose)
				if rerr != nil {
					return nil, rerr
				}
				if t != nil {
					m.Texts = append(m.Texts, *t)
				}
			}
		}
	}

	if m.Role == RoleAssistant {
		if rawTC, ok := item["tool_calls"]; ok {
			var calls []map[string]json.RawMessage
			if err := json.Unmarshal(rawTC, &calls); err != nil {
				return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: "'messages.tool_calls' must be an array"}
			}
			for ci, c := range calls {
				tc, rerr := decodeChatToolCall(i, ci, c, lim)
				if rerr != nil {
					return nil, rerr
				}
				m.ToolCalls = append(m.ToolCalls, *tc)
			}
		}
	} else if _, ok := item["tool_calls"]; ok {
		return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'messages.tool_calls' is only valid on assistant messages"}
	}

	if m.Role == RoleTool {
		id, ok, rerr := chatStringField(item, "tool_call_id")
		if rerr != nil {
			return nil, rerr
		}
		if !ok || id == "" {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'messages.tool_call_id' is required on tool messages"}
		}
		var content string
		for _, t := range m.Texts {
			content += t.Text
		}
		m.Texts = nil
		m.Results = append(m.Results, ToolResult{CallID: id, Content: content})
	}
	return m, nil
}

func decodeChatContentBlock(mi, bi int, b map[string]json.RawMessage, role Role, lose func(string, string)) (*TextContent, *RouterError) {
	var typ string
	if raw, ok := b["type"]; ok && string(raw) != "null" {
		_ = json.Unmarshal(raw, &typ)
	}
	prefix := fmt.Sprintf("messages[%d].content[%d]", mi, bi)
	switch typ {
	case "text":
		raw, ok := b["text"]
		if !ok || string(raw) == "null" {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'messages.content' text blocks require a string 'text'"}
		}
		var s string
		if err := json.Unmarshal(raw, &s); err != nil {
			// Structured text (array of parts) has no reviewed mapping.
			lose(prefix, "no reviewed bridge mapping")
			return nil, nil
		}
		if s == "" && role != RoleUser {
			return nil, nil
		}
		return &TextContent{Text: s}, nil
	case "image_url", "input_audio", "file", "refusal":
		lose(prefix+"."+typ, "no reviewed bridge mapping")
		return nil, nil
	default:
		return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
			Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", prefix+".type")}
	}
}

func decodeChatToolCall(mi, ci int, c map[string]json.RawMessage, lim Limits) (*ToolCall, *RouterError) {
	prefix := fmt.Sprintf("messages[%d].tool_calls[%d]", mi, ci)
	var typ string
	if raw, ok := c["type"]; ok && string(raw) != "null" {
		_ = json.Unmarshal(raw, &typ)
	}
	if typ != "" && typ != "function" {
		return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
			Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", prefix+".type")}
	}
	rawFn, ok := c["function"]
	if !ok {
		return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: fmt.Sprintf("'%s.function' is required", prefix)}
	}
	var fn map[string]json.RawMessage
	if err := json.Unmarshal(rawFn, &fn); err != nil {
		return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: fmt.Sprintf("'%s.function' must be an object", prefix)}
	}
	var id string
	if rawID, ok := c["id"]; ok && string(rawID) != "null" {
		_ = json.Unmarshal(rawID, &id)
	}
	var name string
	if rawN, ok := fn["name"]; ok {
		_ = json.Unmarshal(rawN, &name)
	}
	if name == "" {
		return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: fmt.Sprintf("'%s.function.name' is required", prefix)}
	}
	args := json.RawMessage("{}")
	if rawA, ok := fn["arguments"]; ok && string(rawA) != "null" {
		var s string
		if err := json.Unmarshal(rawA, &s); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s.function.arguments' must be a JSON string", prefix)}
		}
		if len(s) > lim.MaxArgsChars {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s.function.arguments' exceeds the size bound", prefix)}
		}
		var v any
		if err := json.Unmarshal([]byte(s), &v); err != nil {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s.function.arguments' must be valid JSON", prefix)}
		}
		args = json.RawMessage([]byte(s))
	}
	return &ToolCall{ID: id, Name: name, Arguments: args}, nil
}

func decodeChatTool(i int, item map[string]json.RawMessage, lim Limits) (*ToolDef, string, *RouterError) {
	var typ string
	if raw, ok := item["type"]; ok && string(raw) != "null" {
		_ = json.Unmarshal(raw, &typ)
	}
	if typ != "" && typ != "function" {
		return nil, "tool type has no reviewed bridge mapping", nil
	}
	rawFn, ok := item["function"]
	if !ok {
		return nil, "", &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: fmt.Sprintf("'tools[%d].function' is required", i)}
	}
	var fn map[string]json.RawMessage
	if err := json.Unmarshal(rawFn, &fn); err != nil {
		return nil, "", &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: fmt.Sprintf("'tools[%d].function' must be an object", i)}
	}
	var name string
	if rawN, ok := fn["name"]; ok {
		_ = json.Unmarshal(rawN, &name)
	}
	if name == "" {
		return nil, "", &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: fmt.Sprintf("'tools[%d].function.name' is required", i)}
	}
	var desc string
	if rawD, ok := fn["description"]; ok && string(rawD) != "null" {
		if err := json.Unmarshal(rawD, &desc); err != nil {
			return nil, "", &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'tools[%d].function.description' must be a string", i)}
		}
	}
	schema := json.RawMessage(`{"type":"object"}`)
	if rawP, ok := fn["parameters"]; ok && string(rawP) != "null" {
		if len(rawP) > lim.MaxArgsChars {
			return nil, "", &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'tools[%d].function.parameters' exceeds the size bound", i)}
		}
		var v any
		if err := json.Unmarshal(rawP, &v); err != nil {
			return nil, "", &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'tools[%d].function.parameters' must be valid JSON", i)}
		}
		obj, isObj := v.(map[string]any)
		if !isObj {
			return nil, "", &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'tools[%d].function.parameters' must be a JSON object", i)}
		}
		_ = obj
		schema = append(json.RawMessage(nil), rawP...)
	}
	for k := range fn {
		switch k {
		case "name", "description", "parameters", "strict":
		default:
			return nil, "", &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: fmt.Sprintf("Unsupported or invalid request field for translation: tools[%d].function.%s", i, k)}
		}
	}
	return &ToolDef{Name: name, Description: desc, Schema: schema}, "", nil
}

func decodeChatToolChoice(raw json.RawMessage) (*ToolChoice, *RouterError) {
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		switch s {
		case "none":
			return &ToolChoice{Mode: "none"}, nil
		case "auto":
			return &ToolChoice{Mode: "auto"}, nil
		case "required":
			return &ToolChoice{Mode: "any"}, nil
		default:
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'tool_choice' must be 'none', 'auto', 'required' or a function reference"}
		}
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil {
		return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'tool_choice' must be 'none', 'auto', 'required' or a function reference"}
	}
	var typ string
	if rawT, ok := obj["type"]; ok {
		_ = json.Unmarshal(rawT, &typ)
	}
	if typ != "function" {
		return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
			Msg: "Unsupported or invalid request field for translation: \"tool_choice.type\""}
	}
	var fn map[string]json.RawMessage
	if err := json.Unmarshal(obj["function"], &fn); err != nil {
		return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'tool_choice.function' must be an object"}
	}
	var name string
	if rawN, ok := fn["name"]; ok {
		_ = json.Unmarshal(rawN, &name)
	}
	if name == "" {
		return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'tool_choice.function.name' is required"}
	}
	return &ToolChoice{Mode: "specific", Name: name}, nil
}
