// Gemini ingress decoding: closed, typed validation of a
// GenerateContentRequest body into the semantic IR for the Chat upstream.
// The public model and the streaming mode come from the parsed URL and
// method (never from the body): a body carrying "model" or "stream" is
// rejected. Unknown fields are validation errors, never silent accepts.
// Known-but-unbridged fields become Loss records for the strict/lossy
// policy — but only when well-formed: malformed types/values and unknown
// nested members are validation errors in both modes, before upstream I/O.
//
// Null policy mirrors the Chat decoder: explicit null on an optional field
// means "absent" and is skipped, except for nested boolean controls, where
// null is a type error. Omitted, null, zero and false are distinguished
// explicitly at every boundary.
//
// Alias policy: Gemini REST uses camelCase, but clients send snake_case
// spellings as well (system_instruction, generation_config, ...). Both are
// accepted at every object boundary; a request that sets the same member in
// both spellings is rejected as a collision, and unknown nested members are
// rejected in both modes. Only these documented camel/snake pairs exist:
// no other renaming is performed.
//
// Ordering rule: the IR carries assistant text as one ordered string plus
// an ordered tool-call list, and tool results as an ordered list. A model
// content that interleaves text with functionCall, or a user content that
// mixes text with functionResponse, has no exact Chat representation:
// reordering silently would change the conversation, so mixed-order
// contents are rejected in both modes rather than guessed.
//
// Identity policy (documented, scoped to one request): supplied
// functionCall/functionResponse ids that satisfy the cross-dialect tool
// identity contract ([A-Za-z0-9_-]{1,64}) are preserved exactly. A supplied
// id that violates the contract cannot be carried over the Chat bridge, so
// it is replaced by a router-local compatibility identity "gdec-N" that is
// consistent for repeated occurrences of the same original within the
// request. A missing id on a functionCall mints "gdec-N"; a missing id on a
// functionResponse correlates by name to the single pending call with that
// name. Zero matches, or more than one pending call with the same name
// (parallel same-name ambiguity, including repeats across turns), is a 400:
// the router never invents provider-private opaque ids or signatures.
//
// Source contracts (verified November 2026):
//
//	GenerateContentRequest/Response, Content/Part, FunctionDeclaration,
//	FunctionCall/FunctionResponse id/args/response shapes, usageMetadata
//	(promptTokenCount still includes cached content; totalTokenCount covers
//	prompt + tool-use + thoughts + candidates):
//	https://ai.google.dev/api/generate-content
//	streamGenerateContent (alt=sse SSE frames; otherwise the stream is one
//	JSON array of GenerateContentResponse objects):
//	https://ai.google.dev/api/rest/v1beta/models/streamGenerateContent
//	Function calling (declaration parameters vs parametersJsonSchema,
//	optional call/response ids):
//	https://ai.google.dev/gemini-api/docs/function-calling
//	Chat completions request/response and streaming (finish reasons,
//	delta tool_calls, terminal usage chunk, [DONE]):
//	https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"regexp"
	"sort"
	"strings"
)

// DecodeGeminiRequest decodes raw JSON Gemini GenerateContentRequest bytes
// into the IR plus the planned losses. publicModel is the model from the
// parsed request URL and stream is the method-derived mode
// (streamGenerateContent); both are set on the Generation for the shared
// Chat encoder, which always adds stream_options.include_usage on streams.
// It performs no I/O.
func DecodeGeminiRequest(raw []byte, publicModel string, stream bool, lim Limits) (*Generation, []Loss, *RouterError) {
	var top map[string]json.RawMessage
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(&top); err != nil {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'body' must be a JSON object"}
	}
	if top == nil {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'body' must be a JSON object"}
	}
	// The model and the streaming mode live in the URL and method, never in
	// the Gemini body.
	for _, k := range []string{"model", "stream"} {
		if _, ok := top[k]; ok {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s' must come from the request URL and method, not the body", k)}
		}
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

	g := &Generation{Model: publicModel, Stream: stream}

	obj, rerr := gdecObject(top, map[string]bool{
		"contents": true, "systemInstruction": true, "tools": true,
		"toolConfig": true, "safetySettings": true, "generationConfig": true,
		"cachedContent": true, "labels": true, "continuationToken": true,
		"serviceTier": true, "store": true,
	}, "request")
	if rerr != nil {
		return nil, nil, rerr
	}
	// Router-held state references have no translated representation: they
	// require a native Gemini route.
	for _, k := range []string{"cachedContent", "continuationToken"} {
		if v, ok := obj[k]; ok && !isNull(v) {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s' refers to state held by Gemini and requires a native Gemini route", k)}
		}
	}

	d := &gdecDecoder{lim: lim, loseDrop: loseDrop, lose: lose}
	if rawSys, ok := obj["systemInstruction"]; ok && !isNull(rawSys) {
		text, rerr := d.systemText(rawSys)
		if rerr != nil {
			return nil, nil, rerr
		}
		if text != "" {
			g.Messages = append(g.Messages, Message{Role: RoleSystem, Texts: []TextContent{{Text: text}}})
		}
	}
	if rawContents, ok := obj["contents"]; !ok || isNull(rawContents) {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'contents' must be a non-empty array"}
	} else {
		msgs, rerr := d.messages(rawContents)
		if rerr != nil {
			return nil, nil, rerr
		}
		g.Messages = append(g.Messages, msgs...)
	}
	hasNonSystem := false
	for _, m := range g.Messages {
		if m.Role != RoleSystem {
			hasNonSystem = true
		}
	}
	if !hasNonSystem {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'contents' has nothing that can be translated to this destination"}
	}

	if rawGen, ok := obj["generationConfig"]; ok && !isNull(rawGen) {
		if rerr := d.generation(rawGen, g); rerr != nil {
			return nil, nil, rerr
		}
	}
	if rawTools, ok := obj["tools"]; ok && !isNull(rawTools) {
		if rerr := d.tools(rawTools, g); rerr != nil {
			return nil, nil, rerr
		}
	}
	if rawTC, ok := obj["toolConfig"]; ok && !isNull(rawTC) {
		if rerr := d.toolConfig(rawTC, g); rerr != nil {
			return nil, nil, rerr
		}
	}
	if rawSafety, ok := obj["safetySettings"]; ok && !isNull(rawSafety) {
		var arr []map[string]json.RawMessage
		if err := json.Unmarshal(rawSafety, &arr); err != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'safetySettings' must be an array"}
		}
		for i, item := range arr {
			if item == nil {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'safetySettings' must contain objects"}
			}
			if _, rerr := gdecObject(item, map[string]bool{
				"category": true, "threshold": true, "method": true,
			}, fmt.Sprintf("safetySettings[%d]", i)); rerr != nil {
				return nil, nil, rerr
			}
		}
		loseDrop("safetySettings", "safety thresholds are Gemini-specific; the destination applies its own moderation")
	}
	if rawLabels, ok := obj["labels"]; ok && !isNull(rawLabels) {
		var m map[string]json.RawMessage
		if err := json.Unmarshal(rawLabels, &m); err != nil || m == nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'labels' must be an object"}
		}
		loseDrop("labels", "request labels are Gemini billing metadata with no equivalent")
	}
	if rawTier, ok := obj["serviceTier"]; ok && !isNull(rawTier) {
		var s string
		if err := json.Unmarshal(rawTier, &s); err != nil || s == "" {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'serviceTier' must be a string"}
		}
		loseDrop("serviceTier", "service tiers are provider-specific")
	}
	if rawStore, ok := obj["store"]; ok && !isNull(rawStore) {
		var b bool
		if err := json.Unmarshal(rawStore, &b); err != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'store' must be bool"}
		}
		loseDrop("store", "the logging preference is provider-specific")
	}

	if g.Choice != nil && (g.Choice.Mode == "specific" || g.Choice.Mode == "any") && !g.HasTools {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'toolConfig' requires 'tools'"}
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
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'toolConfig' names an unknown tool"}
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
	return g, boundLosses(losses), nil
}

// gdecDecoder carries the per-request decode state: the id-compatibility
// map, the pending model calls awaiting functionResponses, and the loss
// channels.
type gdecDecoder struct {
	lim      Limits
	lose     func(string, string, bool)
	loseDrop func(string, string)
	nextID   int
	compat   map[string]string
	pending  []gdecPending
}

type gdecPending struct {
	id   string
	name string
}

// gdecSnake converts one snake_case spelling to camelCase, mirroring the
// documented Gemini alias rule.
var gdecSnakeRe = regexp.MustCompile(`_([a-z0-9])`)

func gdecSnake(name string) string {
	return gdecSnakeRe.ReplaceAllStringFunc(name, func(m string) string {
		return strings.ToUpper(m[1:])
	})
}

// gdecObject validates a JSON object with camelCase-or-snake_case members.
// Members mapping to the same camelCase name from both spellings are a
// collision error; unknown members are translation errors. Null members
// are kept (callers treat null as absent); the returned map is keyed by
// camelCase.
func gdecObject(item map[string]json.RawMessage, allowed map[string]bool, what string) (map[string]json.RawMessage, *RouterError) {
	out := make(map[string]json.RawMessage, len(item))
	keys := make([]string, 0, len(item))
	for k := range item {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		camel := k
		if strings.Contains(k, "_") {
			camel = gdecSnake(k)
		}
		if !allowed[camel] {
			return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", what+"."+k)}
		}
		if _, dup := out[camel]; dup {
			return nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'%s' sets %s more than once (camelCase and snake_case)", what, camel)}
		}
		out[camel] = item[k]
	}
	return out, nil
}

func (d *gdecDecoder) bad(msg string) *RouterError {
	return &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: msg}
}

// gdecCompatID returns the stable identity for one model call: supplied
// ids that satisfy the cross-dialect contract are preserved; any other
// non-empty supplied id maps consistently to a router-local gdec-N, and a
// missing id mints a fresh gdec-N scoped to this request.
func (d *gdecDecoder) gdecCompatID(original string) string {
	if original != "" {
		if validateToolName(original) == nil {
			return original
		}
		if d.compat == nil {
			d.compat = map[string]string{}
		}
		if v, ok := d.compat[original]; ok {
			return v
		}
	}
	d.nextID++
	id := fmt.Sprintf("gdec-%d", d.nextID)
	if original != "" {
		if d.compat == nil {
			d.compat = map[string]string{}
		}
		d.compat[original] = id
	}
	return id
}

func (d *gdecDecoder) systemText(raw json.RawMessage) (string, *RouterError) {
	var content map[string]json.RawMessage
	if err := json.Unmarshal(raw, &content); err != nil || content == nil {
		return "", d.bad("'systemInstruction' must be an object")
	}
	obj, rerr := gdecObject(content, map[string]bool{"role": true, "parts": true}, "systemInstruction")
	if rerr != nil {
		return "", rerr
	}
	rawParts, ok := obj["parts"]
	if !ok || isNull(rawParts) {
		return "", d.bad("'systemInstruction.parts' must be an array")
	}
	var parts []map[string]json.RawMessage
	if err := json.Unmarshal(rawParts, &parts); err != nil {
		return "", d.bad("'systemInstruction.parts' must be an array")
	}
	var texts []string
	for i, p := range parts {
		if p == nil {
			return "", d.bad("'systemInstruction.parts' must contain objects")
		}
		part, rerr := gdecObject(p, gdecPartKeys(), fmt.Sprintf("systemInstruction.parts[%d]", i))
		if rerr != nil {
			return "", rerr
		}
		if thoughtOnly(part) {
			d.lose(fmt.Sprintf("systemInstruction.parts[%d].thought", i), "thought summaries are provider-private reasoning state", false)
			continue
		}
		kind := gdecDataKind(part)
		if kind != "text" {
			if kind == "" {
				return "", d.bad(fmt.Sprintf("'systemInstruction.parts[%d]' must contain text", i))
			}
			return "", &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: fmt.Sprintf("'systemInstruction.parts[%d]' accepts text parts only", i)}
		}
		var s string
		if err := json.Unmarshal(part["text"], &s); err != nil {
			return "", d.bad(fmt.Sprintf("'systemInstruction.parts[%d].text' must be a string", i))
		}
		texts = append(texts, s)
	}
	return strings.Join(texts, "\n"), nil
}

func gdecPartKeys() map[string]bool {
	return map[string]bool{
		"text": true, "inlineData": true, "fileData": true,
		"functionCall": true, "functionResponse": true,
		"executableCode": true, "codeExecutionResult": true,
		"toolCall": true, "toolResponse": true,
		"thought": true, "thoughtSignature": true,
		"videoMetadata": true, "mediaResolution": true, "partMetadata": true,
		"mediaProcessing": true, "audioTranscription": true, "speechMetadata": true,
	}
}

// gdecDataKind names the single set data member of a normalized part, or
// "" when none is set. More than one is a malformed request.
func gdecDataKind(part map[string]json.RawMessage) string {
	found := ""
	for _, k := range []string{"text", "inlineData", "fileData", "functionCall", "functionResponse", "executableCode", "codeExecutionResult", "toolCall", "toolResponse"} {
		if v, ok := part[k]; ok && !isNull(v) {
			if found != "" {
				return "!"
			}
			found = k
		}
	}
	return found
}

func thoughtOnly(part map[string]json.RawMessage) bool {
	v, ok := part["thought"]
	return ok && !isNull(v)
}

func (d *gdecDecoder) messages(raw json.RawMessage) ([]Message, *RouterError) {
	var arr []map[string]json.RawMessage
	if err := json.Unmarshal(raw, &arr); err != nil || arr == nil {
		return nil, d.bad("'contents' must be a non-empty array")
	}
	if len(arr) == 0 {
		return nil, d.bad("'contents' must be a non-empty array")
	}
	var out []Message
	for ci, item := range arr {
		if item == nil {
			return nil, d.bad("'contents' must contain objects")
		}
		obj, rerr := gdecObject(item, map[string]bool{"role": true, "parts": true}, fmt.Sprintf("contents[%d]", ci))
		if rerr != nil {
			return nil, rerr
		}
		role := "user"
		if rawRole, ok := obj["role"]; ok && !isNull(rawRole) {
			if err := json.Unmarshal(rawRole, &role); err != nil {
				return nil, d.bad(fmt.Sprintf("'contents[%d].role' must be a string", ci))
			}
		}
		if role != "user" && role != "model" {
			return nil, d.bad(fmt.Sprintf("'contents[%d].role' must be 'user' or 'model'", ci))
		}
		rawParts, ok := obj["parts"]
		if !ok || isNull(rawParts) {
			return nil, d.bad(fmt.Sprintf("'contents[%d].parts' must be an array", ci))
		}
		var parts []map[string]json.RawMessage
		if err := json.Unmarshal(rawParts, &parts); err != nil {
			return nil, d.bad(fmt.Sprintf("'contents[%d].parts' must be an array", ci))
		}
		if role == "model" {
			m, rerr := d.modelTurn(ci, parts)
			if rerr != nil {
				return nil, rerr
			}
			if m != nil {
				out = append(out, *m)
			}
			continue
		}
		ms, rerr := d.userTurn(ci, parts)
		if rerr != nil {
			return nil, rerr
		}
		out = append(out, ms...)
	}
	return out, nil
}

// modelTurn decodes one model content. All text parts must precede all
// functionCall parts; interleaved text after a call is rejected rather than
// reordered into the IR split.
func (d *gdecDecoder) modelTurn(ci int, parts []map[string]json.RawMessage) (*Message, *RouterError) {
	m := &Message{Role: RoleAssistant}
	seenCall := false
	for pi, p := range parts {
		if p == nil {
			return nil, d.bad("'contents' parts must be objects")
		}
		path := fmt.Sprintf("contents[%d].parts[%d]", ci, pi)
		part, rerr := gdecObject(p, gdecPartKeys(), path)
		if rerr != nil {
			return nil, rerr
		}
		if v, ok := part["thought"]; ok && !isNull(v) {
			var b bool
			if err := json.Unmarshal(v, &b); err != nil {
				return nil, d.bad(fmt.Sprintf("'%s.thought' must be bool", path))
			}
			if b {
				d.lose(path+".thought", "thought summaries are provider-private reasoning state", false)
				continue
			}
		}
		if v, ok := part["thoughtSignature"]; ok && !isNull(v) {
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return nil, d.bad(fmt.Sprintf("'%s.thoughtSignature' must be a string", path))
			}
			d.lose(path+".thoughtSignature", "thought signatures are provider-private reasoning state", false)
		}
		kind := gdecDataKind(part)
		if kind == "!" {
			return nil, d.bad(fmt.Sprintf("'%s' sets more than one part payload", path))
		}
		switch kind {
		case "text":
			var s string
			if err := json.Unmarshal(part["text"], &s); err != nil {
				return nil, d.bad(fmt.Sprintf("'%s.text' must be a string", path))
			}
			if seenCall && s != "" {
				return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
					Msg: fmt.Sprintf("'%s' interleaves text with function calls; mixed order requires a same-protocol route", path)}
			}
			if s != "" {
				m.Texts = append(m.Texts, TextContent{Text: s})
			}
		case "functionCall":
			seenCall = true
			tc, rerr := d.functionCall(path, part["functionCall"])
			if rerr != nil {
				return nil, rerr
			}
			for _, e := range m.ToolCalls {
				if e.ID == tc.ID {
					return nil, d.bad(fmt.Sprintf("'%s.functionCall.id' conflicts with another call identity", path))
				}
			}
			m.ToolCalls = append(m.ToolCalls, *tc)
			d.pending = append(d.pending, gdecPending{id: tc.ID, name: tc.Name})
		case "":
			// Metadata-only part (e.g. partMetadata) carries no translatable
			// payload.
			d.lose(path, "part metadata has no equivalent on this destination", false)
		default:
			if rerr := d.loseDataPart(path, kind, part[kind]); rerr != nil {
				return nil, rerr
			}
		}
	}
	if len(m.Texts) == 0 && len(m.ToolCalls) == 0 {
		return nil, nil
	}
	return m, nil
}

// userTurn decodes one user content into tool messages plus at most one
// user message. Text and functionResponse in the same content are rejected
// rather than split in a guessed order.
func (d *gdecDecoder) userTurn(ci int, parts []map[string]json.RawMessage) ([]Message, *RouterError) {
	var out []Message
	var sb strings.Builder
	hasText := false
	hasResponse := false
	for pi, p := range parts {
		if p == nil {
			return nil, d.bad("'contents' parts must be objects")
		}
		path := fmt.Sprintf("contents[%d].parts[%d]", ci, pi)
		part, rerr := gdecObject(p, gdecPartKeys(), path)
		if rerr != nil {
			return nil, rerr
		}
		if v, ok := part["thought"]; ok && !isNull(v) {
			var b bool
			if err := json.Unmarshal(v, &b); err != nil {
				return nil, d.bad(fmt.Sprintf("'%s.thought' must be bool", path))
			}
			if b {
				d.lose(path+".thought", "thought summaries are provider-private reasoning state", false)
				continue
			}
		}
		if v, ok := part["thoughtSignature"]; ok && !isNull(v) {
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return nil, d.bad(fmt.Sprintf("'%s.thoughtSignature' must be a string", path))
			}
			d.lose(path+".thoughtSignature", "thought signatures are provider-private reasoning state", false)
		}
		kind := gdecDataKind(part)
		if kind == "!" {
			return nil, d.bad(fmt.Sprintf("'%s' sets more than one part payload", path))
		}
		switch kind {
		case "text":
			var s string
			if err := json.Unmarshal(part["text"], &s); err != nil {
				return nil, d.bad(fmt.Sprintf("'%s.text' must be a string", path))
			}
			if s != "" {
				hasText = true
				sb.WriteString(s)
			}
		case "functionResponse":
			hasResponse = true
			tool, rerr := d.functionResponse(path, part["functionResponse"])
			if rerr != nil {
				return nil, rerr
			}
			out = append(out, Message{Role: RoleTool, Results: []ToolResult{*tool}})
		case "":
			d.lose(path, "part metadata has no equivalent on this destination", false)
		default:
			if rerr := d.loseDataPart(path, kind, part[kind]); rerr != nil {
				return nil, rerr
			}
		}
	}
	if hasText && hasResponse {
		return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
			Msg: fmt.Sprintf("'contents[%d]' mixes text with function responses; mixed order requires a same-protocol route", ci)}
	}
	if sb.Len() > 0 {
		out = append(out, Message{Role: RoleUser, Texts: []TextContent{{Text: sb.String()}}})
	}
	return out, nil
}

// loseDataPart validates a well-formed out-of-scope data part and records
// the diagnosed loss. Malformed values are 400 in both modes.
func (d *gdecDecoder) loseDataPart(path, kind string, raw json.RawMessage) *RouterError {
	switch kind {
	case "inlineData", "fileData":
		var obj map[string]json.RawMessage
		if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
			return d.bad(fmt.Sprintf("'%s.%s' must be an object", path, kind))
		}
		d.lose(path+"."+kind, "media input has no reviewed bridge mapping", false)
		return nil
	case "executableCode", "codeExecutionResult", "toolCall", "toolResponse":
		var obj map[string]json.RawMessage
		if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
			return d.bad(fmt.Sprintf("'%s.%s' must be an object", path, kind))
		}
		return &RouterError{Status: 400, Code: CodeInvalidGeneration,
			Msg: fmt.Sprintf("'%s.%s' requires a same-protocol route", path, kind)}
	default:
		return &RouterError{Status: 400, Code: CodeInvalidGeneration,
			Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", path+"."+kind)}
	}
}

func (d *gdecDecoder) functionCall(path string, raw json.RawMessage) (*ToolCall, *RouterError) {
	var m map[string]json.RawMessage
	if err := json.Unmarshal(raw, &m); err != nil || m == nil {
		return nil, d.bad(fmt.Sprintf("'%s.functionCall' must be an object", path))
	}
	obj, rerr := gdecObject(m, map[string]bool{
		"id": true, "name": true, "args": true, "partialArgs": true, "willContinue": true,
	}, path+".functionCall")
	if rerr != nil {
		return nil, rerr
	}
	if v, ok := obj["partialArgs"]; ok && !isNull(v) {
		return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
			Msg: fmt.Sprintf("'%s.functionCall.partialArgs' requires a same-protocol route", path)}
	}
	if v, ok := obj["willContinue"]; ok && !isNull(v) {
		return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
			Msg: fmt.Sprintf("'%s.functionCall.willContinue' requires a same-protocol route", path)}
	}
	var name string
	if v, ok := obj["name"]; !ok || isNull(v) || json.Unmarshal(v, &name) != nil || name == "" {
		return nil, d.bad(fmt.Sprintf("'%s.functionCall.name' must be a non-empty string", path))
	}
	if err := validateToolName(name); err != nil {
		return nil, d.bad(fmt.Sprintf("'%s.functionCall.name' %s", path, err.Error()))
	}
	var original string
	if v, ok := obj["id"]; ok && !isNull(v) {
		if err := json.Unmarshal(v, &original); err != nil {
			return nil, d.bad(fmt.Sprintf("'%s.functionCall.id' must be a string", path))
		}
	}
	id := d.gdecCompatID(original)
	if original != "" && id != original {
		d.lose(path+".functionCall.id", "call identity is approximated to the bridge contract", true)
	}
	args := json.RawMessage("{}")
	if v, ok := obj["args"]; ok && !isNull(v) {
		compacted, rerr := gdecCompactObject(fmt.Sprintf("'%s.functionCall.args'", path), v, d.lim)
		if rerr != nil {
			return nil, rerr
		}
		args = compacted
	}
	return &ToolCall{ID: id, Name: name, Arguments: args}, nil
}

func (d *gdecDecoder) functionResponse(path string, raw json.RawMessage) (*ToolResult, *RouterError) {
	var m map[string]json.RawMessage
	if err := json.Unmarshal(raw, &m); err != nil || m == nil {
		return nil, d.bad(fmt.Sprintf("'%s.functionResponse' must be an object", path))
	}
	obj, rerr := gdecObject(m, map[string]bool{
		"id": true, "name": true, "response": true, "parts": true, "willContinue": true, "scheduling": true,
	}, path+".functionResponse")
	if rerr != nil {
		return nil, rerr
	}
	var name string
	if v, ok := obj["name"]; !ok || isNull(v) || json.Unmarshal(v, &name) != nil || name == "" {
		return nil, d.bad(fmt.Sprintf("'%s.functionResponse.name' must be a non-empty string", path))
	}
	if err := validateToolName(name); err != nil {
		return nil, d.bad(fmt.Sprintf("'%s.functionResponse.name' %s", path, err.Error()))
	}
	if v, ok := obj["parts"]; ok && !isNull(v) {
		var arr []json.RawMessage
		if err := json.Unmarshal(v, &arr); err != nil {
			return nil, d.bad(fmt.Sprintf("'%s.functionResponse.parts' must be an array", path))
		}
		if len(arr) > 0 {
			d.lose(path+".functionResponse.parts", "multimodal function results have no equivalent", false)
		}
	}
	if v, ok := obj["willContinue"]; ok && !isNull(v) {
		var b bool
		if err := json.Unmarshal(v, &b); err != nil {
			return nil, d.bad(fmt.Sprintf("'%s.functionResponse.willContinue' must be bool", path))
		}
		d.lose(path+".functionResponse.willContinue", "generator scheduling has no equivalent", false)
	}
	if v, ok := obj["scheduling"]; ok && !isNull(v) {
		var s string
		if err := json.Unmarshal(v, &s); err != nil {
			return nil, d.bad(fmt.Sprintf("'%s.functionResponse.scheduling' must be a string", path))
		}
		switch s {
		case "SCHEDULING_UNSPECIFIED", "SILENT", "WHEN_IDLE", "INTERRUPT":
		default:
			return nil, d.bad(fmt.Sprintf("'%s.functionResponse.scheduling' is not a scheduling mode", path))
		}
		d.lose(path+".functionResponse.scheduling", "generator scheduling has no equivalent", false)
	}
	content := "{}"
	if v, ok := obj["response"]; ok && !isNull(v) {
		compacted, rerr := gdecCompactObject(fmt.Sprintf("'%s.functionResponse.response'", path), v, d.lim)
		if rerr != nil {
			return nil, rerr
		}
		content = string(compacted)
	}
	// Correlate to the pending model call: an explicit id must match, a
	// missing id matches by name only when unambiguous.
	if v, ok := obj["id"]; ok && !isNull(v) {
		var original string
		if err := json.Unmarshal(v, &original); err != nil {
			return nil, d.bad(fmt.Sprintf("'%s.functionResponse.id' must be a string", path))
		}
		id := original
		if original != "" && validateToolName(original) != nil {
			id = d.gdecCompatID(original)
		}
		for i, p := range d.pending {
			if p.id == id {
				d.pending = append(d.pending[:i], d.pending[i+1:]...)
				return &ToolResult{CallID: p.id, Content: content}, nil
			}
		}
		return nil, d.bad(fmt.Sprintf("'%s.functionResponse.id' has no matching functionCall", path))
	}
	matches := []int{}
	for i, p := range d.pending {
		if p.name == name {
			matches = append(matches, i)
		}
	}
	if len(matches) == 0 {
		return nil, d.bad(fmt.Sprintf("'%s.functionResponse' has no matching functionCall named '%s' in the preceding model turn", path, name))
	}
	if len(matches) > 1 {
		return nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
			Msg: fmt.Sprintf("'%s.functionResponse' is ambiguous without an id: %d pending calls share a name", path, len(matches))}
	}
	p := d.pending[matches[0]]
	d.pending = append(d.pending[:matches[0]], d.pending[matches[0]+1:]...)
	return &ToolResult{CallID: p.id, Content: content}, nil
}

// gdecCompactObject validates that raw is a JSON object and returns its
// compact form without a float64 round-trip, so large integers and number
// literals survive exactly.
func gdecCompactObject(what string, raw json.RawMessage, lim Limits) (json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: what + " must be a JSON object"}
	if len(raw) > lim.MaxArgsChars {
		return nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: what + " exceeds the size bound"}
	}
	var v any
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(&v); err != nil {
		return nil, bad
	}
	if _, isObj := v.(map[string]any); !isObj {
		return nil, bad
	}
	var compact bytes.Buffer
	if err := json.Compact(&compact, raw); err != nil {
		return nil, bad
	}
	return json.RawMessage(compact.Bytes()), nil
}

func (d *gdecDecoder) generation(raw json.RawMessage, g *Generation) *RouterError {
	var m map[string]json.RawMessage
	if err := json.Unmarshal(raw, &m); err != nil || m == nil {
		return d.bad("'generationConfig' must be an object")
	}
	obj, rerr := gdecObject(m, map[string]bool{
		"stopSequences": true, "responseMimeType": true, "responseSchema": true,
		"responseJsonSchema": true, "responseModalities": true, "candidateCount": true,
		"maxOutputTokens": true, "temperature": true, "topP": true, "topK": true,
		"seed": true, "presencePenalty": true, "frequencyPenalty": true,
		"responseLogprobs": true, "logprobs": true, "enableEnhancedCivicAnswers": true,
		"speechConfig": true, "thinkingConfig": true, "mediaResolution": true,
		"imageConfig": true, "audioTimestamp": true,
	}, "generationConfig")
	if rerr != nil {
		return rerr
	}
	num := func(key string, min, max float64) (float64, bool, *RouterError) {
		v, ok := obj[key]
		if !ok || isNull(v) {
			return 0, false, nil
		}
		f, rerr := jsonFinite(v, fmt.Sprintf("'generationConfig.%s' must be a number", key))
		if rerr != nil {
			return 0, false, rerr
		}
		if f < min || f > max {
			return 0, false, d.bad(fmt.Sprintf("'generationConfig.%s' is outside the supported numeric range", key))
		}
		return f, true, nil
	}
	intKey := func(key string, low int64) (int64, bool, *RouterError) {
		v, ok := obj[key]
		if !ok || isNull(v) {
			return 0, false, nil
		}
		i, rerr := jsonInt(v, fmt.Sprintf("'generationConfig.%s' must be an integer", key))
		if rerr != nil || i < low {
			return 0, false, d.bad(fmt.Sprintf("'generationConfig.%s' must be an integer at least %d", key, low))
		}
		return i, true, nil
	}
	if f, ok, rerr := num("temperature", 0, 2); rerr != nil {
		return rerr
	} else if ok {
		v := f
		g.Temperature = &v
	}
	if f, ok, rerr := num("topP", 0, 1); rerr != nil {
		return rerr
	} else if ok {
		v := f
		g.TopP = &v
	}
	if i, ok, rerr := intKey("maxOutputTokens", 1); rerr != nil {
		return rerr
	} else if ok {
		v := int(i)
		g.MaxTokens = &v
	}
	if v, ok := obj["stopSequences"]; ok && !isNull(v) {
		var arr []json.RawMessage
		if err := json.Unmarshal(v, &arr); err != nil {
			return d.bad("'generationConfig.stopSequences' must be an array of strings")
		}
		for _, e := range arr {
			var s string
			if err := json.Unmarshal(e, &s); err != nil || s == "" {
				return d.bad("'generationConfig.stopSequences' must contain non-empty strings")
			}
			g.Stop = append(g.Stop, s)
		}
	}
	// Portable controls end here. Everything below is validated for shape
	// and then diagnosed as a loss (strict refuses, lossy drops) or
	// refused outright where no honest mapping exists.
	if i, ok, rerr := intKey("topK", 0); rerr != nil {
		return rerr
	} else if ok {
		_ = i
		d.loseDrop("generationConfig.topK", "no reviewed bridge mapping")
	}
	if _, ok, rerr := intKey("seed", -9223372036854775807-1); rerr != nil {
		return rerr
	} else if ok {
		d.loseDrop("generationConfig.seed", "the Go Chat encoder carries no seed control")
	}
	for _, k := range []string{"presencePenalty", "frequencyPenalty"} {
		if f, ok, rerr := num(k, -2, 2); rerr != nil {
			return rerr
		} else if ok {
			_ = f
			d.loseDrop("generationConfig."+k, "the Go Chat encoder carries no penalty control")
		}
	}
	if v, ok := obj["candidateCount"]; ok && !isNull(v) {
		i, rerr := jsonInt(v, "'generationConfig.candidateCount' must be an integer")
		if rerr != nil || i < 1 {
			return d.bad("'generationConfig.candidateCount' must be a positive integer")
		}
		if i != 1 {
			d.loseDrop("generationConfig.candidateCount", "multiple candidates have no equivalent; one is generated")
		}
	}
	if v, ok := obj["responseLogprobs"]; ok && !isNull(v) {
		var b bool
		if err := json.Unmarshal(v, &b); err != nil {
			return d.bad("'generationConfig.responseLogprobs' must be bool")
		}
		if b {
			d.loseDrop("generationConfig.responseLogprobs", "log probabilities are not translated")
		}
	}
	if v, ok := obj["logprobs"]; ok && !isNull(v) {
		i, rerr := jsonInt(v, "'generationConfig.logprobs' must be an integer")
		if rerr != nil || i < 0 || i > 20 {
			return d.bad("'generationConfig.logprobs' must be an integer between 0 and 20")
		}
		d.loseDrop("generationConfig.logprobs", "log probabilities are not translated")
	}
	if v, ok := obj["responseModalities"]; ok && !isNull(v) {
		var arr []json.RawMessage
		if err := json.Unmarshal(v, &arr); err != nil {
			return d.bad("'generationConfig.responseModalities' must be an array of strings")
		}
		for _, e := range arr {
			var s string
			if err := json.Unmarshal(e, &s); err != nil {
				return d.bad("'generationConfig.responseModalities' must be an array of strings")
			}
			if s != "TEXT" && s != "MODALITY_UNSPECIFIED" {
				d.loseDrop("generationConfig.responseModalities", "non-text output modalities are not produced by this destination")
				break
			}
		}
	}
	if rerr := d.responseFormat(obj); rerr != nil {
		return rerr
	}
	if v, ok := obj["thinkingConfig"]; ok && !isNull(v) {
		if rerr := d.thinking(v); rerr != nil {
			return rerr
		}
	}
	for _, k := range []string{"speechConfig", "imageConfig", "mediaResolution"} {
		if v, ok := obj[k]; ok && !isNull(v) {
			var o map[string]json.RawMessage
			if err := json.Unmarshal(v, &o); err != nil || o == nil {
				return d.bad(fmt.Sprintf("'generationConfig.%s' must be an object", k))
			}
			d.loseDrop("generationConfig."+k, "this control has no equivalent on the destination")
		}
	}
	if v, ok := obj["enableEnhancedCivicAnswers"]; ok && !isNull(v) {
		var b bool
		if err := json.Unmarshal(v, &b); err != nil {
			return d.bad("'generationConfig.enableEnhancedCivicAnswers' must be bool")
		}
		d.loseDrop("generationConfig.enableEnhancedCivicAnswers", "this control has no equivalent on the destination")
	}
	if v, ok := obj["audioTimestamp"]; ok && !isNull(v) {
		d.loseDrop("generationConfig.audioTimestamp", "this control has no equivalent on the destination")
	}
	return nil
}

func (d *gdecDecoder) responseFormat(obj map[string]json.RawMessage) *RouterError {
	mimeRaw, hasMime := obj["responseMimeType"]
	schemaRaw, hasSchema := obj["responseSchema"], false
	if v, ok := obj["responseSchema"]; ok && !isNull(v) {
		schemaRaw, hasSchema = v, true
	}
	jsonRaw, hasJSON := obj["responseJsonSchema"], false
	if v, ok := obj["responseJsonSchema"]; ok && !isNull(v) {
		jsonRaw, hasJSON = v, true
	}
	if !hasMime && !hasSchema && !hasJSON {
		return nil
	}
	mime := ""
	if hasMime && !isNull(mimeRaw) {
		if err := json.Unmarshal(mimeRaw, &mime); err != nil {
			return d.bad("'generationConfig.responseMimeType' must be a string")
		}
	}
	if hasSchema && hasJSON {
		return d.bad("'generationConfig' sets both responseSchema and responseJsonSchema")
	}
	if (hasSchema || hasJSON) && mime != "application/json" {
		if mime == "text/x.enum" {
			d.loseDrop("generationConfig.responseMimeType", "enum output has no equivalent")
			return nil
		}
		return d.bad("'generationConfig.responseSchema' requires responseMimeType 'application/json'")
	}
	if hasSchema {
		if _, rerr := gdecConvertSchema(schemaRaw, "generationConfig.responseSchema", 0, d.lim); rerr != nil {
			return rerr
		}
	}
	if hasJSON {
		if _, rerr := gdecCompactObject("'generationConfig.responseJsonSchema'", jsonRaw, d.lim); rerr != nil {
			return rerr
		}
	}
	if mime == "" || mime == "text/plain" {
		if !hasSchema && !hasJSON {
			return nil
		}
	}
	d.loseDrop("generationConfig.responseMimeType", "the Go Chat encoder carries no response format control")
	return nil
}

func (d *gdecDecoder) thinking(raw json.RawMessage) *RouterError {
	var m map[string]json.RawMessage
	if err := json.Unmarshal(raw, &m); err != nil || m == nil {
		return d.bad("'generationConfig.thinkingConfig' must be an object")
	}
	obj, rerr := gdecObject(m, map[string]bool{
		"includeThoughts": true, "thinkingBudget": true, "thinkingLevel": true,
	}, "generationConfig.thinkingConfig")
	if rerr != nil {
		return rerr
	}
	where := "generationConfig.thinkingConfig"
	if v, ok := obj["includeThoughts"]; ok && !isNull(v) {
		var b bool
		if err := json.Unmarshal(v, &b); err != nil {
			return d.bad(fmt.Sprintf("'%s.includeThoughts' must be bool", where))
		}
		if b {
			d.loseDrop(where+".includeThoughts", "thought summaries have no Chat representation")
		}
	}
	budgetRaw, hasBudget := obj["thinkingBudget"]
	levelRaw, hasLevel := obj["thinkingLevel"]
	hasBudget = hasBudget && !isNull(budgetRaw)
	hasLevel = hasLevel && !isNull(levelRaw)
	if hasBudget && hasLevel {
		return d.bad(fmt.Sprintf("'%s' sets both thinkingBudget and thinkingLevel", where))
	}
	if hasBudget {
		i, rerr := jsonInt(budgetRaw, "integer")
		if rerr != nil || i < -1 {
			return d.bad(fmt.Sprintf("'%s.thinkingBudget' must be an integer at least -1", where))
		}
		if i != -1 {
			d.loseDrop(where+".thinkingBudget", "reasoning budgets have no Chat representation")
		}
	}
	if hasLevel {
		var s string
		if err := json.Unmarshal(levelRaw, &s); err != nil {
			return d.bad(fmt.Sprintf("'%s.thinkingLevel' must be a string", where))
		}
		switch s {
		case "THINKING_LEVEL_UNSPECIFIED":
		case "MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH":
			d.loseDrop(where+".thinkingLevel", "reasoning levels have no Chat representation")
		default:
			return d.bad(fmt.Sprintf("'%s.thinkingLevel' is not a thinking level", where))
		}
	}
	return nil
}

// gdecSchemaKeys is the documented Gemini Schema (OpenAPI subset) member
// set. Unknown members are rejected, never normalized by guessing.
func gdecSchemaKeys() map[string]bool {
	return map[string]bool{
		"type": true, "format": true, "title": true, "description": true,
		"nullable": true, "enum": true, "maxItems": true, "minItems": true,
		"properties": true, "required": true, "minProperties": true,
		"maxProperties": true, "minLength": true, "maxLength": true,
		"pattern": true, "example": true, "anyOf": true,
		"propertyOrdering": true, "default": true, "items": true,
		"minimum": true, "maximum": true,
	}
}

var gdecSchemaInts = map[string]bool{
	"maxItems": true, "minItems": true, "minProperties": true,
	"maxProperties": true, "minLength": true, "maxLength": true,
}

// gdecConvertSchema validates one Gemini Schema value against the
// documented REST shape and returns its compact form. Type names are
// lowercased per the documented Type enum (STRING -> string, ...);
// nullable widens the type; integer-valued bounds accept numeric strings.
// Anything outside the documented shape is a 400, never a guessed schema.
func gdecConvertSchema(raw json.RawMessage, where string, depth int, lim Limits) (json.RawMessage, *RouterError) {
	bad := &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: fmt.Sprintf("'%s' must be a valid function schema", where)}
	if depth > 32 {
		return nil, bad
	}
	if len(raw) > lim.MaxArgsChars {
		return nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: fmt.Sprintf("'%s' exceeds the size bound", where)}
	}
	var node map[string]json.RawMessage
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(&node); err != nil || node == nil {
		return nil, bad
	}
	obj, rerr := gdecObject(node, gdecSchemaKeys(), where)
	if rerr != nil {
		return nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: rerr.Msg}
	}
	result := map[string]any{}
	for k, v := range obj {
		if isNull(v) {
			continue
		}
		switch k {
		case "propertyOrdering":
			continue
		case "type":
			var t string
			if err := json.Unmarshal(v, &t); err != nil {
				return nil, bad
			}
			switch t {
			case "STRING", "string":
				result["type"] = "string"
			case "NUMBER", "number":
				result["type"] = "number"
			case "INTEGER", "integer":
				result["type"] = "integer"
			case "BOOLEAN", "boolean":
				result["type"] = "boolean"
			case "ARRAY", "array":
				result["type"] = "array"
			case "OBJECT", "object":
				result["type"] = "object"
			case "NULL", "null":
				result["type"] = "null"
			case "TYPE_UNSPECIFIED":
				return nil, bad
			default:
				return nil, bad
			}
		case "properties":
			var props map[string]json.RawMessage
			if err := json.Unmarshal(v, &props); err != nil || props == nil {
				return nil, bad
			}
			out := map[string]any{}
			names := make([]string, 0, len(props))
			for n := range props {
				names = append(names, n)
			}
			sort.Strings(names)
			for _, n := range names {
				c, rerr := gdecConvertSchema(props[n], where+".properties."+n, depth+1, lim)
				if rerr != nil {
					return nil, rerr
				}
				out[n] = json.RawMessage(c)
			}
			result["properties"] = out
		case "items":
			c, rerr := gdecConvertSchema(v, where+".items", depth+1, lim)
			if rerr != nil {
				return nil, rerr
			}
			result["items"] = json.RawMessage(c)
		case "anyOf":
			var arr []json.RawMessage
			if err := json.Unmarshal(v, &arr); err != nil {
				return nil, bad
			}
			out := make([]any, 0, len(arr))
			for i, e := range arr {
				c, rerr := gdecConvertSchema(e, fmt.Sprintf("%s.anyOf[%d]", where, i), depth+1, lim)
				if rerr != nil {
					return nil, rerr
				}
				out = append(out, json.RawMessage(c))
			}
			result["anyOf"] = out
		default:
			if gdecSchemaInts[k] {
				var s string
				if err := json.Unmarshal(v, &s); err == nil {
					if s == "" {
						return nil, bad
					}
					for i := 0; i < len(s); i++ {
						if s[i] < '0' || s[i] > '9' {
							return nil, bad
						}
					}
					var n json.Number = json.Number(s)
					i, err := n.Int64()
					if err != nil {
						return nil, bad
					}
					result[k] = i
					continue
				}
				var f json.Number
				if err := json.Unmarshal(v, &f); err != nil {
					return nil, bad
				}
				i, err := f.Int64()
				if err != nil {
					return nil, bad
				}
				result[k] = i
				continue
			}
			if k == "nullable" {
				continue
			}
			var val any
			d2 := json.NewDecoder(bytes.NewReader(v))
			d2.UseNumber()
			if err := d2.Decode(&val); err != nil {
				return nil, bad
			}
			result[k] = val
		}
	}
	if v, ok := obj["nullable"]; ok && !isNull(v) {
		var b bool
		if err := json.Unmarshal(v, &b); err != nil {
			return nil, bad
		}
		if b {
			if t, ok := result["type"].(string); ok {
				result["type"] = []string{t, "null"}
			} else if arr, ok := result["anyOf"].([]any); ok {
				result["anyOf"] = append(arr, map[string]any{"type": "null"})
			}
		}
	}
	data, err := json.Marshal(result)
	if err != nil {
		return nil, bad
	}
	return json.RawMessage(data), nil
}

func (d *gdecDecoder) tools(raw json.RawMessage, g *Generation) *RouterError {
	var arr []map[string]json.RawMessage
	if err := json.Unmarshal(raw, &arr); err != nil {
		return d.bad("'tools' must be an array")
	}
	names := map[string]bool{}
	for ti, item := range arr {
		if item == nil {
			return d.bad("'tools' must contain objects")
		}
		obj, rerr := gdecObject(item, map[string]bool{
			"functionDeclarations": true, "googleSearchRetrieval": true,
			"codeExecution": true, "googleSearch": true, "computerUse": true,
			"urlContext": true, "fileSearch": true, "mcpServers": true,
			"googleMaps": true,
		}, fmt.Sprintf("tools[%d]", ti))
		if rerr != nil {
			return rerr
		}
		for k, v := range obj {
			if k == "functionDeclarations" || isNull(v) {
				continue
			}
			return &RouterError{Status: 400, Code: CodeInvalidGeneration,
				Msg: fmt.Sprintf("'tools[%d].%s' requires a same-protocol route", ti, k)}
		}
		rawDecls, ok := obj["functionDeclarations"]
		if !ok || isNull(rawDecls) {
			continue
		}
		var decls []map[string]json.RawMessage
		if err := json.Unmarshal(rawDecls, &decls); err != nil {
			return d.bad(fmt.Sprintf("'tools[%d].functionDeclarations' must be an array", ti))
		}
		for fi, decl := range decls {
			if decl == nil {
				return d.bad(fmt.Sprintf("'tools[%d].functionDeclarations' must contain objects", ti))
			}
			path := fmt.Sprintf("tools[%d].functionDeclarations[%d]", ti, fi)
			def, rerr := d.toolDef(path, decl)
			if rerr != nil {
				return rerr
			}
			if names[def.Name] {
				return d.bad(fmt.Sprintf("'%s' repeats function name '%s'", path, def.Name))
			}
			names[def.Name] = true
			g.Tools = append(g.Tools, *def)
		}
	}
	if len(g.Tools) > 0 {
		g.HasTools = true
	}
	return nil
}

func (d *gdecDecoder) toolDef(path string, decl map[string]json.RawMessage) (*ToolDef, *RouterError) {
	obj, rerr := gdecObject(decl, map[string]bool{
		"name": true, "description": true, "behavior": true,
		"parameters": true, "parametersJsonSchema": true,
		"response": true, "responseJsonSchema": true,
	}, path)
	if rerr != nil {
		return nil, rerr
	}
	var name string
	if v, ok := obj["name"]; !ok || isNull(v) || json.Unmarshal(v, &name) != nil || name == "" {
		return nil, d.bad(fmt.Sprintf("'%s.name' must be a non-empty string", path))
	}
	if err := validateToolName(name); err != nil {
		return nil, d.bad(fmt.Sprintf("'%s.name' %s", path, err.Error()))
	}
	var desc string
	if v, ok := obj["description"]; ok && !isNull(v) {
		if err := json.Unmarshal(v, &desc); err != nil {
			return nil, d.bad(fmt.Sprintf("'%s.description' must be a string", path))
		}
	}
	hasParams := false
	if v, ok := obj["parameters"]; ok && !isNull(v) {
		hasParams = true
	}
	hasJSON := false
	if v, ok := obj["parametersJsonSchema"]; ok && !isNull(v) {
		hasJSON = true
	}
	if hasParams && hasJSON {
		return nil, d.bad(fmt.Sprintf("'%s' sets both parameters and parametersJsonSchema", path))
	}
	schema := json.RawMessage(`{"type":"object"}`)
	if hasJSON {
		compacted, rerr := gdecCompactObject(fmt.Sprintf("'%s.parametersJsonSchema'", path), obj["parametersJsonSchema"], d.lim)
		if rerr != nil {
			return nil, rerr
		}
		schema = compacted
	} else if hasParams {
		converted, rerr := gdecConvertSchema(obj["parameters"], path+".parameters", 0, d.lim)
		if rerr != nil {
			return nil, rerr
		}
		schema = converted
	}
	if v, ok := obj["behavior"]; ok && !isNull(v) {
		var s string
		if err := json.Unmarshal(v, &s); err != nil {
			return nil, d.bad(fmt.Sprintf("'%s.behavior' must be a string", path))
		}
		d.lose(path+".behavior", "non-blocking function behavior has no equivalent", false)
	}
	for _, k := range []string{"response", "responseJsonSchema"} {
		if v, ok := obj[k]; ok && !isNull(v) {
			var o map[string]json.RawMessage
			if err := json.Unmarshal(v, &o); err != nil || o == nil {
				return nil, d.bad(fmt.Sprintf("'%s.%s' must be an object", path, k))
			}
			d.lose(path+"."+k, "function response schemas have no equivalent", false)
		}
	}
	return &ToolDef{Name: name, Description: desc, Schema: schema}, nil
}

func (d *gdecDecoder) toolConfig(raw json.RawMessage, g *Generation) *RouterError {
	var m map[string]json.RawMessage
	if err := json.Unmarshal(raw, &m); err != nil || m == nil {
		return d.bad("'toolConfig' must be an object")
	}
	obj, rerr := gdecObject(m, map[string]bool{
		"functionCallingConfig": true, "retrievalConfig": true,
	}, "toolConfig")
	if rerr != nil {
		return rerr
	}
	if v, ok := obj["retrievalConfig"]; ok && !isNull(v) {
		var o map[string]json.RawMessage
		if err := json.Unmarshal(v, &o); err != nil || o == nil {
			return d.bad("'toolConfig.retrievalConfig' must be an object")
		}
		d.loseDrop("toolConfig.retrievalConfig", "retrieval settings apply to Gemini grounding only")
	}
	rawCalling, ok := obj["functionCallingConfig"]
	if !ok || isNull(rawCalling) {
		return nil
	}
	var cm map[string]json.RawMessage
	if err := json.Unmarshal(rawCalling, &cm); err != nil || cm == nil {
		return d.bad("'toolConfig.functionCallingConfig' must be an object")
	}
	calling, rerr := gdecObject(cm, map[string]bool{
		"mode": true, "allowedFunctionNames": true,
	}, "toolConfig.functionCallingConfig")
	if rerr != nil {
		return rerr
	}
	where := "toolConfig.functionCallingConfig"
	mode := ""
	if v, ok := calling["mode"]; ok && !isNull(v) {
		if err := json.Unmarshal(v, &mode); err != nil {
			return d.bad(fmt.Sprintf("'%s.mode' must be a string", where))
		}
	}
	switch mode {
	case "", "MODE_UNSPECIFIED", "AUTO", "ANY", "NONE", "VALIDATED":
	default:
		return d.bad(fmt.Sprintf("'%s.mode' is not a function calling mode", where))
	}
	var allowed []string
	if v, ok := calling["allowedFunctionNames"]; ok && !isNull(v) {
		var arr []json.RawMessage
		if err := json.Unmarshal(v, &arr); err != nil {
			return d.bad(fmt.Sprintf("'%s.allowedFunctionNames' must be an array of strings", where))
		}
		for _, e := range arr {
			var s string
			if err := json.Unmarshal(e, &s); err != nil {
				return d.bad(fmt.Sprintf("'%s.allowedFunctionNames' must contain strings", where))
			}
			allowed = append(allowed, s)
		}
		declared := map[string]bool{}
		for _, t := range g.Tools {
			declared[t.Name] = true
		}
		for _, n := range allowed {
			if !declared[n] && len(g.Tools) > 0 {
				return d.bad(fmt.Sprintf("'%s.allowedFunctionNames' names a function that is not declared", where))
			}
		}
	}
	var choice *ToolChoice
	switch mode {
	case "AUTO":
		choice = &ToolChoice{Mode: "auto"}
	case "ANY":
		choice = &ToolChoice{Mode: "any"}
	case "NONE":
		choice = &ToolChoice{Mode: "none"}
	case "VALIDATED":
		choice = &ToolChoice{Mode: "auto"}
		d.lose(where+".mode", "schema-validated calling has no equivalent; automatic calling is used", true)
	}
	if len(allowed) > 0 {
		if len(allowed) == 1 && mode == "ANY" {
			choice = &ToolChoice{Mode: "specific", Name: allowed[0]}
		} else if mode != "NONE" {
			keep := map[string]bool{}
			for _, n := range allowed {
				keep[n] = true
			}
			kept := g.Tools[:0]
			for _, t := range g.Tools {
				if keep[t.Name] {
					kept = append(kept, t)
				}
			}
			g.Tools = kept
			if len(g.Tools) == 0 {
				g.HasTools = false
			}
			d.lose(where+".allowedFunctionNames", "the destination has no allowed-tools control; the tool list was narrowed instead", true)
		}
	}
	g.Choice = choice
	return nil
}
