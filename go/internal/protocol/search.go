// Opt-in search substitution for Responses -> Chat (complete JSON only).
//
// This vertical never derives a query from the prompt and never searches
// ahead of generation: the model emits the validated synthetic function
// first; the substitution is explicitly approximated and opt-in per
// canonical route with a lossy provider. At most one backend call and one
// continuation run under the same pinned provider/model/session/context/
// slot, with no replay across retry and no stateful/stream/mixed or
// unsupported filters.
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"unicode/utf8"
)

// SearchSyntheticName is the reserved synthetic function identity carried
// on the Chat generation request. The admitted slice carries no other
// tools or history calls, so it cannot collide with a client definition.
const SearchSyntheticName = "router_web_search"

// SearchToolType is the single admitted Responses tool type.
const SearchToolType = "web_search_preview"

// SearchQueryDescription guides the first model round to emit a query.
const SearchQueryDescription = "Search the web for fresh information. Call this function with a single query string."

// SearchCitationDescription guides the continuation round to cite labels.
const SearchCitationDescription = "Web results are provided as tool data. You may cite sources with labels like [S1] in your answer."

// SearchBackendRef is the typed selected backend: bounded count plus the
// validated endpoint/headers channel. Headers are independent of model
// and client credentials.
type SearchBackendRef struct {
	Endpoint string
	Headers  map[string]string
	Count    int
}

// SearchPlan is the semantic plan for one search substitution.
type SearchPlan struct {
	Backend        SearchBackendRef
	FuncName       string
	IncludeSources bool
}

// SearchSyntheticSchema is the single required query member with no
// additional properties.
func SearchSyntheticSchema() json.RawMessage {
	return json.RawMessage(`{"type":"object","properties":{"query":{"type":"string"}},"required":["query"],"additionalProperties":false}`)
}

// SearchSyntheticTool builds the first-round synthetic function definition.
func SearchSyntheticTool() ToolDef {
	return ToolDef{
		Kind:        ToolKindFunction,
		Name:        SearchSyntheticName,
		Description: SearchQueryDescription,
		Schema:      SearchSyntheticSchema(),
	}
}

// SearchContinuationTool builds the continuation-round definition carrying
// the trusted citation instruction. Choice is none downstream so no
// further calls can be forced.
func SearchContinuationTool() ToolDef {
	return ToolDef{
		Kind:        ToolKindFunction,
		Name:        SearchSyntheticName,
		Description: SearchCitationDescription,
		Schema:      SearchSyntheticSchema(),
	}
}

// ContainsWebSearchPreview sniffs the request boundary for the single
// admitted search tool type. It performs no validation.
func ContainsWebSearchPreview(raw []byte) bool {
	var top map[string]json.RawMessage
	if err := json.Unmarshal(raw, &top); err != nil || top == nil {
		return false
	}
	rawTools, ok := top["tools"]
	if !ok || isNull(rawTools) {
		return false
	}
	var arr []map[string]json.RawMessage
	if err := json.Unmarshal(rawTools, &arr); err != nil {
		return false
	}
	for _, item := range arr {
		if item == nil {
			continue
		}
		var typ string
		_ = json.Unmarshal(item["type"], &typ)
		if typ == SearchToolType {
			return true
		}
	}
	return false
}

// DecodeSearchAdmission validates the closed search slice and builds the
// semantic plan plus the first-round Generation. Source JSON is parsed
// only here at the request boundary. Unsuitable shapes are 400s before
// any upstream I/O; the service substitution always contributes one
// approximated loss at tools[0].
func DecodeSearchAdmission(raw []byte, backend SearchBackendRef, lim Limits) (*SearchPlan, *Generation, []Loss, *RouterError) {
	var top map[string]json.RawMessage
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(&top); err != nil {
		return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'body' must be a JSON object"}
	}
	if top == nil {
		return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'body' must be a JSON object"}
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
		return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "A model ID is required"}
	}
	var model string
	if err := json.Unmarshal(rawModel, &model); err != nil || strings.TrimSpace(model) == "" {
		return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "A model ID is required"}
	}
	g.Model = model

	if rawStream, ok := top["stream"]; ok && !isNull(rawStream) {
		var b bool
		if err := json.Unmarshal(rawStream, &b); err != nil {
			return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'stream' must be bool"}
		}
		if b {
			return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'stream' requires a same-protocol route for search"}
		}
		g.Stream = false
	}

	// Stateful references are refused before any loss accounting.
	if rawPrev, ok := top["previous_response_id"]; ok && !isNull(rawPrev) {
		if rawConv, ok := top["conversation"]; ok && !isNull(rawConv) {
			return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'previous_response_id' cannot be combined with 'conversation'"}
		}
	}
	for key := range top {
		switch key {
		case "model", "input", "instructions", "temperature", "top_p",
			"max_output_tokens", "stream", "stream_options",
			"tools", "tool_choice", "parallel_tool_calls":
		case "previous_response_id", "conversation", "prompt", "background":
			if rerr := refuseResponsesStateful(key, top[key]); rerr != nil {
				return nil, nil, nil, rerr
			}
		case "metadata":
			if !isNull(top[key]) {
				return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
					Msg: "OpenAI metadata requires a same-protocol route"}
			}
		case "reasoning":
			if isNull(top[key]) {
				continue
			}
			if _, isObj := responsesNullableObject(top[key]); !isObj {
				return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: "'reasoning' must be an object or null"}
			}
			if rerr := decodeResponsesReasoningForChat(top[key], &g.Reasoning); rerr != nil {
				return nil, nil, nil, rerr
			}
		default:
			// include is exact when it carries only the sources value;
			// every other include value is refused. All other known
			// fields validate for shape and become diagnosed losses.
			if key == "include" {
				continue
			}
			if knownResponsesField(key) {
				if isNull(top[key]) {
					continue
				}
				if rerr := validateResponsesLossField(key, top[key], loseDrop); rerr != nil {
					return nil, nil, nil, rerr
				}
				continue
			}
			return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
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
	if g.Temperature, rerr = num("temperature", 0, 2); rerr != nil {
		return nil, nil, nil, rerr
	}
	if g.TopP, rerr = num("top_p", 0, 1); rerr != nil {
		return nil, nil, nil, rerr
	}
	if rawMax, ok := top["max_output_tokens"]; ok && !isNull(rawMax) {
		i, rerr := jsonInt(rawMax, "'max_output_tokens' must be a positive integer")
		if rerr != nil || i <= 0 {
			return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'max_output_tokens' must be a positive integer"}
		}
		mt := int(i)
		g.MaxTokens = &mt
	}
	if rawSO, ok := top["stream_options"]; ok && !isNull(rawSO) {
		var so map[string]json.RawMessage
		if err := json.Unmarshal(rawSO, &so); err != nil || so == nil {
			return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'stream_options' must be an object"}
		}
		for k, v := range so {
			if k != "include_obfuscation" {
				return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
					Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", "stream_options."+k)}
			}
			if isNull(v) {
				return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: "'stream_options.include_obfuscation' must be bool"}
			}
			var b bool
			if err := json.Unmarshal(v, &b); err != nil {
				return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: "'stream_options.include_obfuscation' must be bool"}
			}
			loseDrop("stream_options."+k, "no reviewed bridge mapping")
		}
	}
	if rawInstr, ok := top["instructions"]; ok && !isNull(rawInstr) {
		var single string
		if err := json.Unmarshal(rawInstr, &single); err != nil {
			return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'instructions' must be a string"}
		}
		if single != "" {
			g.Messages = append(g.Messages, Message{Role: RoleSystem, Texts: []TextContent{{Text: single}}})
		}
	}

	// include: only web_search_call.action.sources is admitted, exactly.
	includeSources := false
	if rawInc, ok := top["include"]; ok && !isNull(rawInc) {
		var arr []json.RawMessage
		if err := json.Unmarshal(rawInc, &arr); err != nil {
			return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'include' must be an array of strings"}
		}
		for _, e := range arr {
			var s string
			if err := json.Unmarshal(e, &s); err != nil {
				return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: "'include' must be an array of strings"}
			}
			if s != "web_search_call.action.sources" {
				return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", "include value "+s)}
			}
			includeSources = true
		}
	}

	// tools: exactly one web_search_preview definition, no members.
	rawTools, ok := top["tools"]
	if !ok || isNull(rawTools) {
		return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'tools' must contain the web search tool for search routes"}
	}
	var toolArr []map[string]json.RawMessage
	if err := json.Unmarshal(rawTools, &toolArr); err != nil || len(toolArr) != 1 {
		return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'tools' must contain exactly one web search tool"}
	}
	sole := toolArr[0]
	if sole == nil {
		return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'tools' must contain objects"}
	}
	if len(sole) != 1 {
		return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
			Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", "tools[0].options")}
	}
	var typ string
	if rawT, ok := sole["type"]; !ok || isNull(rawT) || json.Unmarshal(rawT, &typ) != nil || typ != SearchToolType {
		return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
			Msg: fmt.Sprintf("Tool type %q has no Chat bridge mapping; ordinary function tools only", typ)}
	}

	// tool_choice: absent/null or "auto" only.
	if rawTC, ok := top["tool_choice"]; ok && !isNull(rawTC) {
		var s string
		if err := json.Unmarshal(rawTC, &s); err != nil || s != "auto" {
			return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'tool_choice' must be absent or \"auto\" for search"}
		}
		g.Choice = &ToolChoice{Mode: "auto"}
	} else {
		g.Choice = &ToolChoice{Mode: "auto"}
	}

	if rawPTC, ok := top["parallel_tool_calls"]; ok && !isNull(rawPTC) {
		var b bool
		if err := json.Unmarshal(rawPTC, &b); err != nil {
			return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'parallel_tool_calls' must be bool"}
		}
		g.ParallelToolCalls = &b
	}

	// input: text-only stateless history without tool calls.
	if rawInput, ok := top["input"]; ok && !isNull(rawInput) {
		var single string
		if err := json.Unmarshal(rawInput, &single); err == nil {
			if single != "" {
				g.Messages = append(g.Messages, Message{Role: RoleUser, Texts: []TextContent{{Text: single}}})
			}
		} else {
			var items []json.RawMessage
			if err := json.Unmarshal(rawInput, &items); err != nil {
				return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: "'input' must be a string or an array of input items"}
			}
			for i, item := range items {
				if len(bytes.TrimSpace(item)) == 0 || isNull(item) {
					return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
						Msg: fmt.Sprintf("'input[%d]' must be an input item object", i)}
				}
				// Only plain messages are admitted: no function calls,
				// outputs, customs, or previous search items.
				var probe struct {
					Type string `json:"type"`
				}
				_ = json.Unmarshal(item, &probe)
				if probe.Type != "" && probe.Type != "message" {
					return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
						Msg: fmt.Sprintf("'input[%d]' block type %q requires a same-protocol route", i, probe.Type)}
				}
				m, rerr := decodeResponsesMessageItem(fmt.Sprintf("input[%d]", i), mustObject(item), lose, lim)
				if rerr != nil {
					return nil, nil, nil, rerr
				}
				g.Messages = append(g.Messages, *m)
			}
		}
	}
	if len(g.Messages) == 0 {
		return nil, nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'input' must contain at least one translatable message"}
	}

	// Service substitution always approximates at tools[0].
	lose("tools[0]", "web search preview is approximated as a synthetic function", true)

	g.Tools = []ToolDef{SearchSyntheticTool()}
	g.HasTools = true
	// Choice already auto.

	plan := &SearchPlan{Backend: backend, FuncName: SearchSyntheticName, IncludeSources: includeSources}
	return plan, g, boundResponsesLosses(losses), nil
}

func mustObject(raw json.RawMessage) map[string]json.RawMessage {
	var obj map[string]json.RawMessage
	_ = json.Unmarshal(raw, &obj)
	if obj == nil {
		obj = map[string]json.RawMessage{}
	}
	return obj
}

// ExtractSearchQuery validates the first Chat round: exactly one function
// call with the planned name, a valid opaque call ID, and a closed JSON
// object with one nonblank UTF-8 query of at most 500 runes. It refuses
// duplicate keys, unexpected calls, malformed wrappers, mixed answer/tool
// output and incompatible finish reasons before search I/O.
func ExtractSearchQuery(resp Response, funcName string, lim Limits) (query string, callID string, rerr *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	if resp.MalformedTools > 0 {
		return "", "", bad
	}
	if resp.Finish.Kind != FinishToolCalls {
		return "", "", bad
	}
	var calls []ToolCallItem
	var texts, refusals int
	for _, it := range resp.Items {
		switch v := it.(type) {
		case TextItem:
			_ = v
			texts++
		case RefusalItem:
			refusals++
		case ToolCallItem:
			calls = append(calls, v)
		case CustomCallItem:
			return "", "", bad
		default:
			return "", "", bad
		}
	}
	if texts > 0 || refusals > 0 {
		return "", "", bad
	}
	if len(calls) != 1 {
		return "", "", bad
	}
	call := calls[0]
	if call.Name != funcName {
		return "", "", bad
	}
	if err := validateCallID(string(call.CallID), lim); err != nil {
		return "", "", bad
	}
	q, rerr := decodeSearchArgs(call.Arguments)
	if rerr != nil {
		return "", "", rerr
	}
	return q, string(call.CallID), nil
}

// decodeSearchArgs enforces the closed single-query object: exactly one
// "query" member, no duplicates, no additional properties, nonblank UTF-8
// of at most 500 runes.
func decodeSearchArgs(args json.RawMessage) (string, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
	trimmed := bytes.TrimSpace(args)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return "", bad
	}
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	tok, err := dec.Token()
	if err != nil {
		return "", bad
	}
	if d, ok := tok.(json.Delim); !ok || d != '{' {
		return "", bad
	}
	seen := map[string]bool{}
	var query *string
	for dec.More() {
		ktok, err := dec.Token()
		if err != nil {
			return "", bad
		}
		ks, ok := ktok.(string)
		if !ok {
			return "", bad
		}
		if seen[ks] {
			return "", bad
		}
		seen[ks] = true
		var v json.RawMessage
		if err := dec.Decode(&v); err != nil {
			return "", bad
		}
		if ks != "query" {
			return "", bad
		}
		var s string
		if err := json.Unmarshal(v, &s); err != nil {
			return "", bad
		}
		if !utf8.ValidString(s) {
			return "", bad
		}
		if strings.TrimSpace(s) == "" {
			return "", bad
		}
		if utf8.RuneCountInString(s) > 500 {
			return "", bad
		}
		c := s
		query = &c
	}
	tok, err = dec.Token()
	if err != nil {
		return "", bad
	}
	if d, ok := tok.(json.Delim); !ok || d != '}' {
		return "", bad
	}
	var trailing any
	if err := dec.Decode(&trailing); err == nil {
		return "", bad
	} else if err.Error() != "EOF" {
		return "", bad
	}
	if query == nil || len(seen) != 1 {
		return "", bad
	}
	return *query, nil
}

// SearchResultView is the bounded adapter view transferred to the model.
type SearchResultView struct {
	Label   string
	Title   string
	URL     string
	Snippet string
}

// BuildSearchToolContent serializes accepted results as bounded structured
// tool data with S-labels the model may cite. It never fails open: when
// the payload would exceed the bound, trailing results are dropped until
// it fits; an empty result set is exact.
func BuildSearchToolContent(results []SearchResultView, lim Limits) string {
	bound := lim.MaxArgsChars
	if bound <= 0 {
		bound = DefaultLimits().MaxArgsChars
	}
	kept := results
	for {
		payload := map[string]any{
			"results": searchToolResults(kept),
		}
		data, err := json.Marshal(payload)
		if err != nil {
			return `{"results":[]}`
		}
		if len(data) <= bound || len(kept) == 0 {
			return string(data)
		}
		kept = kept[:len(kept)-1]
	}
}

func searchToolResults(results []SearchResultView) []any {
	out := make([]any, 0, len(results))
	for _, r := range results {
		out = append(out, map[string]any{
			"label": r.Label, "title": r.Title, "url": r.URL, "snippet": r.Snippet,
		})
	}
	return out
}

// AddSearchUsage aggregates authoritative usage from each actual model
// round with checked arithmetic. Search itself contributes no model
// tokens. Overflow or contradictory accounting fails closed.
func AddSearchUsage(a, b ResponseUsage) (ResponseUsage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned invalid usage accounting"}
	add := func(x, y int) (int, bool) {
		s := x + y
		if s < x || s < y {
			return 0, false
		}
		return s, true
	}
	if a.Prompt == nil || a.Completion == nil || a.Total == nil ||
		b.Prompt == nil || b.Completion == nil || b.Total == nil {
		return ResponseUsage{}, bad
	}
	prompt, ok := add(*a.Prompt, *b.Prompt)
	if !ok {
		return ResponseUsage{}, bad
	}
	completion, ok := add(*a.Completion, *b.Completion)
	if !ok {
		return ResponseUsage{}, bad
	}
	total, ok := add(*a.Total, *b.Total)
	if !ok {
		return ResponseUsage{}, bad
	}
	if prompt+completion != total {
		// Each round proved total == prompt+completion; the sum must
		// preserve it. Overflow-checked addition above guarantees the
		// comparison is exact.
		sum, ok := add(prompt, completion)
		if !ok || sum != total {
			return ResponseUsage{}, bad
		}
	}
	out, rerr := NewTerminalUsage(DialectChat, prompt, completion, total)
	if rerr != nil {
		return ResponseUsage{}, rerr
	}
	// Optional detail counters sum with subset enforcement.
	sumOpt := func(x, y *int) (*int, *RouterError) {
		if x == nil && y == nil {
			return nil, nil
		}
		xv, yv := 0, 0
		if x != nil {
			xv = *x
		}
		if y != nil {
			yv = *y
		}
		s, ok := add(xv, yv)
		if !ok {
			return nil, bad
		}
		return &s, nil
	}
	cached, rerr := sumOpt(a.CacheRead, b.CacheRead)
	if rerr != nil {
		return ResponseUsage{}, rerr
	}
	creation, rerr := sumOpt(a.CacheCreation, b.CacheCreation)
	if rerr != nil {
		return ResponseUsage{}, rerr
	}
	reasoning, rerr := sumOpt(a.Reasoning, b.Reasoning)
	if rerr != nil {
		return ResponseUsage{}, rerr
	}
	text, rerr := sumOpt(a.TextTokens, b.TextTokens)
	if rerr != nil {
		return ResponseUsage{}, rerr
	}
	// Thoughts/tool-use must stay absent: Chat rounds never populate them.
	if a.Thoughts != nil || b.Thoughts != nil || a.ToolUsePrompt != nil || b.ToolUsePrompt != nil {
		return ResponseUsage{}, bad
	}
	out.CacheRead, out.CacheCreation, out.Reasoning, out.TextTokens = cached, creation, reasoning, text
	if rerr := out.ValidateAuthoritative(); rerr != nil {
		return ResponseUsage{}, rerr
	}
	return out, nil
}

// SubtractBudget subtracts authoritative first-round output usage from the
// request output budget. Exhausted or unrepresentable accounting fails.
func SubtractBudget(budget, used int) (int, *RouterError) {
	if budget <= 0 || used < 0 {
		return 0, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned invalid usage accounting"}
	}
	if used >= budget {
		return 0, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: "'max_output_tokens' budget is exhausted by the first model round"}
	}
	return budget - used, nil
}

// BuildSearchAnnotations emits inline annotations only for visible
// markers that identify an actual result transferred to the model. Indices
// are rune offsets in the actual emitted text; URL/title come from the
// result record. Unknown markers and model-written URLs never acquire
// provenance.
func BuildSearchAnnotations(text string, results []SearchResultView) []map[string]any {
	if len(results) == 0 || text == "" {
		return nil
	}
	runes := []rune(text)
	// Map byte offsets of markers to rune indices via rune slice search.
	// Markers are ASCII, so a simple string scan plus rune conversion is exact.
	type span struct{ start, end, idx int }
	var spans []span
	for i := 0; i < len(results); i++ {
		label := results[i].Label // "[S1]" form
		searchFrom := 0
		for {
			pos := strings.Index(text[searchFrom:], label)
			if pos < 0 {
				break
			}
			absByte := searchFrom + pos
			startRune := utf8.RuneCountInString(text[:absByte])
			endRune := startRune + len([]rune(label))
			// Bounds sanity: end must fit in rune length.
			if endRune <= len(runes) {
				spans = append(spans, span{start: startRune, end: endRune, idx: i})
			}
			searchFrom = absByte + len(label)
			if searchFrom >= len(text) {
				break
			}
		}
	}
	if len(spans) == 0 {
		return nil
	}
	sort.Slice(spans, func(i, j int) bool {
		if spans[i].start == spans[j].start {
			return spans[i].end < spans[j].end
		}
		return spans[i].start < spans[j].start
	})
	out := make([]map[string]any, 0, len(spans))
	for _, sp := range spans {
		r := results[sp.idx]
		out = append(out, map[string]any{
			"type": "url_citation", "start_index": sp.start, "end_index": sp.end,
			"url": r.URL, "title": r.Title,
		})
	}
	return out
}

// RenderWebSearchCall prepends one completed web_search_call with a
// router-issued item ID, action search, the actual query, and actual
// result URLs only when the source include requested them.
func RenderWebSearchCall(query string, results []SearchResultView, includeSources bool) map[string]any {
	action := map[string]any{"type": "search", "query": query}
	if includeSources {
		srcs := make([]any, 0, len(results))
		for _, r := range results {
			srcs = append(srcs, map[string]any{"url": r.URL})
		}
		action["sources"] = srcs
	}
	return map[string]any{
		"type": "web_search_call", "id": newResponsesID("ws"),
		"status": "completed", "action": action,
	}
}
