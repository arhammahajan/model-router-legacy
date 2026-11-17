// Responses namespace ToolPlan: first M5 runtime unit (ordinary functions only).
//
// Typed caller/interface sketch (implemented below, no stubs):
//   - ToolIdentity  : source identity {Namespace, Name}; empty Namespace = plain.
//   - ToolBinding   : Source identity + flat Alias + static Origin path.
//   - ToolPlan      : immutable request-scoped plan (bindings built once from
//     validated source names + complete history; lookup maps derived
//     internally, never mutated after Build).
//   - Builder       : validates plain/namespace shapes, reserves collisions,
//     mints ns_<sha56> aliases, records origins tools[i] vs tools[i].tools[j].
//   - RestoreResponse: one semantic restoring step after source-neutral decode.
//   - WrapDecoder   : single typed stream stage rewriting BlockOpen identities.
//
// Scope: Responses ingress FUNCTION namespaces only. Plain function names,
// duplicate children across namespaces, unknown names, and schema/version
// failures are strict 400s before loss. Custom/freeform, hosted/vendor,
// versioned client tools, and execution are out of scope for this unit and
// remain refused by the existing validators. Native Responses (same-proto)
// stays raw: a nil/empty plan restores nothing.
package protocol

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
)

// ToolIdentity is a source tool identity. Namespace == "" means a plain
// top-level function; otherwise the function lives in that namespace group.
type ToolIdentity struct {
	Namespace string
	Name      string
}

// ToolBinding maps one source identity onto its flattened upstream alias.
// Origin is the static source path (tools[i] or tools[i].tools[j]);
// provenance always comes from this binding, never from parsing an alias.
type ToolBinding struct {
	Source ToolIdentity
	Alias  string
	Origin string
}

// ToolPlan is an immutable request-scoped namespace plan. Bindings are fixed
// at Build time; byAlias/bySource are derived indexes, never mutated after.
type ToolPlan struct {
	Ingress  Dialect
	Target   Dialect
	bindings []ToolBinding
	byAlias  map[string]ToolIdentity
	origins  map[string]string
}

// Bindings returns the plan bindings in build order. The returned slice is a
// copy; mutating it does not affect the plan.
func (p *ToolPlan) Bindings() []ToolBinding {
	if p == nil {
		return nil
	}
	return append([]ToolBinding(nil), p.bindings...)
}

// Empty reports whether the plan carries no namespace bindings (nil plan
// counts as empty and restores nothing).
func (p *ToolPlan) Empty() bool {
	return p == nil || len(p.bindings) == 0
}

// AliasFor returns the flattened alias for a source identity, if bound.
func (p *ToolPlan) AliasFor(namespace, name string) (string, bool) {
	if p == nil {
		return "", false
	}
	for _, b := range p.bindings {
		if b.Source.Namespace == namespace && b.Source.Name == name {
			return b.Alias, true
		}
	}
	return "", false
}

// SourceFor returns the source identity for a flattened alias.
// Provenance comes from this binding table, never from prefix parsing:
// a plain tool literally named ns_<sha56> never claims ownership.
func (p *ToolPlan) SourceFor(alias string) (ToolIdentity, bool) {
	if p == nil {
		return ToolIdentity{}, false
	}
	id, ok := p.byAlias[alias]
	return id, ok
}

// OriginFor returns the static source path for a flattened tool path.
func (p *ToolPlan) OriginFor(flatPath string) (string, bool) {
	if p == nil {
		return "", false
	}
	o, ok := p.origins[flatPath]
	return o, ok
}

// NamespaceAlias mints the collision-safe flattened identity for a
// (namespace, name) pair: ns_<sha256(namespace + "\0" + name)[:56]>.
// It mirrors model_router.tool_namespaces.flatten_namespaces exactly.
func NamespaceAlias(namespace, name string) string {
	sum := sha256.Sum256([]byte(namespace + "\x00" + name))
	return "ns_" + hex.EncodeToString(sum[:])[:56]
}

// ToolPlanBuilder validates source names once and builds one immutable plan.
// Reserved holds plain top-level names plus non-namespaced history names so
// an alias can never collide with a real function.
type ToolPlanBuilder struct {
	ingress  Dialect
	target   Dialect
	reserved map[string]bool
	seen     map[string]ToolIdentity
	bindings []ToolBinding
	origins  map[string]string
}

// NewToolPlanBuilder starts a builder for one Responses request.
func NewToolPlanBuilder(ingress, target Dialect, reserved []string) *ToolPlanBuilder {
	r := map[string]bool{}
	for _, n := range reserved {
		r[n] = true
	}
	return &ToolPlanBuilder{ingress: ingress, target: target, reserved: r, seen: map[string]ToolIdentity{}}
}

// AddNamespaced validates one (namespace, name) child and records its
// binding. Empty namespace/name, alias collisions with reserved names or
// with a different identity, are strict 400s before any loss. Repeating
// the identical (namespace, name) reuses the alias; the duplicate
// flattened name is then reported by the tool validator as a conflicting
// tool definition.
func (b *ToolPlanBuilder) AddNamespaced(namespace, name, flatPath, origin string) (string, *RouterError) {
	if namespace == "" || name == "" {
		return "", &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "Tool namespaces and function names must be nonempty strings"}
	}
	alias := NamespaceAlias(namespace, name)
	if prev, ok := b.seen[alias]; ok {
		if prev != (ToolIdentity{Namespace: namespace, Name: name}) {
			return "", &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "Tool namespace alias collides with another function"}
		}
		if b.origins == nil {
			b.origins = map[string]string{}
		}
		b.origins[flatPath] = origin
		return alias, nil
	}
	if b.reserved[alias] {
		return "", &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "Tool namespace alias collides with another function"}
	}
	b.seen[alias] = ToolIdentity{Namespace: namespace, Name: name}
	b.reserved[alias] = true
	b.bindings = append(b.bindings, ToolBinding{
		Source: ToolIdentity{Namespace: namespace, Name: name},
		Alias:  alias,
		Origin: origin,
	})
	if b.origins == nil {
		b.origins = map[string]string{}
	}
	b.origins[flatPath] = origin
	return alias, nil
}

// SetOrigin records the static source path for a flattened tool path.
func (b *ToolPlanBuilder) SetOrigin(flatPath, origin string) {
	if b.origins == nil {
		b.origins = map[string]string{}
	}
	b.origins[flatPath] = origin
}

// Build seals one immutable plan. Bindings are copied; later caller
// mutation cannot affect the plan.
func (b *ToolPlanBuilder) Build() *ToolPlan {
	bindings := append([]ToolBinding(nil), b.bindings...)
	byAlias := map[string]ToolIdentity{}
	for _, bd := range bindings {
		byAlias[bd.Alias] = bd.Source
	}
	origins := map[string]string{}
	for k, v := range b.origins {
		origins[k] = v
	}
	return &ToolPlan{Ingress: b.ingress, Target: b.target, bindings: bindings, byAlias: byAlias, origins: origins}
}

// RestoreResponse maps flattened upstream tool identities back onto source
// identities using only the binding table. Unknown aliases pass through
// untouched (plain or model-hallucinated names); call IDs stay opaque and
// arguments stay exact. A nil/empty plan returns the response unchanged.
func (p *ToolPlan) RestoreResponse(resp Response) (Response, *RouterError) {
	if p.Empty() {
		return resp, nil
	}
	out := resp
	items := make([]ResponseItem, 0, len(resp.Items))
	for _, it := range resp.Items {
		call, ok := it.(ToolCallItem)
		if !ok {
			items = append(items, it)
			continue
		}
		src, bound := p.byAlias[call.Name]
		if !bound {
			items = append(items, call)
			continue
		}
		if src.Namespace == "" {
			items = append(items, call)
			continue
		}
		restored, rerr := NewToolCallItemWithNamespace(call.ID, call.CallID, src.Namespace, src.Name, call.Arguments)
		if rerr != nil {
			return Response{}, rerr
		}
		items = append(items, restored)
	}
	out.Items = items
	return out, nil
}

// restoreResponse applies the request plan to a source-neutral decoded
// upstream response. Native (nil/empty plan) responses pass through raw.
func restoreResponse(resp Response, plan *ToolPlan) (Response, *RouterError) {
	if plan == nil || plan.Empty() {
		return resp, nil
	}
	return plan.RestoreResponse(resp)
}

// TranslateChatJSONToResponsesWithPlan decodes one Chat response,
// restores namespace identities from the request plan, and renders the
// Responses envelope. A nil/empty plan behaves exactly like
// TranslateChatJSONToResponses.
func TranslateChatJSONToResponsesWithPlan(raw []byte, publicModel string, lim Limits, plan *ToolPlan) ([]byte, *RouterError) {
	resp, rerr := DecodeChatResponse(raw, lim)
	if rerr != nil {
		return nil, rerr
	}
	restored, rerr := restoreResponse(resp, plan)
	if rerr != nil {
		return nil, rerr
	}
	return EncodeResponsesResponse(restored, publicModel)
}

// TranslateAnthropicJSONToResponsesWithPlan decodes one Anthropic response,
// restores namespace identities from the request plan, and renders the
// Responses envelope.
func TranslateAnthropicJSONToResponsesWithPlan(raw []byte, publicModel string, lim Limits, plan *ToolPlan) ([]byte, *RouterError) {
	resp, rerr := DecodeAnthropicResponse(raw, lim)
	if rerr != nil {
		return nil, rerr
	}
	restored, rerr := restoreResponse(resp, plan)
	if rerr != nil {
		return nil, rerr
	}
	return EncodeResponsesResponse(restored, publicModel)
}

// TranslateGeminiJSONToResponsesWithPlan decodes one Gemini response,
// restores namespace identities from the request plan, and renders the
// Responses envelope.
func TranslateGeminiJSONToResponsesWithPlan(raw []byte, publicModel string, lim Limits, plan *ToolPlan) ([]byte, *RouterError) {
	resp, rerr := DecodeGeminiResponse(raw, lim)
	if rerr != nil {
		return nil, rerr
	}
	restored, rerr := restoreResponse(resp, plan)
	if rerr != nil {
		return nil, rerr
	}
	return EncodeResponsesResponse(restored, publicModel)
}

// restoringDecoder wraps one StreamDecoder and rewrites tool BlockOpen
// identities from the binding table. It buffers nothing, reads nothing
// extra, and never touches text or argument bytes.
type restoringDecoder struct {
	inner StreamDecoder
	plan  *ToolPlan
}

// WrapDecoder returns a StreamDecoder that restores namespace identities on
// tool BlockOpen events. A nil/empty plan returns the inner decoder
// unchanged. Close passes through without extra reads.
func (p *ToolPlan) WrapDecoder(inner StreamDecoder) StreamDecoder {
	if p.Empty() || inner == nil {
		return inner
	}
	return &restoringDecoder{inner: inner, plan: p}
}

// DecodeFrame decodes one frame then restores tool block identities.
func (d *restoringDecoder) DecodeFrame(frame Frame) ([]ResponseEvent, *RouterError) {
	events, rerr := d.inner.DecodeFrame(frame)
	if rerr != nil {
		return nil, rerr
	}
	return d.plan.restoreEvents(events)
}

// Close validates terminal state without extra reads.
func (d *restoringDecoder) Close() ([]ResponseEvent, *RouterError) {
	events, rerr := d.inner.Close()
	if rerr != nil {
		return nil, rerr
	}
	return d.plan.restoreEvents(events)
}

// restoreEvents rewrites tool BlockOpen names via the binding table.
func (p *ToolPlan) restoreEvents(events []ResponseEvent) ([]ResponseEvent, *RouterError) {
	if p.Empty() {
		return events, nil
	}
	out := make([]ResponseEvent, 0, len(events))
	for _, ev := range events {
		open, ok := ev.(BlockOpen)
		if !ok || open.Kind != BlockTool {
			out = append(out, ev)
			continue
		}
		src, bound := p.byAlias[open.Name]
		if !bound || src.Namespace == "" {
			out = append(out, ev)
			continue
		}
		restored, rerr := NewBlockOpenWithNamespace(open.Item, open.Kind, open.Call, src.Namespace, src.Name)
		if rerr != nil {
			return nil, rerr
		}
		restored.SourceIndex = open.SourceIndex
		restored.CallOrigin = open.CallOrigin
		out = append(out, restored)
	}
	return out, nil
}

// responsesTargetDialect maps the Responses destination policy onto the
// shared Dialect provenance tag carried by the plan.
func responsesTargetDialect(dest responsesDestination) Dialect {
	switch dest {
	case responsesDestAnthropic:
		return DialectAnthropic
	case responsesDestGemini:
		return DialectGemini
	default:
		return DialectChat
	}
}

// BuildResponsesNamespacePlan validates Responses namespace groups and
// mints one immutable plan before history/choice flattening. Plain function
// names, duplicate children across namespaces, unknown names, and schema or
// version failures stay strict 400s before any loss. Only type ""/"function"
// children are admitted in this unit; custom, hosted, versioned, or unknown
// child types require a same-protocol route. The returned flatTools preserve
// upstream order with origins tools[i] vs tools[i].tools[j].
func BuildResponsesNamespacePlan(top map[string]json.RawMessage, dest responsesDestination) (*ToolPlan, []map[string]json.RawMessage, *RouterError) {
	rawTools, ok := top["tools"]
	if !ok || isNull(rawTools) {
		return NewToolPlanBuilder(DialectResponses, responsesTargetDialect(dest), nil).Build(), nil, nil
	}
	var arr []map[string]json.RawMessage
	if err := json.Unmarshal(rawTools, &arr); err != nil {
		return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
			Msg: "'tools' must contain objects"}
	}
	// Reserve plain names and non-namespaced history names first so an
	// alias can never collide with a real function in either direction.
	var reserved []string
	for _, item := range arr {
		if item == nil {
			continue
		}
		var typ string
		if raw, ok := item["type"]; ok && !isNull(raw) {
			_ = json.Unmarshal(raw, &typ)
		}
		if typ == "namespace" {
			continue
		}
		if raw, ok := item["name"]; ok && !isNull(raw) {
			var name string
			if json.Unmarshal(raw, &name) == nil {
				reserved = append(reserved, name)
			}
		}
	}
	if rawInput, ok := top["input"]; ok && !isNull(rawInput) {
		var items []map[string]json.RawMessage
		if json.Unmarshal(rawInput, &items) == nil {
			for _, it := range items {
				if it == nil {
					continue
				}
				if _, hasNS := it["namespace"]; hasNS && !isNull(it["namespace"]) {
					var ns string
					if json.Unmarshal(it["namespace"], &ns) == nil && ns != "" {
						continue
					}
				}
				if raw, ok := it["name"]; ok && !isNull(raw) {
					var name string
					if json.Unmarshal(raw, &name) == nil {
						reserved = append(reserved, name)
					}
				}
			}
		}
	}
	builder := NewToolPlanBuilder(DialectResponses, responsesTargetDialect(dest), reserved)
	var flat []map[string]json.RawMessage
	for i, item := range arr {
		if item == nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: "'tools' must contain objects"}
		}
		var typ string
		if raw, ok := item["type"]; ok && !isNull(raw) {
			_ = json.Unmarshal(raw, &typ)
		}
		if typ != "namespace" {
			flatPath := fmt.Sprintf("tools[%d]", len(flat))
			builder.SetOrigin(flatPath, fmt.Sprintf("tools[%d]", i))
			flat = append(flat, item)
			continue
		}
		var ns string
		if raw, ok := item["name"]; ok && !isNull(raw) {
			_ = json.Unmarshal(raw, &ns)
		}
		if ns == "" {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'tools[%d].name' must be a non-empty string", i)}
		}
		rawChildren, ok := item["children"]
		if !ok || isNull(rawChildren) {
			rawChildren, ok = item["tools"]
		}
		var children []map[string]json.RawMessage
		if !ok || isNull(rawChildren) || json.Unmarshal(rawChildren, &children) != nil {
			return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
				Msg: fmt.Sprintf("'tools[%d]' must contain a function tools array", i)}
		}
		// The contract field is "tools" (mirroring the Python
		// flatten_namespaces shape); "children" is accepted as an alias
		// for forward tolerance but never preferred.
		for j, child := range children {
			if child == nil {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: fmt.Sprintf("'tools[%d].tools[%d]' must be a tool object", i, j)}
			}
			var childType string
			if raw, ok := child["type"]; ok && !isNull(raw) {
				if json.Unmarshal(raw, &childType) != nil {
					return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
						Msg: fmt.Sprintf("Unsupported or invalid request field for translation: %q", fmt.Sprintf("tools[%d].tools[%d].type", i, j))}
				}
			}
			if childType != "" && childType != "function" {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidGeneration,
					Msg: fmt.Sprintf("Tool type %q has no Chat bridge mapping; ordinary function tools only", childType)}
			}
			var childName string
			if raw, ok := child["name"]; ok && !isNull(raw) {
				_ = json.Unmarshal(raw, &childName)
			}
			if err := validateToolName(childName); err != nil {
				return nil, nil, &RouterError{Status: 400, Code: CodeInvalidRequest,
					Msg: fmt.Sprintf("'tools[%d].tools[%d].name' %s", i, j, err.Error())}
			}
			flatPath := fmt.Sprintf("tools[%d]", len(flat))
			origin := fmt.Sprintf("tools[%d].tools[%d]", i, j)
			alias, rerr := builder.AddNamespaced(ns, childName, flatPath, origin)
			if rerr != nil {
				return nil, nil, rerr
			}
			clone := make(map[string]json.RawMessage, len(child)+1)
			for k, v := range child {
				clone[k] = v
			}
			quoted, _ := json.Marshal(alias)
			clone["name"] = json.RawMessage(quoted)
			flat = append(flat, clone)
		}
	}
	return builder.Build(), flat, nil
}
