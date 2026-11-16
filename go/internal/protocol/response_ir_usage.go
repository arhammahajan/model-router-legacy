// Canonical Response IR: usage accounting with presence and provenance.
//
// Source validation is independent of destination representability: a
// source decoder accepts what its wire contract reports, and
// CheckRepresentable decides per (source, destination) pair what an
// already-validated Response may become. A new destination never
// silently widens or refuses what sources accept.
//
// Proven mappings this file preserves (see the contract audit D2-D5 and
// the cross-product tests in response_ir_usage_test.go):
//   - Scalar reasoning accounting (a NUMBER of reasoning tokens) travels:
//     Chat reasoning_tokens -> Gemini thoughtsTokenCount, Responses
//     output_tokens_details.reasoning_tokens; Responses reasoning_tokens
//     -> Chat completion_tokens_details.reasoning_tokens, Gemini
//     thoughtsTokenCount. Any nonzero scalar reasoning -> Anthropic
//     refuses (no Anthropic usage field carries it).
//   - Scalar reasoning accounting is distinct from reasoning OUTPUT or
//     reasoning STATE (thinking text, thought signatures, opaque echo):
//     those fail at source decode and never populate these buckets.
//   - Anthropic cache_creation_input_tokens -> Chat counts promptly
//     (prompt = input + creation + read). A blanket "cache creation has
//     no Chat representation" rule would break that existing mapping, so
//     cache-creation representability varies by source, not by
//     destination alone.
//   - Gemini thoughtsTokenCount / toolUsePromptTokenCount nonzero values
//     fail at Gemini source decode today; the Thoughts and ToolUsePrompt
//     buckets exist so provenance stays explicit, and representability
//     refuses them everywhere except their native destination until a
//     reviewed mapping lands.
//   - Zero-valued known buckets are representable everywhere (they add
//     no accounting); only nonzero unmapped buckets refuse.
package protocol

import (
	"fmt"
)

// UsageScope records where in the stream lifecycle accounting was
// reported. Initial counters are placeholders some dialects require at
// start; only terminal counters are authoritative.
type UsageScope string

const (
	// UsageInitial marks a pre-accounting placeholder (for example the
	// zero usage some destinations require in their start event). It
	// must never be reported downstream as a total.
	UsageInitial UsageScope = "initial"
	// UsageCumulative marks running counters on an intermediate chunk
	// (Gemini usageMetadata). Informative only; the terminal still must
	// arrive. Multiple cumulative updates are valid; they never satisfy
	// the terminal requirement.
	UsageCumulative UsageScope = "cumulative"
	// UsageTerminal marks authoritative final accounting. Exactly one
	// terminal usage is required per generation.
	UsageTerminal UsageScope = "terminal"
)

// UsageProvenance records which dialect reported accounting and in which
// scope, so representability checks know what was claimed versus what
// was derived. Unknown accounting members never reach the IR: the
// source decoder fails on them instead.
type UsageProvenance struct {
	Source Dialect
	Scope  UsageScope
}

// ResponseUsage carries generation accounting bucket by bucket. Each
// bucket is a pointer: nil means absent (the source did not report it),
// non-nil means reported (including an explicit zero, which is
// representable everywhere). Nothing in this IR fabricates zeros for
// missing terminal accounting: absent counters stay absent until
// authoritative terminal accounting arrives.
//
// Pointer presence replaces bool+int pairs deliberately: presence IS
// the nil check, so a hand-built literal cannot claim "present" with a
// contradictory value the way a HasX=true/negative-int combination
// could. ValidateAuthoritative still re-checks every non-nil bucket, so
// literals with negative or subset-violating counters fail exactly like
// malformed wire bytes.
type ResponseUsage struct {
	Prompt, Completion, Total *int

	CacheCreation, CacheRead *int

	// Reasoning holds scalar reasoning-token accounting where the
	// source reports it as a number (Chat completion_tokens_details
	// reasoning_tokens, Responses output_tokens_details
	// reasoning_tokens). Sources that report reasoning only as
	// opaque/unsupported state fail at decode; they never set this
	// bucket.
	Reasoning *int

	// Thoughts holds Gemini scalar thought accounting
	// (thoughtsTokenCount) when a reviewed mapping populates it.
	// Gemini source decode refuses nonzero thoughts today, so this
	// bucket only carries values a reviewed source mapping produced.
	Thoughts *int

	// ToolUsePrompt holds Gemini scalar tool-use prompt accounting
	// (toolUsePromptTokenCount) when a reviewed mapping populates it.
	// No destination has a reviewed representation today; nonzero
	// values refuse everywhere (closed default, not a silent drop).
	ToolUsePrompt *int

	Provenance UsageProvenance
}

func intPtr(n int) *int { return &n }

func nonNegative(n *int) bool { return n != nil && *n >= 0 }

// NewTerminalUsage builds authoritative terminal accounting. Every total
// must be present and exact (total == prompt+completion with overflow
// check). Anything else is an accounting failure, not a best effort.
func NewTerminalUsage(source Dialect, prompt, completion, total int) (ResponseUsage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned invalid usage accounting"}
	if prompt < 0 || completion < 0 || total < 0 {
		return ResponseUsage{}, bad
	}
	if sum := prompt + completion; sum < prompt || sum < completion || sum != total {
		return ResponseUsage{}, bad
	}
	return ResponseUsage{
		Prompt: intPtr(prompt), Completion: intPtr(completion), Total: intPtr(total),
		Provenance: UsageProvenance{Source: source, Scope: UsageTerminal},
	}, nil
}

// WithCache attaches cache buckets to terminal usage. Each share must
// fit inside the prompt total (cache <= prompt, overflow-safe); the two
// shares are overlapping subsets, so their combination MAY exceed the
// prompt and is only checked for integer overflow, never for
// combined <= prompt.
func (u ResponseUsage) WithCache(creation, read *int) (ResponseUsage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned invalid cache accounting"}
	if u.Prompt == nil || *u.Prompt < 0 {
		return ResponseUsage{}, bad
	}
	for _, bucket := range []*int{creation, read} {
		if bucket == nil {
			continue
		}
		if *bucket < 0 || *bucket > *u.Prompt {
			return ResponseUsage{}, bad
		}
	}
	if creation != nil && read != nil {
		if sum := *creation + *read; sum < *creation || sum < *read {
			return ResponseUsage{}, bad
		}
	}
	u.CacheCreation, u.CacheRead = creation, read
	return u, nil
}

// WithReasoning attaches scalar reasoning-token accounting. Reasoning is
// a subset of the completion total (proven by every source decoder that
// populates it); the subset is enforced here and re-checked by
// ValidateAuthoritative so literals cannot smuggle contradictions.
func (u ResponseUsage) WithReasoning(reasoning *int) (ResponseUsage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned invalid usage accounting"}
	if reasoning == nil {
		u.Reasoning = nil
		return u, nil
	}
	if u.Completion == nil || *reasoning < 0 || *reasoning > *u.Completion {
		return ResponseUsage{}, bad
	}
	u.Reasoning = reasoning
	return u, nil
}

// WithThoughts attaches Gemini scalar thought accounting. Subset policy
// for thoughts lives in the target encoders that map reasoning into
// thoughts (e.g. Chat reasoning must fit its completion total); this
// constructor enforces non-negativity only and documents that choice.
func (u ResponseUsage) WithThoughts(thoughts *int) (ResponseUsage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned invalid usage accounting"}
	if thoughts == nil {
		u.Thoughts = nil
		return u, nil
	}
	if *thoughts < 0 {
		return ResponseUsage{}, bad
	}
	u.Thoughts = thoughts
	return u, nil
}

// WithToolUsePrompt attaches Gemini scalar tool-use prompt accounting.
// Non-negativity only; no destination maps it today (see
// CheckRepresentable).
func (u ResponseUsage) WithToolUsePrompt(n *int) (ResponseUsage, *RouterError) {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned invalid usage accounting"}
	if n == nil {
		u.ToolUsePrompt = nil
		return u, nil
	}
	if *n < 0 {
		return ResponseUsage{}, bad
	}
	u.ToolUsePrompt = n
	return u, nil
}

// ValidateAuthoritative enforces the terminal-accounting contract shared
// by stream assemblers and complete decoders: terminal scope, all three
// totals present, exact, and overflow-checked, plus re-validation of
// every optional bucket so a hand-built literal with a negative or
// subset-violating counter fails exactly like malformed wire bytes.
// Malformed counters in a supposedly authoritative struct are never
// silently trimmed.
func (u ResponseUsage) ValidateAuthoritative() *RouterError {
	bad := &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned invalid usage accounting"}
	if u.Provenance.Scope != UsageTerminal {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream ended without authoritative usage"}
	}
	if u.Prompt == nil || u.Completion == nil || u.Total == nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream ended without authoritative usage"}
	}
	if *u.Prompt < 0 || *u.Completion < 0 || *u.Total < 0 {
		return bad
	}
	if sum := *u.Prompt + *u.Completion; sum < *u.Prompt || sum < *u.Completion || sum != *u.Total {
		return bad
	}
	for _, bucket := range []*int{u.CacheCreation, u.CacheRead} {
		if bucket == nil {
			continue
		}
		if *bucket < 0 || *bucket > *u.Prompt {
			return bad
		}
	}
	if u.Reasoning != nil && (*u.Reasoning < 0 || *u.Reasoning > *u.Completion) {
		return bad
	}
	if u.Thoughts != nil && *u.Thoughts < 0 {
		return bad
	}
	if u.ToolUsePrompt != nil && *u.ToolUsePrompt < 0 {
		return bad
	}
	return nil
}

// CheckRepresentable enforces the destination contract for an already
// source-validated Response, before any downstream byte is committed.
// It reports the first unrepresentable feature as a 502 with a
// value-free field path. Source decoders must NOT call this: keeping
// source validation destination-independent is what prevents a new
// destination from silently widening or refusing what sources accept.
//
// Representability varies by (source, destination) where accounting
// semantics require it; it never codifies a false
// common-denominator restriction. In particular a blanket "nonzero
// reasoning refuses everywhere" rule is wrong: Chat reasoning travels
// to Gemini (thoughtsTokenCount) and Responses (reasoning_tokens), and
// Responses reasoning travels to Chat and Gemini. Likewise a blanket
// "cache creation refuses in Chat" rule is wrong: Anthropic creation
// counts into the Chat prompt today.
func CheckRepresentable(resp Response, dest Dialect) *RouterError {
	unrep := func(what string) *RouterError {
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Upstream response feature %q has no %s representation", what, string(dest))}
	}
	nonzero := func(n *int) bool { return n != nil && *n != 0 }
	usage, source := resp.Usage, resp.Source

	// Scalar reasoning accounting: refuses only where no reviewed
	// mapping exists. Anthropic has no reasoning usage field: folding
	// reasoning into output_tokens would misreport the text total, so
	// every source refuses there (Chat->Anthropic, Responses->Anthropic
	// proven). Chat and Responses reasoning travel to Chat, Gemini
	// (thoughts), and Responses natively.
	if nonzero(usage.Reasoning) && dest == DialectAnthropic {
		return unrep("response.usage.reasoning_tokens")
	}
	// Gemini-provenance thoughts: only Gemini renders thoughtsTokenCount
	// natively today. (Gemini source decode refuses nonzero thoughts, so
	// this arm is a backstop preserving that refusal if a future
	// mapping ever populates the bucket.)
	if nonzero(usage.Thoughts) && dest != DialectGemini {
		return unrep("response.usage.thoughtsTokenCount")
	}
	// Tool-use prompt accounting has no reviewed representation on any
	// destination today: closed refusal, never a silent zero.
	if nonzero(usage.ToolUsePrompt) {
		return unrep("response.usage.tool_use_prompt_tokens")
	}

	// Cache creation: Anthropic creation counts into the Chat prompt
	// (existing Anthropic->Chat summation), Responses cache_write maps
	// to Anthropic cache_creation_input_tokens, and Chat cache_write
	// travels to Responses details. Every other nonzero combination
	// refuses: Chat cache_write has no Anthropic or Gemini
	// representation (proven), Responses cache_write has no Chat
	// representation (proven: only cached_tokens carries), and nothing
	// maps cache creation into Gemini (proven: no Gemini counterpart).
	if nonzero(usage.CacheCreation) {
		switch dest {
		case DialectChat:
			if source != DialectAnthropic {
				return unrep("response.usage.cache_creation_input_tokens")
			}
		case DialectAnthropic:
			if source != DialectResponses && source != DialectAnthropic {
				return unrep("response.usage.cache_creation_input_tokens")
			}
		case DialectResponses:
			// All sources detail creation in Responses: representable.
		case DialectGemini:
			return unrep("response.usage.cache_creation_input_tokens")
		default:
			return &RouterError{Status: 502, Code: CodeUpstreamBad,
				Msg: fmt.Sprintf("Unknown destination dialect %q", string(dest))}
		}
	}
	switch dest {
	case DialectChat, DialectAnthropic, DialectResponses, DialectGemini:
		return nil
	default:
		return &RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: fmt.Sprintf("Unknown destination dialect %q", string(dest))}
	}
}
