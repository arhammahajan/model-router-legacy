// Package protocol owns the typed semantic IR and the Chat<->Anthropic
// translation for milestone 2. Protocol code performs no network I/O and
// reads no process environment.
package protocol

import (
	"encoding/json"
	"fmt"
)

// Loss is one diagnosed translation loss. It carries the source field path,
// the reason, and the action — never request values, prompt text, or secrets.
type Loss struct {
	Field  string `json:"field"`
	Reason string `json:"reason"`
	Action string `json:"action"` // "approximated" | "dropped"
}

// RouterError is an ingress-facing failure with a stable machine code.
type RouterError struct {
	Status int
	Code   string
	Msg    string
}

func (e *RouterError) Error() string { return e.Msg }

// Common error codes (mirror the Python router's code strings).
const (
	CodeTranslationLoss   = "translation_loss"
	CodeInvalidGeneration = "invalid_generation_parameter"
	CodeInvalidRequest    = "invalid_request"
	CodeUpstreamBad       = "upstream_response_invalid"
	CodeOverloaded        = "overloaded"
	CodeUnauthorized      = "unauthorized"
)

// --- Typed semantic IR (no map[string]any) ---

// Role is a normalized message role.
type Role string

const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

// TextContent is a plain text block.
type TextContent struct{ Text string }

// ToolCall is one assistant-requested function invocation with a stable identity.
type ToolCall struct {
	ID        string
	Name      string
	Arguments json.RawMessage // compact JSON object; validated at decode
}

// ToolResult is the harness-provided result for one ToolCall ID.
type ToolResult struct {
	CallID  string
	Content string
	IsError bool
}

// Message is one ordered conversation message.
type Message struct {
	Role      Role
	Texts     []TextContent
	ToolCalls []ToolCall
	Results   []ToolResult
}

// ToolDef is one ordinary JSON-schema function tool.
type ToolDef struct {
	Name        string
	Description string
	Schema      json.RawMessage // JSON Schema object, preserved as bounded raw JSON
	// Strict carries the explicit Responses `strict` flag when present.
	// Nil means omitted/null on the wire (implicit default, diagnosed as loss).
	// Non-nil retains an explicit true/false exactly for Chat encoding.
	Strict *bool
}

// ToolChoice selects how the model must use tools.
type ToolChoice struct {
	Mode string // "none" | "auto" | "any" | "specific"
	Name string // set when Mode == "specific"
}

// Generation is the decoded, validated source request in IR form.
type Generation struct {
	Model              string
	Messages           []Message
	Tools              []ToolDef
	HasTools           bool
	Choice             *ToolChoice
	ParallelToolCalls  *bool
	Temperature        *float64
	TopP               *float64
	MaxTokens          *int
	Stop               []string
	Stream             bool
	StreamIncludeUsage bool
	// ExtraTopK carries extra_body.top_k (Anthropic native) to the encoder.
	ExtraTopK *int
	// Reasoning carries the closed validated Chat effort control
	// (absent when no reasoning_effort was supplied).
	Reasoning ReasoningIntent
	// ToolPlan carries the optional request-scoped namespace plan (Responses
	// ingress only, nil/empty when no namespaces). Immutable after decode:
	// encoders and restoration read it, never mutate it.
	ToolPlan *ToolPlan
}

// Limits bounds all translation buffers.
type Limits struct {
	// MaxArgsChars bounds one accumulated tool-argument field.
	MaxArgsChars int
	// MaxStreamArgsChars bounds total accumulated tool arguments per stream.
	MaxStreamArgsChars int
	// MaxToolCalls bounds reconstructed tool calls per response.
	MaxToolCalls int
	// MaxStreamBlocks bounds the total distinct content-block indices opened
	// per SSE stream. Text blocks carry no tool identity but still allocate
	// block state and index records, so the total (not just the tool count)
	// needs an explicit bound.
	MaxStreamBlocks int
	// MaxFrameBytes bounds one SSE frame line.
	MaxFrameBytes int
}

// DefaultLimits mirrors the documented Python translation bounds.
func DefaultLimits() Limits {
	return Limits{
		MaxArgsChars:       1_000_000,
		MaxStreamArgsChars: 8_000_000,
		MaxToolCalls:       1024,
		MaxStreamBlocks:    1024,
		MaxFrameBytes:      8_000_000,
	}
}

// EnforcePolicy applies the strict/lossy policy. Strict refuses any planned
// loss before upstream I/O; lossy keeps the plan and returns the losses for
// the x-model-router-loss header.
func EnforcePolicy(losses []Loss, lossy bool) ([]Loss, *RouterError) {
	if len(losses) > 0 && !lossy {
		fields := ""
		seen := map[string]bool{}
		for _, l := range losses {
			key := l.Field + " (" + l.Reason + ")"
			if !seen[key] {
				seen[key] = true
				if fields != "" {
					fields += "; "
				}
				fields += key
			}
		}
		return nil, &RouterError{
			Status: 400,
			Code:   CodeTranslationLoss,
			Msg: fmt.Sprintf("Translation would lose or approximate: %s. "+
				"Use a same-protocol route, remove these controls, or ask the operator "+
				"to configure compatibility = \"lossy\" (with loss diagnostics).", fields),
		}
	}
	return losses, nil
}

// EncodeLosses serializes losses for the x-model-router-loss header.
func EncodeLosses(losses []Loss) string {
	if len(losses) == 0 {
		return ""
	}
	data, err := json.Marshal(losses)
	if err != nil {
		return "[]"
	}
	return string(data)
}
