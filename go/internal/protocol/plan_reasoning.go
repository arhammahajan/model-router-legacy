package protocol

import (
	"github.com/model-router/model-router-go/internal/capability"
)

// PlannedResponsesReasoning is the closed typed target for the
// Chat -> Responses effort vertical. Absent means nothing is emitted.
// Present carries the literal effort string for reasoning.effort.
type PlannedResponsesReasoning struct {
	present bool
	effort  string
}

// AbsentResponsesReasoning returns the no-op target.
func AbsentResponsesReasoning() PlannedResponsesReasoning { return PlannedResponsesReasoning{} }

// ResponsesEffortTarget returns the exact effort target (literal preserved).
func ResponsesEffortTarget(effort string) PlannedResponsesReasoning {
	return PlannedResponsesReasoning{present: true, effort: effort}
}

// IsPresent reports whether a reasoning.effort must be emitted.
func (p PlannedResponsesReasoning) IsPresent() bool { return p.present }

// Effort returns the literal effort to emit.
func (p PlannedResponsesReasoning) Effort() (string, bool) {
	if !p.present {
		return "", false
	}
	return p.effort, true
}

func droppedReasoningLoss(reason string) Loss {
	return Loss{Field: "reasoning_effort", Reason: reason, Action: "dropped"}
}

// PlanChatEffortToResponses plans one Chat reasoning_effort for the
// Responses destination from the canonical trusted capability facts.
// Branch ordering mirrors Python reasoning.plan_reasoning for this slice:
// reasoning.supported=false first, then disabled ("none") gating on
// toggle/effort facts, then named-effort gating on effort facts. Unknown
// (nil) facts are neutral; explicit false and known-enum mismatch diagnose
// a dropped loss. A known-empty enum admits nothing. Literals are never
// renamed, clamped, or defaulted. Llama providers retain the existing
// diagnosed loss (no new native mapping in this vertical).
func PlanChatEffortToResponses(intent ReasoningIntent, caps capability.ReasoningCapabilities, isLlama bool) (PlannedResponsesReasoning, []Loss) {
	if !intent.IsPresent() {
		return AbsentResponsesReasoning(), nil
	}
	level, _ := intent.Level()
	disabled := level == "none"

	if caps.Supported != nil && !*caps.Supported {
		if disabled {
			return AbsentResponsesReasoning(), nil
		}
		return AbsentResponsesReasoning(), []Loss{droppedReasoningLoss("model capability is unsupported")}
	}

	if disabled {
		if caps.ToggleSupported != nil && !*caps.ToggleSupported {
			return AbsentResponsesReasoning(), []Loss{droppedReasoningLoss("model cannot disable thinking")}
		}
		if caps.EffortSupported != nil && !*caps.EffortSupported {
			return AbsentResponsesReasoning(), []Loss{droppedReasoningLoss("model's known effort values cannot express 'none'")}
		}
		if caps.EffortValues.Set && !containsEffort(caps.EffortValues.List, "none") {
			return AbsentResponsesReasoning(), []Loss{droppedReasoningLoss("model's known effort values cannot express 'none'")}
		}
		return ResponsesEffortTarget("none"), nil
	}

	if isLlama {
		return AbsentResponsesReasoning(), []Loss{droppedReasoningLoss("no reviewed bridge mapping")}
	}
	if caps.EffortSupported != nil && !*caps.EffortSupported {
		return AbsentResponsesReasoning(), []Loss{droppedReasoningLoss("model capability is unsupported")}
	}
	if caps.EffortValues.Set && !containsEffort(caps.EffortValues.List, level) {
		return AbsentResponsesReasoning(), []Loss{droppedReasoningLoss("effort is outside the model's known values")}
	}
	return ResponsesEffortTarget(level), nil
}

func containsEffort(list []string, want string) bool {
	for _, s := range list {
		if s == want {
			return true
		}
	}
	return false
}
