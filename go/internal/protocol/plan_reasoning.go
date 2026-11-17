package protocol

import (
	"github.com/model-router/model-router-go/internal/capability"
)

// PlannedNamedEffort is the closed typed target shared by both OpenAI
// effort bridges. Absent means nothing is emitted. Present carries the
// literal effort string. Encoders alone choose the actual wire member
// names (reasoning.effort on Responses, reasoning_effort on Chat).
type PlannedNamedEffort struct {
	present bool
	effort  string
}

// AbsentNamedEffort returns the no-op target.
func AbsentNamedEffort() PlannedNamedEffort { return PlannedNamedEffort{} }

// NamedEffortTarget returns the exact effort target (literal preserved).
func NamedEffortTarget(effort string) PlannedNamedEffort {
	return PlannedNamedEffort{present: true, effort: effort}
}

// IsPresent reports whether a named effort must be emitted.
func (p PlannedNamedEffort) IsPresent() bool { return p.present }

// Effort returns the literal effort to emit.
func (p PlannedNamedEffort) Effort() (string, bool) {
	if !p.present {
		return "", false
	}
	return p.effort, true
}

func droppedEffortLoss(field, reason string) Loss {
	return Loss{Field: field, Reason: reason, Action: "dropped"}
}

// PlanNamedEffort plans one validated named effort for either OpenAI
// destination from the canonical trusted capability facts. Branch ordering
// mirrors Python reasoning.plan_reasoning for this slice:
// reasoning.supported=false first, then disabled ("none") gating on
// toggle/effort facts, then named-effort gating on effort facts. Unknown
// (nil) facts are neutral; explicit false and known-enum mismatch diagnose
// a dropped loss. A known-empty enum admits nothing. Literals are never
// renamed, clamped, or defaulted. Llama providers retain the existing
// diagnosed loss (no native mapping in this vertical). The loss field is
// the closed source origin (reasoning_effort or reasoning.effort).
func PlanNamedEffort(intent ReasoningIntent, caps capability.ReasoningCapabilities, isLlama bool) (PlannedNamedEffort, []Loss) {
	if !intent.IsPresent() {
		return AbsentNamedEffort(), nil
	}
	origin := intent.Origin()
	level, _ := intent.Level()
	disabled := level == "none"

	if caps.Supported != nil && !*caps.Supported {
		if disabled {
			return AbsentNamedEffort(), nil
		}
		return AbsentNamedEffort(), []Loss{droppedEffortLoss(origin, "model capability is unsupported")}
	}

	if disabled {
		if caps.ToggleSupported != nil && !*caps.ToggleSupported {
			return AbsentNamedEffort(), []Loss{droppedEffortLoss(origin, "model cannot disable thinking")}
		}
		if caps.EffortSupported != nil && !*caps.EffortSupported {
			return AbsentNamedEffort(), []Loss{droppedEffortLoss(origin, "model's known effort values cannot express 'none'")}
		}
		if caps.EffortValues.Set && !containsEffort(caps.EffortValues.List, "none") {
			return AbsentNamedEffort(), []Loss{droppedEffortLoss(origin, "model's known effort values cannot express 'none'")}
		}
		return NamedEffortTarget("none"), nil
	}

	if isLlama {
		return AbsentNamedEffort(), []Loss{droppedEffortLoss(origin, "no reviewed bridge mapping")}
	}
	if caps.EffortSupported != nil && !*caps.EffortSupported {
		return AbsentNamedEffort(), []Loss{droppedEffortLoss(origin, "model capability is unsupported")}
	}
	if caps.EffortValues.Set && !containsEffort(caps.EffortValues.List, level) {
		return AbsentNamedEffort(), []Loss{droppedEffortLoss(origin, "effort is outside the model's known values")}
	}
	return NamedEffortTarget(level), nil
}

func containsEffort(list []string, want string) bool {
	for _, s := range list {
		if s == want {
			return true
		}
	}
	return false
}
