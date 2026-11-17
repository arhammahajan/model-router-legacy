package protocol

import (
	"github.com/model-router/model-router-go/internal/capability"
)

// PlannedEffort is the closed typed target shared by both OpenAI effort
// bridges. Absent means nothing is emitted. Named carries the literal
// effort string for ordinary/Strata rendering as reasoning.effort
// (Responses) or reasoning_effort (Chat). Off renders the llama native
// chat_template_kwargs toggle; Budget renders the exact llama thinking
// budget. Encoders alone choose the wire members: the Chat encoder renders
// all four variants, the Responses encoder admits only Named/Absent and
// fails any other combination as internal misuse.
type PlannedEffort struct {
	kind   EffortKind
	effort string
	budget int64
}

// EffortKind names the closed target variants.
type EffortKind uint8

const (
	// EffortAbsent emits nothing.
	EffortAbsent EffortKind = iota
	// EffortNamed emits the literal effort string.
	EffortNamed
	// EffortOff emits the llama disable-thinking toggle.
	EffortOff
	// EffortBudget emits the exact llama thinking budget.
	EffortBudget
)

// AbsentEffort returns the no-op target.
func AbsentEffort() PlannedEffort { return PlannedEffort{} }

// NamedEffortTarget returns the exact effort target (literal preserved).
func NamedEffortTarget(effort string) PlannedEffort {
	return PlannedEffort{kind: EffortNamed, effort: effort}
}

// OffEffortTarget returns the disable-thinking target.
func OffEffortTarget() PlannedEffort { return PlannedEffort{kind: EffortOff} }

// BudgetEffortTarget returns the exact budget target.
func BudgetEffortTarget(budget int64) PlannedEffort {
	return PlannedEffort{kind: EffortBudget, budget: budget}
}

// Kind returns the closed target variant.
func (p PlannedEffort) Kind() EffortKind { return p.kind }

// IsPresent reports whether any control must be emitted.
func (p PlannedEffort) IsPresent() bool { return p.kind != EffortAbsent }

// Effort returns the literal effort to emit (Named only).
func (p PlannedEffort) Effort() (string, bool) {
	if p.kind != EffortNamed {
		return "", false
	}
	return p.effort, true
}

// Budget returns the thinking budget to emit (Budget only).
func (p PlannedEffort) Budget() (int64, bool) {
	if p.kind != EffortBudget {
		return 0, false
	}
	return p.budget, true
}

// RouteScope selects the planning policy for one request. Ordinary covers
// every non-local route. Local carries the pinned server runtime: LlamaCpp
// maps recognized levels to native controls, Strata reuses ordinary named
// behavior, and Unobserved never reaches the planner with a present intent
// (the handler refuses before I/O).
type RouteScope struct {
	Local   bool
	Runtime capability.LocalRuntime
}

// OrdinaryRoute plans with no local runtime.
func OrdinaryRoute() RouteScope { return RouteScope{} }

// LocalRoute plans for a generated provider with the pinned runtime.
func LocalRoute(rt capability.LocalRuntime) RouteScope {
	return RouteScope{Local: true, Runtime: rt}
}

func droppedEffortLoss(field, reason string) Loss {
	return Loss{Field: field, Reason: reason, Action: "dropped"}
}

// PlanEffort plans one validated effort for either OpenAI destination from
// the canonical trusted capability facts. It is the single generalized
// named-effort planner for ordinary named effort and local native
// controls; there are no pair-owned gates. Branch ordering mirrors Python
// reasoning.plan_reasoning: reasoning.supported=false first (none strips
// exactly), then none's toggle gate (LlamaCpp maps directly after it;
// ordinary/Strata also check effort/enum), then named effort checks effort
// support and known enum before selecting the runtime mapping. Unknown
// (nil) facts are neutral; explicit false and known-enum mismatch diagnose
// a dropped loss. A known-empty enum admits nothing. Literals are never
// renamed, clamped, or defaulted. For LlamaCpp a recognized budget level
// is exact; a name outside the table is a dropped loss. For Strata the
// ordinary named behavior and literal are reused with capability checks.
// The loss field is the closed source origin.
func PlanEffort(intent ReasoningIntent, caps capability.ReasoningCapabilities, scope RouteScope) (PlannedEffort, []Loss) {
	if !intent.IsPresent() {
		return AbsentEffort(), nil
	}
	origin := intent.Origin()
	level, _ := intent.Level()
	disabled := level == "none"
	llama := scope.Local && scope.Runtime == capability.RuntimeLlamaCpp

	if caps.Supported != nil && !*caps.Supported {
		if disabled {
			return AbsentEffort(), nil
		}
		return AbsentEffort(), []Loss{droppedEffortLoss(origin, "model capability is unsupported")}
	}

	if disabled {
		if caps.ToggleSupported != nil && !*caps.ToggleSupported {
			return AbsentEffort(), []Loss{droppedEffortLoss(origin, "model cannot disable thinking")}
		}
		if llama {
			return planLlamaEffort(intent)
		}
		if caps.EffortSupported != nil && !*caps.EffortSupported {
			return AbsentEffort(), []Loss{droppedEffortLoss(origin, "model's known effort values cannot express 'none'")}
		}
		if caps.EffortValues.Set && !containsEffort(caps.EffortValues.List, "none") {
			return AbsentEffort(), []Loss{droppedEffortLoss(origin, "model's known effort values cannot express 'none'")}
		}
		return NamedEffortTarget("none"), nil
	}

	if caps.EffortSupported != nil && !*caps.EffortSupported {
		return AbsentEffort(), []Loss{droppedEffortLoss(origin, "model capability is unsupported")}
	}
	if caps.EffortValues.Set && !containsEffort(caps.EffortValues.List, level) {
		return AbsentEffort(), []Loss{droppedEffortLoss(origin, "effort is outside the model's known values")}
	}
	if llama {
		return planLlamaEffort(intent)
	}
	return NamedEffortTarget(level), nil
}

func planLlamaEffort(intent ReasoningIntent) (PlannedEffort, []Loss) {
	level, _ := intent.Level()
	mapped, ok := capability.MapLlamaEffort(level)
	if ok {
		switch mapped.Kind {
		case capability.LlamaMapDisable:
			return OffEffortTarget(), nil
		case capability.LlamaMapBudget:
			return BudgetEffortTarget(mapped.Budget), nil
		}
	}
	return AbsentEffort(), []Loss{droppedEffortLoss(intent.Origin(), "llama.cpp has no control for this effort level")}
}

func containsEffort(list []string, want string) bool {
	for _, s := range list {
		if s == want {
			return true
		}
	}
	return false
}
