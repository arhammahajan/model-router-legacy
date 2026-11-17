package protocol

// ReasoningIntent is the closed validated Chat effort control for the
// first reasoning vertical. Absent means no effort was supplied.
// Present carries the literal effort string unchanged (including "none").
// Private fields prevent forging invalid controls outside constructors.
type ReasoningIntent struct {
	present bool
	level   string
}

// AbsentReasoning returns the no-effort control.
func AbsentReasoning() ReasoningIntent { return ReasoningIntent{} }

// NewEffortReasoning validates one literal effort string and returns the
// closed control. Empty strings are rejected.
func NewEffortReasoning(level string) (ReasoningIntent, bool) {
	if level == "" {
		return ReasoningIntent{}, false
	}
	return ReasoningIntent{present: true, level: level}, true
}

// IsPresent reports whether an effort was supplied.
func (r ReasoningIntent) IsPresent() bool { return r.present }

// Level returns the literal effort string.
func (r ReasoningIntent) Level() (string, bool) {
	if !r.present {
		return "", false
	}
	return r.level, true
}

// IsNone reports whether the control disables thinking ("none").
func (r ReasoningIntent) IsNone() bool { return r.present && r.level == "none" }

// Origin is the static source path for diagnostics.
func (r ReasoningIntent) Origin() string { return "reasoning_effort" }
