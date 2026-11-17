package protocol

// ReasoningIntent is the closed validated named-effort control shared by
// both OpenAI targets. Absent means no effort was supplied. Present carries
// the literal effort string unchanged (including "none") plus its closed
// source origin. Private fields prevent forging invalid controls outside
// the validated constructors.
type EffortOrigin int

const (
	// ChatEffortOrigin is the Chat "reasoning_effort" source path.
	ChatEffortOrigin EffortOrigin = iota + 1
	// ResponsesEffortOrigin is the Responses "reasoning.effort" source path.
	ResponsesEffortOrigin
)

// Path returns the static source path for diagnostics and loss fields.
func (o EffortOrigin) Path() string {
	if o == ResponsesEffortOrigin {
		return "reasoning.effort"
	}
	return "reasoning_effort"
}

type ReasoningIntent struct {
	present bool
	level   string
	origin  EffortOrigin
}

// AbsentReasoning returns the no-effort control.
func AbsentReasoning() ReasoningIntent { return ReasoningIntent{} }

// NewChatEffort validates one literal Chat effort string and returns the
// closed control. Empty strings are rejected.
func NewChatEffort(level string) (ReasoningIntent, bool) {
	if level == "" {
		return ReasoningIntent{}, false
	}
	return ReasoningIntent{present: true, level: level, origin: ChatEffortOrigin}, true
}

// NewResponsesEffort validates one literal Responses effort string and
// returns the closed control. Empty strings are rejected, mirroring the
// Chat gate so an unknown-neutral plan never emits an empty wire member.
func NewResponsesEffort(level string) (ReasoningIntent, bool) {
	if level == "" {
		return ReasoningIntent{}, false
	}
	return ReasoningIntent{present: true, level: level, origin: ResponsesEffortOrigin}, true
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
func (r ReasoningIntent) Origin() string { return r.origin.Path() }
