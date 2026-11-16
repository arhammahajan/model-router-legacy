// Array delivery regression: the shared JSONArrayFrameReader must deliver
// each complete object immediately and gate success on the explicit bare
// `]` close, so truncation can never emit a downstream terminal.
package protocol

import (
	"bytes"
	"io"
	"strings"
	"testing"
)

type arrayDeliverDecoder struct {
	started bool
	elems   int
	usage   ResponseUsage
	done    bool
}

func (d *arrayDeliverDecoder) DecodeFrame(frame Frame) ([]ResponseEvent, *RouterError) {
	var evs []ResponseEvent
	if !d.started {
		d.started = true
		var rerr *RouterError
		d.usage, rerr = NewTerminalUsage(DialectGemini, 5, 2, 7)
		if rerr != nil {
			return nil, rerr
		}
		evs = append(evs, ResponseStart{ID: "r1", Model: "m", Source: DialectGemini})
	}
	if frame.Data != "" {
		d.elems++
	}
	if frame.Closed {
		if frame.Data != "" {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"}
		}
		if d.elems == 0 {
			return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream ended without completion"}
		}
		d.done = true
		fin, rerr := NewFinish(FinishStop, "STOP")
		if rerr != nil {
			return nil, rerr
		}
		complete, rerr := NewCompletionEvent(fin)
		if rerr != nil {
			return nil, rerr
		}
		evs = append(evs, UsageEvent{Usage: d.usage}, complete)
	}
	return evs, nil
}

func (d *arrayDeliverDecoder) Close() ([]ResponseEvent, *RouterError) {
	if !d.done {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream ended without completion"}
	}
	return nil, nil
}

type arrayDeliverEncoder struct {
	events    []ResponseEvent
	committed bool
	aborts    int
}

func (e *arrayDeliverEncoder) Encode(w io.Writer, flush func(), ev ResponseEvent) *EncodeError {
	e.events = append(e.events, ev)
	e.committed = true
	return nil
}

func (e *arrayDeliverEncoder) Committed() bool { return e.committed }
func (e *arrayDeliverEncoder) Abort(w io.Writer, flush func()) {
	e.aborts++
}

func TestResponseIRArrayDeliverySuccessNeedsClose(t *testing.T) {
	lim := testRespLimits()
	frames := NewJSONArrayFrameReader(strings.NewReader(`[{"a":1},{"b":2}]`), lim)
	dec := &arrayDeliverDecoder{}
	enc := &arrayDeliverEncoder{}
	var out bytes.Buffer
	if rerr := TranslateStream(frames, dec, enc, &out, nil, lim, DialectGemini); rerr != nil {
		t.Fatalf("array success: %v", rerr)
	}
	if !hasCompletion(enc.events) {
		t.Fatalf("array success emitted no terminal: %+v", enc.events)
	}
	if enc.aborts != 0 {
		t.Fatalf("success path aborted: %d", enc.aborts)
	}
}

func TestResponseIRArrayDeliveryTruncationNoTerminal(t *testing.T) {
	lim := testRespLimits()
	// Missing `]`: framing truncates before any terminal is encoded.
	frames := NewJSONArrayFrameReader(strings.NewReader(`[{"a":1},`), lim)
	dec := &arrayDeliverDecoder{}
	enc := &arrayDeliverEncoder{}
	var out bytes.Buffer
	if rerr := TranslateStream(frames, dec, enc, &out, nil, lim, DialectGemini); rerr == nil {
		t.Fatal("array truncation swallowed")
	}
	if hasCompletion(enc.events) {
		t.Fatalf("truncated array emitted downstream terminal: %+v", enc.events)
	}
	if enc.aborts != 1 {
		t.Fatalf("truncation after commit: aborts=%d, want 1", enc.aborts)
	}
}
