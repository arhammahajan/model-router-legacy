// Streaming pipeline tests: source-terminal discipline, single error
// finalization, backpressure, no reads past terminal.
//
// Every error path (frame read, decode, lifecycle, Close) shares one
// fail() with at-most-once Abort; encode (write) failures return with
// no Abort and no further reads. Fake decoders/encoders count calls to
// prove the pipeline never reads past a valid terminal and never
// duplicates errors.
package protocol

import (
	"bytes"
	"errors"
	"io"
	"strings"
	"testing"
)

type fakeStreamDecoder struct {
	frames [][]ResponseEvent
	calls  int
	closed bool
	// closeErr, if set, fails Close (trailing-state validation).
	closeErr *RouterError
	// tail events returned by Close.
	tail []ResponseEvent
	// terminalSeen tracks whether the decoder observed its own
	// terminal; Close without a terminal is truncation.
	terminalSeen bool
}

func (f *fakeStreamDecoder) DecodeFrame(frame Frame) ([]ResponseEvent, *RouterError) {
	if f.calls >= len(f.frames) {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "unexpected frame"}
	}
	evs := f.frames[f.calls]
	f.calls++
	for _, ev := range evs {
		if _, ok := ev.(CompletionEvent); ok {
			f.terminalSeen = true
		}
	}
	return evs, nil
}

func (f *fakeStreamDecoder) Close() ([]ResponseEvent, *RouterError) {
	f.closed = true
	if f.closeErr != nil {
		return nil, f.closeErr
	}
	if !f.terminalSeen {
		return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream ended without completion"}
	}
	return f.tail, nil
}

type bufferEncoder struct {
	events    []ResponseEvent
	committed bool
	aborts    int
	// failOn, if > 0, fails the Encode call with that 1-based event
	// count to simulate a downstream write failure.
	failOn int
}

func (f *bufferEncoder) Encode(w io.Writer, flush func(), ev ResponseEvent) *RouterError {
	f.events = append(f.events, ev)
	f.committed = true
	if f.failOn > 0 && len(f.events) == f.failOn {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	return nil
}

func (f *bufferEncoder) Committed() bool { return f.committed }
func (f *bufferEncoder) Abort(w io.Writer, flush func()) {
	f.aborts++
}

func TestResponseIRTranslateStreamPipeline(t *testing.T) {
	lim := testRespLimits()
	complete, _ := NewCompletionEvent(mustFinish(t, FinishStop))
	start := ResponseStart{ID: "r1", Model: "m", Source: DialectChat}
	bs, _ := NewBlockOpen("t0", BlockText, "", "")
	usage := UsageEvent{Usage: mustTerminalUsage(t, 5, 2)}
	dec := &fakeStreamDecoder{frames: [][]ResponseEvent{
		{start, bs},
		{TextFragment{Item: "t0", Text: "hello"}, BlockClose{Item: "t0"}},
		{usage, complete},
	}}
	enc := &bufferEncoder{}
	var out bytes.Buffer
	raw := "data: f1\n\ndata: f2\n\ndata: f3\n\n"
	rerr := TranslateStream(strings.NewReader(raw), dec, enc, &out, nil, lim, DialectChat)
	if rerr != nil {
		t.Fatalf("TranslateStream: %v", rerr)
	}
	if len(enc.events) != 6 {
		t.Fatalf("events forwarded = %d, want 6", len(enc.events))
	}
	if !dec.closed {
		t.Error("decoder Close not called at source terminal")
	}
	if enc.aborts != 0 {
		t.Error("Abort called on the success path")
	}
}

func TestResponseIRTranslateStreamStopsAtTerminal(t *testing.T) {
	lim := testRespLimits()
	complete, _ := NewCompletionEvent(mustFinish(t, FinishStop))
	start := ResponseStart{ID: "r1", Model: "m", Source: DialectChat}
	bs, _ := NewBlockOpen("t0", BlockText, "", "")
	usage := UsageEvent{Usage: mustTerminalUsage(t, 5, 2)}
	// The decoder reports completion on the FIRST frame. The pipeline
	// must not read again: a completion followed by additional reads
	// would hang (root blocker 4). Trailing bytes belong to the next
	// generation and stay unread.
	dec := &fakeStreamDecoder{frames: [][]ResponseEvent{
		{start, bs, TextFragment{Item: "t0", Text: "hi"}, BlockClose{Item: "t0"}, usage, complete},
	}}
	enc := &bufferEncoder{}
	var out bytes.Buffer
	raw := "data: only-frame-needed\n\ntrailing-bytes-belong-to-next-generation"
	rerr := TranslateStream(strings.NewReader(raw), dec, enc, &out, nil, lim, DialectChat)
	if rerr != nil {
		t.Fatalf("TranslateStream: %v", rerr)
	}
	if dec.calls != 1 {
		t.Fatalf("DecodeFrame calls = %d, want 1 (no read past terminal)", dec.calls)
	}
	if !dec.closed {
		t.Error("decoder Close not called after terminal")
	}
}

func TestResponseIRTranslateStreamDecodeError(t *testing.T) {
	lim := testRespLimits()
	// Decode error after commit: exactly one Abort.
	badDec := &failDecoder{}
	enc := &bufferEncoder{}
	var out bytes.Buffer
	rerr := TranslateStream(strings.NewReader("data: f1\n\ndata: f2\n\n"), badDec, enc, &out, nil, lim, DialectChat)
	if rerr == nil {
		t.Fatal("decode error swallowed")
	}
	if !enc.committed || enc.aborts != 1 {
		t.Fatalf("post-commit decode error: committed=%v aborts=%d, want exactly one Abort", enc.committed, enc.aborts)
	}
}

func TestResponseIRTranslateStreamTruncation(t *testing.T) {
	lim := testRespLimits()
	// Frame error (truncation: EOF before terminal) after commit:
	// exactly one Abort, no duplicate error.
	dec := &fakeStreamDecoder{frames: [][]ResponseEvent{
		{ResponseStart{ID: "r1", Model: "m", Source: DialectChat}},
	}}
	enc := &bufferEncoder{}
	var out bytes.Buffer
	rerr := TranslateStream(strings.NewReader("data: f1\n\n"), dec, enc, &out, nil, lim, DialectChat)
	if rerr == nil {
		t.Fatal("truncation swallowed")
	}
	if enc.aborts != 1 {
		t.Fatalf("post-commit truncation: aborts=%d, want 1", enc.aborts)
	}

	// Frame error before commit: no Abort (pre-commit failure maps to
	// an HTTP error, never an in-band abort).
	dec3 := &fakeStreamDecoder{}
	enc3 := &bufferEncoder{}
	var out3 bytes.Buffer
	rerr = TranslateStream(strings.NewReader(""), dec3, enc3, &out3, nil, lim, DialectChat)
	if rerr == nil {
		t.Fatal("empty-stream truncation swallowed")
	}
	if enc3.aborts != 0 {
		t.Fatalf("pre-commit truncation aborted: aborts=%d", enc3.aborts)
	}
}

func TestResponseIRTranslateStreamWriteFailure(t *testing.T) {
	lim := testRespLimits()
	// Encode (write) failure: NO Abort, NO further reads. The encoder
	// owns post-write-failure state; an Abort would be a secondary
	// write after a downstream failure.
	complete, _ := NewCompletionEvent(mustFinish(t, FinishStop))
	start := ResponseStart{ID: "r1", Model: "m", Source: DialectChat}
	bs, _ := NewBlockOpen("t0", BlockText, "", "")
	usage := UsageEvent{Usage: mustTerminalUsage(t, 5, 2)}
	dec := &fakeStreamDecoder{frames: [][]ResponseEvent{
		{start, bs},
		{TextFragment{Item: "t0", Text: "hello"}, BlockClose{Item: "t0"}},
		{usage, complete},
	}}
	enc := &bufferEncoder{failOn: 2}
	var out bytes.Buffer
	rerr := TranslateStream(strings.NewReader("data: f1\n\ndata: f2\n\ndata: f3\n\n"), dec, enc, &out, nil, lim, DialectChat)
	if rerr == nil {
		t.Fatal("write failure swallowed")
	}
	if enc.aborts != 0 {
		t.Fatalf("Abort after write failure: aborts=%d (secondary write)", enc.aborts)
	}
	// Frame 1 decodes to two events; the write fails on the second.
	// The pipeline must return without reading frame 2.
	if dec.calls != 1 {
		t.Fatalf("reads continued past write failure: DecodeFrame calls=%d", dec.calls)
	}
}

func TestResponseIRTranslateStreamCloseError(t *testing.T) {
	lim := testRespLimits()
	// Close error after terminal: exactly one Abort.
	complete, _ := NewCompletionEvent(mustFinish(t, FinishStop))
	start := ResponseStart{ID: "r1", Model: "m", Source: DialectChat}
	bs, _ := NewBlockOpen("t0", BlockText, "", "")
	usage := UsageEvent{Usage: mustTerminalUsage(t, 5, 2)}
	dec := &fakeStreamDecoder{
		frames:   [][]ResponseEvent{{start, bs, TextFragment{Item: "t0", Text: "hi"}, BlockClose{Item: "t0"}, usage, complete}},
		closeErr: &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream ended without completion"},
	}
	enc := &bufferEncoder{}
	var out bytes.Buffer
	rerr := TranslateStream(strings.NewReader("data: f1\n\n"), dec, enc, &out, nil, lim, DialectChat)
	if rerr == nil {
		t.Fatal("Close error swallowed")
	}
	if enc.aborts != 1 {
		t.Fatalf("post-commit Close error: aborts=%d, want 1", enc.aborts)
	}
}

func TestResponseIRTranslateStreamOrderViolation(t *testing.T) {
	lim := testRespLimits()
	// Source-order violation (duplicate start) after commit: fail
	// path, exactly one Abort, never a duplicate error.
	start := ResponseStart{ID: "r1", Model: "m", Source: DialectChat}
	dec := &fakeStreamDecoder{frames: [][]ResponseEvent{
		{start},
		{start},
	}}
	enc := &bufferEncoder{}
	var out bytes.Buffer
	rerr := TranslateStream(strings.NewReader("data: f1\n\ndata: f2\n\n"), dec, enc, &out, nil, lim, DialectChat)
	if rerr == nil {
		t.Fatal("order violation swallowed")
	}
	if enc.aborts != 1 {
		t.Fatalf("post-commit order violation: aborts=%d, want 1", enc.aborts)
	}
}

// failDecoder commits one event, then fails the next DecodeFrame.
type failDecoder struct {
	n int
}

func (f *failDecoder) DecodeFrame(frame Frame) ([]ResponseEvent, *RouterError) {
	f.n++
	if f.n == 1 {
		return []ResponseEvent{ResponseStart{ID: "r1", Model: "m", Source: DialectChat}}, nil
	}
	return nil, &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream sent an unrepresentable event"}
}

func (f *failDecoder) Close() ([]ResponseEvent, *RouterError) { return nil, nil }

// errWriter fails all writes: proves no secondary write follows.
type errWriter struct{ writes int }

func (w *errWriter) Write(p []byte) (int, error) {
	w.writes++
	return 0, errors.New("downstream write failed")
}

func TestResponseIRTranslateStreamWriteFailureNoExtraWrite(t *testing.T) {
	lim := testRespLimits()
	start := ResponseStart{ID: "r1", Model: "m", Source: DialectChat}
	dec := &fakeStreamDecoder{frames: [][]ResponseEvent{{start}}}
	we := &writeEncoder{}
	w := &errWriter{}
	rerr := TranslateStream(strings.NewReader("data: f1\n\n"), dec, we, w, nil, lim, DialectChat)
	if rerr == nil {
		t.Fatal("write failure swallowed")
	}
	if w.writes != 1 {
		t.Fatalf("writes=%d, want exactly 1 (no secondary write after failure)", w.writes)
	}
	if dec.calls != 1 {
		t.Fatalf("DecodeFrame calls=%d after write failure, want no further reads", dec.calls)
	}
	if we.aborts != 0 {
		t.Fatalf("Abort after write failure: aborts=%d", we.aborts)
	}
}

type writeEncoder struct {
	committed bool
	aborts    int
}

func (e *writeEncoder) Encode(w io.Writer, flush func(), ev ResponseEvent) *RouterError {
	if _, err := w.Write([]byte("chunk")); err != nil {
		return &RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"}
	}
	e.committed = true
	return nil
}

func (e *writeEncoder) Committed() bool { return e.committed }
func (e *writeEncoder) Abort(w io.Writer, flush func()) {
	e.aborts++
}
