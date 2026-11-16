// Canonical Response IR: the single streaming pipeline.
//
// TranslateStream replaces the per-pair translator loops with one
// bridge: the source decoder, the shared lifecycle validator, and the
// destination encoder stay independent (decoder state, validation, and
// downstream commitment never share variables).
//
// Backpressure: each framed unit is read, decoded, validated, encoded,
// and flushed before the next unit is read; retained bytes live only
// in a target-owned TerminalBuffer (or nothing at all for incremental
// encoders). No goroutines; a downstream write failure or failed
// validation stops upstream reads immediately with no replay.
//
// Terminal discipline (root blocker 4): the pipeline stops reading as
// soon as the lifecycle observes the SOURCE terminal (CompletionEvent
// or FailureEvent). There is no read past a valid terminal, so a
// completion followed by additional reads cannot hang: the decoder's
// Close validates trailing state without reading further (for a future
// JSON-array source adapter, consuming the closing bracket is source
// framing inside Close, not a pipeline read).
//
// Error finalization is single and consistent across ALL paths: one
// fail() helper aborts in-band exactly once when (and only when)
// downstream output was already committed, then returns the original
// error. In particular:
//   - frame-read, decode, lifecycle, and Close errors share the fail
//     path (no path returns without considering post-commit Abort);
//   - encode errors return directly with NO Abort and NO further
//     reads: the encoder owns post-write-failure state, and an Abort
//     after a failed write would be a secondary write;
//   - Abort is called at most once per stream.
package protocol

import (
	"io"
)

// StreamDecoder decodes one typed frame at a time into semantic events.
// It owns only upstream source state (protocol position, event/type
// coherence, partial identities, running counters); it performs no
// downstream writes and enforces no destination policy. Event/type
// coherence checks (Anthropic envelope-type equality, Responses
// event/body coherence, Chat [DONE] handling, Gemini data-only frames)
// live here, per source contract.
type StreamDecoder interface {
	DecodeFrame(frame Frame) ([]ResponseEvent, *RouterError)
	// Close validates the terminal state after the source terminal and
	// returns any trailing events (terminal usage, completion). It
	// performs no upstream reads for SSE sources. Calling Close
	// without a preceding source terminal is a truncation error.
	// After a decoder-emitted FailureEvent, Close must succeed
	// without further events (the decoder already finalized).
	Close() ([]ResponseEvent, *RouterError)
}

// EventEncoder encodes semantic events into one destination dialect.
// It owns only downstream state (commitment, block index mapping,
// framing); it performs no upstream reads and no source validation.
// Encode must be called with lifecycle-validated events in order.
// A target whose terminal envelope needs complete content keeps its
// own TerminalBuffer; the pipeline never retains on its behalf.
type EventEncoder interface {
	Encode(w io.Writer, flush func(), ev ResponseEvent) *RouterError
	// Committed reports whether downstream headers/first bytes were
	// committed. The pipeline uses it to choose the failure path:
	// pre-commit failures become HTTP errors, post-commit failures
	// become in-band errors with no success marker.
	Committed() bool
	// Abort reports an in-band failure after commitment, or is a no-op
	// before commitment. It never emits a success terminal, and it
	// must be safe to call at most once per stream.
	Abort(w io.Writer, flush func())
}

// TranslateStream is the single streaming pipeline: read a frame,
// decode it, validate lifecycle order, encode each event, flush, and
// repeat until the source terminal. No whole-generation buffering
// beyond what the target encoder retains in its own TerminalBuffer,
// and no dry-run encode: one plan, one encode.
func TranslateStream(r io.Reader, dec StreamDecoder, enc EventEncoder, w io.Writer, flush func(), lim Limits, source Dialect) *RouterError {
	lifecycle := NewResponseLifecycle(lim, source)
	frames := NewSSEFrameReader(r, lim)
	aborted := false
	fail := func(rerr *RouterError) *RouterError {
		if enc.Committed() && !aborted {
			aborted = true
			enc.Abort(w, flush)
		}
		return rerr
	}
	// feed validates then encodes each event in order. It reports
	// whether a failure came from the encoder (downstream write
	// path: no Abort, no further reads) or from lifecycle validation
	// (fail path: Abort if committed).
	feed := func(evs []ResponseEvent) (rerr *RouterError, fromEncode bool) {
		for _, ev := range evs {
			if rerr := lifecycle.Observe(ev); rerr != nil {
				return rerr, false
			}
			if rerr := enc.Encode(w, flush, ev); rerr != nil {
				return rerr, true
			}
		}
		return nil, false
	}
	for {
		// Never read past the source terminal: a valid completion
		// ends upstream consumption immediately.
		if lifecycle.Completed() {
			tail, rerr := dec.Close()
			if rerr != nil {
				return fail(rerr)
			}
			if rerr, fromEncode := feed(tail); rerr != nil {
				if fromEncode {
					return rerr
				}
				return fail(rerr)
			}
			return nil
		}
		frame, rerr := frames.Next()
		if rerr != nil {
			return fail(rerr)
		}
		evs, rerr := dec.DecodeFrame(frame)
		if rerr != nil {
			return fail(rerr)
		}
		if rerr, fromEncode := feed(evs); rerr != nil {
			if fromEncode {
				return rerr
			}
			return fail(rerr)
		}
	}
}
