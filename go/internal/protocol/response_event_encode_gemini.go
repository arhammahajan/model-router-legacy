// Shared Gemini target stream encoder: semantic events -> Gemini SSE /
// incremental JSON array.
//
// This encoder is source-neutral: it consumes only lifecycle-validated
// semantic events (never source JSON, never a pair translator, never a
// Chat JSON intermediate, never a map semantic IR) and renders one
// Gemini GenerateContentResponse per downstream frame. Both Chat-upstream
// translators (SSE in chat_to_gemini_stream.go, incremental JSON array in
// chat_to_gemini_stream_array.go) select it through TranslateStream with
// NewChatStreamDecoder.
//
// Event/state contract:
//
//   - Pre-commit silence: ResponseStart, BlockOpen, BlockClose and
//     UsageEvent emit zero bytes. No start/role Gemini frames are
//     invented; downstream commitment happens on the first text or
//     terminal frame only.
//   - Text is immediate: TextFragment renders one Gemini object carrying
//     the text part and flushes, with no retention.
//   - Tool arguments buffer ONLY as needed for one complete Gemini
//     functionCall object, in the target-owned TerminalBuffer under the
//     inherited bounds (MaxArgsChars per call, MaxStreamArgsChars
//     aggregate, MaxToolCalls calls). Empty source-absent arguments
//     render as exact "{}" bytes; validated objects keep exact bigint
//     literals; opaque call IDs echo verbatim.
//   - Terminal assembly: CompletionEvent renders the single terminal
//     object with the complete functionCall parts in reviewed logical
//     (SourceIndex) order, the mapped finishReason and the authoritative
//     usageMetadata. MalformedToolEvent is ordinary malformed-call
//     provenance: the call is suppressed and the terminal carries the
//     native MALFORMED_FUNCTION_CALL finish (no STOP, no fabricated
//     functionCall); valid peers are kept. Accounting and finish reuse
//     the shared source-provenance target policy (CheckRepresentable,
//     geminiResponseFinish, geminiResponseUsage, EncodeGeminiResponse),
//     never a second copy.
//   - Failure ownership: Abort marks the stream failed and stops success,
//     but emits NOTHING itself. The server committer
//     (copyGeminiDownstream) owns the single sanitized post-commit error
//     frame; an Abort-side write would duplicate it. Write failures are
//     sticky EncodeErrors: no extra writes, no further reads, no Abort.
package protocol

import (
	"bytes"
	"encoding/json"
	"io"
	"sort"
)

// GeminiEventEncoder encodes validated response events into one Gemini
// downstream framing: SSE data frames (sse=true, no [DONE] marker) or
// one incrementally written JSON array (sse=false: `[` on the first
// element, `,\r\n` separators, `]` only after a valid terminal).
// One instance serves one generation; translators create a fresh
// encoder per Translate call.
type GeminiEventEncoder struct {
	publicModel string
	lim         Limits
	sse         bool

	committed bool
	failed    bool
	wroteAny  bool
	done      bool

	respID string
	hasID  bool
	model  string
	source Dialect

	order []ItemID
	tools map[ItemID]*geminiStreamTool

	buf *TerminalBuffer

	malformed int

	usage  *ResponseUsage
	finish *Finish
}

// geminiStreamTool is the encoder's per-tool identity record. Argument
// bytes live in the TerminalBuffer, never here.
type geminiStreamTool struct {
	call      CallID
	name      string
	index     *int
	malformed bool
}

// NewGeminiEventEncoder creates the Gemini target encoder for one
// generation. publicModel stamps modelVersion on every emitted object;
// lim bounds every encoded frame/element prewrite; sse selects the
// downstream framing.
func NewGeminiEventEncoder(publicModel string, lim Limits, sse bool) *GeminiEventEncoder {
	return &GeminiEventEncoder{
		publicModel: publicModel,
		lim:         lim,
		sse:         sse,
		tools:       map[ItemID]*geminiStreamTool{},
		buf:         NewTerminalBuffer(lim),
	}
}

// Committed reports whether any downstream frame was written.
func (e *GeminiEventEncoder) Committed() bool { return e.committed }

// Abort marks the stream failed and stops success. It emits nothing:
// the server committer owns the single post-commit error frame, so an
// Abort-side write would duplicate it.
func (e *GeminiEventEncoder) Abort(w io.Writer, flush func()) { e.failed = true }

func geminiEncodeSemantic(rerr *RouterError) *EncodeError {
	return &EncodeError{Err: rerr, WriteFailed: false}
}

func geminiEncodeWriteFailed(rerr *RouterError) *EncodeError {
	return &EncodeError{Err: rerr, WriteFailed: true}
}

// Encode renders one lifecycle-validated event into the Gemini
// downstream. Events arrive in pipeline order; FailureEvent never
// arrives here (the pipeline finalizes it through Abort only).
func (e *GeminiEventEncoder) Encode(w io.Writer, flush func(), ev ResponseEvent) *EncodeError {
	if e.failed {
		return geminiEncodeWriteFailed(&RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"})
	}
	switch v := ev.(type) {
	case ResponseStart:
		if e.hasID {
			return geminiEncodeSemantic(&RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream sent a duplicate response start"})
		}
		e.respID, e.hasID, e.model, e.source = string(v.ID), true, v.Model, v.Source
		return nil
	case ResponseModelEvent:
		return e.encodeModel(v)
	case BlockOpen:
		return e.onBlockOpen(v)
	case TextFragment:
		return e.onText(w, flush, v)
	case ArgsFragment:
		if rerr := e.buf.ObserveArgs(v.Item, v.Fragment); rerr != nil {
			return geminiEncodeSemantic(rerr)
		}
		return nil
	case MalformedToolEvent:
		tool, ok := e.tools[v.Item]
		if !ok {
			return geminiEncodeSemantic(&RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream sent a delta for a closed or unopened block"})
		}
		if !tool.malformed {
			tool.malformed = true
			e.malformed++
		}
		return nil
	case BlockClose:
		return nil
	case UsageEvent:
		if v.Terminal() {
			usage := v.Usage
			e.usage = &usage
		}
		return nil
	case CompletionEvent:
		return e.onCompletion(w, flush, v)
	default:
		return geminiEncodeSemantic(&RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream sent an unknown response event"})
	}
}

// encodeModel consumes the typed provider-model report metadata-only:
// it updates the actual upstream model for the terminal policy
// summary and writes zero downstream bytes, leaving the echoed
// responseId and the public modelVersion alias untouched.
func (e *GeminiEventEncoder) encodeModel(v ResponseModelEvent) *EncodeError {
	if !e.hasID {
		return geminiEncodeSemantic(&RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream sent content before the response start"})
	}
	if e.done {
		return geminiEncodeSemantic(&RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream sent events after completion"})
	}
	if v.Model == "" {
		return geminiEncodeSemantic(&RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream returned an invalid response"})
	}
	if e.model == "" {
		e.model = v.Model
		return nil
	}
	if e.model != v.Model {
		return geminiEncodeSemantic(&RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream changed its response identity"})
	}
	return nil
}

func (e *GeminiEventEncoder) onBlockOpen(v BlockOpen) *EncodeError {
	if _, dup := e.tools[v.Item]; dup {
		return geminiEncodeSemantic(&RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream opened a duplicate response block"})
	}
	switch v.Kind {
	case BlockText:
		e.order = append(e.order, v.Item)
		return nil
	case BlockRefusal:
		// Gemini has no refusal form; folding refusal into text would
		// misreport the generation, so fail closed like the complete
		// row gate (CheckRepresentable refuses refusal for Gemini).
		return geminiEncodeSemantic(&RouterError{Status: 502, Code: CodeUpstreamBad,
			Msg: "Upstream response feature \"response.choices[0].message.refusal\" has no Gemini representation"})
	case BlockTool:
		var index *int
		if v.SourceIndex != nil {
			// Snapshot the typed logical position; opaque ItemIDs are
			// never reparsed for ordering.
			idx := *v.SourceIndex
			index = &idx
		}
		e.tools[v.Item] = &geminiStreamTool{call: v.Call, name: v.Name, index: index}
		e.order = append(e.order, v.Item)
		return nil
	default:
		return geminiEncodeSemantic(&RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream response block has no representation"})
	}
}

func (e *GeminiEventEncoder) onText(w io.Writer, flush func(), v TextFragment) *EncodeError {
	if v.Text == "" {
		return nil
	}
	return e.writeObject(w, flush, e.textPayload(v.Text))
}

// textPayload renders one non-terminal Gemini response object carrying
// text parts, byte-identical in shape to the terminal minus
// finishReason and usageMetadata.
func (e *GeminiEventEncoder) textPayload(text string) map[string]any {
	candidate := map[string]any{
		"content": map[string]any{"role": "model", "parts": []any{map[string]any{"text": text}}},
		"index":   0,
	}
	out := map[string]any{
		"candidates":   []any{candidate},
		"modelVersion": e.publicModel,
	}
	if e.hasID {
		out["responseId"] = e.respID
	}
	return out
}

func (e *GeminiEventEncoder) onCompletion(w io.Writer, flush func(), v CompletionEvent) *EncodeError {
	if e.done {
		return geminiEncodeSemantic(&RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream sent events after completion"})
	}
	if e.usage == nil {
		return geminiEncodeSemantic(&RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Upstream stream ended without authoritative usage"})
	}
	finish := v.Finish
	e.finish = &finish
	resp, rerr := e.terminalResponse()
	if rerr != nil {
		return geminiEncodeSemantic(rerr)
	}
	data, rerr := EncodeGeminiResponse(resp, e.publicModel)
	if rerr != nil {
		return geminiEncodeSemantic(rerr)
	}
	if eerr := e.writeRaw(w, flush, data); eerr != nil {
		return eerr
	}
	if !e.sse {
		if _, err := w.Write([]byte("]")); err != nil {
			e.failed = true
			return geminiEncodeWriteFailed(&RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"})
		}
		if flush != nil {
			flush()
		}
	}
	e.done = true
	return nil
}

// terminalResponse assembles the canonical Response for the shared
// target gate: complete tool calls only, in reviewed logical
// (SourceIndex) order, with malformed-call provenance counted for the
// Gemini MALFORMED_FUNCTION_CALL rendering. Malformed calls are
// suppressed here, never rendered.
func (e *GeminiEventEncoder) terminalResponse() (Response, *RouterError) {
	ordered := make([]ItemID, 0, len(e.tools))
	for _, item := range e.order {
		if _, ok := e.tools[item]; ok {
			ordered = append(ordered, item)
		}
	}
	sort.SliceStable(ordered, func(i, j int) bool {
		ai, aj := e.tools[ordered[i]].index, e.tools[ordered[j]].index
		if ai == nil || aj == nil {
			// Indexed sources always carry an index; unindexed tools
			// keep arrival order rather than guessing.
			return aj != nil
		}
		return *ai < *aj
	})
	var items []ResponseItem
	for _, item := range ordered {
		tool := e.tools[item]
		if tool.malformed {
			continue
		}
		args, rerr := e.buf.ArgsResult(item)
		if rerr != nil {
			return Response{}, rerr
		}
		call, rerr := NewToolCallItem(item, tool.call, tool.name, args)
		if rerr != nil {
			return Response{}, rerr
		}
		items = append(items, call)
	}
	resp, rerr := NewResponse(ResponseID(e.respID), e.model, e.source, items, *e.usage, *e.finish)
	if rerr != nil {
		return Response{}, rerr
	}
	resp.MalformedTools = e.malformed
	return resp, nil
}

// writeObject marshals one downstream element and writes it with its
// framing prefix, bounded prewrite. Full encoded frames/elements never
// exceed MaxFrameBytes; oversize elements fail before any write.
func (e *GeminiEventEncoder) writeObject(w io.Writer, flush func(), payload map[string]any) *EncodeError {
	data, err := json.Marshal(payload)
	if err != nil {
		return geminiEncodeSemantic(&RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode downstream event"})
	}
	return e.writeRaw(w, flush, data)
}

func (e *GeminiEventEncoder) writeRaw(w io.Writer, flush func(), data []byte) *EncodeError {
	var prefix, suffix []byte
	if e.sse {
		prefix = []byte("data: ")
		suffix = []byte("\n\n")
	} else if !e.wroteAny {
		prefix = []byte("[")
	} else {
		prefix = []byte(",\r\n")
	}
	if len(prefix)+len(data)+len(suffix) > e.lim.MaxFrameBytes {
		return geminiEncodeSemantic(&RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream frame exceeds the size bound"})
	}
	var buf bytes.Buffer
	buf.Write(prefix)
	buf.Write(data)
	buf.Write(suffix)
	if _, err := w.Write(buf.Bytes()); err != nil {
		e.failed = true
		return geminiEncodeWriteFailed(&RouterError{Status: 502, Code: CodeUpstreamBad, Msg: "Downstream write failed"})
	}
	if flush != nil {
		flush()
	}
	e.committed = true
	e.wroteAny = true
	return nil
}
