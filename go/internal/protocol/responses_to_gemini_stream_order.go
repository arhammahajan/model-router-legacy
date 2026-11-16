// Responses output ordering shared by Gemini SSE and JSON-array writers.
package protocol

import (
	"bytes"
	"encoding/json"
	"sort"
)

// markEmitted records that output_index idx has flushed downstream.
func (s *r2gStream) markEmitted(idx int) {
	if !s.hasEmitted || idx > s.maxEmitted {
		s.maxEmitted = idx
		s.hasEmitted = true
	}
}

// sortedR2GIndices returns block output indices in ascending order.
func (s *r2gStream) sortedR2GIndices() []int {
	indices := make([]int, 0, len(s.blocks))
	for idx := range s.blocks {
		indices = append(indices, idx)
	}
	sort.Ints(indices)
	return indices
}

// r2gToolPart renders one validated tool block as a Gemini functionCall part.
// The caller must have verified argsDone/itemDone consistency; malformed or
// already-emitted blocks never reach here.
func (s *r2gStream) r2gToolPart(b *r2gBlock, compacted []byte) map[string]any {
	args := json.RawMessage("{}")
	if compacted != nil {
		args = json.RawMessage(compacted)
	}
	call := map[string]any{"name": b.name, "args": args}
	if b.callID != "" {
		call["id"] = b.callID
	}
	return map[string]any{"functionCall": call}
}

// tryEmitReadyTools emits completed tools whose barrier has cleared: every
// preceding output_index block (any kind) is item-done. Ready tools emit
// together in ascending index order. A preceding open item blocks all later
// tools; a malformed (omitted) but closed tool never blocks. Emitted blocks
// are marked to enforce the no-regression watermark.
func (s *r2gStream) tryEmitReadyTools() []any {
	var out []any
	for _, idx := range s.sortedR2GIndices() {
		b := s.blocks[idx]
		if b == nil {
			// Nil hole cannot happen (duplicate/add guards), but never panic:
			// treat as a closed barrier gap and keep scanning.
			continue
		}
		if !b.itemDone {
			// This open item blocks itself and every higher index.
			break
		}
		if b.kind != "tool" {
			continue
		}
		if b.malformed || b.emitted {
			continue
		}
		// Item-done carries the full validated args in pendingCompact when
		// present; otherwise fall back to accumulated fragments (empty
		// defaults to "{}"). Hold only when neither source has produced
		// args and no pending compact exists.
		compacted := b.pendingCompact
		if compacted == nil {
			// Fall back to accumulated fragments compacted under bound.
			// json.Compact never expands, so the prechecked bound holds.
			raw := b.args.String()
			if raw == "" {
				raw = "{}"
			}
			var buf bytes.Buffer
			if err := json.Compact(&buf, []byte(raw)); err != nil {
				continue
			}
			compacted = append([]byte(nil), buf.Bytes()...)
		}
		out = append(out, s.r2gToolPart(b, compacted))
		b.emitted = true
		s.markEmitted(idx)
	}
	return out
}

// lowerBlocksText reports whether a delta would cross an unfinished lower
// output item. Partially emitted text still blocks: later deltas for it
// must precede every part of the higher item. Closed malformed tools are
// omitted and do not block.
func (s *r2gStream) lowerBlocksText(idx int) bool {
	for j, b := range s.blocks {
		if j >= idx {
			continue
		}
		if !b.itemDone || (b.kind == "tool" && !b.emitted && !b.malformed) {
			return true
		}
	}
	return false
}
