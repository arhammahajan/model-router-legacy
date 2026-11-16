#!/usr/bin/env python3
"""Unit tests for the conformance runner's SSE assertions (stdlib only).

Covers the parser properties the external cases depend on: framing is
recognized only at line starts (never inside JSON text), fragmented
multi-line framing is handled, and the identity/sequence relationships
reject duplication, reordering and substitution. These tests assert
checker behavior, not the shape of any single helper body.

Run: python3 -m unittest test_run -v   (from go/conformance/)
"""
from __future__ import annotations

import json
import unittest

import run as runner


def frame(event, payload):
    body = payload if isinstance(payload, str) else json.dumps(payload)
    head = f"event: {event}\n" if event is not None else ""
    return f"{head}data: {body}\n\n"


def responses_text_stream(text="hello", item="msg_1", call=None):
    """Canonical Responses text lifecycle with strict 0..n sequence numbers."""
    base = {"id": "resp_1", "object": "response", "status": "in_progress",
            "model": "m", "output": []}
    events = [
        ("response.created", {"type": "response.created", "response": base}),
        ("response.in_progress", {"type": "response.in_progress", "response": base}),
        ("response.output_item.added",
         {"type": "response.output_item.added", "output_index": 0,
          "item": {"id": item, "type": "message", "status": "in_progress"}}),
        ("response.content_part.added",
         {"type": "response.content_part.added", "item_id": item, "output_index": 0,
          "content_index": 0, "part": {"type": "output_text", "text": ""}}),
        ("response.output_text.delta",
         {"type": "response.output_text.delta", "item_id": item, "output_index": 0,
          "content_index": 0, "delta": text}),
        ("response.output_text.done",
         {"type": "response.output_text.done", "item_id": item, "output_index": 0,
          "content_index": 0, "text": text}),
        ("response.content_part.done",
         {"type": "response.content_part.done", "item_id": item, "output_index": 0,
          "content_index": 0, "part": {"type": "output_text", "text": text}}),
        ("response.output_item.done",
         {"type": "response.output_item.done", "output_index": 0,
          "item": {"id": item, "type": "message", "status": "completed",
                   "content": [{"type": "output_text", "text": text}]}}),
        ("response.completed",
         {"type": "response.completed",
          "response": {**base, "status": "completed",
                       "output": [{"id": item, "type": "message", "status": "completed",
                                   "content": [{"type": "output_text", "text": text}]}]}}),
    ]
    out = []
    for i, (name, payload) in enumerate(events):
        out.append(frame(name, {**payload, "sequence_number": i}))
    return "".join(out)


def chat_tool_stream(args='{"n":9007199254740993}', chunk_id="chatcmpl-7"):
    base = {"id": chunk_id, "object": "chat.completion.chunk", "created": 1, "model": "m"}
    half = len(args) // 2
    chunks = [
        {**base, "choices": [{"index": 0,
                              "delta": {"role": "assistant"}, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "id": "call_1", "type": "function",
             "function": {"name": "get_time", "arguments": args[:half]}}]},
                              "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": args[half:]}}]},
                              "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {},
                              "finish_reason": "tool_calls"}]},
    ]
    return "".join(frame(None, c) for c in chunks) + "data: [DONE]\n\n"


def anthropic_text_stream(text="hello"):
    start = {"type": "message_start",
             "message": {"id": "msg_1", "type": "message", "role": "assistant",
                         "model": "m", "content": [], "stop_reason": None,
                         "usage": {"input_tokens": 0}}}
    blocks = [
        ("content_block_start",
         {"type": "content_block_start", "index": 0,
          "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta",
         {"type": "content_block_delta", "index": 0,
          "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop",
         {"type": "content_block_stop", "index": 0}),
    ]
    tail = [
        ("message_delta",
         {"type": "message_delta",
          "delta": {"stop_reason": "end_turn"},
          "usage": {"output_tokens": 3}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    events = [("message_start", start)] + blocks + tail
    return "".join(frame(name, payload) for name, payload in events)


class ParseTest(unittest.TestCase):
    def test_event_token_inside_json_text_is_not_framing(self):
        body = ('data: {"type":"output_text","text":"say event: error loudly"}\n\n'
                'data: {"type":"done"}\n\n')
        frames = runner.parse_sse(body)
        self.assertEqual(len(frames), 2)
        self.assertIsNone(frames[0]["event"])
        self.assertIn("event: error", frames[0]["data"])

    def test_colon_comment_and_crlf_and_multi_data(self):
        body = (": upstream comment\r\n"
                "event: response.created\r\n"
                "data: {\"a\":1}\r\n"
                "data: {\"b\":2}\r\n\r\n")
        frames = runner.parse_sse(body)
        self.assertEqual(frames, [{"event": "response.created",
                                   "data": '{"a":1}\n{"b":2}'}])

    def test_single_space_strip_only(self):
        frames = runner.parse_sse("data:  spaced\n\n")
        self.assertEqual(frames[0]["data"], " spaced")

    def test_stray_lines_do_not_create_frames(self):
        frames = runner.parse_sse("garbage line\n\n")
        self.assertEqual(frames, [])

    def test_fragmented_deltas_stay_separate_frames(self):
        body = ('event: response.function_call_arguments.delta\n'
                'data: {"delta":"{\\"n\\":"}\n\n'
                'event: response.function_call_arguments.delta\n'
                'data: {"delta":"9007199254740993}"}\n\n')
        frames = runner.parse_sse(body)
        self.assertEqual([f["event"] for f in frames],
                         ["response.function_call_arguments.delta"] * 2)
        self.assertIn("9007199254740993", frames[1]["data"])


class SequenceTest(unittest.TestCase):
    def test_strict_sequence_accepts_canonical_stream(self):
        frames = runner.parse_sse(responses_text_stream())
        self.assertEqual(runner.check_sse_frames(
            frames, {"sequence_numbers": True}, "client"), [])

    def test_sequence_gap_rejected(self):
        body = responses_text_stream().replace('"sequence_number": 4',
                                               '"sequence_number": 9')
        frames = runner.parse_sse(body)
        failures = runner.check_sse_frames(frames, {"sequence_numbers": True}, "client")
        self.assertTrue(any("sequence_number" in f for f in failures))

    def test_sequence_missing_rejected(self):
        body = responses_text_stream().replace(', "sequence_number": 0}', '}', 1)
        frames = runner.parse_sse(body)
        failures = runner.check_sse_frames(frames, {"sequence_numbers": True}, "client")
        self.assertTrue(any("sequence_number" in f for f in failures))


class ResponsesIntegrityTest(unittest.TestCase):
    def test_canonical_stream_passes(self):
        frames = runner.parse_sse(responses_text_stream())
        self.assertEqual(runner.check_responses_integrity(frames, "client"), [])

    def test_delta_for_unknown_item_rejected(self):
        body = responses_text_stream().replace(
            '"type": "response.output_text.delta", "item_id": "msg_1"',
            '"type": "response.output_text.delta", "item_id": "msg_X"', 1)
        frames = runner.parse_sse(body)
        failures = runner.check_responses_integrity(frames, "client")
        self.assertTrue(any("unknown item" in f for f in failures))

    def test_terminal_duplicating_deltas_rejected(self):
        body = responses_text_stream().replace(
            '"text": "hello", "sequence_number": 5}',
            '"text": "hellohello", "sequence_number": 5}', 1)
        frames = runner.parse_sse(body)
        failures = runner.check_responses_integrity(frames, "client")
        # The doubled done-text no longer equals the single joined delta.
        self.assertTrue(failures)

    def test_terminal_changing_identity_rejected(self):
        body = responses_text_stream().replace('"id": "msg_1", "type": "message", "status": "completed"',
                                               '"id": "msg_2", "type": "message", "status": "completed"')
        frames = runner.parse_sse(body)
        failures = runner.check_responses_integrity(frames, "client")
        self.assertTrue(any("completed" in f for f in failures))

    def test_response_id_must_stay_stable(self):
        body = responses_text_stream().replace('"sequence_number": 8}',
                                               '"sequence_number": 8, "response": {"id": "resp_other"}}', 1)
        frames = runner.parse_sse(body)
        failures = runner.check_responses_integrity(frames, "client")
        self.assertTrue(any("response id changes" in f for f in failures))

    def test_missing_terminal_rejected(self):
        frames = runner.parse_sse(responses_text_stream())
        truncated = [f for f in frames if f["event"] != "response.completed"]
        failures = runner.check_responses_integrity(truncated, "client")
        self.assertTrue(any("response.completed" in f for f in failures))


class ChatIntegrityTest(unittest.TestCase):
    def test_fragmented_tool_args_pass(self):
        frames = runner.parse_sse(chat_tool_stream())
        self.assertEqual(runner.check_chat_integrity(frames, "client"), [])

    def test_changing_chunk_id_rejected(self):
        body = chat_tool_stream().replace("chatcmpl-7", "chatcmpl-8", 1)
        frames = runner.parse_sse(body)
        failures = runner.check_chat_integrity(frames, "client")
        self.assertTrue(any("stable" in f for f in failures))

    def test_missing_done_rejected(self):
        frames = runner.parse_sse(chat_tool_stream())
        failures = runner.check_chat_integrity(frames[:-1], "client")
        self.assertTrue(any("[DONE]" in f for f in failures))

    def test_changing_tool_id_rejected(self):
        body = chat_tool_stream().replace('{"index": 0, "function": {',
                                          '{"index": 0, "id": "call_2", "function": {', 1)
        frames = runner.parse_sse(body)
        failures = runner.check_chat_integrity(frames, "client")
        self.assertTrue(any("tool_call id changed" in f for f in failures))

    def test_truncated_stream_has_no_terminal(self):
        frames = runner.parse_sse(chat_tool_stream()[:200])
        tokens = [runner.sse_token(f) for f in frames]
        self.assertNotIn("[DONE]", tokens)

    def test_joined_tool_args_reassembled(self):
        frames = runner.parse_sse(chat_tool_stream())
        ok = runner.check_chat_integrity(
            frames, "client",
            {"0": '{"n":9007199254740993}'})
        self.assertEqual(ok, [])
        bad = runner.check_chat_integrity(
            frames, "client",
            {"0": '{"n":1}'})
        self.assertTrue(any("reassemble" in f for f in bad))


class SpecTest(unittest.TestCase):
    def test_exact_event_order_and_counts(self):
        frames = runner.parse_sse(responses_text_stream())
        tokens = [runner.sse_token(f) for f in frames]
        ok = runner.check_sse_frames(frames, {"events": tokens,
                                              "counts": {"response.created": 1,
                                                         "response.completed": 1}},
                                     "client")
        self.assertEqual(ok, [])
        bad = runner.check_sse_frames(frames, {"events": list(reversed(tokens))}, "client")
        self.assertTrue(bad)
        missing = runner.check_sse_frames(frames, {"absent": ["response.completed"]},
                                          "client")
        self.assertTrue(any("must be absent" in f for f in missing))

    def test_done_flag(self):
        frames = runner.parse_sse(chat_tool_stream())
        self.assertEqual(runner.check_sse_frames(frames, {"done": True}, "client"), [])
        self.assertTrue(runner.check_sse_frames(frames, {"done": False}, "client"))
        partial = runner.parse_sse(chat_tool_stream()[:200])
        self.assertEqual(runner.check_sse_frames(partial, {"done": False}, "client"), [])

    def test_unknown_integrity_rejected(self):
        frames = runner.parse_sse(chat_tool_stream())
        failures = runner.check_sse_frames(frames, {"integrity": "bogus"}, "client")
        self.assertTrue(any("unknown sse.integrity" in f for f in failures))


class AnthropicIntegrityTest(unittest.TestCase):
    def test_canonical_stream_passes(self):
        frames = runner.parse_sse(anthropic_text_stream())
        self.assertEqual(runner.check_anthropic_integrity(frames, "client"), [])

    def test_delta_for_unknown_index_rejected(self):
        body = anthropic_text_stream().replace(
            '"type": "content_block_delta", "index": 0',
            '"type": "content_block_delta", "index": 7', 1)
        frames = runner.parse_sse(body)
        failures = runner.check_anthropic_integrity(frames, "client")
        self.assertTrue(any("unknown block index" in f for f in failures))

    def test_missing_stop_rejected(self):
        frames = runner.parse_sse(anthropic_text_stream())
        truncated = [f for f in frames if f["event"] != "message_stop"]
        failures = runner.check_anthropic_integrity(truncated, "client")
        self.assertTrue(any("message_stop" in f for f in failures))

    def test_done_token_rejected(self):
        frames = runner.parse_sse(anthropic_text_stream() + "data: [DONE]\n\n")
        failures = runner.check_anthropic_integrity(frames, "client")
        self.assertTrue(any("[DONE]" in f for f in failures))

    def test_event_token_inside_json_text_is_not_framing(self):
        body = anthropic_text_stream("say event: message_stop loudly")
        frames = runner.parse_sse(body)
        self.assertEqual(runner.check_anthropic_integrity(frames, "client"), [])


if __name__ == "__main__":
    unittest.main()
