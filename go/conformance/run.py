#!/usr/bin/env python3
"""Portable external HTTP conformance runner (milestone 1).

Launches a fake upstream plus either backend (the Python router or the Go
binary), sends one client request per case, and asserts both the upstream
wire requests and the client-visible output.

Usage:
  python3 run.py --backend python|go [--go-bin PATH] [--python-bin PATH]
                 [--case NAME] [--list]

Cases live in cases/*.json. Each case specifies the router TOML (with
{UPSTREAM} for the fake upstream URL), the scripted upstream behavior, the
client request, and backend-agnostic expectations. Nondeterministic IDs and
timestamps are never asserted literally; identity *relationships* (call IDs,
item IDs, chunk IDs, sequence numbers) are asserted structurally instead.

Optional structured SSE expectations (expect.sse), all keys optional:

  {
    "kind": "responses" | "chat",
    "events": [...],       # exact ordered frame tokens; Chat data-only
                           # frames are "data", the terminal is "[DONE]"
    "absent": [...],       # tokens that must not appear
    "counts": {...},       # token -> exact count
    "done": true|false,    # require/forbid a terminal "data: [DONE]"
    "sequence_numbers": true,  # every JSON frame carries
                           # sequence_number == its 0-based position
                           # (Responses contract)
    "integrity": "responses" | "chat" | "anthropic"
                           # relationship checks: item/delta/done/completed
                           # identity consistency and terminal output that
                           # repeats (not duplicates) earlier deltas (responses);
                           # stable chunk IDs, stable tool-call indexes/IDs and
                           # a non-null terminal finish reason (chat);
                           # message_start/stop framing, block lifecycle and
                           # terminal usage without matching model content as
                           # event framing (anthropic)
  "joined_tool_args": {"0": "<args>"}
                           # chat only: fragments at each tool index must join
                           # to exactly this string (chunking-independent)
  }

Framing notes: only a line that *begins* with "event:"/"data:" opens a
frame, so the same tokens inside a JSON string are never misread as
framing. The runner captures a bounded client body per case; production
streaming code must stay incremental and must not buffer unbounded streams.
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CASES = os.path.join(HERE, "cases")


def default_python() -> str:
    """Resolve the Python-router interpreter without hardcoding site paths.

    Precedence: $MODEL_ROUTER_PYTHON, the worktree .venv, then the current
    interpreter. Callers (humans or parent agents) point at the original
    repo interpreter, e.g. MODEL_ROUTER_PYTHON=/path/to/dev/model-router/.venv/bin/python.
    """
    env = os.environ.get("MODEL_ROUTER_PYTHON")
    if env:
        return env
    import pathlib as _pl
    venv_py = os.path.join(REPO, ".venv", "bin", "python")
    if _pl.Path(venv_py).exists():
        return venv_py
    return sys.executable


def parse_sse(text: str, max_frames: int = 10000) -> list[dict]:
    """Split a captured SSE body into frames.

    Only a line that *begins* with "event:" or "data:" carries framing;
    the same tokens inside a JSON payload (e.g. '"text":"event: error"')
    never open a frame. One leading blank is stripped per SSE convention;
    comment (":...") and unknown lines are ignored. Multiple "data:" lines
    in one block join with "\\n".
    """
    frames: list[dict] = []
    for block in re.split(r"\r?\n\r?\n", text):
        if not block.strip():
            continue
        event: str | None = None
        datas: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                rest = line[6:]
                event = rest[1:] if rest.startswith(" ") else rest
            elif line.startswith("data:"):
                rest = line[5:]
                datas.append(rest[1:] if rest.startswith(" ") else rest)
            elif line.startswith(":") or not line.strip():
                continue
            else:
                # Stray line inside a block: never framing, never data.
                continue
        if event is None and not datas:
            continue
        frames.append({"event": event, "data": "\n".join(datas)})
        if len(frames) >= max_frames:
            break
    return frames


def sse_token(frame: dict) -> str:
    """Comparison token: event name, or "[DONE]"/"data" for data-only frames."""
    if frame["event"] is not None:
        return frame["event"]
    return "[DONE]" if frame["data"] == "[DONE]" else "data"


def _json_frames(frames: list[dict]) -> tuple[list[dict], list[str]]:
    """Decode JSON data frames; returns (payloads, errors)."""
    payloads: list[dict] = []
    errors: list[str] = []
    for frame in frames:
        if frame["data"] in ("[DONE]", ""):
            continue
        try:
            payloads.append(json.loads(frame["data"]))
        except ValueError:
            errors.append(f"non-JSON SSE data frame: {frame['data'][:120]!r}")
    return payloads, errors


def check_responses_integrity(frames: list[dict], where: str) -> list[str]:
    """Identity/terminal relationships across a Responses event stream."""
    failures: list[str] = []
    payloads, errors = _json_frames(frames)
    failures += [f"{where}: {e}" for e in errors]
    if not payloads:
        return failures + [f"{where}: empty Responses stream"]
    types = [p.get("type") if isinstance(p, dict) else None for p in payloads]
    if types[0] != "response.created":
        failures.append(f"{where}: first event {types[0]!r}, want 'response.created'")
    if types[-1] != "response.completed":
        failures.append(f"{where}: last event {types[-1]!r}, want 'response.completed'")
    added: dict[int, str] = {}      # output_index -> item id
    added_call: dict[str, str] = {}  # item id -> call_id (function calls)
    added_pos: dict[str, int] = {}
    deltas: dict[str, list[str]] = {}
    done_text: dict[str, str] = {}
    done_pos: dict[str, int] = {}
    item_done_ids: set[str] = set()
    for pos, p in enumerate(payloads):
        if not isinstance(p, dict):
            failures.append(f"{where}: frame {pos} not a JSON object")
            continue
        kind = p.get("type")
        if kind == "response.output_item.added":
            item = p.get("item") or {}
            idx, iid = p.get("output_index"), item.get("id")
            if type(idx) is not int or not isinstance(iid, str) or not iid:
                failures.append(f"{where}: added item without index/id at {pos}")
            elif idx in added:
                failures.append(f"{where}: duplicate added output_index {idx}")
            else:
                added[idx] = iid
                added_pos[iid] = pos
                deltas[iid] = []
                if isinstance(item.get("call_id"), str):
                    added_call[iid] = item["call_id"]
        elif kind in ("response.output_text.delta",
                      "response.function_call_arguments.delta"):
            iid = p.get("item_id")
            if iid not in deltas:
                failures.append(f"{where}: delta for unknown item {iid!r} at {pos}")
            else:
                if pos < added_pos[iid]:
                    failures.append(f"{where}: delta before added for {iid!r}")
                if p.get("output_index") not in added:
                    failures.append(f"{where}: delta with unknown output_index at {pos}")
                frag = p.get("delta")
                if not isinstance(frag, str):
                    failures.append(f"{where}: non-string delta at {pos}")
                else:
                    deltas[iid].append(frag)
        elif kind in ("response.output_text.done",
                      "response.function_call_arguments.done"):
            iid = p.get("item_id")
            if iid not in deltas:
                failures.append(f"{where}: done for unknown item {iid!r} at {pos}")
            else:
                if pos < added_pos[iid]:
                    failures.append(f"{where}: done before added for {iid!r}")
                key = "text" if kind == "response.output_text.done" else "arguments"
                done_text[iid] = p.get(key)
                done_pos[iid] = pos
                if not deltas[iid]:
                    pass  # empty tool args / empty text: nothing to reassemble
                elif done_text[iid] != "".join(deltas[iid]):
                    failures.append(
                        f"{where}: done {key} != joined deltas for {iid!r}")
        elif kind == "response.output_item.done":
            item = p.get("item") or {}
            iid = item.get("id")
            if iid not in deltas:
                failures.append(f"{where}: item.done for unknown item {iid!r} at {pos}")
            else:
                item_done_ids.add(iid)
                if iid in done_pos and pos < done_pos[iid]:
                    failures.append(f"{where}: item.done before done for {iid!r}")
                if item.get("type") == "function_call":
                    if (item.get("call_id") != added_call.get(iid)
                            or item.get("arguments") != done_text.get(iid)):
                        failures.append(
                            f"{where}: item.done changes identity/args for {iid!r}")
                elif item.get("type") == "message":
                    try:
                        text = item["content"][0].get("text")
                    except (KeyError, IndexError, TypeError, AttributeError):
                        text = None
                    if text != done_text.get(iid):
                        failures.append(
                            f"{where}: item.done changes text for {iid!r}")
    comp = payloads[-1] if isinstance(payloads[-1], dict) else {}
    if comp.get("type") == "response.completed":
        resp_ids = set()
        for p in payloads:
            if isinstance(p, dict) and p.get("type") in (
                    "response.created", "response.in_progress", "response.completed"):
                rid = (p.get("response") or {}).get("id")
                if isinstance(rid, str) and rid:
                    resp_ids.add(rid)
        if len(resp_ids) > 1:
            failures.append(f"{where}: response id changes across lifecycle: {sorted(resp_ids)!r}")
        output = (comp.get("response") or {}).get("output") or []
        ids = [i.get("id") for i in output if isinstance(i, dict)]
        if set(ids) != set(added.values()):
            failures.append(
                f"{where}: completed output ids {ids!r} != added {sorted(added.values())!r}")
        for item in output:
            if not isinstance(item, dict):
                continue
            iid = item.get("id")
            if item.get("type") == "function_call" and iid in deltas:
                if (item.get("arguments") != done_text.get(iid)
                        or item.get("call_id") != added_call.get(iid)):
                    failures.append(
                        f"{where}: completed repeats different args/identity for {iid!r}")
            elif item.get("type") == "message" and iid in deltas:
                try:
                    text = item["content"][0].get("text")
                except (KeyError, IndexError, TypeError, AttributeError):
                    text = None
                if text != done_text.get(iid):
                    failures.append(
                        f"{where}: completed repeats different text for {iid!r}")
    return failures


def check_chat_integrity(frames: list[dict], where: str,
                         joined_tool_args: dict | None = None) -> list[str]:
    """Chunk-ID stability, tool-call identity and terminal reason (Chat)."""
    failures: list[str] = []
    if not frames or frames[-1]["data"] != "[DONE]":
        return failures + [f"{where}: Chat stream missing terminal [DONE]"]
    chunks, errors = _json_frames(frames)
    failures += [f"{where}: {e}" for e in errors]
    if not chunks:
        return failures + [f"{where}: empty Chat stream"]
    ids = {c.get("id") for c in chunks if isinstance(c, dict)}
    if len(ids) != 1 or not next(iter(ids)):
        failures.append(f"{where}: chunk ids not stable: {sorted(map(str, ids))!r}")
    finish = None
    tool_ids: dict[int, str] = {}
    tool_names: dict[int, str] = {}
    arg_frags: dict[int, list[str]] = {}
    for pos, c in enumerate(chunks):
        if not isinstance(c, dict):
            failures.append(f"{where}: chunk {pos} not a JSON object")
            continue
        for choice in c.get("choices") or []:
            if choice.get("finish_reason") is not None:
                finish = choice.get("finish_reason")
            for call in (choice.get("delta") or {}).get("tool_calls") or []:
                idx = call.get("index")
                if type(idx) is not int:
                    failures.append(f"{where}: tool_call without int index at {pos}")
                    continue
                if call.get("id"):
                    if idx in tool_ids and tool_ids[idx] != call["id"]:
                        failures.append(f"{where}: tool_call id changed at index {idx}")
                    tool_ids[idx] = call["id"]
                name = (call.get("function") or {}).get("name")
                if name:
                    if idx in tool_names and tool_names[idx] != name:
                        failures.append(f"{where}: tool_call name changed at index {idx}")
                    tool_names[idx] = name
                arg_frags.setdefault(idx, []).append(
                    (call.get("function") or {}).get("arguments", ""))
    if finish is None:
        failures.append(f"{where}: Chat stream missing terminal finish_reason")
    for idx, frags in arg_frags.items():
        joined = "".join(f or "" for f in frags)
        if joined and idx in tool_ids:
            try:
                json.loads(joined)
            except ValueError:
                failures.append(f"{where}: tool_call args not JSON at index {idx}")
    for idx, want in (joined_tool_args or {}).items():
        try:
            key = int(idx)
        except (TypeError, ValueError):
            failures.append(f"{where}: bad joined_tool_args index {idx!r}")
            continue
        got = "".join(f or "" for f in arg_frags.get(key, []))
        if got != want:
            failures.append(
                f"{where}: tool_call args at index {key} reassemble to "
                f"{got[:80]!r}, want {want[:80]!r}")
    return failures


def check_anthropic_integrity(frames: list[dict], where: str) -> list[str]:
    """Block lifecycle/identity and terminal usage across an Anthropic stream.

    Success streams open with message_start and close with message_stop.
    Each content_block_start opens one int index carrying a text or tool_use
    block; deltas and stops must reference a started, unstopped index; a
    stop closes its index exactly once. message_delta carries the terminal
    stop_reason plus output usage; message_start carries input usage (the
    Responses-upstream bridge may emit input_tokens 0 as an explicit
    placeholder because Responses usage arrives late, corrected in the
    terminal delta). Model text that mentions "event:" inside a JSON string
    is never framing: only line-start event:/data: tokens parsed by
    parse_sse count here.
    """
    failures: list[str] = []
    if not frames:
        return [f"{where}: empty Anthropic stream"]
    tokens = [sse_token(f) for f in frames]
    if "[DONE]" in tokens:
        failures.append(f"{where}: Anthropic stream must not contain data: [DONE]")
    payloads, errors = _json_frames(frames)
    failures += [f"{where}: {e}" for e in errors]
    if not payloads:
        return failures + [f"{where}: empty Anthropic stream"]
    events = [f["event"] for f in frames]
    known = {"message_start", "content_block_start", "content_block_delta",
             "content_block_stop", "message_delta", "message_stop", "ping", "error"}
    for ev in events:
        if ev not in known:
            failures.append(f"{where}: unknown Anthropic event {ev!r}")
    if events[0] != "message_start":
        failures.append(
            f"{where}: first event {events[0]!r}, want 'message_start'")
    if events[-1] != "message_stop":
        failures.append(
            f"{where}: last event {events[-1]!r}, want 'message_stop'")
    started: dict[int, str] = {}  # index -> block type
    stopped: set[int] = set()
    tool_ids: dict[int, str] = {}
    tool_names: dict[int, str] = {}
    seen_delta = False
    for pos, (frame, p) in enumerate(zip(frames, payloads)):
        if not isinstance(p, dict):
            failures.append(f"{where}: frame {pos} not a JSON object")
            continue
        kind = p.get("type")
        if kind == "message_start":
            msg = p.get("message") or {}
            usage = msg.get("usage") or {}
            if type(usage.get("input_tokens")) is not int:
                failures.append(
                    f"{where}: message_start usage.input_tokens must be int at {pos}")
            elif usage["input_tokens"] < 0:
                failures.append(
                    f"{where}: message_start usage.input_tokens negative at {pos}")
            if not isinstance(msg.get("id"), str) or not msg["id"]:
                failures.append(f"{where}: message_start without message id at {pos}")
        elif kind == "content_block_start":
            idx = p.get("index")
            block = p.get("content_block") or {}
            if type(idx) is not int:
                failures.append(f"{where}: content_block_start without int index at {pos}")
                continue
            if idx in started:
                failures.append(f"{where}: duplicate content_block_start index {idx}")
                continue
            btype = block.get("type")
            if btype not in ("text", "tool_use"):
                failures.append(
                    f"{where}: content_block_start index {idx} type {btype!r} at {pos}")
                continue
            started[idx] = btype
            if btype == "tool_use":
                if isinstance(block.get("id"), str) and block["id"]:
                    tool_ids[idx] = block["id"]
                if isinstance(block.get("name"), str) and block["name"]:
                    tool_names[idx] = block["name"]
        elif kind == "content_block_delta":
            idx = p.get("index")
            if type(idx) is not int or idx not in started:
                failures.append(
                    f"{where}: delta for unknown block index {idx!r} at {pos}")
                continue
            if idx in stopped:
                failures.append(f"{where}: delta after stop for index {idx} at {pos}")
                continue
            seen_delta = True
            delta = p.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "text_delta":
                if not isinstance(delta.get("text"), str):
                    failures.append(f"{where}: text_delta without text at {pos}")
            elif dtype == "input_json_delta":
                if not isinstance(delta.get("partial_json"), str):
                    failures.append(f"{where}: input_json_delta without partial_json at {pos}")
            else:
                failures.append(f"{where}: unknown delta type {dtype!r} at {pos}")
        elif kind == "content_block_stop":
            idx = p.get("index")
            if type(idx) is not int or idx not in started:
                failures.append(
                    f"{where}: stop for unknown block index {idx!r} at {pos}")
            elif idx in stopped:
                failures.append(f"{where}: duplicate stop for index {idx}")
            else:
                stopped.add(idx)
        elif kind == "message_delta":
            out = (p.get("usage") or {}).get("output_tokens")
            if type(out) is not int or out < 0:
                failures.append(
                    f"{where}: message_delta usage.output_tokens must be non-negative int at {pos}")
            if (p.get("delta") or {}).get("stop_reason") is None:
                failures.append(f"{where}: message_delta without stop_reason at {pos}")
        elif kind == "message_stop":
            pass
        elif kind == "ping":
            pass
        elif kind == "error":
            failures.append(f"{where}: success stream must not contain error at {pos}")
        else:
            failures.append(f"{where}: unexpected payload type {kind!r} at {pos}")
    if not started:
        failures.append(f"{where}: no content blocks started")
    if set(started) != stopped:
        failures.append(
            f"{where}: blocks started {sorted(started)!r} != stopped {sorted(stopped)!r}")
    if not seen_delta:
        failures.append(f"{where}: stream has no content deltas")
    return failures


def check_sse_frames(frames: list[dict], spec: dict, where: str) -> list[str]:
    """Evaluate an expect.sse block against parsed frames."""
    failures: list[str] = []
    tokens = [sse_token(f) for f in frames]
    if "events" in spec and tokens != spec["events"]:
        failures.append(f"{where}: SSE events {tokens!r}, want {spec['events']!r}")
    for tok in spec.get("absent", []):
        if tok in tokens:
            failures.append(f"{where}: SSE event {tok!r} must be absent")
    if "counts" in spec:
        from collections import Counter as _Counter
        got = _Counter(tokens)
        for tok, want in spec["counts"].items():
            if got.get(tok, 0) != want:
                failures.append(
                    f"{where}: SSE event {tok!r} count {got.get(tok, 0)}, want {want}")
    if spec.get("sequence_numbers"):
        payloads, errors = _json_frames(frames)
        failures += [f"{where}: {e}" for e in errors]
        for i, p in enumerate(payloads):
            if not isinstance(p, dict) or p.get("sequence_number") != i:
                failures.append(
                    f"{where}: frame {i} sequence_number "
                    f"{p.get('sequence_number') if isinstance(p, dict) else p!r}, want {i}")
                break
    if spec.get("done") is True and "[DONE]" not in tokens:
        failures.append(f"{where}: SSE stream missing data: [DONE]")
    if spec.get("done") is False and "[DONE]" in tokens:
        failures.append(f"{where}: SSE stream must not contain data: [DONE]")
    integrity = spec.get("integrity")
    if integrity == "responses":
        failures += check_responses_integrity(frames, where)
    elif integrity == "chat":
        failures += check_chat_integrity(frames, where, spec.get("joined_tool_args"))
    elif integrity == "anthropic":
        failures += check_anthropic_integrity(frames, where)
    elif integrity is not None:
        failures.append(f"{where}: unknown sse.integrity {integrity!r}")
    return failures


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeUpstream:
    """Records requests; serves one scripted response per case."""

    def __init__(self, script: dict):
        self.script = script
        self.requests: list[dict] = []
        self._server = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), self._handler())
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.05},
            daemon=True)
        self._thread.start()

    def _handler(self):
        parent = self

        class H(http.server.BaseHTTPRequestHandler):
            def _serve(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                parent.requests.append({
                    "method": self.command,
                    "path": self.path.split("?", 1)[0],
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                })
                seq = parent.script.get("sequence")
                if seq:
                    idx = min(len(parent.requests) - 1, len(seq) - 1)
                    script = seq[idx]
                else:
                    script = parent.script
                if "redirect" in script:
                    self.send_response(script.get("redirect_status", 302))
                    self.send_header("Location", script["redirect"])
                    self.end_headers()
                    return
                if "sse_frames" in script:
                    payload = "".join(script["sse_frames"]).encode()
                    if script.get("truncate_after") is not None:
                        payload = payload[:script["truncate_after"]]
                    self.send_response(script.get("status", 200))
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    try:
                        self.wfile.write(payload)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return
                raw = script.get("raw_body", "")
                if isinstance(raw, dict):
                    raw = json.dumps(raw)
                data = raw.encode() if isinstance(raw, str) else raw
                if "gzip_json" in script:
                    import gzip as _gzip
                    data = _gzip.compress(json.dumps(script["gzip_json"]).encode())
                    self.send_response(script.get("status", 200))
                    seen_ct = False
                    for k, v in script.get("headers", {}).items():
                        self.send_header(k, v)
                        if k.lower() == "content-type":
                            seen_ct = True
                    if not seen_ct:
                        self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Encoding", "gzip")
                    self.end_headers()
                    try:
                        self.wfile.write(data)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return
                self.send_response(script.get("status", 200))
                for k, v in script.get("headers", {"Content-Type": "application/json"}).items():
                    self.send_header(k, v)
                self.end_headers()
                try:
                    self.wfile.write(data)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

            do_POST = _serve
            do_GET = _serve

            def log_message(self, *args):
                pass

        return H

    def close(self):
        self._server.shutdown()
        self._server.server_close()


def wait_ready(url: str, timeout: float = 25.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError(f"backend not ready: {url}")


def hermetic_env(tmp: str) -> dict:
    """Subprocess environment that cannot read the user's live credentials.

    Points HOME and XDG_CONFIG_HOME at fresh per-case directories so neither
    backend auto-loads ~/.config/ai/credentials.env (or the XDG equivalent)
    via config.Load. Only the orchestrating shell's environment is copied;
    the process-wide HOME/XDG_CONFIG_HOME are never overwritten.
    """
    home = os.path.join(tmp, "home")
    xdg = os.path.join(tmp, "xdg")
    os.makedirs(home, exist_ok=True)
    os.makedirs(xdg, exist_ok=True)
    env = dict(os.environ)
    env["HOME"] = home
    env["XDG_CONFIG_HOME"] = xdg
    env.pop("MODEL_ROUTER_API_KEY", None)
    env.pop("MODEL_ROUTER_API_KEYS", None)
    env.pop("ROUTER_CONFIG", None)
    return env


def launch(backend: str, cfg_path: str, port: int, go_bin: str, log_path: str,
           tmp: str, python_bin: str | None = None) -> subprocess.Popen:
    if backend == "python":
        py = python_bin or default_python()
        env = hermetic_env(tmp)
        # Make the router package importable without a hardcoded
        # versioned site-packages path.
        env["PYTHONPATH"] = REPO + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = [py, "-m", "model_router", "-c", cfg_path,
               "--host", "127.0.0.1", "--port", str(port), "--no-default-env"]
    else:
        env = hermetic_env(tmp)
        cmd = [go_bin, "--config", cfg_path, "--host", "127.0.0.1",
               "--port", str(port)]
    log = open(log_path, "ab")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            cwd=REPO, env=env)


def resolve_path(obj, path: str):
    """Dot-path lookup: 'choices.0.finish_reason'. Raises KeyError."""
    node = obj
    for part in path.split("."):
        if isinstance(node, list):
            node = node[int(part)]
        else:
            node = node[part]
    return node


def check_json(actual: dict | list, checks: dict, where: str, failures: list) -> None:
    for path, want in checks.items():
        try:
            got = resolve_path(actual, path)
        except (KeyError, IndexError, ValueError, TypeError):
            failures.append(f"{where}: missing path {path}")
            continue
        if isinstance(want, dict) and "__contains__" in want:
            if want["__contains__"] not in json.dumps(got):
                failures.append(f"{where}: {path} lacks {want['__contains__']!r} (got {got!r})")
        elif got != want:
            failures.append(f"{where}: {path} = {got!r}, want {want!r}")


def run_case(backend: str, case: dict, go_bin: str,
             python_bin: str | None = None) -> list[str]:
    failures: list[str] = []
    upstream = FakeUpstream(case["upstream"])
    port = free_port()
    import tempfile as _tf
    with _tf.TemporaryDirectory(prefix="conform-") as tmp:
        cfg_text = case["config"].replace("{UPSTREAM}", f"http://127.0.0.1:{upstream.port}")
        cfg_text = cfg_text.replace("{PORT}", str(port))
        cfg_path = os.path.join(tmp, f"conform-{case['name']}.toml")
        with open(cfg_path, "w") as f:
            f.write(cfg_text)
        proc = launch(backend, cfg_path, port, go_bin, os.path.join(tmp, f"conform-{backend}.log"), tmp,
                      python_bin)
        try:
            wait_ready(f"http://127.0.0.1:{port}/livez")
            req = case["request"]
            data = req.get("body")
            if isinstance(data, dict):
                data = json.dumps(data, separators=(",", ":")).encode()
            elif isinstance(data, str):
                data = data.encode()
            http_req = urllib.request.Request(
                f"http://127.0.0.1:{port}{req['path']}",
                data=data, method=req.get("method", "POST"),
                headers={"Content-Type": "application/json",
                         **req.get("headers", {})})
            try:
                with urllib.request.urlopen(http_req, timeout=30) as r:
                    status, headers, raw = r.status, dict(r.headers), r.read()
            except urllib.error.HTTPError as e:
                status, headers, raw = e.code, dict(e.headers), e.read()
            exp = case["expect"]
            if "status_in" in exp:
                if status not in exp["status_in"]:
                    failures.append(f"client status {status}, want one of {exp['status_in']} (body {raw[:300]!r})")
            elif status != exp["status"]:
                failures.append(f"client status {status}, want {exp['status']} (body {raw[:300]!r})")
            for name, want in exp.get("client_headers", {}).items():
                got = headers.get(name) or headers.get(name.lower())
                if isinstance(want, dict) and want.get("absent"):
                    if got is not None:
                        failures.append(f"client header {name} must be absent (got {got!r})")
                elif isinstance(want, dict) and want.get("present"):
                    if got is None:
                        failures.append(f"client header {name} must be present")
                elif got != want:
                    failures.append(f"client header {name} = {got!r}, want {want!r}")
            text = raw.decode("utf-8", "replace")
            if exp.get("has_done") and "data: [DONE]" not in text:
                failures.append("client stream missing data: [DONE]")
            if exp.get("no_done") and "data: [DONE]" in text:
                failures.append("client stream must not contain data: [DONE]")
            for needle in exp.get("client_text_contains", []):
                if needle not in text:
                    failures.append(f"client body lacks {needle!r} (got {text[:400]!r})")
            for needle in exp.get("client_text_absent", []):
                if needle in text:
                    failures.append(f"client body must not contain {needle!r}")
            if exp.get("sse") is not None:
                failures += check_sse_frames(parse_sse(text), exp["sse"], "client")
            if "client_body" in exp:
                try:
                    actual = json.loads(text)
                except ValueError:
                    failures.append(f"client body not JSON: {text[:300]!r}")
                    actual = None
                if actual is not None:
                    check_json(actual, exp["client_body"].get("paths", {}), "client", failures)
                    for path in exp["client_body"].get("absent", []):
                        try:
                            resolve_path(actual, path)
                            failures.append(f"client body path {path} must be absent")
                        except (KeyError, IndexError, ValueError, TypeError):
                            pass
            uexp = exp.get("upstream")
            if uexp is not None:
                n_calls = len(upstream.requests)
                if "exact_requests" in uexp:
                    if n_calls != uexp["exact_requests"]:
                        failures.append(
                            f"upstream got {n_calls} requests, want exactly {uexp['exact_requests']}")
                if "max_requests" in uexp:
                    if n_calls > uexp["max_requests"]:
                        failures.append(
                            f"upstream got {n_calls} requests, want <= {uexp['max_requests']}")
                if n_calls == 0:
                    if uexp.get("exact_requests", 1) == 0 or uexp.get("max_requests", 1) == 0:
                        pass  # correctly never contacted the upstream
                    elif uexp.get("min_requests", 1) == 0:
                        pass  # legacy predispatch-refusal marker: see exact_requests
                    else:
                        failures.append("upstream received no requests")
                else:
                    seen = upstream.requests[uexp.get("index", -1)]
                    if seen["path"] != uexp["path"]:
                        failures.append(f"upstream path {seen['path']}, want {uexp['path']}")
                    for name, want in uexp.get("headers", {}).items():
                        got = seen["headers"].get(name.lower())
                        if isinstance(want, dict) and want.get("absent"):
                            if got is not None:
                                failures.append(f"upstream header {name} must be absent (got {got!r})")
                        elif got != want:
                            failures.append(f"upstream header {name} = {got!r}, want {want!r}")
                    if uexp.get("raw_equal_request"):
                        if seen["body"] != data:
                            failures.append(f"upstream body not byte-identical:\n got {seen['body'][:300]!r}")
                    elif uexp.get("json_equal_request"):
                        try:
                            if json.loads(seen["body"] or b"null") != json.loads(data or b"null"):
                                failures.append("upstream body not semantically equal to request")
                        except ValueError:
                            failures.append(f"upstream body not JSON: {seen['body'][:300]!r}")
                    elif "body" in uexp:
                        try:
                            actual = json.loads(seen["body"] or b"null")
                        except ValueError:
                            failures.append(f"upstream body not JSON: {seen['body'][:300]!r}")
                            actual = None
                        if actual is not None:
                            check_json(actual, uexp["body"].get("paths", {}), "upstream", failures)
                            for path in uexp["body"].get("absent", []):
                                try:
                                    resolve_path(actual, path)
                                    failures.append(f"upstream body path {path} must be absent")
                                except (KeyError, IndexError, ValueError, TypeError):
                                    pass
                _min = uexp.get("min_requests", 0 if ("exact_requests" in uexp or "max_requests" in uexp) else 1)
                if _min > len(upstream.requests):
                    failures.append(f"upstream got {len(upstream.requests)} requests, want >= {_min}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            upstream.close()
    return failures


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["python", "go"], required=True)
    ap.add_argument("--go-bin", default=os.path.join(REPO, "go", "model-router-go"))
    ap.add_argument("--python-bin", default=None,
                    help="Python-router interpreter (default: $MODEL_ROUTER_PYTHON, "
                         "worktree .venv, or this interpreter)")
    ap.add_argument("--case", default=None)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    names = sorted(f[:-5] for f in os.listdir(CASES) if f.endswith(".json"))
    if args.list:
        print("\n".join(names))
        return 0
    if args.case:
        names = [args.case]
    total_fail = 0
    for name in names:
        with open(os.path.join(CASES, name + ".json")) as f:
            case = json.load(f)
        try:
            failures = run_case(args.backend, case, args.go_bin, args.python_bin)
        except Exception as e:  # keep other cases running
            failures = [f"harness error: {e}"]
        if failures:
            total_fail += 1
            print(f"FAIL {name}")
            for fl in failures:
                print(f"  - {fl}")
        else:
            print(f"ok {name}")
    print(f"{len(names) - total_fail}/{len(names)} passed [{args.backend}]")
    return 1 if total_fail else 0


if __name__ == "__main__":
    sys.exit(main())
