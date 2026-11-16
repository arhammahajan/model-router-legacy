#!/usr/bin/env python3
"""Portable external HTTP conformance runner (milestone 1).

Launches a fake upstream plus either backend (the Python router or the Go
binary), sends one client request per case, and asserts both the upstream
wire requests and the client-visible output.

Usage:
  python3 run.py --backend python|go [--go-bin PATH] [--case NAME] [--list]

Cases live in cases/*.json. Each case specifies the router TOML (with
{UPSTREAM} for the fake upstream URL), the scripted upstream behavior, the
client request, and backend-agnostic expectations. Nondeterministic IDs and
timestamps are never asserted literally.
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CASES = os.path.join(HERE, "cases")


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
           tmp: str) -> subprocess.Popen:
    if backend == "python":
        import pathlib as _pl
        venv_py = os.path.join(REPO, ".venv", "bin", "python")
        py = venv_py if _pl.Path(venv_py).exists() else sys.executable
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


def run_case(backend: str, case: dict, go_bin: str) -> list[str]:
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
        proc = launch(backend, cfg_path, port, go_bin, os.path.join(tmp, f"conform-{backend}.log"), tmp)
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
            failures = run_case(args.backend, case, args.go_bin)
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
