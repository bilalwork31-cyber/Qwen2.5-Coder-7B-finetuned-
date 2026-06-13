#!/usr/bin/env python3
# ============================================================================
# QCA tool-call shim  —  makes the finetuned model's bare-JSON tool calls
# look like proper OpenAI `tool_calls` so OpenCode's agent (Build) loop fires.
#
# Topology:   OpenCode  ->  http://127.0.0.1:8787/v1   (this shim, FIXED url)
#                              -> Kaggle cloudflare tunnel  (changes each session)
#
# Why: llama-cpp-python returns the model's tool call as plain `content`
#   ("{\"name\":\"ls\",\"arguments\":\"{...}\"}") with finish_reason="stop".
#   OpenCode waits for a structured tool_calls array, never gets one -> stalls.
#   This shim parses that content and re-emits a real tool_calls response
#   (both streaming SSE and non-streaming).
#
# Upstream URL is read FRESH per request from ~/.qca_upstream (hot reload):
#   when the tunnel changes, just write the new url there — no restart needed.
#   Falls back to env QCA_UPSTREAM.
#
# Run (in WSL):   python3 qca_shim.py
#   listens on 127.0.0.1:8787   (override: QCA_PORT)
# ============================================================================

import os, json, time, re, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("QCA_PORT", "8787"))
MAX_OUTPUT = int(os.environ.get("QCA_MAX_OUTPUT", "4096"))
UPSTREAM_FILE = os.path.expanduser("~/.qca_upstream")
DEFAULT_UPSTREAM = os.environ.get("QCA_UPSTREAM", "").strip().rstrip("/")


def upstream_base():
    """Resolve the upstream base URL fresh on every request (hot reload)."""
    try:
        u = open(UPSTREAM_FILE).read().strip().rstrip("/")
        if u:
            return u
    except Exception:
        pass
    return DEFAULT_UPSTREAM


def flatten_content(content):
    """OpenCode/AI-SDK sends content as a list of parts [{"type":"text",
    "text":".."}]; llama-cpp's chat template only handles plain strings
    ("can only concatenate str (not list) to str"). Flatten to a string."""
    if content is None or isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                if isinstance(p.get("text"), str):
                    parts.append(p["text"])
                elif isinstance(p.get("content"), str):
                    parts.append(p["content"])
        return "".join(parts)
    return str(content)


def normalize_messages(messages):
    out = []
    for m in messages:
        if isinstance(m, dict):
            m = dict(m)
            c = flatten_content(m.get("content"))
            # llama-cpp's pydantic requires every message's content to be a
            # string, even an assistant message carrying tool_calls (OpenAI
            # allows null there) -> coerce None/missing to "".
            m["content"] = "" if c is None else c
        out.append(m)
    return out


def parse_tool_calls(text, valid_names):
    """Scan text for JSON objects {"name":..,"arguments":..} whose name is a
    declared tool. Handles bare JSON, <tool_call> wrappers, and arguments as a
    dict OR a JSON string. Returns (calls, leading_text)."""
    calls = []
    dec = json.JSONDecoder()
    i, n = 0, len(text)
    first_start = None
    while i < n:
        if text[i] == "{":
            try:
                obj, end = dec.raw_decode(text[i:])
            except Exception:
                i += 1
                continue
            if isinstance(obj, dict) and obj.get("name") in valid_names:
                args = obj.get("arguments", obj.get("parameters", {}))
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                if not isinstance(args, dict):
                    args = {}
                if first_start is None:
                    first_start = i
                calls.append({"name": obj["name"], "args": args})
                i += end
                continue
        i += 1
    leading = text[:first_start].strip() if first_start is not None else ""
    return calls, leading


def to_openai_tool_calls(calls):
    return [
        {
            "id": f"call_{k}",
            "type": "function",
            "function": {"name": c["name"], "arguments": json.dumps(c["args"])},
        }
        for k, c in enumerate(calls)
    ]


def post_upstream(path, body, stream):
    url = upstream_base() + path
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=600)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass  # quiet

    def _json(self, code, obj):
        payload = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _sse_headers(self):
        # close the connection after the stream so clients see a clean EOF
        # (we don't send Content-Length for SSE; keep-alive would hang them)
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def _sse(self, obj):
        self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
        self.wfile.flush()

    # ---- routing -----------------------------------------------------------
    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            return self._json(200, {"ok": True, "upstream": upstream_base()})
        if self.path.startswith("/v1/models"):
            try:
                r = urllib.request.urlopen(upstream_base() + "/v1/models", timeout=30)
                body = r.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                self._json(502, {"error": f"upstream models failed: {e}"})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.startswith("/v1/chat/completions"):
            return self._json(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
        except Exception as e:
            return self._json(400, {"error": f"bad request: {e}"})

        if isinstance(body.get("messages"), list):
            body["messages"] = normalize_messages(body["messages"])

        # clamp the completion budget so messages + completion fit n_ctx.
        # OpenCode sometimes requests max_tokens=32000 which alone blows the
        # 32768 window. Cap it; the model rarely needs more per agent step.
        mt = body.get("max_tokens")
        if not isinstance(mt, int) or mt <= 0 or mt > MAX_OUTPUT:
            body["max_tokens"] = MAX_OUTPUT

        tools = body.get("tools") or []
        valid = {t.get("function", {}).get("name") for t in tools if isinstance(t, dict)}
        valid.discard(None)
        want_stream = bool(body.get("stream"))

        # --- no tools -> transparent passthrough (real token streaming) -----
        if not valid:
            return self._passthrough(body, want_stream)

        # --- tools present -> buffer upstream, transform, re-emit -----------
        up_body = dict(body)
        up_body["stream"] = False
        try:
            r = post_upstream("/v1/chat/completions", up_body, stream=False)
            resp = json.loads(r.read())
        except urllib.error.HTTPError as e:
            return self._json(e.code, {"error": e.read().decode("utf-8", "replace")})
        except Exception as e:
            return self._json(502, {"error": f"upstream failed: {e}"})

        try:
            choice = resp["choices"][0]
            content = choice["message"].get("content") or ""
        except Exception:
            return self._json(502, {"error": "malformed upstream response", "raw": resp})

        calls, leading = parse_tool_calls(content, valid)
        rid = resp.get("id", "chatcmpl-shim")
        created = resp.get("created", int(time.time()))
        model = resp.get("model", body.get("model", "qca-7b"))
        usage = resp.get("usage")

        if calls:
            tcs = to_openai_tool_calls(calls)
            if want_stream:
                self._sse_headers()
                self._sse(self._chunk(rid, created, model, {"role": "assistant"}, None))
                self._sse(self._chunk(rid, created, model, {"tool_calls": [
                    {"index": k, **tc} for k, tc in enumerate(tcs)]}, None))
                self._sse(self._chunk(rid, created, model, {}, "tool_calls"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                msg = {"role": "assistant", "content": None, "tool_calls": tcs}
                self._json(200, {"id": rid, "object": "chat.completion", "created": created,
                                 "model": model, "choices": [{"index": 0, "message": msg,
                                 "finish_reason": "tool_calls"}], "usage": usage})
            return

        # no tool call detected -> return content as plain text
        if want_stream:
            self._sse_headers()
            self._sse(self._chunk(rid, created, model, {"role": "assistant"}, None))
            if content:
                self._sse(self._chunk(rid, created, model, {"content": content}, None))
            self._sse(self._chunk(rid, created, model, {}, "stop"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            self._json(200, resp)

    def _chunk(self, rid, created, model, delta, finish):
        return {"id": rid, "object": "chat.completion.chunk", "created": created,
                "model": model, "choices": [{"index": 0, "delta": delta,
                "logprobs": None, "finish_reason": finish}]}

    def _passthrough(self, body, want_stream):
        try:
            r = post_upstream("/v1/chat/completions", body, stream=want_stream)
        except urllib.error.HTTPError as e:
            return self._json(e.code, {"error": e.read().decode("utf-8", "replace")})
        except Exception as e:
            return self._json(502, {"error": f"upstream failed: {e}"})
        if want_stream:
            self._sse_headers()
            try:
                while True:
                    line = r.readline()
                    if not line:
                        break
                    self.wfile.write(line)
                    self.wfile.flush()
            except Exception:
                pass
        else:
            data = r.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)


if __name__ == "__main__":
    print(f"QCA shim on http://127.0.0.1:{PORT}  ->  upstream: {upstream_base() or '(set ~/.qca_upstream)'}")
    print(f"  hot-reload upstream: echo <url> > {UPSTREAM_FILE}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
