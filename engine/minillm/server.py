"""Serves the engine over an OpenAI-compatible HTTP API.

It listens on loopback only, without encryption or accounts: the attested
shim in front of it handles access. It never logs prompts or replies.
Each connection has its own thread, and one more thread runs the model for all.
"""

import argparse
import json
import sys
import threading
import time
import uuid
from contextlib import closing
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .chat import ChatTokenizer, TextStream
from .model import load_model
from .scheduler import Busy, Scheduler

MAX_BODY = 10_000_000

# Options that would change the reply, and the values that mean "off". Asking
# for anything else is refused, because ignoring it would mislead the caller.
UNSUPPORTED = {
    "n": (1,),
    "stop": ([],),
    "tools": ([],),
    "tool_choice": ("none", "auto"),
    "functions": ([],),
    "response_format": ({"type": "text"},),
    "frequency_penalty": (0,),
    "presence_penalty": (0,),
    "logit_bias": ({},),
    "logprobs": (False,),
    "top_logprobs": (0,),
}


class BadRequest(ValueError):
    """The caller's mistake. The message is sent back to them."""


@dataclass
class Request:
    prompt: list
    max_new: int
    temperature: float
    top_p: float
    seed: int | None
    stream: bool
    include_usage: bool


def _number(body, name, default, low, high, kind=(int, float)):
    value = body.get(name)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, kind) or not low <= value <= high:
        what = "an integer" if kind is int else "a number"
        raise BadRequest(f"{name} must be {what} from {low} to {high}")
    return value


def _flag(body, name):
    value = body.get(name)
    if value not in (None, True, False) or isinstance(value, (int, float)) and not isinstance(value, bool):
        raise BadRequest(f"{name} must be true or false")
    return bool(value)


def _message(m):
    if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
        raise BadRequest("each message needs a role of system, user or assistant")
    content = m.get("content")
    if isinstance(content, list):
        if not all(isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str) for p in content):
            raise BadRequest("only text content is supported")
        content = "".join(p["text"] for p in content)
    if not isinstance(content, str):
        raise BadRequest("each message needs text content")
    try:
        content.encode()
    except UnicodeEncodeError:
        raise BadRequest("message text is not valid Unicode") from None
    return {"role": m["role"], "content": content}


def parse_request(raw, tokenizer, context):
    """Check a request body and turn it into engine settings."""
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError):
        raise BadRequest("body is not valid JSON") from None
    if not isinstance(body, dict):
        raise BadRequest("body must be a JSON object")
    for name, allowed in UNSUPPORTED.items():
        if body.get(name) is not None and body[name] not in allowed:
            raise BadRequest(f"{name} is not supported")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages must be a non-empty list")

    prompt = tokenizer.encode_chat([_message(m) for m in messages])
    room = context - len(prompt)
    if room < 1:
        raise BadRequest(f"prompt is {len(prompt)} tokens, which fills the {context}-token context")
    options = body.get("stream_options") or {}
    if not isinstance(options, dict):
        raise BadRequest("stream_options must be an object")
    limit = _number(body, "max_tokens", room, 1, sys.maxsize, int)
    limit = _number(body, "max_completion_tokens", limit, 1, sys.maxsize, int)
    return Request(
        prompt=prompt,
        max_new=min(limit, room),
        temperature=_number(body, "temperature", 0.7, 0, 2),
        top_p=_number(body, "top_p", 0.8, 0, 1),
        seed=_number(body, "seed", None, -(2**63), 2**63 - 1, int),
        stream=_flag(body, "stream"),
        include_usage=_flag(options, "include_usage"),
    )


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port, model, tokenizer, name, context, kv_tokens, **limits):
        self.scheduler = Scheduler(model, kv_tokens, **limits)
        self.model, self.tokenizer, self.name = model, tokenizer, name
        self.context = min(context, model.config.max_tokens, self.scheduler.kv_tokens)
        super().__init__(("127.0.0.1", port), Handler)
        self._engine = threading.Thread(target=self.scheduler.run, daemon=True)
        self._engine.start()

    def server_close(self):
        super().server_close()
        self.scheduler.close()
        self._engine.join()

    def reply(self, req, seq, result):
        """Yield the reply's text, then fill in usage and the finish reason."""
        stream = TextStream(self.tokenizer.tokenizer)
        count = 0
        try:
            while isinstance(event := seq.events.get(), int):
                count += 1
                if text := stream.push(event):
                    yield text
        finally:
            seq.cancel()  # frees its place if the client left early
        if isinstance(event, Exception):
            raise event
        if text := stream.finish():
            yield text
        result["finish_reason"] = event
        result["usage"] = {"prompt_tokens": len(req.prompt), "completion_tokens": count,
                           "total_tokens": len(req.prompt) + count}

    def handle_error(self, request, client_address):
        error = sys.exc_info()[1]
        if not isinstance(error, (ConnectionError, TimeoutError)):  # the client left
            print(f"request failed: {type(error).__name__}", file=sys.stderr)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True  # send each token at once
    timeout = 30  # drop clients that stop reading

    def log_message(self, *args):
        """Log nothing: the default would record request paths."""

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [
                {"id": self.server.name, "object": "model", "created": 0, "owned_by": "local"}]})
        else:
            self._error(404, "no such path")

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self._error(404, "no such path")
        length = self.headers.get("Content-Length", "")
        if not (length.isascii() and length.isdigit()):
            return self._error(411, "Content-Length is required")
        if int(length) > MAX_BODY:
            return self._error(413, "body is too large")
        try:
            req = parse_request(self.rfile.read(int(length)), self.server.tokenizer, self.server.context)
        except BadRequest as e:
            return self._error(400, str(e))
        try:
            seq = self.server.scheduler.submit(req.prompt, req.max_new, self.server.tokenizer.stop_ids,
                                               req.temperature, req.top_p, req.seed)
        except Busy as e:
            return self._error(503, str(e))
        base = {"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(time.time()), "model": self.server.name}
        result = {}
        with closing(self.server.reply(req, seq, result)) as parts:
            if req.stream:
                self._stream(req, base, parts, result)
            else:
                self._whole(req, base, parts, result)

    def _whole(self, req, base, parts, result):
        try:
            text = "".join(parts)
        except Exception as e:
            print(f"generation failed: {type(e).__name__}", file=sys.stderr)
            return self._error(500, "generation failed")
        self._json(200, {**base, "object": "chat.completion", "usage": result["usage"], "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": result["finish_reason"]}]})

    def _stream(self, req, base, parts, result):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def event(delta, reason=None):
            self._event({**base, "object": "chat.completion.chunk",
                         "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]})

        event({"role": "assistant", "content": ""})
        try:
            for text in parts:
                event({"content": text})
        except (ConnectionError, TimeoutError):
            raise
        except Exception as e:
            print(f"generation failed: {type(e).__name__}", file=sys.stderr)
            self._event({"error": {"message": "generation failed", "type": "server_error"}})
        else:
            event({}, result["finish_reason"])
            if req.include_usage:
                self._event({**base, "object": "chat.completion.chunk", "choices": [], "usage": result["usage"]})
            self._chunk(b"data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")

    def _event(self, payload):
        self._chunk(b"data: " + json.dumps(payload).encode() + b"\n\n")

    def _chunk(self, data):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))

    def _json(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if status >= 400:  # part of the request may still be unread
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status, message):
        kind = "invalid_request_error" if status < 500 else "server_error"
        self._json(status, {"error": {"message": message, "type": kind}})


def make_server(model, tokenizer, port, name="minillm", context=4096, kv_tokens=16384, **limits):
    """Create a server on 127.0.0.1. Port 0 picks a free port.

    Limits are the scheduler's max_batch and max_waiting.
    """
    return Server(port, model, tokenizer, name, context, kv_tokens, **limits)


def main(argv=None):
    from .__main__ import DEFAULT_MODEL

    parser = argparse.ArgumentParser(prog="minillm.server", description="Serve the engine on 127.0.0.1.")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--context", type=int, default=4096, help="most tokens per conversation")
    parser.add_argument("--kv-tokens", type=int, default=16384, help="cache budget shared by all conversations")
    parser.add_argument("--max-batch", type=int, default=16, help="most conversations running at once")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="model directory")
    args = parser.parse_args(argv)
    server = make_server(load_model(args.model), ChatTokenizer(args.model), args.port,
                         context=args.context, kv_tokens=args.kv_tokens, max_batch=args.max_batch)
    print(f"minillm listening on http://127.0.0.1:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
