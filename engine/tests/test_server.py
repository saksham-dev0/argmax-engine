import http.client
import json
import threading
import time

import pytest

from minillm.chat import ChatTokenizer
from minillm.server import make_server

ASK = [{"role": "user", "content": "What is the capital of France? Answer in one word."}]
CONTEXT = 256


@pytest.fixture(scope="module")
def server(model, model_dir):
    server = make_server(model, ChatTokenizer(model_dir), port=0, context=CONTEXT, max_waiting=8)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def port(server):
    return server.server_address[1]


def wait_until(condition, seconds=10):
    end = time.time() + seconds
    while not condition():
        assert time.time() < end, "timed out"
        time.sleep(0.01)


def call(port, method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request(method, path, body if isinstance(body, (bytes, type(None))) else json.dumps(body))
    r = c.getresponse()
    data = r.read()
    c.close()
    return r, data


def chat(port, **body):
    r, data = call(port, "POST", "/v1/chat/completions", {"messages": ASK, "temperature": 0, **body})
    return r.status, json.loads(data)


def events(data):
    lines = [l for l in data.decode().split("\n\n") if l]
    assert all(l.startswith("data: ") for l in lines)
    assert lines[-1] == "data: [DONE]"
    return [json.loads(l[6:]) for l in lines[:-1]]


def test_answers_a_question(port):
    status, reply = chat(port)
    assert status == 200
    choice = reply["choices"][0]
    assert "Paris" in choice["message"]["content"]
    assert choice["message"]["role"] == "assistant"
    assert choice["finish_reason"] == "stop"
    u = reply["usage"]
    assert u["completion_tokens"] > 0 and u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]


def test_stream_carries_the_same_reply(port):
    _, whole = chat(port)
    r, data = call(port, "POST", "/v1/chat/completions",
                   {"messages": ASK, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}})
    assert r.getheader("Content-Type").startswith("text/event-stream")
    *chunks, usage = events(data)
    assert usage["choices"] == [] and usage["usage"] == whole["usage"]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == whole["choices"][0]["message"]["content"]


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
def test_token_limit(port, field):
    _, reply = chat(port, **{field: 1})
    assert reply["choices"][0]["finish_reason"] == "length"
    assert reply["usage"]["completion_tokens"] == 1


def test_reply_is_cut_at_the_context_limit(port):
    messages = [{"role": "user", "content": "Count upwards from one, forever, never stop."}]
    _, reply = chat(port, messages=messages, max_tokens=100000)
    if reply["choices"][0]["finish_reason"] == "length":
        assert reply["usage"]["total_tokens"] == CONTEXT
    else:
        assert reply["usage"]["total_tokens"] <= CONTEXT


@pytest.mark.parametrize(
    "change",
    [
        {"messages": []}, {"messages": "hi"}, {"messages": [{"role": "robot", "content": "x"}]},
        {"messages": [{"role": "user"}]}, {"messages": [{"role": "user", "content": "\ud800"}]},
        {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
        {"messages": [{"role": "user", "content": "word " * 400}]},
        {"temperature": -1}, {"temperature": "hot"}, {"temperature": True}, {"temperature": float("nan")},
        {"top_p": 1.5}, {"max_tokens": 0}, {"max_tokens": 1.5}, {"seed": "x"}, {"seed": 1 << 70}, {"stream": "yes"},
        {"stop": ["x"]}, {"n": 2}, {"tools": [{}]}, {"response_format": {"type": "json_object"}},
        {"frequency_penalty": 1}, {"logprobs": True},
    ],
    ids=str,
)
def test_bad_requests_are_explained(port, change):
    status, reply = chat(port, **change)
    assert status == 400, reply
    assert reply["error"]["message"]


def test_defaults_sent_explicitly_are_fine(port):
    status, _ = chat(port, n=1, stop=None, tools=None, frequency_penalty=0, presence_penalty=0.0,
                     logprobs=False, response_format={"type": "text"}, max_tokens=1, model="anything", user="u")
    assert status == 200


def test_text_parts_are_joined(port):
    parts = [{"type": "text", "text": "What is the capital of France? "}, {"type": "text", "text": "Answer in one word."}]
    _, a = chat(port, messages=[{"role": "user", "content": parts}])
    assert a["choices"][0]["message"] == chat(port)[1]["choices"][0]["message"]


def test_malformed_bodies(port):
    for body in (b"{", b"[]", b"\xff", b""):
        assert call(port, "POST", "/v1/chat/completions", body)[0].status == 400


def test_other_routes(port):
    r, data = call(port, "GET", "/v1/models")
    assert r.status == 200 and json.loads(data)["data"][0]["id"] == "minillm"
    assert call(port, "GET", "/health")[0].status == 200
    assert call(port, "GET", "/nope")[0].status == 404
    assert call(port, "POST", "/nope", b"{}")[0].status == 404


def test_concurrent_requests_all_succeed(port):
    want = chat(port)[1]["choices"]
    got = []
    threads = [threading.Thread(target=lambda: got.append(chat(port)[1]["choices"])) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert got == [want] * 4


STORY = [{"role": "user", "content": "Write a very long story about a dragon."}]


def open_stream(port):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": STORY, "stream": True, "temperature": 0}))
    r = c.getresponse()
    r.read(200)
    return c, r


def test_a_short_request_finishes_during_a_long_one(server, port):
    c, r = open_stream(port)
    assert chat(port, max_tokens=1)[0] == 200
    assert len(server.scheduler.running) == 1  # the story is still going
    r.close()
    c.close()


def test_disconnecting_frees_the_engine(server, port):
    c, r = open_stream(port)
    assert server.scheduler.running
    r.close()
    c.close()
    steps = server.scheduler.steps
    wait_until(lambda: not server.scheduler.running)
    assert server.scheduler.steps - steps < 50  # the full story takes about 200


def test_overload_is_reported(server, port, monkeypatch):
    monkeypatch.setattr(server.scheduler, "max_waiting", 0)
    status, reply = chat(port)
    assert status == 503 and reply["error"]["message"]


def test_engine_failure_is_reported_and_survived(server, port, monkeypatch, capfd):
    def broken(batch):
        raise RuntimeError("SECRET")

    with monkeypatch.context() as m:
        m.setattr(server.model, "step", broken)
        status, reply = chat(port)
        assert status == 500 and "SECRET" not in json.dumps(reply)
        _, data = call(port, "POST", "/v1/chat/completions", {"messages": ASK, "stream": True})
        assert b"error" in data and b"[DONE]" not in data
    assert "SECRET" not in capfd.readouterr().err
    assert chat(port, max_tokens=1)[0] == 200


def test_prompts_are_not_logged(port, capfd):
    chat(port, messages=[{"role": "user", "content": "SECRET"}], max_tokens=1)
    call(port, "GET", "/nope?SECRET")
    chat(port, messages=[{"role": "SECRET", "content": "SECRET"}])
    captured = capfd.readouterr()
    assert "SECRET" not in captured.out + captured.err
