import threading

import pytest
import torch
from test_generate import tiny, uncached  # noqa: F401 (fixture)

from minillm import scheduler as sched
from minillm.scheduler import Busy, Scheduler


@pytest.fixture(autouse=True)
def small_blocks(monkeypatch):
    monkeypatch.setattr(sched, "BLOCK", 8)
    monkeypatch.setattr(sched, "PREFILL_TOKENS", 6)


def drain(seq):
    """(tokens so far, how it finished or None)"""
    out = []
    while not seq.events.empty():
        e = seq.events.get()
        if not isinstance(e, int):
            return out, e
        out.append(e)
    return out, None


def run(s, limit=2000):
    for _ in range(limit):
        if not s.step():
            return
        assert s.kv_used <= s.kv_tokens
        assert len(s.running) <= s.max_batch
    raise AssertionError("scheduler never finished")


PROMPTS = [[i + 1] * (3 + 4 * i) for i in range(6)]


def test_batched_replies_match_running_alone(tiny):
    s = Scheduler(tiny, kv_tokens=1024, max_batch=4)
    seqs = [s.submit(p, 15) for p in PROMPTS]
    run(s)
    assert [drain(q) for q in seqs] == [(uncached(tiny, p, 15), "length") for p in PROMPTS]
    assert s.kv_used == 0


def test_new_requests_join_while_others_are_running(tiny):
    s = Scheduler(tiny, kv_tokens=1024)
    first = s.submit([1, 2], 40)
    for _ in range(5):
        s.step()
    second = s.submit([3, 4], 3)
    for _ in range(4):
        s.step()
    assert drain(second) == (uncached(tiny, [3, 4], 3), "length")
    assert first in s.running


def test_a_long_prompt_does_not_stall_running_replies(tiny):
    s = Scheduler(tiny, kv_tokens=1024)
    talking = s.submit([1, 2], 60)
    s.step()
    drain(talking)
    s.submit([5] * 60, 1)
    for _ in range(10):  # the prompt needs ten steps of six tokens
        s.step()
        assert len(drain(talking)[0]) == 1


def test_memory_pressure_pauses_and_resumes_without_changing_replies(tiny):
    s = Scheduler(tiny, kv_tokens=64, max_batch=4)
    prompts = [[i + 1] * 5 for i in range(4)]
    seqs = [s.submit(p, 40) for p in prompts]
    run(s)
    assert s.preemptions > 0
    assert [drain(q) for q in seqs] == [(uncached(tiny, p, 40), "length") for p in prompts]


def test_sampling_survives_a_pause(tiny):
    def go(kv):
        s = Scheduler(tiny, kv_tokens=kv, max_batch=4)
        seqs = [s.submit([i + 1] * 5, 40, temperature=1.0, seed=i) for i in range(4)]
        run(s)
        return [drain(q) for q in seqs], s.preemptions

    calm, tight = go(1024), go(64)
    assert calm[1] == 0 and tight[1] > 0
    assert calm[0] == tight[0]


def test_requests_start_in_order(tiny):
    s = Scheduler(tiny, kv_tokens=64, max_batch=8)
    big = [s.submit([i + 1] * 30, 2) for i in range(3)]
    small = s.submit([9], 2)
    s.step()
    assert small not in s.running  # it fits, but must not starve the others
    run(s)
    assert all(drain(q)[1] == "length" for q in [*big, small])


def test_stop_tokens_end_a_reply(tiny):
    full = uncached(tiny, [1, 2, 3], 10)
    s = Scheduler(tiny, kv_tokens=128)
    q = s.submit([1, 2, 3], 10, stop_ids={full[4]})
    run(s)
    assert drain(q) == (full[: full.index(full[4])], "stop")


def test_cancelling_frees_memory(tiny):
    s = Scheduler(tiny, kv_tokens=1024, max_batch=1)
    running, waiting = s.submit([1], 50), s.submit([2], 50)
    s.step()
    running.cancel()
    waiting.cancel()
    assert not s.step()
    assert s.kv_used == 0 and not s.running


def test_limits(tiny):
    s = Scheduler(tiny, kv_tokens=64, max_waiting=1)
    for prompt, n in (([], 1), ([1], 0), ([1] * 60, 10)):
        with pytest.raises(ValueError):
            s.submit(prompt, n)
    s.submit([1], 1)
    with pytest.raises(Busy):
        s.submit([1], 1)
    with pytest.raises(ValueError):
        Scheduler(tiny, kv_tokens=4)


def test_a_failed_step_ends_its_requests_only(tiny, monkeypatch):
    s = Scheduler(tiny, kv_tokens=1024)
    thread = threading.Thread(target=s.run)
    thread.start()
    try:
        with monkeypatch.context() as m:
            m.setattr(tiny, "step", lambda batch: 1 / 0)
            assert isinstance(s.submit([1], 5).events.get(timeout=5), ZeroDivisionError)
        assert s.submit([1], 5).events.get(timeout=5) == uncached(tiny, [1], 1)[0]
    finally:
        s.close()
        thread.join(5)
    assert not thread.is_alive()


def test_closing_ends_unfinished_requests(tiny):
    s = Scheduler(tiny, kv_tokens=1024)
    q = s.submit([1], 5)
    s.close()
    s.run()
    assert isinstance(q.events.get(timeout=5), Exception)
    with pytest.raises(RuntimeError):
        s.submit([1], 5)


def test_paused_requests_keep_their_place(tiny):
    s = Scheduler(tiny, kv_tokens=64, max_batch=4)
    seqs = [s.submit([i + 1] * 5, 40) for i in range(6)]
    finished = []
    while s.step():
        finished += [q for q in seqs if q not in finished and drain(q)[1]]
    assert s.preemptions > 0
    assert [seqs.index(q) for q in finished] == list(range(6))
