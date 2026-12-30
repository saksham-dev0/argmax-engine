"""Runs many conversations through the model together (continuous batching).

Reading the weights from memory is the slow part of a step, and one read can
serve every conversation in the batch. Requests join and leave between steps,
so nobody waits for a whole batch to finish.

Cached keys and values share a fixed budget, counted in tokens. Conversations
take blocks of it as they grow. When it runs out, the newest one is paused: its
cache is dropped, then rebuilt from its tokens once there is room. The oldest
conversation is never paused for a newer one, so work always completes.
"""

import queue
import sys
import threading
from collections import deque

import torch

from .sampling import sample

BLOCK = 128  # cache memory is handed out in blocks of this many tokens
PREFILL_TOKENS = 256  # most prompt tokens per step, so replies keep flowing


class Busy(RuntimeError):
    """Too many requests are already waiting."""


class Sequence:
    """One conversation. Its events are token ids, then "stop", "length" or an exception."""

    def __init__(self, prompt, max_new, stop_ids, temperature, top_p, seed):
        self.tokens = list(prompt)
        self.limit = len(prompt) + max_new
        self.stop_ids, self.temperature, self.top_p = stop_ids, temperature, top_p
        self.rng = torch.Generator()
        if seed is None:
            self.rng.seed()
        else:
            self.rng.manual_seed(seed)
        self.cache = None
        self.cancelled = False
        self.events = queue.SimpleQueue()

    def cancel(self):
        """Stop at the next step. No further events are promised."""
        self.cancelled = True

    @property
    def pending(self):
        """Tokens the model has not seen since the cache was last empty."""
        return len(self.tokens) - self.cache.length


class Scheduler:
    """Call step() repeatedly from one thread, or run() to do so until close().

    submit(), close() and Sequence.cancel() may be called from any thread.
    """

    def __init__(self, model, kv_tokens, max_batch=16, max_waiting=64):
        self.model = model
        self.kv_tokens = kv_tokens // BLOCK * BLOCK
        if not self.kv_tokens:
            raise ValueError(f"kv_tokens must be at least {BLOCK}")
        self.max_batch, self.max_waiting = max_batch, max_waiting
        self.running = []  # oldest first
        self.waiting = deque()  # all newer than anything running
        self.steps = self.preemptions = 0
        self._closed = False
        self._changed = threading.Condition()  # guards waiting and _closed

    @property
    def kv_used(self):
        return sum(s.cache.capacity for s in self.running)

    def submit(self, prompt, max_new, stop_ids=(), temperature=0.0, top_p=1.0, seed=None):
        if not prompt or max_new < 1:
            raise ValueError("a prompt and at least one new token are needed")
        limit = min(self.model.config.max_tokens, self.kv_tokens)
        if len(prompt) + max_new > limit:
            raise ValueError(f"{len(prompt) + max_new} tokens requested, limit is {limit}")
        seq = Sequence(prompt, max_new, stop_ids, temperature, top_p, seed)
        with self._changed:
            if self._closed:
                raise RuntimeError("engine is shutting down")
            if len(self.waiting) >= self.max_waiting:
                raise Busy("too many requests are waiting")
            self.waiting.append(seq)
            self._changed.notify()
        return seq

    def step(self):
        """Advance every running conversation. Returns False if there was nothing to do."""
        self.running = [s for s in self.running if not s.cancelled]
        self._admit()
        batch = self._plan()
        if not batch:
            return False
        logits = self.model.step([(s.tokens[s.cache.length :][:take], s.cache) for s, take in batch])
        self.steps += 1
        for (seq, _), scores in zip(batch, logits):
            if seq.pending == 0:  # otherwise its prompt is only partly read
                self._advance(seq, scores)
        return True

    def _admit(self):
        """Start waiting requests in order, while there is room."""
        with self._changed:
            self.waiting = deque(s for s in self.waiting if not s.cancelled)
            while self.waiting and len(self.running) < self.max_batch:
                seq = self.waiting[0]
                need = _blocks(len(seq.tokens))
                # Leave each running conversation a block to grow into. Without
                # it, a newcomer would often be paused again straight away.
                if self.kv_used + need + len(self.running) * BLOCK > self.kv_tokens:
                    break
                self.waiting.popleft()
                seq.cache = self.model.new_cache()
                self.running.append(seq)
                seq.cache.grow(need)

    def _plan(self):
        """Choose (conversation, token count) pairs for this step, oldest first."""
        batch, budget = [], PREFILL_TOKENS
        for seq in list(self.running):
            if seq.cache is None:  # paused earlier in this loop
                continue
            if seq.pending == 1:
                if self._make_room(seq):
                    batch.append((seq, 1))
            elif budget:
                take = min(seq.pending, budget)
                budget -= take
                batch.append((seq, take))
        return batch

    def _make_room(self, seq):
        """Grow a full cache, pausing the newest conversations if memory is short."""
        need = _blocks(len(seq.tokens))
        while self.kv_used - seq.cache.capacity + need > self.kv_tokens:
            newest = self.running.pop()
            newest.cache = None
            self.preemptions += 1
            with self._changed:
                self.waiting.appendleft(newest)
            if newest is seq:
                return False
        seq.cache.grow(need)
        return True

    def _advance(self, seq, scores):
        token = sample(scores, seq.temperature, seq.top_p, seq.rng)
        if token in seq.stop_ids:
            return self._finish(seq, "stop")
        seq.tokens.append(token)
        seq.events.put(token)
        if len(seq.tokens) == seq.limit:
            self._finish(seq, "length")

    def _finish(self, seq, event):
        self.running.remove(seq)
        seq.cache = None
        seq.events.put(event)

    def run(self):
        """Step until close(). A failed step ends the requests that were in it."""
        while not self._closed:
            try:
                if self.step():
                    continue
            except Exception as e:
                print(f"engine step failed: {type(e).__name__}", file=sys.stderr)
                for seq in list(self.running):
                    self._finish(seq, e)
                continue
            with self._changed:
                self._changed.wait_for(lambda: self.waiting or self._closed)
        for seq in list(self.running):
            self._finish(seq, RuntimeError("engine is shutting down"))
        with self._changed:
            while self.waiting:
                self.waiting.popleft().events.put(RuntimeError("engine is shutting down"))

    def close(self):
        with self._changed:
            self._closed = True
            self._changed.notify()


def _blocks(tokens):
    """Round up to whole blocks."""
    return -(-tokens // BLOCK) * BLOCK
