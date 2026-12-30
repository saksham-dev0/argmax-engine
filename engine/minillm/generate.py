"""Generates one reply, without a server."""

from . import scheduler


def generate(model, prompt, max_new, stop_ids=(), temperature=0.0, top_p=1.0, seed=None):
    """Yield up to max_new token ids, ending early (and silently) at a stop id."""
    engine = scheduler.Scheduler(model, kv_tokens=len(prompt) + max_new + scheduler.BLOCK, max_batch=1)
    seq = engine.submit(prompt, max_new, stop_ids, temperature, top_p, seed)
    while engine.step():
        while not seq.events.empty():
            event = seq.events.get()
            if not isinstance(event, int):
                return
            yield event
