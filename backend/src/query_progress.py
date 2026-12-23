"""Request-scoped timing events for the chat progress stream."""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

progress = ContextVar[Callable[[str, str, float], None] | None]("query_progress", default=None)
answer_delta = ContextVar[Callable[[str], None] | None]("answer_delta", default=None)


@contextmanager
def timed_step(name: str):
    notify = progress.get()
    if notify is None:
        yield
        return
    started = perf_counter()
    notify(name, "running", 0)
    try:
        yield
    except Exception:
        notify(name, "failed", (perf_counter() - started) * 1000)
        raise
    else:
        notify(name, "done", (perf_counter() - started) * 1000)
