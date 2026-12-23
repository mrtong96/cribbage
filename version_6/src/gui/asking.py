"""
The bridge between a game on a worker thread and a window on the main one (version_5 §13.10).

**The game loop must not run on the UI thread.** The driver calls a person's `ask` for each
decision and that call blocks; blocking Tk's event loop freezes the window. So the game runs on a
worker, `ask` blocks on a queue there, and everything the worker wants drawn is a closure handed to
`post` -- which the window drains on its own thread. Nothing here imports Tk, so the protocol is
tested without a display.

**Every request is tagged, and an answer must match it.** version_5 found the window's two worst
defects here: a stale button stayed live after a question closed, so its click was queued as the
answer to the *next* question; and a prompt answered twice let the worker take the second click as
the answer to the following decision, putting every move after it off by one -- silent, legal, and
wrong. So a request carries a serial and a kind, anything queued before it is dropped, and an answer
with another serial or kind is ignored.

**Closing unwinds a blocked worker.** A worker waiting on an answer that is never coming holds the
whole window alive past the interpreter that owns it, which version_5 saw as an intermittent abort.
`stop` puts a sentinel on the queue and the waiting `ask` raises `Stopped`.
"""
from __future__ import annotations

import queue
import threading


class Stopped(Exception):
    """The window closed, or the run was stopped, while a question was open."""


_STOP = object()


class Asking:
    """
    `ask(kind, state, last)` for a `Human` on a worker thread, answered from the main thread.

    `on_ask(serial, kind, state, last)` is set by the window and is what draws the question; it
    is called **through `post`**, so on the window's thread. `answer(serial, kind, value)` is how
    a click replies.
    """

    def __init__(self, post):
        self.post = post
        self.on_ask = None
        self._answers = queue.Queue()
        self._lock = threading.Lock()
        self._serial = 0
        self.open = None
        self.stopped = False

    def __call__(self, kind: str, state, last=None):
        if self.stopped:
            raise Stopped()
        with self._lock:
            self._serial += 1
            serial = self._serial
            #: anything queued before this question was asked answers an older one
            while True:
                try:
                    got = self._answers.get_nowait()
                except queue.Empty:
                    break
                if got is _STOP:
                    raise Stopped()
            self.open = (serial, kind)
        if self.on_ask is not None:
            self.post(lambda: self.on_ask(serial, kind, state, last))
        while True:
            got = self._answers.get()
            if got is _STOP:
                raise Stopped()
            at, what, value = got
            if at == serial and what == kind:
                with self._lock:
                    self.open = None
                return value

    def answer(self, serial: int, kind: str, value) -> bool:
        """Reply to question `serial`. Returns whether it is the question still open."""
        with self._lock:
            live = self.open == (serial, kind)
        if live:
            self._answers.put((serial, kind, value))
        return live

    def stop(self) -> None:
        """Unwind whatever is waiting, now and for any question asked after this."""
        self.stopped = True
        self._answers.put(_STOP)
