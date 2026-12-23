"""
The worker-to-window bridge, without a display (version_5 §13.10's three threading defects).
"""
import queue
import threading

import pytest

from version_6.src.gui.asking import Asking, Stopped


def _bridge():
    posted = queue.Queue()
    asking = Asking(posted.put)
    seen = queue.Queue()
    asking.on_ask = lambda serial, kind, state, last: seen.put((serial, kind))
    return asking, posted, seen


def _ask_on_worker(asking, kind):
    out = queue.Queue()

    def work():
        try:
            out.put(asking(kind, None))
        except Stopped:
            out.put(Stopped)
    threading.Thread(target=work, daemon=True).start()
    return out


def _drawn(posted, seen):
    posted.get(timeout=5)()
    return seen.get(timeout=5)


def test_a_question_takes_only_an_answer_tagged_for_it():
    asking, posted, seen = _bridge()
    out = _ask_on_worker(asking, 'lay')
    serial, kind = _drawn(posted, seen)
    assert not asking.answer(serial, 'discard', (1, 2)), 'the wrong kind is refused'
    assert not asking.answer(serial + 7, 'lay', 3), "another question's serial is refused"
    assert asking.answer(serial, kind, 5)
    assert out.get(timeout=5) == 5


def test_a_second_click_cannot_answer_the_next_question():
    asking, posted, seen = _bridge()
    out = _ask_on_worker(asking, 'lay')
    serial, kind = _drawn(posted, seen)
    assert asking.answer(serial, kind, 5)
    assert out.get(timeout=5) == 5
    assert not asking.answer(serial, kind, 6), 'the question is closed'
    out = _ask_on_worker(asking, 'lay')
    second, _ = _drawn(posted, seen)
    assert second != serial
    assert asking.answer(second, 'lay', 9)
    assert out.get(timeout=5) == 9, 'the stale click was never taken as this answer'


def test_stop_unwinds_a_blocked_worker_and_every_later_question():
    asking, posted, seen = _bridge()
    out = _ask_on_worker(asking, 'discard')
    _drawn(posted, seen)
    asking.stop()
    assert out.get(timeout=5) is Stopped
    with pytest.raises(Stopped):
        asking('lay', None)
