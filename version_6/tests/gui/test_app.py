"""
The window, driven as a person would drive it (DESIGN.md §4.6b). Skipped where there is no display.

What is checked is what version_5's window got wrong first: a whole run works through the buttons'
own handlers with the game on a worker; a profile named in the box records the game; and closing
mid-prompt unwinds the worker rather than leaving it holding the window.
"""
import gc
import time

import pytest

from version_6.src.bot import field
from version_6.src.gui.phrasing import describe
from version_6.src.rules.size import CRAMPED

tk = pytest.importorskip('tkinter')


@pytest.fixture
def app(walked, tmp_path):
    from version_6.src.gui.app import App
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('no display')
    #: never shown: the window works the same withdrawn, and a test run should not pop one up
    root.withdraw()
    ev, into, _ = walked
    got = App(root, lambda: field.open_field(ev, CRAMPED, into), CRAMPED, worlds=10,
              profiles=tmp_path)
    _until(got, lambda: got.field is not None)
    yield got
    if not got.closed:
        got.close()
    got = root = None
    gc.collect()


def _until(app, done, seconds=60):
    end = time.time() + seconds
    while not done():
        if time.time() > end:
            raise AssertionError('timed out')
        #: the queue the worker posts to, drained as the window's own timer would, and Tk's
        #: idle work -- never `update`, which on macOS waits on events a withdrawn window
        #: does not get
        app.drain()
        if not app.closed:
            app.root.update_idletasks()
        time.sleep(0.01)


def _play_along(app, stop_after=None):
    """Answer whatever is asked with the first legal thing, through the window's own handler."""
    def step():
        if app.running is None:
            return True
        if app.asking is None or app.asking.open is None:
            return False
        serial, kind = app.asking.open
        state = app.state
        if kind == 'continue':
            if stop_after is not None and stop_after():
                app.stop()
                return False
            app._answer(serial, kind, True)
        elif kind == 'discard' and state is not None and state.starter is None:
            app._answer(serial, kind, tuple(sorted(state.held)[:CRAMPED.thrown]))
        elif kind == 'lay' and state is not None and state.starter is not None:
            app._answer(serial, kind, int(state.legal()[0]))
        return False
    _until(app, step)


def _log(app):
    return app.log.get('1.0', 'end')


def test_a_game_plays_through_the_window_and_lands_in_the_named_profile(app, tmp_path):
    app.profile_var.set('Tester')
    app.mode_var.set('play')
    app.start()
    _play_along(app)
    text = _log(app)
    assert 'hand 1 from' in text and 'won' in text and 'recorded as game 1' in text
    assert (tmp_path / 'tester' / 'games.jsonl').exists()
    assert 'tester' in app.profile_box.cget('values')


def test_a_drill_runs_until_stopped_between_hands(app):
    app.mode_var.set('drill')
    app.start()
    _play_along(app, stop_after=lambda: len(app.running.turns) >= 2
                if hasattr(app.running, 'turns') else False)
    text = _log(app)
    assert text.count('hand 1 from pone 0 - dealer 0') == 1 and 'hand 2 from' in text
    assert 'a hand' in text


def test_closing_mid_prompt_unwinds_the_worker(app):
    app.mode_var.set('play')
    app.start()
    _until(app, lambda: app.asking is not None and app.asking.open is not None)
    worker = app.worker
    app.close()
    worker.join(timeout=10)
    assert not worker.is_alive()


def test_the_estimate_reads_the_profile_it_is_named(app):
    app.profile_var.set('Tester')
    app.mode_var.set('play')
    app.start()
    _play_along(app)
    app.estimate()
    _until(app, lambda: 'expected win rate' in _log(app))


def test_the_buttons_keep_their_room_and_the_table_scrolls(app):
    """A short window squeezes what was packed last; the buttons must not be it."""
    holder = app.actions.master
    assert holder.pack_slaves()[0] is app.actions
    assert isinstance(app.hand.master.master, tk.Canvas), 'the rows live in a scrolling canvas'


def test_at_a_hand_s_end_the_pile_shows_every_card_laid(app):
    """
    The play goes on without asking the person after their last real choice -- the bot's lays,
    their own forced last card -- and the table must still show the whole hand when it ends.
    """
    app.mode_var.set('drill')
    app.start()
    seen = []

    def at_end():
        turns = getattr(app.running, 'turns', None)
        if turns:
            app.drain()
            cards = [one for one in app.pile.winfo_children() if one.winfo_children()]
            seen.append((len(cards), len(turns[-1].record.lays)))
        return len(seen) >= 3
    _play_along(app, stop_after=at_end)
    assert seen and all(drawn == laid for drawn, laid in seen), seen


def test_a_go_is_logged_and_marked_on_the_pile(app):
    app.mode_var.set('drill')
    app.start()
    _play_along(app, stop_after=lambda: 'go (count' in _log(app))
    _until(app, lambda: app.running is None)
    assert 'cannot play: go (count' in _log(app)
    assert app._goes, 'the pass is kept for the pile to draw'


def test_a_mistake_is_listed_and_its_position_put_back_on_the_table(app):
    """
    version_5's look-back: each mistake is listed as its hand ends, and picking one draws the
    position it was made in with the alternatives in the log -- refused while a move is asked.
    """
    app.mode_var.set('drill')
    app.start()
    _play_along(app, stop_after=lambda: bool(app.found))
    _until(app, lambda: app.running is None)
    assert app.mistakes.size() == len(app.found) >= 1
    one = app.found[0]
    app._step(1)
    assert app.mistakes.curselection() == (0,)
    text = _log(app)
    assert describe(one, CRAMPED).splitlines()[0] in text and '<- you' in text
    assert 'looking back' in app.role_label.cget('text')
    drawn = [w for w in app.hand.winfo_children() if w.winfo_children()]
    assert len(drawn) == len(one.snapshot.held)


def test_a_finished_run_offers_the_next_one_where_continue_was(app):
    app.mode_var.set('drill')
    app.start()
    _play_along(app, stop_after=lambda: bool(getattr(app.running, 'turns', None)))
    _until(app, lambda: app.running is None)
    buttons = app.actions.winfo_children()
    assert [one.cget('text') for one in buttons] == ['new drill']
    buttons[0].invoke()
    assert app.running is not None, 'it starts the next run, as start does'
    app.stop()
    _until(app, lambda: app.running is None)
