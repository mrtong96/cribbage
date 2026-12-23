"""
The windowed renderer, and the one thing in it that is not layout.

**The threading split is the claim.** The driver calls back into a player for each decision, so a
human must block -- and blocking tkinter's event loop freezes the window. The worker therefore owns
the game and the main thread owns the widgets, with a queue each way. A renderer that got this
wrong would still look correct in a screenshot and hang the first time a person was asked
something, so the test that matters drives a whole game through the real machinery and insists it
finishes.

Skipped where no display is available, since `Tk()` is what fails there and nothing in this file
is meaningful without it.
"""
import queue
import threading

import pytest

tk = pytest.importorskip('tkinter')

from version_5.src.gui import assets as assetmod
from version_5.src.gui import app as appmod
from version_5.src.gui.app import COLOURS, LIFT, App, Asking
from version_5.src.gui.phrasing import bucket
from version_5.src.ladder.rung import RandomPlayer
from version_5.src.rules.seats import Player, Seat
from version_5.src.rules.size import MINI as S
from version_5.src.trainer.review import WIN, Cost, Review


@pytest.fixture
def root():
    """
    A hidden window per test, torn down in the order Tk requires.

    **The collection happens before the destroy, and that is not tidiness.** A `PhotoImage` or a
    `StringVar` finalised after its interpreter is gone calls into freed memory and aborts the
    process -- not an exception, a `Fatal Python error`. Each test drops its `App` when it
    returns, so collecting here frees those while the interpreter that owns them is still alive.
    One test in isolation never shows it; a file of them does.
    """
    import gc

    try:
        got = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f'no display: {exc}')
    got.withdraw()
    yield got
    # a worker still blocked on a prompt holds its `App` and every Tk object in it, so closing
    # comes before collecting and collecting comes before destroying. Through the registry rather
    # than a heap scan: `gc.get_objects()` walks everything numba and scipy have loaded, which is
    # slow enough per test to look like a hang
    for one in list(appmod.LIVE):
        one.close()
    gc.collect()
    got.destroy()


class Advisor:
    def discard(self, state, chosen):
        got = tuple(sorted(int(c) for c in chosen))
        return Review(kind='discard', board=(0, 0), seat=state.seat, chosen=got,
                      costs=(Cost((-1, -1), 0.0, 0.0), Cost(got, 0.4, 8.0)), unit=WIN)

    def choose(self, state, chosen):
        return Review(kind='play', board=(0, 0), seat=state.seat, chosen=int(chosen),
                      costs=(Cost(-1, 0.0, 0.0), Cost(int(chosen), 0.3, 6.0)), unit=WIN)


# --- the split ----------------------------------------------------------------------------------

def test_the_bridge_blocks_the_worker_until_the_main_thread_answers(root):
    """
    `Asking` is the whole handover: the worker blocks, the main thread is free to draw.

    Tested without a game, because what could break is the handshake and not the cribbage.
    """
    drawn = []

    class Fake:
        def post(self, action):
            drawn.append(action)

    got = Asking(Fake())
    out: queue.Queue = queue.Queue()

    def worker():
        out.put(got('discard', None, None))

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout=0.5)
    assert thread.is_alive(), 'the worker must block until it is answered'
    assert drawn, 'the prompt was never posted to the main thread'

    got.answer((3, 4))
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert out.get(timeout=1.0) == (3, 4)


def test_the_worker_never_touches_a_widget_directly(root):
    """
    Posted closures are what cross the boundary, and the queue is what holds them until the main
    thread drains it. Nothing runs until `_pump` does.
    """
    app = App(root, size=S)
    marks = []
    app.post(lambda: marks.append('ran'))
    assert marks == [], 'a posted action must wait for the main thread'
    app._pump()
    assert marks == ['ran']


def test_a_whole_game_finishes_through_the_window(root):
    """
    **The end-to-end claim.** A scripted person answers every prompt, the worker drives the real
    session, and the game reaches a winner -- which it cannot do if the handover deadlocks.
    """
    import time

    app = App(root, size=S, advisor_for=lambda board, dealer: Advisor(), seed=4,
              opponent=RandomPlayer(S, seed=6))
    app.start()

    # **the pump runs here, on the main thread**, exactly as `root.after` would drive it. Draining
    # it from another thread is what Tk refuses, and that refusal is the contract being enforced
    deadline = time.time() + 60
    while time.time() < deadline:
        app._pump()
        if app.session is not None and app.session.record is not None:
            break
        if str(app.continue_button['state']) == 'normal':
            app._continue()                       # the hand's show has been read
        if app.waiting:
            if app.kind == 'discard':
                for card in list(app.state.held)[:app.state.size.thrown]:
                    app._clicked(card)
                app._confirm()
            else:
                app._clicked(int(app.state.legal[0]))
        time.sleep(0.002)

    assert app.session is not None
    assert app.session.record is not None, 'the game never finished'
    assert app.session.record.winner is not None
    assert max(app.session.record.scores.values()) >= S.target


def test_a_second_click_on_one_prompt_is_ignored(root):
    """
    The worker takes exactly one answer off the queue, so a double click would be read as the
    answer to the *next* question and every decision after it would be off by one.
    """
    app = App(root, size=S)
    app.kind, app.waiting = 'play', True
    app._clicked(3)
    app._clicked(4)
    assert app.asking.answers.qsize() == 1
    assert app.asking.answers.get() == 3


def test_a_worker_that_dies_reports_rather_than_hanging(root):
    """
    A background thread that raises leaves the window waiting forever with no sign why, which
    reads to a person as the solver having stopped. The failure has to reach the log.
    """
    app = App(root, size=S)

    class Broken:
        def reseed(self, seed):
            return self

        def discard(self, state):
            raise RuntimeError('deliberate')

        def choose(self, state):
            raise RuntimeError('deliberate')

    app.spectate = True
    app.opponent = Broken()
    app.start()
    for _ in range(200):
        app._pump()
        if 'stopped' in app.status.get():
            break
    assert 'stopped' in app.status.get()
    assert 'deliberate' in app.log.get('1.0', 'end')


# --- what is shown ------------------------------------------------------------------------------

def test_hints_are_off_unless_asked_for(root):
    """§13.3's default, and the widget that would quietly undo it."""
    assert App(root, size=S).hints.get() is False
    assert App(root, size=S, hints=True).hints.get() is True


def test_every_bucket_has_a_colour_and_fine_is_green():
    """
    §13.4: green has to be the default reading, because most decisions are fine and an interface
    that paints everything a warning colour teaches nothing.
    """
    for cost, unit in ((0.0, WIN), (0.01, WIN), (1.0, WIN), (0.1, 'points')):
        assert bucket(cost, unit) in COLOURS
    assert COLOURS['fine'] == '#2e7d32'


def test_the_assets_are_optional(root):
    """A missing deck falls back to text rather than refusing to draw (§13.3)."""
    assert App(root, size=S, images=False).images is None
    got = assetmod.CardImages(assetmod.HAND_HEIGHT, S, root='/nonexistent')
    assert got.directory is None and got.get(0) is None


def test_a_window_loads_its_own_cards(root):
    """An `App` is usable without a launcher knowing that cards have pictures."""
    app = App(root, size=S)
    assert app.images is not None, 'the deck is present, so it should have been loaded'
    assert app.images.get(0) is not None


# --- clicking cards -----------------------------------------------------------------------------

def prompted(app, state, kind='discard'):
    """Put a prompt on screen the way the worker would, without a worker."""
    app.prompt(kind, state, None)
    return app.labels


def test_every_card_in_hand_is_clickable_for_the_crib(root):
    """
    §13.3: a discard is made by clicking cards, so every card the seat holds must carry a binding.

    Checked as the binding rather than as the handler, because what breaks is the wiring -- a
    card drawn but never bound looks identical and simply does nothing when pressed.
    """
    from version_5.src.rules import cards as cardmod
    from version_5.src.state.player import PlayerState

    app = App(root, size=S, images=False)
    six = cardmod.hand('AS 2H 3D 4C 5S AH', S)
    state = PlayerState(Seat.PONE, six, (), None, (), (), 0, 6, (0, 0), S)
    labels = prompted(app, state)

    assert len(labels) == len(six)
    for card, label in labels:
        assert label.bind('<Button-1>'), f'{cardmod.render(card, S)} is drawn but not clickable'


def test_clicking_toggles_the_selection_and_arms_the_throw(root):
    """The gold border and the button are the whole of the discard interaction."""
    from version_5.src.gui.app import FELT, SELECTED
    from version_5.src.gui.human import shown
    from version_5.src.rules import cards as cardmod
    from version_5.src.state.player import PlayerState

    app = App(root, size=S, images=False)
    six = cardmod.hand('AS 2H 3D 4C 5S AH', S)
    state = PlayerState(Seat.PONE, six, (), None, (), (), 0, 6, (0, 0), S)
    holders = dict(prompted(app, state))
    order = shown(state)

    assert str(app.confirm['state']) == 'disabled'
    app._clicked(order[0])
    # the *frame* carries the selection: a border on the label is what macOS declines to paint
    assert holders[order[0]].cget('bg') == SELECTED
    assert str(app.confirm['state']) == 'disabled', 'one card is not a throw'

    app._clicked(order[1])
    assert str(app.confirm['state']) == 'normal', f'{S.thrown} chosen, so the throw is armed'

    app._clicked(order[0])                                # clicking again puts it back
    assert holders[order[0]].cget('bg') == FELT
    assert str(app.confirm['state']) == 'disabled'


def test_a_click_reaches_the_handler_through_tk(root):
    """
    The binding delivers, not just exists.

    Generated on the widget rather than simulated, so the path a finger takes is the path tested.
    """
    from version_5.src.rules import cards as cardmod
    from version_5.src.state.player import PlayerState

    root.deiconify()
    app = App(root, size=S, images=False)
    six = cardmod.hand('AS 2H 3D 4C 5S AH', S)
    state = PlayerState(Seat.PONE, six, (), None, (), (), 0, 6, (0, 0), S)
    labels = dict(prompted(app, state))
    root.update()

    from version_5.src.gui.human import shown

    first = shown(state)[0]
    labels[first].event_generate('<Button-1>', x=2, y=2)
    root.update()
    assert app.selected == [first], 'the click did not reach the handler'


def test_only_a_legal_card_is_clickable_during_the_play(root):
    """A card that cannot be laid is drawn greyed and carries no binding (§5.10)."""
    from version_5.src.rules import cards as cardmod
    from version_5.src.state.player import PlayerState

    app = App(root, size=S, images=False)
    # at a count of 27 the four reaches the limit exactly and either five overshoots it
    held = cardmod.hand('5S 5H 4C', S)
    state = PlayerState(Seat.PONE, held, (), cardmod.hand('2D', S)[0], (), (), 27, 2, (0, 0), S)
    legal = set(state.legal)
    assert legal and len(legal) < len(held), 'this position needs both kinds of card'

    for card, label in prompted(app, state, kind='play'):
        assert bool(label.bind('<Button-1>')) is (card in legal)


# --- the drill ----------------------------------------------------------------------------------

def test_the_window_offers_the_drill(root):
    """§13.3's mode has to be reachable without a command line."""
    app = App(root, size=S, images=False)
    assert 'drill' in app.mode_box['values']
    assert app.mode.get() == 'play', 'a window opens on a game'


def test_the_drill_runs_from_the_window_and_stops_when_asked(root):
    """
    A drill has no end of its own (§13.3), so the button stops it -- and it stops **between**
    hands rather than mid-decision, because the worker watches the flag instead of being killed.
    """
    import time

    app = App(root, size=S, images=False, seed=4, mode='drill',
              opponent=RandomPlayer(S, seed=6))
    app.start()
    assert app.start_button['text'] == 'stop'

    deadline = time.time() + 60
    while time.time() < deadline:
        app._pump()
        if app.session is not None and len(app.session.rounds) >= 2 and app.running:
            app.start()                               # the stop button
        if app.session is not None and not app.running and 'done' in app.status.get():
            break
        if str(app.continue_button['state']) == 'normal':
            app._continue()
        if app.waiting:
            if app.kind == 'discard':
                for card in list(app.state.held)[:app.state.size.thrown]:
                    app._clicked(card)
                app._confirm()
            else:
                app._clicked(int(app.state.legal[0]))
        time.sleep(0.002)

    assert app.session is not None and len(app.session.rounds) >= 2
    assert all(one.result.winner is None for one in app.session.rounds), 'a drill has no game'
    assert app.start_button['text'] == 'start'


def test_the_mode_is_read_on_the_main_thread_and_not_by_the_worker(root):
    """
    A `StringVar` is a Tk object, so reading it off the worker is the same violation as touching
    a widget there -- and Tk raises rather than tolerating it. `start` snapshots it.
    """
    app = App(root, size=S, images=False, mode='drill')
    assert app._mode == 'drill'
    app.mode.set('play')
    assert app._mode == 'drill', 'the snapshot is taken by start, not read live'
    app.running = True
    app.start()                                        # running, so this is the stop path
    assert app.running is False


# --- the play and the show ----------------------------------------------------------------------

def test_the_hand_is_drawn_sorted(root):
    """
    A person reads a sorted hand, and `gui.human.shown` is also the order a typed position is
    read against -- so drawing in any other order would put the labels and the parser at odds.
    """
    from version_5.src.gui.human import shown
    from version_5.src.rules import cards as cardmod
    from version_5.src.state.player import PlayerState

    app = App(root, size=S, images=False)
    six = cardmod.hand('5S 2H AD 4C 3S AH', S)
    state = PlayerState(Seat.PONE, six, (), None, (), (), 0, 6, (0, 0), S)
    drawn = [card for card, _ in prompted(app, state)]
    assert drawn == list(shown(state)) and drawn != list(six)


def test_a_card_laid_by_either_seat_reaches_the_pile(root):
    """
    **The reason the session has a lay observer.** Between this seat's prompts and the hand
    boundary a whole play happens, and without watching it the opponent's cards appear only when
    it is your turn again -- the last lays of a hand never appearing at all.
    """
    from version_5.src.rules import cards as cardmod
    from version_5.src.state.player import PlayerState

    app = App(root, size=S, images=False)
    app._clear_table()
    assert app.laid == []

    mine = cardmod.hand('5S', S)[0]
    theirs = cardmod.hand('4C', S)[0]
    state = PlayerState(Seat.PONE, (mine, theirs), (), cardmod.hand('2H', S)[0],
                        (), (), 0, 4, (0, 0), S)
    app._laid(Player.FIRST, state, mine)
    after = PlayerState(Seat.PONE, (theirs,), (), cardmod.hand('2H', S)[0],
                        (4,), (), 5, 4, (0, 0), S)
    app._laid(Player.SECOND, after, theirs)

    assert [one[0] for one in app.laid] == [mine, theirs], 'both seats reach the pile'
    assert app.count.get() == 'count 9', '5 then 4, onto a running count'
    assert [one[2] for one in app.laid] == [True, False], 'and each says whose it was'


def test_the_pile_keeps_the_order_it_was_laid_in_and_the_hand_does_not(root):
    """A hand is sorted because it is read; a pile is not, because its order is the play."""
    from version_5.src.rules import cards as cardmod
    from version_5.src.state.player import PlayerState

    app = App(root, size=S, images=False)
    app._clear_table()
    for card, total in ((cardmod.hand('5S', S)[0], 0), (cardmod.hand('AD', S)[0], 5)):
        state = PlayerState(Seat.PONE, (card,), (), None, (), (), total, 4, (0, 0), S)
        app._laid(Player.FIRST, state, card)
    assert [one[0] for one in app.laid] == list(cardmod.hand('5S AD', S)), 'not re-sorted'


def test_the_show_is_drawn_for_a_game_hand(root):
    """
    §5.3's counting is the part of a hand a person most wants to see and the part that goes by
    fastest, since nobody is asked anything during it.
    """
    from version_5.src.gui.session import Session

    app = App(root, size=S, images=False)
    got = Session({Player.FIRST: RandomPlayer(S, seed=1), Player.SECOND: RandomPlayer(S, seed=2)},
                  size=S, seed=9)
    got.play()
    record = got.record.hands[0]

    keeps, crib, starter, awards = app._show_of_record(record)
    assert starter == record.deal.starter
    for seat in (Seat.PONE, Seat.DEALER):
        assert len(keeps[seat]) == S.kept
        assert not set(keeps[seat]) & set(record.thrown[seat]), 'a keep is what was not thrown'
    assert len(crib) == S.crib
    assert sorted(crib) == crib, 'the crib is read, so it is sorted'

    app._draw_show(keeps, crib, starter, awards)
    assert app.showing.winfo_children(), 'nothing was drawn'


def test_the_show_of_a_drilled_hand_uses_the_keeps_it_already_carries(root):
    """A drill's `rules.hand.Hand` holds the keeps and the crib; a `HandRecord` does not."""
    from version_5.src.gui.drill import Drill

    app = App(root, size=S, images=False)
    got = Drill({Player.FIRST: RandomPlayer(S, seed=1), Player.SECOND: RandomPlayer(S, seed=2)},
                size=S, seed=9)
    one = got.once()
    keeps, crib, starter, awards = app._show_of_round(one)
    assert starter == one.result.starter
    assert keeps[Seat.PONE] == sorted(one.result.kept[Seat.PONE])
    assert crib == sorted(one.result.crib)
    app._draw_show(keeps, crib, starter, awards)
    assert app.showing.winfo_children()


# --- the drill's role -----------------------------------------------------------------------

def test_the_window_lets_you_pin_the_drill_to_one_role(root):
    """§13.3 alternates by default; pinning drills half the game deliberately."""
    app = App(root, size=S, images=False)
    assert app.rotate.get() == 'alternate'
    assert set(app.role_box['values']) == {'alternate', 'always dealer', 'always pone'}


def test_a_pinned_drill_deals_the_same_role_every_hand():
    """The drill decides this, not the window, so it is tested where the rule is."""
    from version_5.src.gui.drill import Drill

    players = {Player.FIRST: RandomPlayer(S, seed=1), Player.SECOND: RandomPlayer(S, seed=2)}
    pinned = Drill(players, size=S, seed=3, rotate=False, first_dealer=Player.FIRST)
    pinned.run(4)
    assert {one.dealer for one in pinned.rounds} == {Player.FIRST}


    swapped = Drill(players, size=S, seed=3, rotate=False, first_dealer=Player.SECOND)
    swapped.run(4)
    assert {one.dealer for one in swapped.rounds} == {Player.SECOND}


def test_the_drill_can_say_which_role_is_next_before_the_hand():
    """
    A drill starts every hand from nil-nil, so the board cannot tell you which role you hold --
    and nothing else would. The renderer asks before dealing.
    """
    from version_5.src.gui.drill import Drill

    players = {Player.FIRST: RandomPlayer(S, seed=1), Player.SECOND: RandomPlayer(S, seed=2)}
    got = Drill(players, size=S, seed=3)
    assert got.role_of(Player.FIRST, 0) is Seat.DEALER
    assert got.role_of(Player.FIRST, 1) is Seat.PONE
    assert got.role_of(Player.SECOND, 0) is Seat.PONE


# --- walking back through mistakes ---------------------------------------------------------------

def a_review(chosen, best, points, state, kind='discard', epsilon=0.0):
    from version_5.src.trainer.review import POINTS, Cost, Review

    return Review(kind=kind, board=(0, 0), seat=Seat.PONE, chosen=chosen,
                  costs=(Cost(best, 0.0, 0.0), Cost(chosen, float('nan'), points)),
                  unit=POINTS, epsilon=epsilon, snapshot=state)


def a_state():
    from version_5.src.rules import cards as cardmod
    from version_5.src.state.player import PlayerState

    six = cardmod.hand('5S 2H AD 4C 3S AH', S)
    return PlayerState(Seat.PONE, six, (), None, (), (), 0, 6, (0, 0), S)


def test_a_mistake_carries_the_position_it_was_made_from(root):
    """
    A verdict without its position leaves a learner with a number. §12.2's interesting moment is
    the hand, not the decimal.
    """
    from version_5.src.rules import cards as cardmod

    state = a_state()
    chosen = tuple(sorted(cardmod.hand('5S 2H', S)))
    best = tuple(sorted(cardmod.hand('AD AH', S)))
    app = App(root, size=S, images=False)
    app._remember([a_review(chosen, best, 2.47, state)])

    assert app.found and app.mistakes.size() == 1
    assert '2.47' in app.mistakes.get(0) and 'discard' in app.mistakes.get(0)

    app._replay(app.found[0])
    assert app.state is state
    assert len(app.hand.winfo_children()) == len(state.held), 'the hand is back on the table'
    assert 'best was' in app.prompted.get()


def test_a_replayed_position_is_not_playable(root):
    """
    It is being looked at, not played. A bound card would let a click answer a prompt that is
    not on screen, which the worker would read as the answer to whatever it asks next.
    """
    from version_5.src.rules import cards as cardmod

    state = a_state()
    app = App(root, size=S, images=False)
    app._remember([a_review(tuple(sorted(cardmod.hand('5S 2H', S))),
                            tuple(sorted(cardmod.hand('AD AH', S))), 2.47, state)])
    app._replay(app.found[0])
    for widget in app.hand.winfo_children():
        assert not widget.bind('<Button-1>'), 'a card in a replayed position is dead'


def test_the_replay_names_the_best_move_and_marks_what_was_played(root):
    """§13.4: what a person needs from a mistake is the move they should have made."""
    from version_5.src.gui.app import FELT, SELECTED
    from version_5.src.rules import cards as cardmod

    state = a_state()
    chosen = tuple(sorted(cardmod.hand('5S 2H', S)))
    best = tuple(sorted(cardmod.hand('AD AH', S)))
    app = App(root, size=S, images=False)
    app._remember([a_review(chosen, best, 2.47, state)])
    app._replay(app.found[0])

    text = app.log.get('1.0', 'end')
    assert 'best was' in text, 'the correct move is named, not implied'
    colours = {widget.cget('bg') for widget in app.hand.winfo_children()}
    assert SELECTED in colours, 'what was played is marked'
    assert FELT in colours, 'and the untouched cards are not'


def test_only_reportable_decisions_reach_the_list(root):
    """§12.5 again: a cost under the board's own bar is not a mistake to walk back to."""
    from version_5.src.rules import cards as cardmod

    state = a_state()
    chosen = tuple(sorted(cardmod.hand('5S 2H', S)))
    best = tuple(sorted(cardmod.hand('AD AH', S)))
    app = App(root, size=S, images=False)
    app._remember([a_review(chosen, best, 2.47, state, epsilon=0.018),
                   a_review(chosen, best, 0.001, state, epsilon=0.018)])
    assert app.mistakes.size() == 1, 'the sub-bar decision is not offered'


def test_starting_again_clears_the_previous_list(root):
    """Last game's mistakes beside this game's hands would be a catalogue of the wrong game."""
    from version_5.src.rules import cards as cardmod

    state = a_state()
    app = App(root, size=S, images=False, mode='spectate',
              opponent=RandomPlayer(S, seed=6))
    app._remember([a_review(tuple(sorted(cardmod.hand('5S 2H', S))),
                            tuple(sorted(cardmod.hand('AD AH', S))), 2.47, state)])
    assert app.mistakes.size() == 1
    app.start()
    app.running = False
    assert app.mistakes.size() == 0 and app.found == []


def test_the_log_can_be_resized_against_the_table(root):
    """
    Packed, the felt grows with the hand and squeezes the log to a few unusable lines exactly
    when there is most to read in it. A sash is the affordance.
    """
    app = App(root, size=S, images=False)
    assert str(app.split.cget('orient')) == 'vertical'
    assert len(app.split.panes()) == 2, 'the table and the log share a draggable divider'


def test_the_drill_headline_counts_error_and_reconciles_with_its_list(root):
    """
    §13.3's drill measures the person, not the cards: points *scored* over a session measures the
    deal, and the gap between what was played and what the model would have played is the only
    number in the mode that is about them.

    And it must equal what the list under it shows, or the reader hunts for a difference that is
    not anything they did (§12.5).
    """
    from version_5.src.gui.drill import Drill
    from version_5.src.trainer.review import POINTS, Cost, Review

    class Costly:
        def discard(self, state, chosen):
            got = tuple(sorted(int(c) for c in chosen))
            return Review(kind='discard', board=(0, 0), seat=state.seat, chosen=got, unit=POINTS,
                          epsilon=0.02, snapshot=state,
                          costs=(Cost((-1, -1), float('nan'), 0.0),
                                 Cost(got, float('nan'), 1.5)))

        def choose(self, state, chosen):
            # under the bar, so it is never shown and must never be totalled
            return Review(kind='play', board=(0, 0), seat=state.seat, chosen=int(chosen),
                          unit=POINTS, epsilon=0.02, snapshot=state,
                          costs=(Cost(-1, float('nan'), 0.0),
                                 Cost(int(chosen), float('nan'), 0.001)))

    app = App(root, size=S, images=False)
    got = Drill({Player.FIRST: RandomPlayer(S, seed=1), Player.SECOND: RandomPlayer(S, seed=2)},
                size=S, seed=3, advisor_for=lambda b, d: Costly(), watching=Player.FIRST)
    got.run(2)
    app.session = got

    line = app._drill_line()
    assert 'given up 3.00 pts' in line, 'two discards at 1.50, and nothing else above the bar'
    assert 'points' not in line, 'a drill reports error, not what was scored'
    worth = [one for one in got.reviews if one.reportable()]
    assert f'over {len(worth)} of {len(got.reviews)}' in line


# --- reading the pegging pile ---------------------------------------------------------------

def lay(app, who, held, card, total, starter=None, opponent=4):
    from version_5.src.state.player import PlayerState

    state = PlayerState(Seat.PONE, tuple(held), (), starter, (), (), total, opponent, (0, 0), S)
    app._laid(who, state, card)
    return state


def test_each_card_records_whose_it_was(root):
    """
    A flat row says what was played and not who played it, and who played it is half of reading
    a peg. The row carries it so nothing has to be recovered by counting pips.
    """
    from version_5.src.rules import cards as cardmod

    app = App(root, size=S, images=False)
    app._clear_table()
    mine, theirs = cardmod.hand('5S 4C', S)
    lay(app, Player.FIRST, (mine,), mine, 0)
    lay(app, Player.SECOND, (theirs,), theirs, 5)
    assert [one[2] for one in app.laid] == [True, False]


def card_labels(app):
    """Every card drawn on the pile, with where it actually sits, deepest first."""
    out = []
    for holder in app.pile.winfo_children():
        for one in holder.winfo_children() if holder.winfo_class() == 'Frame' else ():
            if one.winfo_class() == 'Label' and str(one.cget('text')) not in ('', 'cut'):
                out.append((str(one.cget('text')), holder, one))
    return out


def test_your_cards_and_theirs_sit_at_different_heights(root):
    """
    The two are told apart by where they sit, and the measurement is where they *sit* -- the
    padding that achieves it has changed twice, and the property has not.
    """
    from version_5.src.rules import cards as cardmod

    root.deiconify()
    app = App(root, size=S, images=False)
    app._clear_table()
    mine, theirs = cardmod.hand('5S 4C', S)
    lay(app, Player.FIRST, (mine,), mine, 0)
    lay(app, Player.SECOND, (theirs,), theirs, 5)
    root.update_idletasks()

    drawn = {text: one for text, _, one in card_labels(app)}
    assert set(drawn) == {cardmod.render(mine, S), cardmod.render(theirs, S)}
    yours = drawn[cardmod.render(mine, S)].winfo_rooty()
    theirs_y = drawn[cardmod.render(theirs, S)].winfo_rooty()
    assert yours > theirs_y, "yours should sit lower than the opponent's"
    assert yours - theirs_y >= LIFT, 'the two are not far enough apart to read'


def test_a_series_that_ended_is_ruled_off(root):
    """
    When neither seat can lay, the count goes back to zero and what follows is a new run (§5.3).
    Without a break the sequence reads as one run that does not add up.
    """
    from version_5.src.rules import cards as cardmod

    app = App(root, size=S, images=False)
    app._clear_table()
    first, second, third = cardmod.hand('5S 4C 3D', S)
    lay(app, Player.FIRST, (first,), first, 0)
    lay(app, Player.SECOND, (second,), second, 5)
    lay(app, Player.FIRST, (third,), third, 0)          # the count restarted: a go was awarded

    assert [one[3] for one in app.laid] == [False, False, True]
    rules = [w for w in app.pile.winfo_children()
             if w.winfo_class() == 'Frame' and int(w.cget('width')) == 2]
    assert len(rules) == 1, 'exactly one break, before the card that started the new run'


def test_the_first_card_of_a_hand_is_not_ruled_off(root):
    """A count of zero at the start of a hand is a deal, not a go."""
    from version_5.src.rules import cards as cardmod

    app = App(root, size=S, images=False)
    app._clear_table()
    card = cardmod.hand('5S', S)[0]
    lay(app, Player.FIRST, (card,), card, 0)
    assert app.laid[0][3] is False


def test_a_replayed_position_rebuilds_who_played_what(root):
    """
    The row is rebuilt from the public record rather than kept, since a mistake reached through
    the list has only the `PlayerState` behind it -- and `public` carries the slot and the count.
    """
    from version_5.src.rules import cards as cardmod
    from version_5.src.rules.seats import slot_of
    from version_5.src.state.player import PlayerState
    from version_5.src.trainer.review import POINTS, Cost, Review

    mine, theirs = slot_of(Seat.PONE), slot_of(Seat.DEALER)
    played = cardmod.hand('5S 4C 3D', S)
    public = ((mine, cardmod.rank_of(played[0], S), 0),
              (theirs, cardmod.rank_of(played[1], S), 5),
              (mine, cardmod.rank_of(played[2], S), 0))
    state = PlayerState(Seat.PONE, cardmod.hand('2H', S), (), cardmod.hand('AD', S)[0],
                        (), (), 0, 1, (0, 0), S, public, played)
    got = Review(kind='play', board=(0, 0), seat=Seat.PONE, chosen=int(played[2]),
                 costs=(Cost(int(played[2]), float('nan'), 0.0),), unit=POINTS, snapshot=state)

    app = App(root, size=S, images=False)
    app._replay(got)
    assert [one[0] for one in app.laid] == list(played)
    assert [one[2] for one in app.laid] == [True, False, True], 'the slots came back'
    assert [one[3] for one in app.laid] == [False, False, True], 'and so did the go'


# --- the controls stay reachable ----------------------------------------------------------------

def test_a_row_of_cards_is_sized_rather_than_inferred(root):
    """
    **Three layout bugs arrived the same way**: a frame holding card-sized labels came out a few
    pixels tall, its cards clipped to slivers, while the frame beside it expanded into the space.
    With `pack` what a row got depended on what its children happened to request and on what
    earlier rows had already taken.

    The height is now stated -- from the deck where there is one -- and the frame is told not to
    resize itself to its children, so neither of those inputs can shrink it.
    """
    app = App(root, size=S, images=False)
    assert app.theirs.winfo_manager() == 'grid'

    app._show_backs(6)
    root.update_idletasks()
    assert int(app.theirs.cget('height')) > 1, 'the row holding the backs collapsed'
    assert not app.theirs.grid_propagate(), 'its children can still shrink it'

    # and it costs nothing when it holds nothing, so an empty row never squeezes the counting
    app._show_backs(0)
    root.update_idletasks()
    assert int(app.theirs.cget('height')) == 1


def test_a_row_is_sized_from_the_deck_it_draws(root):
    """The number comes from the pictures, not from a constant that could drift away from them."""
    app = App(root, size=S, images=False)

    class Deck:
        """A deck with no pictures in it: the sizes are the part under test."""

        height = 96
        width = 62

        def get(self, card):
            return None

        def back(self):
            return None

    app.small = Deck()
    app._show_backs(3)
    assert int(app.theirs.cget('height')) >= Deck.height

    app.laid, app.starter = [(0, 5, True, False)], 1
    app._draw_pile()
    assert int(app.pile.cget('height')) >= Deck.height + 2 * LIFT


def test_only_the_play_absorbs_slack(root):
    """
    Exactly one row may grow, and it is the pile: the play is what a person has already watched
    go down, so it is the one that should take the empty space rather than lose it.
    """
    app = App(root, size=S, images=False)
    weights = {at: app.felt.grid_rowconfigure(at)['weight'] for at in range(8)}
    assert [at for at, got in weights.items() if got] == [int(app.pile.grid_info()['row'])]


def test_the_buttons_stay_on_screen_once_a_hand_is_shown(root):
    """
    The report itself: after a hand, the show goes up and `continue` has to still be there.

    Measured rather than asserted about the layout -- the window is sized small on purpose, the
    hand is drawn and the show is filled, and the button's own position is checked against the
    bottom of the table.
    """
    from version_5.src.gui.session import Session

    root.deiconify()
    root.geometry('700x560')
    app = App(root, size=S, images=False)

    got = Session({Player.FIRST: RandomPlayer(S, seed=1), Player.SECOND: RandomPlayer(S, seed=2)},
                  size=S, seed=9)
    got.play()
    app._draw_show(*app._show_of_record(got.record.hands[0]))
    app.continue_button.configure(state='normal')
    root.update()

    bottom = app.continue_button.winfo_rooty() + app.continue_button.winfo_height()
    edge = app.felt.winfo_rooty() + app.felt.winfo_height()
    assert app.continue_button.winfo_ismapped(), 'the button was not drawn at all'
    assert bottom <= edge + 2, f'the button runs {bottom - edge}px past the bottom of the table'


def test_a_key_gets_past_a_hand_as_well_as_the_button(root):
    """A second way through, for a window that is smaller than whoever laid it out expected."""
    app = App(root, size=S, images=False)
    app.continue_button.configure(state='normal')
    app._pressed()
    assert app.gate.qsize() == 1, 'the gate was not released'
    assert str(app.continue_button['state']) == 'disabled'


def test_the_whole_hand_is_on_screen_at_the_counting(root):
    """
    **What a hand is reviewed from: all of it at once.** The pegging pile, both shows, the crib
    and the buttons have to be visible together -- a counting that scrolls the play off the top
    answers half the question a person is asking.

    Measured at the *minimum* window size, since that is where it fails first, and against real
    pixel positions rather than against the layout, because what was reported was a table that
    looked right and clipped.
    """
    from version_5.src.gui.session import Session

    root.deiconify()
    root.geometry('820x700')
    app = App(root, size=S, images=False)

    got = Session({Player.FIRST: RandomPlayer(S, seed=1), Player.SECOND: RandomPlayer(S, seed=2)},
                  size=S, seed=9)
    got.play()
    record = got.record.hands[0]
    app.laid = [(card, 0, at % 2 == 0, False) for at, card in enumerate(record.laid)]
    app.starter = record.deal.starter
    app._draw_pile(count=0)
    app._draw_show(*app._show_of_record(record))
    app.continue_button.configure(state='normal')
    root.update()

    def bottom(widget):
        return widget.winfo_rooty() + widget.winfo_height()

    edge = bottom(app.felt)
    rows = app.showing.winfo_children()
    assert len(rows) == 3, 'pone, dealer and the crib'
    assert app.pile.winfo_children(), 'the play is still on the table'
    assert bottom(app.pile) <= edge, 'the pegging pile was pushed off'
    assert max(bottom(one) for one in rows) <= edge, 'the crib row was cut off'
    assert bottom(app.continue_button) <= edge + 1, 'the button was cut off'


def test_the_opponents_backs_are_not_drawn_at_your_own_card_size(root):
    """
    They are cards you cannot see. Drawn at the hand's size they took a hand's worth of height to
    say nothing, which is what pushed the counting off the table.
    """
    app = App(root, size=S)
    assert app.small.height < app.images.height
    assert app.tiny.height < app.small.height, 'the counting is smaller again'
    app._show_backs(4)
    root.update()
    assert app.theirs.winfo_reqheight() <= app.small.height + 8


def test_the_pump_stops_when_the_window_does(root):
    """
    A callback already scheduled when the root is destroyed fires against a dead interpreter, and
    Tk prints `invalid command name`. Closing a window should not print anything.
    """
    app = App(root, size=S, images=False)
    app.root = type('Gone', (), {'winfo_exists': staticmethod(lambda: 0)})()
    app._pump()          # must return rather than reschedule against the dead root


def test_closing_the_window_lets_a_blocked_worker_go(root):
    """
    Closing mid-hand leaves the worker waiting on an answer that is never coming, holding the
    `App` and every Tk object in it -- and a `PhotoImage` finalised after its interpreter aborts
    the process rather than raising. `close` unwinds it.
    """
    import threading
    import time

    from version_5.src.gui.app import Stopped

    app = App(root, size=S, images=False)
    state = a_state()
    out = []

    def worker():
        try:
            app.asking('discard', state, None)
        except Stopped:
            out.append('let go')

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    for _ in range(50):
        app._pump()
        if app.waiting or app._queue.qsize() == 0:
            break
        time.sleep(0.01)

    app.close()
    thread.join(timeout=2.0)
    assert not thread.is_alive(), 'the worker is still blocked on a prompt'
    assert out == ['let go']
    assert app.images is None, 'and it is no longer holding pictures'


def test_closing_twice_is_harmless(root):
    """An ordinary thing for a person to do."""
    app = App(root, size=S, images=False)
    app.close()
    app.close()


def test_the_cut_is_on_the_table_before_the_first_card_is_laid(root):
    """
    **The pone leads**, so at its first lay nothing has been played and the pile is empty -- and a
    version that only drew the pile once there was something to draw beside it showed the pone the
    starter for the first time *after* it had already played to it.

    The starter is what the whole hand is counted against (§3.3) and is public from §5.3's event
    1, so it belongs on the table before the first decision that turns on it.
    """
    from version_5.src.rules import cards as cardmod
    from version_5.src.state.player import PlayerState

    app = App(root, size=S, images=False)
    app._clear_table()
    starter = cardmod.hand('5S', S)[0]
    state = PlayerState(Seat.PONE, cardmod.hand('AD 2H 3C 4S', S), cardmod.hand('AH 2S', S),
                        starter, (), (), 0, 4, (0, 0), S)
    app.prompt('play', state, None)

    assert app.laid == [], 'nothing has been laid yet'
    assert app.starter == starter, 'the cut reached the table'
    assert any(text == cardmod.render(starter, S) for text, _, _ in card_labels(app)), \
        'the cut is not drawn'
    assert app.count.get() == 'count 0'


def test_the_cut_is_not_shown_before_it_is_turned(root):
    """§5.3 cuts after the discard, so at the throw there is nothing public to draw."""
    from version_5.src.rules import cards as cardmod
    from version_5.src.state.player import PlayerState

    app = App(root, size=S, images=False)
    app._clear_table()
    six = cardmod.hand('AD 2H 3C 4S 5H 5C', S)
    app.prompt('discard', PlayerState(Seat.PONE, six, (), None, (), (), 0, 6, (0, 0), S), None)
    assert app.starter is None and app.pile.winfo_children() == []


def test_the_table_is_given_the_height_a_hand_needs(root):
    """
    **The cause under three layout reports.** The two panes shared the window evenly, so the table
    was routinely shorter than its own contents -- and then something had to lose: the row with
    weight was crushed to a few pixels, or the buttons fell off the bottom, depending on which
    geometry manager was in use. Sizing the rows only moved which thing lost.

    The floor is computed from the decks that draw the hand, and the *play* is the binding case:
    it carries the opponent's cards, the pile and your own hand at once, where the counting has
    replaced two of those with its three rows.
    """
    app = App(root, size=S)
    needs = app._needs()
    assert needs > 400, 'a hand does not fit in less than this'
    assert app.small is not None and app.images is not None
    assert needs >= app.images.height + 2 * app.small.height, \
        'the floor has to cover the hand, the backs and the pile at the same time'

    panes = app.split.panes()
    assert len(panes) == 2
    assert int(app.split.panecget(panes[0], 'minsize')) == needs
    # and the log is the pane that gives, so growing the window grows the table
    assert str(app.split.panecget(panes[1], 'stretch')) == 'never'


def test_a_replay_draws_every_card_that_was_played(root):
    """
    **A zip that is wrong is not wrong by one card.** `public` decorates the play with the slot
    and the count; `played` is the play. Zipping them assumed the two always agree, and where
    they do not the result is not a misplaced card -- it is an empty table under a position that
    plainly had cards in it.

    So `played` is iterated and `public` only decorates. A card that was played is drawn whatever
    the decoration says.
    """
    from version_5.src.rules import cards as cardmod
    from version_5.src.state.player import PlayerState
    from version_5.src.trainer.review import POINTS, Cost, Review

    played = cardmod.hand('4S 3C 2H', S)
    state = PlayerState(Seat.PONE, cardmod.hand('AD 5S', S), cardmod.hand('AH 2S', S),
                        cardmod.hand('5H', S)[0], (), (), 0, 2, (0, 0), S, (), played)
    got = Review(kind='play', board=(0, 0), seat=Seat.PONE, chosen=int(state.legal[0]),
                 costs=(Cost(int(state.legal[0]), float('nan'), 0.0),), unit=POINTS,
                 snapshot=state)

    app = App(root, size=S, images=False)
    app._clear_table()
    app._replay(got)
    assert [one[0] for one in app.laid] == list(played), 'the play was dropped'
    assert app.pile.winfo_children(), 'and nothing reached the table'


def test_what_a_lay_scored_is_shown_beside_it(root):
    """
    §5.3's pegging, attributed. The awards are a sequence for the whole hand and do not say which
    lay produced which, so the recorded play is replayed **through the rules** -- working it out
    from the cards would be a second scorer in the view layer (§13.1).
    """
    from version_5.src.gui.session import Session

    app = App(root, size=S, images=False)
    got = Session({Player.FIRST: RandomPlayer(S, seed=1), Player.SECOND: RandomPlayer(S, seed=2)},
                  size=S, seed=9)
    got.play()
    record = got.record.hands[0]
    keeps = app._show_of_record(record)[0]

    pegs = app._peg_points(keeps, record.laid)
    assert len(pegs) == len(record.laid), 'every lay was attributed'
    played = sum(one.points for one in record.awards
                 if one.reason not in ('show', 'crib', 'heels'))
    assert sum(pegs) == played, 'the attributed points are the play, and all of it'


def test_the_numbers_sit_in_the_gap_the_card_is_lifted_by(root):
    """
    Yours are low so their scores go above them; the opponent's are high so theirs go below. That
    is what keeps the numbers from costing the row any width, which is why the heights exist.
    """
    from version_5.src.rules import cards as cardmod

    root.deiconify()
    app = App(root, size=S, images=False)
    app._clear_table()
    mine, theirs = cardmod.hand('5S 4C', S)
    lay(app, Player.FIRST, (mine,), mine, 0)
    lay(app, Player.SECOND, (theirs,), theirs, 5)
    app.pegs = [2, 3]
    app._draw_pile()
    root.update_idletasks()

    found = {}
    for text, holder, label in card_labels(app):
        scores = [w for frame in holder.winfo_children() if frame.winfo_class() == 'Frame'
                  for w in frame.winfo_children() if str(w.cget('text'))]
        assert len(scores) == 1, f'{text} has no score beside it'
        found[text] = (label.winfo_rooty(), label.winfo_rooty() + label.winfo_height(),
                       scores[0].winfo_rooty())

    top, bottom, score = 0, 1, 2
    yours = found[cardmod.render(mine, S)]
    theirs_ = found[cardmod.render(theirs, S)]
    assert yours[score] < yours[top], 'your score should sit above your card'
    assert theirs_[score] >= theirs_[bottom] - 1, "the opponent's should sit below theirs"


def test_a_lay_that_scored_nothing_shows_no_number(root):
    """A zero beside every card is noise; the row should say only what happened."""
    from version_5.src.rules import cards as cardmod

    app = App(root, size=S, images=False)
    app._clear_table()
    card = cardmod.hand('5S', S)[0]
    lay(app, Player.FIRST, (card,), card, 0)
    app.pegs = [0]
    app._draw_pile()
    for _, holder, _ in card_labels(app):
        assert not [w for frame in holder.winfo_children()
                    if frame.winfo_class() == 'Frame'
                    for w in frame.winfo_children() if str(w.cget('text'))]
