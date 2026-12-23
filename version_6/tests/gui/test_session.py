"""
One live game (DESIGN.md §4.6b, M19). The view's join is where version_3's bugs lived, so what is
pinned is the join: watching and reviewing change nothing, people are kept apart from roles, the
deal alternates from whoever was named first, and every move is seen as it happens.
"""
import io

import pytest

from version_6.src.bot import field
from version_6.src.game import driver
from version_6.src.game.view import Player
from version_6.src.gui import terminal
from version_6.src.gui.human import Human
from version_6.src.gui.session import Session
from version_6.src.rules.size import CRAMPED
from version_6.src.trainer.advise import Advisor


@pytest.fixture(scope='module')
def seats(walked):
    ev, into, _ = walked
    return field.open_field(ev, CRAMPED, into), field.open_field(ev, CRAMPED)


def _fresh(seats):
    one, two = seats
    one.reseed(1)
    two.reseed(2)
    return one, two


@pytest.mark.parametrize('first', [Player.FIRST, Player.SECOND])
def test_a_watched_reviewed_session_plays_the_game_the_driver_plays(seats, first):
    one, two = _fresh(seats)
    order = (one, two) if first is Player.FIRST else (two, one)
    plain = driver.play_game(*order, CRAMPED, seed=6, board=(90, 95))
    one, two = _fresh(seats)
    moves, turns = [], []
    got = Session({Player.FIRST: one, Player.SECOND: two}, CRAMPED,
                  advisor=Advisor(one, worlds=10), seed=6, first=first, board=(90, 95),
                  on_move=lambda *a: moves.append(a), on_hand=turns.append)
    assert got.play() == plain
    assert len(turns) == plain.length
    assert len(moves) == 2 * plain.length + sum(len(h.lays) for h in plain.hands)
    assert [t.dealer for t in turns] == [first if i % 2 == 0 else first.other
                                         for i in range(plain.length)]
    #: the winner is a person, read back through who was seated first
    want = order[0] if plain.winner is Player.FIRST else order[1]
    assert got.players[got.winner] is want
    last = turns[-1].running
    assert last[got.winner] >= CRAMPED.target > last[got.winner.other]


def test_only_the_watched_seat_is_reviewed(seats):
    one, two = _fresh(seats)
    got = Session({Player.FIRST: one, Player.SECOND: two}, CRAMPED,
                  advisor=Advisor(one, worlds=10), seed=3, board=(100, 100),
                  watching=Player.SECOND)
    got.play()
    assert got.mine(Player.SECOND) and not got.mine(Player.FIRST)
    assert 'won' in got.summary(Player.SECOND)


def test_without_an_advisor_nothing_is_wrapped_and_the_game_still_plays(seats):
    one, two = _fresh(seats)
    got = Session({Player.FIRST: one, Player.SECOND: two}, CRAMPED, seed=3)
    got.play()
    assert got.seated[Player.FIRST] is one and got.reviews == []


def test_a_person_plays_a_whole_game_through_the_terminal(seats):
    """Scripted answers through the same `Human` a terminal builds: the first legal card."""
    _, bot = _fresh(seats)

    def ask(kind, state, last):
        return '1 2' if kind == 'discard' else str(sorted(state.held).index(state.legal()[0]) + 1)
    out = io.StringIO()
    got = terminal.play(CRAMPED, bot, Advisor(bot, worlds=10), seed=8, out=out,
                        you=Human(ask), board=(95, 100))
    text = out.getvalue()
    assert got.record is not None and 'hand 1 from' in text and 'won' in text
    assert 'the bot lays' in text and 'you lays' not in text


def test_what_a_turn_says_was_counted_is_exactly_what_moved_the_board(seats):
    """The hand's own stopping rule, not the view's: counted awards add up to the board's move."""
    from version_6.src.game.view import Seat, seating

    for seed in range(6):
        one, two = _fresh(seats)
        turns = []
        Session({Player.FIRST: one, Player.SECOND: two}, CRAMPED, seed=seed, board=(100, 104),
                on_hand=turns.append).play()
        before = None
        for turn in turns:
            roles = seating(turn.dealer)
            start = before or {roles[Seat.PONE]: turn.board[0],
                               roles[Seat.DEALER]: turn.board[1]}
            gained = {who: 0 for who in start}
            for seat, points, _, counted in turn.events:
                if counted:
                    gained[roles[seat]] += points
            assert {who: start[who] + gained[who] for who in start} == turn.running
            before = turn.running


def test_the_live_score_moves_with_the_play_and_lands_on_the_hand_s_result(seats):
    """
    The score a person reads before a decision includes what the play has pegged so far -- a
    `PlayerState`'s `scores` is the board the hand started from and sat still through the play.
    """
    moved = False
    for seed in range(4):
        one, two = _fresh(seats)
        seen, ends = [], []
        got = Session({Player.FIRST: one, Player.SECOND: two}, CRAMPED, seed=seed,
                      board=(60, 70))
        got.on_move = lambda who, state, action: seen.append((state, dict(got.score())))
        got.on_hand = lambda turn: ends.append((turn, dict(got.score())))
        got.play()
        last = {who: 0 for who in (Player.FIRST, Player.SECOND)}
        for state, now in seen:
            assert all(now[who] >= last[who] for who in now), 'a score never goes down'
            last = now
            if state.starter is not None and sorted(now.values()) != sorted(state.scores):
                moved = True
        for turn, now in ends:
            assert now == {who: min(p, CRAMPED.target) for who, p in turn.running.items()}
    assert moved, 'some decision must have been asked after the play had pegged'


def test_the_terminal_prompt_reads_the_live_score_and_not_the_hand_s_start():
    from version_6.src.game.view import Seat
    from version_6.src.state.solver import SolverState

    state = SolverState.at_discard(CRAMPED, (0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11),
                                   (60, 70)).project(Seat.DEALER)
    out = io.StringIO()
    ask = terminal.asker(CRAMPED, out=out, read=lambda: '1 2',
                         score=lambda: {Player.FIRST: 73, Player.SECOND: 64})
    assert ask('discard', state, None) == '1 2'
    assert 'you are the dealer; you 73, the bot 64' in out.getvalue()
    assert '70' not in out.getvalue().splitlines()[1]


def test_every_review_says_the_position_it_was_made_in(seats):
    """A discard names the six dealt; a lay names the cut, the hand, and the play by who laid it."""
    from version_6.src.game import view
    from version_6.src.gui.phrasing import describe, situation
    one, two = _fresh(seats)
    got = Session({Player.FIRST: one, Player.SECOND: two}, CRAMPED,
                  advisor=Advisor(one, worlds=10), seed=4, board=(90, 95))
    got.play()
    reviews = got.mine(Player.FIRST)
    assert any(r.kind == 'discard' for r in reviews) and any(r.kind == 'lay' for r in reviews)
    for r in reviews:
        state, words = r.snapshot, situation(r, CRAMPED)
        assert describe(r, CRAMPED).endswith(words)
        if r.kind == 'discard':
            assert len(state.held) == 6 and f'dealt {view.names_of(state.held, CRAMPED)}' in words
            continue
        assert f'cut {view.name_of(state.starter, CRAMPED)}' in words
        assert f'count {state.total})' in words
        tokens = words.split('play so far: ')[1].rsplit(' (count', 1)[0].replace('| ', '').split()
        if not state.gone:
            assert tokens == ['nothing', 'yet,', 'you', 'lead']
            continue
        who, cards = tokens[0::2], tokens[1::2]
        assert cards == [view.name_of(c, CRAMPED) for c in state.gone], words
        mine = view.slot_of(state.seat)
        assert who == ['you' if slot == mine else 'them' for slot, _, _ in state.public], words
