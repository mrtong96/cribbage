"""
The collapsed game against the real one.

`game.py` claims that at 120-120 cribbage reduces to "who scores the first point in the play". That
is an argument, not a fact, until it is checked — so every hand here is dealt by `version_4`'s
generator, played once through `rules/hand.py` starting at 120-120, and once through this module,
and the two must name the same winner.

It is the same discipline §7.4 applies to `kernel.py`: a second description of a hand is only
allowed if it is differential-tested against the first.
"""
import numpy as np
import pytest

from prototype.endgame import game
from version_4.src.jit.dealing import seed as seed_compiled
from version_4.src.lattice.empirical import rebuild, replay
from version_4.src.pegging import kernel
from version_4.src.rules.cards import DEALT
from version_4.src.rules.hand import TARGET
from version_4.src.rules.seats import Seat
from version_4.src.score_histogram.estimate import machinery
from version_4.src.score_histogram.generate import (DECK_SIZE, KEPT, PARTS_SIZE, RECORD_SIZE,
                                                    play_one)

HANDS = 4_000


def dealt(count, seed=0):
    """Hands from `version_4`'s generator, with the decisions that produced them."""
    parts = machinery()
    deck = np.arange(DECK_SIZE).astype(np.int64)
    six = np.empty(DEALT, np.int64)
    keep = np.empty((2, KEPT), np.int64)
    crib = np.empty(KEPT, np.int64)
    ranks = np.empty((2, KEPT), np.int64)
    left = np.empty(2, np.int64)
    flush = np.empty(2, np.int64)
    thrown = np.empty((2, 2), np.int64)
    record = np.empty(RECORD_SIZE, np.int64)
    pieces = np.empty(PARTS_SIZE, np.int64)
    buffers = [np.empty(kernel.MAX_DECISIONS, np.int64) for _ in range(5)]

    seed_compiled(seed)
    for _ in range(count):
        _, _, laid = play_one(
            deck, parts['node_of'], parts['rotation_of'], parts['rotations'], parts['throw_cdf'],
            parts['throws'], parts['choose_six'], parts['choose_four'], parts['show_hand'],
            parts['show_crib'], parts['jack_low'], parts['keep_index'], parts['throw_class'],
            parts['table'].keys, parts['table'].values, parts['table'].counts, 1e-9,
            six, keep, ranks, crib, left, flush, thrown, *buffers, record, pieces)
        yield record.copy(), laid


@pytest.fixture(scope='module')
def hands():
    return list(dealt(HANDS, seed=17))


def test_the_collapsed_game_names_the_same_winner(hands):
    """
    The claim `game.py` rests on, checked hand for hand.

    Hands where the starter is a jack are skipped rather than counted: his heels ends those before
    a card is laid, and it is a property of the *deal*, not of the play this module models.
    """
    checked = 0
    for record, laid in hands:
        deal, discard, choose = rebuild(record, laid)
        if deal.starter.rank.name == 'JACK':
            continue
        result = replay(record, laid, {Seat.PONE: TARGET - 1, Seat.DEALER: TARGET - 1})
        assert result.winner is not None

        keeps = {}
        for seat, six in ((Seat.PONE, deal.pone), (Seat.DEALER, deal.dealer)):
            thrown = discard(seat, six)
            keeps[seat] = tuple(sorted(c.order for c in six if c not in thrown))

        plays = [int(r) for r in record[game_plays(record, laid)]]

        # the record holds every lay, forced ones included, while `winner` only asks where there is
        # a choice — so index by how many cards are already down rather than by popping
        def scripted(seat, hand, series, count, _plays=plays):
            return _plays[len(series)]

        got = game.winner(keeps[Seat.PONE], keeps[Seat.DEALER], scripted)
        want = game.PONE if result.winner is Seat.PONE else game.DEALER
        assert got == want, f'{keeps} disagreed'
        checked += 1
    assert checked > HANDS // 2


def game_plays(record, laid):
    """Where the recorded lays sit in a decision record."""
    from version_4.src.score_histogram.generate import RECORD_PLAYS
    return slice(RECORD_PLAYS, RECORD_PLAYS + laid)


def test_every_hand_terminates(hands):
    """Three terminal rules, and the claim is that they cover every line."""
    for record, laid in hands[:500]:
        deal, discard, _ = rebuild(record, laid)
        keeps = []
        for seat, six in ((Seat.PONE, deal.pone), (Seat.DEALER, deal.dealer)):
            thrown = discard(seat, six)
            keeps.append(tuple(sorted(c.order for c in six if c not in thrown)))
        got = game.winner(keeps[0], keeps[1], lambda s, h, se, c: min(game.legal(h, c)))
        assert got in (game.PONE, game.DEALER)


def test_a_lay_that_scores_ends_it():
    """The rule the whole collapse depends on: the first point is the last event."""
    # dealer holds a five to answer a ten: fifteen-two, and the hand is over
    assert game.lay_points((9,), 4) == 2
    assert game.winner((9, 0, 1, 2), (4, 6, 7, 8), lambda *_: 9) == game.DEALER


def test_running_out_of_cards_concedes_the_point():
    """Last card is a go with no cards left, so it lands on the same branch."""
    assert game.lay_points((), 0) == 0
    winner = game.winner((0, 0, 0, 0), (12, 12, 12, 12), lambda s, h, se, c: min(h))
    assert winner in (game.PONE, game.DEALER)
