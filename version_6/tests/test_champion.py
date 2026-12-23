"""
version_5's champion on version_6's ladder (M14 step 7, DESIGN.md §4.6).

The adapter is a state translation and a dispatch, and both fail quietly. A field read from the
wrong one of two similarly-named ones does not raise -- it answers a question about a different
position, legally, and the rung it produces is simply weaker than the rung whose name it carries.
That is the one failure a cross-version rating cannot survive, because the whole measurement is
what version_5's policy is worth and a crippled version of it would answer the question wrongly
with no sign that it had.

So what is pinned is the translation itself, field by field, and then the acceptance §4.6 names:
the symmetry control, which is exact rather than statistical and so fails on the first pair.

Skipped where version_5's artifacts are absent. The champion is a sweep of 962,988 classes and a
solved head, both of which are on disk and neither of which this rebuilds.
"""
import pathlib

import numpy as np
import pytest

from version_6.src.game import driver
from version_6.src.ladder import pairs
from version_6.src.rules import deck
from version_6.src.rules.hand import Hand
from version_6.src.rules.seats import SEAT_SLOTS, Player, Seat, slot_of
from version_6.src.rules.size import STANDARD
from version_6.src.state.solver import SolverState
from version_6.tools import champion

RESOURCES = pathlib.Path(__file__).resolve().parents[2] / 'version_5' / 'resources'
MISSING = not (RESOURCES / 'ladder' / 'throws-d-ev.npz').exists()
needs_v5 = pytest.mark.skipif(MISSING, reason="version_5's champion artifacts are not on disk")


def midhand(size, seed=4):
    """A version_6 `PlayerState` partway through a play, which is where the two `gone`s differ."""
    deck.seed(seed)
    cards, starter = deck.deal(size)
    hand = Hand(cards, size, board=(0, 0))
    thrown = (tuple(cards.pone[:2]), tuple(cards.dealer[:2]))
    for seat in SEAT_SLOTS:
        hand.discard(seat, thrown[slot_of(seat)])
    hand.turn_starter(starter)
    kept = tuple(hand.kept(seat) for seat in SEAT_SLOTS)
    laid = 0
    while not hand.play.spent and laid < 3:
        state = SolverState.of(hand.play, kept, thrown, starter, (0, 0))
        hand.lay(state.project(hand.play.turn).legal()[0])
        laid += 1
    return SolverState.of(hand.play, kept, thrown, starter, (0, 0)).project(hand.play.turn)


def test_the_two_versions_mean_different_things_by_gone():
    """
    **The field that is a rename in neither direction.** version_6 keeps one list of every card
    laid this hand; version_5 splits it, with the earlier series in `gone` and the whole hand in
    `played`. Translating one to the other by name would hand version_5's head a position in
    which the current series never happened, which is legal and wrong.
    """
    state = midhand(STANDARD)
    got = champion.crossed(state, champion.sized(STANDARD))

    assert got.played == tuple(int(card) for card in state.gone)
    assert len(got.gone) == len(got.played) - len(state.laid)
    assert got.played[:len(got.gone)] == got.gone
    #: and the part that was split off is exactly the series `laid` counts the ranks of
    assert len(got.played) - len(got.gone) == len(got.laid)


def test_nothing_crosses_as_a_numpy_integer():
    """
    version_5's `PlayerState.__post_init__` type-checks and a `np.int64` is not an `int`.

    It rejects `opponent_cards` outright; the rest it accepts and carries, so the failure arrives
    somewhere else entirely. The coercion is the adapter's rather than a caller's to remember.
    """
    state = midhand(STANDARD)
    got = champion.crossed(state, champion.sized(STANDARD))

    flat = [got.total, got.opponent_cards, *got.held, *got.thrown, *got.laid, *got.gone,
            *got.played, *got.scores, *(one for row in got.public for one in row)]
    if got.starter is not None:
        flat.append(got.starter)
    for one in flat:
        assert type(one) is int, f'{one!r} crossed as {type(one).__name__}'
        assert not isinstance(one, np.integer)


def test_the_deck_crosses_field_by_field():
    """
    Listed rather than mapped from the five named sizes, so a deck version_5 never named crosses
    and a field added to either version fails here instead of silently defaulting.
    """
    got = champion.sized(STANDARD)
    for name in champion.FIELDS:
        assert getattr(got, name) == getattr(STANDARD, name)


@needs_v5
def test_the_champion_answers_version_sixs_protocol():
    """`name`, `reseed` and `choose`, which is all M13's ladder asks of anything it rates."""
    who = champion.built(STANDARD, seed=1)
    assert who.name == champion.CHAMPION
    who.reseed(7)

    record, hand = driver.play_hand({Player.FIRST: who, Player.SECOND: champion.built(STANDARD)},
                                    Player.SECOND, STANDARD, driver.nil(STANDARD))
    assert len(record.lays) == 2 * STANDARD.kept
    assert sorted(record.lays) == sorted(hand.kept(Seat.PONE) + hand.kept(Seat.DEALER))


@needs_v5
def test_the_symmetry_control_is_exact():
    """
    **§4.6's acceptance, and it is not statistical.**

    Two arms of a pair are one game with the labels exchanged, so a rung against itself scores
    exactly one half -- and anything else is the driver, the seating join or the seeding rather
    than anything about cribbage. version_5 measured 0.4993 +/- 0.0056 here because it seeded each
    bot's stream by *person*; version_6 seeds by chair, so swapping the people leaves each chair
    its own draws and the two arms stay one game. That makes a break show on the first pair
    instead of after ten thousand, which is why this runs four and not four thousand.
    """
    got = pairs.observe(champion.built(STANDARD, seed=1), champion.built(STANDARD, seed=2),
                        STANDARD, pairs=4, seed=0)
    assert got.score == 0.5
    assert got.decisive == 0


@needs_v5
def test_a_rung_that_is_not_a_crossing_is_refused():
    """A name that does not resolve is a typo, and a typo must not field a weaker rung."""
    with pytest.raises(ValueError, match='not a crossing'):
        champion.built(STANDARD, name='d-ev+p-nonesuch')
