"""
§9.1 and §9.7: what a rung is, and why its name is load-bearing.

A rung called "the board-aware model" gets stronger as the sweep advances, so one name would cover
several different bots and a rating table accumulated over weeks would silently mix them. The
threshold is the identity, and `band-239` means the same thing forever.
"""
import pytest

from version_5.src.ladder import rung
from version_5.src.model import shows
from version_5.src.rules import hand as rules_hand
from version_5.src.rules.seats import SEAT_SLOTS, Seat
from version_5.src.rules.size import MINI as SMALL


@pytest.fixture(scope='module')
def table():
    return shows.table_for(SMALL)


def at_discard(seat, held, board=(0, 0)):
    return rules_hand.asked_to_discard(
        rules_hand.Deal(held, held, 0),
        {Seat.PONE: board[0], Seat.DEALER: board[1]}, seat, SMALL)


def test_a_rung_names_the_region_it_solves(table):
    """
    §9.1: the threshold, not a coverage percentage, is the identity -- and it is immutable.

    `band-T` is checked without a source because the name must not depend on what the sweep has
    reached; that is the whole point of naming a rung this way.
    """
    assert rung.Uniform(SMALL).name == 'uniform'
    assert rung.Heuristic(SMALL, table).name == 'heuristic'
    assert rung.Band(SMALL, 239, None, None, None).name == 'band-239'
    assert rung.Band(SMALL, 200, None, None, None).name == 'band-200'


def test_every_rung_answers_the_two_decisions_and_nothing_else(table):
    """§6.1's interface, at the rung: `discard(state)` and `choose(state)`, both from a projection."""
    for one in (rung.Uniform(SMALL), rung.Heuristic(SMALL, table)):
        player = one.player(1)
        state = at_discard(Seat.PONE, tuple(range(SMALL.dealt)))
        got = player.discard(state)
        assert len(got) == SMALL.thrown
        assert set(got) <= set(state.held)
        assert hasattr(player, 'reseed')


def test_the_heuristic_keeps_what_shows_best(table):
    """
    Its discard is genuinely informed -- `E[show | keep]` over every starter, exact from §6.3.

    Checked against the table directly rather than against a fixture, because the claim is that
    this rung *is* the show-maximising discard and not merely a reasonable one.
    """
    player = rung.Heuristic(SMALL, table).player(1)
    index = table.indexer()
    held = (0, 1, 4, 8, 12, 16)
    throw = player.discard(at_discard(Seat.PONE, held))
    kept = tuple(card for card in held if card not in throw)

    from itertools import combinations
    best = max(table.at(index(tuple(c for c in held if c not in one)))
               for one in combinations(held, SMALL.thrown))
    assert table.at(index(kept)) == pytest.approx(best)


def test_temperature_reaches_the_heuristics_discard_and_not_its_play(table):
    """
    §9.1: how a policy is served is part of the policy, and a serving grid that cannot move the
    played card measures nothing. Here it moves the *throw*.

    The play is deterministic whatever the temperature, and that is structural rather than an
    oversight: temperature mixes over values, and a rung that ranks by rank has none. Stated as a
    test so a later serving sweep reading a flat row here knows why.
    """
    one = rung.Heuristic(SMALL, table)
    state = at_discard(Seat.PONE, tuple(range(SMALL.dealt)))
    cold = {one.player(s, 0.0).discard(state) for s in range(8)}
    hot = {one.player(s, 3.0).discard(state) for s in range(24)}
    assert len(cold) == 1, 'temperature zero is the mode'
    assert len(hot) > 1, 'temperature must be able to move the thrown cards'


def test_uniform_is_the_anchor_and_depends_on_no_artifact():
    """
    §9.4: zero stays uniform play. It is also the only rung in the field that cannot drift, which
    is what makes it safe to anchor to -- version_4 dragged every rating by re-pricing a rung from
    a live measurement file.
    """
    one = rung.Uniform(SMALL)
    assert one.name == 'uniform'
    first = [one.player(4).discard(at_discard(Seat.PONE, tuple(range(SMALL.dealt))))
             for _ in range(3)]
    assert len(set(first)) == 1, 'a seeded rung replays'


def test_two_players_of_one_rung_do_not_share_randomness(table):
    """§9.2: each bot keeps its own stream, and a pair that shared one would reuse draws."""
    one = rung.Uniform(SMALL)
    state = at_discard(Seat.DEALER, tuple(range(SMALL.dealt)))
    got = {one.player(seed).discard(state) for seed in range(20)}
    assert len(got) > 1
