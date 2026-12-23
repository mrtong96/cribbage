"""
The oracle (DESIGN.md §7.1).

An oracle nobody can check is not an oracle, which makes testing it slightly odd: the thing it is
authoritative *about* is the game, so what can be asserted here is that it plays the game faithfully
and reports honestly. Three properties carry that:

  * it deals legally -- no card twice, no card in two places;
  * it reports counts and an interval, never a bare rate (§4.6);
  * it imports nothing from `model/`, which is the constraint that makes it independent (§14.3).

The last one is asserted mechanically, because it is the property most easily lost by someone adding
a convenient import.
"""
import pathlib

import pytest

from version_5.src.oracle import score
from version_5.src.rules.seats import SEAT_SLOTS, Seat
from version_5.src.rules.size import MINI, STANDARD, Size


def throw_last_two(state):
    return state.held[-2:]


def lay_first_legal(view):
    return view.legal[0]


def nil():
    return {Seat.PONE: 0, Seat.DEALER: 0}


# --- dealing -----------------------------------------------------------------------------------

@pytest.mark.parametrize('size', [STANDARD, MINI], ids=['standard', 'mini'])
def test_a_deal_uses_each_card_at_most_once(size):
    """
    The compiled dealer, through the oracle. One sampler serves the oracle, the driver and the
    solver (§6.5), so this checks the only one there is.
    """
    for got in score.deals(200, size, seed=7):
        cards = list(got.pone) + list(got.dealer) + [got.starter]
        assert len(cards) == 2 * size.dealt + 1
        assert len(set(cards)) == len(cards), 'a card appeared twice'
        assert all(0 <= card < size.deck for card in cards)


def test_deals_are_reproducible_from_the_seed():
    """A measurement that cannot be replayed cannot be argued with (§6.7)."""
    assert score.deals(20, seed=3) == score.deals(20, seed=3)
    assert score.deals(20, seed=3) != score.deals(20, seed=4)


# --- what it reports ----------------------------------------------------------------------------

def test_an_observation_carries_counts_and_an_interval_not_a_bare_rate():
    """§4.6: a sampled quantity without its interval is a category error, not a shorthand."""
    got = score.observe(nil(), throw_last_two, lay_first_legal, count=200, seed=1)
    assert got.hands == 200
    low, high = got.interval(Seat.PONE)
    assert 0.0 <= low <= got.rate(Seat.PONE) <= high <= 1.0


def test_the_interval_stays_inside_zero_and_one_at_the_extremes():
    """
    Why Wilson rather than the normal approximation: §7.4's most useful regime is near the target,
    where a rate sits against a boundary and a normal interval runs outside it.
    """
    for hits, trials in ((0, 50), (50, 50), (1, 1000), (999, 1000)):
        low, high = score.wilson(hits, trials)
        assert 0.0 <= low <= high <= 1.0
    assert score.wilson(0, 100)[1] > 0.0, 'zero hits is not proof of a zero rate'


def test_nothing_crosses_from_nil_so_every_hand_is_undecided():
    got = score.observe(nil(), throw_last_two, lay_first_legal, count=100, seed=2)
    assert got.undecided == 100
    assert got.rate(Seat.PONE) == 0.0


def test_points_are_counted_as_awarded():
    got = score.observe(nil(), throw_last_two, lay_first_legal, count=100, seed=2)
    assert sum(got.points[seat] for seat in SEAT_SLOTS) > 0
    for seat in SEAT_SLOTS:
        assert got.mean_points(seat) == got.points[seat] / 100


# --- the near-target regime, which is what makes it cheap ----------------------------------------

def test_a_board_one_point_from_the_target_is_decided_every_hand():
    """
    §7.4's first regime: where a single point crosses, one hand is a `0` or a `1` and the oracle
    measures the board exactly rather than approximately.
    """
    board = {Seat.PONE: 120, Seat.DEALER: 120}
    assert score.decides_in_one_hand(board)
    got = score.observe(board, throw_last_two, lay_first_legal, count=300, seed=5)
    assert got.undecided == 0
    assert got.crossed[Seat.PONE] + got.crossed[Seat.DEALER] == 300


def test_the_one_hand_test_is_structural_not_sampled():
    """
    §7.7's caution, wired in. version_4 justified this from the smallest *observed* hand and quoted
    a measurement as a rule; this asks whether a single point would cross, which is the bound §3.4
    actually gives.
    """
    assert score.decides_in_one_hand({Seat.PONE: 120, Seat.DEALER: 120})
    assert not score.decides_in_one_hand({Seat.PONE: 120, Seat.DEALER: 119}), \
        'the dealer needs two, so a one-point hand to the dealer leaves the game alive'


def test_a_lower_target_decides_sooner():
    """`target` is a parameter, so the near-target regime is wherever the target happens to be."""
    short = Size(target=10)
    assert score.decides_in_one_hand({Seat.PONE: 9, Seat.DEALER: 9}, short)
    got = score.observe({Seat.PONE: 9, Seat.DEALER: 9}, throw_last_two, lay_first_legal,
                        size=short, count=100, seed=6)
    assert got.undecided == 0


# --- the constraint that makes it an oracle ------------------------------------------------------

def test_the_oracle_imports_nothing_from_the_model():
    """
    §14.3's one rule that matters: an oracle sharing code with the thing it validates cannot
    disagree with it about the shared part. Asserted mechanically because it is lost by someone
    adding a convenient import, not by anyone deciding to.
    """
    root = pathlib.Path('version_5/src/oracle')
    for path in root.glob('*.py'):
        source = path.read_text()
        for banned in ('src.model', 'src.sweep', 'src.bot', 'src.store'):
            assert banned not in source, f'{path.name} imports from {banned}'
