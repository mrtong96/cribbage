"""
The win rate a matchup implies, solved rather than played (M14, DESIGN.md §5.6, §9.2).

What has to hold, in order of how quietly each one fails:

  * **the race decides a hand where both seats would cross**, which is §5.6 and the thing two
    totals cannot say. A lattice that summed points would be wrong only near the target, which is
    where a game is actually decided;
  * **a policy against itself wins exactly half**, with no sampling error at all, because that is
    a property of the recurrence and not of the sample;
  * **it agrees with games played**, which is the only check that the whole construction answers
    the question the ladder asks;
  * **the sweep order is sound**: every successor is solved before it is read, which holds because
    a hand pays at least a point and fails silently if it ever did not;
  * **`objective` reads the surface as the dealer**, because the deal alternates -- the chair that
    hand's pone takes next is the dealer's, and the other reading is a plausible number near a
    half that nothing downstream distinguishes.
"""
import numpy as np
import pytest

from version_6.src.bot.simple import Greedy, Uniform
from version_6.src.ladder import lattice, pairs
from version_6.src.model import boundary
from version_6.src.rules.size import CRAMPED, MINI

HANDS = 1_500


@pytest.fixture(scope='module')
def matchup():
    """Greedy against uniform at `CRAMPED`, sampled once in each seating."""
    one, two = Greedy(seed=1), Uniform(seed=2)
    return (lattice.sampled(one, two, CRAMPED, HANDS, 11),
            lattice.sampled(two, one, CRAMPED, HANDS, 11))


def flat(size, pone_points: int, dealer_points: int, first=True) -> lattice.Outcomes:
    """A matchup where every hand does exactly this, so the lattice has nothing to average."""
    width = size.target + 1
    joint = np.zeros((width, width), dtype=np.int64)
    joint[pone_points, dealer_points] = 1
    race = np.zeros((width, width), dtype=np.int64)
    if first:
        race[1:pone_points + 1, 1:dealer_points + 1] = 1
    return lattice.Outcomes(size, joint, race, 1)


def test_a_policy_against_itself_wins_exactly_half(matchup):
    """
    The control, and it is exact rather than statistical.

    One sample describes both seatings when the two policies are one policy, so what is left is
    the recurrence's own symmetry: the hero's chance as the pone at a board and its chance as the
    dealer at the mirror of it must sum to one, since they are one position seen from two sides.
    A lattice that leaked the seat anywhere -- the race read with the needs the wrong way round,
    say -- breaks this and nothing else would show it.
    """
    one, _ = matchup
    got = lattice.solved(one, one)
    assert got[0, 0].mean() == pytest.approx(0.5, abs=1e-12)
    mirror = np.swapaxes(got, 0, 1)[:, :, ::-1]
    assert np.allclose(got + mirror, 1.0), 'one board, two sides, and they account for each other'


def test_the_race_decides_it_where_both_would_cross():
    """
    §5.6, as the one case a point pair cannot answer: identical totals, opposite winners.

    Both hands give the pone five and the dealer five. At `(116, 116)` both need five and both
    get there, so what decides the game is which arrived first -- and the two lattices differ by
    a whole point of win rate at that board while agreeing everywhere a hand ends nothing.
    """
    pone_first = lattice.solved(flat(CRAMPED, 5, 5, first=True), flat(CRAMPED, 5, 5, first=True))
    dealer_first = lattice.solved(flat(CRAMPED, 5, 5, first=False),
                                  flat(CRAMPED, 5, 5, first=False))
    assert pone_first[116, 116, lattice.HERO_PONE] == 1.0
    assert dealer_first[116, 116, lattice.HERO_PONE] == 0.0
    assert pone_first[116, 116, lattice.HERO_DEALER] == 0.0
    assert dealer_first[116, 116, lattice.HERO_DEALER] == 1.0

    #: **and where it is read it is the whole game.** Nothing separates these two matchups but
    #: the race -- the totals are the same hand for hand -- so every board they disagree about
    #: they disagree about completely, which is what "two totals cannot say who won" comes to.
    #: Both seats take five a hand, so they arrive together from any board whose two needs fall
    #: in the same five, which is most of the lattice rather than its diagonal
    differ = pone_first != dealer_first
    assert differ.sum() > CRAMPED.target, 'the race is read widely'
    assert np.all(pone_first[differ] + dealer_first[differ] == 1.0)


def test_a_hand_that_always_ends_it_decides_every_board():
    """A degenerate matchup the recurrence has to get right before any sampled one is believed."""
    got = lattice.solved(flat(CRAMPED, CRAMPED.target, 0), flat(CRAMPED, CRAMPED.target, 0))
    assert np.all(got[:, :, lattice.HERO_PONE] == 1.0), 'the hero takes it from any board as pone'
    assert np.all(got[:, :, lattice.HERO_DEALER] == 0.0), 'and never gets a turn as dealer'


def test_the_lattice_rises_in_the_hero_s_score_and_falls_in_the_villain_s(matchup):
    """
    Monotonicity, which version_5 §8.5 keeps as the check that a value in the wrong cell breaks.

    It is the cheapest property that reads the whole table: a transposed index or an off-by-one
    in the sweep leaves every number plausible and the ordering wrong.
    """
    got = lattice.solved(*matchup)
    for seat in (lattice.HERO_PONE, lattice.HERO_DEALER):
        assert np.all(np.diff(got[:, :, seat], axis=0) >= -1e-12), 'better for the hero'
        assert np.all(np.diff(got[:, :, seat], axis=1) <= 1e-12), 'and worse for the villain'


def test_the_dealt_hand_is_worth_what_the_board_says_it_is(matchup):
    """
    The deal is worth something, and the lattice says how much without being told.

    At nil-nil the same matchup read from the two chairs differs by the whole value of dealing
    first, which is what §9.2's pairing exists to hold fixed -- here it falls out of the two
    seatings rather than being controlled for.
    """
    got = lattice.solved(*matchup)
    assert got[0, 0, lattice.HERO_DEALER] > got[0, 0, lattice.HERO_PONE]


def test_the_solved_lattice_agrees_with_games_actually_played(matchup):
    """
    **The check that the construction answers the ladder's question**, and not a nearby one.

    Both instruments are run at fixed seeds, so this is a comparison and not a coin flip. The
    tolerance is the games' own: 300 pairs resolve about a point of win rate and the lattice's
    sample is small here for the suite's sake, so agreeing to 0.02 is what agreement looks like.
    Measured far tighter off the clock -- 0.9246 +/- 0.0017 against 0.9233 +/- 0.0029 at 16,000
    hands and 4,000 pairs.
    """
    got = lattice.solved(*matchup)
    played = pairs.observe(Greedy(seed=1), Uniform(seed=2), CRAMPED, pairs=300, seed=5)
    assert got[0, 0].mean() == pytest.approx(played.score, abs=0.02)


def test_a_sample_is_counts_so_two_runs_add(matchup):
    """A longer run is a continuation, which is what makes an interrupted measurement usable."""
    one, two = matchup
    assert (one + two).hands == 2 * HANDS
    assert np.array_equal((one + two).joint, one.joint + two.joint)
    with pytest.raises(ValueError, match='not the same deck'):
        one + lattice.Outcomes(MINI, one.joint, one.first, 1)


def test_the_both_crossed_count_is_the_joint_read_from_the_corner(matchup):
    """
    `first` is a count of hands and means nothing without the count it is a share of.

    `both[x, y]` is how many hands had the pone reach `x` and the dealer reach `y`, which is the
    joint summed from the far corner -- so the share is well defined exactly where it is read.
    """
    one, _ = matchup
    both = one.both
    assert both[0, 0] == one.joint.sum(), 'every hand reaches nothing'
    assert np.all(both >= one.first), 'a hand cannot be first more often than it was there'
    rows, cols = np.nonzero(one.first)
    assert len(rows) > 0, 'this matchup really does reach the corner'


def test_the_objective_reads_the_surface_as_next_hand_s_dealer(matchup):
    """The chair swaps, so a hand that ends with neither seat across hands the pone the deal."""
    size = CRAMPED
    values = lattice.solved(*matchup)
    got = lattice.objective(values, size)
    assert got[0, 0] == pytest.approx(values[0, 0, lattice.HERO_DEALER])
    #: **the reading this could silently have been.** The two seatings are two distributions, so
    #: the pone's row is a different number and not a complement of this one
    assert abs(got[0, 0] - values[0, 0, lattice.HERO_PONE]) > 0.01


def test_the_objective_saturates_where_the_board_says_the_hand_is_over():
    """A need is where the table goes to one or to zero, and the two seats have different ones."""
    size = CRAMPED
    values = lattice.solved(flat(size, 2, 1), flat(size, 2, 1))
    board = (size.target - 3, size.target - 7)
    got = lattice.objective(values, size, board)
    want = boundary.needs_at(size, board)
    assert want == (3, 7)
    assert (got[want[0]:, :] == 1.0).all()
    assert (got[:want[0], want[1]:] == 0.0).all()
    #: a deterministic matchup settles the interior too, so this says only that the two
    #: saturated regions do not meet: the cells below both needs are the live ones
    assert got[:want[0], :want[1]].shape == (3, 7)


def test_the_objective_at_nil_nil_is_the_table_a_served_model_reads(matchup):
    """
    One table serves every board on the serving side, and the shifted form is the boundary's.

    `discard.value_under` walks from the real scores and `ply6.below_under` stops at the target,
    so both index `W` absolutely. A loop handing a served model the shifted table would price
    every hand from the wrong row, and the shapes are identical so nothing would raise.
    """
    size = CRAMPED
    values = lattice.solved(*matchup)
    at_nil = lattice.objective(values, size)
    assert at_nil.shape == (boundary.board_width(size),) * 2
    assert np.array_equal(at_nil, lattice.objective(values, size, (0, 0)))
    assert not np.allclose(at_nil, lattice.objective(values, size, (118, 117)))
    #: where the game is live the table is a probability and not an outcome, which is what makes
    #: it an objective rather than a terminal test. Only where it is live: a board one point from
    #: the target is genuinely a certainty and `solved` says so
    assert 0.0 < at_nil[0, 0] < 1.0
