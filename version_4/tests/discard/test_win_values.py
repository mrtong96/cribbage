"""
Pricing a discard in win probability (DESIGN.md §8.1.2).

The pricing is deliberately the *same* recursion step as §8.1's sweep, so the properties that hold
there must hold here: a state already decided prices at 1 or 0 whatever is thrown, and far from the
target the whole expression collapses to a dot product against `W`.

Two things beyond the arithmetic are worth guarding:

  * **the fallback is whole-hand.** A win probability and a points value cannot be compared on one
    axis, so a decision with any untrusted option reverts entirely rather than mixing scales;
  * **the board travels per bot.** One `Policy` is shared by every bot playing it, so a score kept
    on the policy would leak between the two sides of a pair. It goes through `Bot.memory`.
"""
import numpy as np
import pytest

from version_4.src.discard.serving import SolvedDiscards
from version_4.src.discard.win_values import MIN_SEEN, Pricer, WinDiscards
from version_4.src.lattice import sweep as sweep_module
from version_4.src.rules.cards import DECK
from version_4.src.rules.hand import TARGET
from version_4.src.rules.seats import Seat
from version_4.src.score_histogram import by_keep, ordered

MODELS = 'version_4/resources/models/'


@pytest.fixture(scope='module')
def pricer():
    return Pricer(by_keep.load(MODELS + 'by_keep.npz'),
                  ordered.load(MODELS + 'ordered_race.npz'),
                  sweep_module.load(MODELS + 'sweep_w.npz'))


@pytest.fixture(scope='module')
def candidates():
    table = by_keep.load(MODELS + 'by_keep.npz')
    keeps = np.argsort(-table.seen[:, 0])[:15]        # the best-observed keeps, so all are usable
    return keeps, np.arange(15) % table.thrown.shape[0]


def test_a_lopsided_position_prices_near_certainty(pricer, candidates):
    """
    Hero needs 3, villain needs 31: the choice of throw is worth almost nothing.

    Deliberately *not* asserted as exactly 1. A dealer needing three points usually but does not
    always take them, and a pone can reach 31 in a single hand — the largest this project has
    measured on one side is 43. A test demanding certainty here would be asserting something false
    about cribbage, and would have to be weakened the first time the kernel got more accurate.
    """
    keeps, throws = candidates
    ahead, usable = pricer.values(Seat.DEALER, keeps, throws, TARGET - 3, TARGET - 31)
    assert usable.any()
    assert (ahead[usable] > 0.999).all()

    behind, usable = pricer.values(Seat.PONE, keeps, throws, TARGET - 31, TARGET - 3)
    assert (behind[usable] < 0.001).all()


def test_every_value_is_a_probability(pricer, candidates):
    keeps, throws = candidates
    for hero, villain in [(0, 0), (60, 60), (100, 100), (118, 118), (120, 0), (0, 120)]:
        for seat in Seat:
            values, usable = pricer.values(seat, keeps, throws, hero, villain)
            assert (values[usable] >= -1e-9).all() and (values[usable] <= 1 + 1e-9).all()


def test_far_from_the_target_it_is_a_dot_product_against_w(pricer, candidates):
    """
    Where nothing can cross, the terminal term vanishes and the value is exactly the expectation of
    `W` over the hand's outcomes. Recomputing that independently checks the crib convolution and
    the seat handling, which is where an index error would otherwise hide.
    """
    keeps, throws = candidates
    hero, villain, seat = 0, 0, Seat.DEALER
    values, usable = pricer.values(seat, keeps, throws, hero, villain)

    slot = 1
    mine, theirs, crib = pricer.mine[:, slot], pricer.theirs[:, slot], pricer.crib[:, slot]
    cap = mine.shape[1]
    for index in np.nonzero(usable)[0][:3]:
        keep, throw = keeps[index], throws[index]
        own = np.convolve(mine[keep], crib[throw])          # the dealer takes the crib
        other = theirs[keep]
        block = pricer.win[hero:hero + len(own), villain:villain + len(other), 1 - slot]
        want = float(np.outer(own, other)[:block.shape[0], :block.shape[1]].ravel()
                     @ block.ravel())
        assert values[index] == pytest.approx(want, abs=1e-9)


def test_the_pone_takes_the_crib_on_the_other_side(pricer, candidates):
    """
    A dealer keeps its own crib and a pone concedes it. Swapping that would still produce numbers
    in range, and would be wrong everywhere.
    """
    keeps, throws = candidates
    as_dealer, ok_d = pricer.values(Seat.DEALER, keeps, throws, 60, 60)
    as_pone, ok_p = pricer.values(Seat.PONE, keeps, throws, 60, 60)
    both = ok_d & ok_p
    assert both.any()
    assert as_dealer[both].mean() > as_pone[both].mean()


def test_a_thin_keep_is_refused_rather_than_guessed(pricer):
    """`usable` is what tells the caller the distribution is not there to be trusted."""
    table = by_keep.load(MODELS + 'by_keep.npz')
    thin = np.argsort(table.seen[:, 0])[:5]
    if table.seen[thin, 0].min() >= MIN_SEEN:
        pytest.skip('this artifact observes every keep often enough')
    values, usable = pricer.values(Seat.PONE, thin, np.zeros(len(thin), int), 60, 60)
    assert not usable.all()
    assert values[~usable] == pytest.approx(0.0)


# --- the policy ---------------------------------------------------------------------------------------

@pytest.fixture(scope='module')
def discards(pricer):
    table = by_keep.load(MODELS + 'by_keep.npz')
    return WinDiscards(pricer, SolvedDiscards(peg_ev=table.peg_ev()))


def test_it_prices_every_physical_throw(discards):
    six = tuple(DECK[i] for i in (0, 5, 14, 23, 31, 44))
    values = discards.values(Seat.DEALER, six, (0, 0))
    assert len(values) == 15
    assert all(isinstance(value, float) for value in values.values())


def test_the_board_changes_the_answer(discards):
    """
    The whole point: the same six cards priced at two scores must be able to disagree. If this ever
    passes trivially, the score is not reaching the pricing.
    """
    six = tuple(DECK[i] for i in (0, 1, 2, 16, 30, 44))
    early = discards.values(Seat.DEALER, six, (0, 0))
    late = discards.values(Seat.DEALER, six, (112, 118))
    assert max(early, key=early.get) != max(late, key=late.get) or \
        not np.allclose(list(early.values()), list(late.values()))


def test_the_board_arrives_through_memory_not_the_policy(discards):
    """
    Guards the property that makes this safe to share: two bots playing one policy must not see
    each other's score. `rate` reads the board from the per-bot memory it is handed.
    """
    six = tuple(DECK[i] for i in (0, 1, 2, 16, 30, 44))
    options = [(a, b) for i, a in enumerate(six) for b in six[i + 1:]]
    early = discards.rate(Seat.DEALER, six, options, {'board': (0, 0)})
    late = discards.rate(Seat.DEALER, six, options, {'board': (112, 118)})
    assert not np.allclose(early, late)
    assert not hasattr(discards, 'board')


# --- the walk against exhaustive enumeration ---------------------------------------------------------

def brute_force(phase, crib, wants_hero, wants_villain, hero_deals, win, hero, villain, slot):
    """
    The same hand, enumerated outcome by outcome instead of propagated as a distribution.

    Deliberately a different shape of computation: nested loops over every combination of phase
    results, each walked through the award order (§3.4) with an explicit stop the moment someone
    crosses. `_walk` carries a joint distribution and splits absorbed mass off at each phase; if the
    two agree on a game small enough to enumerate, the propagation is right.
    """
    from version_4.src.score_histogram.by_keep import (PHASE_FOE_PLAY, PHASE_FOE_SHOW,
                                                       PHASE_HEELS, PHASE_OWN_PLAY,
                                                       PHASE_OWN_SHOW)
    support = [np.nonzero(row)[0] for row in phase]
    crib_support = np.nonzero(crib)[0]
    total = 0.0

    for heels in support[PHASE_HEELS]:
        for own_play in support[PHASE_OWN_PLAY]:
            for foe_play in support[PHASE_FOE_PLAY]:
                for own_show in support[PHASE_OWN_SHOW]:
                    for foe_show in support[PHASE_FOE_SHOW]:
                        for extra in crib_support:
                            weight = (phase[PHASE_HEELS, heels] * phase[PHASE_OWN_PLAY, own_play]
                                      * phase[PHASE_FOE_PLAY, foe_play]
                                      * phase[PHASE_OWN_SHOW, own_show]
                                      * phase[PHASE_FOE_SHOW, foe_show] * crib[extra])
                            if weight <= 0.0:
                                continue
                            total += weight * _resolve(
                                heels, own_play, foe_play, own_show, foe_show, extra,
                                wants_hero, wants_villain, hero_deals, win, hero, villain, slot)
    return total


def _resolve(heels, own_play, foe_play, own_show, foe_show, extra,
             wants_hero, wants_villain, hero_deals, win, hero, villain, slot):
    """One fully determined hand: who crossed, and when, in rules order."""
    mine = theirs = 0

    def crossed():
        return mine >= wants_hero, theirs >= wants_villain

    # 1. heels, to the dealer
    if hero_deals:
        mine += heels
        if mine >= wants_hero:
            return 1.0
    else:
        theirs += heels
        if theirs >= wants_villain:
            return 0.0

    # 2. the play: both score, and both crossing is the one tie this model cannot resolve
    mine += own_play
    theirs += foe_play
    hero_out, villain_out = crossed()
    if hero_out and villain_out:
        return 0.5
    if hero_out:
        return 1.0
    if villain_out:
        return 0.0

    # 3. the pone shows, then the dealer
    for points, to_hero in (((own_show, True) if not hero_deals else (foe_show, False)),
                            ((foe_show, False) if not hero_deals else (own_show, True))):
        if to_hero:
            mine += points
            if mine >= wants_hero:
                return 1.0
        else:
            theirs += points
            if theirs >= wants_villain:
                return 0.0

    # 4. the crib, last, and the dealer's
    if hero_deals:
        mine += extra
        if mine >= wants_hero:
            return 1.0
    else:
        theirs += extra
        if theirs >= wants_villain:
            return 0.0

    return win[hero + mine, villain + theirs, 1 - slot]


def toy_phases(rng, cap):
    """Phase distributions on a handful of small values, so enumeration stays finite."""
    from version_4.src.score_histogram.by_keep import NUM_PHASES
    phase = np.zeros((NUM_PHASES, cap))
    for row in range(NUM_PHASES):
        picks = rng.choice(np.arange(0, 6), size=3, replace=False)
        weights = rng.random(3) + 0.1
        phase[row, picks] = weights / weights.sum()
    crib = np.zeros(cap)
    picks = rng.choice(np.arange(0, 6), size=3, replace=False)
    weights = rng.random(3) + 0.1
    crib[picks] = weights / weights.sum()
    return phase, crib


@pytest.mark.parametrize('seed', range(6))
@pytest.mark.parametrize('hero_deals', [True, False])
def test_the_walk_matches_an_exhaustive_enumeration(seed, hero_deals):
    """
    The oracle §7.4 asks for. The walk is the only place award *order* is modelled, and the endgame
    result rests entirely on it — so it is checked against a computation that shares none of its
    structure, on games small enough to enumerate completely.
    """
    from version_4.src.discard.win_values import _walk
    from version_4.src.score_histogram.by_keep import CAP

    rng = np.random.default_rng(seed)
    phase, crib = toy_phases(rng, CAP)
    win = rng.random((121, 121, 2))
    hero, villain = 100, 104
    wants_hero, wants_villain = TARGET - hero, TARGET - villain

    got = _walk(phase, crib, wants_hero, wants_villain, hero_deals, win, hero, villain,
                1 if hero_deals else 0)
    want = brute_force(phase, crib, wants_hero, wants_villain, hero_deals, win, hero, villain,
                       1 if hero_deals else 0)
    assert got == pytest.approx(want, abs=1e-12)


@pytest.mark.parametrize('hero', [90, 100, 110, 116, 120])
def test_the_walk_matches_enumeration_across_the_endgame(hero):
    """Every distance from the target, since the absorbing behaviour changes with the thresholds."""
    from version_4.src.discard.win_values import _walk
    from version_4.src.score_histogram.by_keep import CAP

    rng = np.random.default_rng(hero)
    phase, crib = toy_phases(rng, CAP)
    win = rng.random((121, 121, 2))
    villain = 112
    got = _walk(phase, crib, TARGET - hero, TARGET - villain, True, win, hero, villain, 1)
    want = brute_force(phase, crib, TARGET - hero, TARGET - villain, True, win, hero, villain, 1)
    assert got == pytest.approx(want, abs=1e-12)


# --- the joint play and the boundary table (§18.6 W4) ---------------------------------------

def brute_force_joint(phase, crib, joint, wants_hero, wants_villain, hero_deals,
                      win, hero, villain, slot):
    """
    `brute_force`, with the play drawn from a joint instead of two independent marginals.

    Shares no structure with the propagation: every outcome is walked through the award order with
    an explicit stop the moment someone crosses.
    """
    from version_4.src.score_histogram.by_keep import (PHASE_FOE_SHOW, PHASE_HEELS,
                                                       PHASE_OWN_SHOW)
    support = [np.nonzero(row)[0] for row in phase]
    total = 0.0
    for heels in support[PHASE_HEELS]:
        for own_play, foe_play in zip(*np.nonzero(joint)):
            for own_show in support[PHASE_OWN_SHOW]:
                for foe_show in support[PHASE_FOE_SHOW]:
                    for extra in np.nonzero(crib)[0]:
                        weight = (phase[PHASE_HEELS, heels] * joint[own_play, foe_play]
                                  * phase[PHASE_OWN_SHOW, own_show]
                                  * phase[PHASE_FOE_SHOW, foe_show] * crib[extra])
                        if weight <= 0.0:
                            continue
                        total += weight * _resolve(
                            heels, int(own_play), int(foe_play), own_show, foe_show, extra,
                            wants_hero, wants_villain, hero_deals, win, hero, villain, slot)
    return total


@pytest.mark.parametrize('hero_deals', [True, False])
def test_a_product_joint_reproduces_the_marginal_walk(hero_deals):
    """
    The pin between the two forms. `_award_play` multiplies its marginals, so handing the joint form
    that same outer product has to give back the identical number — not close, identical.
    """
    from version_4.src.discard.win_values import _walk, walk_joint
    from version_4.src.score_histogram.by_keep import CAP, PHASE_FOE_PLAY, PHASE_OWN_PLAY

    rng = np.random.default_rng(5)
    phase, crib = toy_phases(rng, CAP)
    win = rng.random((121, 121, 2))
    hero, villain = 100, 104
    joint = np.outer(phase[PHASE_OWN_PLAY], phase[PHASE_FOE_PLAY])
    slot = 1 if hero_deals else 0

    marginal = _walk(phase, crib, TARGET - hero, TARGET - villain, hero_deals,
                     win, hero, villain, slot)
    got = walk_joint(phase, crib, joint, TARGET - hero, TARGET - villain, hero_deals,
                     win, hero, villain, slot)
    assert got == pytest.approx(marginal, abs=1e-12)


@pytest.mark.parametrize('seed', range(4))
def test_a_dependent_joint_matches_enumeration(seed):
    """
    The check the scoped one does not make. A product joint would pass even if the joint form
    silently re-factorised its argument; this one is correlated, so it cannot.
    """
    from version_4.src.discard.win_values import walk_joint
    from version_4.src.score_histogram.by_keep import CAP

    rng = np.random.default_rng(100 + seed)
    phase, crib = toy_phases(rng, CAP)
    win = rng.random((121, 121, 2))
    joint = np.zeros((CAP, CAP))
    for own, foe in ((0, 5), (2, 3), (4, 1), (5, 0)):
        joint[own, foe] = rng.random() + 0.1
    joint /= joint.sum()
    hero, villain, hero_deals = 103, 108, True

    got = walk_joint(phase, crib, joint, TARGET - hero, TARGET - villain, hero_deals,
                     win, hero, villain, 1)
    want = brute_force_joint(phase, crib, joint, TARGET - hero, TARGET - villain, hero_deals,
                             win, hero, villain, 1)
    assert got == pytest.approx(want, abs=1e-12)


@pytest.mark.parametrize('hero_deals', [True, False])
@pytest.mark.parametrize('hero', [100, 112, 118])
def test_the_boundary_table_is_the_shows_run_forwards_from_each_cell(hero, hero_deals):
    """
    §18.7's factorisation, checked rather than assumed: pulling a value back through the shows has
    to give the same answer as pushing a point mass forward through them, at every banked pair.

    This is what turns a `W` leaf from a walk into an index, so an error here would be spread across
    every leaf of every state and visible in none of them.
    """
    from version_4.src.discard.win_values import _shows, boundary
    from version_4.src.score_histogram.by_keep import CAP

    rng = np.random.default_rng(hero + int(hero_deals))
    phase, crib = toy_phases(rng, CAP)
    win = rng.random((121, 121, 2))
    villain = 109
    wants_hero, wants_villain = TARGET - hero, TARGET - villain
    slot = 1 if hero_deals else 0

    table = boundary(phase, crib, wants_hero, wants_villain, hero_deals, win, hero, villain, slot)
    wanted = ((0, 0), (1, 0), (0, 2), (3, 4), (table.shape[0] - 1, table.shape[1] - 1))
    for banked_hero, banked_villain in wanted:
        if banked_hero >= table.shape[0] or banked_villain >= table.shape[1]:
            continue                        # close to the target the grid is only a few rows deep
        grid = np.zeros(table.shape)
        grid[banked_hero, banked_villain] = 1.0
        forward = _shows(grid, phase, crib, hero_deals, win, hero, villain, slot)
        assert table[banked_hero, banked_villain] == pytest.approx(forward, abs=1e-12), \
            (banked_hero, banked_villain)


def test_the_boundary_table_knows_who_shows_first():
    """
    A banked pair can already be decisive, and *which* seat it decides for is the award order.

    Both seats sit three from the target and every phase awards exactly three, so whoever is asked
    first wins. The hero deals, so the **pone** shows first (§3.4) — and the answer is 0, not 1. A
    table that had the show order backwards would return the confident opposite.
    """
    from version_4.src.discard.win_values import boundary
    from version_4.src.score_histogram.by_keep import CAP, NUM_PHASES

    phase = np.zeros((NUM_PHASES, CAP))
    phase[:, 3] = 1.0                       # every phase awards exactly three
    crib = np.zeros(CAP)
    crib[3] = 1.0
    win = np.full((121, 121, 2), 0.5)
    hero, villain = 118, 118

    dealing = boundary(phase, crib, TARGET - hero, TARGET - villain, True, win, hero, villain, 1)
    assert dealing[0, 0] == pytest.approx(0.0), 'the pone shows first and crosses first'

    # and with the hero as pone, the hero shows first and takes it
    receiving = boundary(phase, crib, TARGET - hero, TARGET - villain, False, win, hero, villain, 0)
    assert receiving[0, 0] == pytest.approx(1.0)
