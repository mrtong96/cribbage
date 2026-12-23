"""
§12.6's sampler, and the one check that makes it worth trusting.

**The acceptance test is enumeration.** At `MINI` the opponent's hand can be listed exhaustively --
a few hundred sixes consistent with the public record -- so the quantity the rollout estimates can
also be computed exactly, by a different route, in half a second. §7.1's rule is to check a derived
number against something outside what derived it, and this is the one place in the trainer where
that is available.

Everything else here is about the ways a sampled estimate goes quietly wrong: an opponent drawn from
the wrong distribution, a hand that cannot be resumed because the record was ranks-only, and an
error bar computed from a sample that was silently short.
"""
import itertools

import numpy as np
import pytest

from version_5.src.jit import dealing
from version_5.src.model import shows
from version_5.src.model.board import Lattice
from version_5.src.model.bot import Bot
from version_5.src.model.crib import crib_for
from version_5.src.model.discard import Discard, Pegging
from version_5.src.model.head import Head
from version_5.src.model.tabular import Tabular
from version_5.src.model.tail import Tail, boundary
from version_5.src.rules import hand as rules_hand
from version_5.src.rules.play import Play
from version_5.src.rules.seats import SEAT_SLOTS, Seat, slot_of
from version_5.src.rules.size import MINI as S
from version_5.src.state.solver import SolverState
from version_5.src.trainer import rollout

BOARD = (40, 40)


@pytest.fixture(scope='module')
def model():
    frozen = Tabular(S)
    frozen.train(4_000, temperature=1.0, seed=1)
    head = Head(S, boundary(Tail(frozen), S))
    head.solve(120)
    policy = Discard(S, crib_for(S), Pegging.of(head), shows.table_for(S))
    return policy, Bot(S, policy, head, frozen, seed=3), Lattice.affine(S)


@pytest.fixture(scope='module')
def midway(model):
    """A real state two lays into a hand, which is where the interesting failures live."""
    policy, bot, _ = model
    dealing.seed(11)
    deck, into = dealing.fresh(S), np.zeros((2, S.dealt), dtype=np.int64)
    deal = rules_hand.deal(S, deck, into)
    thrown = {s: tuple(policy.choose(s, deal.held(s))) for s in SEAT_SLOTS}
    kept = {s: tuple(c for c in deal.held(s) if c not in thrown[s]) for s in SEAT_SLOTS}
    play = Play(kept[Seat.PONE], kept[Seat.DEALER], S)
    scores = {s: BOARD[i] for i, s in enumerate(SEAT_SLOTS)}
    for _ in range(2):
        play.lay(bot.choose(SolverState.at_play(play, scores, deal.starter, thrown).asked()))
    return SolverState.at_play(play, scores, deal.starter, thrown).asked()


def thrower(policy):
    return lambda six, seat: policy.choose(seat, six)


def enumerated(state, model):
    """
    Every consistent opponent hand, and the exact value of each lay against all of them.

    Returns `({lay: win}, {lay: points}, how many hands)` -- **both units**, because §12.4 requires
    both on every decision and an estimator checked in one of them is checked in one of them.
    """
    policy, bot, lattice = model
    slots = [row[0] for row in state.public]
    ours = slot_of(state.seat)
    mine = set(state.held) | set(state.thrown) | {
        c for s, c in zip(slots, state.played) if s == ours}
    laid = [c for s, c in zip(slots, state.played) if s != ours]
    seen = mine | set(laid) | {state.starter}
    stock = [c for c in range(S.deck) if c not in seen]
    keep = tuple(sorted(tuple(state.held) + tuple(
        c for s, c in zip(slots, state.played) if s == ours)))

    every = []
    for rest in itertools.combinations(stock, S.dealt - len(laid)):
        six = tuple(sorted(laid + list(rest)))
        thrown = tuple(policy.choose(state.seat.other, six))
        kept = tuple(c for c in six if c not in thrown)
        if all(c in kept for c in laid):
            every.append(rollout.Deal(six, kept, thrown))

    win, points = {}, {}
    for card in state.legal:
        got = [rollout._once(S, state, bot.choose, lattice, BOARD, keep, one,
                             list(state.played), card) for one in every]
        win[card] = float(np.mean([x[0] for x in got]))
        points[card] = float(np.mean([x[1] for x in got]))
    return win, points, len(every)


def test_the_sampled_value_matches_an_exhaustive_enumeration(midway, model):
    """
    **M18's acceptance test** (§12.6, §7.1). The rollout estimates a conditional expectation that
    `MINI` is small enough to compute exactly, so the estimator can be checked against the thing it
    stands in for rather than against itself.

    Checked in standard errors rather than to a tolerance: an estimator whose error bar is honest is
    the claim, and a fixed tolerance would pass a sampler that was merely lucky at this sample size.
    """
    policy, bot, lattice = model
    exact, _, seen = enumerated(midway, model)
    assert seen > 100, 'too few consistent hands for this to be an exhaustive check'

    got = rollout.lay_values(S, midway, thrower(policy), bot.choose, lattice, BOARD,
                             draws=400, seed=5)
    assert {one.action for one in got} == set(midway.legal)
    for one in got:
        off = abs(one.win - exact[one.action]) / one.error
        assert off < 4.0, (f'lay {one.action}: sampled {one.win:.4f} +/- {one.error:.4f} '
                           f'against an exact {exact[one.action]:.4f}, {off:.1f} sigma')


def test_it_orders_the_alternatives_the_way_enumeration_does(midway, model):
    """
    Ordering is what a learner is shown, and it survives sampling error that the values do not.

    This is the weaker claim of the two and the one that matters more: §12.6 says the *best* action
    has to be right and a cost is allowed to be an estimate.

    **Asserted against the sample's own error, not as a strict argmax.** This used to demand that
    400 draws reproduce the enumerated argmax exactly, which is a claim the sample cannot make
    whenever the top two alternatives are closer together than one standard error -- and on this
    fixture they are 0.00006 W apart against an error bar of 0.0007. A strict argmax there is a
    coin flip that happened to be landing the right way up, and it started failing the first time
    the model moved. What §12.6 actually needs is that the action shown to a learner is not
    *measurably* worse than the best one.
    """
    policy, bot, lattice = model
    exact, _, _ = enumerated(midway, model)
    got = rollout.lay_values(S, midway, thrower(policy), bot.choose, lattice, BOARD,
                             draws=400, seed=5)
    shown = sorted(got, key=lambda x: -x.win)[0]
    best = max(exact, key=exact.get)
    assert exact[best] - exact[shown.action] <= shown.error, (
        f'lay {shown.action} is worth {exact[shown.action]:.5f} against the best at '
        f'{exact[best]:.5f}, a gap of {exact[best] - exact[shown.action]:.5f} that exceeds '
        f'the sample\'s own {shown.error:.5f}')


def test_the_points_column_matches_enumeration_too(midway, model):
    """
    §12.4 requires **both** units on every decision, so both have to be checked.

    The points column is the same rollouts read differently -- a hand's point differential rather
    than the win probability it leads to -- so a bug in how a hand is scored, or in which seat the
    differential is signed for, would show here and not in `W`. Its error bar is a different number
    on a different scale, which is why `Sampled` carries two.
    """
    policy, bot, lattice = model
    _, exact, _ = enumerated(midway, model)
    got = rollout.lay_values(S, midway, thrower(policy), bot.choose, lattice, BOARD,
                             draws=400, seed=5)
    for one in got:
        assert one.points_error > 0.0, 'a points estimate without an error cannot be gated (§12.5)'
        off = abs(one.points - exact[one.action]) / one.points_error
        assert off < 4.0, (f'lay {one.action}: sampled {one.points:+.3f} +/- '
                           f'{one.points_error:.3f} against an exact {exact[one.action]:+.3f}, '
                           f'{off:.1f} sigma')


def test_the_two_units_agree_about_which_lay_is_best(midway, model):
    """
    Not required, and worth asserting where it happens to hold.

    §12.4's whole point is that the units can disagree -- §12.2 measures them disagreeing on 92% of
    discards at `(120, 120)`. At a board where the game is not about to end they usually agree, and
    a test that they agree *here* is a check that neither column is scrambled rather than a claim
    that they always will.
    """
    policy, bot, lattice = model
    win, points, _ = enumerated(midway, model)
    assert max(win, key=win.get) == max(points, key=points.get)


def test_the_points_error_dwarfs_the_win_error_because_the_scales_differ(midway, model):
    """
    One error bar cannot gate both units, which is why there are two.

    A hand's differential spans tens of points and a win probability spans one, so a points error
    of a few tenths and a win error of a few ten-thousandths describe the same sample.
    """
    policy, bot, lattice = model
    got = rollout.lay_values(S, midway, thrower(policy), bot.choose, lattice, BOARD,
                             draws=400, seed=5)
    for one in got:
        assert one.points_error > 50 * one.error


def test_the_error_falls_as_the_root_of_the_sample(midway, model):
    """A standard error that did not scale would not be one, and §12.5 gates on it."""
    policy, bot, lattice = model
    small = rollout.lay_values(S, midway, thrower(policy), bot.choose, lattice, BOARD,
                               draws=200, seed=5)
    large = rollout.lay_values(S, midway, thrower(policy), bot.choose, lattice, BOARD,
                               draws=800, seed=5)
    for a, b in zip(small, large):
        assert b.error == pytest.approx(a.error / 2.0, rel=0.35)
        assert b.points_error == pytest.approx(a.points_error / 2.0, rel=0.35)


# --- the ways a sampled opponent goes quietly wrong ----------------------------------------------

def test_the_opponent_never_holds_a_card_somebody_else_has(midway, model):
    """
    The hero's **laid** cards have left `held`, so a stock built from `held | thrown` deals them
    back and the two hands overlap -- which `hand.play` refuses loudly, but only because it checks.
    """
    policy, _, _ = model
    rng = np.random.default_rng(3)
    slots = [row[0] for row in midway.public]
    ours = slot_of(midway.seat)
    mine = set(midway.held) | set(midway.thrown) | {
        c for s, c in zip(slots, midway.played) if s == ours}

    for one in rollout.deals_for(S, midway, thrower(policy), 80, rng):
        assert len(set(one.opponent)) == S.dealt
        assert not (set(one.opponent) & mine), 'the opponent was dealt one of the hero\'s cards'
        assert midway.starter not in one.opponent


def test_every_sampled_opponent_could_have_laid_what_it_laid(midway, model):
    """
    §12.6's conditioning, which is exact on the discard: a six whose throw under the model would
    not have kept the cards we watched this seat lay is not a hand it could be holding.
    """
    policy, _, _ = model
    rng = np.random.default_rng(3)
    slots = [row[0] for row in midway.public]
    laid = [c for s, c in zip(slots, midway.played) if s != slot_of(midway.seat)]
    assert laid, 'this fixture is meant to have the opponent already committed to a card'

    for one in rollout.deals_for(S, midway, thrower(policy), 80, rng):
        assert all(c in one.keep for c in laid)
        assert set(one.keep) | set(one.thrown) == set(one.opponent)


def test_a_short_sample_raises_rather_than_reporting_a_tight_error(midway, model):
    """
    A caller that asked for a thousand draws and silently got a hundred would report an error bar
    three times too small -- which is worse than no number, because it looks like a resolved one.
    """
    policy, _, _ = model
    rng = np.random.default_rng(3)
    with pytest.raises(RuntimeError, match='consistent'):
        rollout.deals_for(S, midway, thrower(policy), 50, rng, tries=0)


def test_common_random_numbers_put_every_alternative_on_the_same_continuations(midway, model):
    """
    §9.2's pairing, applied to one decision: the shared noise cancels in the difference rather than
    being averaged down, which is what makes a few hundred draws enough to order alternatives.

    Asserted through reproducibility -- one seed gives one set of continuations, and every lay is
    priced against all of them -- because the variance reduction itself is a property of the
    estimator rather than of any single run.
    """
    policy, bot, lattice = model
    kw = dict(draws=150, seed=11, reseed=bot.reseed)
    one = rollout.lay_values(S, midway, thrower(policy), bot.choose, lattice, BOARD, **kw)
    two = rollout.lay_values(S, midway, thrower(policy), bot.choose, lattice, BOARD, **kw)
    assert [x.win for x in one] == [x.win for x in two]
    assert len({x.draws for x in one}) == 1, 'every lay saw the same number of continuations'

    # without `reseed` the opponent's cards are shared but the policy's draws are not, so the
    # arms are only half paired -- and the call is not reproducible, which is the visible symptom
    loose = dict(draws=150, seed=11)
    assert ([x.win for x in rollout.lay_values(S, midway, thrower(policy), bot.choose,
                                               lattice, BOARD, **loose)]
            != [x.win for x in rollout.lay_values(S, midway, thrower(policy), bot.choose,
                                                  lattice, BOARD, **loose)])


def test_a_projection_carries_the_cards_so_a_hand_can_be_resumed(midway):
    """
    §12.6's reason for `PlayerState.played`: the show counts the four cards a seat **kept**,
    including the ones it has already laid, so a rollout cannot rebuild either scoring hand from
    `public`'s ranks alone.
    """
    assert midway.played, 'this fixture is two lays in'
    assert len(midway.played) == len(midway.public)
    for card, (_, rank, _) in zip(midway.played, midway.public):
        assert card // S.suits == rank, 'played is public with its suits'


# --- the best action comes from the stored play, not from the sample ---------------------------

def test_the_best_lay_is_read_from_the_stored_strategy_not_the_sample(midway, model):
    """
    §12.6, as specified: **the best action is read, every cost is sampled.**

    At equilibrium every action in the average strategy's support has equal counterfactual value
    and everything outside has less, so the support *is* the set of best actions -- and the stored
    policy answers "what should I have done" with no sampling error at all. Sampling is for the
    cost, which is the part with no closed form.

    An earlier version took the sampled argmax for both, which is noisier and can pick wrong.
    """
    from version_5.src.trainer.advise import Playing

    policy, bot, lattice = model
    reading = Playing(S, thrower(policy), bot.choose, lattice, BOARD, draws=120, seed=2,
                      weights=bot._in_window)
    sampling = Playing(S, thrower(policy), bot.choose, lattice, BOARD, draws=120, seed=2)

    legal = list(midway.legal)
    weights = bot._in_window(midway, legal)
    assert weights is not None, 'this fixture is meant to be inside the window'
    wanted = legal[int(np.argmax(weights))]

    got = reading.choose(midway, midway.legal[0])
    assert 'read from the stored play' in got.note
    assert got.best == wanted, 'the leading cost is the strategy\'s own pick, not the sample\'s'
    assert got.costs[0].win == 0.0, 'the model\'s own pick costs nothing by construction'
    assert {c.action for c in got.costs} == set(legal)

    loose = sampling.choose(midway, midway.legal[0])
    assert 'taken from the sample' in loose.note


def test_past_the_window_it_falls_back_and_says_so(model):
    """
    The served model has no strategy past ply four -- that is §5.5's frozen tail -- so there is no
    support to read and the sample is the only answer. Saying which happened matters: "the model
    prefers this" and "the sample preferred this" are different claims.
    """
    from version_5.src.trainer.advise import Playing

    policy, bot, lattice = model
    outside = Playing(S, thrower(policy), bot.choose, lattice, BOARD, draws=60, seed=2,
                      weights=lambda view, legal: None)
    assert outside._best(None, [1, 2, 3]) is None
