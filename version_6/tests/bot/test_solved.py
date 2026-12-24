"""
The fitted model, served (M14, DESIGN.md §4.6).

What has to hold, in order of how quietly each one fails:

  * **what is served inside the window is the solve's own mixture**, not a reading of it. Every
    substitute was measured and costs between 5x and 51x the duality gap, and the worst of them
    scores identically at 300 and 4,800 iterations -- a bot that cannot tell a better solve from a
    worse one is the one thing a milestone about rating fidelities cannot ship;
  * **the temperature does not reach it**, since a mixture is not a price;
  * **the seam holds over whole hands**: five lays from the head, the rest from the tail, and
    nothing in between that no model answers for;
  * **the discard is the model's own**, so serving it sharp reproduces `discard.choose`.
"""
import itertools

import numpy as np
import pytest

from version_6.src.bot.serving import Mixture
from version_6.src.bot.solved import DECK, REACH, TAIL, Solved
from version_6.src.model import alternate, belief, discard, fitted, solver
from version_6.src.jit.cards import rank_of
from version_6.src.ladder import pairs
from version_6.src.rules import deck
from version_6.src.rules.cards import deck_of, ranks_in
from version_6.src.rules.hand import Hand
from version_6.src.rules.seats import DEALER, PONE, SEAT_SLOTS, slot_of
from version_6.src.rules.size import CRAMPED, MINI
from version_6.src.state.solver import SolverState
from version_6.src.trainer import rollout

STEPS = 60


@pytest.fixture(scope='module')
def model():
    """A short loop at `CRAMPED`, stored as the artifact a bot is built from."""
    size = CRAMPED
    every = list(itertools.combinations(deck_of(size), size.dealt))
    rng = np.random.default_rng(5)
    hands = [every[int(i)] for i in rng.choice(len(every), 60, replace=False)]
    window = alternate.window_of(size, 5)
    got = alternate.alternate(size, rounds=2, steps=STEPS, hands=hands, window=window)
    flat, tabulate = window
    prior = alternate.priors_of({seat: got[-1].tables[seat].keeps for seat in (PONE, DEALER)},
                                flat.root_class)
    solve = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=tabulate)
    for _ in range(STEPS):
        solve.iterate()
    return fitted.of_round('ev-test', size, got[-1], solve, rounds=2, steps=STEPS, swept=60)


@pytest.fixture(scope='module')
def bot(model):
    return Solved(model, seed=3)


def played(size, bot, many=12, seed=11):
    """Hands laid out by the model, yielding each seat's view before it acts."""
    deck.seed(seed)
    for _ in range(many):
        cards, starter = deck.deal(size)
        hand = Hand(cards, size, board=(0, 0))
        before = SolverState.at_discard(size, cards.pone, cards.dealer, (0, 0))
        for seat in SEAT_SLOTS:
            hand.discard(seat, bot.choose(before.project(seat)))
        hand.turn_starter(starter)
        kept = tuple(hand.kept(seat) for seat in SEAT_SLOTS)
        at = 0
        while not hand.play.spent:
            seat = hand.play.turn
            state = SolverState.of(hand.play, kept, ((), ()), starter, (0, 0)).project(seat)
            yield at, state
            hand.lay(bot.choose(state))
            at += 1


def test_a_lay_inside_the_window_is_the_head_s_own_mixture(model, bot):
    """
    Served as itself, weight for weight, and not as any reading of it.

    The alternatives were graded the way §4.1b grades a solve -- both seats playing them at
    `CRAMPED` over 4,800 iterations -- as the duality gap: the mixture **0.097**, the mixture
    trimmed below 0.01 0.503, its mode alone 1.853, and uniform over its support **4.963**.
    """
    seen = 0
    for at, state in played(CRAMPED, bot):
        if at >= 5:
            continue
        got = bot.lays(state)
        assert isinstance(got, Mixture), 'the window has a strategy here, not prices'
        stored = bot.head.weights(state)
        assert got == stored
        served = bot.serve(got, state)
        assert np.isclose(sum(served.values()), 1.0)
        for card, share in served.items():
            assert np.isclose(share, stored[card] / sum(stored.values()))
        assert set(got) <= set(state.legal()), 'it mixes over cards this seat can actually lay'
        seen += 1
    assert seen > 40, 'the window answered for the early lays of every hand'


def test_the_temperature_does_not_reach_a_mixture(model):
    """
    A mixture is what the rung plays and not what it is worth, so there is nothing to soften.

    version_5 recorded the same at the same seam. What makes it worth a test rather than a
    comment is the failure it forbids: read at zero, a mixture would collapse to its mode, which
    is version_3's argmax bug arrived at from the other side and 19x the gap.
    """
    sharp, soft = Solved(model, seed=3), Solved(model, seed=3, temperature=1.5)
    spread = 0
    for at, state in played(CRAMPED, sharp):
        if at >= 5:
            continue
        got = sharp.lays(state)
        assert sharp.serve(got, state) == soft.serve(got, state)
        if len(got) > 1:
            spread += 1
            served = sharp.serve(got, state)
            assert max(served.values()) < 1.0, 'and it is not collapsing to the mode'
    assert spread > 5, 'some of those states really did mix'


def test_a_lay_past_the_window_is_priced_by_the_tail(bot):
    """
    Five of a hand's eight lays come from the head and the rest from the ply-6 model (§4.1a).

    Past the window the published numbers are prices again, so they go back through the
    temperature like any other rung's -- which is why the kind travels with the mapping rather
    than with the bot.
    """
    seen = 0
    for at, state in played(CRAMPED, bot):
        if at < 5:
            continue
        got = bot.lays(state)
        assert not isinstance(got, Mixture), 'the tail prices, it does not mix'
        #: one card a legal **rank**, because the play reads no suit and two cards of one rank are
        #: two ways to make one decision -- which is what `decision.position_of` keys on
        assert set(got) <= set(state.legal())
        assert ({rank_of(card, CRAMPED.suits) for card in got}
                == {rank_of(card, CRAMPED.suits) for card in state.legal()})
        assert len(state.held) + state.opponent_cards <= TAIL
        seen += 1
    assert seen > 20


def _tails(bot):
    """Every tail decision in `played` where the opponent still holds a card."""
    return [state for at, state in played(CRAMPED, bot, many=30)
            if len(state.held) + state.opponent_cards <= TAIL and state.opponent_cards]


def _by_class(weights: dict) -> dict:
    total = sum(weights.values())
    out = {}
    for ranks, weight in weights.items():
        out[ranks] = out.get(ranks, 0.0) + weight / total
    return out


def test_a_reach_tail_is_a_different_player_and_says_so(model):
    """A duel cache keyed by name must not serve one tail's games as the other's (§4.6b)."""
    assert Solved(model).name == 'ev-test'
    assert Solved(model).prior == REACH, 'the posterior tail is the shipped one'
    assert Solved(model, prior=DECK).name == 'ev-test+deck'
    with pytest.raises(ValueError, match='not a tail prior'):
        Solved(model, prior='uniform')


def test_the_reach_tail_is_the_rollout_s_posterior_read_exactly(model, bot):
    """
    `Solved.reach` and `rollout.Worlds` are one posterior, by two routes: the keep the opponent's
    discard was priced to make, then Bayes on its lays. Class for class, not just on average.

    Where the rollout declines -- play its belief gives no weight to -- the tail is the deck's.
    """
    reach = Solved(model, layout=bot.head.layout, prior=REACH)
    compared = 0
    for state in _tails(bot):
        try:
            worlds = rollout.Worlds(state, reach)
        except rollout.Inconsistent:
            assert reach.reach(state).weights == belief.deck(state, state.opponent_cards).weights
            continue
        compared += 1
        mine = _by_class({tuple(sorted(ranks_in(cards, CRAMPED))): weight
                          for cards, weight in reach.reach(state).folded(CRAMPED).items()})
        theirs = _by_class(dict(zip((tuple(sorted(one)) for one in worlds.classes),
                                    worlds.mass)))
        assert set(mine) == set(theirs)
        for ranks in mine:
            assert mine[ranks] == pytest.approx(theirs[ranks], abs=1e-12)
    assert compared > 10


def test_a_reach_tail_differs_from_the_deck_somewhere(model, bot):
    """Otherwise the variant is the deck tail under another name and the duel measures nothing."""
    reach = Solved(model, layout=bot.head.layout, prior=REACH)
    states = _tails(bot)
    assert any(reach.reach(state).folded(CRAMPED) != _uniform(state) for state in states)


def _uniform(state):
    return belief.deck(state, state.opponent_cards).folded(CRAMPED)


def test_a_reach_tail_falls_back_to_the_deck_against_play_the_model_never_makes(model, bot,
                                                                                 monkeypatch):
    """A human can lay what the head gives no weight to, and the tail must still answer."""
    reach = Solved(model, layout=bot.head.layout, prior=REACH)
    monkeypatch.setattr(Solved, '_chance', lambda *_: 0.0)
    state = _tails(bot)[0]
    assert reach.reach(state).weights == belief.deck(state, state.opponent_cards).weights
    deck = Solved(model, layout=bot.head.layout, prior=DECK)
    assert reach.lays(state) == deck.lays(state)


def test_serving_the_discard_sharp_is_the_model_s_own_choice(model, bot):
    """
    The bot's throw and `discard.choose` are one decision, which is what §4.6 asks of the split.

    `split_values` publishes and `choose` reads, so a bot that served something else would mean
    the model's stated prices and its played card had come apart -- the shape of defect §4.6 is
    written against, one stage up from version_3's.
    """
    deck.seed(4)
    for _ in range(6):
        cards, _ = deck.deal(CRAMPED)
        before = SolverState.at_discard(CRAMPED, cards.pone, cards.dealer, (0, 0))
        for seat in SEAT_SLOTS:
            state = before.project(seat)
            slot = slot_of(seat)
            keep, throw = discard.choose(CRAMPED, state.kept, slot, model.pairs, model.axes,
                                         room=bot.room, tables=model.tables[1 - slot])
            served = bot.serve(bot.throws(state), state)
            assert max(served, key=served.get) == throw
            assert np.isclose(served[throw], 1.0), 'sharp is a point mass on the best split'


def test_the_seam_holds_over_whole_hands(bot):
    """
    **The claim `lays` raises on**: inside the window, the head always has a mixture.

    A holding the support never admitted would fall through to a tail that refuses to answer more
    than three cards back, so this is a real failure mode and not a defensive branch. Measured
    over whole hands rather than over the tree, because what the support admits and what a seat
    actually arrives holding are different questions.
    """
    where = {'head': 0, 'tail': 0}
    for at, state in played(CRAMPED, bot, many=25, seed=7):
        got = bot.lays(state)
        where['head' if isinstance(got, Mixture) else 'tail'] += 1
        assert got, 'a seat was asked to act and nothing answered'
    assert where['head'] == 25 * 5, 'five lays a hand come from the head'
    assert where['tail'] == 25 * 3, 'and three from the tail'


def test_the_symmetry_control_still_splits_every_pair_for_a_rung_that_mixes(model):
    """
    §4.6's control, which is a number the harness owes whatever the bots are worth.

    **A served mixture is the hardest case for it**: this rung draws from its own stream at every
    lay inside the window, so an asymmetry in the seating join or in the chair seeding shows up
    here and nowhere else. Exactly 0.5 with no sampling error at all, because seeding by chair
    makes the two arms one game with the players relabelled.
    """
    one = Solved(model, seed=1)
    two = Solved(model, layout=one.head.layout, name='ev-mirror', seed=2)
    got = pairs.observe(one, two, model.size, pairs=6, seed=11)
    assert set(got.scores) == {0.5}, 'every pair is a split, not a half on average'
    assert got.decisive == 0 and got.score == 0.5


def test_a_model_under_an_objective_cannot_exist_without_the_spread_it_prices_from(model):
    """
    `pairs` under a bending `W` is a different number, and `value_under` reads a spread (§4.3j).

    **Refused where the model is built and no longer where it is served**, which is M15 moving
    the check one step earlier: a board model that reached a bot without its spread would price
    every split with the right shape and the wrong objective, and `bot/solved.py` is too late to
    be the only place that cannot happen. What is served is `tests/bot/test_boarded.py`.
    """
    wide = 2 * CRAMPED.target
    with pytest.raises(ValueError, match='carries no spread'):
        fitted.Fitted(model.name, model.size, model.counts, model.sigma, model.pairs,
                      model.axes, table=np.zeros((wide, wide)))


def test_a_model_mounted_on_another_enumeration_is_refused(model):
    """
    Every position in `sigma` is an offset into one walk of the window (§6.7).

    The digest refuses a stored file read against the wrong size; this refuses the same mistake
    made in memory, where no file was involved to carry a digest.
    """
    with pytest.raises(ValueError, match='not the same enumeration'):
        fitted.Mounted(model, solver.Layout(MINI, model.plies))


def test_two_bots_over_one_enumeration_share_the_layout(model):
    """
    2.17 GiB at `STANDARD`, which a ladder match would otherwise pay twice for one window.

    Shared rather than cached: a cache holding a layout is a cache nobody can drop, which is the
    same argument `alternate.window_of` makes about handing the tabulate back.
    """
    layout = solver.Layout(model.size, model.plies)
    one, two = Solved(model, layout=layout), Solved(model, layout=layout, name='other')
    assert one.head.layout is two.head.layout is layout
    assert (one.name, two.name) == ('ev-test', 'other'), 'the artifact names it unless told'
