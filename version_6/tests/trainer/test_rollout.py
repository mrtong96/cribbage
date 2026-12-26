"""
The lay estimator (DESIGN.md §4.6b item 4): paired, reproducible, honest about its error, and
declining an opponent its belief cannot describe rather than drawing one uniformly.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from version_6.src.bot import field
from version_6.src.bot.serving import Mixture
from version_6.src.jit.cards import rank_of
from version_6.src.model import discard
from version_6.src.rules import deck
from version_6.src.rules.hand import Hand
from version_6.src.rules.seats import SEAT_SLOTS
from version_6.src.rules.size import CRAMPED
from version_6.src.state.solver import SolverState
from version_6.src.trainer import advise, rollout
from version_6.src.trainer.review import POINTS, WIN, Doubt
from version_6.tests.conftest import BOARD


@pytest.fixture(scope='module')
def paged(walked):
    ev, into, _ = walked
    return field.open_field(ev, CRAMPED, into)


def _decision(paged, board, seed=0, lays=1):
    """The first position after `lays` lays where the seat to act has two or more cards to lay."""
    for at in range(seed, seed + 200):
        deck.seed(at)
        cards, starter = deck.deal(CRAMPED)
        hand = Hand(cards, CRAMPED, board=board)
        before = SolverState.at_discard(CRAMPED, cards.pone, cards.dealer, board)
        thrown = {seat: paged.choose(before.project(seat)) for seat in SEAT_SLOTS}
        for seat in SEAT_SLOTS:
            hand.discard(seat, thrown[seat])
        hand.turn_starter(starter)
        kept = tuple(hand.kept(seat) for seat in SEAT_SLOTS)
        order = tuple(tuple(thrown[seat]) for seat in SEAT_SLOTS)
        done = 0
        while not hand.play.spent:
            seat = hand.play.turn
            seen = SolverState.of(hand.play, kept, order, starter, board).project(seat)
            if done >= lays and len(seen.legal()) > 1:
                return seen
            hand.lay(int(paged.choose(seen)))
            done += 1
    raise AssertionError('no decision found')


def test_costs_are_paired_differences_and_the_best_costs_nothing():
    same = np.array([1.0, 0.0, 2.0, 1.0])
    best, got = rollout.costs({3: same, 5: same.copy(), 7: same - 0.5})
    assert best == 3 and got[3] == (0.0, 0.0)
    assert got[5] == (0.0, 0.0), 'an identical card read over the same worlds costs exactly zero'
    assert got[7] == (0.5, 0.0), 'a constant shift is known exactly, whatever the worlds'


def test_costs_are_measured_from_the_reference_and_keep_their_sign():
    same = np.array([1.0, 0.0, 2.0, 1.0])
    ref, got = rollout.costs({3: same, 7: same + 0.25, 9: same - 0.5}, reference=3)
    assert ref == 3 and got[3] == (0.0, 0.0)
    assert got[7] == (-0.25, 0.0), 'a card the worlds prefer reads negative, not zero'
    assert got[9] == (0.5, 0.0)


def test_the_reference_is_the_card_the_model_would_most_often_lay(paged):
    seen = _decision(paged, (20, 31), seed=3)
    published = paged.blind.lays(seen)
    got = rollout.preferred(paged.blind, seen)
    assert got in {int(card) for card in seen.legal()}
    if isinstance(published, Mixture):
        by_rank = {}
        for card, weight in published.items():
            by_rank[rank_of(int(card), CRAMPED.suits)] = by_rank.get(
                rank_of(int(card), CRAMPED.suits), 0.0) + float(weight)
        assert by_rank[rank_of(got, CRAMPED.suits)] >= max(by_rank.values()) - rollout.TIE


class _Rung:
    def __init__(self, weights):
        self.weights = weights

    def lays(self, state):
        return Mixture(self.weights)


def _seat(cards):
    return SimpleNamespace(size=SimpleNamespace(suits=4), seat=None, legal=lambda: tuple(cards))


def test_the_reference_is_a_rank_and_a_tie_is_settled_only_among_the_tied():
    """Cards 0-3 are one rank and 4-7 the next: suits are one action in the play."""
    state = _seat((1, 2, 5, 9))
    assert rollout.preferred(_Rung({1: 0.7, 5: 0.3}), state, chosen=2) == 2, \
        'the other suit of the model\'s rank is the model\'s card'
    assert rollout.preferred(_Rung({1: 0.7, 5: 0.3}), state, chosen=5) == 1
    samples = {1: np.zeros(4), 2: np.zeros(4), 5: np.ones(4), 9: np.full(4, 5.0)}
    assert rollout.preferred(_Rung({1: 0.5, 5: 0.5}), state, samples) == 5, \
        'a 50/50 is settled by the worlds, among the tied ranks only -- never the untied 9'
    assert rollout.preferred(_Rung({1: 0.6, 5: 0.4}), state, samples) == 1, \
        'a real preference stands whatever the worlds say'


def test_a_lay_priced_twice_is_one_answer(paged):
    seen = _decision(paged, BOARD)
    advisor = advise.Advisor(paged, worlds=40)
    one, two = advisor.lay(seen, seen.legal()[0]), advisor.lay(seen, seen.legal()[0])
    assert one.costs == two.costs


def test_at_a_covered_board_a_lay_is_in_win_probability_and_says_it_was_sampled(paged):
    seen = _decision(paged, BOARD)
    got = advise.Advisor(paged, worlds=40).review(seen, seen.legal()[0])
    assert got.kind == 'lay' and got.unit == WIN and got.doubt is Doubt.SAMPLED
    assert {one.action for one in got.costs} == set(seen.legal())
    assert all(one.priced for one in got.costs)
    assert got.best == got.reference and got.reference in {int(c) for c in seen.legal()}
    mine = next(one for one in got.costs if one.action == got.best)
    assert mine.win == 0.0 and mine.error == 0.0, 'the reference costs nothing, exactly'



def test_outside_the_band_a_lay_is_in_points_with_its_own_error(paged):
    seen = _decision(paged, (20, 31))
    got = advise.Advisor(paged, worlds=40).review(seen, seen.legal()[-1])
    assert got.unit == POINTS and got.doubt is Doubt.FALLBACK
    assert all(not one.priced for one in got.costs)


def test_the_sampled_cost_agrees_with_a_long_run_inside_its_own_error(paged):
    """
    version_5's acceptance in spirit: the short estimate is checked against the quantity it
    stands for, in standard errors rather than to a tolerance -- an honest error bar is the claim.
    """
    seen = _decision(paged, (20, 31), seed=3)
    short = rollout.costs(rollout.values(seen, paged.blind, 120, seed=1))[1]
    long = rollout.costs(rollout.values(seen, paged.blind, 2400, seed=2))[1]
    for card in short:
        gap = abs(short[card][0] - long[card][0])
        assert gap <= 4.0 * np.hypot(short[card][1], long[card][1]) + 1e-9, (card, short, long)


def test_every_world_is_consistent_with_what_the_opponent_has_shown(paged):
    seen = _decision(paged, BOARD, lays=2)
    drawn = rollout.Worlds(seen, paged.blind)
    rng = np.random.default_rng(0)
    known = set(seen.kept) | set(seen.thrown) | set(seen.gone) | {seen.starter}
    for _ in range(50):
        held, thrown = drawn.draw(rng)
        assert len(held) == seen.opponent_cards and len(thrown) == CRAMPED.thrown
        assert not (set(held) | set(thrown)) & known and not set(held) & set(thrown)
        assert all(CRAMPED.value(int(rank_of(card, CRAMPED.suits))) > seen.opponent_floor
                   for card in held)


def test_an_opponent_the_belief_cannot_describe_is_declined_not_drawn_uniformly(paged,
                                                                               monkeypatch):
    seen = _decision(paged, BOARD)
    monkeypatch.setattr(discard, 'keep_belief', lambda *a, **k: np.zeros(10_000))
    with pytest.raises(rollout.Inconsistent):
        rollout.Worlds(seen, paged.blind)
    assert advise.Advisor(paged, worlds=10).review(seen, seen.legal()[0]) is None


def test_a_restricted_rollout_is_the_same_worlds_as_the_full_one(paged):
    seen = _decision(paged, (20, 31))
    legal = [int(card) for card in seen.legal()]
    full = rollout.values(seen, paged.blind, 20, seed=5)
    some = rollout.values(seen, paged.blind, 20, seed=5, cards=legal[:2])
    assert set(some) == set(legal[:2])
    for card in some:
        assert np.array_equal(some[card], full[card])


def test_a_lay_reading_cheaper_than_the_model_is_priced_again_over_fresh_worlds(paged):
    """Every card the first pricing reads cheaper than the reference is rechecked; none else."""
    rechecked = 0
    for seed in range(0, 40):
        seen = _decision(paged, (20, 31), seed=seed)
        first = advise.Advisor(paged, worlds=30, recheck=0)
        again = advise.Advisor(paged, worlds=30, recheck=60)
        for card in (int(one) for one in seen.legal()):
            before, after = first.lay(seen, card), again.lay(seen, card)
            assert before.reference == after.reference
            if card != before.reference and before.given_up() < 0.0:
                rechecked += 1
                got, error, worlds = after.recheck
                assert worlds == 60 and after.cost.points == got and after.cost.error == error
                assert after.gap == (got < -2.0 * error)
            else:
                assert after.recheck is None and after.costs == before.costs
        if rechecked >= 2:
            return
    pytest.skip('no position in range read a card cheaper than the model\'s')


def test_the_opponent_is_weighted_by_the_chance_it_laid_what_it_laid(paged, monkeypatch):
    """
    Each keep's mass is its belief times the chance the opponent, playing the model, led the card
    it led from it -- read here off a fresh opening state, not the replay the estimator uses.
    """
    seen = _decision(paged, BOARD, lays=1)
    assert seen.seat is SEAT_SLOTS[1] and len(seen.gone) == 1, 'the pone has led, the dealer acts'
    led = int(seen.gone[0])
    posterior = rollout.Worlds(seen, paged.blind, opponent=paged)
    monkeypatch.setattr(rollout.Worlds, '_chance', lambda *a, **k: 1.0)
    prior = rollout.Worlds(seen, paged.blind, opponent=paged)
    suits, ratios = CRAMPED.suits, {}
    for ranks, mass in zip(prior.classes, prior.mass):
        held, thrown = prior._stand_in(ranks)
        start = SolverState.at_play(CRAMPED, tuple(held) + (led,), seen.kept, seen.starter,
                                    (tuple(thrown), tuple(seen.thrown)), BOARD)
        mine = start.project(SEAT_SLOTS[0])
        published = paged.lays(mine)
        assert isinstance(published, Mixture), 'the opening lead is inside the window'
        served = paged.serve(published, mine)
        chance = sum(w for card, w in served.items()
                     if rank_of(int(card), suits) == rank_of(led, suits))
        ratios[ranks] = (mass * chance, chance)
    total = sum(one for one, _ in ratios.values())
    got = dict(zip(posterior.classes, posterior.mass))
    for ranks, (one, chance) in ratios.items():
        assert got.get(ranks, 0.0) == pytest.approx(one / total, abs=1e-12), ranks
    chances = {round(chance, 9) for _, chance in ratios.values()}
    assert len(chances) > 1, 'the lead says something about the keep, or this tests nothing'


def test_a_points_price_is_the_whole_hand_whatever_the_board(paged):
    """
    Points are the EV model's unit and it reads no board, so a lay's price in points cannot move
    with the board -- above all near the target, where a hand that ends the game stops counting the
    opponent's show and crib. The user's 5-point "model gap" at 110-106 was exactly that.
    """
    import dataclasses
    seen = _decision(paged, (119, 118))
    late = rollout.values(seen, paged.blind, 60, seed=4)
    nil = rollout.values(dataclasses.replace(seen, scores=(0, 0)), paged.blind, 60, seed=4)
    assert set(late) == set(nil)
    for card in late:
        np.testing.assert_array_equal(late[card], nil[card])


def test_the_posterior_a_review_shows_is_the_one_its_worlds_were_drawn_from(paged):
    """
    `posterior` reads `Worlds`' own classes, so the chance of each rank and the likeliest holdings
    are the belief that priced the review -- not a prior restated beside it.
    """
    seen = _decision(paged, (20, 31), lays=2)
    got = rollout.posterior(seen, paged.blind, opponent=paged, top=5)
    worlds = rollout.Worlds(seen, paged.blind, opponent=paged)
    assert got.holds == seen.opponent_cards and not got.declined
    mass = {}
    for ranks, weight in zip(worlds.classes, worlds.mass):
        mass[tuple(sorted(ranks))] = mass.get(tuple(sorted(ranks)), 0.0) + weight
    for rank in range(CRAMPED.ranks):
        want = sum(w for key, w in mass.items() if rank in key) / sum(mass.values())
        assert got.ranks[rank] == pytest.approx(want)
    chances = [p for _, p in got.likely]
    assert chances == sorted(chances, reverse=True) and len(chances) <= 5
    assert got.likely[0][1] == pytest.approx(max(mass.values()) / sum(mass.values()))


def test_a_review_s_posterior_is_for_lays_only_and_reads_as_ranks(paged):
    from version_6.src.gui.phrasing import show_posterior
    advisor = advise.Advisor(paged, worlds=20)
    seen = _decision(paged, (20, 31), lays=2)
    lay = advisor.review(seen, seen.legal()[0])
    words = show_posterior(advisor.posterior(lay), CRAMPED)
    assert 'at least one:' in words and 'likeliest:' in words
    deck.seed(2)
    cards, _ = deck.deal(CRAMPED)
    before = SolverState.at_discard(CRAMPED, cards.pone, cards.dealer, (20, 31)).project(
        SEAT_SLOTS[0])
    assert advisor.posterior(advisor.discard(before, paged.choose(before))) is None, \
        'at a discard the opponent\'s six are unseen, and there is no play to read'
