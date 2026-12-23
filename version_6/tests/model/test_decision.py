"""
The shared decision machine, and the belief fold (M9, DESIGN.md §4.1).

The claim that carries the fold is that it **changes no number**: averaging over one representative
per rank class, weighted by the class, gives exactly what averaging over every holding gives. It is
not a sampling approximation and not a tolerance, so the tests compare for equality against an
explicit unfolded average rather than against a recorded figure.

The fold also has to survive the recursion -- the rollout under a ply-5 lay builds beliefs of its
own from `unseen()`, which is suit-sensitive -- so the ply-5 case is checked as well as the ply-6
one, over the full 990-holding belief.
"""
import itertools

import pytest

from version_6.src.model import belief, decision, ply5, ply6
from version_6.src.rules import cards
from version_6.src.rules.play import Play
from version_6.src.rules.seats import Seat
from version_6.src.rules.size import MINI, STANDARD as S
from version_6.src.state.solver import SolverState


def state_of(pone: str, dealer: str, lays: str, starter='KS', board=(0, 0)):
    """
    A mid-play state, reached by laying `lays` in order from two named keeps.

    **Played forward rather than resumed.** `Play.resume` sets the public state but records no
    history, so `gone` comes back empty and a belief built from `unseen()` is over cards the seat
    has watched being played. That is a wrong test rather than a wrong model, and it is why this
    deals and lays instead.
    """
    keeps = (cards.hand(pone, S), cards.hand(dealer, S))
    play = Play(list(keeps[0]), list(keeps[1]), S)
    for card in cards.hand(lays, S):
        play.settle()
        play.lay(card)
    play.settle()
    return SolverState.of(play, keeps, ((), ()),
                          cards.parse(starter, S), board).project(play.turn)


def unfolded(state, below, prior) -> dict:
    """`action_values` with the fold taken out: every holding of the belief evaluated on its own."""
    mass = sum(prior.weights.values())
    return {card: sum(weight * below(state, card, theirs)
                      for theirs, weight in prior.weights.items()) / mass
            for card in ply6.by_rank(state.legal(), state.size)}


def prior_of(weights) -> belief.Belief:
    """A belief with a throwaway name, for the cases that are about the weights alone."""
    return belief.Belief(weights, ('test', tuple(sorted(weights))))


def test_the_rank_multiset_is_what_the_play_reads_of_a_holding():
    """One statement of it, in `rules/cards.py`, so nothing restates `rank_of` beside it."""
    assert cards.ranks_in(cards.hand('5C 5D 6H', S), S) == (4, 4, 5)
    assert cards.ranks_in((), S) == ()
    assert cards.ranks_in(cards.hand('KS AC', S), S) == (0, 12), 'sorted by rank, not by card'


def test_the_fold_keeps_the_mass_and_one_representative_of_each_class():
    """A representative must be a holding the belief actually offered, not a synthesized one."""
    weights = {holding: 1.0 for holding in itertools.combinations(range(12), 2)}
    got = prior_of(weights).folded(S)
    assert sum(got.values()) == pytest.approx(sum(weights.values()))
    assert set(got) <= set(weights)
    classes = {cards.ranks_in(holding, S) for holding in weights}
    assert len(got) == len(classes)
    assert {cards.ranks_in(holding, S) for holding in got} == classes


def test_the_fold_sums_the_weights_of_a_class_rather_than_picking_one():
    """
    **What makes it exact for a belief that is not uniform**, which §4.2's whole point is to allow.

    Three holdings of one rank class carrying different weight must come out as their total, not as
    any one of them.
    """
    pair = cards.hand('5C 6C', S), cards.hand('5D 6D', S), cards.hand('5H 6H', S)
    got = prior_of({pair[0]: 0.5, pair[1]: 0.25, pair[2]: 0.125}).folded(S)
    assert len(got) == 1
    assert next(iter(got.values())) == pytest.approx(0.875)


def test_folding_twice_is_folding_once():
    """It is a projection, so a caller that folds before handing a belief over loses nothing."""
    weights = {holding: 1.0 for holding in itertools.combinations(range(16), 2)}
    once = prior_of(weights).folded(S)
    assert prior_of(once).folded(S) == once


def test_the_fold_changes_no_action_value_at_ply_six():
    """Checked against the unfolded average over every holding, for equality."""
    state = state_of('AS 2S 5C 6C', 'AH 2H 3H 9D', 'AS AH 2S 2H 5C')
    assert (state.seat, len(state.held), state.opponent_cards) == (Seat.DEALER, 2, 1)
    prior = belief.deck(state, state.opponent_cards)
    assert (len(prior), len(prior.folded(S))) == (44, 13), 'and the fold bites'
    got = decision.action_values(state, ply6.below, prior)
    want = unfolded(state, ply6.below, prior)
    assert got.keys() == want.keys()
    for card in want:
        assert got[card] == pytest.approx(want[card], abs=1e-12)


def test_the_fold_changes_no_action_value_at_ply_five():
    """
    **The case the fold could have broken.** A ply-5 branch rolls out under a policy that builds
    beliefs of its own from `unseen()`, and `unseen()` names cards rather than ranks.

    It survives because permuting an opponent's suits leaves the unseen pool's *rank* multiset
    alone, so every belief below carries the same weights. Over all 990 holdings, for equality.
    """
    state = state_of('AS 2S 5C 6C', 'AH 2H 9D TD', 'AS AH 2S 2H')
    assert len(state.held) + state.opponent_cards == 4, 'this is a ply-5 position'
    prior = belief.deck(state, state.opponent_cards)
    assert (len(prior), len(prior.folded(S))) == (990, 91)

    policy = decision.Policy(ply6.below, lambda st: belief.deck(st, st.opponent_cards))
    below = ply5.below_for(policy)
    got = decision.action_values(state, below, prior)
    want = unfolded(state, below, prior)
    for card in want:
        assert got[card] == pytest.approx(want[card], abs=1e-12)


def test_the_kernel_is_what_below_calls_and_it_agrees_with_the_python_walk():
    """
    §6.5 is about rules, and both walks call the same ones. This pins that they stay in step at the
    one call site that matters, since `below` is now the only caller of either in anger.
    """
    state = state_of('AS 2S 5C 6C', 'AH 2H 3H 9D', 'AS AH 2S 2H 5C')
    checked = 0
    for theirs in belief.deck(state, state.opponent_cards).weights:
        for card in ply6.by_rank(state.legal(), S):
            #: the seat swap `below` makes -- `Play` takes `(pone, dealer)` and the mover here is
            #: the dealer, so handing it `(mine, yours)` would deal each seat the other's cards
            mine, yours = ((state.held, theirs) if state.seat is Seat.PONE
                           else (theirs, state.held))
            play = Play.resume(mine, yours, S, laid=state.laid, turn=state.seat,
                               floors=state.floors)
            want = ply6._pegs(play.lay(card)) + ply6.exact_value(play)
            assert ply6.below(state, card, theirs) == want
            checked += 1
    assert checked == 88, 'every holding of the belief, both actions'


def test_the_position_key_holds_what_the_rules_read_and_nothing_else():
    """
    **The separation, stated as a test.** Two states differing only in what narrows the opponent's
    holdings are the same position; the belief is where that difference belongs.

    The starter and the gone cards are varied by dealing a different hand to the same public
    position, and the floor by asserting it is absent from the key outright.
    """
    a = state_of('AS 2S 5C 6C', 'AH 2H 3H 9D', 'AS AH 2S 2H 5C', starter='KS')
    b = state_of('AS 2S 5C 6C', 'AH 2H 3H 9D', 'AS AH 2S 2H 5C', starter='KH')
    assert a.starter != b.starter and a.gone == b.gone
    assert decision.position_of(a) == decision.position_of(b), 'the starter is belief, not position'

    assert len(decision.position_of(a)) == 6, \
        'seat, held ranks, series, count, cards to come, board'


def test_the_position_key_reads_the_board_because_the_objective_does():
    """
    **§4.3a, in the one place the readable path used to get away without it.**

    A prefix shifts every action's value by the same amount under an affine objective, so it
    cancels in the comparison and one cached answer served every board. Under an objective that
    bends -- or that reads a crossing, where the same position two points from the target is a
    different decision -- it does not cancel, and a key leaving it out returns an answer computed
    at some other score.

    So two states alike but for the board are **different** positions. Pinned here rather than
    left to the evaluator, because the failure it prevents is a cache hit: no exception, no wrong
    shape, just a number from the wrong game.
    """
    at_zero = state_of('AS 2S 5C 6C', 'AH 2H 3H 9D', 'AS AH 2S 2H 5C')
    near = state_of('AS 2S 5C 6C', 'AH 2H 3H 9D', 'AS AH 2S 2H 5C', board=(118, 4))
    assert tuple(at_zero.scores) != tuple(near.scores)
    assert decision.position_of(at_zero) != decision.position_of(near)
    assert decision.position_of(at_zero)[:5] == decision.position_of(near)[:5], \
        'and they differ in nothing else'


def test_the_position_key_reads_ranks_rather_than_cards():
    """The play reads no suit, so keying on suits splits one answer twenty-four ways."""
    a = state_of('AS 2S 5C 6C', 'AH 2H 3H 9D', 'AS AH 2S 2H 5C')
    b = state_of('AS 2S 5C 6C', 'AH 2H 3S 9S', 'AS AH 2S 2H 5C')
    assert a.seat is Seat.DEALER and a.held != b.held, 'the mover holds different cards'
    assert cards.ranks_in(a.held, S) == cards.ranks_in(b.held, S), 'same ranks'
    assert decision.position_of(a) == decision.position_of(b)


def test_the_position_key_still_separates_what_the_rules_do_read():
    """A key that merged these would serve one position's answer to another's question."""
    base = state_of('AS 2S 5C 6C', 'AH 2H 3H 9D', 'AS AH 2S 2H 5C')
    other = state_of('AS 3S 5C 6C', 'AH 2H 3H 9D', 'AS AH 3S 2H 5C')
    assert decision.position_of(base) != decision.position_of(other), 'a different series'
    assert decision.position_of(base)[3] != decision.position_of(other)[3], 'and a different count'


def test_a_cached_policy_answers_what_an_uncached_one_answers():
    """
    The invariant the key exists to satisfy. If it dropped a field the decision depends on, the
    cache would return another position's answer and only this would notice.
    """
    state = state_of('AS 2S 5C 6C', 'AH 2H 3H 9D', 'AS AH 2S 2H 5C')
    for source in (lambda st: belief.deck(st, st.opponent_cards),
                   lambda st: belief.over_classes(st, st.opponent_cards)):
        policy = decision.Policy(ply6.below, source)
        for _ in range(3):
            got = policy.best(state)
            want = decision.best_action(state, ply6.below, source(state))
            assert got[0] == want[0] and got[1] == pytest.approx(want[1])
        assert policy.hits, 'and it really was cached'


def test_the_policy_publishes_its_prices_and_the_choice_is_a_reading_of_them():
    """
    §4.6's rule one stage down from `discard.split_values`, and for the same reason.

    A served bot asked what the alternatives were worth must not have to price them a second way,
    because a second way is a second answer. So `priced` is the cache and `best` is `max` or `min`
    over it -- one entry, one set of numbers, and no arrangement in which what a position was
    worth and what was played there can disagree.
    """
    state = state_of('AS 2S 5C 6C', 'AH 2H 3H 9D', 'AS AH 2S 2H 5C')
    policy = decision.Policy(ply6.below, lambda st: belief.over_classes(st, st.opponent_cards))
    got = policy.priced(state)
    assert set(got) <= set(state.legal()) and got
    want = decision.action_values(state, ply6.below,
                                  belief.over_classes(state, state.opponent_cards))
    assert sorted(got.values()) == pytest.approx(sorted(want.values()))

    card, value = policy.best(state)
    assert policy.hits == 1, 'the choice read the entry the prices built'
    #: one orientation whatever the objective, so the end of the prices a seat wants is the only
    #: thing `best` adds to them (§4.2)
    pick = (max if state.seat is Seat.PONE else min)
    assert (card, value) == pick(got.items(), key=lambda one: one[1])
    assert value == min(got.values()), f'{state.seat.name} takes less of the pone differential'


def test_the_policy_returns_a_card_this_holding_actually_contains():
    """
    **Why the cache stores a rank.** The key is on ranks, so an entry built from one holding is
    read by another with the same ranks and different suits; handing back the stored card would
    hand back a card the reader does not hold, and `lay` would refuse it.
    """
    a = state_of('AS 2S 5C 6C', 'AH 2H 3H 9D', 'AS AH 2S 2H 5C')
    b = state_of('AS 2S 5C 6C', 'AH 2H 3S 9S', 'AS AH 2S 2H 5C')
    assert decision.position_of(a) == decision.position_of(b) and set(a.held) != set(b.held)
    policy = decision.Policy(ply6.below, lambda st: belief.over_classes(st, st.opponent_cards))
    first, _ = policy.best(a)
    second, _ = policy.best(b)
    assert policy.hits == 1, 'the second read the first entry'
    assert first in a.held and second in b.held
    assert cards.ranks_in((first,), S) == cards.ranks_in((second,), S), 'one decision, two cards'
