"""
The belief layer (M10, DESIGN.md §4.2).

Two things are being pinned. **A belief is a distribution with an identity**, and the identity has
to stand for the contents -- two beliefs sharing a name must be interchangeable, or a policy will
serve one's answer to the other's question. And **swapping the source touches no kernel**, which is
M10's acceptance: `deck` and `over_classes` are different distributions and the same `Policy` drives
both.

The floors, the starter and the gone cards live here now rather than in the position key, and the
test for that is in `test_decision.py`, where the key is.
"""
import pytest

from version_6.src.jit import indexing
from version_6.src.model import belief, decision, ply6
from version_6.src.rules import cards
from version_6.src.rules.play import Play
from version_6.src.rules.seats import Seat
from version_6.src.rules.size import STANDARD as S
from version_6.src.state.solver import SolverState


def state_of(pone: str, dealer: str, lays: str, starter='KS'):
    """A mid-play state, played forward so `gone` is real -- see `test_decision.state_of`."""
    keeps = (cards.hand(pone, S), cards.hand(dealer, S))
    play = Play(list(keeps[0]), list(keeps[1]), S)
    for card in cards.hand(lays, S):
        play.settle()
        play.lay(card)
    play.settle()
    return SolverState.of(play, keeps, ((), ()), cards.parse(starter, S)).project(play.turn)


PLY6 = ('AS 2S 5C 6C', 'AH 2H 3H 9D', 'AS AH 2S 2H 5C')


def test_a_belief_is_weights_and_a_name():
    got = belief.Belief({(0, 1): 2.0, (2, 3): 1.0}, 'whatever')
    assert len(got) == 2 and got and got.name == 'whatever'
    assert not belief.Belief({}, 'nothing')


def test_the_deck_prior_is_named_by_the_pool_it_drew_from():
    """
    The pool is exactly what it depends on: the starter, the laid cards and the floor all enter by
    removing cards from it, so two states with one pool have one prior however they were reached.
    """
    state = state_of(*PLY6)
    got = belief.deck(state, state.opponent_cards)
    kind, pool, holds = got.name
    assert kind == 'deck' and holds == state.opponent_cards
    assert set(pool) == set(state.unseen()), 'nothing forbidden here, so the pool is the unseen'
    assert len(got) == len(pool)


def test_the_deck_prior_drops_what_a_floor_proved():
    """§4.4a's floors narrow the belief, which is where they earn their place."""
    play = Play(cards.hand('KC QC AC 2C', S), cards.hand('KD QD 5D 6D', S), S)
    for name in ('KC', 'KD', 'QC'):
        play.settle()
        play.lay(cards.parse(name, S))
    play.settle()
    state = SolverState.of(play, (cards.hand('KC QC AC 2C', S), cards.hand('KD QD 5D 6D', S)),
                           ((), ()), cards.parse('3S', S)).project(Seat.PONE)
    assert state.opponent_floor == 1, 'the dealer declined with the room at one'
    pool = belief.deck(state, state.opponent_cards).name[1]
    assert pool and not [card for card in pool if card // S.suits == 0], 'no ace survives'


def test_a_class_belief_is_uniform_over_what_the_floor_leaves():
    """The default weights, and the count that says the ladder's classes are what is enumerated."""
    state = state_of(*PLY6)
    got = belief.over_classes(state, state.opponent_cards)
    assert len(got) == indexing.count(S, indexing.PEGGING, state.opponent_cards)
    assert set(got.weights.values()) == {1.0}


def test_a_class_belief_never_offers_a_card_the_mover_holds():
    """The same card in both hands is a position that cannot occur, and the kernel would score it."""
    state = state_of(*PLY6)
    mine = set(state.held)
    for holding in belief.over_classes(state, state.opponent_cards).weights:
        assert not mine & set(holding)
        assert len(set(holding)) == len(holding), 'and no card twice within the holding'


def test_a_class_belief_keeps_the_empty_holding():
    """
    An opponent with no cards left is a real class, and `()` is falsy.

    Found by a crash rather than by review: the representative builder returned `()` both for the
    empty holding and for failure, so the only class of a spent opponent was dropped and the
    belief came back empty.
    """
    state = state_of('AS 2S 5C 6C', 'AH 2H 3H 9D', 'AS AH 2S 2H 5C 3H 6C')
    assert state.opponent_cards == 0
    got = belief.over_classes(state, 0)
    assert len(got) == 1 and () in got.weights


def test_the_class_belief_is_named_coarsely_enough_to_share_between_deals():
    """
    **What the separation buys.** Two deals reaching the same public state with the same holding
    class must agree on the name, or nothing is shared and the key may as well carry the cards.
    """
    a = state_of('AS 2S 5C 6C', 'AH 2H 3H 9D', 'AS AH 2S 2H 5C', starter='KS')
    b = state_of('AS 2S 5C 6C', 'AH 2H 3H 9D', 'AS AH 2S 2H 5C', starter='KH')
    assert a.starter != b.starter, 'different deals'
    assert belief.deck(a, 1).name != belief.deck(b, 1).name, 'the pool differs, so the prior does'
    assert belief.over_classes(a, 1).name == belief.over_classes(b, 1).name


@pytest.mark.parametrize('source', (lambda st: belief.deck(st, st.opponent_cards),
                                    lambda st: belief.over_classes(st, st.opponent_cards)))
def test_the_source_is_swapped_without_touching_a_kernel(source):
    """M10's acceptance. One `Policy`, one evaluator, two distributions, both producing a lay."""
    state = state_of(*PLY6)
    policy = decision.Policy(ply6.below, source)
    card, value = policy.best(state)
    assert card in state.held
    assert isinstance(value, float)
