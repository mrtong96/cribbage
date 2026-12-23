"""
The ply-6 model (M7, DESIGN.md §4.1, §7.1).

**Checked against the oracle exhaustively at the reduced sizes**, which is M7's acceptance. §4.5
rule 3 forbids the oracle from importing the model and therefore requires it to restate what it
checks, so `play_value_by_enumeration` builds the game tree explicitly where `exact_value` recurses.

The other thing worth pinning is the model's *scope*: it reaches back exactly three cards and no
further, because past three the opponent has choices of its own and a full-information minimax then
answers a different game.
"""
import itertools

import numpy as np
import pytest

from version_6.src.model import belief, boundary, decision, ply6
from version_6.src.oracle import exact
from version_6.src.rules import cards
from version_6.src.rules.play import Play
from version_6.src.rules.seats import Seat
from version_6.src.rules.size import MINI, STANDARD as S, TINY
from version_6.src.state.solver import SolverState


def seen_by(mine, theirs, laid=(), seat=Seat.PONE):
    play = Play.resume(cards.hand(mine, S), cards.hand(theirs, S), S, laid=laid, turn=seat)
    return SolverState.of(play, (cards.hand(mine, S), cards.hand(theirs, S)), ((), ()),
                          cards.parse('KS', S)).project(seat)


@pytest.mark.parametrize('size', [TINY, MINI])
def test_the_model_agrees_with_the_oracle_over_every_holding(size):
    """Two independent statements of the same minimax, over every pair of holdings."""
    checked = 0
    for pone in itertools.combinations(range(size.deck), 2):
        rest = [card for card in range(size.deck) if card not in pone]
        for dealer in itertools.combinations(rest, 2):
            got = ply6.exact_value(Play(list(pone), list(dealer), size))
            want = exact.play_value_by_enumeration(size, list(pone), list(dealer))
            assert got == want, f'{pone} against {dealer}'
            checked += 1
    assert checked > 25_000, 'and it is exhaustive rather than a sample'


def curved(width: int = 128) -> np.ndarray:
    """
    An objective that is **not a function of the differential**, as a table.

    A `tanh(pone - dealer)` would be read correctly by a walk that maximises points and converts
    at the end, so it checks nothing the affine case did not. The second term reads the total, so
    two boards paying the same difference are worth different amounts -- which is the property a
    non-affine objective has and §4.3a is about.
    """
    pone = np.arange(width)[:, None]
    dealer = np.arange(width)[None, :]
    return (np.tanh((pone - dealer) / 3.0) + 0.4 * np.tanh((pone + dealer - 7) / 5.0)) / 1.4


@pytest.mark.parametrize('size', [TINY, MINI])
@pytest.mark.parametrize('needs', [None, (5, 5), (4, 9)])
def test_the_model_agrees_with_the_oracle_under_an_objective_that_bends(size, needs):
    """
    **The check the curved path did not have**, and the reason the oracle carries a pair (§4.3l).

    `play_value_by_enumeration` answered in points, so the oracle could state the expected-points
    reading of the game and nothing else -- which left every curved walk in the project checked
    against components of the project. version_5 §16.3's lesson is that a criterion comparing two
    of your own components can be passed by a shared mistake; one comparing a component to nothing
    cannot manage even that.

    Three readings, over every pair of holdings: no crossing, a symmetric crossing, and an
    asymmetric one -- `needs` is a pair because a board shifts the two seats by different amounts
    (§4.3b), and a walk that stopped on one number would pass the first two and fail the third.

    The two share the rules and nothing else. The oracle recurses over `Play` objects with its own
    stopping rule written out longhand; the model recurses on utility and reaches `jit/hand.walk`.
    So agreeing on where a line was *cut* is two statements of §5.6 agreeing, not one restated.
    """
    table = curved()
    worth = lambda pone, dealer: float(table[pone, dealer])      # noqa: E731
    checked = cut = 0
    for pone in itertools.combinations(range(size.deck), 2):
        rest = [card for card in range(size.deck) if card not in pone]
        for dealer in itertools.combinations(rest, 2):
            got, value = ply6.exact_pair(Play(list(pone), list(dealer), size), table,
                                         needs=needs)
            want, mark = exact.play_pair_by_enumeration(size, list(pone), list(dealer),
                                                        worth=worth, needs=needs)
            assert got == want, f'{pone} against {dealer}: pair'
            assert value == pytest.approx(mark, abs=1e-12), f'{pone} against {dealer}: value'
            if needs is not None and (got[0] >= needs[0] or got[1] >= needs[1]):
                cut += 1
            checked += 1
    assert checked > 25_000, 'and it is exhaustive rather than a sample'
    if needs is not None:
        assert cut > 0, 'the crossing readings really do end hands inside the play'


def test_a_rank_is_one_action_however_many_of_it_are_held():
    """The play reads no suit, so offering both of a pair weights the move by an accident."""
    assert len(ply6.by_rank(cards.hand('5C 5D 6C', S), S)) == 2


def values(state, prior=None):
    """One decision machine, the ply-6 evaluator. The call site names which model it wants."""
    prior = belief.deck(state, state.opponent_cards) if prior is None else prior
    return decision.action_values(state, ply6.below, prior)


def test_the_hidden_information_case_averages_over_the_belief():
    state = seen_by('5C 6C', '5D', laid=(9, 9))
    got = values(state)
    assert set(got) == set(cards.hand('5C 6C', S))
    best = decision.best_action(state, ply6.below,
                                belief.deck(state, state.opponent_cards))
    assert best[1] == max(got.values()), 'the pone maximises'


def test_the_dealer_minimises_when_it_is_the_dealer_choosing():
    state = seen_by('5C 6C', '5D', laid=(9, 9), seat=Seat.DEALER)
    prior = belief.deck(state, state.opponent_cards)
    assert decision.best_action(state, ply6.below, prior)[1] == min(values(state).values())


def test_the_model_refuses_to_reach_past_three_cards():
    """
    Past ply six the opponent has choices, so the line below a lay is a game and not a forced one.

    `exact_value` would answer it with both hands visible, which is not a worse answer but a
    different game's answer -- so the entry point refuses rather than returning it.
    """
    with pytest.raises(ValueError, match='ply-6 model'):
        values(seen_by('5C 6C', '5D 4D', laid=(9, 9)))


def test_the_floors_narrow_the_belief():
    """
    §4.4a earning its place: a holding the play has *proved* impossible is dropped, not weighted.

    Three tens reach thirty and the dealer, holding only twos, declines -- which proves it holds no
    ace, so every candidate holding containing one leaves the belief entirely.
    """
    play = Play(cards.hand('TC TD 2C AC', S), cards.hand('TH TS 2H 2S', S), S)
    for want in ('TC', 'TH', 'TD'):
        play.settle()
        play.lay(cards.parse(want, S))
    state = SolverState.of(play, (cards.hand('TC TD 2C AC', S), cards.hand('TH TS 2H 2S', S)),
                           ((), ()), cards.parse('KS', S)).project(Seat.PONE)
    assert state.opponent_floor == 1, 'it declined with the room at one'
    prior = belief.deck(state, state.opponent_cards)
    assert prior, 'something survives'
    assert not [card for holding in prior.weights for card in holding
                if card // S.suits == 0], \
        'and no candidate holding contains a card the floor forbids'


def test_an_impossible_belief_is_refused_rather_than_averaged_over_nothing():
    with pytest.raises(ValueError, match='empty'):
        values(seen_by('5C 6C', '5D', laid=(9, 9)),
               prior=belief.Belief({}, ('nothing survives',)))


def test_a_seat_finishes_above_the_target_and_the_table_has_room_for_it():
    """
    **The board a crossing lay leaves behind is past the target, not on it** (§5.6).

    `jit/hand.walk` applies the award that crosses and stops *after* it, because the points were
    earned -- so a seat sitting at `target - 1` takes the whole of whatever it pegs next, and a
    `W` table is indexed by that board rather than by a clamped one. Four of a rank pays twelve on
    one lay at `STANDARD`, which puts the pone on 132 from 120.

    Found by playing whole games rather than hands: every earlier test deals at nil-nil, where no
    board comes within a hundred points of the target and a table eleven wide would have passed.
    """
    fives = [4 * S.suits + suit for suit in range(S.suits)]
    play = Play.resume((fives[3],), (0,), S, laid=(4, 4, 4), turn=Seat.PONE, floors=(0, 0))
    base = (S.target - 1, 118)

    pair, _ = ply6.exact_pair(play, base=base)
    assert base[0] + pair[0] == 132
    assert boundary.board_width(S) > 132

    #: and the table that was there before is the failure itself, so the repro is the assertion
    with pytest.raises(IndexError):
        ply6.exact_pair(play, boundary.affine_utility(S, width=128), base, boundary.needs_at(S))


def test_the_table_is_wide_enough_for_every_deck_the_rules_allow():
    """
    Derived from the tariff rather than written down, because a literal is right until the deck
    changes and silent when it does. The bound is one award row: `walk` checks between rows, so a
    fifteen and a pair-royal cannot compound into one overshoot.
    """
    for size in (S, MINI, TINY):
        pairs = 2 * (size.suits * (size.suits - 1)) // 2
        longest = min(size.ranks, 2 * size.kept)
        assert boundary.board_width(size) > size.target - 1 + max(pairs, longest)
        assert boundary.affine_utility(size).shape == (boundary.board_width(size),) * 2
