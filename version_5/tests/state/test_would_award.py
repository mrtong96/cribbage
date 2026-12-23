"""
`would_award` against `lay`, over random play.

**This is the test the pegging chain is gated on.** §6.5 allows one implementation of each rule,
and a policy that prices a lay it has not made is the second caller of the scoring rule -- so the
only thing standing between that and version_4's recurring bug is a check that the two agree.
A disagreement here does not raise and does not corrupt a game: it produces a rung that plays for
points it will not receive, which rates somewhere plausible and means nothing.
"""
import numpy as np
import pytest

from version_5.src.rules import play as rules
from version_5.src.rules.seats import Seat
from version_5.src.rules.size import MINI, STANDARD
from version_5.src.state.player import PlayerState

#: the closing awards a policy may not see: a go reads the opponent's holding (§6.1), and the last
#: card is a go by another name
UNSEEABLE = ('go', 'last card')


def viewed(state: rules.Play, seat: Seat) -> PlayerState:
    """One seat's view of a live play, carrying only what §6.1 permits."""
    size = state.size
    mine = [int(c) for c in state.hands[rules.slot_of(seat)] if c != -1]
    theirs = [int(c) for c in state.hands[rules.slot_of(seat.other)] if c != -1]
    laid = tuple(int(state.series[i]) for i in range(int(state.state[rules.kernel.SERIES_N])))
    return PlayerState(seat=seat, held=tuple(sorted(mine)), thrown=(), starter=None,
                       laid=laid, gone=(), total=state.total,
                       opponent_cards=len(theirs), scores=(0, 0), size=size)


def walked(size, seed, seats=2):
    """A random play, yielding every decision with the seat's view of it."""
    rng = np.random.default_rng(seed)
    deal = rng.permutation(size.deck)[:seats * size.kept]
    state = rules.Play(sorted(int(c) for c in deal[:size.kept]),
                       sorted(int(c) for c in deal[size.kept:]), size)
    for _ in range(4 * size.kept):
        seat = state.turn
        legal = state.legal(seat)
        if not legal:
            break
        yield state, seat, viewed(state, seat)
        state.lay(int(rng.choice(legal)))


@pytest.mark.parametrize('size', [MINI, STANDARD])
def test_a_priced_lay_matches_the_lay_that_was_made(size):
    """
    The whole invariant, over every decision of a hundred random hands.

    `would_award` is compared against what `lay` actually paid, minus the closing awards a policy
    is not entitled to see -- so what is asserted is that the two agree everywhere `would_award`
    claims to speak.
    """
    checked = 0
    for seed in range(100):
        for state, seat, view in walked(size, seed):
            for card in view.legal:
                points, reason = view.would_award(card)
                branch = rules.Play([int(c) for c in state.hands[0] if c != -1],
                                    [int(c) for c in state.hands[1] if c != -1], size)
                branch.state[:] = state.state
                branch.series[:] = state.series
                got = branch.lay(card)
                paid = sum(one.points for one in got if one.reason not in UNSEEABLE)
                assert points == paid, (
                    f'{card} onto {view.total}: priced {points} ({reason or "nothing"}), '
                    f'paid {paid} from {[(o.reason, o.points) for o in got]}')
                checked += 1
    assert checked > 500, f'only {checked} decisions exercised, which is not a sweep'


@pytest.mark.parametrize('size', [MINI, STANDARD])
def test_every_award_a_policy_may_see_is_attributed_to_the_seat_that_laid_it(size):
    """A lay scores for the seat making it; a priced lay that credited the other would invert."""
    for seed in range(20):
        for state, seat, view in walked(size, seed):
            for card in view.legal:
                points, _ = view.would_award(card)
                if points == 0:
                    continue
                branch = rules.Play([int(c) for c in state.hands[0] if c != -1],
                                    [int(c) for c in state.hands[1] if c != -1], size)
                branch.state[:] = state.state
                branch.series[:] = state.series
                for one in branch.lay(card):
                    if one.reason not in UNSEEABLE:
                        assert one.seat is seat, f'{one.reason} went to the wrong seat'


def test_the_go_is_not_priced_because_it_reads_the_opponents_hand():
    """
    §6.1 in one assertion. A policy may know how many cards the opponent holds, not which, so
    whether a go closes the series is not a question it can ask -- and a `would_award` that
    answered it would be reading through the one field that is a count on purpose.
    """
    view = PlayerState(seat=Seat.PONE, held=(0, 4), thrown=(), starter=None, laid=(12,),
                       gone=(), total=4, opponent_cards=1, scores=(0, 0), size=STANDARD)
    points, reason = view.would_award(0)
    assert reason != 'go' and points == 0, 'a go is not a policy\'s to see'


def test_the_limit_is_priced_because_it_is_public_and_certain():
    """The other half of the closing rule: thirty-one pays two, and no hand has to be read."""
    view = PlayerState(seat=Seat.PONE, held=(0,), thrown=(), starter=None, laid=(9, 9, 9),
                       gone=(), total=30, opponent_cards=2, scores=(0, 0), size=STANDARD)
    assert view.would_award(0) == (2, 'limit')


def test_a_lay_that_cannot_be_made_is_refused_rather_than_priced():
    """A candidate past the limit is not a lay, and pricing one would invent a legal move."""
    view = PlayerState(seat=Seat.PONE, held=(48,), thrown=(), starter=None, laid=(9, 9, 9),
                       gone=(), total=30, opponent_cards=2, scores=(0, 0), size=STANDARD)
    with pytest.raises(ValueError, match='count of 30'):
        view.would_award(48)
