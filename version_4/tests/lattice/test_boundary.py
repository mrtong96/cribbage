"""
The sound outer bound on the histogram boundary (DESIGN.md §8.2).

The bound is **sound in one direction**: `certainly_outside` returning `True` is a guarantee that
the histogram abstraction holds there, and `False` means *unknown* rather than *inside*. So the
tests are asymmetric too — they check that nothing is wrongly declared safe, and they measure how
much the bound settles rather than asserting it settles a lot.
"""
from version_4.src.lattice.boundary import (
    Ceiling, ceiling, certainly_outside, opponent_ceiling, outside_states, own_ceiling, report,
)
from version_4.src.lattice.state import LIVE_STATES, LatticeState, all_states
from version_4.src.rules.hand import TARGET
from version_4.src.rules.limits import max_peg
from version_4.src.rules.showlimits import all_keys, show_max
from version_4.src.rules.seats import Seat


# --- the ceiling -----------------------------------------------------------------------------

def test_the_dealer_ceiling_exceeds_the_pone_ceiling():
    """
    The dealer takes the crib and his heels, and pegs more because they lay second (§3.2).

    Keeping the seats apart is what stops the dealer's ceiling being applied to the pone and
    widening the unknown region for no reason.
    """
    limits = ceiling()
    assert limits.dealer > limits.pone
    assert limits.of(Seat.DEALER) == limits.dealer
    assert limits.of(Seat.PONE) == limits.pone


def test_the_ceiling_is_the_maximum_of_the_sum():
    """
    Not the sum of the maxima. The keep that pegs best is not the keep that shows best, so adding
    the two independent maxima describes a holding nobody can be dealt.
    """
    limits, pegging = ceiling(), max_peg()
    for seat in Seat:
        assert limits.of(seat) == max(
            own_ceiling(keep, suited, seat) for keep, suited in all_keys())
        assert limits.of(seat) < pegging[seat] + show_max(seat)


def test_a_keep_ceiling_is_tighter_than_the_global_one():
    """
    §8.2's bound is a claim about a player holding particular cards.

    Four kings can peg very little and show almost nothing, so using the worst case over all
    holdings throws away most of what is knowable.
    """
    for seat in Seat:
        assert own_ceiling((12, 12, 12, 12), False, seat) < ceiling().of(seat)


def test_a_suited_keep_beats_the_same_ranks_unsuited():
    """
    The flush flag is not decoration: it is worth four points and only distinct ranks can carry
    it, which is why the key is `(ranks, suited)` rather than ranks alone.
    """
    ranks = (0, 2, 4, 6)
    for seat in Seat:
        assert own_ceiling(ranks, True, seat) == own_ceiling(ranks, False, seat) + 4


def test_my_cards_cap_what_the_opponent_can_score():
    """
    The other half of §8.2's condition: the boundary asks whether *both* players can cross.

    Holding all four fives denies them to the opponent, so their ceiling falls below the
    unconditional one.
    """
    for seat in Seat:
        assert opponent_ceiling((4, 4, 4, 4), seat) <= ceiling().of(seat)
    # holding every five denies the opponent the 29-hand, so at least one seat strictly tightens
    assert any(opponent_ceiling((4, 4, 4, 4), seat) < ceiling().of(seat) for seat in Seat)


def test_a_keep_can_settle_a_state_the_global_bound_cannot():
    """Conditioning on cards is only worth doing if it decides states the global bound leaves open."""
    state = LatticeState(44, 72, Seat.DEALER)
    assert not certainly_outside(state)
    assert certainly_outside(state, keep=(12, 12, 12, 12))


# --- soundness -------------------------------------------------------------------------------

def test_a_state_declared_outside_really_cannot_have_both_players_cross():
    """
    The guarantee the whole bound rests on.

    `certainly_outside` may only return `True` when at least one player provably cannot reach the
    target this hand — because then the "both cross" outcome §8.2 worries about has zero mass,
    whatever the kernel turns out to say.
    """
    limits = ceiling()
    for state in all_states():
        if certainly_outside(state, limits):
            hero_capped = state.hero + limits.of(state.seat) < TARGET
            villain_capped = state.villain + limits.of(state.seat.other) < TARGET
            assert hero_capped or villain_capped


def test_the_start_of_a_game_is_certainly_outside():
    for seat in Seat:
        assert certainly_outside(LatticeState(0, 0, seat))


def test_a_contested_endgame_is_not_declared_safe():
    """Both players a point from home is the region the bound must never wave through."""
    for seat in Seat:
        assert not certainly_outside(LatticeState(120, 120, seat))


def test_being_far_ahead_is_still_safe_if_the_opponent_is_far_back():
    """One player unable to cross is enough — the boundary is about *both* crossing (§8.2)."""
    limits = ceiling()
    behind = TARGET - limits.pone - 1
    assert certainly_outside(LatticeState(120, behind, Seat.DEALER))


def test_the_bound_is_monotone_in_each_score():
    """
    Walking either score upwards can only ever move a state from safe to unknown, never back.

    A non-monotone bound would mean the ceiling depends on the score, which it does not.
    """
    limits = ceiling()
    for seat in Seat:
        flips = 0
        previous = True
        for hero in range(TARGET):
            now = certainly_outside(LatticeState(hero, 120, seat), limits)
            flips += (now != previous)
            previous = now
        assert flips <= 1


# --- what it buys ------------------------------------------------------------------------------

def test_the_report_counts_every_state_once():
    result = report()
    assert result.total == LIVE_STATES
    assert result.outside + result.unknown == LIVE_STATES
    assert 0 <= result.fraction_outside <= 1


def test_the_bound_settles_a_meaningful_share_of_the_lattice():
    """
    M2's deliverable as a regression guard rather than a target.

    The exact share follows from the exhaustive pegging maxima; what this pins is that the bound
    is neither vacuous nor accidentally total. If it moves, something upstream changed — most
    likely `rules/limits.py`, which is the number the bound is made of.
    """
    result = report()
    assert 0.2 < result.fraction_outside < 0.9
    assert sum(1 for _ in outside_states()) == result.outside


def test_a_looser_ceiling_settles_less():
    """
    The relationship that makes the exhaustive search worth its ninety seconds.

    Substituting the provable-by-argument pegging bound of 60 widens both ceilings and shrinks the
    safe region — which is the whole reason `rules/limits.py` exists rather than a paragraph of
    reasoning.
    """
    tight = report()
    loose = report(Ceiling(pone=60 + 29, dealer=60 + 60))
    assert loose.outside < tight.outside
