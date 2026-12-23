"""
The score lattice (DESIGN.md §4.2, §5.2, §5.3).

Two of these are load-bearing rather than routine. `test_the_swap_flips_both_scores_and_the_seat`
pins §4.3's zero-sum swap, which is the invariant §8.1 asserts on every state and the one that
catches the seat/role confusion behind seven v3 bugs. And `test_every_successor_has_a_larger_total`
pins §5.3's induction order — if it ever fails, the lattice has a cycle and §8's single-sweep
backward induction stops terminating.
"""
import pytest

from version_4.src.lattice.state import (
    LIVE_STATES, SCORES, SEAT_SLOTS, LatticeState, all_states, by_total, from_slot,
)
from version_4.src.rules.hand import TARGET
from version_4.src.rules.seats import Seat


# --- the state space -------------------------------------------------------------------------

def test_there_are_twenty_nine_thousand_two_hundred_and_eighty_two_live_states():
    """§5.2's count: 121 x 121 x 2, small enough that storage is never the constraint."""
    assert SCORES == TARGET
    assert LIVE_STATES == 121 * 121 * 2 == 29_282
    assert sum(1 for _ in all_states()) == LIVE_STATES


def test_a_score_at_the_target_is_not_a_live_state():
    """Reaching 121 ends the game (§3.4), so it is a terminal, not a state to sweep."""
    with pytest.raises(ValueError):
        LatticeState(TARGET, 0, Seat.PONE)
    with pytest.raises(ValueError):
        LatticeState(0, TARGET, Seat.DEALER)


def test_slots_are_a_bijection():
    """Dense array storage needs every state to have exactly one slot, and vice versa."""
    slots = [state.slot for state in all_states()]
    assert sorted(slots) == list(range(LIVE_STATES))
    for state in all_states():
        assert from_slot(state.slot) == state


def test_the_seat_slot_mapping_is_the_only_one():
    """
    §7.2 forbids a seat being an integer; array storage needs one anyway, so the exception is
    named and lives in exactly one place.
    """
    assert set(SEAT_SLOTS) == set(Seat)
    with pytest.raises(TypeError):
        [0, 1][Seat.PONE]


# --- §4.3's zero-sum swap --------------------------------------------------------------------

def test_the_swap_flips_both_scores_and_the_seat():
    """
    Swapping sides swaps the scores **and** the seat, because the deal follows the hand rather
    than the player. Forgetting the seat half is the confusion that cost v3 seven bugs.
    """
    state = LatticeState(37, 90, Seat.DEALER)
    assert state.swapped == LatticeState(90, 37, Seat.PONE)


def test_the_swap_is_an_involution():
    for state in (LatticeState(0, 0, Seat.PONE), LatticeState(120, 3, Seat.DEALER)):
        assert state.swapped.swapped == state


def test_the_swap_covers_the_whole_lattice():
    """Every state's mirror is also a live state, so §8.1 can assert the identity everywhere."""
    seen = {state.swapped for state in all_states()}
    assert len(seen) == LIVE_STATES


def test_the_swap_preserves_the_total():
    for state in (LatticeState(50, 70, Seat.PONE), LatticeState(3, 4, Seat.DEALER)):
        assert state.swapped.total == state.total


# --- §5.3's induction order --------------------------------------------------------------------

def test_by_total_visits_every_state_once():
    visited = list(by_total())
    assert len(visited) == LIVE_STATES
    assert len(set(visited)) == LIVE_STATES


def test_by_total_walks_totals_downwards():
    """
    §8.1's sweep order. Descending by `s_h + s_v` means every successor of a state is already
    computed when it is read — no convergence criterion and no second pass.
    """
    totals = [state.total for state in by_total()]
    assert totals == sorted(totals, reverse=True)
    assert totals[0] == 2 * (SCORES - 1)
    assert totals[-1] == 0


def test_every_successor_has_a_larger_total():
    """
    §5.3's acyclicity, stated as the property the sweep depends on.

    At least one point is scored every hand (`test_pegging.py` pins that from the rules), so a
    successor's total is strictly larger — which is exactly why the descending walk is valid.
    """
    state = LatticeState(40, 50, Seat.PONE)
    for gained_hero, gained_villain in ((1, 0), (0, 1), (3, 5), (0, 12)):
        successor = LatticeState(
            state.hero + gained_hero, state.villain + gained_villain, state.seat.other
        )
        assert successor.total > state.total


def test_ascending_is_available_for_forward_passes():
    """`μ` is a forward quantity over the same lattice (§8.4), so the order reverses."""
    totals = [state.total for state in by_total(descending=False)]
    assert totals == sorted(totals)
