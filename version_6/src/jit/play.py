"""
The play, compiled: the rule a solver walks (DESIGN.md §3.2, §6.5).

**No suit is read here.** A rank is one action however many cards of it a seat holds, and every
award -- fifteen, pair, run, thirty-one, the go and the last card -- is a function of the ranks laid
since the last reset.

**The go is never an action.** The turn moves only to a seat that can lay, so a seat asked to act
always has one and no policy has to know the rule, or can forget to submit it.

**The limit pays two instead of the go's one, never both.** They are the same branch in
`_close_if_over`, so awarding both is not something a caller can get wrong.

**A reset leads with the seat that did not lay last**, unless that seat has run out. Getting it
backwards hands the lead to the wrong seat for the rest of the hand, which changes who is forced to
break up their holding -- a strategic difference no total-points check would catch.

State is three arrays: the two hands, the series laid since the last reset, and a row of scalars
that `STATE_SLOTS` names. Tariffs, reasons and the rules row come from `awards`.
"""
import numpy as np
from numba import njit

from version_6.src.jit import awards
from version_6.src.jit.awards import (EMPTY, GO, LAST_CARD, LIMIT_MADE, MAX_AWARDS, NOBODY, PAIR,
                                      PER_GO, PER_LIMIT, PER_PAIR, POINTS, REASON, RUN,
                                      RUN_MINIMUM, SEAT)
from version_6.src.jit.cards import rank_of, value_of

#: slots of the scalar state row. `FLOOR_PONE` and `FLOOR_DEALER` are version_6's addition: the
#: largest `limit - count` at which that seat declined to play, which proves it holds no card of
#: that value or less **for the rest of the hand**, because cards do not reappear. They survive a
#: reset.
#:
#: **For the solvers that enumerate holdings**, not for the ones that propagate reach. A reach pass
#: masks at the go edge and the zeros carry forward on their own, so it needs no floor; a walk that
#: enumerates what the opponent might hold has nowhere to keep those zeros, and a floor lets it
#: build the smaller set instead of the larger one and discarding.
TOTAL, SERIES_N, TURN, LAST, FLOOR_PONE, FLOOR_DEALER, STATE_SLOTS = range(7)


def opening(pone, dealer, size):
    """A fresh `(hands, series, state)` for two keeps. The pone leads."""
    hands = np.full((2, size.kept), EMPTY, dtype=np.int64)
    hands[0, :len(pone)] = np.asarray(pone, dtype=np.int64)
    hands[1, :len(dealer)] = np.asarray(dealer, dtype=np.int64)
    series = np.zeros(2 * size.kept, dtype=np.int64)
    state = np.zeros(STATE_SLOTS, dtype=np.int64)
    state[TURN] = 0
    state[LAST] = NOBODY
    return hands, series, state


def scratch_of(size) -> np.ndarray:
    """An award block one lay can fill, so a kernel loop allocates nothing."""
    return np.zeros((MAX_AWARDS, 3), dtype=np.int64)


@njit(cache=True, inline='always')
def fits(total, rank, rules):
    """Whether laying `rank` keeps the count within the limit."""
    return total + value_of(rank, rules[awards.COURT]) <= rules[awards.LIMIT]


@njit(cache=True, inline='always')
def held_count(hand):
    """How many cards this hand still holds."""
    n = 0
    for i in range(hand.shape[0]):
        if hand[i] != EMPTY:
            n += 1
    return n


@njit(cache=True, inline='always')
def spent(hands):
    """Whether both hands are empty."""
    return held_count(hands[0]) == 0 and held_count(hands[1]) == 0


@njit(cache=True)
def can_lay(hands, seat, total, rules):
    """Whether `seat` holds any card that fits under the limit."""
    row = hands[seat]
    for i in range(row.shape[0]):
        if row[i] != EMPTY and fits(total, rank_of(row[i], rules[awards.SUITS]), rules):
            return True
    return False


@njit(cache=True)
def held_ranks(hand, suits, out):
    """The distinct ranks this hand holds, ascending. Returns how many."""
    n = 0
    for i in range(hand.shape[0]):
        if hand[i] == EMPTY:
            continue
        rank = rank_of(hand[i], suits)
        seen = False
        for j in range(n):
            if out[j] == rank:
                seen = True
                break
        if not seen:
            out[n] = rank
            n += 1
    for i in range(1, n):
        held = out[i]
        j = i - 1
        while j >= 0 and out[j] > held:
            out[j + 1] = out[j]
            j -= 1
        out[j + 1] = held
    return n


@njit(cache=True)
def playable_ranks(hand, total, rules, out):
    """
    The distinct ranks this hand may lay, ascending. Returns how many.

    **A rank is one action** however many cards of it the seat holds, because the play reads no
    suit: offering both would weight the move by the accident of holding two.
    """
    n = held_ranks(hand, rules[awards.SUITS], out)
    kept = 0
    for i in range(n):
        if fits(total, out[i], rules):
            out[kept] = out[i]
            kept += 1
    return kept


@njit(cache=True)
def slot_of_card(hand, card):
    """
    The slot of `hand` holding exactly `card`, or `-1`. **Whether a seat holds it, and where.**

    Distinct from `slot_of_rank`: that answers what the *play* reads, where any card of the rank
    serves, and this answers which physical card leaves the hand. A caller removing a named card
    needs the second, and a strategy choosing an action needs the first.
    """
    for i in range(hand.shape[0]):
        if hand[i] == card:
            return i
    return -1


@njit(cache=True)
def slot_of_rank(hand, rank, suits):
    """Any slot of `hand` holding `rank`, or `-1`. Any will do: the play reads no suit."""
    for i in range(hand.shape[0]):
        if hand[i] != EMPTY and rank_of(hand[i], suits) == rank:
            return i
    return -1


@njit(cache=True, inline='always')
def pair_points(series, n, rank):
    """
    What laying `rank` scores as a pair, counting back through the series.

    Two of a kind pay two, three pay six, four pay twelve -- the pairs among them, not the cards.
    """
    same = 0
    for i in range(n - 1, -1, -1):
        if series[i] != rank:
            break
        same += 1
    return PER_PAIR * same * (same + 1) // 2


@njit(cache=True, inline='always')
def run_points(series, n):
    """
    What the last cards laid score as a run: one a card, for the longest run ending here.

    The cards need not have been laid in order, only to form a consecutive set with no repeat --
    which is why this counts the *sequence* and `show.runs` counts a holding with multiplicity.
    They are different rules with similar names.
    """
    best = 0
    for length in range(RUN_MINIMUM, n + 1):
        low = 1 << 30
        high = -1
        mask = 0
        repeated = False
        for i in range(n - length, n):
            rank = series[i]
            bit = np.int64(1) << rank
            if mask & bit:
                repeated = True
                break
            mask |= bit
            if rank < low:
                low = rank
            if rank > high:
                high = rank
        if not repeated and high - low == length - 1:
            best = length
    return best


@njit(cache=True, inline='always')
def limit_points(total, rules):
    """What reaching the limit exactly pays, which is nothing until it is reached."""
    return PER_LIMIT if total == rules[awards.LIMIT] else 0


@njit(cache=True)
def award_for(series, series_n, total, rank, rules, out):
    """
    What laying `rank` would award, **without laying it**. Returns how many awards.

    `series` must already hold `rank` at `series_n - 1` and `total` must already include it, so a
    caller pricing a candidate and the kernel scoring the real thing read the same arithmetic.
    Leaves `SEAT` alone: who is paid is the caller's business.
    """
    n = 0
    if total == rules[awards.FIFTEEN]:
        out[n, REASON] = awards.FIFTEEN_MADE
        out[n, POINTS] = awards.PER_FIFTEEN
        n += 1
    got = pair_points(series, series_n - 1, rank)
    if got > 0:
        out[n, REASON] = PAIR
        out[n, POINTS] = got
        n += 1
    got = run_points(series, series_n)
    if got > 0:
        out[n, REASON] = RUN
        out[n, POINTS] = got
        n += 1
    return n


@njit(cache=True, inline='always')
def floor_of(state, seat):
    """The largest card value `seat` is proven not to hold."""
    return state[FLOOR_PONE + seat]


@njit(cache=True)
def decline(state, seat, rules):
    """
    Record that `seat` could not act at the current count, raising its floor.

    **The only writer of `FLOOR_PONE` and `FLOOR_DEALER`.** A seat that cannot lay holds no card
    worth the room left, and holds none for the rest of the hand because cards do not reappear, so
    the floor is the room and it only ever rises.

    The caller must not call this for a seat that has run out: being empty is not being stuck, and
    a floor raised there forbids holdings that are genuinely possible. A seat holding cards cannot
    decline while the room is at least `BIGGEST`, so a floor that large is a bug rather than a
    proof.
    """
    room = rules[awards.LIMIT] - state[TOTAL]
    if room >= rules[awards.BIGGEST]:
        return False
    if room > state[FLOOR_PONE + seat]:
        state[FLOOR_PONE + seat] = room
    return True


@njit(cache=True, inline='always')
def above_floor(cards, n, floor, rules):
    """
    Whether every one of `cards[:n]` is worth more than `floor`.

    **The one statement of what a floor forbids**, so the kernel's `consistent` and the compaction's
    support cannot disagree about which holdings a go ruled out. §4.4a asks for exactly this: the
    admissibility test is the rule the kernel already reads, not a second copy beside it.
    """
    if floor <= 0:
        return True
    for i in range(n):
        if cards[i] != EMPTY and value_of(rank_of(cards[i], rules[awards.SUITS]),
                                          rules[awards.COURT]) <= floor:
            return False
    return True


@njit(cache=True)
def consistent(hand, state, seat, rules):
    """
    Whether `hand` could have survived what `seat` has been proven not to hold.

    Distinct from `playable_ranks`, which asks what fits under the count **now**. This asks whether
    a holding is possible at all given the hand's gos, and it is what the belief's support is
    compacted to (§4.4a). Both read `value_of`, so there is one statement of what a card is worth.
    """
    return above_floor(hand, hand.shape[0], state[FLOOR_PONE + seat], rules)


@njit(cache=True, inline='always')
def _reset(hands, state):
    """
    The count goes back to zero, and the seat that did **not** lay last leads.

    Unless that seat has run out, in which case the other carries on -- which happens whenever one
    hand empties first and the other keeps laying until it cannot. The count is zero here, so "can
    lead" is exactly "has a card".
    """
    leader = 1 - state[LAST]
    if held_count(hands[leader]) == 0:
        leader = state[LAST]
    state[SERIES_N] = 0
    state[TOTAL] = 0
    state[TURN] = leader
    state[LAST] = NOBODY


@njit(cache=True)
def _close_if_over(hands, state, rules, out, n):
    """
    Decide whether the series ends here, award the point that ends it, and raise any floor earned.

    One branch for the limit, the last card and the go, so the first two can never be paid together
    with the third. Where the series does not close, the turn passes to the opponent if they can
    answer and stays otherwise -- and a seat that could not answer has declined, which is the only
    place a floor is earned.
    """
    over = spent(hands)
    paid = limit_points(state[TOTAL], rules)
    if paid > 0:
        out[n, REASON] = LIMIT_MADE
        out[n, POINTS] = paid
    elif over:
        out[n, REASON] = LAST_CARD
        out[n, POINTS] = PER_GO
    elif not (can_lay(hands, 0, state[TOTAL], rules) or can_lay(hands, 1, state[TOTAL], rules)):
        for seat in range(2):
            if held_count(hands[seat]) > 0:
                decline(state, seat, rules)
        out[n, REASON] = GO
        out[n, POINTS] = PER_GO
    else:
        other = 1 - state[TURN]
        if can_lay(hands, other, state[TOTAL], rules):
            state[TURN] = other
        elif held_count(hands[other]) > 0:
            decline(state, other, rules)
        return 0

    out[n, SEAT] = state[LAST]
    if not over:
        _reset(hands, state)
    return 1


@njit(cache=True)
def lay(hands, series, state, slot, rules, out):
    """
    Lay `hands[turn, slot]`, score it, and close the series if it ended here.

    Writes awards in order and returns how many. Every award from one lay goes to the seat that laid
    it, so their order among themselves cannot change who crosses the target first; the order that
    matters is between lays, and that is the order this is called in.
    """
    seat = state[TURN]
    card = hands[seat, slot]
    rank = rank_of(card, rules[awards.SUITS])

    hands[seat, slot] = EMPTY
    series[state[SERIES_N]] = rank
    state[SERIES_N] += 1
    state[TOTAL] += value_of(rank, rules[awards.COURT])
    state[LAST] = seat

    n = award_for(series, state[SERIES_N], state[TOTAL], rank, rules, out)
    for i in range(n):
        out[i, SEAT] = seat
    return n + _close_if_over(hands, state, rules, out, n)


@njit(cache=True)
def settle(hands, state, rules, out):
    """
    Restore "the seat to act can act", awarding whatever that costs. Returns how many awards.

    **A walk from the opening never needs this and a resumed one does.** `lay` ends by passing the
    turn or closing the series, so a line played from the start always asks a seat that can play; a
    state rebuilt from a public node instead begins with that invariant broken.

    Calling it first puts any pending go **before** whatever the continuation scores next, which is
    the ordering §5.6 is about: the totals come out the same either way and which seat crossed
    first does not.
    """
    if spent(hands) or can_lay(hands, state[TURN], state[TOTAL], rules):
        return 0
    return _close_if_over(hands, state, rules, out, 0)
