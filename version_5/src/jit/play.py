"""
The play, compiled (DESIGN.md §3.2), and where §3.7's quiet failures concentrate.

**This is the implementation, not a fast copy of one.** §6.5 allows exactly one implementation of
each rule, and the play is the half of the rules a solver spends its time inside -- so the rules
deciding *who scores what, when* live here as compiled primitives, and both the solver and
`rules/play.py` call these. The show stays plain Python (§3.3) because it is computed once into a
table and read thereafter; the play cannot, because it is walked.

Three quiet failures live here, each marked at the line that implements it:

  * **the limit pays two *instead of* the go's one**, never as well as it;
  * **the player who did not lay the last card leads the next series** after a reset;
  * **runs are order-insensitive over the last `k`**, longest wins, and an intervening card that
    does not fit breaks the sequence.

**Awards come out one at a time, in order.** §3.4 stops the game the instant either score reaches
the target -- mid-series, mid-hand -- and §5.6's leaf has to know *who crossed first*. A play phase
returning a total at the end could express neither. This is §5.3's event 3 seen from inside, and the
ordering is the product rather than a convenience.

**Nothing here reads a suit.** A rules fact rather than a simplification, and what lets §6.3 use a
coarser card class for the play than for the show. Cards arrive as integers (§3.1) and the rank is
taken from them; the suit is never looked at.

State is a handful of arrays the caller owns, so a solver can snapshot and branch without copying
objects, and a `Size` is packed into `rules_of` because a frozen dataclass cannot cross into a
kernel (§6.6).
"""
from __future__ import annotations

import numpy as np
from numba import njit

from version_5.src.jit.cards import rank_of, value_of

PER_FIFTEEN = 2
PER_LIMIT = 2
PER_GO = 1

#: the shortest sequence that scores as a run
RUN_MINIMUM = 3

#: `state` slots: the four scalars that change as the play advances, in one array so a kernel takes
#: them by reference rather than threading four returns through every call
SERIES_N, TOTAL, TURN, LAST = 0, 1, 2, 3
STATE_SLOTS = 4

#: `rules` slots: the parts of a `Size` the play reads (§3.1), unpacked nowhere else
SUITS, COURT, FIFTEEN, LIMIT = 0, 1, 2, 3
RULE_SLOTS = 4

#: award reasons, as integers a kernel can write; `REASONS` names them for logs and failures
FIFTEEN_MADE, PAIR, RUN, LIMIT_MADE, GO, LAST_CARD = 0, 1, 2, 3, 4, 5
REASONS = ('fifteen', 'pair', 'run', 'limit', 'go', 'last card')

#: the most one lay can score in: a fifteen, a pair, a run, and the point closing the series
MAX_AWARDS = 4

#: `awards` columns
SEAT, POINTS, REASON = 0, 1, 2

NOBODY = -1
EMPTY = -1


def rules_of(size) -> np.ndarray:
    """The parts of a `Size` the play reads, packed for a kernel."""
    out = np.zeros(RULE_SLOTS, dtype=np.int64)
    out[SUITS], out[COURT] = size.suits, size.court
    out[FIFTEEN], out[LIMIT] = size.fifteen, size.limit
    return out


def opening(pone, dealer, size):
    """
    Arrays for a play about to begin, with the pone leading (§3.2).

    Returns `(hands, series, state)`, the three every kernel below takes. Uncompiled because
    allocating is not a rule.

    **The hands are sorted, and that is a correctness requirement rather than tidiness.**
    `jit.sorting` states it: `playable_ranks` walks a hand assuming ascending order, so the action
    set comes out in hand order. A policy's stored values are indexed by action *position*, so an
    unsorted hand reads the right slot's values against the wrong cards and lays a different one --
    `model.tabular` sorts in all three of its own paths for exactly this reason, and this is the
    fourth. It was found by a rollout disagreeing with `Tabular.preferred` on 7% of opening
    decisions with the table slot *found*, which is what the failure looks like: not a crash, a
    different policy.
    """
    hands = np.full((2, size.kept), EMPTY, dtype=np.int64)
    hands[0, :len(pone)] = sorted(pone)
    hands[1, :len(dealer)] = sorted(dealer)
    series = np.zeros(2 * size.kept, dtype=np.int64)
    state = np.zeros(STATE_SLOTS, dtype=np.int64)
    restart(series, state)
    return hands, series, state


@njit(cache=True, inline='always')
def run_points(series, series_n):
    """
    The longest run ending at the most recent card, or zero.

    **Order-insensitive over the last `k`, longest wins** -- §3.7's third quiet failure. The last `k`
    ranks score if they are `k` distinct ranks spanning exactly `k - 1`, whatever order they arrived
    in, and searching downward finds the longest first. A card that does not fit breaks the sequence
    for free, because any window containing it fails the span test.

    Ace is low and runs do not wrap, which needs no code: these are rank indices, so `K-A-2` is not
    consecutive in them.

    **One backward pass**, growing the window from the most recent card and carrying the span and a
    seen-rank bitmask as it goes. Two facts make that enough: a window containing a repeat can never
    be a run, and a repeat in a short window is still there in every longer one -- so the first
    repeat ends the search rather than only this length. That replaces a rescan per length, each
    with its own quadratic distinctness check, and is **3.92x** faster on realistic series.

    The mask assumes ranks fit in an `int64`, which `jit/holding.MAX_RANKS` already bounds at 16.
    """
    if series_n < RUN_MINIMUM:
        return 0
    mask = np.int64(0)
    low = series[series_n - 1]
    high = low
    best = 0
    for length in range(1, series_n + 1):
        rank = series[series_n - length]
        bit = np.int64(1) << rank
        if mask & bit:
            break
        mask |= bit
        if rank < low:
            low = rank
        if rank > high:
            high = rank
        if length >= RUN_MINIMUM and high - low == length - 1:
            best = length
    return best


@njit(cache=True, inline='always')
def pair_points(series, series_n, rank):
    """
    Two for a pair, six for the third of a rank, twelve for the fourth.

    Derived from how many of that rank already sit at the end of the series: `n` of a kind is
    `n * (n - 1)`, which produces 2, 6 and 12 rather than asserting them. Trailing only -- a card of
    another rank ends the sequence.
    """
    same = 0
    for i in range(series_n - 1, -1, -1):
        if series[i] != rank:
            break
        same += 1
    count = same + 1
    return count * (count - 1)


@njit(cache=True, inline='always')
def fits(card, total, rules):
    """
    Whether one card may be laid onto `total`: the whole of §3.2's legality rule, in one place.

    Everything that asks "may this be played" goes through here -- the kernel, the readable surface,
    and a player state deciding what to offer a policy. §6.5 allows one implementation of a rule, and
    a legality check re-derived in Python beside a compiled one is the shape that version_4 kept
    finding: both are right until a size parameter changes and only one is updated.
    """
    return value_of(rank_of(card, rules[SUITS]), rules[COURT]) <= rules[LIMIT] - total


@njit(cache=True, inline='always')
def playable(held, total, rules, out):
    """
    The cards in **one** seat's hand that may be laid onto `total`, written into `out` in order.

    Takes a single hand row rather than the two-seat array, and that is §6.1's invariant expressed
    as a signature rather than as a convention: a function handed one seat's cards *cannot* key on
    the other's, whatever its caller intended. That matters more than the Python type does, because
    this is the form the invariant has to survive in once the solver is keying information sets --
    §6.1 records version_4 silently failing to key 7.3% of in-window decisions when the training key
    and the serving key drifted apart.

    Returns how many were written. `out` must have room for the whole hand.
    """
    n = 0
    for i in range(held.shape[0]):
        card = held[i]
        if card != EMPTY and fits(card, total, rules):
            out[n] = card
            n += 1
    return n


@njit(cache=True, inline='always')
def any_playable(held, total, rules):
    """Whether one seat's hand holds anything legal -- `playable` without the writing."""
    for i in range(held.shape[0]):
        card = held[i]
        if card != EMPTY and fits(card, total, rules):
            return True
    return False


@njit(cache=True, inline='always')
def playable_ranks(held, total, rules, out):
    """
    The distinct **ranks** one seat may legally lay: the action set at an information set.

    Distinct because two cards of one rank are the same move. Nothing in the play reads a suit, so
    laying either reaches the same position, and a model that treated them as two actions would
    split one information set in half and halve the data behind each.

    `held` must be **sorted**, which is what makes the duplicate test a comparison with the previous
    rank rather than a search. One hand row, not the two-seat array, for the reason `playable` gives.
    Returns how many were written.
    """
    n = 0
    previous = -1
    for i in range(held.shape[0]):
        card = held[i]
        if card == EMPTY:
            continue
        rank = rank_of(card, rules[SUITS])
        if rank != previous and fits(card, total, rules):
            out[n] = rank
            n += 1
        previous = rank
    return n


@njit(cache=True, inline='always')
def can_lay(hands, seat, total, rules):
    """Whether this seat holds a card that does not carry the count past the limit."""
    return any_playable(hands[seat], total, rules)


@njit(cache=True, inline='always')
def held_count(row):
    """How many cards one seat still holds. The public half of what a policy may know (§6.1)."""
    n = 0
    for i in range(row.shape[0]):
        if row[i] != EMPTY:
            n += 1
    return n


@njit(cache=True, inline='always')
def held_ranks(row, suits, out):
    """
    The ranks one seat holds, in the row's order. Returns how many.

    **Shared because the trained path and the served path must agree about it.** A model keys on its
    own holding, so a trainer that reads the ranks one way and a bot that reads them another look up
    different information sets from the same hand -- which is §6.1's version_4 failure exactly, and
    it does not raise, it silently answers from the wrong key. One function, both callers.
    """
    n = 0
    for i in range(row.shape[0]):
        if row[i] != EMPTY:
            out[n] = rank_of(row[i], suits)
            n += 1
    return n


@njit(cache=True, inline='always')
def slot_of_rank(row, rank, suits):
    """
    Where in `row` this seat holds `rank`, or `-1`. The first such slot, and any of them will do.

    **A policy decides a rank and the table wants a card** (§3.2): the play reads no suit, so a seat
    holding two of a rank has two ways to play it that nothing downstream can tell apart. Every
    served path needs this step -- the trainer's `act`, the tail's tie-break, the bot's window -- and
    it was written out four times before it was written once. Four copies of a rule that maps a
    decision onto a card is four chances to map it onto a different one.
    """
    for i in range(row.shape[0]):
        if row[i] != EMPTY and rank_of(row[i], suits) == rank:
            return i
    return -1


@njit(cache=True, inline='always')
def spent(hands):
    """Whether every card has been laid."""
    for seat in range(hands.shape[0]):
        for i in range(hands.shape[1]):
            if hands[seat, i] != EMPTY:
                return False
    return True


@njit(cache=True, inline='always')
def restart(series, state):
    """
    Put a play back to its opening: empty series, zero count, **the pone leads** (§3.2).

    What a fresh play looks like is a rule, and it was written twice -- once in `opening`, which
    allocates for a caller that wants new arrays, and once inside the trainer, which reuses the ones
    it has. Two statements of "the pone leads" is one statement too many (§6.5): change the opening
    and only one of them follows.
    """
    for i in range(series.shape[0]):
        series[i] = EMPTY
    for i in range(state.shape[0]):
        state[i] = 0
    state[TURN] = 0
    state[LAST] = NOBODY


@njit(cache=True, inline='always')
def limit_points(total, rules):
    """
    What closing the series *at the limit* pays. Zero at any other count.

    Its own predicate because two callers need it and §6.5 allows one implementation: `_close_if_over`
    when a lay actually lands, and a policy pricing a lay it has not made. A policy may not ask
    whether a *go* closes the series -- that reads the opponent's holding (§6.1) -- but the limit is
    public and certain, so this is the half of the closing rule it is entitled to.
    """
    if total == rules[LIMIT]:
        return PER_LIMIT
    return 0


@njit(cache=True)
def award_for(series, series_n, total, rank, rules, awards):
    """
    What a lay awards **from the sequence alone**: the fifteen, the pair and the run.

    Pure -- it reads no hands and writes no state -- so the same code answers "what did that lay
    score" for `lay`, which has already mutated, and "what would this lay score" for a policy, which
    must not. §6.5 allows one implementation of each rule and this is it; before it existed, the only
    way to price a candidate was to play it, which is why `p-heuristic` ranked cards by rank.

    `series_n` and `total` are the values **after** the lay, and `rank` is what was laid. The seat
    column is left for the caller: `lay` knows whose it is, and a policy pricing its own candidate
    already does.
    """
    n = 0
    if total == rules[FIFTEEN]:
        awards[n, POINTS] = PER_FIFTEEN
        awards[n, REASON] = FIFTEEN_MADE
        n += 1
    got = pair_points(series, series_n - 1, rank)
    if got > 0:
        awards[n, POINTS] = got
        awards[n, REASON] = PAIR
        n += 1
    got = run_points(series, series_n)
    if got > 0:
        awards[n, POINTS] = got
        awards[n, REASON] = RUN
        n += 1
    return n


@njit(cache=True)
def lay(hands, series, state, slot, rules, awards):
    """
    Lay `hands[turn, slot]`, score it, and close the series if it ended here.

    Writes awards in order into `awards` and returns how many. Every award from one lay goes to the
    seat that laid it, so their order *among themselves* cannot change who crosses the target first
    (§5.6); the order that matters is between lays, and that is the order this is called in.
    """
    seat = state[TURN]
    card = hands[seat, slot]
    rank = rank_of(card, rules[SUITS])

    hands[seat, slot] = EMPTY
    series[state[SERIES_N]] = rank
    state[SERIES_N] += 1
    state[TOTAL] += value_of(rank, rules[COURT])
    state[LAST] = seat

    n = award_for(series, state[SERIES_N], state[TOTAL], rank, rules, awards)
    for i in range(n):
        awards[i, SEAT] = seat

    return n + _close_if_over(hands, state, rules, awards, n)


@njit(cache=True)
def settle(hands, state, rules, awards):
    """
    Restore "the seat to act can act", awarding whatever that costs, and return how many awards.

    **A walk from the opening never needs this and a resumed one does.** `lay` ends by passing the
    turn or closing the series, so a line played from the start always asks a seat that can play.
    `tail.resume` sets the turn from a window node instead, and `window.build` models a stuck seat
    with a `pass_to` or `reset_to` *edge* rather than by moving the turn -- so a continuation
    resumed at such a node begins with the invariant broken.

    Calling this first puts any pending go where it belongs: **before** whatever the continuation
    scores next. That ordering is the whole of §5.6 -- the totals come out the same either way, and
    which seat crossed first does not (§7.4 measured the corner failing on exactly this).
    """
    if can_lay(hands, state[TURN], state[TOTAL], rules):
        return 0
    return _close_if_over(hands, state, rules, awards, 0)


@njit(cache=True)
def _close_if_over(hands, state, rules, awards, n):
    """
    Decide whether the series ends here, and award the point that ends it.

    **The limit pays two instead of the go's one**, never both -- §3.7's second quiet failure and the
    commonest way to over-award during the play. They are the same branch here, so awarding both is
    not something a caller can get wrong.
    """
    over = spent(hands)
    if limit_points(state[TOTAL], rules) > 0:
        awards[n, REASON] = LIMIT_MADE
        awards[n, POINTS] = limit_points(state[TOTAL], rules)
    elif over:
        awards[n, REASON] = LAST_CARD
        awards[n, POINTS] = PER_GO
    elif not (can_lay(hands, 0, state[TOTAL], rules)
              or can_lay(hands, 1, state[TOTAL], rules)):
        awards[n, REASON] = GO
        awards[n, POINTS] = PER_GO
    else:
        # The series has not closed, so nobody scores for closing it: pass the turn, unless the
        # opponent cannot play, in which case this seat carries on. That is the *go* rule, written
        # so that "go" is never an action anybody submits and no policy can forget to submit it.
        other = 1 - state[TURN]
        if can_lay(hands, other, state[TOTAL], rules):
            state[TURN] = other
        return 0

    awards[n, SEAT] = state[LAST]
    if not over:
        _reset(hands, state)
    return 1


@njit(cache=True, inline='always')
def _reset(hands, state):
    """
    The count goes back to zero, and **the player who did not lay the last card leads**.

    §3.7's second failure, other half. Getting it backwards hands the lead to the wrong seat for the
    rest of the hand, which changes who is forced to break up their holding -- a strategic difference
    no total-points check would catch.

    Unless that player has no cards, in which case the other carries on. That happens whenever one
    hand empties first and the other keeps laying until it cannot: the go goes to the seat still
    holding, and the lead would otherwise pass to an empty hand. The count is zero here, so "can
    lead" is exactly "has a card".
    """
    leader = 1 - state[LAST]
    holding = False
    for i in range(hands.shape[1]):
        if hands[leader, i] != EMPTY:
            holding = True
            break
    if not holding:
        leader = state[LAST]
    state[SERIES_N] = 0
    state[TOTAL] = 0
    state[TURN] = leader
    state[LAST] = NOBODY


@njit(cache=True)
def carry_slot(value, step, weights, opposing, mixed, counter, slot, pone):
    """
    One action's share of the backward pass's two contractions, added in place.

    §6.6's pass values a node by mixing what each action is worth and, separately, scoring each
    action against the opponent's reach. Both are linear in the action's value, so neither needs the
    `(acts, rows, cols)` array they used to be read from -- at the standard size that array is
    2,231,315,450 cells, written and read on every iteration.

    What is left here is the child's half; the award's half is rank one and the caller has already
    laid it down. A holding that cannot lay this rank has `step < 0` and is skipped, which is about
    four fifths of them, so the work follows the holdings that move rather than the whole grid.

    **One form at every size**, which is the point. Written in numpy this had to choose: materialise
    the array and let BLAS contract it, which streams the whole grid but is quick per element, or
    follow the moved rows, which touches a fifth as much but pays a masked index per action. The
    first won below about 150,000 cells and the second above it, so the solver carried both and a
    tuned constant to pick between them. A compiled loop is faster than either at every shape the
    window contains -- 2.5x on the root, 3.9x on a mini node -- because its cost is the work rather
    than the shape (§6.8).

    `pone` says which seat is acting, and it is the axis that changes: the pone's holdings index the
    rows and the dealer's the columns.
    """
    rows, cols = mixed.shape
    if pone:
        for p in range(rows):
            at = step[p]
            if at < 0:
                continue
            weight = weights[p, slot]
            got = 0.0
            for c in range(cols):
                seen = value[at, c]
                mixed[p, c] += weight * seen
                got += seen * opposing[p, c]
            counter[p, slot] += got
    else:
        for d in range(cols):
            at = step[d]
            if at < 0:
                continue
            weight = weights[d, slot]
            got = 0.0
            for p in range(rows):
                seen = value[p, at]
                mixed[p, d] += weight * seen
                got += seen * opposing[p, d]
            counter[d, slot] += got
