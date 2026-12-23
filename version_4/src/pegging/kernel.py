"""
The compiled pegging kernel (DESIGN.md §6.4, §7.4, §9.2).

`δ_peg` needs 2^30 self-play episodes to converge, and v3 reached that only with a compiled kernel
sustaining 2.67M episodes a second across ten cores. Interpreted Python is four orders of magnitude
short, so this module exists for one reason: speed.

**It is a second description of the rules, and that is a real cost.** Everywhere else in v4 a
second derivation has been refused — §6.3 rejected a closed-form show mean for exactly this reason,
and every bug this project has caught in a search came from a re-derivation disagreeing with the
engine. Here the duplication is forced, so it is guarded instead: `tests/pegging/test_kernel.py`
plays the same deals through this kernel and through `rules/pegging.py` and requires the awards to
agree card for card. That differential test is the only thing standing between a fast kernel and a
fast wrong one.

**Suits do not appear.** Pegging scores fifteens, thirty-ones, pairs, runs, gos and last card, and
not one of them reads a suit — so a hand here is four rank orders and nothing else. The flush
signal the key carries (§9.1) is about the *show*, and reaches the kernel as a precomputed bit.

**The layout of the key is not redeclared.** The bit offsets come from `key.py`, which §16.3 makes
the sole owner; only the packing loop is repeated, because `key.pack` takes a `Seat` and sorts a
list and neither survives compilation.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from version_4.src.pegging.key import (ABSENT, HELD, PILE_TAIL, _COUNT, _FLUSH, _OPP_LEFT, _OWN,
                                       _SAID_GO, _SEAT, _TAIL)
from version_4.src.rules.cards import MAX_PIPS, RANKS
from version_4.src.rules.pegging import (FIFTEEN, MAX_COUNT, MIN_RUN, PER_FIFTEEN, PER_GO,
                                         PER_PAIR, PER_THIRTY_ONE)

#: pips of each rank order, 0-indexed: ace is 1, ten through king are all 10
PIPS = np.array([min(order + 1, MAX_PIPS) for order in range(len(RANKS))], dtype=np.int64)

#: the two seats, as kernel indices. Matches `key.SLOT`.
PONE, DEALER = 0, 1

#: most cards that can sit in one series — both hands laid without a reset
MAX_SERIES = 2 * HELD

#: most decisions in a hand, one per card laid
MAX_DECISIONS = 2 * HELD


@njit(cache=True, inline='always')
def _pips(rank):
    return rank + 1 if rank + 1 < MAX_PIPS else MAX_PIPS


@njit(cache=True)
def score_lay(series, length, total):
    """
    Points for the card just laid, which is `series[length - 1]`.

    Mirrors `rules.pegging.play` term for term: fifteen, then pairs counted as pairs rather than
    special-cased, then the **longest** run ending here — longest-first with an immediate return,
    which is what makes "longest wins" true rather than "first found wins" (§3.7).
    """
    points = 0
    if total == FIFTEEN:
        points += PER_FIFTEEN

    rank = series[length - 1]
    same = 0
    for index in range(length - 1, -1, -1):
        if series[index] != rank:
            break
        same += 1
    if same >= 2:
        points += (same * (same - 1) // 2) * PER_PAIR

    for size in range(length, MIN_RUN - 1, -1):
        low = 99
        high = -1
        seen = 0
        duplicated = False
        for index in range(length - size, length):
            value = series[index]
            bit = 1 << value
            if seen & bit:
                duplicated = True
                break
            seen |= bit
            if value < low:
                low = value
            if value > high:
                high = value
        if not duplicated and high - low == size - 1:
            points += size
            break
    return points


@njit(cache=True, inline='always')
def _hash(key):
    """splitmix64 finalizer — cheap, and mixes the low bits the key layout leaves correlated."""
    value = (key ^ (key >> 30)) * np.int64(-4658895280553007687)
    value = (value ^ (value >> 27)) * np.int64(-7723592293110705685)
    return value ^ (value >> 31)


@njit(cache=True)
def probe(keys, key, insert):
    """
    Open-addressed slot for `key`, or -1.

    Linear probing on a power-of-two capacity. `insert` claims an empty slot; without it a missing
    key simply reports absent, which is what serving wants — a key the trainer never visited must
    read as unknown rather than quietly become a new empty row (§2.3's 44%).

    **The scan is bounded by the capacity**, and a full table returns -1 rather than searching for
    an empty slot that does not exist. An unbounded probe is correct only while the table has room,
    which is a precondition no caller can guarantee across a billion episodes — and the failure is
    a silent spin with no diagnostic rather than an error. `train.py` watches the load factor so
    this bound is a backstop and not the mechanism.
    """
    capacity = len(keys)
    mask = capacity - 1
    slot = np.int64(_hash(key)) & mask
    for _ in range(capacity):
        current = keys[slot]
        if current == key:
            return slot
        if current == -1:
            if not insert:
                return -1
            keys[slot] = key
            return slot
        slot = (slot + 1) & mask
    return -1


@njit(cache=True)
def pack(seat, count, own, own_left, series, length, opp_left, said_go, flush):
    """
    The information set, packed exactly as `key.pack` packs it.

    `own` is assumed sorted ascending — the caller keeps it that way, because a key is a *set* of
    cards and two orderings would split one information set into two.
    """
    packed = np.int64(seat) << _SEAT
    packed |= np.int64(count & 0x1F) << _COUNT

    for slot in range(HELD):
        rank = own[slot] if slot < own_left else ABSENT
        packed |= np.int64(rank & 0xF) << (_OWN + 4 * slot)

    kept = length if length < PILE_TAIL else PILE_TAIL
    for slot in range(PILE_TAIL):
        rank = series[length - kept + slot] if slot < kept else ABSENT
        packed |= np.int64(rank & 0xF) << (_TAIL + 4 * slot)

    packed |= np.int64(opp_left & 0x7) << _OPP_LEFT
    packed |= np.int64(said_go & 0x1) << _SAID_GO
    packed |= np.int64(flush & 0x1) << _FLUSH
    return packed


@njit(cache=True)
def _distinct(hand, left, out):
    """The distinct ranks of a holding, ascending — the action set at an information set."""
    total = 0
    for index in range(left):
        rank = hand[index]
        seen = False
        for other in range(total):
            if out[other] == rank:
                seen = True
                break
        if not seen:
            out[total] = rank
            total += 1
    return total


@njit(cache=True)
def _remove(hand, left, rank):
    """Drop one copy of `rank`, keeping the rest sorted."""
    target = -1
    for index in range(left):
        if hand[index] == rank:
            target = index
            break
    for index in range(target, left - 1):
        hand[index] = hand[index + 1]
    return left - 1


@njit(cache=True)
def play_hand(hands, left, flush, keys, values, counts, temperature, insert,
              out_slots, out_actions, out_seats, out_running, out_ranks):
    """
    One pegging phase, start to finish, recording every decision.

    Returns `(points to pone, points to dealer, decisions)`. `out_running[i]` holds the running
    differential *at the moment of* decision `i`, from that decision's own seat's view; the caller
    turns those into every-visit Monte Carlo returns by subtracting each from the final total.
    `out_ranks[i]` is the card actually laid, which is what lets the differential test replay this
    hand through `rules/pegging.py` and compare award for award.

    The transition rules are `rules.pegging`'s, in the same order: score the lay, then close the
    series if the count reached 31, if both hands are empty, or if neither player can go on — with
    31 paying two **instead of** the go's one, and the player who did *not* lay the last card
    leading the next series unless they are out of cards (§3.7).
    """
    series = np.empty(MAX_SERIES, np.int64)
    action_ranks = np.empty(HELD, np.int64)
    weights = np.empty(HELD, np.float64)
    # who has been unable to play since the last reset — the observable fact behind `said_go`
    declined = np.zeros(2, np.int64)

    points = np.zeros(2, np.int64)
    length = 0
    total = 0
    turn = PONE
    last = -1
    decisions = 0

    while left[PONE] > 0 or left[DEALER] > 0:
        other = 1 - turn
        room = MAX_COUNT - total

        playable = 0
        for index in range(left[turn]):
            if _pips(hands[turn, index]) <= room:
                playable += 1

        if playable == 0:
            # this seat cannot go on. Whether or not the series closes, the fact is now public:
            # the opponent has seen them decline, and that is what the key records.
            if left[turn] > 0:
                declined[turn] = 1
            opponent_can = False
            for index in range(left[other]):
                if _pips(hands[other, index]) <= room:
                    opponent_can = True
                    break
            if opponent_can:
                turn = other
                continue
            if last >= 0:
                points[last] += PER_GO
            length = 0
            total = 0
            declined[PONE] = 0
            declined[DEALER] = 0
            if last >= 0 and left[1 - last] > 0:
                turn = 1 - last
            elif last >= 0:
                turn = last
            last = -1
            continue

        # --- the decision -------------------------------------------------------------
        options = _distinct(hands[turn], left[turn], action_ranks)
        legal = 0
        for index in range(options):
            if _pips(action_ranks[index]) <= room:
                weights[legal] = 0.0
                action_ranks[legal] = action_ranks[index]
                legal += 1

        # A forced play is not a decision. Keying it would store a row whose policy can never
        # differ from the rules, and there are a great many of them late in a hand — v3's stats
        # counted `decisions` and `plays` separately for the same reason. Skipping them costs no
        # strategy and is most of the difference between this table's size and v3's.
        if legal == 1:
            slot = -1
            choice = 0
        else:
            # `said_go` is **history, not inspection**: has the opponent already been unable to
            # play since the last reset? Deriving it instead by looking at `hands[other]` would
            # answer "can they play right now", which is hidden information — the acting player
            # cannot see it, and a policy conditioned on it would train beautifully and make
            # `δ_peg` meaningless. Exactly the clairvoyance §9.1 forbids for the flush bucket.
            slot = probe(keys, pack(turn, total, hands[turn], left[turn], series, length,
                                    left[other], declined[other], flush[turn]), insert)

            if slot >= 0:
                for index in range(legal):
                    seen = counts[slot, index]
                    if seen > 0:
                        weights[index] = values[slot, index] / seen

            best = weights[0]
            for index in range(1, legal):
                if weights[index] > best:
                    best = weights[index]
            cumulative = 0.0
            for index in range(legal):
                cumulative += np.exp((weights[index] - best) / temperature)
                weights[index] = cumulative

            draw = np.random.random() * cumulative
            choice = legal - 1
            for index in range(legal):
                if draw <= weights[index]:
                    choice = index
                    break
        rank = action_ranks[choice]

        if decisions < MAX_DECISIONS:
            out_slots[decisions] = slot
            out_actions[decisions] = choice
            out_seats[decisions] = turn
            out_running[decisions] = points[turn] - points[other]
            out_ranks[decisions] = rank
            decisions += 1

        # --- the transition -----------------------------------------------------------
        left[turn] = _remove(hands[turn], left[turn], rank)
        series[length] = rank
        length += 1
        total += _pips(rank)
        points[turn] += score_lay(series, length, total)
        last = turn

        if total == MAX_COUNT:
            points[turn] += PER_THIRTY_ONE
            if left[PONE] == 0 and left[DEALER] == 0:
                break
            length = 0
            total = 0
            declined[PONE] = 0
            declined[DEALER] = 0
            turn = 1 - last if left[1 - last] > 0 else last
            last = -1
        elif left[PONE] == 0 and left[DEALER] == 0:
            points[turn] += PER_GO
            break
        else:
            # the turn passes; if the opponent cannot go on, the top of the loop hands it back,
            # which is `rules.pegging._next_turn` without needing "go" to be a submitted action
            turn = other

    return points[PONE], points[DEALER], decisions
