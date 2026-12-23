"""
A JIT kernel computing every feature for every legal action in one call (DESIGN.md §10.2, §6.8.4).

Profiling δ₂ for a feature-based policy put **62% of the entire best-response search inside
`FeatureSet.pairs`** — not in the tree, the belief, or the rules, but in building feature
vectors. That makes the feature layer, not the search, the thing worth optimizing, and it is
exactly the shape §10.2 says a JIT kernel suits: a small, fixed, branch-heavy numeric routine
called millions of times.

The Python version pays three costs the kernel does not:

* **a tuple of (name, value) pairs per vector**, built and then thrown away — the names are
  constant across every call in a run;
* **one Python call per group per action**, so a four-action decision is sixteen calls;
* **boxing** — every intermediate is a Python float object.

The kernel takes the position as flat arrays and writes straight into a preallocated
`(actions, features)` block. Column order is identical to `FeatureSet.names` for the same
groups, and `test_feature_kernel.py` asserts the two agree element-wise; a kernel that silently
disagreed with the reference would be worse than no kernel at all.
"""
import numpy as np

from version_3.src.core import cards, pegging

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:                                   # pragma: no cover - optional dependency
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        def wrap(function):
            return function
        return wrap(args[0]) if args and callable(args[0]) else wrap

NUM_RANKS = cards.NUM_RANKS
MAX_COUNT = pegging.MAX_COUNT
VALUES = np.asarray(cards.VALUES, dtype=np.int64)
RUNS_THROUGH = np.array([min(10, r) - max(0, r - 2) + 1 for r in range(NUM_RANKS)],
                        dtype=np.float64)

#: columns produced, in order. Must match `FeatureSet(groups=GROUP_ORDER).names`.
GROUP_ORDER = ('count', 'shape', 'inference', 'situational')
#: the kernel covers exactly these; anything else falls back to the reference path
WIDTH = 45


@njit(cache=True)
def _fill(count, my_ranks, num_mine, unseen, unseen_total, pile_tail, num_tail,
          their_cards_left, their_said_go, go_bound, has_go_bound, their_fives,
          their_ten_cards, my_flush, seat_is_dealer, is_last_count, colvert_ready,
          legal, num_legal, values, runs_through, out):
    """
    Every feature for every legal action, written into `out[action, feature]`.

    One pass, no allocation, no Python objects. The arithmetic mirrors `features.py` exactly —
    see the tests, which compare the two column by column.
    """
    for index in range(num_legal):
        action = legal[index]
        after = count + values[action]
        column = 0

        # ---- count: reachability and danger
        remaining_values = np.zeros(4, dtype=np.int64)
        num_remaining = 0
        removed = False
        rank_counts = np.zeros(NUM_RANKS, dtype=np.int64)
        for j in range(num_mine):
            rank = my_ranks[j]
            if rank == action and not removed:
                removed = True
                continue
            remaining_values[num_remaining] = values[rank]
            num_remaining += 1
            rank_counts[rank] += 1

        to_fifteen = 15 - after
        to_thirtyone = MAX_COUNT - after

        makes_fifteen = 0
        seen_fifteen = np.zeros(NUM_RANKS, dtype=np.int64)
        for j in range(num_mine):
            rank = my_ranks[j]
            if rank == action and seen_fifteen[rank] == 0 and not (j > 0 and False):
                pass
        # distinct ranks among the remainder that hit each target exactly
        distinct = np.zeros(NUM_RANKS, dtype=np.int64)
        removed = False
        for j in range(num_mine):
            rank = my_ranks[j]
            if rank == action and not removed:
                removed = True
                continue
            distinct[rank] = 1
        for rank in range(NUM_RANKS):
            if distinct[rank] == 1 and values[rank] == to_fifteen:
                makes_fifteen += 1
        makes_thirtyone = 0
        for rank in range(NUM_RANKS):
            if distinct[rank] == 1 and values[rank] == to_thirtyone:
                makes_thirtyone += 1

        # every total a subset of the remainder can reach: at most 16 of them
        totals = np.zeros(64, dtype=np.int64)
        totals[0] = 1
        num_totals = 1
        for j in range(num_remaining):
            value = remaining_values[j]
            for total in range(63, -1, -1):
                if totals[total] == 1 and total + value < 64 and totals[total + value] == 0:
                    totals[total + value] = 1
                    num_totals += 1

        out[index, column] = after; column += 1
        out[index, column] = abs(to_fifteen); column += 1
        out[index, column] = to_thirtyone; column += 1
        out[index, column] = num_legal; column += 1
        out[index, column] = 1.0 if makes_fifteen > 0 else 0.0; column += 1
        out[index, column] = makes_fifteen; column += 1
        out[index, column] = 1.0 if makes_thirtyone > 0 else 0.0; column += 1
        out[index, column] = 1.0 if (after == 5 or after == 21) else 0.0; column += 1
        out[index, column] = 1.0 if (15 <= after <= 20) else 0.0; column += 1
        out[index, column] = 1.0 if after == 20 else 0.0; column += 1
        pressure = after - 21
        out[index, column] = (pressure if pressure > 0 else 0) / 10.0; column += 1
        out[index, column] = 1.0 if after == MAX_COUNT else 0.0; column += 1
        out[index, column] = 1.0 if totals[11] == 1 else 0.0; column += 1
        out[index, column] = num_totals / 16.0; column += 1

        # ---- shape: my remaining cards
        adjacent = 0
        gapped = 0
        removed = False
        kept = np.zeros(4, dtype=np.int64)
        num_kept = 0
        for j in range(num_mine):
            rank = my_ranks[j]
            if rank == action and not removed:
                removed = True
                continue
            kept[num_kept] = rank
            num_kept += 1
        for a in range(num_kept):
            for b in range(a + 1, num_kept):
                gap = kept[a] - kept[b]
                if gap < 0:
                    gap = -gap
                if gap == 1:
                    adjacent += 1
                elif gap == 2:
                    gapped += 1

        held_fives = rank_counts[4]
        held_tens = rank_counts[9] + rank_counts[10] + rank_counts[11] + rank_counts[12]
        held_low = rank_counts[0] + rank_counts[1]
        has_pair = 0
        has_triple = 0
        for rank in range(NUM_RANKS):
            if rank_counts[rank] >= 2:
                has_pair = 1
            if rank_counts[rank] >= 3:
                has_triple = 1

        value_min = 0.0
        value_max = 0.0
        value_sum = 0.0
        runs_sum = 0.0
        if num_remaining > 0:
            value_min = remaining_values[0]
            value_max = remaining_values[0]
            for j in range(num_remaining):
                value = remaining_values[j]
                value_sum += value
                if value < value_min:
                    value_min = value
                if value > value_max:
                    value_max = value
            for j in range(num_kept):
                runs_sum += runs_through[kept[j]]

        out[index, column] = held_fives; column += 1
        out[index, column] = held_tens; column += 1
        out[index, column] = held_low; column += 1
        out[index, column] = has_pair; column += 1
        out[index, column] = has_triple; column += 1
        out[index, column] = adjacent; column += 1
        out[index, column] = gapped; column += 1
        out[index, column] = value_min / 10.0; column += 1
        out[index, column] = value_max / 10.0; column += 1
        out[index, column] = (value_sum / num_remaining) / 10.0 if num_remaining else 0.0
        column += 1
        out[index, column] = runs_through[action] / 3.0; column += 1
        out[index, column] = (runs_sum / num_kept) / 3.0 if num_kept else 0.0; column += 1
        out[index, column] = num_remaining; column += 1

        # ---- inference: what their play has told me
        punish = 0.0
        for rank in range(NUM_RANKS):
            value = values[rank]
            if value == to_fifteen or value == to_thirtyone:
                punish += unseen[rank]

        run_risk = 0.0
        for rank in range(NUM_RANKS):
            window = np.zeros(4, dtype=np.int64)
            size = 0
            for j in range(num_tail):
                window[size] = pile_tail[j]
                size += 1
            window[size] = action
            size += 1
            window[size] = rank
            size += 1
            # distinct, and spanning exactly its own length
            low = window[0]
            high = window[0]
            duplicate = False
            for a in range(size):
                if window[a] < low:
                    low = window[a]
                if window[a] > high:
                    high = window[a]
                for b in range(a + 1, size):
                    if window[a] == window[b]:
                        duplicate = True
            if not duplicate and high - low == size - 1:
                run_risk += unseen[rank]

        out[index, column] = their_cards_left; column += 1
        out[index, column] = their_said_go; column += 1
        out[index, column] = (MAX_COUNT - go_bound) / 10.0 if has_go_bound else 0.0; column += 1
        out[index, column] = 1.0 if has_go_bound else 0.0; column += 1
        out[index, column] = their_fives; column += 1
        out[index, column] = their_ten_cards; column += 1
        out[index, column] = punish / unseen_total; column += 1
        out[index, column] = unseen[action] / unseen_total; column += 1
        out[index, column] = run_risk / unseen_total; column += 1
        out[index, column] = unseen[4] / 4.0; column += 1
        out[index, column] = (unseen[9] + unseen[10] + unseen[11] + unseen[12]) / 16.0
        column += 1
        out[index, column] = my_flush; column += 1

        # ---- situational
        out[index, column] = seat_is_dealer; column += 1
        out[index, column] = is_last_count; column += 1
        out[index, column] = colvert_ready; column += 1
        out[index, column] = 1.0 if action == 4 else 0.0; column += 1
        out[index, column] = 1.0 if their_cards_left > num_remaining else 0.0; column += 1
        out[index, column] = their_cards_left - num_remaining; column += 1


def matrix(view, legal, out=None) -> np.ndarray:
    """
    The same matrix `FeatureSet.matrix` returns, through the kernel.

    Packing the view costs a little; the kernel then does every action at once, which is the
    point — a decision with four legal plays is one call rather than sixteen.
    """
    legal = np.asarray(legal, dtype=np.int64)
    num_legal = len(legal)
    if out is None:
        out = np.zeros((num_legal, WIDTH), dtype=np.float64)

    my_ranks = np.asarray(view.my_ranks, dtype=np.int64)
    unseen = np.asarray(view.unseen, dtype=np.float64)
    tail = np.asarray(view.pile[-2:], dtype=np.int64)
    colvert = (view.their_cards_left == 2
               and not any(rank >= 9 for rank in view.their_shown)
               and 4 in view.my_ranks)

    _fill(view.count, my_ranks, len(my_ranks), unseen, view.unseen_total,
          tail, len(tail), view.their_cards_left, float(view.their_said_go),
          view.go_bound if view.go_bound is not None else 0,
          view.go_bound is not None,
          float(view.their_shown.count(4)),
          float(sum(1 for rank in view.their_shown if rank >= 9)),
          float(view.my_flush), float(view.seat == 1), float(view.is_last_count),
          float(colvert), legal, num_legal, VALUES, RUNS_THROUGH, out)
    return out
