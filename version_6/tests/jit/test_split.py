"""
The tabulated half of a leaf against the fused one (DESIGN.md §4.3b, §4.3c).

`sweep.five_matrix` walks the tail and applies the objective in one call. The split does the same
work in two: a tabulate that writes `(pone points, dealer points)` and knows nothing of the
objective, the belief or what the public record already paid, and a resolve that reads all three
and never walks anything. The claim is that the two agree **exactly**, which is what lets the
tabulate be built once and reused across boards and iterations.

**Exactly, not approximately.** The split exists to be cheaper, not different: a tolerance here
would hide a model change inside a performance change, which is the one way this could go wrong
without anything failing.

`CRAMPED` carries the weight. Its low limit makes gos dense, and every branch that separates the
split from a naive one -- a mover stranded, an opponent that cannot answer, a reset that hands the
lead back -- is rare at `STANDARD` and common there.
"""
import functools
import random

import numpy as np
import pytest

from version_6.src.jit import line as packing
from version_6.src.jit import awards as tariff
from version_6.src.jit import indexing, play as kernel, sweep
from version_6.src.model import boundary, window
from version_6.src.rules.size import CRAMPED, MINI, NARROW, STANDARD as S

#: a standing start: at board (0, 0) each seat needs the whole target, and every reduced size
#: plays to the same one
NEEDS = (S.target, S.target)

#: no per-class belief: the two-deck kernel (`model/removal.py` supplies one)
NONE = np.zeros(0)


def keys_for(util, state, paid, lines):
    """The two rows one leaf reads: the base it carries, and the base after the go shown."""
    last = int(state[kernel.LAST])
    base = (int(paid[0]), int(paid[1]))
    gone = base if last == tariff.NOBODY else (
        (base[0] + tariff.PER_GO, base[1]) if last == 0 else (base[0], base[1] + tariff.PER_GO))
    return sweep.resolved_lines(util, (base, gone), lines, NEEDS)


@functools.lru_cache(maxsize=None)
def room(size):
    """Everything both paths need, built once per size."""
    tables, five, below = boundary.room_for(size)
    return tables, five, below, tariff.rules_of(size), sweep.scratch_walk(size)


def keyed_over(size, units, walk):
    """
    A line table over just the units a test walks, the tensor to fill, and the reset tensors.

    **Over just those**, because a full sweep is minutes and nothing here needs one: an index
    only has to mean the same thing in the table it was written against. The resets come along
    because the resolve reads them through the same table.
    """
    one, _, _ = sweep.tables_of(size)
    rules = tariff.rules_of(size)
    series = np.zeros((len(units), 2 * size.kept), dtype=np.int64)
    state = np.zeros((len(units), kernel.STATE_SLOTS), dtype=np.int64)
    for at, (ser, st) in enumerate(units):
        series[at], state[at] = ser, st
    lines, longest = boundary.lines_of(size, units=(series, state))
    assert longest <= packing.MOST_AWARDS
    wide = indexing.count(size, indexing.PEGGING, 1)
    alts = np.zeros((2, size.ranks, size.ranks, wide), dtype=np.uint16)
    sweep.tabulate_alt_lines(one, 2 * size.kept, rules, lines, alts, *walk)
    return lines, np.zeros((size.ranks, size.ranks, wide), dtype=np.uint16), alts


def widths(size):
    return tuple(indexing.count(size, indexing.PEGGING, held) for held in (1, 2, 3))


def leaves_holding(size, holds):
    """Every leaf where the seat to move holds `holds` cards, with its public rows."""
    nodes, _ = window.build(size, 5)
    out = []
    for index in window.leaves(nodes):
        node = nodes[index]
        if boundary.held_at(size, node)[node.turn] != holds:
            continue
        series, state = boundary._public(size, node)
        out.append((index, series, state, node.paid))
    return out


@pytest.mark.parametrize('size', (CRAMPED, NARROW, S))
def test_a_tabulated_two_against_one_resolves_to_what_the_fused_kernel_says(size):
    """
    The dominant shape: the mover holds two, and its choice is the only one in the leaf.

    Asserted as equality over whole matrices rather than at sampled cells, because the branches
    that differ are rare -- a stranded row is 3% of positions at `STANDARD` -- and a sampled
    comparison would pass on the 97% that was never in doubt.
    """
    tables, five, below, rules, walk = room(size)
    one, two, three = tables
    small, mid, _ = widths(size)
    util = boundary.affine_utility(size)
    w = boundary.flat_weights(size)[1]
    scores = np.zeros((2, small))
    pool = leaves_holding(size, 2)
    picked = random.Random(0).sample(pool, min(60, len(pool)))
    lines, pairs, alts = keyed_over(size, [(r[1], r[2]) for r in picked], walk)
    for _, series, state, paid in picked:
        want = np.zeros((mid, small))
        got = np.zeros((mid, small))
        sweep.five_matrix(2, one, two, three, series, state, rules, util,
                          paid[0], paid[1], *NEEDS, w, want,
                          np.zeros_like(want), *five, *below)
        sweep.tabulate_lines(one, series, state, rules, lines, pairs, *walk)
        keyed = keys_for(util, state, paid, lines)
        sweep.resolve_21(pairs, alts, one, two, state, rules, keyed, keyed,
                         0, 1, w, got, scores, NONE, -1)
        assert np.array_equal(want, got)


@pytest.mark.parametrize('size', (CRAMPED, NARROW, S))
def test_a_tabulated_one_against_two_resolves_to_what_the_fused_kernel_says(size):
    """
    One card is no choice until the mover cannot lay it, and then the opponent chooses.

    So this shape is mostly belief-free and the few cells that are not are the swapped
    two-against-one problem -- which is why both shapes share one tensor and one resolve.
    """
    tables, five, below, rules, walk = room(size)
    one, two, three = tables
    small, mid, _ = widths(size)
    util = boundary.affine_utility(size)
    w = boundary.flat_weights(size)[1]
    base = np.zeros((small, mid))
    flag = np.zeros((small, mid), dtype=np.bool_)
    work = np.zeros((mid, small))
    scores = np.zeros((2, small))
    pool = leaves_holding(size, 1)
    picked = random.Random(1).sample(pool, min(60, len(pool)))
    turned = []
    for _, series, state, _ in picked:
        flip = state.copy()
        flip[kernel.TURN] = 1 - state[kernel.TURN]
        turned.append((series, flip))
    lines, pairs, alts = keyed_over(size, turned, walk)
    for _, series, state, paid in picked:
        want = np.zeros((small, mid))
        got = np.zeros((small, mid))
        sweep.five_matrix(1, one, two, three, series, state, rules, util,
                          paid[0], paid[1], *NEEDS, w, want,
                          np.zeros_like(want), *five, *below)
        sweep.tabulate_12(one, two, series, state, rules, util, paid[0], paid[1], *NEEDS,
                          base, np.zeros_like(base), flag, five[9],
                          *five[:3], *below)
        swapped = state.copy()
        swapped[kernel.TURN] = 1 - state[kernel.TURN]
        sweep.tabulate_lines(one, series, swapped, rules, lines, pairs, *walk)
        keyed = keys_for(util, swapped, paid, lines)
        sweep.resolve_12(base, base, flag, pairs, alts, one, two, swapped, rules,
                         keyed, keyed, 0, 1, w, got, work, scores, NONE, -1)
        assert np.array_equal(want, got)


def test_the_tabulate_reads_no_objective_and_nothing_already_paid():
    """
    **Why one tabulate serves every board.** The tensor is a score pair, so `W` and the node's
    prefix enter at the resolve; a tabulate that had quietly folded either in would still agree
    with the fused kernel on the board it was built for, and silently not on the next one.

    Held to the strong form: the same tensor, resolved against a board-aware objective, equals the
    fused kernel run with that objective -- so the tensor cannot have been specialised to the
    affine one it was built alongside.
    """
    tables, five, below, rules, walk = room(S)
    one, two, three = tables
    small, mid, _ = widths(S)
    w = boundary.flat_weights(S)[1]
    scores = np.zeros((2, small))

    #: a race to the target from two different board positions: not a function of the difference
    race = np.zeros((128, 128))
    for p in range(128):
        for d in range(128):
            need_p, need_d = max(21 - p, 0), max(11 - d, 0)
            race[p, d] = 1.0 if need_p == 0 else (0.0 if need_d == 0 else need_d / (need_p + need_d))

    pool = [row for row in leaves_holding(S, 2) if row[3] != (0, 0)]
    picked = random.Random(2).sample(pool, 40)
    lines, pairs, alts = keyed_over(S, [(r[1], r[2]) for r in picked], walk)
    moved = 0
    for _, series, state, paid in picked:
        sweep.tabulate_lines(one, series, state, rules, lines, pairs, *walk)
        for util in (boundary.affine_utility(S), race):
            keyed = keys_for(util, state, paid, lines)
            want = np.zeros((mid, small))
            got = np.zeros((mid, small))
            sweep.five_matrix(2, one, two, three, series, state, rules, util,
                              paid[0], paid[1], *NEEDS, w, want,
                              np.zeros_like(want), *five, *below)
            sweep.resolve_21(pairs, alts, one, two, state, rules, keyed, keyed,
                             0, 1, w, got, scores, NONE, -1)
            assert np.array_equal(want, got)
        moved += 1
    assert moved == 40, 'every sampled leaf had a prefix, so none of this was vacuous'


def test_the_reset_tensor_depends_on_the_leader_and_on_nothing_else():
    """
    **Why there are two of these and not one per unit.** A go opens a fresh series -- empty, count
    zero, nobody having laid -- so nothing of the leaf it came from survives but which seat leads.

    Checked by building the reset tensor from scratch and demanding it match the shared one, since
    a per-unit tabulate would agree with it anyway and only the sharing is in question.
    """
    _, _, _, rules, walk = room(S)
    one, _, _ = sweep.tables_of(S)
    wide = indexing.count(S, indexing.PEGGING, 1)

    fresh = np.zeros(2 * S.kept, dtype=np.int64)
    blanks = []
    for mover in (0, 1):
        blank = np.zeros(kernel.STATE_SLOTS, dtype=np.int64)
        blank[kernel.TURN] = mover
        blank[kernel.LAST] = tariff.NOBODY
        blanks.append((fresh, blank))
    lines, _, mine = keyed_over(S, blanks, walk)

    alone = np.zeros((S.ranks, S.ranks, wide), dtype=np.uint16)
    for mover, (_, blank) in enumerate(blanks):
        sweep.tabulate_lines(one, fresh, blank, rules, lines, alone, *walk)
        assert np.array_equal(mine[mover], alone)
    assert not np.array_equal(mine[0], mine[1]), 'and the two leaders genuinely differ'


def test_a_size_that_cannot_reach_a_go_still_agrees():
    """
    `MINI` exercises none of the go branches -- its largest card is worth five against a limit of
    thirty-one -- so it proves the plain path and is run for exactly that reason.
    """
    tables, five, below, rules, walk = room(MINI)
    one, two, three = tables
    small, mid, _ = widths(MINI)
    util = boundary.affine_utility(MINI)
    w = boundary.flat_weights(MINI)[1]
    scores = np.zeros((2, small))
    pool = leaves_holding(MINI, 2)
    assert pool, 'MINI reaches this shape'
    picked = pool[:40]
    lines, pairs, alts = keyed_over(MINI, [(r[1], r[2]) for r in picked], walk)
    for _, series, state, paid in picked:
        want = np.zeros((mid, small))
        got = np.zeros((mid, small))
        sweep.five_matrix(2, one, two, three, series, state, rules, util,
                          paid[0], paid[1], *NEEDS, w, want,
                          np.zeros_like(want), *five, *below)
        sweep.tabulate_lines(one, series, state, rules, lines, pairs, *walk)
        keyed = keys_for(util, state, paid, lines)
        sweep.resolve_21(pairs, alts, one, two, state, rules, keyed, keyed,
                         0, 1, w, got, scores, NONE, -1)
        assert np.array_equal(want, got)


def test_the_table_the_mover_decides_by_and_the_one_it_reports_are_separate():
    """
    **Why the resolve takes two tables** (§4.3a, M12).

    A caller may want a different functional of the *same* play -- how often one outcome happens,
    say -- without disturbing the strategy that produced it. Passed as the objective an indicator
    would make the mover play to maximise that outcome, which measures a different game; passed
    as the report it measures the game actually being played.

    Three claims: the same table twice is today's behaviour, a different report changes the value
    without changing the choice, and the choice really is the objective's.
    """
    tables, five, below, rules, walk = room(S)
    one, two, three = tables
    small, mid, _ = widths(S)
    util = boundary.affine_utility(S)
    w = boundary.flat_weights(S)[1]
    scores = np.zeros((2, small))
    #: a report that is a strictly increasing function of the affine one preserves the ordering
    #: of outcomes but not their values, so a value that moved while the choice did not is
    #: exactly what this is looking for
    bent = np.tanh(util / 8.0)

    pool = [row for row in leaves_holding(S, 2) if row[3] != (0, 0)]
    picked = random.Random(5).sample(pool, 30)
    lines, pairs, alts = keyed_over(S, [(r[1], r[2]) for r in picked], walk)
    moved = 0
    for _, series, state, paid in picked:
        sweep.tabulate_lines(one, series, state, rules, lines, pairs, *walk)
        plain = np.zeros((mid, small))
        twice = np.zeros((mid, small))
        other = np.zeros((mid, small))
        sweep.five_matrix(2, one, two, three, series, state, rules, util,
                          paid[0], paid[1], *NEEDS, w, plain,
                          np.zeros_like(plain), *five, *below)
        keyed = keys_for(util, state, paid, lines)
        sweep.resolve_21(pairs, alts, one, two, state, rules, keyed, keyed,
                         0, 1, w, twice, scores, NONE, -1)
        sweep.resolve_21(pairs, alts, one, two, state, rules, keyed,
                         keys_for(bent, state, paid, lines), 0, 1, w, other, scores, NONE, -1)
        assert np.array_equal(plain, twice), 'the same table twice is the fused kernel'
        #: every reported value is `bent` of a value the affine table also produced, so the line
        #: chosen is unchanged and only what is read off it moved
        assert np.allclose(other, np.tanh(twice / 8.0))
        moved += not np.allclose(other, twice)
    assert moved == 30, 'the report genuinely differs, so this was not vacuous'
