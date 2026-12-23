"""
The tabulated tensor as award **sequences** rather than score pairs (DESIGN.md §4.3c, §5.3).

A forced tail pays its awards in an order, and summing them throws that order away. Two things
need it back. A hand near the target is decided by who crossed *first*, which a sum cannot say;
and a hand stops the moment somebody crosses, so what the tail pays at all depends on the board
-- which a `paid`-free tabulate cannot apply to a sum, because it does not know the board.

So the tensor holds an index into a shared table of the distinct lines, and the board enters at
`resolved_lines` where it always did. These hold that to two claims: with a target nothing
reaches, the line path and the pair path are the **same numbers**; with one that bites, they are
deliberately not.
"""
import random

import numpy as np
import pytest

from version_6.src.jit import line as packing
from version_6.src.jit import awards as tariff
from version_6.src.jit import indexing, play as kernel, sweep
from version_6.src.model import boundary, window
from version_6.src.rules.size import CRAMPED, MINI, NARROW

#: higher than any board plus any tail, so no line is ever cut short by it
NEVER = (10_000, 10_000)


def slice_of(size, many=40, seed=0):
    """A few of the window's units, which is all a mechanism test needs to walk."""
    series, state = boundary.units_of(size)
    rng = random.Random(seed)
    pick = rng.sample(range(series.shape[0]), min(many, series.shape[0]))
    return series[pick], state[pick]


def table_for(size, series, state):
    """The line table over those units and the two resets, through the code that builds it."""
    return boundary.lines_of(size, units=(series, state))


@pytest.mark.parametrize('size', (MINI, CRAMPED, NARROW))
def test_every_line_the_tabulate_writes_has_an_entry_behind_it(size):
    """
    An index with nothing behind it reads off the end of the resolve's row.

    `find_line` returns -1 when a key is missing, and -1 into a row is the last column: a wrong
    number rather than a crash, and one no downstream check could tell from a right one. So the
    table has to be swept from the same walk the tabulate makes, over the same cells -- the ones
    the deck cannot deal included, since the tabulate writes an index for those too.
    """
    series, state = slice_of(size)
    lines, longest = table_for(size, series, state)
    one, _, _ = sweep.tables_of(size)
    rules = tariff.rules_of(size)
    wide = indexing.count(size, indexing.PEGGING, 1)
    walk = sweep.scratch_walk(size)
    out = np.zeros((size.ranks, size.ranks, wide), dtype=np.int64)
    for at in range(series.shape[0]):
        sweep.tabulate_lines(one, series[at], state[at], rules, lines, out, *walk)
        assert out.min() >= 0, f'unit {at} wrote an index the table has no line for'
    assert longest <= packing.MOST_AWARDS, f'a line earned {longest} awards past the cap'
    assert len(lines) < 65_536, 'an index has to fit the uint16 the score pair took'


@pytest.mark.parametrize('size', (MINI, CRAMPED, NARROW))
def test_a_line_left_uncut_is_the_score_pair_it_replaced(size):
    """
    **The switch-over is not a model change**, and this is what says so.

    An order carries strictly more than the sum of its awards, so with no crossing to apply it
    has to collapse back onto exactly what the summed pair gave: `W` read at the board plus each
    seat's total. Held over every line in the table, against a board-aware objective as well as
    an affine one, because an affine table would agree under a good deal less than equality.

    `tests/jit/test_split.py` makes the same claim one level up, holding the whole resolve to the
    fused kernel. This one pins the table itself, so a failure says which of the two moved.
    """
    series, state = slice_of(size)
    lines, _ = table_for(size, series, state)
    flat = boundary.affine_utility(size)
    race = np.zeros((128, 128))
    for p in range(128):
        for d in range(128):
            need_p, need_d = max(21 - p, 0), max(11 - d, 0)
            race[p, d] = 1.0 if need_p == 0 else (
                0.0 if need_d == 0 else need_d / (need_p + need_d))

    boards = ((0, 0), (7, 4), (19, 9))
    for table in (flat, race):
        rows = sweep.resolved_lines(table, boards, lines, NEVER)
        for slot, (base0, base1) in enumerate(boards):
            for at in range(len(lines)):
                got0, got1 = base0, base1
                key = int(lines[at])
                while key:
                    award = key & 255
                    key >>= packing.LINE_BITS
                    if award >> 7 == 0:
                        got0 += award & 127
                    else:
                        got1 += award & 127
                assert rows[slot, at] == table[got0, got1]


def test_a_board_the_line_can_reach_cuts_it_short():
    """
    **What the order buys**, stated as a difference rather than as an agreement.

    A hand ends the instant a seat reaches the target and the rest of the play never happens, so
    a tail walked from a board near the target pays less than the same tail summed. A score pair
    cannot express that at all: where it would be cut depends on the board, and the pair was
    built without one.

    **A board at nothing scored is cut too**, which is worth saying because it looks wrong: the
    enumeration carries public lines the deck cannot deal, and eight cards of one rank pay far
    past 21 from a standing start. Those cells are computed and never read (§4.4a), so what the
    truncation does to them does not matter -- but it does mean "far from the target" is not the
    same as "cannot cross".
    """
    size = CRAMPED
    series, state = slice_of(size)
    lines, _ = table_for(size, series, state)
    flat = boundary.affine_utility(size)
    near, far = (18, 17), (0, 0)
    needs = (21, 21)

    whole = sweep.resolved_lines(flat, (near, far), lines, NEVER)
    short = sweep.resolved_lines(flat, (near, far), lines, needs)
    cut = [np.flatnonzero(whole[at] != short[at]) for at in (0, 1)]
    assert len(cut[0]) > len(cut[1]) > 0, 'the nearer board is cut more often, and both are cut'

    for at in cut[0]:
        pone, dealer = near
        key = int(lines[at])
        while key:
            award = key & 255
            key >>= packing.LINE_BITS
            if award >> 7 == 0:
                pone += award & 127
            else:
                dealer += award & 127
            if pone >= needs[0] or dealer >= needs[1]:
                break
        assert pone >= needs[0] or dealer >= needs[1], 'a line only differs because it crossed'
        assert short[0, at] == flat[pone, dealer]


def test_the_two_seats_are_not_the_same_distance_from_the_target():
    """
    **The threshold is a pair, and `needs_at` is why** (§4.3b, §4.3i).

    A window is built without a board, so `paid` counts the points scored inside it from zero and
    the board can only enter as a shift of `W`'s indices. The two seats are shifted by different
    amounts, so one threshold is right for at most one of them -- and a solve at 110-60 would cut
    the trailing seat's lines as though it were about to win.

    Asserted by exchanging the two: if a single number could serve, swapping them would be a
    no-op. Also asserted at a standing start, where the two coincide, because that is the one
    board on which the old scalar was right and so the one that would not have caught this.
    """
    size = CRAMPED
    series, state = slice_of(size)
    lines, _ = table_for(size, series, state)
    flat = boundary.affine_utility(size)
    board = (0, 0)

    ahead = sweep.resolved_lines(flat, (board,), lines, (21, 11))
    behind = sweep.resolved_lines(flat, (board,), lines, (11, 21))
    assert not np.array_equal(ahead, behind), 'which seat is close changes where lines are cut'

    level = sweep.resolved_lines(flat, (board,), lines, (16, 16))
    assert not np.array_equal(level, ahead) and not np.array_equal(level, behind)

    #: and `needs_at` says a standing start is the symmetric case, which is the whole of what a
    #: single target could ever have meant
    assert boundary.needs_at(size) == (size.target, size.target)
    assert boundary.needs_at(size, (110, 60)) == (size.target - 110, size.target - 60)


def test_the_order_survives_the_packing():
    """
    A line is the awards in the order they were earned, which is the one thing it has to keep.

    Checked against `window`'s own leaves rather than a constructed key: walk a unit, unpack what
    was stored, and hold it to the pair the sum path reports. The totals agreeing is necessary
    and not sufficient -- two orders sum alike -- so this also asserts that some unit produced
    two different lines with the *same* pair, which is the case a pair cannot tell apart.
    """
    size = CRAMPED
    series, state = slice_of(size, many=120)
    one, _, _ = sweep.tables_of(size)
    rules = tariff.rules_of(size)
    walk = sweep.scratch_walk(size)
    small = indexing.count(size, indexing.PEGGING, 1)
    got = np.zeros(2, dtype=np.int64)

    by_pair = {}
    for at in range(series.shape[0]):
        mover = int(state[at, kernel.TURN])
        for first in range(size.ranks):
            for second in range(size.ranks):
                for d in range(small):
                    key = sweep._forced(mover, first, second, one[d], series[at], state[at],
                                        rules, *walk)
                    packing.walked(key, 0, 0, *NEVER, *packing.walk_room(), got)
                    held = [0, 0]
                    rest = int(key)
                    while rest:
                        award = rest & 255
                        rest >>= packing.LINE_BITS
                        held[award >> 7] += award & 127
                    assert held == [int(got[0]), int(got[1])], 'unpacking is the sum'
                    by_pair.setdefault((int(got[0]), int(got[1])), set()).add(int(key))

    shared = {k: v for k, v in by_pair.items() if len(v) > 1}
    assert shared, 'some pair is reached by two different orders, which is why order is kept'


def test_a_window_that_renumbers_does_not_move_a_line():
    """
    The table is keyed to the enumeration, and this is the part of that claim worth holding.

    A line is the awards themselves, so the same tail produces the same key whatever order the
    window happens to number its units in. What *does* move with the enumeration is the index,
    because the table is the sorted set of whatever was swept -- which is why a stored table is
    keyed to the window and not shared across one.
    """
    size = MINI
    series, state = slice_of(size, many=30, seed=1)
    lines, _ = table_for(size, series, state)
    order = np.arange(series.shape[0])[::-1]
    shuffled, _ = table_for(size, series[order], state[order])
    assert np.array_equal(lines, shuffled), 'the set of lines does not depend on unit order'

    fewer, _ = table_for(size, series[:10], state[:10])
    assert set(fewer.tolist()) <= set(lines.tolist()), 'fewer units sweep a subset'
