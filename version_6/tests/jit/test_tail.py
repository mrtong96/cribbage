"""
The compiled ply-5/6 walk (M9's kernel half).

**A second implementation, and the tests are what make it safe.** §6.5 is about rules, and the rules
stay in `jit/play.py` where both walks call them -- what differs is the bookkeeping. These hold the
two to the same answers over every holding at the reduced sizes, so a divergence fails rather than
drifts.
"""
import itertools

import numpy as np
import pytest

from version_6.src.jit import awards as tariff, play as kernel, tail
from version_6.src.model import boundary, ply6
from version_6.src.rules import cards
from version_6.src.rules.play import Play
from version_6.src.rules.size import MINI, NARROW, STANDARD as S, TINY

#: higher than any board plus any tail, so these walks play every line out
NEVER = (10_000, 10_000)


def valued(size, play):
    """The kernel's differential: `exact_pair` under a differential table, played all the way out."""
    rules = tariff.rules_of(size)
    out = np.zeros(2, dtype=np.int64)
    tail.exact_pair(play.hands, play.series, play.state, rules,
                    boundary.affine_utility(size), 0, 0, NEVER[0], NEVER[1], out,
                    *tail.scratch_pair(size))
    return int(out[0]) - int(out[1])


@pytest.mark.parametrize('size', [TINY, MINI])
def test_the_kernel_agrees_with_the_python_walk_over_every_holding(size):
    checked = 0
    for pone in itertools.combinations(range(size.deck), 2):
        rest = [card for card in range(size.deck) if card not in pone]
        for dealer in itertools.combinations(rest, 2):
            play = Play(list(pone), list(dealer), size)
            assert valued(size, play) == ply6.exact_value(play.copy()), f'{pone} vs {dealer}'
            checked += 1
    assert checked > 25_000


def test_the_kernel_agrees_where_a_go_is_reachable():
    """NARROW is the only reduced size whose count can strand a seat, so the go path runs here."""
    import random
    rng = random.Random(0)
    for _ in range(300):
        deck = rng.sample(range(NARROW.deck), 2 * NARROW.kept)
        play = Play(deck[:NARROW.kept], deck[NARROW.kept:], NARROW)
        assert valued(NARROW, play) == ply6.exact_value(play.copy())


def test_the_kernel_agrees_at_the_standard_size():
    import random
    rng = random.Random(1)
    for _ in range(200):
        deck = rng.sample(range(S.deck), 8)
        play = Play(deck[:4], deck[4:], S)
        laid = 0
        while laid < 4 and not play.spent:
            play.settle()
            if play.spent:
                break
            legal = play.legal(play.turn)
            if not legal:
                break
            play.lay(rng.choice(legal))
            laid += 1
        assert valued(S, play) == ply6.exact_value(play.copy())


def test_the_kernel_leaves_the_caller_arrays_alone():
    """The walk runs in its own stack, so a pass can evaluate a cell without rebuilding it."""
    play = Play(cards.hand('5C 6C', S), cards.hand('5D 4D', S), S)
    before = (play.hands.copy(), play.series.copy(), play.state.copy())
    valued(S, play)
    assert (play.hands == before[0]).all()
    assert (play.series == before[1]).all()
    assert (play.state == before[2]).all()


def test_the_same_scratch_serves_every_cell_in_a_pass():
    """Allocating per cell is what the python walk spends 46% of its time on."""
    rules = tariff.rules_of(S)
    scratch = tail.scratch_pair(S)
    flat = boundary.affine_utility(S)
    out = np.zeros(2, dtype=np.int64)
    import random
    rng = random.Random(2)
    for _ in range(50):
        deck = rng.sample(range(S.deck), 8)
        play = Play(deck[:4], deck[4:], S)
        tail.exact_pair(play.hands, play.series, play.state, rules, flat,
                        0, 0, NEVER[0], NEVER[1], out, *scratch)
        assert int(out[0]) - int(out[1]) == ply6.exact_value(play.copy())


def by_recursion(size, play, table, base, whole=True):
    """
    Minimax over every line, with `whole` deciding what a comparison is made on.

    The oracle for `exact_pair`: a recursion rather than an explicit stack, and independent
    bookkeeping over the same rules, which is what §6.5 allows. `whole=True` compares siblings on
    the board the line reaches; `whole=False` is the mistake, comparing on the subtree below the
    node and leaving out what the lays above it paid.
    """
    rules = tariff.rules_of(size)
    block = np.zeros((tariff.MAX_AWARDS, 3), dtype=np.int64)
    acts = np.zeros(size.ranks, dtype=np.int64)

    def paid(n):
        got = [0, 0]
        for i in range(n):
            got[int(block[i, tariff.SEAT])] += int(block[i, tariff.POINTS])
        return tuple(got)

    def walk(hands, series, state, run):
        here = paid(kernel.settle(hands, state, rules, block))
        run = (run[0] + here[0], run[1] + here[1])
        if kernel.spent(hands):
            return here
        seat = int(state[kernel.TURN])
        n = kernel.playable_ranks(hands[seat], state[kernel.TOTAL], rules, acts)
        best, mark = None, 0.0
        for rank in [int(acts[i]) for i in range(n)]:
            down = (hands.copy(), series.copy(), state.copy())
            laid = paid(kernel.lay(*down, kernel.slot_of_rank(
                down[0][seat], rank, rules[tariff.SUITS]), rules, block))
            below = walk(*down, (run[0] + laid[0], run[1] + laid[1]))
            got = (laid[0] + below[0], laid[1] + below[1])
            at = run if whole else base
            score = table[at[0] + got[0], at[1] + got[1]]
            if best is None or (score > mark if seat == 0 else score < mark):
                best, mark = got, score
        return (here[0] + best[0], here[1] + best[1])

    return walk(play.hands.copy(), play.series.copy(), play.state.copy(), base)


def a_race(first, second, width=128):
    """A board where each seat races to its own number: not a function of the difference."""
    table = np.zeros((width, width))
    for p in range(width):
        for d in range(width):
            need_p, need_d = max(first - p, 0), max(second - d, 0)
            table[p, d] = 1.0 if need_p == 0 else (
                0.0 if need_d == 0 else need_d / (need_p + need_d))
    return table


@pytest.mark.parametrize('size', [MINI, NARROW])
def test_a_choice_inside_the_walk_is_made_on_the_whole_board_and_not_on_the_subtree(size):
    """
    **A prefix inside the walk is a prefix like any other** (§4.3, §4.3a).

    `exact_pair` compares siblings at every depth, and what it compares has to be the board the
    line reaches -- the lays between the root and that node included. An affine table cannot show
    the difference: a prefix shifts every sibling by the same amount, so it cancels in the
    comparison and the walk reaches the right answer for the wrong reason. A table that reads a
    crossing does not cancel.

    **Three cards a side, because two cannot show it.** The first comparison is made at the root,
    where the running board *is* the base and the two readings agree; the mistake needs a scoring
    lay between the root and the choice, which needs a choice below a choice. `_rows30`'s mover
    holds three against none and so reaches exactly that.

    Held against both readings, not just the right one: the wrong comparison has to actually pick
    a different line somewhere, or this would pass on a walk that never had the chance to be
    wrong.
    """
    import random
    rng = random.Random(7)
    rules = tariff.rules_of(size)
    scratch = tail.scratch_pair(size)
    out = np.zeros(2, dtype=np.int64)
    base = (19, 9)
    race = a_race(21, 11)
    flat = np.subtract.outer(np.arange(128), np.arange(128)).astype(float)

    parted = 0
    for _ in range(300):
        deck = rng.sample(range(size.deck), 6)
        play = Play(deck[:3], deck[3:], size)
        for table in (flat, race):
            want = by_recursion(size, play, table, base)
            tail.exact_pair(play.hands, play.series, play.state, rules, table,
                            base[0], base[1], *NEVER, out, *scratch)
            assert tuple(int(x) for x in out) == want, f'{deck} under a race: {table is race}'
        parted += by_recursion(size, play, race, base, whole=False) != \
            by_recursion(size, play, race, base)
    assert parted > 0, 'comparing on the subtree alone picks another line somewhere'


@pytest.mark.parametrize('size', [TINY, MINI, S])
def test_the_scratch_is_shaped_by_the_walk_that_reads_it(size):
    """
    **`scratch_pair` was rebuilt by inference** after being deleted beside `exact_value`, which
    was adjacent to it in the file. Its shapes were recovered from how `exact_pair` indexes them,
    and that inference is pinned here rather than left to read right.

    The three `(depth, 2)` blocks are the ones worth stating: a second axis of two is a **pair**,
    what each seat earned, and a block that had widened would be carrying a board the walk keeps
    somewhere else.
    """
    hands, series, state, acts, block, gained, banked, best, mark = tail.scratch_pair(size)
    deep = 2 * size.kept + 1
    assert hands.shape == (deep, 2, size.kept)
    assert series.shape == (deep, 2 * size.kept)
    assert state.shape == (deep, kernel.STATE_SLOTS)
    assert acts.shape == (deep, size.ranks)
    assert block.shape == (deep, tariff.MAX_AWARDS, 3)
    for one in (gained, banked, best):
        assert one.shape == (deep, 2), 'a pair is two seats and does not widen'
    assert mark.shape == (deep,)
    assert mark.dtype == np.float64, 'a utility, where the pairs beside it are points'
    for one in (hands, series, state, acts, block, gained, banked, best):
        assert one.dtype == np.int64


@pytest.mark.parametrize('size', [TINY, MINI])
def test_the_deepest_level_the_scratch_allocates_is_one_a_root_walk_reaches(size):
    """
    **That `2 * kept + 1` is exact rather than merely large enough**, which the arithmetic cannot
    say on its own: a stack twice the size would pass every other test in this file, and so would
    one row too few until some walk happened to want it.

    A lay writes `depth + 1` before stepping into it, so a walk entered at the **root** fills
    every row and stops. That entry is the oracle's (§4.3m) and not the tabulate's, which starts
    three rows from the bottom and is why the deep rows go unexercised by the hot path. The stack
    goes in on a sentinel, so a row nothing wrote is visible rather than indistinguishable from
    one written with zeros.
    """
    rules = tariff.rules_of(size)
    scratch = list(tail.scratch_pair(size))
    scratch[0] = np.full(scratch[0].shape, -99, dtype=np.int64)
    play = Play(list(range(size.kept)), [card + size.kept for card in range(size.kept)], size)
    out = np.zeros(2, dtype=np.int64)
    tail.exact_pair(play.hands, play.series, play.state, rules, boundary.affine_utility(size),
                    0, 0, NEVER[0], NEVER[1], out, *scratch)

    reached = [at for at in range(scratch[0].shape[0]) if (scratch[0][at] != -99).any()]
    assert reached == list(range(2 * size.kept + 1)), \
        f'{size.ranks}x{size.suits}: rows {reached} of {scratch[0].shape[0]} were used'
