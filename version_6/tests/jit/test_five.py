"""
The ply-5 seam (DESIGN.md §4.1a).

Three cards remain at a ply-5 leaf, so **at most one seat ever has a choice** -- which is the whole
reason the window moved a ply deeper. The tail is a decision problem given the belief, not a game,
so there is no mixing to find and nothing to iterate.

It also means **the belief is always over a single card**. Whoever chooses is guessing at one
opponent card and never at a holding, so `w_one` is the only distribution these kernels take. That
is asserted here rather than left as a comment, because it is what makes the five-ply tail cheap.

Checked against `model/ply5.py` with the same weights on both sides, as the ply-4 kernels were, and
over the count bands that reach each branch -- in particular the stranded mover, where a go resets
the count and hands the lead back, which is the only recursion in any of these.
"""
import collections

import numpy as np
import pytest

from version_6.src.jit import awards as tariff
from version_6.src.jit import play as kernel
from version_6.src.jit import sweep, tail
from version_6.src.model import belief, boundary, decision, ply5, ply6, window
from version_6.src.rules.play import Play
from version_6.src.rules.seats import Seat
from version_6.src.rules.size import STANDARD as S

RULES = tariff.rules_of(S)
ONE, TWO, THREE = sweep.tables_of(S)
BY_HELD = {1: ONE, 2: TWO, 3: THREE}
SEATS = (Seat.PONE, Seat.DEALER)


@pytest.fixture(scope='module')
def five():
    nodes, _ = window.build(S, 5)
    groups = collections.defaultdict(list)
    for index in window.leaves(nodes):
        node = nodes[index]
        groups[S.kept - len(node.laid[node.turn])].append(index)
    return nodes, groups, sweep.scratch_five(S), tail.scratch_pair(S)


def held_for(ranks, base, step):
    out, seen = [], {}
    for rank in ranks:
        k = seen.get(int(rank), 0)
        seen[int(rank)] = k + 1
        out.append(int(rank) * S.suits + base + step * k)
    return tuple(out)


def matrix_of(node, holds, w_one, scratch, tscratch, utility=None):
    """The kernel's answer, in utility, with the node's own prefix folded in."""
    series = np.zeros(2 * S.kept, dtype=np.int64)
    series[:len(node.series)] = np.asarray(node.series, dtype=np.int64)
    state = np.zeros(kernel.STATE_SLOTS, dtype=np.int64)
    state[kernel.TOTAL] = node.count
    state[kernel.SERIES_N] = len(node.series)
    state[kernel.TURN] = node.turn
    state[kernel.LAST] = node.last
    away = S.kept - len(node.laid[1 - node.turn])
    out = np.zeros((BY_HELD[holds].shape[0], BY_HELD[away].shape[0] if away else 1),
                   dtype=np.float64)
    table = boundary.affine_utility(S) if utility is None else utility
    sweep.five_matrix(holds, ONE, TWO, THREE, series, state, RULES, table,
                      node.paid[0], node.paid[1], S.target, S.target, w_one, out,
                      np.zeros_like(out), *scratch, *tscratch)
    return out


def python_cells(node, holds, rows, w_one, utility=None):
    """
    The same cells through `model/ply5.py`, under the same one-card weights.

    **The second derivation, and now it speaks the kernel's language.** It used to answer in
    points, so an affine table could be compared cell for cell and a bending one could not be
    compared at all -- which left `five_matrix`'s curved behaviour checked against nothing but
    itself. The readable path carries the pair and reads the objective at the board it ends on,
    exactly as the kernel does, so the same comparison now works under any table.

    It shares the **stopping rule** with the kernel, through `jit/hand.walk`, and nothing else:
    the search is a Python recursion against an explicit-stack walk, and the rollout is driven by
    `decision.Policy` rather than assembled as a matrix.
    """
    byhold = {0: np.ones(1), 1: w_one, 2: np.ones(TWO.shape[0]), 3: np.ones(THREE.shape[0])}
    source = lambda st: belief.over_classes(        # noqa: E731 - one expression, read in place
        st, st.opponent_cards, weights=byhold[st.opponent_cards], name=('fixed', st.opponent_cards))
    needs = (S.target, S.target)
    six = decision.Policy(ply6.below_under(utility, needs), source)
    five = decision.Policy(ply5.below_for(six, utility, needs), source)
    away = S.kept - len(node.laid[1 - node.turn])
    mine_tab = BY_HELD[holds]
    theirs_tab = BY_HELD[away] if away else None
    turn, last = SEATS[node.turn], (None if node.last < 0 else SEATS[node.last])
    got = {}
    for p in rows:
        for d in range(theirs_tab.shape[0] if theirs_tab is not None else 1):
            mine = held_for(mine_tab[p], 0, 1)
            theirs = held_for(theirs_tab[d], S.suits - 1, -1) if theirs_tab is not None else ()
            kept = (mine, theirs) if turn is Seat.PONE else (theirs, mine)
            live = Play.resume(kept[0], kept[1], S, laid=node.series, turn=turn, last=last)
            #: the node's own prefix is the board the rollout starts from, which is what
            #: `base0`/`base1` are to the kernel -- a window carries no board of its own (§4.3b)
            context = ply5.Context(kept=kept, starter=None, board=tuple(node.paid))
            got[(p, d)] = ply5.rolled(live, context, six, five, utility, needs)[1]
    return got


def test_a_ply_five_leaf_never_has_both_seats_choosing(five):
    """
    **Why the window ends here.** Three cards cannot be split so that each seat holds two, so one
    of them always has at most one card and therefore no choice. That is what makes the tail a
    decision problem and removes the signalling game a ply-4 boundary has.
    """
    nodes, groups, _, _ = five
    assert set(groups) == {1, 2, 3}
    for holds, pool in groups.items():
        for index in pool[:200]:
            node = nodes[index]
            away = S.kept - len(node.laid[1 - node.turn])
            assert holds + away == 3
            assert min(holds, away) <= 1, 'one seat holds at most one card, so it never chooses'


def test_the_shapes_are_the_ones_measured(five):
    """Pinned, because the kernel dispatches on them and a fourth would fall through silently."""
    _, groups, _, _ = five
    assert {holds: len(pool) for holds, pool in sorted(groups.items())} == {
        1: 79_338, 2: 578_251, 3: 14_832}


@pytest.mark.parametrize('holds', [1, 2, 3])
def test_each_shape_agrees_with_the_python_model(five, holds):
    """Same weights on both sides, over stranded rows and free ones alike."""
    nodes, groups, scratch, tscratch = five
    rng = np.random.default_rng(holds)
    for index in rng.choice(groups[holds], 2, replace=False):
        node = nodes[index]
        w_one = np.array([rng.random() + 0.05 for _ in range(ONE.shape[0])])
        got = matrix_of(node, holds, w_one, scratch, tscratch)
        table = BY_HELD[holds]
        stuck = [p for p in range(table.shape[0])
                 if not any(kernel.fits(node.count, int(r), RULES) for r in table[p])]
        free = [p for p in range(table.shape[0]) if p not in set(stuck)]
        for (p, d), want in python_cells(node, holds, stuck[:2] + free[:2], w_one).items():
            assert int(got[p, d]) == int(want), \
                f'holds {holds} count {node.count} ({p},{d})'


def test_a_stranded_mover_at_a_high_count_agrees(five):
    """
    The only recursion in these kernels. A mover with no legal card passes; if the opponent cannot
    answer either, the go resets the count and the lead comes back -- which is the same problem at
    a fresh series, and the one branch that is not settled by a forced walk.
    """
    nodes, groups, scratch, tscratch = five
    rng = np.random.default_rng(99)
    pool = [i for i in groups[2] if nodes[i].count >= 24]
    assert pool, 'the window has high-count two-card leaves'
    seen = 0
    for index in rng.choice(pool, 3, replace=False):
        node = nodes[index]
        w_one = np.array([rng.random() + 0.05 for _ in range(ONE.shape[0])])
        got = matrix_of(node, 2, w_one, scratch, tscratch)
        stuck = [p for p in range(TWO.shape[0])
                 if not any(kernel.fits(node.count, int(r), RULES) for r in TWO[p])]
        seen += len(stuck[:3])
        for (p, d), want in python_cells(node, 2, stuck[:3], w_one).items():
            assert int(got[p, d]) == int(want), \
                f'stranded row {p} at count {node.count}'
    assert seen >= 5, 'and stranded rows were actually reached'


def test_the_one_card_belief_is_read(five):
    """A kernel that ignored the weights would pass every agreement test run at uniform."""
    nodes, groups, scratch, tscratch = five
    node = nodes[next(i for i in groups[2] if nodes[i].count <= 10)]
    flat = matrix_of(node, 2, np.ones(ONE.shape[0]), scratch, tscratch).copy()
    skewed = np.ones(ONE.shape[0])
    skewed[:4] = 30.0
    assert not np.array_equal(flat, matrix_of(node, 2, skewed, scratch, tscratch))


def test_the_scratch_serves_one_leaf_after_another(five):
    """Allocated once a pass, so a stale entry would show as a wrong second leaf."""
    nodes, groups, scratch, tscratch = five
    first, second = nodes[groups[2][0]], nodes[groups[1][0]]
    w_one = np.ones(ONE.shape[0])
    once = matrix_of(first, 2, w_one, scratch, tscratch).copy()
    matrix_of(second, 1, w_one, scratch, tscratch)
    assert np.array_equal(once, matrix_of(first, 2, w_one, scratch, tscratch))


def test_an_affine_objective_is_the_point_differential_plus_what_was_already_paid(five):
    """
    **What the affine table means**, stated rather than inferred from a passing comparison.

    The kernel answers in utility over the hand's *whole* pegging, so an affine objective returns
    the tail's differential plus the differential the public record had already paid on the way to
    this leaf. A caller that forgot the prefix would see every value shifted by a constant per
    node, which no single-leaf test would catch.
    """
    nodes, groups, scratch, tscratch = five
    node = nodes[next(i for i in groups[2] if nodes[i].paid != (0, 0))]
    ahead = node.paid[0] - node.paid[1]
    assert ahead != 0, 'a leaf where the prefix actually matters'
    w_one = np.ones(ONE.shape[0])
    got = matrix_of(node, 2, w_one, scratch, tscratch)
    cells = python_cells(node, 2, [0, 45, 90], w_one)
    for (p, d), want in cells.items():
        assert int(got[p, d]) == int(want)
    #: and the prefix really is inside both, rather than absent from both
    assert any(int(one) != 0 for one in cells.values())
    assert all(int(one) - ahead != int(one) for one in cells.values())


def bent(scale: float = 4.0) -> np.ndarray:
    """
    A table that saturates, the way a win probability does near the target.

    **Not a function of the differential**, which a plain `tanh(p - d)` would be -- and a monotone
    remap of the affine table is read correctly by an implementation that never looks at the board
    at all, so it tests nothing the affine case did not. The second term reads `p + d`, so two
    outcomes paying the same difference from different totals are worth different amounts, which
    is the property §4.3a is about.
    """
    width = boundary.affine_utility(S).shape[0]
    pone = np.arange(width)[:, None]
    dealer = np.arange(width)[None, :]
    return ((np.tanh((pone - dealer) / scale)
             + 0.35 * np.tanh((pone + dealer - 24) / 9.0)) / 1.35).astype(np.float64)


def test_a_non_affine_objective_is_read_the_same_way(five):
    """
    §4.3's requirement: no component may refuse a non-affine objective.

    A table that is not a difference of points -- here one that saturates, as a win probability
    does near the target -- has to produce a different matrix, or the objective is being ignored.
    """
    nodes, groups, scratch, tscratch = five
    node = nodes[groups[2][0]]
    w_one = np.ones(ONE.shape[0])
    flat = matrix_of(node, 2, w_one, scratch, tscratch).copy()
    squashed = bent()
    got = matrix_of(node, 2, w_one, scratch, tscratch, utility=squashed)
    assert not np.allclose(flat, got)
    assert np.abs(got).max() <= 1.0, 'and it really is the table being read'

    #: **the table has to separate outcomes the differential cannot**, or this passes for a kernel
    #: that never looks at the board: a monotone remap of `p - d` is read correctly by one that
    #: maximises points and converts at the end, which is exactly the component §4.3 forbids
    width = squashed.shape[0]
    pone, dealer = np.meshgrid(np.arange(width), np.arange(width), indexing='ij')
    spread = {}
    for value, gap in zip(squashed[:40, :40].ravel(), (pone - dealer)[:40, :40].ravel()):
        spread.setdefault(int(gap), []).append(float(value))
    assert any(max(seen) - min(seen) > 1e-6 for seen in spread.values()), \
        'two boards with one differential are worth different amounts under this table'


def test_a_non_affine_objective_agrees_with_the_readable_model_too(five):
    """
    **The check the curved path did not have**, and the reason `model/ply5.py` carries a pair.

    The affine case was held cell for cell against a second derivation while the curved case was
    held against "different from affine, and inside the table's range" -- which every wrong
    implementation that reads the table at all would also pass. version_5 §16.3's lesson is that a
    criterion comparing two of your own components can be passed by a shared mistake; a criterion
    comparing a component to *nothing* cannot even do that.

    The two share the stopping rule (`jit/hand.walk`) and nothing else: the kernel settles the
    mover's lay inside an explicit-stack walk and assembles a matrix, the model recurses in Python
    and rolls out under `decision.Policy`. So agreeing to the last bit on a table that bends is
    the statement that both read the objective at the same place and pick on it.
    """
    nodes, groups, scratch, tscratch = five
    node = nodes[next(i for i in groups[2] if nodes[i].paid != (0, 0))]
    w_one = np.ones(ONE.shape[0])
    squashed = bent()
    got = matrix_of(node, 2, w_one, scratch, tscratch, utility=squashed)
    cells = python_cells(node, 2, [0, 45, 90], w_one, utility=squashed)
    for (p, d), want in cells.items():
        assert got[p, d] == pytest.approx(want, abs=1e-12), f'curved cell ({p},{d})'
    #: and it is a real comparison rather than a rescaled one: the curved cells are not an
    #: affine image of the plain ones, so a kernel that read points and converted afterwards
    #: could not have produced them
    plain = matrix_of(node, 2, w_one, scratch, tscratch)
    x = np.array([float(plain[cell]) for cell in cells])
    y = np.array([float(got[cell]) for cell in cells])
    fit = np.polyfit(x, y, 1)
    assert np.abs(y - np.polyval(fit, x)).max() > 1e-6, \
        'a straight line through these would mean the objective never entered the walk'


def test_a_crossing_objective_cuts_the_line_where_the_readable_model_does(five):
    """
    The sharpest case for a shared stopping rule: a board where the tail can end the hand.

    Near the target a line stops at the first award that crosses and the rest is never earned, so
    where the kernel cuts and where the readable walk cuts have to be the same place. They reach
    that decision through one function (`jit/hand.walk`) by design -- what this pins is that both
    are *calling* it with the same board, which sharing the rule does not by itself guarantee.
    """
    nodes, groups, scratch, tscratch = five
    node = nodes[next(i for i in groups[2] if nodes[i].paid != (0, 0))]
    w_one = np.ones(ONE.shape[0])
    #: a table that reports only who is out, so any award counted after a crossing shows up
    width = boundary.affine_utility(S).shape[0]
    done = np.zeros((width, width))
    need = (6, 6)
    done[need[0]:, :] = 1.0
    done[:, need[1]:] = -1.0

    out = np.zeros((TWO.shape[0], ONE.shape[0]), dtype=np.float64)
    series = np.zeros(2 * S.kept, dtype=np.int64)
    series[:len(node.series)] = np.asarray(node.series, dtype=np.int64)
    state = np.zeros(kernel.STATE_SLOTS, dtype=np.int64)
    state[kernel.TOTAL] = node.count
    state[kernel.SERIES_N] = len(node.series)
    state[kernel.TURN] = node.turn
    state[kernel.LAST] = node.last
    sweep.five_matrix(2, ONE, TWO, THREE, series, state, RULES, done,
                      node.paid[0], node.paid[1], need[0], need[1], w_one, out,
                      np.zeros_like(out), *scratch, *tscratch)

    cells = python_cells(node, 2, [0, 45, 90], w_one, utility=done)
    for (p, d), want in cells.items():
        assert out[p, d] == pytest.approx(want, abs=1e-12), f'crossing cell ({p},{d})'
    assert any(abs(float(one)) > 0.0 for one in cells.values()), \
        'the board is near enough that the tail really does end hands'
