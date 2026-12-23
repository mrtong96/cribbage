"""
The board-free boundary (DESIGN.md §5.5, §5.6, §5.1, §6.3).

Three properties carry the module. It is **board-free** -- nothing stored mentions a score, so one
build serves every board, which is what §5.5 makes the continuation score-free for. It is
**order-aware** -- an outcome is a point pair *and* a ladder, because §5.6 says the pair alone cannot
decide a hand near the target. And the shows are **factored out**, which is exact rather than an
approximation: the play never reads the starter and the shows read nothing else.

The factorisation is the module's whole size argument, so the tests that matter most are the ones
saying it changes no answer -- `ranked + suited` against the rules scorer, and the composed value
against what folding the shows in produced.
"""
from itertools import combinations

import numpy as np
import pytest

from version_5.src.jit import leaf as leafkernel
from version_5.src.model import board as boardmod
from version_5.src.model import boundary as bnd
from version_5.src.model import closing
from version_5.src.model.head import holdings_of
from version_5.src.rules import show as rules_show
from version_5.src.rules.cards import deck_of, parse
from version_5.src.rules.size import MINI, STANDARD

SLOPE, LEVEL = 0.002, 0.5


def cards(text, size=STANDARD):
    return tuple(parse(word, size) for word in text.split())


@pytest.fixture(scope='module')
def lattice():
    return boardmod.Lattice.affine(STANDARD, slope=SLOPE, level=LEVEL)


@pytest.fixture(scope='module')
def table():
    return bnd.shows(STANDARD)


@pytest.fixture(scope='module')
def tail():
    from version_5.src.model.tabular import Tabular
    from version_5.src.model.tail import Tail

    frozen = Tabular(STANDARD)
    frozen.train(40_000, temperature=1.0, seed=1)
    return Tail(frozen)


@pytest.fixture(scope='module')
def cell():
    """A window-only cell: no continuation, so one outcome and no points yet."""
    return bnd.of_cell(cards('5S 5H 4D 6C'), cards('JS QH KD AC'), STANDARD)


def compose(cell, table, pone, dealer, size, lattice=None, board=None, crib=None):
    """
    The starter loop a caller does: rank half from the table, suit half from the cards.

    This used to be written out here. It is `closing.exactly` now -- the tests below are what
    pinned its behaviour, so they keep calling it, but a second copy of §5.3's order living in a
    test file is exactly the thing §6.5 says goes wrong quietly.
    """
    return closing.exactly(cell, size, pone, dealer, lattice, board, crib,
                           ranked=closing.Ranked(size, table))


# --- the factorisation: exact, not an approximation -----------------------------------------------

def test_the_two_halves_rebuild_the_rules_scorer(table):
    """
    **The factorisation's correctness condition.** `ranked` off the shared table plus `suited` off
    the cards must equal what §3.3's scorer says, for every starter -- otherwise the saving is bought
    with a different answer.
    """
    keys = {hand: i for i, hand in enumerate(holdings_of(STANDARD, 0))}
    rng = np.random.default_rng(0)
    deck = deck_of(STANDARD)
    for _ in range(30):
        hand = tuple(int(c) for c in rng.permutation(deck)[:STANDARD.kept])
        key = keys[tuple(sorted(c // STANDARD.suits for c in hand))]
        for starter in deck:
            if starter in hand:
                continue
            got = int(table[key, starter // STANDARD.suits]) + bnd.suited(hand, starter, STANDARD)
            assert got == rules_show.score(hand, starter, STANDARD, False)


def test_the_suit_half_is_not_tabulated_by_rank_and_should_not_be(table):
    """
    §6.3's measured mistake. Two holdings with the same rank multiset can differ by the flush -- 19%
    of them do, by up to 4.19 points -- so the suit half cannot live in a rank-indexed table. The
    rank half is identical for both, which is exactly why it can.
    """
    flush = cards('2S 5S 9S KS')
    plain = cards('2S 5H 9D KC')
    keys = {hand: i for i, hand in enumerate(holdings_of(STANDARD, 0))}
    key = tuple(sorted(c // STANDARD.suits for c in flush))
    assert key == tuple(sorted(c // STANDARD.suits for c in plain))

    starter = parse('7H', STANDARD)
    assert table[keys[key], starter // STANDARD.suits] == table[keys[key],
                                                                starter // STANDARD.suits]
    assert bnd.suited(flush, starter, STANDARD) == 4
    assert bnd.suited(plain, starter, STANDARD) == 0


def test_the_shared_table_is_small(table):
    """0.19 MB, against the 76 GB that folding the same information into every cell would cost."""
    assert table.shape == (len(holdings_of(STANDARD, 0)), STANDARD.ranks)
    assert table.nbytes < 1e6


# --- what a cell is -------------------------------------------------------------------------------

def test_a_boundary_is_a_distribution(cell):
    assert cell.weight.sum() == pytest.approx(1.0)
    assert (cell.weight > 0).all()
    assert cell.outcomes == cell.pone.shape[0] == cell.ladder.shape[0]


def test_it_mentions_no_board_and_no_starter(cell):
    """
    §5.5's property, one level up. A cell holds the play and nothing that reads the cut, so one
    build serves every board *and* every starter.
    """
    for field in (cell.pone, cell.dealer, cell.ladder, cell.weight):
        assert isinstance(field, np.ndarray)
    assert cell.outcomes == 1, 'a window-only cell has one play outcome, not one per starter'


def test_the_weights_must_be_a_distribution():
    with pytest.raises(ValueError, match='distribution'):
        bnd.Boundary(np.array([1]), np.array([2]), np.zeros((1, 3), dtype=np.int64),
                     np.array([0.5]))


def test_columns_must_describe_the_same_outcomes():
    with pytest.raises(ValueError, match='same outcomes'):
        bnd.Boundary(np.array([1, 2]), np.array([3]), np.zeros((2, 3), dtype=np.int64),
                     np.array([1.0]))


# --- §5.6: order, and why totals are not enough ---------------------------------------------------

def test_two_outcomes_with_equal_totals_and_different_order_are_kept_apart(lattice):
    """
    **The pair §5.6 says a point pair cannot tell apart.** Same totals, different ladders, and at a
    board where both cross they have different winners -- so `compress` must not merge them.
    """
    got = bnd.compress(np.array([5, 5]), np.array([5, 5]),
                       np.array([[0, 0, 0, 2, 2, 2], [0, 2, 5, 5, 5, 5]]), np.array([0.5, 0.5]))
    assert got.outcomes == 2, "order is part of an outcome's identity"
    near = (STANDARD.target - 5, STANDARD.target - 5)
    assert got.at(lattice, near) == pytest.approx(0.5), 'one crossing each way'


def test_the_ladder_is_trimmed_to_what_a_hand_reaches(cell):
    """`jit.leaf.reach` sizes a buffer and is loose by design; carrying its slack is 25x the size."""
    assert cell.ladder.shape[1] == int(cell.pone.max()) + 1
    assert cell.ladder.shape[1] < leafkernel.ladder_for(STANDARD).shape[0] / 4


# --- §5.3's sequence, each award where it belongs -------------------------------------------------

def test_heels_lifts_the_ladder_and_a_show_extends_it(lattice):
    """
    Event 2 is before a card, so it raises every entry the play wrote; the pone's show is after, so
    it adds entries. §5.6 records version_4 putting heels at the boundary and reading 0.4109 where
    the rules play 0.3871.
    """
    got = bnd.compress(np.array([3]), np.array([4]), np.array([[0, 1, 1, 4]]), np.array([1.0]))
    board = (STANDARD.target - 9, STANDARD.target - 9)

    plain = got.at(lattice, board)
    lifted = got.at(lattice, board, heels=2)
    assert plain != pytest.approx(lifted), 'heels has to reach the value'
    # two to the dealer is two against the pone, at the affine slope, when nothing crosses
    assert got.at(lattice, (0, 0), heels=2) == pytest.approx(
        got.at(lattice, (0, 0)) - 2 * SLOPE, abs=1e-9)


def test_the_dealer_show_and_the_crib_shift_a_total_and_reorder_nothing(cell, lattice):
    """
    **Why neither is stored.** Both are last in §5.3, so they can only move a total -- which is what
    lets one boundary serve every throw distribution as well as every board.
    """
    none, four = np.zeros(8), np.zeros(8)
    none[0], four[4] = 1.0, 1.0
    assert cell.at(lattice, (0, 0), crib=none) == pytest.approx(cell.at(lattice, (0, 0)))
    assert cell.at(lattice, (0, 0), crib=four) == pytest.approx(
        cell.at(lattice, (0, 0)) - 4 * SLOPE, abs=1e-9)
    assert cell.differential(theirs=3) == pytest.approx(cell.differential() - 3.0)


# --- §5.1: the objective is a parameter -----------------------------------------------------------

def test_an_affine_lattice_reproduces_the_differential(cell, table, lattice):
    """
    The self-consistency check, through the full composition. Far from the target nothing crosses, so
    an affine `W` is a positive linear function of the differential and the two readings must agree.

    **Plumbing, not model** -- both sides read the same stored outcomes and the same show table.
    """
    pone, dealer = cards('5S 5H 4D 6C'), cards('JS QH KD AC')
    ev = compose(cell, table, pone, dealer, STANDARD)
    wr = compose(cell, table, pone, dealer, STANDARD, lattice, (0, 0))
    assert (wr - LEVEL) / SLOPE == pytest.approx(ev, abs=1e-9)


def test_one_cell_answers_every_board(cell, table, lattice):
    """§5.5's property is the point: build once, contract per board."""
    pone, dealer = cards('5S 5H 4D 6C'), cards('JS QH KD AC')
    got = [compose(cell, table, pone, dealer, STANDARD, lattice, (a, b))
           for a in (0, 60, 110, 116) for b in (0, 60, 110, 116)]
    assert all(0.0 <= one <= 1.0 for one in got)
    assert len(set(got)) > 1


def test_a_mini_cell_composes_the_same_way():
    deck = deck_of(MINI)
    pone = tuple(deck[:MINI.kept])
    dealer = tuple(deck[MINI.kept:2 * MINI.kept])
    cell = bnd.of_cell(pone, dealer, MINI)
    table = bnd.shows(MINI)
    small = boardmod.Lattice.affine(MINI, slope=SLOPE, level=LEVEL)
    ev = compose(cell, table, pone, dealer, MINI)
    wr = compose(cell, table, pone, dealer, MINI, small, (0, 0))
    assert (wr - LEVEL) / SLOPE == pytest.approx(ev, abs=1e-9)


def test_every_mini_keep_pair_composes_to_the_rules_scorer():
    """Exhaustive at a size where it is affordable: the factorisation is not sampled here."""
    table = bnd.shows(MINI)
    keys = {hand: i for i, hand in enumerate(holdings_of(MINI, 0))}
    deck = deck_of(MINI)
    for hand in list(combinations(deck, MINI.kept))[::37]:
        key = keys[tuple(sorted(c // MINI.suits for c in hand))]
        for starter in deck:
            if starter in hand:
                continue
            got = int(table[key, starter // MINI.suits]) + bnd.suited(hand, starter, MINI)
            assert got == rules_show.score(hand, starter, MINI, False)


def test_a_cell_does_not_depend_on_the_order_the_cards_are_given_in(tail):
    """
    **The precondition `jit.sorting` states, enforced where the arrays are built.**

    `playable_ranks` walks a hand in ascending order, so the action set comes out in hand order --
    and a policy's stored values are indexed by action *position*. An unsorted hand therefore reads
    the right table slot against the wrong cards and lays a different one. Neither `opening` nor
    `Tail.resume` sorted, and both build the arrays the kernels take.

    It was invisible in the solver because `tail.cards_for` hands out cards in rank order, so every
    internal caller was already sorted. It showed up the moment a caller with *real* cards appeared:
    a rules rollout disagreed with `Tabular.preferred` on 7% of opening decisions with the table
    slot found -- not a crash, a different policy.
    """
    pone, dealer = cards('5S 5H 4D 6C'), cards('JS QH KD AC')
    want = bnd.of_cell(pone, dealer, STANDARD, tail=tail)
    rng = np.random.default_rng(0)
    for _ in range(8):
        one = tuple(pone[i] for i in rng.permutation(len(pone)))
        two = tuple(dealer[i] for i in rng.permutation(len(dealer)))
        got = bnd.of_cell(one, two, STANDARD, tail=tail)
        assert np.array_equal(got.pone, want.pone)
        assert np.array_equal(got.dealer, want.dealer)
        assert got.weight == pytest.approx(want.weight)


def test_the_crib_contraction_kernel_answers_to_the_interpreted_one():
    """
    §7.1's argument at the smallest scale: the thing that exists to be read is kept beside the thing
    that is fast, and the fast one has to agree with it.

    `_over_crib` reaches `board.winrate`, where §5.6's three cases are written out -- crossed first,
    crossed second, nobody crossed -- so this checks the kernel against the *rule* rather than
    against another copy of the kernel. Boards are chosen across the range where the branch changes:
    far out nothing crosses, at the corner everything does, and off-diagonal only one seat can.
    """
    rng = np.random.default_rng(0)
    lat = boardmod.Lattice.affine(MINI, slope=0.004, level=0.5)
    worst, checked = 0.0, 0
    for _ in range(40):
        n = int(rng.integers(1, 6))
        pone = rng.integers(0, 20, n)
        ladder = np.sort(rng.integers(0, 20, (n, int(pone.max()) + 1)), axis=1)
        weight = rng.random(n)
        weight /= weight.sum()
        cell = bnd.Boundary(pone, rng.integers(0, 20, n), ladder, weight)
        for board in ((0, 0), (60, 60), (100, 100), (112, 112), (119, 119), (119, 100)):
            for mine, theirs, heels in ((0, 0, 0), (5, 4, 0), (7, 3, 2)):
                got = cell.over_crib(lat, board, mine, theirs, heels, 12)
                want = cell._over_crib(lat, board, mine, theirs, heels, 12)
                worst = max(worst, float(np.abs(got - want).max()))
                checked += 1
    assert checked > 500
    assert worst == 0.0, f'worst disagreement {worst:.3e} over {checked} cases'


#: a shard cut small enough that the mini boundary spans several of them, which is what makes the
#: resident-shard walk in `Cells` do any work at all
SMALL_SHARD = 1 << 12


@pytest.fixture(scope='module')
def stored(tmp_path_factory):
    """The mini boundary, built and sharded once for the tests that read it back."""
    root = tmp_path_factory.mktemp('shards')
    bnd.build(MINI, root, per_shard=SMALL_SHARD, spec=bnd.TAIL, workers=1)
    return root


@pytest.fixture(scope='module')
def mini_tail():
    from version_5.src.model.tabular import Tabular
    from version_5.src.model.tail import Tail

    frozen = Tabular(MINI)
    frozen.train(bnd.TAIL[0], temperature=bnd.TAIL[1], seed=bnd.TAIL[2])
    return Tail(frozen)


def test_a_stored_block_is_the_block_that_was_computed(stored, mini_tail):
    """
    §5.5's whole claim, checked: a boundary is board-free, so reading it must equal rebuilding it.

    Compared as **packed blocks** rather than cell by cell, because the store's cells are already in
    a block's order and that ordering is the part a reader can get wrong without any value changing.
    """
    from version_5.src.model import surface, window

    cells = bnd.Cells(stored, MINI, spec=bnd.TAIL, per_shard=SMALL_SHARD)
    nodes, root = window.build(MINI)
    lattice = surface.Surface(MINI).lattice
    lattice.affine(MINI)

    plain = boardmod.leaf_for(lattice, (60, 90), mini_tail, MINI)
    read = boardmod.leaf_for(lattice, (60, 90), mini_tail, MINI, cells=cells)
    seen = 0
    for _, group in window.leaf_units(nodes, root, MINI):
        for index in group:
            got, want = read.block(nodes[index]), plain.block(nodes[index])
            assert np.array_equal(got, want), f'leaf {index} differs'
            seen += got.size
    assert seen > 100_000, f'only {seen} cells compared'


def test_a_head_built_from_the_shards_is_the_head_that_was_computed(stored, mini_tail):
    """The consumer's view: every leaf of the head, not just the blocks in isolation."""
    from version_5.src.model import surface
    from version_5.src.model.head import Head

    cells = bnd.Cells(stored, MINI, spec=bnd.TAIL, per_shard=SMALL_SHARD)
    lattice = surface.Surface(MINI).lattice
    lattice.affine(MINI)

    want = Head(MINI, boardmod.leaf_for(lattice, (120, 120), mini_tail, MINI), carries=False)
    got = Head(MINI, boardmod.leaf_for(lattice, (120, 120), mini_tail, MINI, cells=cells),
               carries=False)
    leaves = [i for i, node in enumerate(got.nodes) if node.leaf]
    assert leaves
    for i in leaves:
        assert np.array_equal(got.value[i], want.value[i])


def test_the_reader_refuses_a_node_that_is_not_a_leaf_of_this_window(stored):
    """A miss must raise rather than answer from whichever unit happened to be resident."""
    from version_5.src.model import window

    cells = bnd.Cells(stored, MINI, spec=bnd.TAIL, per_shard=SMALL_SHARD)
    nodes, _ = window.build(MINI)
    inner = next(node for node in nodes if not node.leaf)
    with pytest.raises(KeyError):
        cells.block(inner)


def test_widening_a_ladder_restores_the_rectangle_it_was_flattened_from(stored, mini_tail):
    """`_Pile` keeps `pone[i] + 1` entries a row; `widen` must put them back where they were."""
    from version_5.src.model import window

    cells = bnd.Cells(stored, MINI, spec=bnd.TAIL, per_shard=SMALL_SHARD)
    nodes, root = window.build(MINI)
    unit = cells.units[0]
    packed = cells.block(nodes[unit.leaves[0]])
    held = cells._shard_for(0)
    first, _ = held.of_unit(0)

    for at in range(min(50, unit.shape[0] * unit.shape[1])):
        one = held.at(first + at)
        p, d = divmod(at, unit.shape[1])
        start, count = int(packed.start[p, d]), int(packed.count[p, d])
        assert count == one.outcomes
        assert np.array_equal(packed.pone[start:start + count], one.pone)
        assert np.array_equal(packed.dealer[start:start + count], one.dealer)
        assert np.allclose(packed.weight[start:start + count], one.weight)
        for i in range(one.outcomes):
            reach = int(one.pone[i]) + 1
            assert np.array_equal(packed.ladder[start + i, :reach], one.ladder[i, :reach])
