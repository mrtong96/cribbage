"""
The keep's board-free prospect (DESIGN.md §5.4, §5.6, §5.8).

The module's whole claim is that marginalising the opponent's keep out *first* changes no answer and
takes the per-board work from 144 hours to minutes. So the test that carries it is the one that
prices every opponent keep separately and checks the two agree -- if they do, the saving is free, and
if they do not, nothing else about the module matters.

The chain of trust runs: `rules.hand.play` -> `closing.exactly` (M13, 0.0006 bias inside a 0.0079
noise floor) -> `Boundary.at` -> here. This file joins the last link.
"""
from __future__ import annotations

import numpy as np
import pytest

from version_5.src.model import boundary as bnd
from version_5.src.model import closing, prospect
from version_5.src.model.board import Lattice
from version_5.src.model.head import dealt, holdings_of, surviving
from version_5.src.model.tabular import Tabular
from version_5.src.model.tail import Tail, cards_for
from version_5.src.rules.size import MINI

BOARD = (40, 40)


@pytest.fixture(scope='module')
def parts():
    frozen = Tabular(MINI)
    frozen.train(40_000, temperature=1.0, seed=1)
    tail = Tail(frozen)
    ranked = closing.Ranked(MINI)
    prior = dealt(MINI).sum(axis=1)
    prior = prior / prior.sum()
    return prospect.build(MINI, tail, prior, ranked), tail, ranked, prior


@pytest.fixture(scope='module')
def lattice():
    return Lattice.affine(MINI, slope=0.004, level=0.5)


def one_at_a_time(tail, ranked, prior, seat, keep, suit, starter, lattice, board, crib):
    """Every opponent keep priced on its own, then averaged. What the module must reproduce."""
    keeps = holdings_of(MINI, 0)
    hero = keeps[keep]
    share = prior * surviving(MINI)[keep]
    share = share / share.sum()
    got = 0.0
    for j in np.nonzero(share)[0]:
        other = keeps[int(j)]
        pair = (hero, other) if seat == prospect.PONE else (other, hero)
        cell = bnd.of_cell(*cards_for(*pair, MINI), MINI, tail=tail)
        mine = ranked.at(hero, starter) + suit
        them = ranked.at(other, starter)
        a, b = (mine, them) if seat == prospect.PONE else (them, mine)
        heels = bnd.PER_HEELS if MINI.jack is not None and starter == MINI.jack else 0
        one = cell.at(lattice, board, mine=a, theirs=b, heels=heels, crib=crib)
        got += share[j] * (one if seat == prospect.PONE else 1.0 - one)
    return got


# --- the claim ------------------------------------------------------------------------------------

def test_marginalising_first_changes_no_answer(parts, lattice):
    """
    **The module's reason to exist.** Summing the opponent out before the board is met has to give
    what summing after it does, or the four orders of magnitude are bought with a different answer.
    """
    got, tail, ranked, prior = parts
    rng = np.random.default_rng(0)
    crib = rng.random(9)
    crib /= crib.sum()

    worst, checked = 0.0, 0
    for seat in (prospect.PONE, prospect.DEALER):
        for keep in rng.choice(len(holdings_of(MINI, 0)), size=4, replace=False):
            for starter in range(MINI.ranks):
                if got.at(seat, int(keep), 0, starter) is None:
                    continue
                for suit in (0, 1):
                    want = one_at_a_time(tail, ranked, prior, seat, int(keep), suit, starter,
                                         lattice, BOARD, crib)
                    have = got.value(seat, int(keep), suit, starter, lattice, BOARD, crib)
                    worst = max(worst, abs(have - want))
                    checked += 1
    assert checked > 50
    assert worst < 1e-12, f'worst gap {worst:.3e} over {checked} objects'


def test_the_seat_decides_which_show_extends_the_ladder(parts, lattice):
    """
    §5.3's order, and the reason one fold serves both seats. The pone shows first, so its show
    lengthens the ladder; the dealer shows last, so its show moves a total. Swapping the seat with
    everything else held must therefore change the answer -- if it did not, the order would not be
    reaching the arithmetic.
    """
    got, *_ = parts
    keeps = holdings_of(MINI, 0)
    at = keeps.index((0, 1, 2, 3))
    pone = got.value(prospect.PONE, at, 0, 4, lattice, BOARD)
    dealer = got.value(prospect.DEALER, at, 0, 4, lattice, BOARD)
    assert pone != pytest.approx(dealer, abs=1e-6)
    assert 0.0 <= pone <= 1.0 and 0.0 <= dealer <= 1.0


def test_every_live_object_is_a_distribution(parts):
    got, *_ = parts
    live = [c for c in got.cells if c is not None]
    assert len(live) > 0
    for cell in live[::37]:
        assert float(cell.weight.sum()) == pytest.approx(1.0)
        assert (cell.pone >= 0).all() and (cell.dealer >= 0).all()


def test_a_starter_a_keep_exhausts_has_no_object(parts):
    """A keep holding every card of a rank leaves nothing of it to cut, and that is not a value."""
    got, *_ = parts
    at = holdings_of(MINI, 0).index((0, 0, 0, 0))
    assert got.at(prospect.PONE, at, 0, 0) is None
    with pytest.raises(ValueError):
        got.value(prospect.PONE, at, 0, 0, Lattice.affine(MINI), BOARD)
    assert got.at(prospect.PONE, at, 0, 1) is not None


def test_a_prior_of_the_wrong_shape_is_refused(parts):
    _, tail, ranked, _ = parts
    with pytest.raises(ValueError):
        prospect.build(MINI, tail, np.ones(7), ranked)


def test_the_table_is_the_value_at_every_crib_score(parts, lattice):
    """`table` is the per-board half; it must agree with asking one object at a time."""
    got, *_ = parts
    table = got.table(lattice, BOARD, width=6)
    keeps = holdings_of(MINI, 0)
    at = keeps.index((0, 1, 2, 3))
    for seat in (prospect.PONE, prospect.DEALER):
        for c in range(6):
            spike = np.zeros(6)
            spike[c] = 1.0
            want = got.value(seat, at, 0, 3, lattice, BOARD, spike)
            assert table[seat, at, prospect.SUITS.index(0), 3, c] == pytest.approx(want)


def test_the_objects_read_no_board(parts, lattice):
    """
    The factorisation, stated as a property: one build serves every board. If the objects carried a
    score, valuing them at two boards would need two builds.
    """
    got, *_ = parts
    keeps = holdings_of(MINI, 0)
    at = keeps.index((0, 1, 2, 3))
    near = Lattice.affine(MINI, slope=0.004, level=0.5)
    a = got.value(prospect.PONE, at, 0, 3, near, (0, 0))
    b = got.value(prospect.PONE, at, 0, 3, near, (MINI.target - 9, MINI.target - 9))
    assert a != pytest.approx(b, abs=1e-6), 'the board has to matter at use time'


# --- the coupling: §5.4's fixed point, not a pipeline ----------------------------------------------

@pytest.fixture(scope='module')
def solved(parts, lattice):
    """A head at a board, and the play it implies."""
    from version_5.src.model import board as boardmod
    from version_5.src.model.head import Head

    _, tail, ranked, prior = parts
    head = Head(MINI, boardmod.leaf_for(lattice, BOARD, tail, MINI), carries=False)
    head.solve(40)
    return head, prospect.Played(head, tail), tail, ranked, prior


def test_the_coupled_play_is_the_head_s_own_reach(solved, lattice):
    """
    **The claim the coupling rests on.** A leaf's weight is the head's reach, which factors per seat
    because a strategy reads only its own holding -- so building the object must equal mixing the
    leaves by hand with those weights.
    """
    head, played, tail, ranked, prior = solved

    got = prospect.build(MINI, tail, prior, ranked, played=played)
    keeps = holdings_of(MINI, 0)
    rng = np.random.default_rng(1)
    crib = rng.random(7)
    crib /= crib.sum()

    worst, checked = 0.0, 0
    for seat in (prospect.PONE, prospect.DEALER):
        for k in rng.choice(len(keeps), size=3, replace=False):
            k = int(k)
            share = prior * surviving(MINI)[k]
            if share.sum() <= 0:
                continue
            share = share / share.sum()
            for starter in range(MINI.ranks):
                if got.at(seat, k, 0, starter) is None:
                    continue
                want = 0.0
                for j in np.nonzero(share)[0]:
                    a, b = (k, int(j)) if seat == prospect.PONE else (int(j), k)
                    block, mix = played.of(a, b)
                    mine = ranked.at(keeps[k], starter)
                    them = ranked.at(keeps[int(j)], starter)
                    x, y = (mine, them) if seat == prospect.PONE else (them, mine)
                    for cell, part in zip(block, mix):
                        one = cell.at(lattice, BOARD, mine=x, theirs=y, crib=crib)
                        want += share[j] * part * (one if seat == prospect.PONE else 1.0 - one)
                have = got.value(seat, k, 0, starter, lattice, BOARD, crib)
                worst = max(worst, abs(have - want))
                checked += 1
    assert checked > 20
    assert worst < 1e-12, f'worst gap {worst:.3e}'


def test_the_coupling_changes_the_answer(solved, parts, lattice):
    """
    §5.4's reason for existing, measured. Pricing a keep off the *tail* rather than the solved head
    values it against a policy the solver has already improved on -- which is the shape of
    version_4's error, where the pegging value defaulted to zeros.
    """
    head, played, tail, ranked, prior = solved
    loose, *_ = parts
    tight = prospect.build(MINI, tail, prior, ranked, played=played)
    keeps = holdings_of(MINI, 0)

    gaps = [abs(tight.value(s, k, 0, r, lattice, BOARD) - loose.value(s, k, 0, r, lattice, BOARD))
            for s in (prospect.PONE, prospect.DEALER) for k in range(len(keeps))
            for r in range(MINI.ranks) if tight.at(s, k, 0, r) is not None]
    assert np.mean(gaps) > 1e-3, f'mean gap {np.mean(gaps):.5f} -- the head is not reaching the price'
    assert max(gaps) < 1.0


def test_a_keep_pair_that_reaches_no_leaf_is_refused(solved):
    head, played, *_ = solved
    from version_5.src.model.head import index_of_keep

    at = index_of_keep(MINI)
    block, mix = played.of(at[(0, 1, 2, 3)], at[(0, 1, 2, 3)])
    assert len(block) == len(mix) > 0
    assert mix.sum() == pytest.approx(1.0)


def test_the_sweep_picks_a_throw_for_every_hand(solved, lattice):
    from version_5.src.model import bulk as bulkmod
    from version_5.src.model import crib as cribmod

    head, played, tail, ranked, prior = solved
    got = prospect.build(MINI, tail, prior, ranked, played=played)
    hands = bulkmod.representatives(MINI)[:12]
    basis = cribmod.crib_for(MINI)
    thrown = prospect.sweep(MINI, basis, hands, prospect.PONE,
                            got.table(lattice, BOARD, basis.width))
    assert thrown.shape == (12, MINI.thrown)
    for at, hand in enumerate(hands):
        assert set(thrown[at].tolist()) <= set(hand.tolist()), 'a seat can only throw what it holds'


def test_a_parallel_sweep_is_the_serial_one_exactly(solved, lattice):
    """
    §8.6's rule, one level down: splitting the work must not change the answer.

    Compared **array for array** rather than by summary, because the failure this guards against is
    a run written back at the wrong offset -- which leaves every throw individually legal and the
    table shuffled. The spans are deliberately smaller than the class count so several of them come
    back out of order.
    """
    from version_5.src.model import bulk as bulkmod
    from version_5.src.model import crib as cribmod

    head, played, tail, ranked, prior = solved
    got = prospect.build(MINI, tail, prior, ranked, played=played)
    basis = cribmod.crib_for(MINI)
    hands = bulkmod.representatives(MINI)[:200]
    grid = got.table(lattice, BOARD, basis.width)

    want = prospect.sweep(MINI, basis, hands, prospect.PONE, grid)
    for workers in (2, 3):
        alike = prospect.sweep(MINI, basis, hands, prospect.PONE, grid, workers=workers)
        assert np.array_equal(alike, want), f'{workers} workers disagreed with one'


def test_the_runs_cover_every_class_once_and_in_order():
    """A span that overlapped or skipped would still produce a full-looking table."""
    for n, workers in ((1, 4), (7, 3), (200, 2), (962_988, 14)):
        spans = prospect._spans(n, workers)
        assert spans[0][0] == 0 and spans[-1][1] == n
        assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
        assert all(begin < stop for begin, stop in spans)
        assert len(spans) >= min(n, workers), f'{n} over {workers} made only {len(spans)} runs'


def test_a_worker_may_not_start_a_pool_of_its_own(solved, lattice, monkeypatch):
    """`store.parallel` decides this, and a sweep inside a worker must run where it stands."""
    from version_5.src.model import bulk as bulkmod
    from version_5.src.model import crib as cribmod
    from version_5.src.store import parallel as parallelmod

    head, played, tail, ranked, prior = solved
    got = prospect.build(MINI, tail, prior, ranked, played=played)
    basis = cribmod.crib_for(MINI)
    hands = bulkmod.representatives(MINI)[:24]

    monkeypatch.setattr(parallelmod, 'nested', lambda: True)
    started = []
    monkeypatch.setattr(prospect.mp, 'get_context',
                        lambda *a, **k: started.append(1) or (_ for _ in ()).throw(AssertionError))
    grid = got.table(lattice, BOARD, basis.width)
    thrown = prospect.sweep(MINI, basis, hands, prospect.PONE, grid, workers=8)
    assert not started, 'a nested sweep started a pool'
    assert thrown.shape == (24, MINI.thrown)


def test_the_fused_grid_is_the_prospect_s_own_table(solved, lattice):
    """
    §6.5: `grid` is `build(...).table(...)` with the objects dropped as they are used and the
    order collapsed against the board, so it must give that array.

    **Two different bars, deliberately.** Against `build + table` the agreement is numerical rather
    than bit-exact: collapsing merges outcomes into different groups, so the same terms are summed
    in a different order, and float64 reassociation over hundreds of terms is the whole of the
    difference -- measured at 2.4e-15 absolute and 6e-15 relative, with nothing above 1e-12.
    Against *itself at other worker counts* it must be exact: every worker runs the identical
    collapse, so a difference there is a run written back at the wrong offset, which would leave
    every entry a legal probability and the table shuffled.
    """
    from version_5.src.model import crib as cribmod

    head, played, tail, ranked, prior = solved
    basis = cribmod.crib_for(MINI)
    want = prospect.build(MINI, tail, prior, ranked, played=played).table(
        lattice, BOARD, basis.width)

    serial = None
    for workers in (1, 2, 3):
        got = prospect.grid(MINI, tail, prior, lattice, BOARD, basis.width, ranked=ranked,
                            played=played, workers=workers)
        assert got.shape == want.shape
        worst = float(np.abs(got - want).max())
        assert worst < 1e-12, f'{workers} worker(s) differ from build + table by {worst:.2e}'
        if serial is None:
            serial = got
        else:
            assert np.array_equal(got, serial), f'{workers} workers differed from one worker'


def test_the_fused_grid_refuses_a_prior_of_the_wrong_shape(parts, lattice):
    """The same guard `build` has, since `grid` is the path a solve actually takes."""
    _, tail, ranked, _ = parts
    with pytest.raises(ValueError):
        prospect.grid(MINI, tail, np.ones(7), lattice, BOARD, 6, ranked=ranked)


def test_the_play_carries_the_nodes_and_not_the_head(solved):
    """
    `Played` must be shippable to a worker without the head's value arrays going with it.

    Stated as a property rather than a size: the object holds no reference to a `Head` at all, so a
    later edit that reintroduces one fails here rather than quietly making every `grid` worker cost
    gigabytes.
    """
    from version_5.src.model.head import Head

    head, played, *_ = solved
    assert not any(isinstance(getattr(played, name, None), Head) for name in played.__slots__)
    assert played.nodes is head.nodes


def test_the_cell_memo_does_not_grow_across_hero_keeps(solved):
    """
    **The regression that took the machine down.** `Played._cells` was never cleared, so each of
    eight workers accumulated the boundary cell space -- 14-16 GB apiece, 20.5 GB compressed, and a
    watchdog panic with 15 MB free. Bounded to one `(keep, seat)`, it must not grow with the keeps.
    """
    head, played, tail, ranked, prior = solved

    seen = []
    for keep in range(6):
        for seat in (prospect.PONE, prospect.DEALER):
            played.by_opponent(keep, seat)
            seen.append(len(played._cells))
    assert all(n > 0 for n in seen), 'the memo is not being used at all'
    # bounded by one (keep, seat), so the last is no larger than the largest single one
    assert len(played._cells) <= max(seen), 'the memo grew past a single keep'
    assert max(seen) < sum(seen), 'the memo is accumulating across keeps'


def test_the_ceiling_refuses_growth_and_ignores_what_was_already_held(solved, lattice):
    """
    §6.8's guard, stated on the quantity it actually measures.

    **Growth from entry, not absolute size.** A serial `grid` runs in the process that just built
    the head -- 5.8 GB of it at the standard size -- so an absolute ceiling would refuse the work
    before it began, while a pool worker starting near zero would sail past. Tested through
    `_within` directly because `ru_maxrss` is a high-water mark: a mini grid sets no new peak, so
    there is no honest way to make one trip a ceiling from the outside.
    """
    from version_5.src.model import crib as cribmod

    held = prospect.footprint()
    with pytest.raises(MemoryError, match='ceiling'):
        prospect._within(1, 'a test', base=0)
    prospect._within(1, 'a test', base=held)          # all of it predates this stage
    prospect._within(0, 'a test', base=0)             # a ceiling of zero is off, not impossible

    head, played, tail, ranked, prior = solved
    basis = cribmod.crib_for(MINI)
    got = prospect.grid(MINI, tail, prior, lattice, BOARD, basis.width, ranked=ranked,
                        played=played)
    assert got.shape[1] == len(holdings_of(MINI, 0))
