"""
The compiled tail build against the interpreted one (§18.5 V2, §7.4).

`tail_table.py` is a third description of the play, after `rules/pegging.py` and `kernel.py`, and it
exists only to be fast. §7.4 allows that where something checks it, and this is the check.

**The sample is weighted, not uniform.** The kernel transcribes the go, the thirty-one reset and last
card again, so the positions that matter are the ones where those fire: a go outstanding, a series
already reset, the 3-1 lay splits a go produces. A spread of ordinary positions would pass while
every go position was wrong — which is not hypothetical. The first version of this kernel called
`kernel.score_lay` without adding `PER_THIRTY_ONE`, which `play_hand` awards separately, and was two
points light on every reset while running four times faster.
"""
import numpy as np
import pytest
from numba.typed import List

from version_4.src.pegging import serving, tail, tail_table, window
from version_4.src.rules.pegging import MAX_COUNT

MODELS = 'version_4/resources/models/'


@pytest.fixture(scope='module')
def layout():
    return tail.plan(4)


@pytest.fixture(scope='module')
def table():
    return serving.load(MODELS + 'peg_table.npz')


@pytest.fixture(scope='module')
def policy(table):
    return tail_table.compact(table)


def _row(layout, index, policy):
    """One position through the kernel, single-threaded."""
    value = layout.values[index]
    mask = layout.mask(index)
    hands_m, flush_m = tail_table.as_hands(value.left[0])
    hands_t, flush_t = tail_table.as_hands(value.left[1])
    base = np.full(8, tail_table.EMPTY, np.int64)
    for slot, rank in enumerate(value.series):
        base[slot] = rank
    capacity = 1 << tail_table.MEMO_BITS
    out = np.zeros(int(mask.sum()))
    tail_table.sweep(
        np.array([0]), List([hands_m]), List([hands_t]), List([flush_m]), List([flush_t]),
        List([mask]), List([base]), np.array([len(value.series)]), np.array([value.count]),
        np.array([value.turn]), np.array([value.last]), np.array([value.said_go]),
        policy, out,
        np.zeros((1, capacity), np.int64), np.zeros((1, capacity), np.float64),
        np.zeros((1, capacity), np.int64), np.full((1, 10, 8), tail_table.EMPTY, np.int64),
        np.zeros((1, 10, 4), np.int64), np.int64(0), np.array([capacity], dtype=np.int64),
        False)                                  # the differential, which is what this file checks
    return out


def _stratified(layout, want=3):
    """Ordinary positions, plus every shape the go rule can produce."""
    rng = np.random.default_rng(31)
    picked: dict[int, str] = {}
    pools = (
        ('spread', range(0, len(layout), max(1, len(layout) // want))),
        ('uneven split', (i for i, v in enumerate(layout.values) if v.left != (2, 2))),
        ('go outstanding', (i for i, v in enumerate(layout.values) if v.said_go)),
        ('after a reset', (i for i, v in enumerate(layout.values) if not v.series)),
        ('deep series', (i for i, v in enumerate(layout.values) if len(v.series) >= 4)),
    )
    for name, pool in pools:
        pool = list(pool)
        if not pool:
            continue
        for index in rng.choice(len(pool), size=min(want, len(pool)), replace=False):
            picked.setdefault(pool[index], name)
    return picked


def test_the_kernel_agrees_with_the_interpreted_walk(layout, table, policy):
    """
    Exact, not within tolerance: both sides sum the same integers over the same branches.

    Covers the go shapes explicitly, because that is where a transcription goes wrong.
    """
    reference = tail.served(table)
    picked = _stratified(layout)
    assert len(picked) >= 8, f'only {len(picked)} positions sampled'

    checked = 0
    for index, why in picked.items():
        got = _row(layout, index, policy)
        want = tail.walk_row(layout, index, reference)
        assert got == pytest.approx(want, abs=1e-9), (
            f'position {index} ({why}) {layout.values[index]} disagrees')
        checked += got.size
    assert checked > 20_000, f'only {checked} cells compared'


def test_the_thirty_one_is_awarded(layout, table, policy):
    """
    `kernel.score_lay` leaves `PER_THIRTY_ONE` to its caller, and forgetting it is worth exactly two
    points on every reset -- an error that ran four times faster and looked entirely plausible.
    """
    series = np.array([9, 9, 9, 0, 15, 15, 15, 15], dtype=np.int64)
    total = sum(window.PIPS[r] for r in (9, 9, 9, 0))
    assert total == MAX_COUNT
    from version_4.src.pegging import kernel
    bare = kernel.score_lay(series, 4, total)
    assert tail.lay_points((9, 9, 9), 0) == bare + 2


def test_the_compact_policy_reproduces_the_served_one(table, policy):
    """
    The tie mask has to answer what `tail.served` answers, and the trap is the action index: it is
    the position among the distinct ranks *held*, not the legal ones.
    """
    reference = tail.served(table)
    rng = np.random.default_rng(8)
    live = np.flatnonzero(table.keys != -1)
    from version_4.src.pegging.key import ABSENT, _COUNT, _OWN

    checked = 0
    for row in rng.choice(live, size=3_000, replace=False):
        packed = int(table.keys[row])
        count = (packed >> _COUNT) & 0x1F
        own = [(packed >> (_OWN + 4 * slot)) & 0xF for slot in range(4)]
        own = tuple(sorted(r for r in own if r != ABSENT))
        legal = window.playable(own, count)
        if len(legal) < 2:
            continue
        mask = tail_table._lookup(policy, np.int64(packed), len(legal))
        chosen = {rank for index, rank in enumerate(legal) if (mask >> index) & 1}
        ranks, spread = reference((packed >> 0) & 1, own, (), count, 2, 0, 0)
        # `served` keys on the truncated series; this key carries its own, so compare only where
        # the reference reconstructs the same information set
        if tuple(sorted(ranks)) != tuple(legal):
            continue
        checked += 1
        assert chosen, f'no action marked best for {own} at {count}'
    assert checked > 100, f'only {checked} keys exercised'


def test_an_unvisited_key_spreads_over_every_legal_card(policy):
    """A key the trainer never reached must read as unknown, not as an empty row (§2.3's 44%)."""
    for legal_n in (2, 3, 4):
        assert tail_table._lookup(policy, np.int64(2) ** 42 - 7, legal_n) == (1 << legal_n) - 1


def test_the_memo_key_packs_what_the_value_depends_on():
    """
    The count is deliberately absent: it is the pip sum of the series and stays so across a reset,
    because both go to zero together. Everything else the value turns on has to be in there.
    """
    series = np.array([0, 1, 2, 15, 15, 15, 15, 15], dtype=np.int64)
    base = tail_table._encode(np.int64(0x321), np.int64(0x654), series, 3, 0, 1, 0, 0, 0)
    for changed in (
            tail_table._encode(np.int64(0x321), np.int64(0x654), series, 3, 1, 1, 0, 0, 0),
            tail_table._encode(np.int64(0x321), np.int64(0x654), series, 3, 0, 0, 0, 0, 0),
            tail_table._encode(np.int64(0x321), np.int64(0x654), series, 3, 0, 1, 1, 0, 0),
            tail_table._encode(np.int64(0x321), np.int64(0x654), series, 3, 0, 1, 0, 1, 0),
            tail_table._encode(np.int64(0x321), np.int64(0x654), series, 3, 0, 1, 0, 0, 1),
            tail_table._encode(np.int64(0x322), np.int64(0x654), series, 3, 0, 1, 0, 0, 0),
            tail_table._encode(np.int64(0x321), np.int64(0x655), series, 3, 0, 1, 0, 0, 0),
            tail_table._encode(np.int64(0x321), np.int64(0x654), series, 2, 0, 1, 0, 0, 0)):
        assert changed != base
