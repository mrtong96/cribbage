"""
The compiled kernel against the interpreted walk, cell for cell.

`fast.py` is a third description of the pegging rules, and Sec 7.4 allows that only where something
checks it against the first. This is that check.

**The sample is not uniform, deliberately.** The compiled walk transcribes the go, the thirty-one
reset and last card again, so the keys that matter are the ones where those fire: an outstanding go,
a series that has already reset, the 3-1 lay splits a go produces. A spread of ordinary keys would
pass while every one of those was wrong -- which is not hypothetical, since the first version of this
kernel ran 4.1x faster and was two points light on every reset.
"""
import numpy as np
import pytest

from prototype.pegging_head import fast, states, table4, tail

DEPTH = 4
KEYS = 90


@pytest.fixture(scope='module')
def layout():
    return table4.plan(DEPTH)


@pytest.fixture(scope='module')
def policy():
    return fast.compact()


def stratified(keys, rng, want=KEYS):
    """Ordinary keys, plus every shape the go rule can produce."""
    picked: dict[int, str] = {}
    pools = (
        ('spread', range(0, len(keys), max(1, len(keys) // (want // 3)))),
        ('uneven split', (i for i in range(len(keys)) if keys[i].left != (2, 2))),
        ('go outstanding', (i for i in range(len(keys)) if keys[i].said_go)),
        ('deep series', (i for i in range(len(keys)) if len(keys[i].series) >= 4)),
        ('after a reset', (i for i in range(len(keys)) if not keys[i].series)),
    )
    for name, pool in pools:
        pool = list(pool)
        if not pool:
            continue
        take = rng.choice(len(pool), size=min(want // 4, len(pool)), replace=False)
        for index in take:
            picked.setdefault(pool[index], name)
    return picked


def interpreted(value, mask):
    """Every reachable cell of one value key, walked by `tail.expected`."""
    mine_all = states.holdings(value.left[0])
    their_all = states.holdings(value.left[1])
    cache: dict = {}
    out = np.empty(int(mask.sum()))
    for slot, (i, j) in enumerate(zip(*np.nonzero(mask))):
        m, t = mine_all[i], their_all[j]
        out[slot] = tail.expected(m[0], t[0], table4.trained, series=value.series,
                                  count=value.count, turn=value.turn, last=value.last,
                                  said_go=value.said_go, flush=(m[1], t[1]), cache=cache)
    return out


def test_the_compiled_walk_matches_the_interpreted_one(layout, policy):
    """Exact, not within tolerance: both sides are sums of integers over the same branches."""
    from numba.typed import List

    keys, packed, offsets = layout
    picked = stratified(keys, np.random.default_rng(31))
    picks = sorted(picked)

    hands_m, hands_t, flush_m, flush_t, masks, base = [], [], [], [], [], []
    base_n, count, turn, last, said_go, starts = [], [], [], [], [], []
    at = 0
    for index in picks:
        value = keys[index]
        hm, fm = fast.as_hands(value.left[0])
        ht, ft = fast.as_hands(value.left[1])
        mask = table4.unpack(value, packed[index])
        row = np.full(8, fast.EMPTY, np.int64)
        for slot, rank in enumerate(value.series):
            row[slot] = rank
        hands_m.append(hm); hands_t.append(ht); flush_m.append(fm); flush_t.append(ft)
        masks.append(mask); base.append(row); base_n.append(len(value.series))
        count.append(value.count); turn.append(value.turn); last.append(value.last)
        said_go.append(value.said_go); starts.append(at)
        at += int(mask.sum())

    caps = np.array([max(1 << 12, min(1 << 18, 1 << int(np.ceil(np.log2(8.4 * n + 2)))))
                     for n in np.diff(np.append(starts, at))], dtype=np.int64)
    capacity = 1 << fast.MEMO_BITS
    got = np.zeros(at)
    fast.sweep_range(0, len(picks), np.array(starts), List(hands_m), List(hands_t),
                     List(flush_m), List(flush_t), List(masks), List(base), np.array(base_n),
                     np.array(count), np.array(turn), np.array(last), np.array(said_go),
                     policy, got, np.zeros(capacity, np.int64), np.zeros(capacity, np.float64),
                     np.zeros(capacity, np.int64), np.full((10, 8), fast.EMPTY, np.int64),
                     np.zeros((10, 4), np.int64), np.int64(0), caps)

    for spot, index in enumerate(picks):
        value = keys[index]
        want = interpreted(value, table4.unpack(value, packed[index]))
        mine = got[starts[spot]:starts[spot] + len(want)]
        assert mine == pytest.approx(want, abs=1e-9), (
            f'key {index} ({picked[index]}) {value}: compiled disagrees with tail.expected')


def test_the_compact_policy_reproduces_the_trained_one(policy):
    """
    The 671 MB table collapsed to 67 MB of tie masks. That is exact only if the maximum is taken
    over the first `legal_n` columns -- pegging values are signed, so folding in an unused column
    sitting at zero would change the winner whenever the real best is negative.
    """
    from prototype.endgame import baseline

    held = baseline.table()
    live = np.flatnonzero(held.keys != -1)
    rng = np.random.default_rng(8)
    checked = 0
    for row in rng.choice(live, size=4_000, replace=False):
        key = int(held.keys[row])
        weights = np.where(held.counts[row] > 0,
                           held.values[row] / np.maximum(held.counts[row], 1), 0.0)
        for legal_n in range(2, 5):
            head = weights[:legal_n]
            want = 0
            for index in range(legal_n):
                if head[index] >= head.max() - 1e-12:
                    want |= 1 << index
            assert fast._lookup(policy, key, legal_n) == want
            checked += 1
    assert checked == 4_000 * 3


def test_an_unvisited_key_spreads_over_every_legal_card(policy):
    """
    A key the trainer never reached must read as unknown, not as an empty row -- Sec 2.3's 44%.
    `baseline._weights` gives those a uniform spread over the legal cards, and the mask has to say
    the same thing.
    """
    for legal_n in (2, 3, 4):
        assert fast._lookup(policy, np.int64(2) ** 42 - 7, legal_n) == (1 << legal_n) - 1
