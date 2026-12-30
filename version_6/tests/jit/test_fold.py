"""
The discard's compiled kernels against the loops they replaced (`jit/fold.py`, `show.ranked_crib`).

Each must answer **bit for bit** what the interpreted or unrolled form did -- a sweep's counts are
an argmax over these numbers, so a last-bit drift is a different policy, not a rounding error.
"""
from types import SimpleNamespace

import numpy as np

from version_6.src.jit import awards, show
from version_6.src.model import discard
from version_6.src.rules.size import STANDARD as S


def test_the_opponent_show_kernel_is_the_loop():
    rng = np.random.default_rng(1)
    classes, nobs = 40, 30
    rows = rng.integers(-1, 30, size=(nobs, S.deck))
    tossed = rng.random((nobs, discard.CRIB_SLOTS)) * 0.2
    cond = rng.random((classes, nobs)) * (rng.random((classes, nobs)) < 0.3)
    tables = SimpleNamespace(rows=rows, tossed=tossed, cond=cond)
    for trial in range(20):
        hero = tuple(int(c) for c in rng.choice(S.deck, S.dealt, replace=False))
        belief = rng.random(classes) * (rng.random(classes) < 0.6)
        assert np.array_equal(discard.opponent_spread(S, hero, tables, belief),
                              discard._opponent_spread_loop(S, hero, tables, belief))


def test_the_board_fold_kernel_is_the_loop():
    rng = np.random.default_rng(2)
    rows, cols = 6, 25
    sizes = rng.integers(0, 5, size=rows * cols)
    start = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    board = rng.integers(0, 128 * 128, size=int(start[-1])).astype(np.uint16)
    board[::3] = board[0]
    mass = rng.random(int(start[-1])).astype(np.float32)
    spread = (start, board, mass)
    #: the pone reads row `at` against a belief over columns, the dealer column `at` over rows
    for seat, mine, theirs in ((0, rows, cols), (1, cols, rows)):
        for at in range(mine):
            folded = rng.random(theirs) * (rng.random(theirs) < 0.7)
            assert (discard.boards_for(spread, seat, at, folded)
                    == discard._boards_for_loop(spread, seat, at, folded))


def test_the_tabulated_crib_is_the_scorer():
    """`crib_over_throws` with the rank table, against the same loop scoring every crib in full."""
    rules = awards.rules_of(S)
    rng = np.random.default_rng(3)
    counts = np.zeros(S.ranks, dtype=np.int64)
    ranks = np.zeros(8, dtype=np.int64)
    for trial in range(6):
        held = rng.choice(S.deck, S.dealt, replace=False).astype(np.int64)
        pool = np.array([c for c in range(S.deck) if c not in set(held.tolist())], dtype=np.int64)
        pair = rng.random((S.deck, S.deck))
        kept = rng.random((S.deck, S.deck, S.deck)) * 0.3 * pair[:, :, None]
        five = np.zeros(5, dtype=np.int64)
        five[0], five[1] = held[0], held[1]
        odds = np.zeros(pool.shape[0])
        got = np.zeros(discard.CRIB_SLOTS)
        show.crib_over_throws(pool, held, pair, kept, rules, counts, ranks, five, odds, got)
        want = np.zeros(discard.CRIB_SLOTS)
        n = pool.shape[0]
        for i in range(n):
            a = pool[i]
            for j in range(i + 1, n):
                b = pool[j]
                swept = pair[a, b]
                weight = swept
                for h in held:
                    share = 1.0 - kept[a, b, h] / swept
                    weight *= share if share > 0.0 else 0.0
                if weight <= 0.0:
                    continue
                five[2], five[3] = a, b
                shares = []
                mass = 0.0
                for k in range(n):
                    card = pool[k]
                    if card == a or card == b:
                        shares.append(0.0)
                        continue
                    share = max(1.0 - kept[a, b, card] / swept, 0.0)
                    shares.append(share)
                    mass += share
                scale = weight / mass
                for k in range(n):
                    if shares[k] > 0.0:
                        got_k = show.score(five, 4, pool[k], rules, counts, ranks, True)
                        want[got_k] += shares[k] * scale
        assert np.array_equal(got, want)
