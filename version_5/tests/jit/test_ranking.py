"""
Colexicographic ranking (DESIGN.md §6.6).

The primitive §6.3's isomorphism is built from, so its bijection is the foundation of that one.
Checked exhaustively wherever the universe is small enough, which for ranking is everywhere that
matters.
"""
from itertools import combinations
from math import comb

import numpy as np
import pytest

from version_5.src.jit import ranking


@pytest.mark.parametrize('n, k', [(13, 4), (13, 6), (20, 2), (52, 3), (5, 5)])
def test_colex_ranks_every_subset_densely_and_in_order(n, k):
    """
    Dense in `[0, C(n, k))` and monotone in **colex** order -- both, because density alone would
    allow a permutation, and order is what makes the index meaningful.

    Colex is not the order `itertools.combinations` yields. That enumerates lexicographically, by
    the *first* element; colex ranks by the *last*, which is exactly the property §6.6 wants, since
    it is what makes an index independent of the universe size. So the subsets are re-sorted by
    their reversed tuples before the monotonicity is asserted.
    """
    table = ranking.binomials(max(n, 60), max(k, 8))
    values = np.zeros(k, dtype=np.int64)
    got = {}
    for subset in combinations(range(n), k):
        values[:] = subset
        got[subset] = int(ranking.colex_index(values, k, table))

    assert sorted(got.values()) == list(range(comb(n, k))), 'dense, and each index used once'
    in_colex = [got[subset] for subset in sorted(got, key=lambda s: tuple(reversed(s)))]
    assert in_colex == list(range(comb(n, k))), 'and increasing in colex order'


@pytest.mark.parametrize('n, k', [(13, 4), (20, 3), (9, 5)])
def test_colex_unindex_inverts_exactly(n, k):
    table = ranking.binomials(max(n, 60), max(k, 8))
    values = np.zeros(k, dtype=np.int64)
    out = np.zeros(k, dtype=np.int64)
    for index in range(comb(n, k)):
        ranking.colex_unindex(index, k, table, out)
        assert list(out) == sorted(out), 'the inverse returns a sorted set'
        assert len(set(out.tolist())) == k
        values[:] = out
        assert ranking.colex_index(values, k, table) == index


@pytest.mark.parametrize('n, k', [(5, 3), (7, 2), (4, 4)])
def test_the_multiset_ranking_is_dense_over_repeats_allowed(n, k):
    """
    `C(n + k - 1, k)` of them, which is what the shift to a strictly increasing sequence buys.
    Needed because §6.3's canonical form is a multiset of suits: two suits holding the same ranks
    are one thing seen twice, and ranking them as an ordered tuple would count it twice.
    """
    table = ranking.binomials(n + k + 8, k + 2)
    values = np.zeros(k, dtype=np.int64)
    seen = []
    for combo in combinations(range(n + k - 1), k):
        # every non-decreasing k-tuple from [0, n), via the same shift the ranking uses
        values[:] = [c - i for i, c in enumerate(combo)]
        seen.append(int(ranking.multiset_index(values, k, table)))
    assert sorted(seen) == list(range(comb(n + k - 1, k)))


@pytest.mark.parametrize('n, k', [(5, 3), (7, 2)])
def test_the_multiset_ranking_inverts(n, k):
    table = ranking.binomials(n + k + 8, k + 2)
    values = np.zeros(k, dtype=np.int64)
    out = np.zeros(k, dtype=np.int64)
    for index in range(comb(n + k - 1, k)):
        ranking.multiset_unindex(index, k, table, out)
        assert list(out) == sorted(out), 'non-decreasing, repeats allowed'
        assert 0 <= out[0] and out[-1] < n
        values[:] = out
        assert ranking.multiset_index(values, k, table) == index


def test_the_binomial_table_is_cached_and_cannot_be_written_to():
    """
    §6.7's pattern at its smallest: generate once, store, reuse. Read-only is what makes sharing it
    safe -- a cached mutable array that somebody writes into corrupts every later use silently.
    """
    first = ranking.binomials(52, 6)
    assert ranking.binomials(52, 6) is first
    assert not first.flags.writeable
    with pytest.raises(ValueError):
        first[0, 0] = 99


def test_the_table_holds_the_binomials_it_claims():
    table = ranking.binomials(52, 6)
    for n in (0, 1, 13, 52):
        for k in range(min(n, 6) + 1):
            assert table[n, k] == comb(n, k)
    assert table[3, 6] == 0, 'zero above the diagonal, so a kernel need not check'


def test_an_index_does_not_depend_on_the_universe_size():
    """Colex rather than lex: a subset keeps its index inside a larger universe (§6.6)."""
    table = ranking.binomials(60, 8)
    values = np.array([0, 3, 7], dtype=np.int64)
    assert ranking.colex_index(values, 3, table) == ranking.colex_index(values, 3, table)
    # the same set ranked identically whether the universe is 8 or 52 -- there is no n to pass
    assert ranking.colex_index(values, 3, table) == comb(0, 1) + comb(3, 2) + comb(7, 3)
