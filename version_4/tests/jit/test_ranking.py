"""
The combinatorial number system (DESIGN.md §7.3.5).

`colex_rank` indexes tables of 270,725 and 20,358,520 rows, so an error here does not raise — it
reads a different row. Three properties are therefore checked rather than assumed: the ranking is a
**bijection** onto its range, it is **colexicographic** rather than the order
`itertools.combinations` produces, and the compiled scalar path agrees with the vectorized one used
at build time.

The module exists because two near-identically-named private tables of the same construction, at
different widths, collided once in this project and surfaced as an `IndexError` a long way from its
cause.
"""
import itertools
from math import comb

import numpy as np
import pytest

from version_4.src.jit.ranking import binomials, colex_rank, ranks

FOUR = binomials(52, 4)
SIX = binomials(52, 6)


# --- the table -------------------------------------------------------------------------------------

def test_the_table_is_pascals_triangle():
    for n in (0, 1, 5, 13, 52):
        for k in range(5):
            assert FOUR[n, k] == comb(n, k)


def test_one_builder_serves_both_widths():
    """The collision this module exists to prevent: same construction, two widths, one function."""
    assert FOUR.shape == (53, 5)
    assert SIX.shape == (53, 7)
    assert np.array_equal(FOUR, SIX[:, :5])


# --- the ranking ------------------------------------------------------------------------------------

def test_four_card_ranking_is_a_bijection():
    """A collision would make two holdings share a row, which nothing downstream would notice."""
    seen = np.zeros(270_725, dtype=bool)
    for combo in itertools.combinations(range(52), 4):
        seen[int(colex_rank(np.array(combo), FOUR, 4))] = True
    assert seen.all()


def test_six_card_ranking_spans_its_range():
    assert int(colex_rank(np.array([0, 1, 2, 3, 4, 5]), SIX, 6)) == 0
    assert int(colex_rank(np.array([46, 47, 48, 49, 50, 51]), SIX, 6)) == 20_358_519


def test_the_order_is_colexicographic_not_combinations_order():
    """
    They agree at both ends and differ in between, so a build loop using a running counter looks
    right on any spot check of the first or last row and is wrong everywhere else.
    """
    assert int(colex_rank(np.array([0, 1, 2, 4]), FOUR, 4)) == 1
    assert int(colex_rank(np.array([0, 1, 2, 5]), FOUR, 4)) != 2      # lexicographic would say 2


def test_the_compiled_and_vectorised_paths_agree():
    """Build sites use the array form; hot loops use the scalar one. They must not diverge."""
    generator = np.random.default_rng(0)
    block = np.array([sorted(generator.choice(52, size=4, replace=False)) for _ in range(500)])
    vector = ranks(block, FOUR, 4)
    for row, expected in zip(block, vector.tolist()):
        assert int(colex_rank(row, FOUR, 4)) == expected


def test_the_vectorised_path_sorts_for_you():
    """A build site has no reason to have sorted already; a hot loop always has."""
    assert int(ranks(np.array([[9, 2, 40, 7]]), FOUR, 4)[0]) == \
           int(colex_rank(np.array([2, 7, 9, 40]), FOUR, 4))


def test_the_scalar_path_assumes_sortedness():
    """
    Stated because it is the caller's job: re-sorting inside a routine this hot would double its
    cost, and every caller already has the values sorted for another reason.
    """
    assert int(colex_rank(np.array([2, 7, 9, 40]), FOUR, 4)) != \
           int(colex_rank(np.array([40, 9, 7, 2]), FOUR, 4))
