"""
The quotient ladder's primitives and its `PEGGING` rung (M3, DESIGN.md §6.3).

**Everything here is checked by round trip and by density**, because those are the two ways an index
fails. A round trip that is tested into existence rather than constructed as one returns a legal
holding -- the right shape of the wrong hand -- and nothing downstream notices (§3.7). A ranking
that is injective but not dense wastes a table; one that is dense but not injective aliases two
classes onto one slot and reports nothing.

Exhaustive wherever the space allows it, which at the reduced sizes is everywhere.
"""
import itertools
from math import comb

import numpy as np
import pytest

from version_6.src.jit import indexing
from version_6.src.rules.size import MINI, NARROW, STANDARD, TINY


def test_binomials_are_binomials():
    got = indexing.binomials(20, 6)
    for n in range(21):
        for k in range(7):
            assert got[n, k] == comb(n, k)
    assert not got.flags.writeable, 'a shared table a caller could write into is a silent corruption'


def test_graded_offsets_are_the_documented_ones():
    assert indexing.graded_offsets(13, 4).tolist() == [0, 1, 14, 105, 560, 2380]
    assert indexing.graded_offsets(5, 2).tolist() == [0, 1, 6, 21]


@pytest.mark.parametrize('most,take', [(8, 3), (10, 4), (13, 4), (16, 5)])
def test_colex_is_a_dense_bijection(most, take):
    """Every strictly increasing selection, ranked and unranked, with no gap and no collision."""
    binom = indexing.binomials(most + take, take)
    out = np.zeros(take, dtype=np.int64)
    seen = {}
    for pick in itertools.combinations(range(most), take):
        row = np.array(pick, dtype=np.int64)
        at = int(indexing.colex_index(row, take, binom))
        assert at not in seen, f'{pick} and {seen.get(at)} both rank {at}'
        seen[at] = pick
        indexing.colex_unindex(at, take, binom, out)
        assert out.tolist() == list(pick), 'the inverse must return what was ranked'
    assert sorted(seen) == list(range(comb(most, take))), 'dense, with no gap'


@pytest.mark.parametrize('ranks,take', [(5, 2), (5, 4), (13, 3), (13, 4)])
def test_multiset_is_a_dense_bijection(ranks, take):
    """Every non-decreasing selection, which is what a holding of ranks is."""
    binom = indexing.binomials(ranks + take, take)
    out = np.zeros(take, dtype=np.int64)
    seen = {}
    for pick in itertools.combinations_with_replacement(range(ranks), take):
        row = np.array(pick, dtype=np.int64)
        at = int(indexing.multiset_index(row, take, binom))
        assert at not in seen, f'{pick} and {seen.get(at)} both rank {at}'
        seen[at] = pick
        indexing.multiset_unindex(at, take, binom, out)
        assert out.tolist() == list(pick)
    assert sorted(seen) == list(range(comb(ranks + take - 1, take)))


@pytest.mark.parametrize('ranks,largest', [(5, 2), (5, 4), (13, 4)])
def test_the_graded_index_is_dense_across_sizes(ranks, largest):
    """
    One index over every holding size, which is what a hand being played down needs.

    Injective *across* sizes as well as within them: a two-card holding and a three-card holding
    must never rank the same, or a pegging key changes meaning as the hand shortens.
    """
    binom = indexing.binomials(ranks + largest, largest)
    offsets = indexing.graded_offsets(ranks, largest)
    out = np.zeros(largest, dtype=np.int64)
    seen = {}
    for take in range(largest + 1):
        for pick in itertools.combinations_with_replacement(range(ranks), take):
            row = np.array(list(pick) + [0] * (largest - take), dtype=np.int64)
            at = int(indexing.graded_index(row, take, offsets, binom))
            assert at not in seen, f'{pick} collides with {seen.get(at)}'
            seen[at] = pick
            n = int(indexing.graded_unindex(at, offsets, largest, binom, out))
            assert n == take and out[:n].tolist() == list(pick)
    assert sorted(seen) == list(range(int(offsets[largest + 1]))), 'dense over the whole span'


@pytest.mark.parametrize('size', [TINY, MINI, NARROW, STANDARD])
def test_the_pegging_rung_counts_what_it_should(size):
    assert indexing.pegging_count(size, size.kept) == comb(size.ranks + size.kept - 1, size.kept)


def test_the_standard_pegging_rung_is_the_documented_count():
    assert indexing.pegging_count(STANDARD, 4) == 1820, 'C(16, 4), as §6.3 states'


@pytest.mark.parametrize('size', [TINY, MINI, NARROW])
def test_the_pegging_rung_round_trips_over_every_holding(size):
    """
    Exhaustive over every holding of real cards, not every rank multiset.

    The distinction matters: many holdings map to one class, and what must round trip is that the
    representative `unindex` returns ranks back to the class it came from.
    """
    binom = indexing.pegging_tables(size, size.kept)
    scratch = np.zeros(size.kept, dtype=np.int64)
    out = np.zeros(size.kept, dtype=np.int64)
    seen = set()
    for pick in itertools.combinations(range(size.deck), size.kept):
        cards = np.array(pick, dtype=np.int64)
        at = int(indexing.pegging_index(cards, size.kept, size.suits, binom, scratch))
        assert 0 <= at < indexing.pegging_count(size, size.kept)
        seen.add(at)
        assert indexing.pegging_unindex(at, size.kept, size.suits, binom, out), \
            'a class a real holding reached must have a representative'
        assert len(set(out.tolist())) == size.kept, 'a representative is a legal holding'
        back = int(indexing.pegging_index(out, size.kept, size.suits, binom, scratch))
        assert back == at, 'the representative ranks back to its own class'
    assert seen == {at for at in range(indexing.pegging_count(size, size.kept))
                    if indexing.pegging_unindex(at, size.kept, size.suits, binom, out)}, \
        'exactly the dealable classes are reached, and `unindex` agrees about which those are'


def test_the_index_space_is_suit_independent_and_the_deck_is_not():
    """
    Every multiset has an index; a deck with too few suits cannot deal all of them.

    At two suits and four cards kept, the 13 four-of-a-kinds and the 156 three-plus-one are
    unreachable -- 169 of 1,820. `unindex` must say so rather than writing `rank * suits + seen`
    past the rank and handing back a legal holding of the wrong ranks.
    """
    binom = indexing.pegging_tables(NARROW, 4)
    out = np.zeros(4, dtype=np.int64)
    dealable = sum(indexing.pegging_unindex(at, 4, NARROW.suits, binom, out)
                   for at in range(indexing.pegging_count(NARROW, 4)))
    assert indexing.pegging_count(NARROW, 4) == 1820, 'the space does not shrink with the deck'
    assert dealable == 1820 - 169
    assert all(indexing.pegging_unindex(at, 4, STANDARD.suits, binom, out)
               for at in range(1820)), 'four suits deal every class'


def test_the_pegging_rung_ignores_suits_entirely():
    """Two holdings differing only in suit are one class, because the play reads no suit."""
    binom = indexing.pegging_tables(STANDARD, 4)
    scratch = np.zeros(4, dtype=np.int64)
    first = np.array([0, 4, 8, 12], dtype=np.int64)
    second = np.array([1, 5, 9, 13], dtype=np.int64)
    assert (indexing.pegging_index(first, 4, STANDARD.suits, binom, scratch)
            == indexing.pegging_index(second, 4, STANDARD.suits, binom, scratch))


def test_the_pegging_rung_does_not_ignore_ranks():
    binom = indexing.pegging_tables(STANDARD, 4)
    scratch = np.zeros(4, dtype=np.int64)
    first = np.array([0, 4, 8, 12], dtype=np.int64)
    second = np.array([0, 4, 8, 16], dtype=np.int64)
    assert (indexing.pegging_index(first, 4, STANDARD.suits, binom, scratch)
            != indexing.pegging_index(second, 4, STANDARD.suits, binom, scratch))


@pytest.mark.parametrize('size', [TINY, MINI, NARROW, STANDARD])
def test_the_flush_rung_counts_the_multisets_plus_the_distinct_sets(size):
    """A flush forces distinct ranks, so it adds one class per rank *set*, not per multiset."""
    want = indexing.pegging_count(size, size.kept)
    if size.kept <= size.ranks:
        want += comb(size.ranks, size.kept)
    assert indexing.count(size, indexing.FLUSH, size.kept) == want


def test_the_standard_flush_rung_is_the_documented_count():
    assert indexing.count(STANDARD, indexing.FLUSH, 4) == 2535, 'as §6.3 states'


def test_the_two_rungs_agree_on_everything_that_is_not_a_flush():
    """
    A non-flush holding ranks where `PEGGING` puts it, so the lower half of the index is shared.

    That is what lets a consumer needing only ranks read either rung without a conversion.
    """
    rng = np.random.default_rng(2)
    for _ in range(300):
        pick = rng.choice(STANDARD.deck, size=4, replace=False).tolist()
        if len({card % STANDARD.suits for card in pick}) == 1:
            continue
        assert (indexing.index_of(STANDARD, indexing.FLUSH, pick)
                == indexing.index_of(STANDARD, indexing.PEGGING, pick))


def test_a_flush_ranks_above_every_multiset():
    flush = indexing.index_of(STANDARD, indexing.FLUSH, (3, 11, 27, 35))
    assert flush >= indexing.pegging_count(STANDARD, 4)
    assert flush < indexing.count(STANDARD, indexing.FLUSH, 4)


@pytest.mark.parametrize('size', [TINY, MINI, NARROW])
@pytest.mark.parametrize('rung', [indexing.PEGGING, indexing.FLUSH])
def test_every_rung_round_trips_over_every_holding(size, rung):
    """Exhaustive: every real holding ranks, and every reachable class names itself back."""
    reached = set()
    for pick in itertools.combinations(range(size.deck), size.kept):
        at = indexing.index_of(size, rung, pick)
        assert 0 <= at < indexing.count(size, rung, size.kept)
        reached.add(at)
        back = indexing.unindex(size, rung, size.kept, at)
        assert back is not None, 'a class a real holding reached must have a representative'
        assert len(set(back)) == size.kept, 'a representative is a legal holding'
        assert indexing.index_of(size, rung, back) == at, 'and it ranks back to its own class'
    dealable = {at for at in range(indexing.count(size, rung, size.kept))
                if indexing.unindex(size, rung, size.kept, at) is not None}
    assert reached == dealable, '`unindex` and the enumeration agree about what this deck deals'


@pytest.mark.parametrize('size', [TINY, MINI])
@pytest.mark.parametrize('rung', [indexing.PEGGING, indexing.FLUSH])
def test_cardinalities_sum_to_every_holding(size, rung):
    """
    The Jacobian of the quotient map: the classes partition the holdings, so the counts sum.

    A distribution over classes built without this is a prior over *classes* where the game deals
    over *holdings*.
    """
    got = indexing.cardinalities(size, rung, size.kept)
    assert got.sum() == comb(size.deck, size.kept)
    assert (got[[at for at in range(len(got))
                 if indexing.unindex(size, rung, size.kept, at) is not None]] > 0).all()


def test_a_flush_class_holds_exactly_one_holding_per_suit():
    got = indexing.cardinalities(MINI, indexing.FLUSH, MINI.kept)
    base = indexing.pegging_count(MINI, MINI.kept)
    assert (got[base:] == MINI.suits).all(), 'one flush per suit and no other holding'


@pytest.mark.parametrize('rung', [indexing.PEGGING, indexing.FLUSH])
def test_holdings_is_index_aligned_with_index_of(rung):
    """The two orderings version_5 could not reconcile are one ordering by construction."""
    every = indexing.holdings(MINI, rung, MINI.kept)
    assert len(every) == indexing.count(MINI, rung, MINI.kept)
    for at, representative in enumerate(every):
        if representative is not None:
            assert indexing.index_of(MINI, rung, representative) == at


def test_the_full_rung_is_the_documented_count():
    assert indexing.full_count(STANDARD, 4) == 16432, 'as §6.3 states'
    assert indexing.shapes_of(4, 4) == ((4, 0, 0, 0), (3, 1, 0, 0), (2, 2, 0, 0),
                                        (2, 1, 1, 0), (1, 1, 1, 1))


def test_the_full_count_is_the_shapes_summed():
    """Each shape holds a multiset of rank sets within every run of equal size."""
    want = 715 + 3718 + 3081 + 7098 + 1820
    assert indexing.full_count(STANDARD, 4) == want


def test_relabelling_the_suits_does_not_change_the_class():
    """
    Two holdings are isomorphic exactly when their multisets of per-suit rank sets are equal.

    This is what makes the rung *exact* rather than an approximation: no rule reads which suit, only
    which cards share one.
    """
    cards = (0, 5, 10, 15)
    for swap in ({0: 1, 1: 0, 2: 3, 3: 2}, {0: 3, 1: 2, 2: 1, 3: 0}, {0: 2, 1: 3, 2: 0, 3: 1}):
        other = tuple(card // 4 * 4 + swap[card % 4] for card in cards)
        assert (indexing.index_of(STANDARD, indexing.FULL, other)
                == indexing.index_of(STANDARD, indexing.FULL, cards))


def test_a_different_suit_pattern_is_a_different_class():
    """One of each suit against all of one: isomorphic holdings share a shape, and these do not."""
    spread = indexing.index_of(STANDARD, indexing.FULL, (0, 5, 10, 15))
    flush = indexing.index_of(STANDARD, indexing.FULL, (0, 4, 8, 12))
    paired = indexing.index_of(STANDARD, indexing.FULL, (0, 1, 8, 9))
    assert len({spread, flush, paired}) == 3


@pytest.mark.parametrize('size', [TINY, MINI, NARROW])
def test_the_full_rung_round_trips_over_every_class(size):
    """
    Exhaustive both ways: every class names itself back, and every class is reached by a holding.

    The second half is what catches a table sized by `C(ranks, held)` rather than by the widest
    alphabet a run uses -- numba does not bounds-check, so reading past the end returns a plausible
    number and the index silently collapses a whole shape onto one class.
    """
    for at in range(indexing.full_count(size, size.kept)):
        back = indexing.unindex(size, indexing.FULL, size.kept, at)
        assert back is not None and len(set(back)) == size.kept
        assert indexing.index_of(size, indexing.FULL, back) == at
    reached = {indexing.index_of(size, indexing.FULL, pick)
               for pick in itertools.combinations(range(size.deck), size.kept)}
    assert len(reached) == indexing.full_count(size, size.kept), 'every class is dealable'


@pytest.mark.parametrize('size', [TINY, MINI])
def test_full_cardinalities_sum_to_every_holding(size):
    got = indexing.cardinalities(size, indexing.FULL, size.kept)
    assert got.sum() == comb(size.deck, size.kept)
    assert (got > 0).all(), 'no suit-isomorphism class is undealable'


def test_the_rungs_get_coarser_in_order():
    """Each rung distinguishes at least as much as the one below, which is what makes it a ladder."""
    counts = [indexing.count(STANDARD, rung, 4)
              for rung in (indexing.PEGGING, indexing.FLUSH, indexing.FULL)]
    assert counts == sorted(counts) and counts == [1820, 2535, 16432]


def test_the_nobs_rung_is_the_documented_count():
    assert indexing.count(STANDARD, indexing.NOBS, 4) == 3485, 'as §6.3 states'


def test_a_deck_with_no_jack_collapses_nobs_onto_flush():
    """The rule applies vacuously rather than being switched off by a flag somewhere else."""
    assert MINI.jack is None
    assert indexing.count(MINI, indexing.NOBS, 4) == indexing.count(MINI, indexing.FLUSH, 4)


def test_the_jack_counts_matter_and_not_only_their_sum():
    """
    Two holdings with two jacks each, differing only in how the other cards sit beside them.

    Nobs fires per suit and the starters available in a suit are the ranks not held *in that suit*,
    so one card in one jack suit and three in the other is not two and two. Summing the counts
    gives 3,419 classes where the show can tell 3,485 apart, which is how this was found.
    """
    one = (10 * 4 + 0, 10 * 4 + 1, 0 * 4 + 0, 1 * 4 + 0)
    two = (10 * 4 + 0, 10 * 4 + 1, 0 * 4 + 0, 1 * 4 + 1)
    assert sorted(card // 4 for card in one) == sorted(card // 4 for card in two), 'same ranks'
    assert (indexing.index_of(STANDARD, indexing.NOBS, one)
            != indexing.index_of(STANDARD, indexing.NOBS, two))
    assert (indexing.index_of(STANDARD, indexing.FLUSH, one)
            == indexing.index_of(STANDARD, indexing.FLUSH, two)), 'and FLUSH cannot tell them apart'


@pytest.mark.parametrize('size', [TINY, MINI, NARROW])
def test_the_nobs_rung_round_trips_over_every_class(size):
    for at in range(indexing.count(size, indexing.NOBS, size.kept)):
        back = indexing.unindex(size, indexing.NOBS, size.kept, at)
        assert back is not None and len(set(back)) == size.kept
        assert indexing.index_of(size, indexing.NOBS, back) == at
    reached = {indexing.index_of(size, indexing.NOBS, pick)
               for pick in itertools.combinations(range(size.deck), size.kept)}
    assert len(reached) == indexing.count(size, indexing.NOBS, size.kept)


@pytest.mark.parametrize('size', [TINY, MINI])
def test_nobs_cardinalities_sum_to_every_holding(size):
    got = indexing.cardinalities(size, indexing.NOBS, size.kept)
    assert got.sum() == comb(size.deck, size.kept)
    assert (got > 0).all()


def test_the_whole_ladder_is_ordered_coarsest_first():
    """Each rung distinguishes at least as much as the one below. That is what makes it a ladder."""
    counts = [indexing.count(STANDARD, rung, 4)
              for rung in (indexing.PEGGING, indexing.FLUSH, indexing.NOBS, indexing.FULL)]
    assert counts == [1820, 2535, 3485, 16432]
    assert counts == sorted(counts)


def test_each_rung_refines_the_one_below_it():
    """
    Holdings in one class at a finer rung are in one class at a coarser one.

    This is the property that makes picking a rung a choice of *sufficient statistic* rather than a
    trade of accuracy against size: a consumer reading less can always use a coarser index.
    """
    rng = np.random.default_rng(4)
    for pair in ((indexing.FULL, indexing.NOBS), (indexing.NOBS, indexing.FLUSH),
                 (indexing.FLUSH, indexing.PEGGING)):
        fine, coarse = pair
        seen = {}
        for _ in range(3000):
            pick = tuple(rng.choice(STANDARD.deck, size=4, replace=False).tolist())
            at = indexing.index_of(STANDARD, fine, pick)
            want = indexing.index_of(STANDARD, coarse, pick)
            assert seen.setdefault(at, want) == want, \
                f'one class at the finer rung split across the coarser one'
