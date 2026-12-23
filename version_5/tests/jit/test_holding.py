"""
The packed holding (DESIGN.md §6.6).

version_4's two representations of a holding are consolidated into this one, so what matters is that
the chosen representation actually supports all three operations the two had between them -- distinct
ranks, remove a card, count what is left -- and that packing round-trips.

Checked exhaustively wherever the space allows. A holding over five ranks with at most two of each is
small enough to enumerate completely, and that is where the bit arithmetic is proved; the standard
size is then checked on real hands.
"""
from itertools import combinations_with_replacement

import numpy as np
import pytest

from version_5.src.jit import holding
from version_5.src.rules.size import MINI, STANDARD, Size


def pack(ranks):
    values = np.array(list(ranks) or [0], dtype=np.int64)
    return holding.pack_ranks(values, len(ranks))


# --- the three operations version_4 had twice ----------------------------------------------------

@pytest.mark.parametrize('size', [2, 3, 4])
def test_count_distinct_and_total_agree_with_the_obvious_answer(size):
    """Exhaustive over every multiset of `size` cards from five ranks."""
    for ranks in combinations_with_replacement(range(5), size):
        got = pack(ranks)
        assert holding.total(got) == len(ranks)
        assert holding.distinct(got) == len(set(ranks))
        for rank in range(5):
            assert holding.count_of(got, rank) == ranks.count(rank)
            assert bool(holding.has(got, rank)) == (rank in ranks)


def test_remove_takes_exactly_one_card():
    for ranks in combinations_with_replacement(range(5), 4):
        got = pack(ranks)
        for rank in set(ranks):
            after = holding.remove(got, rank)
            assert holding.total(after) == len(ranks) - 1
            assert holding.count_of(after, rank) == ranks.count(rank) - 1
            for other in set(ranks) - {rank}:
                assert holding.count_of(after, other) == ranks.count(other)


def test_add_and_remove_invert_each_other():
    for ranks in combinations_with_replacement(range(6), 3):
        got = pack(ranks)
        for rank in range(6):
            assert holding.remove(holding.add(got, rank), rank) == got


def test_unpack_returns_the_multiset_that_was_packed():
    out = np.zeros(16, dtype=np.int64)
    for ranks in combinations_with_replacement(range(5), 4):
        count = holding.unpack(pack(ranks), 5, out)
        assert count == len(ranks)
        assert list(out[:count]) == sorted(ranks), 'unpack is ascending and complete'


def test_an_empty_holding_is_zero_and_reports_nothing():
    got = holding.empty()
    assert got == 0
    assert holding.total(got) == 0
    assert holding.distinct(got) == 0
    for rank in range(13):
        assert not holding.has(got, rank)


# --- the representation is also the key ----------------------------------------------------------

def test_different_multisets_pack_to_different_keys():
    """
    What makes this representation a key rather than merely a container: it is injective. §6.6's
    second duplication disappears because a holding does not have to be packed into a key -- it is
    one -- and that only holds if distinct holdings stay distinct.
    """
    seen = {}
    for size in range(1, 5):
        for ranks in combinations_with_replacement(range(13), size):
            got = int(pack(ranks))
            assert got not in seen, f'{ranks} and {seen.get(got)} packed to the same key'
            seen[got] = ranks
    assert len(seen) > 1000


def test_a_packed_holding_stays_non_negative():
    """§6.6 keeps keys inside the non-negative int64 range; the top nibble is never reached here."""
    full = pack(tuple(rank for rank in range(13) for _ in range(4)))
    assert full > 0, 'a full deck packs inside the non-negative range'
    for rank in range(13):
        assert holding.count_of(full, rank) == 4, 'and every nibble is still readable'
    # `total` is deliberately not asserted: 52 cards exceeds MAX_COUNT, so the nibble sum overflows
    # its nibble. That is the documented bound rather than a defect, and no holding in play reaches
    # it -- six cards are dealt. What must survive past the bound is `count_of`, which is per nibble.


# --- real hands, at both sizes --------------------------------------------------------------------

@pytest.mark.parametrize('size', [STANDARD, MINI], ids=['standard', 'mini'])
def test_cards_pack_by_rank_and_ignore_suit(size):
    """§3.2: the play reads no suit, so two cards of one rank are the same card to a holding."""
    same_rank = np.array([0, 1], dtype=np.int64)          # two suits of rank 0
    got = holding.pack_cards(same_rank, 2, size.suits)
    assert holding.count_of(got, 0) == 2
    assert holding.distinct(got) == 1
    assert holding.total(got) == 2


def test_packing_cards_matches_packing_their_ranks():
    cards = np.array([0, 5, 9, 40, 41, 51], dtype=np.int64)
    ranks = np.array([c // STANDARD.suits for c in cards], dtype=np.int64)
    assert holding.pack_cards(cards, 6, STANDARD.suits) == holding.pack_ranks(ranks, 6)


# --- the bounds, refused where a person supplies them ----------------------------------------------

def test_a_size_this_representation_cannot_carry_is_refused():
    """
    §6.5 puts the check on the readable side, so the kernel never pays for it -- but the check has to
    exist somewhere, because exceeding a nibble corrupts a neighbouring rank silently (§3.7).
    """
    holding.check(STANDARD)
    holding.check(MINI)
    with pytest.raises(ValueError, match='at most 16 ranks'):
        holding.check(Size(ranks=17, suits=2, dealt=3, kept=2, jack=None))
    with pytest.raises(ValueError, match='at most 15 of one rank'):
        holding.check(Size(ranks=4, suits=16, dealt=3, kept=2, jack=None))


def test_removing_a_rank_that_is_not_held_is_the_documented_hazard():
    """
    Stated as a test because it is the sharp edge of the representation: the borrow is silent, and
    the reason `remove` says the caller checks `has` first.
    """
    got = pack((3, 3))
    assert holding.count_of(got, 3) == 2
    broken = holding.remove(holding.remove(holding.remove(got, 3), 3), 3)
    assert holding.count_of(broken, 3) == 15, 'it borrowed rather than raising'
    assert broken != got
