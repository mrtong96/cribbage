"""
Invariants over the core primitives (DESIGN.md §8.4).

The scoring tests never touch suit rotation, the 169-class abstraction, or the round trip
that lets a canonical discard be named in real cards. Those are cheap to assert and are
exactly where a silent bug would not show up in any aggregate metric.
"""
import itertools
import random

import numpy as np
import pytest

from version_3.src.core import cards, pairs, seats as seats_module, tables
from version_3.src.core.seats import DEALER, NON_DEALER, SEATS
from version_3.src.game import driver


# --------------------------------------------------------------------------------------
# suit rotation
# --------------------------------------------------------------------------------------

def random_hand(rng: random.Random, size: int = 6) -> list[int]:
    return rng.sample([int(c) for c in cards.get_deck()], size)


@pytest.mark.parametrize('seed', range(100))
def test_rotation_round_trip(seed):
    """
    §5.6: the mapping has to name a canonical discard in the cards actually held, or a solved
    policy tells the player to discard cards they do not have.
    """
    rng = random.Random(seed)
    hand = random_hand(rng)

    rotated, source = cards.rotate_with_mapping(hand)

    assert len(rotated) == len(source) == len(hand)
    # `source` is a permutation of the original hand
    assert sorted(int(c) for c in source) == sorted(hand)
    # position i of each array describes the same physical card, so ranks must agree —
    # rotation relabels suits and nothing else
    assert list(cards.get_ranks(rotated)) == list(cards.get_ranks(source))

    # picking a discard by canonical index yields cards from the original hand
    for left, right in tables.DISCARD_PAIRS:
        actual = {int(source[left]), int(source[right])}
        assert actual <= set(hand)
        assert len(actual) == 2


@pytest.mark.parametrize('seed', range(100))
def test_rotation_is_canonical_and_idempotent(seed):
    rng = random.Random(seed)
    hand = random_hand(rng)
    rotated = cards.get_suit_rotation(hand)

    # canonicalizing an already-canonical hand changes nothing
    assert list(cards.get_suit_rotation(rotated)) == list(rotated)
    # and is stable under reordering the input
    shuffled = hand[:]
    rng.shuffle(shuffled)
    assert list(cards.get_suit_rotation(shuffled)) == list(rotated)


@pytest.mark.parametrize('seed', range(50))
def test_relabelling_suits_gives_the_same_rotation(seed):
    """The defining property: two hands differing only by a suit relabelling are one class."""
    rng = random.Random(seed)
    hand = random_hand(rng)

    permutation = list(range(cards.NUM_SUITS))
    rng.shuffle(permutation)
    relabelled = [(permutation[c >> 4] << 4) | (c & 0xF) for c in hand]

    assert list(cards.get_suit_rotation(hand)) == list(cards.get_suit_rotation(relabelled))


def test_keep_maps_to_a_rank_combo():
    """A 4-card keep resolves to one of the 1820 pegging classes, suits ignored."""
    assert cards.NUM_RANK_COMBOS == 1820
    rng = random.Random(0)
    for _ in range(200):
        keep = random_hand(rng, 4)
        index = cards.rank_combo_index(keep)
        assert sorted(cards.RANK_COMBOS[index]) == sorted(int(c) & 0xF for c in keep)
        assert cards.RANK_COMBO_COUNTS[index].sum() == 4


# --------------------------------------------------------------------------------------
# the 169-class pair abstraction
# --------------------------------------------------------------------------------------

def test_pair_classes_partition_the_deck():
    counts = pairs.build_vector_counts()
    assert counts.sum() == 1326  # C(52, 2)
    assert len(counts) == pairs.NUM_PAIR_CLASSES


def test_pair_index_ignores_card_order():
    deck = [int(c) for c in cards.get_deck()]
    rng = random.Random(0)
    for _ in range(500):
        a, b = rng.sample(deck, 2)
        assert (pairs.convert_cards_to_vector_index(a, b)
                == pairs.convert_cards_to_vector_index(b, a))


@pytest.mark.parametrize('seed', range(50))
def test_blocker_counts_sum_to_remaining_pairs(seed):
    """Holding 6 cards leaves C(46,2) = 1035 pairs available to the opponent."""
    rng = random.Random(seed)
    hand = random_hand(rng)

    matrix = pairs.build_card_pair_matrix_counts()
    vector = pairs.build_vector_counts(matrix)

    blocked = pairs.build_blocker_counts(vector, matrix, hand)
    assert blocked.sum() == 1035
    assert (blocked >= 0).all()
    # version_2's bug: the shared count vector must not be mutated by this call
    assert vector.sum() == 1326


def test_batched_blockers_match_the_loop():
    rng = random.Random(0)
    hands = [random_hand(rng) for _ in range(32)]

    matrix = pairs.build_card_pair_matrix_counts()
    vector = pairs.build_vector_counts(matrix)

    expected = np.stack([pairs.build_blocker_counts(vector, matrix, h) for h in hands])
    got = pairs.build_blocker_counts_batch(
        vector,
        matrix,
        np.array(hands, dtype=np.int8),
        np.stack([pairs.pair_indexes(h) for h in hands]),
    )
    assert np.array_equal(expected, got)
    assert vector.sum() == 1326


def test_discard_pair_enumeration_is_shared():
    """
    §5.6: node construction and serving must agree on the order of the 15 discards. They can
    only do that if there is exactly one enumeration, so assert it is the obvious one.
    """
    assert tables.NUM_DISCARDS == 15
    assert tables.DISCARD_PAIRS == tuple(itertools.combinations(range(6), 2))


def test_blocker_dtype_bounds_hold():
    """
    `pairs.BLOCKER_DTYPE` is chosen as narrowly as the value bounds allow, because the gathers
    that use it are memory-bound. If the abstraction ever changes so those bounds no longer
    hold, this fails loudly instead of overflowing in silence.
    """
    matrix = pairs.build_card_pair_matrix_counts()
    vector = pairs.build_vector_counts(matrix)

    assert vector.max() == pairs.MAX_PAIRS_PER_CLASS
    assert matrix.max() == pairs.MAX_CLASS_PAIRS_PER_CARD

    # worst-case intermediate while accumulating a 6-card hand's blockers
    held, corrections = 6, len(tables.DISCARD_PAIRS)
    low = int(vector.min()) - held * int(matrix.max())
    high = int(vector.max()) + corrections

    info = np.iinfo(pairs.BLOCKER_DTYPE)
    assert info.min < low and high < info.max, (
        f'{pairs.BLOCKER_DTYPE.__name__} cannot hold blocker intermediates [{low}, {high}]'
    )


@pytest.mark.parametrize('seed', range(20))
def test_blocker_values_stay_in_range(seed):
    """Final counts are a number of remaining pairs, so they are in [0, 12]."""
    rng = random.Random(seed)
    hands = np.array([random_hand(rng) for _ in range(64)], dtype=np.int8)

    matrix = pairs.build_card_pair_matrix_counts()
    vector = pairs.build_vector_counts(matrix)
    blocked = pairs.build_blocker_counts_batch(
        vector.astype(pairs.BLOCKER_DTYPE),
        matrix.astype(pairs.BLOCKER_DTYPE),
        hands,
        np.stack([pairs.pair_indexes(h) for h in hands]),
    )
    assert blocked.min() >= 0
    assert blocked.max() <= pairs.MAX_PAIRS_PER_CLASS
    assert (blocked.sum(axis=1) == 1035).all()


# --------------------------------------------------------------------------------------
# the seat/role translation (§12.1's recurring trap)
# --------------------------------------------------------------------------------------

def test_roles_round_trip_for_either_deal():
    """
    `DEALER`/`NON_DEALER` name a seat *and* a role, and both are the same two ints, so nothing
    stops one being used where the other was meant. Five bugs have come from a hand-written
    translation; this is the translation, and it is asserted rather than reasoned about.
    """
    for dealing_seat in SEATS:
        roles = seats_module.Roles(dealer=dealing_seat)

        assert roles.seat_of(DEALER) == dealing_seat
        assert roles.seat_of(NON_DEALER) == seats_module.other(dealing_seat)
        assert roles.role_of(dealing_seat) == DEALER
        assert roles.role_of(seats_module.other(dealing_seat)) == NON_DEALER
        assert roles.pone == seats_module.other(dealing_seat)

        # the two directions undo each other
        for seat in SEATS:
            assert roles.seat_of(roles.role_of(seat)) == seat
        for role in SEATS:
            assert roles.role_of(roles.seat_of(role)) == role


def test_roles_reindexes_without_losing_anyone():
    for dealing_seat in SEATS:
        roles = seats_module.Roles(dealer=dealing_seat)
        by_seat = {NON_DEALER: 'seat0', DEALER: 'seat1'}

        by_role = roles.by_role(by_seat)
        assert set(by_role) == set(SEATS), 'a re-index dropped a player'
        assert by_role[roles.role_of(NON_DEALER)] == 'seat0'
        assert by_role[roles.role_of(DEALER)] == 'seat1'
        assert roles.by_seat(by_role) == by_seat, 're-indexing must be reversible'


def test_the_deal_actually_alternates_the_roles():
    """The guard that would have caught the crib going to one seat every hand."""
    board = driver.Board()
    players = {seat: _Lowest() for seat in SEATS}
    result = driver.play_game(players, np.random.default_rng(4), first_dealer=DEALER)

    dealers = [hand.dealer for hand in result.hands]
    assert dealers == [DEALER if index % 2 == 0 else NON_DEALER
                       for index in range(len(dealers))]
    # and only the dealing seat ever scores a crib
    for hand in result.hands:
        for seat, points, reason in hand.events:
            if reason == driver.CRIB:
                assert seat == hand.dealer, 'the crib went to the seat that did not deal'


class _Lowest:
    def discard(self, context):
        return tuple(sorted(context.hand)[:2])

    def play(self, context):
        return min(context.legal_plays())
