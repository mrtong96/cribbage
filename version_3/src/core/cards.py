"""
Card primitives.

Ported from version_2/card.py, with the additions version_3 needs:
    * `rotate_with_mapping` also returns which actual card each canonical card came from.
      v2 threw that away, which makes it impossible to name a canonical discard in terms of
      the cards a player is actually holding — see DESIGN.md §5.6.
    * rank-multiset indexing: a 4-card keep -> one of 1820 classes, the key the pegging stage
      works in. Pegging scoring is purely rank-based, so this reduction is exact (§9.3.2).

Encoding is version_2's: `suit << 4 | rank`, so the raw ints are sparse (0-12, 16-28, ...).
"""
import functools
import itertools

import numpy as np

SUITS = 'CSDH'
RANKS = 'A23456789TJQK'
VALUES = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10], dtype=np.int8)
#: the same values as plain ints. Indexing the numpy array returns a numpy scalar, and
#: converting one costs more than the comparison it feeds in the pegging inner loop.
RANK_VALUES: tuple[int, ...] = tuple(int(v) for v in VALUES)

NUM_RANKS = 13
NUM_SUITS = 4
DECK_SIZE = 52

JACK = RANKS.index('J')


def get_card_num(rank: str, suit: str) -> np.int8:
    return np.int8(SUITS.index(suit) << 4 | RANKS.index(rank))


def get_deck() -> np.array:
    return np.array([get_card_num(rank, suit) for suit in SUITS for rank in RANKS], dtype=np.int8)


def get_ranks(cards) -> np.array:
    return np.asarray(cards, dtype=np.int8) & 0xF


def get_suits(cards) -> np.array:
    return np.asarray(cards, dtype=np.int8) >> 4


def card_to_index(card_num: int) -> int:
    """Dense 0..51 index; the raw encoding is sparse."""
    return (int(card_num) >> 4) * NUM_RANKS + (int(card_num) & 0xF)


def format_cards(cards) -> str:
    return ' '.join(f'{RANKS[int(c) & 0xF]}{SUITS[int(c) >> 4]}' for c in cards)


def parse_card(card_str: str) -> int:
    """'5H' -> the raw int."""
    return int(get_card_num(card_str[0], card_str[1]))


# --------------------------------------------------------------------------------------
# suit rotation
# --------------------------------------------------------------------------------------

def rotate_with_mapping(cards) -> tuple[np.array, np.array]:
    """
    Canonicalize a set of cards under suit relabelling.

    Returns `(rotated, source)` where `source[i]` is the actual card that `rotated[i]`
    stands for. Every combination in the same rotation class scores identically, because the
    deck is symmetric under relabelling suits and the starter is drawn from a set that is
    symmetric too.

    Ties — two suits holding identical rank sets — are broken by suit id so the mapping is
    deterministic. The ambiguity is harmless (the cards it would swap are interchangeable for
    every purpose) but it has to be resolved the same way every time or the §5.6 round trip
    is flaky rather than failing.
    """
    sorted_cards = sorted(int(c) for c in cards)

    by_suit: list[list[int]] = [[] for _ in range(NUM_SUITS)]
    for card in sorted_cards:
        by_suit[card >> 4].append(card)

    # suits with fewer cards sort first; empty suits therefore take the low indexes, which is
    # version_2's convention and keeps the rotation-class counts in DESIGN.md §2.1 valid
    suit_order = sorted(
        range(NUM_SUITS),
        key=lambda suit: (tuple(card & 0xF for card in by_suit[suit]), suit),
    )

    relabelled = []
    for new_suit, old_suit in enumerate(suit_order):
        for card in by_suit[old_suit]:
            relabelled.append(((new_suit << 4) | (card & 0xF), card))
    # rotated values are distinct, so this sort is total
    relabelled.sort()

    rotated = np.array([pair[0] for pair in relabelled], dtype=np.int8)
    source = np.array([pair[1] for pair in relabelled], dtype=np.int8)
    return rotated, source


def get_suit_rotation(cards) -> np.array:
    """The canonical representative of `cards`. See `rotate_with_mapping`."""
    return rotate_with_mapping(cards)[0]


def build_card_rotation_mapping(num_cards: int) -> dict[tuple[int, ...], int]:
    """nCr(52, num_cards) tuples of cards -> dense rotation id."""
    deck = get_deck()
    card_rotation_mapping: dict[tuple[int, ...], int] = {}
    rotation_ids: dict[tuple[int, ...], int] = {}

    for combo in itertools.combinations(deck, num_cards):
        rotation = tuple(int(c) for c in get_suit_rotation(combo))
        if rotation not in rotation_ids:
            rotation_ids[rotation] = len(rotation_ids)
        card_rotation_mapping[tuple(int(c) for c in combo)] = rotation_ids[rotation]

    return card_rotation_mapping


# --------------------------------------------------------------------------------------
# rank multisets: the state space the pegging stage works in
# --------------------------------------------------------------------------------------

RANK_COMBOS: list[tuple[int, ...]] = sorted(
    {tuple(sorted(combo)) for combo in itertools.product(range(NUM_RANKS), repeat=4)}
)
RANK_COMBO_TO_INDEX: dict[tuple[int, ...], int] = {combo: i for i, combo in enumerate(RANK_COMBOS)}
NUM_RANK_COMBOS = len(RANK_COMBOS)  # 1820

RANK_COMBO_ARRAY = np.array(RANK_COMBOS, dtype=np.int8)

# (1820, 13) rank histograms, used to reject infeasible dealer/non-dealer hand pairs
RANK_COMBO_COUNTS = np.zeros((NUM_RANK_COMBOS, NUM_RANKS), dtype=np.int8)
for _i, _combo in enumerate(RANK_COMBOS):
    for _rank in _combo:
        RANK_COMBO_COUNTS[_i, _rank] += 1


@functools.cache
def rank_combo_index_from_ranks(ranks: tuple[int, ...]) -> int:
    return RANK_COMBO_TO_INDEX[tuple(sorted(int(r) for r in ranks))]


def rank_combo_index(cards) -> int:
    """4 cards (any encoding) -> 0..1819."""
    return rank_combo_index_from_ranks(tuple(int(c) & 0xF for c in cards))
