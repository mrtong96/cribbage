import functools
import itertools

import numpy as np
import functools

import card

# Given a pair of cards, convert them to a 13x13 mapping
@functools.cache
def convert_cards_to_vector_index(card1: np.int8, card2: np.int8) -> int:
    card1 = int(card1)
    card2 = int(card2)

    rank1 = card1 & 0xf
    rank2 = card2 & 0xf
    if rank1 == rank2:
        return 14 * rank1

    min_rank = min(rank1, rank2)
    max_rank = max(rank1, rank2)
    if card1 >> 4 == card2 >> 4:
        return min_rank * 13 + max_rank
    else:
        return max_rank * 13 + min_rank

def build_vector_counts() -> np.array:
    """
    Get counts of how often the 169 combinations show up
    :return:
    """
    vector_counts = np.zeros((169,), dtype=np.int32)
    deck = card.get_deck()
    for combo in itertools.combinations(deck, 2):
        vector_index = convert_cards_to_vector_index(*combo)
        vector_counts[vector_index] += 1
    return vector_counts

def build_card_pair_matrix_counts() -> np.array:
    matrix_counts = np.zeros((64, 169), dtype=np.int32)
    deck = card.get_deck()
    for combo in itertools.combinations(deck, 2):
        vector_index = convert_cards_to_vector_index(*combo)
        matrix_counts[combo[0], vector_index] += 1
        matrix_counts[combo[1], vector_index] += 1
    return matrix_counts

def build_blocker_vector(
        vector_counts: np.array,
        card_pair_matrix_counts: np.array,
        blocker_cards: np.array
) -> np.array:
    """
    Given that we have a set of blocker cards, give the new counts

    Args:
        vector_counts: 169-length vector of how many nCr(52, 2) card combinations fit that index
        card_pair_matrix_counts: mapping of [card as np.int8 -> how many combinations include that card]
        blocker_cards: list of the cards that we are blocking
    """
    # inclusion/exclusion principle. Should be easy since there are only up to combinations of 2
    for blocker_card in blocker_cards:
        vector_counts -= card_pair_matrix_counts[blocker_card, :]
    for blocker_card_combo in itertools.combinations(blocker_cards, 2):
        vector_counts[convert_cards_to_vector_index(*blocker_card_combo)] += 1

    return vector_counts

