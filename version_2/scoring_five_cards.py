import itertools

import card
import numpy as np
from collections import Counter
import card_pair

# Just here to score combinations of 5 cards

# score the five cards
def score(four_cards: np.array, last_card: np.int8, is_crib: bool=False) -> int:
    cards = np.array((*four_cards, last_card), dtype=np.int8)
    card_ranks = card.get_ranks(cards)
    card_values = card.VALUES[card_ranks]
    card_suits = card.get_suits(cards)

    total = 0
    total += compute_jack_score(card_ranks, is_crib)
    total += compute_same_cards_score(card_ranks)
    total += compute_run_score(card_ranks)
    total += compute_fifteen_score(card_values)
    total += compute_flush_score(card_suits, is_crib)

    return total

def compute_jack_score(card_ranks: np.array, is_crib: bool) -> int:
    # count it as part of the crib since the dealer gets the crib
    if is_crib and card_ranks[-1] == card.RANKS.index('J'):
        return 2
    return 0

def compute_same_cards_score(card_ranks: np.array) -> int:
    same_cards_score = 0
    for i in range(len(card_ranks)):
        for j in range(i+1, len(card_ranks)):
            if card_ranks[i] == card_ranks[j]:
                same_cards_score += 2
    return same_cards_score

def compute_run_score(card_ranks: np.array) -> int:
    rank_counts = sorted(list(Counter(card_ranks).items()), key=lambda x: x[0])
    rank_score = 0

    prev_rank = None
    run_length = 0
    run_count = 1
    for rank, count in rank_counts:
        # part of the run
        if prev_rank is None or rank == prev_rank + 1:
            run_length += 1
            run_count *= count
        # not part of the run, reset
        else:
            # if the current run ended at length >= 3, add it
            if run_length >= 3:
                rank_score += run_length * run_count

            run_length = 0
            run_count = 1

        # next iteration
        prev_rank = rank

    if run_length >= 3:
        rank_score += run_length * run_count

    return rank_score


def compute_fifteen_score(card_values: np.array) -> int:
    total_values = sum(card_values)
    fifteens_score = 0

    if total_values == 15:
        fifteens_score += 2

    for i in range(len(card_values)):
        # 4 cards
        if total_values - card_values[i] == 15:
            fifteens_score += 2
        for j in range(i+1, len(card_values)):
            # 2 cards
            if card_values[i] + card_values[j] == 15:
                fifteens_score += 2
            # 3 cards
            elif total_values - card_values[i] - card_values[j] == 15:
                fifteens_score += 2

    return fifteens_score

def compute_flush_score(card_suits: np.array, is_crib: bool) -> int:
    if len(set(card_suits)) == 1:
        return 5
    elif len(set(card_suits[:4])) == 1 and not is_crib:
        return 4
    return 0

def build_four_card_score_mapping(four_card_rotation_mapping: dict[tuple[int, ...], int], is_crib: bool=False) -> np.array:
    """
    Given the four card mapping, build an array that represents the EV of getting a crib

    We don't do this for the crib...
    """
    four_card_items = sorted(four_card_rotation_mapping.items(), key=lambda x: x[1])
    four_card_keys = [
        list(card_samples)[0][0]
        for index, card_samples in
        itertools.groupby(four_card_items, key=lambda x: x[1])
    ]

    four_card_keys = np.array(four_card_keys, dtype=np.int8)
    deck = card.get_deck()

    total_score_array = []

    for four_card_sample in four_card_keys:
        total_score = 0
        for deck_card in deck:
            if deck_card in four_card_sample:
                continue

            total_score += score(four_card_sample, deck_card, is_crib=is_crib)

        total_score_array.append(total_score)

    # divide by 48 = 52 - 4 to normalize
    total_score_array = np.array(total_score_array, dtype=np.float32)
    total_score_array /= 48
    return total_score_array

def build_card_pair_score_matrix(rotation_mapping: dict[tuple[int, ...], int], score_vector: np.array) -> np.array:
    """
    Build expected score EVs for all the possible score matrices

    Uses the rotation mapping to quickly score things
    """
    score_matrix = np.zeros((169, 169), dtype=np.float32)
    counts_matrix = np.zeros((169, 169), dtype=np.int32)

    deck = card.get_deck()
    indexes = [
        [[0, 1], [2, 3]],
        [[0, 2], [1, 3]],
        [[0, 3], [1, 2]],
    ]
    for four_card_combo in itertools.combinations(deck, 4):
        # get the EV score total
        rotated_combo = card.get_suit_rotation(four_card_combo)
        rotated_index = rotation_mapping[tuple(rotated_combo)]
        four_card_combo_score = score_vector[rotated_index]

        for (combo1_card1, combo1_card2), (combo2_card1, combo2_card2) in indexes:
            # pull all the cards from the combination
            combo1_card1 = four_card_combo[combo1_card1]
            combo1_card2 = four_card_combo[combo1_card2]
            combo2_card1 = four_card_combo[combo2_card1]
            combo2_card2 = four_card_combo[combo2_card2]

            # get the pair indexes
            pair_index1 = card_pair.convert_cards_to_vector_index(combo1_card1, combo1_card2)
            pair_index2 = card_pair.convert_cards_to_vector_index(combo2_card1, combo2_card2)

            # add the score and the counts result
            score_matrix[pair_index1, pair_index2] += four_card_combo_score
            score_matrix[pair_index2, pair_index1] += four_card_combo_score
            counts_matrix[pair_index1, pair_index2] += 1
            counts_matrix[pair_index2, pair_index1] += 1

    # average scores, return
    return score_matrix / counts_matrix



