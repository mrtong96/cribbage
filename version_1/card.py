from numba import jit
import numpy as np
import numba

# class for converting cards... jit for speed
SUITS = 'CSDH'
RANKS = 'A23456789TJQK'
VALUES = np.array([1,2,3,4,5,6,7,8,9,10,10,10,10], dtype=np.int8)

def get_card_num(rank: str, suit: str) -> np.int8:
    rank = RANKS.index(rank)
    suit = SUITS.index(suit)

    return np.int8(suit << 4 | rank)

def get_deck():
    return np.array([get_card_num(rank, suit) for suit in SUITS for rank in RANKS])

def get_ranks(cards):
    return cards & 0xF

@jit(nopython=True)
def get_ranks_jit(cards):
    return cards & 0xF

def get_suits(cards):
    return cards >> 4

@jit(nopython=True)
def get_suits_jit(cards):
    return cards >> 4

# we have five cards, write a jit function to quickly do index access
@jit(nopython=True)
def five_layer_array_jit(array, indexes):
    return array[indexes[0], indexes[1], indexes[2], indexes[3], indexes[4]]

@jit(nopython=True)
def compute_rank_array_jit(ranks):
    result = np.zeros(13, dtype=np.int8)
    for rank in ranks:
        result[rank] += 1
    return result

@jit(nopython=True)
def compute_suit_array_jit(suits):
    result = np.zeros(4, dtype=np.int8)
    for suit in suits:
        result[suit] += 1
    return result

# suit_scores implicitly has the information for crib/non-crib
@jit(nopython=True)
def score_expected_value_jit(
        common_cards: np.array, block_cards: np.array, rank_scores, suit_scores, is_dealer: bool):
    # because we have a dense vector of scores/suits we do not have to sort
    common_ranks = get_ranks_jit(common_cards)
    comon_suits = get_suits_jit(common_cards)
    rank_vector = rank_scores[common_ranks[0], common_ranks[1], common_ranks[2], common_ranks[3]]
    suit_vector = suit_scores[comon_suits[0], comon_suits[1], comon_suits[2], comon_suits[3]]

    # how many cards you can draw of the rank/suit that are still in the deck
    block_ranks = get_ranks_jit(block_cards)
    remaining_rank_array = 4 - compute_rank_array_jit(block_ranks)
    block_suits = get_suits_jit(block_cards)
    remaining_suit_array = 13 - compute_suit_array_jit(block_suits)

    # compute the expected total score, do the dot product manually because np.dot causes jit issues
    total = np.int16(0)
    for i in range(13):
        total += rank_vector[i] * remaining_rank_array[i]
    for i in range(4):
        total += suit_vector[i] * remaining_suit_array[i]
    # heels for dealer
    if is_dealer:
        total += remaining_rank_array[10] * 2
    # jack points
    for common_card in common_cards:
        # if we have a jack in our hand, we could get a point from one of the remaining cards in suit
        if common_card & 0xF == 10:
            total += remaining_suit_array[common_card >> 4]

    # return the numerator, you should be smart enough to figure out the denom
    return total

# faster version that takes some approximations wrt the suits
# also use ranks/remaining_rank_array/rank_vector because performance
@jit(nopython=True)
def score_expected_value_no_suit_jit(
        common_ranks: np.array, remaining_rank_array: np.array, rank_vector, is_dealer: bool):
    # compute the expected total score, do the dot product manually because np.dot causes jit issues
    total = np.float64(0)
    for i in range(13):
        total += rank_vector[i] * remaining_rank_array[i]
    # heels for dealer
    if is_dealer:
        total += remaining_rank_array[10] * 2
    # jack points
    for common_rank in common_ranks:
        # approximate
        if common_rank == 10:
            total += 11.25

    # return the numerator, you should be smart enough to figure out the denom
    return total

def compute_rank_array(ranks: np.array) -> np.array:
    result = np.zeros(13, dtype=np.int8)
    for rank in ranks:
        result[rank] += 1
    return result

def score_pairs(rank_counts: np.array) -> np.int8:
    return np.sum(rank_counts * (rank_counts - 1))

def score_flush(starter_suit: np.int8, card_suits: np.array, is_crib: bool) -> np.int8:
    if not (card_suits[0] == card_suits[1] == card_suits[2] == card_suits[3]):
        return np.int8(0)
    if starter_suit == card_suits[0]:
        return np.int8(5)
    elif not is_crib and starter_suit != card_suits[0]:
        return np.int8(4)
    return np.int8(0)

def get_value(rank: np.int8):
    return VALUES[rank]

def get_values(ranks: np.array):
    return VALUES[ranks]

def get_fifteens_score(values: np.array) -> np.int8:
    # total card value less than 15, can not make 15
    total_values = np.sum(values)
    if total_values < 15:
        return np.int8(0)
    # total card value is 15, only one way to make 15
    elif total_values == 15:
        return np.int8(2)

    # clever way of summing up 2/3/4 combinations to look for 15s
    total_score = np.int8(0)
    for i, value in enumerate(values):
        if total_values - value == 15:
            total_score += 2
        for value2 in values[i + 1:]:
            value_pair = value + value2
            if value_pair == 15:
                total_score += 2
            if total_values - value_pair == 15:
                total_score += 2
    return total_score

def get_total_runs_score(ranks: np.array) -> np.int8:
    runs_total = 0

    ranks=np.sort(ranks)
    rank_count = 1
    runs_count = 1
    run_start_rank = None
    prev_rank = None

    for index, rank in enumerate(ranks):
        if run_start_rank is None:
            run_start_rank = rank

        if prev_rank is not None:
            if prev_rank == rank:
                rank_count += 1
            elif prev_rank + 1 == rank:
                runs_count *= rank_count
                rank_count = 1
            else:
                run_length = prev_rank - run_start_rank + 1
                if run_length >= 3:
                    runs_total += run_length * runs_count
                run_start_rank = rank
                rank_count = 1
                runs_count = 1

        prev_rank = rank


    run_length = prev_rank - run_start_rank + 1
    if run_length >= 3:
        runs_total += run_length * runs_count * rank_count

    return runs_total

def get_nob_score(starter_card: np.int8, cards: np.array) -> np.int8:
    nob_card = (get_suits(starter_card)) | RANKS.index('J')
    if nob_card in cards:
        return np.int8(1)
    return np.int8(0)

def get_heels_score(starter_card: np.int8) -> np.int8:
    if get_ranks(starter_card) == RANKS.index('J'):
        return np.int8(2)

@jit(nopython=True)
def get_discard_pair_code_jit(card1, card2):
    suits_match = card1 & 0xF0 == card2 & 0xF0
    ranks_match = card1 & 0x0F == card2 & 0x0F

    rank1 = card1 & 0xF

    if ranks_match:
        return np.array([rank1, rank1])

    rank2 = card2 & 0x0F
    min_rank = min(rank1, rank2)
    max_rank = max(rank1, rank2)
    if suits_match:
        return np.array([min_rank, max_rank])
    else:
        return np.array([max_rank, min_rank])

@jit(nopython=True)
def get_pair_code_cards_jit(num1, num2):
    cards = np.zeros((12, 2), dtype=np.int8)
    index = 0

    if num1 == num2:
        for suit1 in range(4):
            card1 = (suit1 << 4) | num1
            for suit2 in range(suit1 + 1, 4):
                card2 = (suit2 << 4) | num1
                cards[index, 0] = card1
                cards[index, 1] = card2





