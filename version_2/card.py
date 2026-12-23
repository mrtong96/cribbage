import itertools
from collections import Counter

import numpy as np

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

def get_ranks(cards: np.array) -> np.array:
    return cards & 0xF

def get_suits(cards: np.array) -> np.array:
    return cards >> 4

def get_suit_rotation(cards: np.array, include_flush_approx=False, ignore_suits=False) -> np.array:
    """
    Map cards into a smaller state space. Each combination in the same suit rotation
    should be scored the same in a cribbage hand
    """
    # sort the cards by rank, then suit
    sorted_cards = np.array(sorted(cards), dtype=np.int8)

    suits = get_suits(sorted_cards)
    ranks = get_ranks(sorted_cards)

    # build a mapping of `original suit -> card ranks`
    cards_by_suit = [[] for _ in range(4)]
    for suit, rank in zip(suits, ranks):
        cards_by_suit[suit].append(rank)
    # sort the card ranks while keeping track of the original suit
    cards_by_suit = sorted([(suit, tuple(el)) for suit, el in enumerate(cards_by_suit)], key=lambda x: x[1])

    # suits don't matter
    if ignore_suits or (include_flush_approx and max([len(el[1]) for el in cards_by_suit]) < 4):
        # do this so we don't have to worry about creating flushes
        rotated_suits = [i % 4 for i in range(len(sorted_cards))]
        rotated_cards = [(suit << 4) | rank for suit, rank in zip(rotated_suits, ranks)]
    # rotate the suits to the best we can
    else:
        rotated_cards = []
        # use the sorted order of the tuples to create a new mapping
        for rotated_suit_index, (suit, cur_ranks) in enumerate(cards_by_suit):
            for rank in cur_ranks:
                rotated_cards.append((rotated_suit_index << 4) | rank)

    return np.array(sorted(rotated_cards), dtype=np.int8)

def build_card_rotation_mapping(num_cards: int) -> dict[tuple[int, ...], int]:
    """
    Given a number of cards in num_cards, build a map of
        nCr(52, num_cards) tuples of cards -> 0-n suit mapping
    """
    deck = get_deck()
    card_rotation_mapping = dict()
    helper_rotation_mapping = dict()
    rotation_index = 0

    for combo in itertools.combinations(deck, num_cards):
        combo_tuple = tuple(combo)
        card_rotation = tuple(get_suit_rotation(np.array(combo)))

        # if we haven't seen this suit rotation, add it to the list
        if card_rotation not in helper_rotation_mapping:
            helper_rotation_mapping[card_rotation] = rotation_index
            rotation_index += 1
        card_rotation_mapping[combo_tuple] = helper_rotation_mapping[card_rotation]

    return card_rotation_mapping


