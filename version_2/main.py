
import card
import itertools
from collections import Counter
from version_2.action import RANK_COMBO_INDEXES, get_all_expansions, ActionSequence

dealer_nodes = 0
non_dealer_nodes = 0
total_trees = 0
valid_pairs = 0

for index_1, ranks_1 in RANK_COMBO_INDEXES.items():
    dealer_expansions_as_ints = set()
    non_dealer_expansions_as_ints = set()

    for index_2, ranks_2 in RANK_COMBO_INDEXES.items():
        rank_combo_flat = ranks_1 + ranks_2
        if max(Counter(rank_combo_flat).values()) > 4:
            continue
        valid_pairs += 1

        # fix the dealer ranks and get all expansions
        expansions = get_all_expansions(list(ranks_1), list(ranks_2))
        action_sequences = [ActionSequence(index_1, index_2, expansion) for expansion in expansions]
        for action_sequence in action_sequences:
            dealer_expansions_as_ints.update(action_sequence.to_decision_ints())
        total_trees += len(expansions)

        # fix the non dealer ranks and get all the expansions
        expansions = get_all_expansions(list(ranks_2), list(ranks_1))
        action_sequences = [ActionSequence(index_2, index_1, expansion) for expansion in expansions]
        for action_sequence in action_sequences:
            non_dealer_expansions_as_ints.update(action_sequence.to_decision_ints())

    dealer_expansions_as_ints = [el for el in dealer_expansions_as_ints if el >> 32 & 0x1 == 1]
    non_dealer_expansions_as_ints = [el for el in non_dealer_expansions_as_ints if el >> 32 & 0x1 == 0]

    # filter to things with dealer/non_dealer
    dealer_nodes += len(dealer_expansions_as_ints)
    non_dealer_nodes += len(non_dealer_expansions_as_ints)

    print(index_1, valid_pairs, total_trees, dealer_nodes, non_dealer_nodes)

# print(get_all_expansions([0, 1], [0, 1]))
