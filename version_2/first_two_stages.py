import time

"""
Script to compute an equilibrium for the first 2 stages and write the output to a numpy file
"""

t0 = time.time()

from collections import defaultdict
import card
import itertools
import numpy as np
from suit_rotation_node import SuitRotationNode

print('init other imports', time.time() - t0)

deck = card.get_deck()

is_dealer = True
card_rotation_counts = defaultdict(int)

for i, six_card_combo in enumerate(itertools.combinations(deck, 6)):
    if i % 1_000_000 == 0:
        print('making a combo', i, time.time() - t0)
    card_rotation = tuple(card.get_suit_rotation(six_card_combo))
    card_rotation_counts[card_rotation] += 1

print('number of rotations', len(card_rotation_counts))

dealer_suit_rotation_nodes = []
non_dealer_suit_rotation_nodes = []

for i, (six_card_combo, count) in enumerate(card_rotation_counts.items()):
    if i % 100_000 == 0:
        print('init nodes', i, time.time() - t0)

    dealer_suit_rotation_node = SuitRotationNode(
        np.array(six_card_combo),
        count,
        is_dealer=True,
    )
    non_dealer_suit_rotation_node = SuitRotationNode(
        np.array(six_card_combo),
        count,
        is_dealer=False,
    )
    dealer_suit_rotation_nodes.append(dealer_suit_rotation_node)
    non_dealer_suit_rotation_nodes.append(non_dealer_suit_rotation_node)

discard_vector = np.array(SuitRotationNode.CARD_PAIR_VECTOR_COUNTS, dtype=np.float32)
discard_vector /= np.sum(discard_vector)

discard_vectors = []

for iteration in range(50):
    temperature = 1 + iteration

    for is_dealer in [True, False]:
        print(iteration, is_dealer, time.time() - t0)

        if is_dealer:
            nodes = dealer_suit_rotation_nodes
        else:
            nodes = non_dealer_suit_rotation_nodes

        # iterate through nodes
        for node in nodes:
            node.solver_iteration(discard_vector, temperature=temperature)

        # update the discard vector
        new_discard_vector = np.zeros((169,), dtype=np.float64)
        total_weight = sum(card_rotation_counts.values())
        for node in nodes:
            for discard_pair_index, discard_pair_weight in zip(node.discard_card_pair_indexes, node.discard_pair_weights):
                new_discard_vector[discard_pair_index] += node.weight * discard_pair_weight
        new_discard_vector /= np.sum(new_discard_vector)

        discard_vector = new_discard_vector
        discard_vectors.append(new_discard_vector)

        if len(discard_vectors) > 2:
            print('discard diff', np.sqrt(np.sum(np.square(discard_vectors[-1] - discard_vectors[-3]))))
            print('max diff', np.max(np.abs(discard_vectors[-1] - discard_vectors[-3])))

# save stuff to output
for nodes, prefix in zip([dealer_suit_rotation_nodes, non_dealer_suit_rotation_nodes], ['dealer', 'non_dealer']):
    rotated_cards = np.zeros((len(nodes), len(nodes[0].rotated_cards)), dtype=np.int8)
    weights = np.zeros((len(nodes), 1), dtype=np.int8)
    discard_pairs = np.zeros((len(nodes), 15, 2), dtype=np.int8)
    discard_pair_weights = np.zeros((len(nodes), 15), dtype=np.int32)

    for i, node in enumerate(nodes):
        rotated_cards[i] = node.rotated_cards
        weights[i] = node.weight
        discard_pairs[i] = node.discard_pairs
        discard_pair_weights[i] = node.discard_pair_weights

    np.save(f'resources/{prefix}_rotated_cards.npy', rotated_cards)
    np.save(f'resources/{prefix}_weights.npy', weights)
    np.save(f'resources/{prefix}_discard_pairs.npy', discard_pairs)
    np.save(f'resources/{prefix}_discard_pair_weights.npy', discard_pair_weights)

print(time.time() - t0)