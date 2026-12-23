from numba import jit
import card
import numpy as np
import itertools
import time
from collections import Counter

DISCARD_TEMPERATURE = 0.01

def build_cards(card_strs: list[str]) -> np.array:
    return np.array([card.get_card_num(*chars) for chars in card_strs], dtype=np.int8)

def sanity_runs_check():
    # not a run
    not_run_cards = build_cards(['AH', '2D', '4S', '5H', '7C'])
    assert card.get_total_runs_score(card.get_ranks(not_run_cards)) == 0
    not_run_cards = build_cards(['TH', '4D', 'QS', 'KH', 'AC'])
    assert card.get_total_runs_score(card.get_ranks(not_run_cards)) == 0

    # run of 3
    single_three_run_cards = build_cards(['AH', '2D', '3S', '5H', '7C'])
    assert card.get_total_runs_score(card.get_ranks(single_three_run_cards)) == 3

    # run of 4
    single_four_run_cards = build_cards(['AH', '2D', '3S', '4H', '7C'])
    assert card.get_total_runs_score(card.get_ranks(single_four_run_cards)) == 4

    # run of 5
    single_five_run_cards = build_cards(['TH', 'JD', 'QS', 'KH', '9C'])
    assert card.get_total_runs_score(card.get_ranks(single_five_run_cards)) == 5

    # double 3
    double_three_run_cards = build_cards(['AH', '2D', '3S', '2H', '7C'])
    assert card.get_total_runs_score(card.get_ranks(double_three_run_cards)) == 6
    double_three_run_cards = build_cards(['AH', '2D', '3S', '6H', 'AC'])
    assert card.get_total_runs_score(card.get_ranks(double_three_run_cards)) == 6

    # double 4
    double_four_run_cards = build_cards(['AH', '2D', '3S', '4H', '4C'])
    assert card.get_total_runs_score(card.get_ranks(double_four_run_cards)) == 8

    # triple 3
    triple_three_run_cards = build_cards(['AH', '2D', '3S', 'AH', 'AC'])
    assert card.get_total_runs_score(card.get_ranks(triple_three_run_cards)) == 9
    triple_three_run_cards = build_cards(['AH', '2D', '3S', '2H', '2S'])
    assert card.get_total_runs_score(card.get_ranks(triple_three_run_cards)) == 9
    triple_three_run_cards = build_cards(['AH', '2D', '3S', '3H', '3D'])
    assert card.get_total_runs_score(card.get_ranks(triple_three_run_cards)) == 9

    # double double 3
    double_double_three_run_cards = build_cards(['AH', '2D', '3S', '2H', '3C'])
    assert card.get_total_runs_score(card.get_ranks(double_double_three_run_cards)) == 12


def sanity_pairs_check():
    no_pair_cards = card.get_ranks(build_cards(['AH', '2D', '3S', '4H', '5C']))
    assert card.score_pairs(card.compute_rank_array(no_pair_cards)) == 0

    one_pair_cards = card.get_ranks(build_cards(['AH', '2D', '3S', '4H', '3C']))
    assert card.score_pairs(card.compute_rank_array(one_pair_cards)) == 2

    two_pair_cards = card.get_ranks(build_cards(['AH', '2D', '3S', '2H', '3C']))
    assert card.score_pairs(card.compute_rank_array(two_pair_cards)) == 4

    three_cards = card.get_ranks(build_cards(['AH', '2D', '3S', '3H', '3C']))
    assert card.score_pairs(card.compute_rank_array(three_cards)) == 6

    full_house_cards = card.get_ranks(build_cards(['AH', 'AD', '3S', '3H', '3C']))
    assert card.score_pairs(card.compute_rank_array(full_house_cards)) == 8

    four_kind_cards = card.get_ranks(build_cards(['AH', 'AD', 'AC', 'AH', '3C']))
    assert card.score_pairs(card.compute_rank_array(four_kind_cards)) == 12

def sanity_fifteens_check():
    card_fifteens_pairs = [
        (['TH', 'JD', 'QS', 'KH', '9C'], 0),
        (['4H', '5S', '6C', '4D', '6D'], 4),
        (['4H', '5S', '6C', '7D', '8D'], 2),
        (['3H', '3S', '6C', '6D', '9D'], 5),
        (['5H', '5S', 'TC', 'JD', 'QD'], 6),
    ]

    for cards, expected_fifteens in card_fifteens_pairs:
        values = card.get_values(card.get_ranks(build_cards(cards)))
        assert card.get_fifteens_score(values) == expected_fifteens * 2

# kind of inefficient but fast... create a mapping of 5 cards -> non-flush score
def build_rank_scores() -> np.array:
    # be smart and compute the unique set of 5-card rank combinations for the expensive
    # scoring part
    rank_dict = dict()
    for combination in itertools.combinations(list(range(17)), 5):
        diffs = np.diff(combination) - 1
        # too many of the same card, not valid
        if np.sum(diffs) == 0:
            continue
        ranks = np.concatenate([combination[0: 1], combination[0] + np.cumsum(diffs)])

        ranks = np.array(ranks, dtype=np.int8)
        values = card.get_values(ranks)
        rank_counts = card.compute_rank_array(ranks)

        score = (
                card.get_fifteens_score(values) +
                card.get_total_runs_score(ranks) +
                card.score_pairs(rank_counts)
        )

        rank_dict[tuple(ranks.tolist())] = score

    # iterate through all 13^n combinations of rank cards and populate the scores in it
    rank_scores = np.zeros([13 for i in range(5)], dtype=np.int8)
    for permutation in itertools.product(list(range(13)), repeat=5):
        sorted_permutation = tuple(sorted(permutation))
        rank_scores[*permutation] = rank_dict.get(sorted_permutation, 0)

    return rank_scores

# much stupider, build flush matrix for 5 cards. Shared card is last in the matrix
def build_flush_scores():
    crib_suit_scores = np.zeros([4 for i in range(5)], dtype=np.int8)
    non_crib_suit_scores = np.zeros([4 for i in range(5)], dtype=np.int8)

    for suits in itertools.product(range(4), repeat=5):
        card_suits = np.array(suits[:4], dtype=np.int8)
        starter_suit = suits[-1]

        crib_suit_scores[*suits] = card.score_flush(starter_suit, card_suits, True)
        non_crib_suit_scores[*suits] = card.score_flush(starter_suit, card_suits, False)

    return crib_suit_scores, non_crib_suit_scores

def build_six_card_combos():
    four_card_combos = []
    two_card_combos = []
    for combo in itertools.combinations(range(6), 2):
        two_card_combos.append(combo)
        four_card_combos.append([i for i in range(6) if i not in combo])
    four_card_combos = np.array(four_card_combos)
    two_card_combos = np.array(two_card_combos)

    return four_card_combos, two_card_combos

def generate_suit_mappings(suit_rotation):
    rotations = []
    for suit_mapping in itertools.permutations(range(4), 4):
        suit_mapping = {i: el for i, el in enumerate(suit_mapping)}
        mapped_rotation = tuple([suit_mapping[el] for el in suit_rotation])
        rotations.append(mapped_rotation)
    return rotations

def build_six_card_suit_rotations():
    six_card_rank_series = [list(itertools.product([1,2,3,4], repeat=i)) for i in range(7)]
    six_card_rank_series = [
        el for el in itertools.chain.from_iterable(six_card_rank_series)
        if sum(el) == 6 and max(el) <= 4
    ]
    six_card_rank_series = sorted(six_card_rank_series)

    six_card_suit_rotations = dict()
    for rank_series in six_card_rank_series:
        suit_rotations = []
        for suit_product in itertools.product(*[
            itertools.combinations(range(4), rank_count) for rank_count in rank_series]):
            suit_rotations.append(list(itertools.chain.from_iterable(suit_product)))

        suit_rotation_count = Counter([
            min(generate_suit_mappings(rotation)) for rotation in suit_rotations])
        suits, suit_counts = list(zip(*suit_rotation_count.items()))
        suits = np.array(suits, dtype=np.int8)
        suit_counts = np.array(suit_counts, dtype=np.int8)
        possible_flush = [max(Counter(row.tolist()).values()) >= 4 for row in suits]
        possible_flush = np.array(possible_flush, dtype=np.bool_)
        six_card_suit_rotations[rank_series] = (suits, suit_counts, possible_flush)
    return six_card_suit_rotations

@jit(nopython=True)
def hand_discard_vector(four_card_combos, hand, rank_scores, non_crib_suit_scores, is_dealer):
    output = np.zeros(four_card_combos.shape[0], dtype=np.int16)
    for i in range(four_card_combos.shape[0]):
        four_card_hand = hand[four_card_combos[i]]
        output[i] = card.score_expected_value_jit(four_card_hand, hand, rank_scores, non_crib_suit_scores, is_dealer)
    return output

def compute_pair_combinations_counts():
    result = np.zeros((13, 13), dtype=np.float64)

    for i in range(13):
        for j in range(13):
            if i < j:
                result[i, j] = 4
            elif i == j:
                result[i, j] = 6
            else:
                result[i, j] = 12
    return result

@jit(nopython=True)
def compute_discard_matrix_scaling_factors(hand, pair_combinaton_counts):
    scaling_factors = np.zeros((13, 13), dtype=np.float64)

    # inclusion - exclusion princiiple, count all of the stuff for one card,
    # then count all of the combinations
    for hand_card in hand:
        card_rank = hand_card & 0xF
        for other_rank in range(13):
            if other_rank < card_rank:
                # suited
                scaling_factors[other_rank, card_rank] += 1
                # unsuited
                scaling_factors[card_rank, other_rank] += 3
            # pair
            elif other_rank == card_rank:
                scaling_factors[card_rank, other_rank] += 3
            else:
                # unsuited
                scaling_factors[other_rank, card_rank] += 3
                # suited
                scaling_factors[card_rank, other_rank] += 1

    for i, card1 in enumerate(hand):
        for card2 in hand[i+1:]:
            discard_pair = card.get_discard_pair_code_jit(card1, card2)
            scaling_factors[discard_pair[0], discard_pair[1]] -= 1

    scaling_factors = (pair_combinaton_counts - scaling_factors) / pair_combinaton_counts
    return scaling_factors


FLUSH_CRIB_CONSTANT = (
    (11.0 * 10.0) / (46.0 * 45.0)  # two card combinations that match
    * 9.0 / 44.0 # remaining cards that could have the flush
    * 5.0  # flush value
)

@jit(nopython=True)
def crib_discard_vector(
        two_card_combos, hand, rank_scores,
        opponent_discard_matrix, pair_combination_counts):
    output = np.zeros(two_card_combos.shape[0], dtype=np.float64)

    # build the remaining rank array
    four_card_crib_ranks = np.zeros(4, dtype=np.int8)
    remaining_rank_array = np.zeros(13, dtype=np.int8) + 4
    for rank in hand & 0xF:
        remaining_rank_array[rank] -= 1

    scaling_factor = compute_discard_matrix_scaling_factors(hand, pair_combination_counts)
    new_discard_matrix = opponent_discard_matrix * scaling_factor
    new_discard_matrix = new_discard_matrix / np.sum(new_discard_matrix)

    for i in range(two_card_combos.shape[0]):
        two_card_hand = hand[two_card_combos[i]]
        four_card_crib_ranks[:2] = two_card_hand & 0xF

        two_card_rank_vector = rank_scores[four_card_crib_ranks[0], four_card_crib_ranks[1]]

        # simulating things is too damn hard... just add a constant
        if two_card_hand[0] >> 4 == two_card_hand[1] >> 4:
            output[i] += FLUSH_CRIB_CONSTANT

        for crib_discard_rank1 in range(13):
            for crib_discard_rank2 in range(crib_discard_rank1, 13):
                # update the remaining rank array fast
                four_card_crib_ranks[2] = crib_discard_rank1
                four_card_crib_ranks[3] = crib_discard_rank2
                remaining_rank_array[crib_discard_rank1] -= 1
                remaining_rank_array[crib_discard_rank2] -= 1

                discard_weight = new_discard_matrix[crib_discard_rank1, crib_discard_rank2]
                if crib_discard_rank1 != crib_discard_rank2:
                    discard_weight += new_discard_matrix[crib_discard_rank2, crib_discard_rank1]

                rank_vector = two_card_rank_vector[crib_discard_rank1, crib_discard_rank2]
                output[i] += (
                        discard_weight *
                        card.score_expected_value_no_suit_jit(
                            four_card_crib_ranks, remaining_rank_array, rank_vector, False)
                        / 46.0
                )

                # update the remaining rank array fast
                remaining_rank_array[crib_discard_rank1] += 1
                remaining_rank_array[crib_discard_rank2] += 1
    return output

@jit(nopython=True)
def compute_discards_crib(
            is_dealer, opponent_discard_matrix,
            four_card_combos, two_card_combos,
            ranks, rank_scores,
            non_crib_suit_scores,
            pair_combination_counts,
            suits, suit_combos, possible_flush
        ):
    non_flush_hand_result = np.zeros(four_card_combos.shape[0], dtype=np.int16)
    non_flush_hand_computed = False

    discard_matrix = np.zeros((13, 13), dtype=np.float64)

    for index in range(suits.shape[0]):
        suit_row = suits[index]
        suit_combo = suit_combos[index]
        cur_possible_flush = possible_flush[index]
        hand = (suit_row << 4) | ranks

        # copy the non flush result
        if non_flush_hand_computed and not cur_possible_flush:
            hand_expected_points = non_flush_hand_result.copy()
        else:
            hand_expected_points = hand_discard_vector(four_card_combos, hand, rank_scores, non_crib_suit_scores, is_dealer)

            if not cur_possible_flush:
                non_flush_hand_computed = True
                non_flush_hand_result = hand_expected_points.copy()

        # we have the vector of what happens if you discard then how many points are in your hand
        hand_expected_points_norm = hand_expected_points / 46.0
        crib_expected_points = crib_discard_vector(two_card_combos, hand, rank_scores,
                                                   opponent_discard_matrix, pair_combination_counts)
        if is_dealer:
            expected_points = hand_expected_points_norm + crib_expected_points
        else:
            expected_points = hand_expected_points_norm - crib_expected_points

        discard_frequencies = expected_points - np.max(expected_points)
        discard_frequencies = np.exp(discard_frequencies / DISCARD_TEMPERATURE)
        discard_frequencies = discard_frequencies / np.sum(discard_frequencies)

        for index2 in range(discard_frequencies.shape[0]):
            two_card_combo = two_card_combos[index2]
            discard_pair = card.get_discard_pair_code_jit(hand[two_card_combo[0]], hand[two_card_combo[1]])
            discard_matrix[discard_pair[0], discard_pair[1]] += discard_frequencies[index2] * suit_combo

    return discard_matrix

# I want to compute a crib discard matrix
def crib_scoring_performance_test(
    rank_scores, non_crib_suit_scores,
    four_card_combos, two_card_combos,
    six_card_suit_rotations, is_dealer,
    opponent_discard_matrix, pair_combination_counts
):
    t0 = time.time()
    discard_matrix = np.zeros((13, 13), dtype=np.float64)

    for index, combination in enumerate(itertools.combinations(range(18), 6)):
    # for index, combination in enumerate([[3,4,6,7,9,12]]):
        combination = np.array(combination, dtype=np.int8)
        diffs = np.diff(combination) - 1
        # too many of the same card, not valid
        too_many_cards_of_rank = False
        for i in range(len(diffs) - 4 + 1):
            if np.sum(diffs[i: i+4]) == 0:
                too_many_cards_of_rank = True
                break
        if too_many_cards_of_rank:
            continue

        ranks = np.concatenate([combination[0: 1], combination[0] + np.cumsum(diffs)]).astype(np.int8)
        rank_series = tuple([count for rank, count in sorted(Counter(ranks).items())])
        suits, suit_combos, possible_flush = six_card_suit_rotations[rank_series]

        discard_matrix += compute_discards_crib(
            is_dealer, opponent_discard_matrix,
            four_card_combos, two_card_combos,
            ranks, rank_scores,
            non_crib_suit_scores,
            pair_combination_counts,
            suits, suit_combos, possible_flush
        )

    return discard_matrix / np.sum(discard_matrix)

def main():
    sanity_runs_check()
    sanity_pairs_check()
    sanity_fifteens_check()

    t0 = time.time()
    rank_scores = build_rank_scores()
    _, non_crib_suit_scores = build_flush_scores()
    four_card_combos, two_card_combos = build_six_card_combos()
    six_card_suit_rotations = build_six_card_suit_rotations()
    pair_combination_counts = compute_pair_combinations_counts()
    initial_discard_weights = pair_combination_counts / np.sum(pair_combination_counts)

    dealer_discards = initial_discard_weights.copy()
    non_dealer_discards = initial_discard_weights.copy()
    previous_dealer_discards = dealer_discards.copy()
    previous_non_dealer_discards = non_dealer_discards.copy()

    t1 = time.time()
    print(t1 - t0)

    for i in range(20):
        print(f'iteration: {i}, t={time.time() - t0}')

        dealer_discards = crib_scoring_performance_test(
            rank_scores, non_crib_suit_scores,
            four_card_combos, two_card_combos,
            six_card_suit_rotations, True,
            non_dealer_discards, pair_combination_counts
        )

        non_dealer_discards = crib_scoring_performance_test(
            rank_scores, non_crib_suit_scores,
            four_card_combos, two_card_combos,
            six_card_suit_rotations, False,
            dealer_discards, pair_combination_counts
        )

        dealer_norm = np.sum(np.square(dealer_discards - previous_dealer_discards))
        non_dealer_norm = np.sum(np.square(non_dealer_discards - previous_non_dealer_discards))

        print(dealer_norm, non_dealer_norm)

        previous_dealer_discards = dealer_discards.copy()
        previous_non_dealer_discards = non_dealer_discards.copy()


    for name, result in zip(['dealer', 'non_dealer'], [dealer_discards, non_dealer_discards]):
        print('-' * 80)
        print(name)
        print(result.tolist())

        tuples = list()
        for i in range(13):
            for j in range(13):
                if result[i, j] > 0:
                    tuples.append((min(i, j), max(i, j), result[i, j]))
        tuples = sorted(tuples, key=lambda x: x[:2])
        tuples = [
            (i, j, sum([el[-1] for el in group]))
            for (i, j), group in itertools.groupby(tuples, key=lambda x: x[:2])]
        for el in sorted(tuples, key=lambda x: -x[2]):
            print(el)

if __name__ == '__main__':
    main()