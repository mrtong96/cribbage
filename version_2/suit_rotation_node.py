import numpy as np
import itertools
import card_pair
import scoring_five_cards
import card


class SuitRotationNode:
    """
    Class meant to help iterate through solving for cribbage for a single suit rotation.

    There should be ~2M (dealer/non-dealer * num 6 card suit rotations) of these nodes at once
    """
    VECTOR_COUNTS = card_pair.build_vector_counts()
    # build the mapping of 4 cards -> the suit rotation
    FOUR_CARD_ROTATION_MAPPING = card.build_card_rotation_mapping(4)
    # build the mapping of
    FOUR_CARD_NON_CRIB_SCORE_VECTOR = scoring_five_cards.build_four_card_score_mapping(FOUR_CARD_ROTATION_MAPPING,
                                                                                       is_crib=False)
    FOUR_CARD_CRIB_SCORE_VECTOR = scoring_five_cards.build_four_card_score_mapping(FOUR_CARD_ROTATION_MAPPING,
                                                                                   is_crib=True)
    CRIB_CARD_PAIR_MATRIX = scoring_five_cards.build_card_pair_score_matrix(FOUR_CARD_ROTATION_MAPPING,
                                                                            FOUR_CARD_CRIB_SCORE_VECTOR)
    CARD_PAIR_MATRIX_COUNTS = card_pair.build_card_pair_matrix_counts()
    CARD_PAIR_VECTOR_COUNTS = np.sum(CARD_PAIR_MATRIX_COUNTS, axis=0) // 2


    def __init__(
            self,
            rotated_cards: np.array,
            weight: int,
            is_dealer: bool
    ):
        self.rotated_cards = rotated_cards
        self.weight = weight
        self.is_dealer = is_dealer

        # the cards that can be discarded
        self.discard_pairs = []
        # score you'd be expected to get from the non-crib
        self.non_crib_discard_scores = []
        # the index of the discards
        self.discard_card_pair_indexes = []
        # the likelihood of discarding them
        self.discard_pair_weights = []
        # we should multiply the discard vector by this much because we are blocking stuff
        self.blocker_vector = []

        self.init_discard_info()

    def init_discard_info(self):
        for combo in itertools.combinations(self.rotated_cards, 2):
            self.discard_pairs.append(combo)
            self.discard_card_pair_indexes.append(card_pair.convert_cards_to_vector_index(*combo))

            # get the score of the leftover four cards. Use the power of caching
            leftover_cards = tuple([rotated_card for rotated_card in self.rotated_cards if rotated_card not in combo])
            rotation_mapping_index = self.FOUR_CARD_ROTATION_MAPPING[leftover_cards]
            self.non_crib_discard_scores.append(self.FOUR_CARD_NON_CRIB_SCORE_VECTOR[rotation_mapping_index])

        # start with uniform distributed discarding
        self.discard_pair_weights = np.array([1.0 / len(self.discard_pairs)] * len(self.discard_pairs))
        self.blocker_vector = card_pair.build_blocker_vector(
            self.CARD_PAIR_VECTOR_COUNTS, self.CARD_PAIR_MATRIX_COUNTS, self.rotated_cards)


    def solver_iteration(self, discard_vector: np.array, temperature=1):
        """
        Go through one iteration of the solver

        Args:
            discard_vector, the weighted probability vector of what the opponent discards assuming no blocking
            temperature, param for figuring out how quickly to converge to the locally optimal solution
        """
        # renormalize the discard weights
        reweighted_discard_vector = discard_vector * self.blocker_vector / self.VECTOR_COUNTS
        reweighted_discard_vector = reweighted_discard_vector / np.sum(reweighted_discard_vector)

        # for each possible discard, compute the EV of the crib
        crib_discard_scores = [
            np.dot(reweighted_discard_vector, self.CRIB_CARD_PAIR_MATRIX[pair_index])
            for pair_index in self.discard_card_pair_indexes
        ]

        # adjust expected scores according to teh crib depending on whether you are the dealer
        expected_scores = np.array(self.non_crib_discard_scores)
        if self.is_dealer:
            expected_scores += np.array(crib_discard_scores)
        else:
            expected_scores -= np.array(crib_discard_scores)

        # normalize discard weights
        diffs = expected_scores - np.max(expected_scores)
        weights = np.exp(diffs * temperature)
        weights /= np.sum(weights)

        # reassign weights
        self.discard_pair_weights = weights

