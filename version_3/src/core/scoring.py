"""
Show scoring: 4 cards plus the starter, per the ACC ruleset (DESIGN.md §2.2).

Ported from version_2/scoring_five_cards.py, but the three rule bugs and the missing rule
found in §2.3 are fixed here rather than carried over:

    * runs are no longer dropped after a gap in the ranks (v2 scored A-3-4-5-K as 4, not 7)
    * fifteens are counted by enumerating subsets, so the `elif` that lost half the fifteens
      of a 30-point hand cannot recur (v2 scored the 28-hand as 20)
    * nobs is implemented at all
    * his heels is a cut-time score, not a show rule, and lives in `his_heels`

`score_breakdown` returns each rule separately so a failing test names the rule that broke.
"""
import functools
import itertools
from collections import Counter
from dataclasses import dataclass

import numpy as np

from version_3.src.core import cards, pairs

#: plain-python values, so the hot path never converts a numpy scalar
RANK_VALUES = cards.RANK_VALUES


@functools.cache
def _rank_scores(sorted_ranks: tuple[int, ...]) -> tuple[int, int, int]:
    """
    (fifteens, pairs, runs) for a sorted rank multiset.

    Profiling note, and the reason this exists. These three rules dominate the cost of scoring
    a hand, and all three depend on nothing but the ranks — of which there are only
    C(17,5) = 6188 distinct 5-card multisets. So one memo lookup replaces all of them.

    version_2 hand-rolled these rules to make them fast and introduced two scoring bugs doing
    it (§2.3.1, §2.3.2). Caching gets the speed from the small key space instead of from
    clever arithmetic, so the implementations below can stay in their obvious, checkable form.
    Flush and nobs are not cached: they depend on suits, and they are comparatively cheap.
    """
    values = [RANK_VALUES[rank] for rank in sorted_ranks]
    return (
        _score_fifteens(values),
        _score_pairs(list(sorted_ranks)),
        _score_runs(list(sorted_ranks)),
    )


@dataclass(frozen=True)
class ShowScore:
    fifteens: int
    pairs: int
    runs: int
    flush: int
    nobs: int

    @property
    def total(self) -> int:
        return self.fifteens + self.pairs + self.runs + self.flush + self.nobs


def score_breakdown(hand, starter, is_crib: bool = False) -> ShowScore:
    """
    Args:
        hand: the 4 kept cards (or the 4 crib cards). Order is irrelevant.
        starter: the cut card.
        is_crib: in the crib only a 5-card flush scores; a 4-card flush scores nothing.
    """
    hand = [int(c) for c in hand]
    starter = int(starter)

    sorted_ranks = tuple(sorted(c & 0xF for c in hand + [starter]))
    fifteens, pairs_score, runs = _rank_scores(sorted_ranks)

    return ShowScore(
        fifteens=fifteens,
        pairs=pairs_score,
        runs=runs,
        flush=_score_flush(hand, starter, is_crib),
        nobs=_score_nobs(hand, starter),
    )


def score_show(hand, starter, is_crib: bool = False) -> int:
    return score_breakdown(hand, starter, is_crib).total


def his_heels(starter) -> int:
    """
    2 to the dealer when the cut is a Jack.

    Scored at the cut, before the play, so it is deliberately not part of the show. The
    discard solver carries it as a separate per-node term instead (§3.0).
    """
    return 2 if (int(starter) & 0xF) == cards.JACK else 0


# --------------------------------------------------------------------------------------
# the five show rules
# --------------------------------------------------------------------------------------

def _score_fifteens(values: list[int]) -> int:
    """
    2 per distinct subset summing to 15.

    Enumerating all subsets is both obviously correct and fast enough; version_2's
    hand-rolled case analysis is what let the 30-point-hand bug in (§2.3.2).
    """
    total = 0
    for size in range(2, len(values) + 1):
        for subset in itertools.combinations(values, size):
            if sum(subset) == 15:
                total += 2
    return total


def _score_pairs(ranks: list[int]) -> int:
    return sum(
        2
        for i in range(len(ranks))
        for j in range(i + 1, len(ranks))
        if ranks[i] == ranks[j]
    )


def _score_runs(ranks: list[int]) -> int:
    """
    1 point per card, for each distinct run of 3+ consecutive ranks.

    A maximal block of consecutive distinct ranks of length L, whose ranks appear with
    multiplicities m_i, is worth `L * prod(m_i)` — that is the double/triple/quadruple run.
    """
    counts = Counter(ranks)
    distinct = sorted(counts)

    total = 0
    start = 0
    while start < len(distinct):
        end = start
        while end + 1 < len(distinct) and distinct[end + 1] == distinct[end] + 1:
            end += 1

        length = end - start + 1
        if length >= 3:
            multiplicity = 1
            for rank in distinct[start:end + 1]:
                multiplicity *= counts[rank]
            total += length * multiplicity

        start = end + 1

    return total


def _score_flush(hand: list[int], starter: int, is_crib: bool) -> int:
    hand_suits = {c >> 4 for c in hand}
    if len(hand_suits) != 1:
        return 0
    if (starter >> 4) in hand_suits:
        return 5
    # a 4-card flush counts in the hand but never in the crib
    return 0 if is_crib else 4


def _score_nobs(hand: list[int], starter: int) -> int:
    """
    1 for a Jack in the hand (or crib) matching the starter's suit.

    At most one can ever score, since only one suit matches. Note this can never fire when
    the starter is itself a Jack: that would need the same card in two places.
    """
    starter_suit = starter >> 4
    for card in hand:
        if (card & 0xF) == cards.JACK and (card >> 4) == starter_suit:
            return 1
    return 0


# --------------------------------------------------------------------------------------
# table builders (cached by core/tables.py)
# --------------------------------------------------------------------------------------

def build_four_card_score_mapping(four_card_rotation_mapping: dict, is_crib: bool = False) -> np.array:
    """
    Mean show score of each 4-card rotation class, averaged over the 48 possible starters.

    Stage 1 corrects this to the right 46-card conditioning per node (§5.3); the table cannot
    do it here because it is keyed only on the keep and so cannot know the two discards.
    """
    representatives: dict[int, tuple[int, ...]] = {}
    for combo, rotation_id in four_card_rotation_mapping.items():
        if rotation_id not in representatives:
            representatives[rotation_id] = combo

    deck = [int(c) for c in cards.get_deck()]
    scores = np.zeros((len(representatives),), dtype=np.float32)

    for rotation_id, combo in representatives.items():
        held = set(combo)
        total = 0
        for starter in deck:
            if starter in held:
                continue
            total += score_show(combo, starter, is_crib=is_crib)
        scores[rotation_id] = total / (cards.DECK_SIZE - 4)

    return scores


def build_card_pair_score_matrix(rotation_mapping: dict, score_vector: np.array) -> np.array:
    """
    169x169 matrix: given my discard class and theirs, the mean crib score.

    Every one of the 169x169 cells turns out to be reachable (minimum count 6), so the divide
    is always safe; the mask is kept as a cheap invariant rather than because it is needed.
    """
    size = pairs.NUM_PAIR_CLASSES
    score_matrix = np.zeros((size, size), dtype=np.float64)
    counts_matrix = np.zeros((size, size), dtype=np.int64)

    splits = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))

    for combo in itertools.combinations(cards.get_deck(), 4):
        key = tuple(int(c) for c in combo)
        crib_score = score_vector[rotation_mapping[key]]

        for (a1, a2), (b1, b2) in splits:
            index_a = pairs.convert_cards_to_vector_index(combo[a1], combo[a2])
            index_b = pairs.convert_cards_to_vector_index(combo[b1], combo[b2])

            score_matrix[index_a, index_b] += crib_score
            score_matrix[index_b, index_a] += crib_score
            counts_matrix[index_a, index_b] += 1
            counts_matrix[index_b, index_a] += 1

    reachable = counts_matrix > 0
    out = np.zeros((size, size), dtype=np.float32)
    out[reachable] = score_matrix[reachable] / counts_matrix[reachable]
    return out
