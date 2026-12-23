"""
The node table (DESIGN.md §3.6, §6.3).

The two counts are the test. 962,988 rotations and 20,358,520 deals are facts about cribbage
(§3.6), derived here by a completely different route than the document derived them — so agreeing
with both at once is strong evidence the canonicalization is the exact quotient it claims to be
rather than merely a consistent hash.

Beyond that, the per-throw columns get checked against the engine directly, because every one of
them is an opportunity to be off by a suit or a starter.
"""
from collections import Counter
from itertools import combinations, permutations
from math import factorial

import numpy as np
import pytest

from version_4.src.discard.classes import class_index
from version_4.src.discard.nodes import THROWS, Nodes, cards_from_key, keep_indices, nodes
from version_4.src.rules.cards import DEALT, DECK, RANKS, position, rank_of, suit_of
from version_4.src.rules.limits import all_keeps
from version_4.src.rules.scoring import score_show

KEEPS = list(all_keeps())


@pytest.fixture(scope='module')
def table() -> Nodes:
    return nodes()


# --- the counts ------------------------------------------------------------------------------------

def test_the_rotation_count_is_the_one_the_design_records(table):
    assert len(table) == 962_988


def test_every_deal_is_accounted_for(table):
    """
    `C(52,6)`, exactly. A canonicalization that merged two genuinely different holdings would still
    produce a plausible node count and would not produce this.
    """
    assert table.deals == 20_358_520


def test_no_node_is_empty(table):
    assert (table.weight > 0).all()


def test_the_throw_axis_is_the_fifteen_ways_to_throw_two_of_six():
    assert len(THROWS) == 15
    assert all(len(t) == 2 for t in THROWS)
    assert len(set(THROWS)) == 15


def test_every_node_holds_six_distinct_cards(table):
    sample = table.cards[::40_000].astype(np.int64)
    assert sample.shape[1] == DEALT
    assert (np.diff(np.sort(sample, axis=1), axis=1) > 0).all()


# --- the canonical form -------------------------------------------------------------------------------

def test_a_canonical_key_round_trips():
    assert cards_from_key(((0, 1, 2), (3, 4), (5,), ())) == [0, 1, 2, 16, 17, 31]


def _key(cards) -> tuple:
    """The canonical key: per-suit rank tuples, sorted, which is the quotient by relabelling."""
    by_suit = ([], [], [], [])
    for card in cards:
        by_suit[suit_of(card)].append(rank_of(card))
    return tuple(sorted(tuple(group) for group in by_suit))


def test_nodes_are_representatives_of_their_own_key(table):
    """
    The round trip. Which suit label a node ends up using does not matter — sorting the per-suit
    groups puts the empty suits first, so an all-one-suit node comes out labelled with the *last*
    suit — but that every node is the representative its own key names does.
    """
    for row in table.cards[::40_000].astype(np.int64):
        assert cards_from_key(_key(row)) == sorted(row.tolist())


def test_every_relabelling_collapses_to_one_node(table):
    """
    The property that makes the reduction exact rather than a hash (§3.6): all 24 suit
    permutations of a holding are the same problem, and must land on the same representative. If
    two of them did not, the weights would be split and `deals` would still come out right.
    """

    for row in table.cards[::200_000].astype(np.int64):
        forms = {tuple(cards_from_key(_key(
            [perm[suit_of(c)] * len(RANKS) + rank_of(c) for c in row])))
            for perm in permutations(range(4))}
        assert len(forms) == 1


# --- the per-throw columns ------------------------------------------------------------------------------

def test_the_columns_match_the_engine(table):
    """
    Class, keep key and show value, checked against direct scoring for every throw of a real node.

    The show value is the one worth brute-forcing: it averages over the 46 starters the six dealt
    cards leave, and averaging over 48 instead is a mistake that shifts every number slightly
    without ever looking wrong (§6.3).
    """
    for node in (0, 500_000, len(table) - 1):
        six = [DECK[i] for i in table.cards[node]]
        unseen = [c for c in DECK if c not in six]
        for slot, throw in enumerate(THROWS):
            keep = tuple(c for i, c in enumerate(six) if i not in throw)
            thrown = [six[throw[0]], six[throw[1]]]

            assert table.throw_class[node, slot] == class_index(*thrown)
            assert table.keep_index[node, slot] == KEEPS.index(
                tuple(sorted(c.rank.order for c in keep)))
            assert table.keep_flush[node, slot] == (len({c.suit for c in keep}) == 1)

            want = sum(score_show(keep, s).total for s in unseen) / len(unseen)
            assert table.keep_show[node, slot] == pytest.approx(want, abs=1e-5)


def test_heels_is_blocked_by_the_jacks_in_hand(table):
    for node in (0, 500_000, len(table) - 1):
        jacks = sum(1 for i in table.cards[node] if DECK[i].rank.order == 10)
        assert table.heels[node] == pytest.approx(2 * (4 - jacks) / 46, abs=1e-6)


def test_keep_indices_cover_the_1820_keeps(table):
    """
    Every keep is reachable. A keep no node can produce would be a hole in the stage-2 prior, and
    stage 2 is keyed by exactly this index (§7.1.1).
    """
    assert table.keep_index.min() >= 0
    assert len(np.unique(table.keep_index)) == len(KEEPS)


def test_keep_indices_match_the_keep_list():
    """The base-13 lookup must agree with the list it was built from, for every keep."""
    ranks = np.array([list(keep) for keep in KEEPS])
    assert np.array_equal(keep_indices(ranks), np.arange(len(KEEPS)))


def test_the_keep_index_ignores_the_order_of_the_cards():
    ranks = np.array([[7, 2, 11, 2], [2, 2, 7, 11]])
    assert keep_indices(ranks)[0] == keep_indices(ranks)[1]


# --- shape -------------------------------------------------------------------------------------------------

def test_every_array_has_a_row_per_node(table):
    for name in ('cards', 'weight', 'throw_class', 'keep_show', 'keep_index', 'keep_flush',
                 'heels'):
        assert len(getattr(table, name)) == len(table)


def test_show_values_are_in_a_sane_range(table):
    assert table.keep_show.min() >= 0
    assert table.keep_show.max() < 24        # the best keep averages far below its own ceiling


# --- the prior each node carries ------------------------------------------------------------------

def _stabiliser(key: tuple) -> int:
    """Suit relabellings that leave this canonical key unchanged."""
    total = 1
    for _, repeats in Counter(key).items():
        total *= factorial(repeats)
    return total


def test_each_node_carries_the_number_of_deals_it_stands_for(table):
    """
    Per node, not just in total.

    `weight` is the prior the whole discard solve averages over — `δ_discard`, the keep
    distribution and the throw marginals are all weighted by it — so a weight moved from one node
    to another biases every stage-1 number while leaving the sum, and every other test here,
    exactly right.

    The closed form is independent of how the table was built: a canonical key stands for one orbit
    of the suit group, so it represents `24 / |stabiliser|` deals, where the stabiliser is the
    relabellings that permute equal suit-groups among themselves.
    """
    generator = np.random.default_rng(0)
    for row in generator.choice(len(table), size=20_000, replace=False):
        assert table.weight[row] == 24 // _stabiliser(_key(table.cards[row].astype(np.int64)))


def test_the_only_weights_are_orbit_sizes(table):
    """
    Four suits give a group of order 24, so an orbit can only be 24 over a divisor of it. Anything
    else in this column would mean the canonicalization is not a group quotient at all.
    """
    assert set(np.unique(table.weight).tolist()) == {4, 6, 12, 24}


def test_a_single_suited_hand_is_the_rarest_kind(table):
    """
    Six cards of one suit can be dealt four ways — one per suit — and the closed form says so:
    three empty groups leave a stabiliser of `3! = 6`, and `24 / 6 = 4`.
    """
    suited = [row for row in range(0, len(table), 5000)
              if len(set(suit_of(table.cards[row].astype(np.int64)))) == 1]
    assert suited, 'expected at least one single-suited node in the sample'
    assert all(table.weight[row] == 4 for row in suited)


def test_the_weights_sum_to_every_deal(table):
    """
    The check that already existed, kept — but it is a *necessary* condition only, which is the
    point of the per-node test above.
    """
    assert int(table.weight.sum()) == 20_358_520
