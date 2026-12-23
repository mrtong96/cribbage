"""
Fast hand generation for estimating `K` (DESIGN.md §7.1.3).

Estimating a histogram needs far more hands than estimating a mean, and the obvious loop through
`rules/hand.py` manages about two thousand a second. A profile put the time in four places, none
of which is the game: 41% canonicalizing six cards and pricing fifteen throws, 21% re-deriving show
scores that `showtable` already holds, 21% consulting the pegging table through Python objects, and
15% in the immutable-state play loop.

Every one of those has an answer that already exists, so this module assembles rather than invents:

  * `nodes.deal_to_node` and `nodes.deal_to_rotation` turn a sorted deal into a node and the
    permutation back to physical cards — both **policy-free**, so neither goes stale;
  * `pegging/kernel.play_hand` plays the pegging, compiled and differential-tested against the
    engine;
  * `rules/showtable` holds every show and crib score already.

**The policy enters as a distribution over throws, never as a chosen throw.** §2.4 records that
v3's regret-matching work found mixed strategies genuinely exist at a minority of information sets,
and §5.7 keeps that machinery in scope — so a generator that could only tabulate a greedy argmax
would be a dead end. What is passed in is `(2, nodes, 15)` of cumulative weight; greedy is the
degenerate case where all the mass sits on one throw, and a mixed policy needs no change here at
all.

**What is *not* used is `rules/hand.py`.** Its award stream exists so scoring can stop the instant
a player reaches 121 (§3.4). `K` is sampled from level scores, where the largest hand this project
has measured is 77 points, so nothing can cross — and the ordered awards are pure overhead. That is
also precisely §7.1.2's boundary: this generator is valid exactly where the histogram abstraction
is.

Correctness rests on `tests/score_histogram/test_generate.py`, which deals the same cards to this
and to `rules/hand.play_hand` and requires the same two scores. Without it this is a fourth
description of a hand.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from version_4.src.jit.dealing import draw_throw, shuffle, take
from version_4.src.jit.ranking import colex_rank
from version_4.src.jit.sorting import insertion_sort
from version_4.src.pegging import kernel
from version_4.src.rules.cards import DEALT, DECK, RANKS

#: cards dealt across both hands plus the starter
PER_HAND = 2 * DEALT + 1

#: cards each player keeps
KEPT = 4

#: the fifteen ways to throw two of six, as positions within a sorted deal
THROWS = np.array([(a, b) for a in range(DEALT) for b in range(a + 1, DEALT)], dtype=np.int64)

#: where each piece of a hand sits in the `parts` output of `play_one`. Seat-indexed entries are
#: (pone, dealer); the crib and heels belong to the dealer by the rules and need no seat.
PART_KEEP = 0
PART_THROW = 2
PART_SHOW = 4
PART_PEG = 6
PART_CRIB = 8
PART_HEELS = 9
PARTS_SIZE = 10

DECK_SIZE = len(DECK)
NUM_RANKS = len(RANKS)


@njit(cache=True)
def play_one(deck, node_of, rotation_of, rotations, throw_cdf, throws,
             choose_six, choose_four, show_hand, show_crib, jack_low, keep_index, throw_class,
             keys, values, counts, temperature,
             six, keep, ranks, crib, left, flush, thrown,
             slots, actions, seats, running, ranks_out, record, parts):
    """
    One hand: what each seat scored, the decisions that produced it, and where the points came from.

    `record` receives the thirteen cards, the two throws and the order the cards were laid, so the
    hand can be **replayed** through `rules/hand.py` rather than re-derived from a seed. §7.3.4
    makes that the project's rule for a reason: the two paths draw from different generators, so a
    seed reproduces nothing across them, while a recorded decision reproduces everything.

    `parts` receives the same hand broken into its phases and the classes that produced them — see
    the `PART_*` offsets. A consumer pricing a *discard* needs this rather than the totals: what a
    throw is worth splits across phases that depend on different things, the crib on the cards
    thrown and everything else on the cards kept (§8.1.2). Deriving it outside would mean a second
    description of a hand, which §7.1.3 exists to avoid.

    Only a caller that needs them pays for the extra writes — the hand itself is unchanged.
    """
    shuffle(deck, PER_HAND)
    starter = deck[PER_HAND - 1]
    for slot in range(PER_HAND):
        record[slot] = deck[slot]

    pone_points = 0
    dealer_points = 0

    for seat in range(2):
        take(deck, seat * DEALT, six, DEALT)
        node, choice = draw_throw(six, DEALT, node_of, throw_cdf, choose_six, seat)
        order = rotations[rotation_of[colex_rank(six, choose_six, DEALT)]]
        parts[PART_KEEP + seat] = keep_index[node, choice]
        parts[PART_THROW + seat] = throw_class[node, choice]

        first = order[throws[choice, 0]]
        second = order[throws[choice, 1]]
        # store the *resolved* positions, not the canonical slot: the rotation has already been
        # applied here, and making a replay redo it would be a second description of the mapping
        record[PER_HAND + 2 * seat] = first
        record[PER_HAND + 2 * seat + 1] = second
        thrown[seat, 0] = six[first]
        thrown[seat, 1] = six[second]

        held = 0
        for slot in range(DEALT):
            if slot != first and slot != second:
                keep[seat, held] = six[slot]
                held += 1
        insertion_sort(keep[seat], KEPT)

        suited = True
        for slot in range(KEPT):
            ranks[seat, slot] = keep[seat, slot] % NUM_RANKS
            if keep[seat, slot] // NUM_RANKS != keep[seat, 0] // NUM_RANKS:
                suited = False
        insertion_sort(ranks[seat], KEPT)
        flush[seat] = 1 if suited else 0
        left[seat] = KEPT

        points = show_hand[colex_rank(keep[seat], choose_four, KEPT), starter]
        parts[PART_SHOW + seat] = points
        if seat == 0:
            pone_points += points
        else:
            dealer_points += points

    parts[PART_HEELS] = 0
    if starter % NUM_RANKS == jack_low:
        dealer_points += 2
        parts[PART_HEELS] = 2

    pegged_pone, pegged_dealer, laid = kernel.play_hand(
        ranks, left, flush, keys, values, counts, temperature, False,
        slots, actions, seats, running, ranks_out)
    pone_points += pegged_pone
    dealer_points += pegged_dealer
    parts[PART_PEG] = pegged_pone
    parts[PART_PEG + 1] = pegged_dealer
    for slot in range(laid):
        record[PER_HAND + 4 + slot] = ranks_out[slot]

    crib[0] = thrown[0, 0]
    crib[1] = thrown[0, 1]
    crib[2] = thrown[1, 0]
    crib[3] = thrown[1, 1]
    insertion_sort(crib, KEPT)
    crib_points = show_crib[colex_rank(crib, choose_four, KEPT), starter]
    dealer_points += crib_points
    parts[PART_CRIB] = crib_points
    return pone_points, dealer_points, laid


@njit(cache=True)
def generate(hands, node_of, rotation_of, rotations, throw_cdf, throws,
             choose_six, choose_four, show_hand, show_crib, jack_low, keep_index, throw_class,
             keys, values, counts, temperature, out_pone, out_dealer, seed):
    """
    Play `hands` complete hands from level scores and record what each seat scored.

    Delegates to `play_one` so there is a single description of a hand: this loop exists only to
    amortise the buffers and to discard the decision record, which a histogram does not need.
    """
    np.random.seed(seed)
    deck = np.arange(DECK_SIZE).astype(np.int64)
    six = np.empty(DEALT, np.int64)
    keep = np.empty((2, KEPT), np.int64)
    crib = np.empty(KEPT, np.int64)
    ranks = np.empty((2, KEPT), np.int64)
    left = np.empty(2, np.int64)
    flush = np.empty(2, np.int64)
    thrown = np.empty((2, 2), np.int64)
    record = np.empty(PER_HAND + 4 + kernel.MAX_DECISIONS, np.int64)
    parts = np.empty(PARTS_SIZE, np.int64)

    slots = np.empty(kernel.MAX_DECISIONS, np.int64)
    actions = np.empty(kernel.MAX_DECISIONS, np.int64)
    seats = np.empty(kernel.MAX_DECISIONS, np.int64)
    running = np.empty(kernel.MAX_DECISIONS, np.int64)
    ranks_out = np.empty(kernel.MAX_DECISIONS, np.int64)

    for hand in range(hands):
        pone, dealer, _ = play_one(
            deck, node_of, rotation_of, rotations, throw_cdf, throws,
            choose_six, choose_four, show_hand, show_crib, jack_low, keep_index, throw_class,
            keys, values, counts, temperature,
            six, keep, ranks, crib, left, flush, thrown,
            slots, actions, seats, running, ranks_out, record, parts)
        out_pone[hand] = pone
        out_dealer[hand] = dealer
    return hands


#: where each piece sits in a decision record — thirteen cards, then each seat's two thrown
#: positions within its *sorted* six, then the ranks in the order they were laid
RECORD_CARDS = 0
RECORD_THROWS = PER_HAND
RECORD_PLAYS = PER_HAND + 4
RECORD_SIZE = PER_HAND + 4 + kernel.MAX_DECISIONS
