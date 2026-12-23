"""
The play kernel: hand-worked at the standard size, exhaustive at the reduced ones (M0).

The hand-worked cases are the ones §3.7 lists as failing quietly -- the limit against the go, which
seat leads after a reset, and a run laid out of order. The exhaustive walk asserts the invariants no
single case can: that the turn always belongs to a seat that can act, that every card is laid once,
and that §4.4a's floors only ever rise and never rise where a seat with cards could still have
played.
"""
import itertools

import numpy as np
import pytest

from version_6.src.jit import awards, play
from version_6.src.rules.size import MINI, NARROW, STANDARD, TINY


def ranks_of(size, *ranks):
    """Cards of these ranks, each a different suit where one rank repeats."""
    out, used = [], {}
    for rank in ranks:
        suit = used.get(rank, 0)
        used[rank] = suit + 1
        out.append(rank * size.suits + suit)
    return out


def walk(size, pone, dealer, order):
    """
    Play `order` -- a list of ranks, each laid by whoever is to act -- and return the awards.

    Settles before each lay, so a pending go lands before whatever is scored next.
    """
    rules = awards.rules_of(size)
    hands, series, state = play.opening(pone, dealer, size)
    out = play.scratch_of(size)
    got = []

    def drain(n):
        for i in range(n):
            got.append((int(out[i, awards.SEAT]), int(out[i, awards.POINTS]),
                        awards.PLAY_REASONS[out[i, awards.REASON]]))

    for want in order:
        drain(play.settle(hands, state, rules, out))
        seat = int(state[play.TURN])
        slot = play.slot_of_rank(hands[seat], want, size.suits)
        assert slot >= 0, f'seat {seat} cannot lay rank {want}'
        drain(play.lay(hands, series, state, slot, rules, out))
    while not play.spent(hands):
        n = play.settle(hands, state, rules, out)
        if n == 0:
            break
        drain(n)
    return got, state, hands


def test_fifteen_pays_two_to_whoever_made_it():
    got, _, _ = walk(STANDARD, ranks_of(STANDARD, 4, 0, 1, 2),
                     ranks_of(STANDARD, 9, 3, 5, 6), [4, 9])
    assert got == [(1, 2, 'fifteen')]


def test_pairs_climb_two_six_twelve():
    """Aces, because four eights are thirty-two and the fourth could not be laid at all."""
    pone = ranks_of(STANDARD, 0, 0, 5, 6)
    dealer = ranks_of(STANDARD, 0, 0, 7, 8)
    got, _, _ = walk(STANDARD, pone, dealer, [0, 0, 0, 0])
    assert got == [(1, 2, 'pair'), (0, 6, 'pair'), (1, 12, 'pair')]


def test_a_run_counts_out_of_order():
    """Three, ace, two: a run because the ranks are consecutive, not because they arrived so."""
    pone = ranks_of(STANDARD, 2, 1, 11, 10)
    dealer = ranks_of(STANDARD, 0, 6, 7, 8)
    got, _, _ = walk(STANDARD, pone, dealer, [2, 0, 1])
    assert got == [(0, 3, 'run')]


def test_the_limit_pays_two_and_never_also_a_go():
    pone = ranks_of(STANDARD, 9, 9, 0, 1)
    dealer = ranks_of(STANDARD, 9, 12, 2, 3)
    got, state, _ = walk(STANDARD, pone, dealer, [9, 9, 9, 0])
    assert (0, 2, 'limit') in got
    assert not any(reason == 'go' for _, _, reason in got)
    assert int(state[play.TOTAL]) == 0, 'the limit resets the series'


def test_a_go_pays_one_to_the_last_layer():
    """Three tens reach thirty and nobody holds an ace, so the series dies one short of the limit."""
    pone = ranks_of(STANDARD, 9, 9, 1, 1)
    dealer = ranks_of(STANDARD, 9, 9, 1, 1)
    got, state, _ = walk(STANDARD, pone, dealer, [9, 9, 9])
    assert (0, 1, 'go') in got
    assert not any(reason == 'limit' for _, _, reason in got)
    assert int(state[play.FLOOR_PONE]) == 1 and int(state[play.FLOOR_DEALER]) == 1, \
        'both held cards and neither could answer with the room at one'


def test_the_reset_leads_with_the_seat_that_did_not_lay_last():
    pone = ranks_of(STANDARD, 9, 9, 1, 1)
    dealer = ranks_of(STANDARD, 9, 9, 1, 1)
    _, state, _ = walk(STANDARD, pone, dealer, [9, 9, 9])
    assert int(state[play.TURN]) == 1, 'the pone laid last, so the dealer leads the new series'
    assert int(state[play.LAST]) == awards.NOBODY


def test_the_last_card_pays_one_and_is_not_a_go():
    pone = ranks_of(STANDARD, 0, 1)
    dealer = ranks_of(STANDARD, 2, 3)
    size = STANDARD
    got, _, hands = walk(size, pone, dealer, [0, 2, 1, 3])
    assert got[-1] == (1, 1, 'last card')
    assert not any(reason == 'go' for _, _, reason in got)


@pytest.mark.parametrize('size', [TINY, MINI, NARROW])
def test_invariants_hold_over_every_line(size):
    """
    Walk every lay order of a sample of keep pairs and assert what no single case can.

    NARROW is the only reduced size whose count can pass `limit - biggest`, so it is the only one
    where a go, a reset or a floor happens at all -- which is why the parametrisation includes it
    and why a check that ran only at MINI would prove nothing about any of them.
    """
    rules = awards.rules_of(size)
    rng = np.random.default_rng(0)
    resets = floors = 0

    for _ in range(60):
        deal = rng.choice(size.deck, size=2 * size.kept, replace=False)
        pone, dealer = list(deal[:size.kept]), list(deal[size.kept:])
        hands, series, state = play.opening(pone, dealer, size)
        out = play.scratch_of(size)
        acts = np.zeros(size.ranks, dtype=np.int64)
        laid, seen_floor = 0, (0, 0)

        for _ in range(2 * size.kept + 8):
            if play.spent(hands):
                break
            play.settle(hands, state, rules, out)
            if play.spent(hands):
                break
            seat = int(state[play.TURN])
            n = play.playable_ranks(hands[seat], int(state[play.TOTAL]), rules, acts)
            assert n > 0, 'the seat to act must be able to act'
            pick = int(acts[rng.integers(0, n)])
            before_total = int(state[play.TOTAL])
            play.lay(hands, series, state, play.slot_of_rank(hands[seat], pick, size.suits),
                     rules, out)
            laid += 1

            assert int(state[play.TOTAL]) <= size.limit, 'the count never passes the limit'
            if int(state[play.TOTAL]) == 0 and before_total > 0:
                resets += 1
            now = (int(state[play.FLOOR_PONE]), int(state[play.FLOOR_DEALER]))
            assert now[0] >= seen_floor[0] and now[1] >= seen_floor[1], 'floors only rise'
            for s in range(2):
                assert now[s] < size.biggest, 'a seat with cards cannot decline below limit-biggest'
                if now[s] > seen_floor[s]:
                    floors += 1
                    assert play.consistent(hands[s], state, s, rules), \
                        'the floor must not forbid a holding the seat actually has'
            seen_floor = now

        assert laid == 2 * size.kept, 'every card is laid exactly once'

    if size is NARROW:
        assert resets > 0 and floors > 0, 'NARROW must actually reach a go'
    else:
        assert floors == 0, 'a deck that cannot reach a go must raise no floor'


def test_the_slot_of_a_card_is_not_the_slot_of_its_rank():
    """
    Two lookups answering two questions, which a hand holding a pair separates.

    `slot_of_rank` serves a strategy -- any card of the rank will do, since the play reads no suit
    -- and `slot_of_card` serves a caller removing one named card from a hand. Collapsing them
    would let `lay` take a card the seat holds a sibling of but not that card itself.
    """
    hand = np.array(ranks_of(STANDARD, 4, 4, 7, 9), dtype=np.int64)
    assert play.slot_of_rank(hand, 4, STANDARD.suits) == 0
    assert play.slot_of_card(hand, int(hand[1])) == 1, 'the second five, not the first'
    for slot, card in enumerate(hand):
        assert play.slot_of_card(hand, int(card)) == slot


@pytest.mark.parametrize('size', (TINY, MINI, NARROW, STANDARD))
def test_a_card_the_hand_does_not_hold_has_no_slot(size):
    """`-1` rather than a plausible slot, which is what `lay` reads to refuse the card."""
    hand = np.array(ranks_of(size, 0, 1), dtype=np.int64)
    held = {int(card) for card in hand}
    for card in range(size.deck):
        assert (play.slot_of_card(hand, card) >= 0) is (card in held)


def test_an_emptied_slot_is_not_matched_by_a_card_that_left_it():
    """`EMPTY` is a sentinel, not a card, and a scan that compared loosely would rediscover it."""
    hand = np.array(ranks_of(STANDARD, 2, 6), dtype=np.int64)
    gone = int(hand[0])
    hand[0] = awards.EMPTY
    assert play.slot_of_card(hand, gone) == -1
    assert play.slot_of_card(hand, int(hand[1])) == 1


def test_the_rules_row_is_built_once_per_size_and_cannot_be_written():
    """
    Shared across every `Play` in the process, which is only safe because no kernel writes to it.

    A solver builds one position per evaluated cell and was rebuilding this row each time.
    """
    assert awards.rules_of(STANDARD) is awards.rules_of(STANDARD)
    assert awards.rules_of(MINI) is not awards.rules_of(STANDARD)
    with pytest.raises(ValueError):
        awards.rules_of(STANDARD)[awards.LIMIT] = 99
