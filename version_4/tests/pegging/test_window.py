"""
The enumeration of the opening window, against the rules engine that defines it (§18.5 V1).

`window.py` describes the play a second time — the go, the thirty-one reset, who leads next — so
§7.4's rule applies: a second description is allowed only where something checks it against the
first. The check here is `rules/pegging.py` itself. Hands are dealt, played through the engine, and
every position the engine actually produces has to appear in the enumeration *and* be admitted by
`reachable`.

Ruling out too much is the silent failure. A position wrongly excluded costs nothing at build time
and simply never gets solved, so the test is written in the direction that catches it: the engine
proposes, the enumeration must accept.
"""
import random
from collections import Counter
from itertools import combinations, combinations_with_replacement

import pytest

from version_4.src.pegging import window
from version_4.src.pegging.key import HELD
from version_4.src.rules.cards import DECK, RANKS
from version_4.src.rules.pegging import MAX_COUNT, PlayState, play
from version_4.src.rules.seats import Seat

SEATS = (Seat.PONE, Seat.DEALER)
SLOT = {Seat.PONE: 0, Seat.DEALER: 1}


def _deal(rng):
    cards = rng.sample(DECK, 2 * HELD)
    return {Seat.PONE: tuple(cards[:HELD]), Seat.DEALER: tuple(cards[HELD:])}


def _observe(hands, rng, depth):
    """
    Play until `depth` cards are down, then report the public position and both holdings.

    **Only `play` is used to move.** The engine resolves the go itself — `_next_turn` keeps the same
    seat when the opponent cannot answer, and `_close_if_over` resets when neither can — so there is
    no separate go transition for a test to simulate. An earlier version of this helper re-derived
    that logic and disagreed with the engine, which is the very mistake the test exists to catch.

    Returns `None` where the hand ends first. The chooser is arbitrary on purpose: the enumeration
    must cover every line the rules permit, not the lines one policy happens to take.
    """
    state = PlayState(hands=dict(hands), series=(), total=0, turn=Seat.PONE, last_player=None)
    laid = {Seat.PONE: [], Seat.DEALER: []}
    while sum(len(v) for v in laid.values()) < depth:
        if state.is_done:
            return None
        seat = state.turn
        state, _ = play(state, rng.choice(state.legal_plays(seat)))
        laid[seat].append(1)
    if state.is_done:
        return None

    # `said_go` is public and needs no tracking: if the seat about to lay is also the one who laid
    # last, the opponent was asked in between and could not answer
    said_go = 1 if (state.last_player is state.turn and state.series) else 0
    ranks = lambda cards: tuple(sorted(c.rank.order for c in cards))
    value = window.Value(
        tuple(c.rank.order for c in state.series), state.total, SLOT[state.turn],
        -1 if state.last_player is None else SLOT[state.last_player], said_go,
        (len(state.hands[Seat.PONE]), len(state.hands[Seat.DEALER])))
    return value, (ranks(state.hands[Seat.PONE]), ranks(state.hands[Seat.DEALER]))


# --------------------------------------------------------------------------- the holding space

def test_holdings_are_the_plain_multisets_then_the_flushable_ones():
    """
    A flush is four cards of one suit, so a flushed keep has four distinct ranks and so does every
    remainder of it. That is why the space is `ranks + C(13, left)` and not twice the ranks.
    """
    for left in range(1, HELD + 1):
        plain = list(combinations_with_replacement(range(len(RANKS)), left))
        flushable = list(combinations(range(len(RANKS)), left))
        got = window.holdings(left)
        assert len(got) == len(plain) + len(flushable)
        assert [hand for hand, flag in got if not flag] == plain
        assert [hand for hand, flag in got if flag] == flushable
        assert all(len(set(hand)) == len(hand) for hand, flag in got if flag)


def test_the_holding_index_round_trips():
    """Callers index into `holdings`' order, so it is part of the contract."""
    for left in (1, 2, 3, 4):
        where = window.holding_index(left)
        for index, hand in enumerate(window.holdings(left)):
            assert where[hand] == index


def test_counts_matches_the_holdings_it_describes():
    for left in (1, 2, 3):
        table = window.counts(left)
        for index, (ranks, _) in enumerate(window.holdings(left)):
            assert list(table[index]) == [ranks.count(r) for r in range(len(RANKS))]


# --------------------------------------------------------------------------- the walk

def test_two_lays_cannot_produce_a_go():
    """
    The count after one card is at most ten, so the answer always plays. This is why a two-ply
    window may assume the seats alternate and a four-ply one may not.
    """
    routes = window.walk(2)
    assert all(not route.blocked for route in routes)
    assert all(route.value.left == (HELD - 1, HELD - 1) for route in routes)
    assert len({route.value.key() for route in routes}) == len(RANKS) ** 2


def test_four_lays_do_produce_gos_and_uneven_splits():
    """The claim §18.5 rests on: strict alternation is wrong for a four-lay window."""
    routes = window.walk(4)
    assert any(route.blocked for route in routes), 'no go was enumerated in four lays'
    splits = Counter(route.value.left for route in routes)
    assert (HELD - 2, HELD - 2) in splits
    assert any(left != (HELD - 2, HELD - 2) for left in splits), splits


def test_the_walk_lays_exactly_the_cards_it_claims():
    """A go moves no card, so it must not advance the depth."""
    for depth in (1, 2, 3, 4):
        for route in window.walk(depth):
            assert len(route.laid[0]) + len(route.laid[1]) == depth
            assert route.value.left == (HELD - len(route.laid[0]), HELD - len(route.laid[1]))


def test_the_acting_seat_always_has_a_card():
    """`_settle` runs the go rule to a fixpoint, so what comes back is a seat about to lay."""
    for depth in (2, 4):
        for route in window.walk(depth):
            assert route.value.left[route.value.turn] > 0


def test_the_count_is_the_pip_sum_of_the_series():
    """They reset together, which is what lets a key drop one of them."""
    for depth in (1, 2, 3, 4):
        for route in window.walk(depth):
            assert route.value.count == sum(window.PIPS[r] for r in route.value.series)
            assert route.value.count <= MAX_COUNT


def test_no_rank_is_laid_more_than_the_deck_holds():
    for route in window.walk(4):
        down = Counter(route.laid[0]) + Counter(route.laid[1])
        assert not down or max(down.values()) <= 4


def test_laid_is_in_play_order_because_blocked_indexes_into_it():
    """
    `blocked` records how many cards a seat had laid when it was stuck, and `reachable` slices
    `laid` at that index to recover what it laid *afterwards*. Sorting would answer that with the
    highest-ranked cards instead — which admitted a seat that had already played the very card it
    was recorded as stuck without.
    """
    unsorted = [route for route in window.walk(4)
                if any(list(side) != sorted(side) for side in route.laid)]
    assert unsorted, 'no route lays out of rank order; the ordering claim is untested'
    for route in unsorted[:50]:
        for seat, ceiling, already, stuck in route.blocked:
            if not stuck:
                continue
            after = route.laid[seat][already:]
            assert all(window.PIPS[rank] > ceiling for rank in after), (
                f'{route.laid[seat]} at index {already} keeps a card of {ceiling} pips or fewer')


# --------------------------------------------------------------------------- against the engine

@pytest.mark.parametrize('depth', [2, 4])
def test_every_position_the_engine_reaches_is_enumerated(depth):
    """
    The direction that catches the silent failure: the rules engine proposes, `walk` must accept.

    A position wrongly left out costs nothing at build time and simply never gets solved.
    """
    rng = random.Random(19)
    enumerated = {}
    for route in window.walk(depth):
        got = enumerated.get(route.value.key())
        mask = window.reachable(route.laid, route.blocked, route.value.left)
        enumerated[route.value.key()] = mask if got is None else (got | mask)

    seen = 0
    for _ in range(400):
        got = _observe(_deal(rng), rng, depth)
        if got is None:
            continue
        value, hands = got
        seen += 1
        mask = enumerated.get(value.key())
        assert mask is not None, f'engine reached an unenumerated position: {value}'
        spot = (window.holding_index(value.left[0])[(hands[0], 0)],
                window.holding_index(value.left[1])[(hands[1], 0)])
        assert mask[spot], f'{value} with {hands} was dealt and played but ruled unreachable'
    assert seen > 300, f'only {seen} hands reached {depth} lays'


def test_reachability_rules_out_a_deck_that_cannot_supply_the_cards():
    """Eight cards come from a deck with four of each rank, and the mask has to say so."""
    laid = ((0, 0), (0, 0))                       # all four aces already down
    left = (HELD - 2, HELD - 2)
    mask = window.reachable(laid, (), left)
    where = window.holding_index(left[0])
    holds_ace = where[((0, 1), 0)]
    assert not mask[holds_ace].any(), 'a fifth ace was admitted'


def test_a_stuck_seat_cannot_be_holding_a_card_it_could_have_played():
    """
    The go constrains a hand that no longer exists, which is why `blocked` carries the count of
    cards laid at the time as well as the ceiling.
    """
    left = (HELD - 2, HELD - 2)
    ceiling = 1                                    # count 30: only an ace would fit
    blocked = ((0, ceiling, 2, True),)
    mask = window.reachable(((10, 12), (10, 12)), blocked, left)
    where = window.holding_index(left[0])
    for hand, flag in window.holdings(left[0]):
        if flag:
            continue
        row = mask[where[(hand, flag)]]
        if any(window.PIPS[r] <= ceiling for r in hand):
            assert not row.any(), f'{hand} holds a playable card but was admitted as stuck'
