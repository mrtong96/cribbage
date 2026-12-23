"""
The variant-F table's two shortcuts, against walking everything.

`table4.fill` does not walk most of its cells. It walks the `flush = (0, 0)` corner, reads back which
seats' flush bits could have mattered, and copies the number into the combinations the mark licenses.
That is an argument, and §7.4's rule is that an argument about the rules is worth exactly what checks
it -- so this walks every cell the slow way and demands the same numbers.

The second shortcut is `states.reachable`, which decides what gets walked at all. It is checked
against the only thing that does not use it: dealing hands and playing them.
"""
from collections import Counter

import numpy as np
import pytest

from prototype.endgame import baseline, priors
from prototype.pegging_head import states, table4, tail

DEPTH = 4


@pytest.fixture(scope='module')
def layout():
    keys, masks, offsets = table4.plan(DEPTH)
    return keys, masks, offsets


def slow(value: states.Value, mask, policy):
    """Every reachable cell walked outright, with no mark and no copying."""
    rows, cols = value.shape()
    mine_all = states.holdings(value.left[0])
    their_all = states.holdings(value.left[1])
    out = np.full((rows, cols), np.nan, dtype=np.float32)
    cache: dict = {}
    for i, j in zip(*np.nonzero(mask)):
        mine, theirs = mine_all[i], their_all[j]
        out[i, j] = tail.expected(
            mine[0], theirs[0], policy, series=value.series, count=value.count, turn=value.turn,
            last=value.last, said_go=value.said_go, flush=(mine[1], theirs[1]), cache=cache)
    return out[mask]


def test_the_flush_mark_copies_only_what_a_walk_would_have_given(layout):
    """
    The whole variant-F saving rests on this: an unmarked seat's flush bit cannot change the value.

    A spread of keys, not the first few -- the go states at the end of the enumeration have the
    tightest reachability and the shortest tails, and are where a mark that leaked would show.
    """
    keys, masks, offsets = layout
    picks = [0, 1, 7, 500, 5_000, 12_345, 20_000, 30_000, len(keys) - 1]
    for index in picks:
        value = keys[index]
        mask = table4.unpack(value, masks[index])
        fast, walked, copied = table4.fill(value, mask, table4.trained)
        want = slow(value, mask, table4.trained)
        assert fast == pytest.approx(want, abs=1e-5, nan_ok=False), (
            f'key {index} {value}: {copied:,} copied cells disagree with a walk')


def test_the_flush_bit_is_in_the_memo_key():
    """
    Two calls that differ only in the flush bits are different values, so a shared memo must not
    serve one for the other. This was true of `expected` until variant F needed it not to be, and it
    is the kind of thing that returns a plausible number rather than an error.
    """
    def policy(seat, hand, series, count, opp_left, flush, said_go):
        ranks = tail.playable(hand, count)
        if flush and len(ranks) > 1:                 # a deliberately flush-dependent policy
            return (ranks[-1],), (1.0,)
        return (ranks[0],), (1.0,)

    # a pair where the two flush settings genuinely disagree, found rather than assumed -- most
    # pairs happen to score the same either way, which is what made an earlier fixture vacuous
    pairs = [(mine, theirs) for mine in ((0, 5), (2, 3, 6), (0, 4, 9), (1, 7))
             for theirs in ((9, 9), (4, 5), (0, 1, 2), (3, 8))]
    moved = [(mine, theirs) for mine, theirs in pairs
             if tail.expected(mine, theirs, policy, cache={})
             != tail.expected(mine, theirs, policy, flush=(1, 0), cache={})]
    assert moved, 'no test pair distinguishes the flush settings; the fixture proves nothing'

    for mine, theirs in moved:
        alone = tail.expected(mine, theirs, policy, flush=(1, 0), cache={})
        cache: dict = {}
        tail.expected(mine, theirs, policy, flush=(0, 0), cache=cache)
        together = tail.expected(mine, theirs, policy, flush=(1, 0), cache=cache)
        assert together == alone, (
            f'{mine} vs {theirs}: a shared memo served the flush=(0,0) value for flush=(1,0)')


def test_reachability_admits_every_position_a_deal_actually_produces():
    """
    `states.reachable` rules cells out for three reasons at once -- card counts, a go constraining a
    hand that no longer exists, and the flush needing distinct ranks. Ruling out too much is silent:
    the solve would just never see those positions. So hands are dealt and played, and every public
    state and holding pair that actually occurs must be admitted.
    """
    keys = priors.keep_ranks()
    marginal = priors.marginal().sum(axis=2)
    rng = np.random.default_rng(19)
    pone_draw = rng.choice(len(keys), size=4_000, p=marginal[0] / marginal[0].sum())
    dealer_draw = rng.choice(len(keys), size=4_000, p=marginal[1] / marginal[1].sum())

    admitted = {}
    for route in states.walk(DEPTH):
        value = route.value
        mask = states.reachable(route.laid, route.blocked, value.left)
        got = admitted.get(value.key())
        admitted[value.key()] = mask if got is None else (got | mask)

    seen = 0
    for a, b in zip(pone_draw, dealer_draw):
        pone, dealer = tuple(keys[a]), tuple(keys[b])
        if any(n > 4 for n in (Counter(pone) + Counter(dealer)).values()):
            continue
        got = _play_to_depth(pone, dealer)
        if got is None:
            continue
        value, holdings = got
        seen += 1
        mask = admitted.get(value.key())
        assert mask is not None, f'unenumerated public state {value} from {pone} vs {dealer}'
        index = (states.holding_index(value.left[0])[(holdings[0], 0)],
                 states.holding_index(value.left[1])[(holdings[1], 0)])
        assert mask[index], f'{value} with {holdings} was dealt but ruled unreachable'
    assert seen > 3_000, f'only {seen} hands reached four lays'


def _play_to_depth(pone, dealer, depth=DEPTH):
    """Play `solved+pegging` against itself and stop the moment `depth` cards are down."""
    hands = [tuple(sorted(pone)), tuple(sorted(dealer))]
    series, count, turn, last, said_go, laid = (), 0, 0, -1, 0, 0
    while laid < depth:
        options = tail.playable(hands[turn], count)
        if not options:
            if tail.playable(hands[1 - turn], count):
                turn, said_go = 1 - turn, 1
                continue
            nxt = 1 - last if hands[1 - last] else last
            series, count, turn, last, said_go = (), 0, nxt, -1, 0
            continue
        if len(options) == 1:
            rank = options[0]
        else:
            ranks, spread = baseline.action_weights(turn, hands[turn], series, count,
                                                    len(hands[1 - turn]), 0, said_go)
            rank = ranks[int(np.argmax(spread))]
        hands[turn] = tail.drop(hands[turn], rank)
        laid += 1
        count += tail.PIPS[rank]
        series += (rank,)
        last = turn
        if count == tail.MAX_COUNT:
            nxt = 1 - turn if hands[1 - turn] else turn
            series, count, turn, last, said_go = (), 0, nxt, -1, 0
            continue
        turn = 1 - turn

    # settle any go that is outstanding, so the state is one where somebody is about to lay
    while hands[0] or hands[1]:
        if hands[turn] and tail.playable(hands[turn], count):
            break
        if tail.playable(hands[1 - turn], count):
            turn, said_go = 1 - turn, 1
            continue
        nxt = 1 - last if hands[1 - last] else last
        series, count, turn, last, said_go = (), 0, nxt, -1, 0
    if not hands[0] and not hands[1]:
        return None
    left = (len(hands[0]), len(hands[1]))
    return states.Value(series, count, turn, last, said_go, left), (hands[0], hands[1])
