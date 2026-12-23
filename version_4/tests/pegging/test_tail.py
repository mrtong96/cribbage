"""
The tail walk against the rules engine, and its layout against itself (§18.5 V2).

`tail.py` transcribes the go, the thirty-one reset and last card — control flow rather than scoring,
since pairs and runs are borrowed from `rules/pegging.py`. §7.4 permits that only where something
checks it, and the check is the engine: hands whose every play is forced are replayed through
`rules.pegging.play` and the awards must match what `expected` returns.

Forced hands are the right instrument here precisely because they remove the policy from the
comparison. What is left is the part that was written out by hand.
"""
import numpy as np
import pytest

from version_4.src.pegging import serving, tail, window
from version_4.src.pegging.key import HELD
from version_4.src.rules.cards import RANKS, Card, Suit
from version_4.src.rules.pegging import PlayState, play
from version_4.src.rules.seats import Seat

MODELS = 'version_4/resources/models/'
SLOT = {Seat.PONE: 0, Seat.DEALER: 1}


def _cards(ranks):
    """One card per rank, copies taking different suits so a pair is never one card twice."""
    seen: dict[int, int] = {}
    out = []
    for rank in ranks:
        out.append(Card(RANKS[rank], tuple(Suit)[seen.get(rank, 0)]))
        seen[rank] = seen.get(rank, 0) + 1
    return tuple(out)


def _engine_differential(mine, theirs):
    """Play a forced hand through the engine and total the pegging awards, pone minus dealer."""
    state = PlayState(hands={Seat.PONE: _cards(mine), Seat.DEALER: _cards(theirs)},
                      series=(), total=0, turn=Seat.PONE, last_player=None)
    points = {Seat.PONE: 0, Seat.DEALER: 0}
    while not state.is_done:
        legal = state.legal_plays(state.turn)
        assert len({card.rank.order for card in legal}) == 1, 'the hand is not forced'
        state, awards = play(state, legal[0])
        for award in awards:
            points[award.seat] += award.points
    return points[Seat.PONE] - points[Seat.DEALER]


def _only(seat, hand, series, count, opp_left, flush, said_go):
    """A policy with no opinion, for hands that offer no choice."""
    legal = window.playable(hand, count)
    return legal, np.ones(len(legal)) / max(len(legal), 1)


#: hands a deck can actually supply -- at most four of a rank across *both* seats. Eight tens would
#: be forced too, and would even pass, because the count jams before a fifth is ever laid; a fixture
#: that relies on that is testing the arithmetic of an impossible hand.
FORCED = [
    ((9, 9, 9, 9), (0, 0, 0, 0)),      # tens against aces: the count jams and the go is paid
    ((4, 4, 4, 4), (9, 9, 9, 9)),      # fives against tens: fifteens and a thirty-one
    ((12, 12, 12, 12), (0, 0, 0, 0)),
    ((0, 0), (0, 0)),
    ((9, 9), (9, 9)),
    ((3, 3, 3), (7, 7, 7)),
]


@pytest.mark.parametrize('mine,theirs', FORCED)
def test_a_forced_hand_scores_what_the_engine_awards(mine, theirs):
    """
    Where nobody has a choice the policy cannot matter, so the expectation must equal what the hand
    actually pays — the one place `expected` and the engine are directly comparable.
    """
    got = tail.expected(mine, theirs, _only, cache={})
    assert got == pytest.approx(_engine_differential(mine, theirs))


def test_lay_points_matches_the_engine_award_for_award():
    """`lay_points` borrows the scorers; this checks it borrows them correctly."""
    rng = np.random.default_rng(5)
    for _ in range(300):
        length = int(rng.integers(1, 5))
        series = tuple(int(r) for r in rng.integers(0, len(RANKS), size=length))
        rank = int(rng.integers(0, len(RANKS)))
        if sum(window.PIPS[r] for r in (*series, rank)) > 31:
            continue
        laid = _cards(series)
        state = PlayState(hands={Seat.PONE: _cards((rank,)), Seat.DEALER: ()},
                          series=laid, total=sum(c.pips for c in laid),
                          turn=Seat.PONE, last_player=Seat.DEALER)
        _, awards = play(state, _cards((rank,))[0])
        engine = sum(a.points for a in awards if a.seat is Seat.PONE
                     and a.reason.name not in ('GO', 'LAST_CARD'))
        assert tail.lay_points(series, rank) == engine, (series, rank)


def test_the_flush_bit_is_part_of_the_memo_key():
    """
    Two calls differing only in the flush bits are different values, so a shared memo must not serve
    one for the other. The bit changes what `policy` is asked, not what the cards score.
    """
    def flush_sensitive(seat, hand, series, count, opp_left, flush, said_go):
        legal = window.playable(hand, count)
        if flush and len(legal) > 1:
            return (legal[-1],), np.ones(1)
        return (legal[0],), np.ones(1)

    pairs = [((0, 5), (9, 9)), ((2, 3, 6), (4, 5)), ((0, 4, 9), (0, 1, 2)), ((1, 7), (3, 8))]
    moved = [(a, b) for a, b in pairs
             if tail.expected(a, b, flush_sensitive, cache={})
             != tail.expected(a, b, flush_sensitive, flush=(1, 0), cache={})]
    assert moved, 'no pair distinguishes the flush settings; the fixture proves nothing'

    for mine, theirs in moved:
        alone = tail.expected(mine, theirs, flush_sensitive, flush=(1, 0), cache={})
        shared: dict = {}
        tail.expected(mine, theirs, flush_sensitive, flush=(0, 0), cache=shared)
        assert tail.expected(mine, theirs, flush_sensitive, flush=(1, 0), cache=shared) == alone


def test_served_agrees_with_the_policy_the_ladder_uses():
    """
    `tail.served` answers from ranks what `serving.TrainedPegging` answers from a `PlayState`. The
    action index is the position among the distinct ranks *held* rather than the legal ones, which
    is the detail that makes these two disagree if it is got wrong.
    """
    table = serving.load(MODELS + 'peg_table.npz')
    policy = tail.served(table)
    played = serving.TrainedPegging(table, 1e-9)
    rng = np.random.default_rng(11)

    checked = 0
    for _ in range(400):
        hand = tuple(sorted(int(r) for r in rng.integers(0, len(RANKS), size=HELD)))
        laid = tuple(int(r) for r in rng.integers(0, len(RANKS), size=int(rng.integers(0, 3))))
        count = sum(window.PIPS[r] for r in laid)
        if count > 20 or len(set(window.playable(hand, count))) < 2:
            continue
        state = PlayState(hands={Seat.PONE: _cards(hand), Seat.DEALER: _cards((0,) * 2)},
                          series=_cards(laid), total=count, turn=Seat.PONE,
                          last_player=Seat.DEALER if laid else None)
        legal = [c for c in state.legal_plays(Seat.PONE)]
        engine = played.values(Seat.PONE, state, legal, {})
        ranks, spread = policy(SLOT[Seat.PONE], hand, laid, count, 2, 0, 0)
        best = {rank for rank, share in zip(ranks, spread) if share > 0}
        top = max(engine) if len(engine) else 0.0
        want = {c.rank.order for c, v in zip(legal, engine) if v >= top - 1e-12}
        assert best == want, (hand, laid, best, want)
        checked += 1
    assert checked > 100, f'only {checked} information sets exercised'


def test_the_layout_matches_the_window_it_came_from():
    """Offsets, masks and rows have to agree or a row will be read at the wrong place."""
    layout = tail.plan(2)
    assert len(layout) == len(RANKS) ** 2
    assert layout.offsets[-1] == layout.total
    for index in range(len(layout)):
        mask = layout.mask(index)
        assert mask.shape == layout.values[index].shape()
        assert layout.offsets[index + 1] - layout.offsets[index] == int(mask.sum())


def test_the_layout_drops_only_positions_nothing_can_reach():
    """
    At depth four exactly one position has nothing reachable behind it, and it is genuinely
    impossible rather than merely rare: reaching it needs a double go closing the series after three
    cards, and a seat holding an ace can never be stuck — that would take a count above thirty, and
    thirty-one is not reachable with three cards.
    """
    keys = {route.value.key() for route in window.walk(4)}
    layout = tail.plan(4)
    assert len(keys) - len(layout) == 1
    assert layout.total == 489_940_140
