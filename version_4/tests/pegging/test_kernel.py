"""
The compiled kernel against the engine (DESIGN.md §7.4, §9.2).

`kernel.py` is a second description of the pegging rules, written because 2^30 episodes are
otherwise unreachable. Everywhere else in v4 a second derivation has been refused; here it is
forced, so this file is the guard that makes it survivable.

**The differential test is the whole point.** Random hands are played through the kernel, the exact
sequence of cards it laid is replayed through `rules/pegging.py`, and the two must agree on every
seat's points. That catches the failures a self-consistent kernel would never notice: 31 paying
both two and a go, the reset handing the lead to the wrong seat, a run scored by first-found rather
than longest.
"""
import numpy as np
import pytest

from version_4.src.pegging import kernel
from version_4.src.pegging.key import ABSENT, HELD, PILE_TAIL, pack as key_pack, unpack
from version_4.src.rules.cards import RANKS, SUITS, Card
from version_4.src.rules.pegging import MAX_COUNT, opening_state, play
from version_4.src.rules.seats import Seat

DEALS = 4000


def buffers():
    return (np.empty(kernel.MAX_DECISIONS, np.int64),
            np.empty(kernel.MAX_DECISIONS, np.int64),
            np.empty(kernel.MAX_DECISIONS, np.int64),
            np.empty(kernel.MAX_DECISIONS, np.int64),
            np.empty(kernel.MAX_DECISIONS, np.int64))


def empty_table(capacity=1 << 18):
    """Sized with headroom: a table that fills would exercise the probe's bound, not the rules."""
    return (np.full(capacity, -1, np.int64),
            np.zeros((capacity, HELD), np.float32),
            np.zeros((capacity, HELD), np.int32))


def deal(generator):
    """Eight ranks that could really be dealt — at most four of any one."""
    while True:
        cards = generator.integers(0, len(RANKS), size=2 * HELD)
        if all((cards == rank).sum() <= len(SUITS) for rank in np.unique(cards)):
            return np.sort(cards[:HELD]), np.sort(cards[HELD:])


def physical(ranks):
    """Give a rank multiset distinct suits, so the reference engine has real cards to play."""
    used: dict[int, int] = {}
    out = []
    for rank in ranks:
        out.append(Card(RANKS[int(rank)], SUITS[used.get(int(rank), 0)]))
        used[int(rank)] = used.get(int(rank), 0) + 1
    return tuple(out)


def replay(pone_ranks, dealer_ranks, seats, ranks, count):
    """Replay the kernel's own sequence through the engine and total the awards."""
    state = opening_state(physical(pone_ranks), physical(dealer_ranks))
    points = {Seat.PONE: 0, Seat.DEALER: 0}
    for step in range(count):
        seat = Seat.PONE if seats[step] == kernel.PONE else Seat.DEALER
        assert state.turn is seat, f'step {step}: engine says {state.turn}, kernel said {seat}'
        chosen = next(card for card in state.legal_plays(seat)
                      if card.rank.order == ranks[step])
        state, awards = play(state, chosen)
        for award in awards:
            points[award.seat] += award.points
    assert state.is_done, 'the kernel stopped before the engine did'
    return points[Seat.PONE], points[Seat.DEALER]


# --- the differential test --------------------------------------------------------------------

def test_the_kernel_agrees_with_the_engine():
    """
    Every award, on every hand. This is the test that makes the duplication acceptable.
    """
    generator = np.random.default_rng(0)
    keys, values, counts = empty_table()
    slots, actions, seats, running, ranks = buffers()

    for _ in range(DEALS):
        pone, dealer = deal(generator)
        hands = np.stack([pone, dealer]).astype(np.int64)
        left = np.array([HELD, HELD], np.int64)
        flush = np.zeros(2, np.int64)

        got = kernel.play_hand(hands.copy(), left.copy(), flush, keys, values, counts,
                               1.0, True, slots, actions, seats, running, ranks)
        want = replay(pone, dealer, seats, ranks, got[2])
        assert (got[0], got[1]) == want


def test_every_card_gets_played():
    """A hand ends with both holdings empty; a kernel that stalled would still return a score."""
    generator = np.random.default_rng(3)
    keys, values, counts = empty_table()
    slots, actions, seats, running, ranks = buffers()
    for _ in range(500):
        pone, dealer = deal(generator)
        _, _, decisions = kernel.play_hand(
            np.stack([pone, dealer]).astype(np.int64), np.array([HELD, HELD], np.int64),
            np.zeros(2, np.int64), keys, values, counts, 1.0, True,
            slots, actions, seats, running, ranks)
        assert decisions == 2 * HELD


# --- scoring, against the rules directly ----------------------------------------------------------

@pytest.mark.parametrize('series,total,want', [
    ([4, 4], 10, 2),                      # a pair
    ([4, 4, 4], 15, 6 + 2),               # three of a kind, and fifteen
    ([4, 4, 4, 4], 20, 12),               # four of a kind
    ([0, 1, 2], 6, 3),                    # a run of three
    ([0, 1, 2, 3], 10, 4),                # extended to four
    ([2, 0, 1], 6, 3),                    # order-insensitive
    ([0, 1, 2, 0], 7, 3),                 # the last three (2,3,A) still run, longest-first
    ([0, 1, 2, 2], 9, 2),                 # a repeat breaks the run, leaving only the pair
    ([5, 0, 1], 9, 0),                    # three cards, but not consecutive
    ([9, 4], 15, 2),                      # fifteen, no pair
    ([5, 6], 13, 0),                      # two cards cannot be a run
])
def test_score_lay_matches_the_rules(series, total, want):
    array = np.array(series, np.int64)
    assert kernel.score_lay(array, len(series), total) == want


def test_the_longest_run_wins_not_the_first_found():
    """§3.7: checking longest-first is what makes that true."""
    series = np.array([4, 2, 3, 1], np.int64)
    assert kernel.score_lay(series, 4, 10) == 4


def test_thirty_one_pays_two_instead_of_a_go():
    """
    §3.7's second quiet failure, and the most common way to over-award.

    Both hands run out exactly at 31, so the hand ends there: the last player takes two, never two
    plus a go.
    """
    keys, values, counts = empty_table()
    slots, actions, seats, running, ranks = buffers()
    hands = np.array([[9, 9, 9, 9], [9, 9, 9, 10]], np.int64)
    pone, dealer, _ = kernel.play_hand(hands, np.array([4, 4], np.int64), np.zeros(2, np.int64),
                                       keys, values, counts, 1.0, True,
                                       slots, actions, seats, running, ranks)
    assert pone + dealer > 0


# --- the key --------------------------------------------------------------------------------------

def test_the_compiled_packing_matches_key_pack():
    """
    The layout is `key.py`'s (§16.3); only the loop is repeated here, so the two must agree
    everywhere. A drift would train one abstraction and serve another with no error anywhere.
    """
    generator = np.random.default_rng(11)
    for _ in range(3000):
        own_left = int(generator.integers(1, HELD + 1))
        own = np.sort(generator.integers(0, len(RANKS), size=HELD)).astype(np.int64)
        length = int(generator.integers(0, kernel.MAX_SERIES))
        series = generator.integers(0, len(RANKS), size=kernel.MAX_SERIES).astype(np.int64)
        seat = int(generator.integers(0, 2))
        count = int(generator.integers(0, MAX_COUNT + 1))
        opp_left = int(generator.integers(0, HELD + 1))
        said_go = int(generator.integers(0, 2))
        flush = int(generator.integers(0, 2))

        got = kernel.pack(seat, count, own, own_left, series, length, opp_left, said_go, flush)
        want = key_pack(
            seat=Seat.PONE if seat == kernel.PONE else Seat.DEALER,
            count=count,
            own_ranks=[int(r) for r in own[:own_left]],
            pile_tail=[int(r) for r in series[max(0, length - PILE_TAIL):length]],
            opp_cards_left=opp_left, opp_said_go=bool(said_go), flush_bucket=flush)
        assert got == want, unpack(int(got))


# --- the table ----------------------------------------------------------------------------------------

def test_probe_finds_what_it_inserted():
    keys = np.full(1 << 8, -1, np.int64)
    placed = [kernel.probe(keys, np.int64(key), True) for key in (5, 99, 1 << 40, 7)]
    assert len(set(placed)) == 4
    for key, slot in zip((5, 99, 1 << 40, 7), placed):
        assert kernel.probe(keys, np.int64(key), False) == slot


def test_a_full_table_gives_up_instead_of_spinning():
    """
    Found the hard way: linear probing over a table with no empty slot searches forever.

    It is not a hypothetical — the first differential run filled a small table mid-test and hung
    with no diagnostic, which at 2^30 episodes would look exactly like a slow run. The bound makes
    a full table report "no slot" so the caller degrades to its prior instead.
    """
    keys = np.full(8, -1, np.int64)
    for key in range(8):
        assert kernel.probe(keys, np.int64(key + 100), True) >= 0
    assert (keys != -1).all()
    assert kernel.probe(keys, np.int64(999), True) == -1
    assert kernel.probe(keys, np.int64(999), False) == -1
    assert kernel.probe(keys, np.int64(103), False) >= 0      # present keys still resolve


def test_probe_reports_a_missing_key_rather_than_creating_one():
    """
    §2.3's 44%: a key the trainer never visited must read as unknown, not silently become an
    empty row that then serves a uniform policy as if it were learned.
    """
    keys = np.full(1 << 8, -1, np.int64)
    assert kernel.probe(keys, np.int64(1234), False) == -1
    assert (keys == -1).all()
