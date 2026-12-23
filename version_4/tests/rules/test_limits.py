"""
The exhaustive **pegging** ceilings (DESIGN.md §8.2), checked against brute force through the real
engine. The show and crib ceilings are `test_showlimits.py`'s; §16.3's rule is one test file per
module, so that "is this module covered?" is answerable by looking rather than by searching.

§8.2's bound is `s + max_hand < 121`, so how tight `max_hand` is decides whether it settles
anything. That makes these searches load-bearing, and a search is the kind of thing that goes
wrong quietly — so the checks here do not compare one search against another of its own kind. They
replay every possibility through **`pegging.py` and `scoring.py` themselves** and take the
maximum.

That has been worth it. Brute force has caught three real bugs in this module:

  * a search seeded only on the player who leads, reporting the pone's maximum as everyone's;
  * a terminal that returned before awarding the **last card**, understating every line by one;
  * an opponent whose cards were assigned so lazily they could always find one that fitted, which
    deleted the **go** — and with it the reset and fresh count that four kings depend on to score
    at all. That one moved the pone's `K K K K` ceiling from 3 to 5.

The sample spans the ways a holding can score rather than being large: `K K K K` scores almost
nothing, `A A 2 2` is the pegging maximum, `5 5 5 J` is the 29-hand, and `A 3 5 7` appears both
suited and unsuited so the flush term is exercised on its own.
"""
import pytest

from version_4.src.rules.cards import RANKS, SUITS, Card, card, hand
from version_4.src.rules.limits import all_keeps, compute_keep_limit, keep_limit, max_peg
from version_4.src.rules.pegging import opening_state, play
from version_4.src.rules.seats import Seat

#: four kings score almost nothing; A A 2 2 is the pegging maximum; 5 5 5 J is the 29-hand;
#: A 3 5 7 is low, spread out, and can be suited
POOR = (12, 12, 12, 12)
PEG_BEST = (0, 0, 1, 1)
SHOW_BEST = (4, 4, 4, 10)
SPREAD = (0, 2, 4, 6)


def cards_for(ranks, offset=0):
    """Concrete cards for a rank multiset, suits rotated so repeated ranks stay distinct."""
    return tuple(Card(RANKS[rank], SUITS[(index + offset) % len(SUITS)])
                 for index, rank in enumerate(ranks))


def peg_brute_one(pone, dealer, seat):
    """The most `seat` can peg against one fixed opposing hand, by exhaustive play."""
    best = 0

    def walk(state, taken):
        nonlocal best
        if state.is_done:
            best = max(best, taken)
            return
        for choice in state.legal_plays(state.turn):
            following, awards = play(state, choice)
            walk(following, taken + sum(a.points for a in awards if a.seat is seat))

    walk(opening_state(pone, dealer), 0)
    return best


def peg_brute(keep, seat):
    """
    The most this keep can peg, over every opposing holding and every line of play.

    Every card is laid through `pegging.play`, so the go, the reset and the last card come from
    the rules rather than from a restatement of them.
    """
    mine, best = cards_for(keep), 0
    for other in all_keeps():
        counts = {}
        for rank in (*keep, *other):
            counts[rank] = counts.get(rank, 0) + 1
        if max(counts.values()) > len(SUITS):
            continue
        theirs = cards_for(other, offset=2)
        if set(mine) & set(theirs):
            continue
        pone, dealer = (mine, theirs) if seat is Seat.PONE else (theirs, mine)
        best = max(best, peg_brute_one(pone, dealer, seat))
    return best


# --- witnesses, fast ---------------------------------------------------------------------------

def test_the_dealer_can_peg_twenty_nine():
    """
    Both hands `A A 2 2`, aces first. Eight cards, twelve pips, one series, no reset.

    The dealer lays second and therefore *closes* every pattern: pair, quad, pair, quad, and the
    last card. 2 + 12 + 2 + 12 + 1 = 29 — five more than the pone takes from the same eight cards,
    which is why the seats are searched apart.
    """
    state = opening_state(hand('AC AD 2C 2D'), hand('AH AS 2H 2S'))
    totals = {seat: 0 for seat in Seat}
    for token in ('AC', 'AH', 'AD', 'AS', '2C', '2H', '2D', '2S'):
        state, awards = play(state, card(token))
        for award in awards:
            totals[award.seat] += award.points
    assert totals[Seat.DEALER] == 29
    assert max_peg()[Seat.DEALER] >= 29


def test_four_kings_need_a_go_to_score_at_all():
    """
    The line the lazy-opponent bug deleted, replayed through the engine.

    Kings are all worth ten, so after two of them nothing else fits: the pone takes the go at 30,
    the count resets, and only then can a king make fifteen and thirty-one.
    """
    state = opening_state(hand('KC KD KH KS'), hand('TD 5S 6C 2H'))
    taken = 0
    for token in ('KC', 'TD', 'KD', '5S', 'KH', '6C', 'KS', '2H'):
        state, awards = play(state, card(token))
        taken += sum(a.points for a in awards if a.seat is Seat.PONE)
    assert taken == 5
    assert keep_limit(POOR, Seat.PONE) >= 5


# --- brute force, slow -------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize('keep', [POOR, PEG_BEST, SHOW_BEST, SPREAD])
@pytest.mark.parametrize('seat', list(Seat))
def test_pegging_limits_match_brute_force(keep, seat):
    """Every opposing holding, every line of play, scored by `pegging.py` itself."""
    assert compute_keep_limit(keep, seat) == peg_brute(keep, seat)


@pytest.mark.slow
def test_the_cached_table_matches_the_search():
    """The stored table is the search's output, not a hand-edited copy of it."""
    for keep in (POOR, PEG_BEST, SHOW_BEST, SPREAD):
        for seat in Seat:
            assert keep_limit(keep, seat) == compute_keep_limit(keep, seat)


# --- provenance ---------------------------------------------------------------------------------

def test_the_maxima_are_per_seat_and_the_dealer_is_higher():
    """The pone leads, so the dealer closes patterns rather than opening them (§3.2)."""
    limits = max_peg()
    assert set(limits) == set(Seat)
    assert limits[Seat.DEALER] > limits[Seat.PONE]
