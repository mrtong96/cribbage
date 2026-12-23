"""
Does the reproduced opponent actually play like `solved+pegging`?

A best response is a claim about a specific opponent, so this checks two things before anything is
optimised against it:

  * **decision for decision** — at every choice `version_4`'s kernel made before the first point,
    the rank it played must carry positive probability here, and where this module is certain it
    must have played that card;
  * **in aggregate** — dealing through `version_4`'s own generator and playing the hand out here
    must reproduce `W(120, 120, dealer)`, measured at **0.617** over 4M games (§8.5).

The second is the one that would catch a belief or bookkeeping error the first cannot see, because
it exercises the whole path rather than one lookup.
"""
import numpy as np
import pytest

from prototype.endgame import baseline, game
from prototype.endgame.test_game import dealt, game_plays
from version_4.src.lattice.empirical import rebuild
from version_4.src.rules.seats import Seat

HANDS = 3_000

#: `W(120, 120, dealer)` from the 40M-game empirical run (§8.5)
MEASURED = 0.617

#: the starter is uniform over the unseen deck, so his heels lands one hand in thirteen
HEELS = 1 / 13


def keeps_of(deal, discard):
    """Each seat's four kept cards, as `(ranks, flush bit)`."""
    out = {}
    for seat, six in ((Seat.PONE, deal.pone), (Seat.DEALER, deal.dealer)):
        thrown = discard(seat, six)
        kept = [card for card in six if card not in thrown]
        out[seat] = (tuple(sorted(c.order for c in kept)),
                     int(len({c.suit for c in kept}) == 1))
    return out


@pytest.fixture(scope='module')
def hands():
    return list(dealt(HANDS, seed=23))


def test_it_plays_the_cards_the_table_played(hands):
    """
    Decision for decision, up to the first point — which is as far as 120-120 ever gets.

    Before that point no go can have happened (a go scores), so play strictly alternates and the
    `opp_left` this module derives is exact rather than assumed.
    """
    checked = certain = 0
    for record, laid in hands:
        deal, discard, _ = rebuild(record, laid)
        keeps = keeps_of(deal, discard)
        played = [int(r) for r in record[game_plays(record, laid)]]

        hands_now = [list(keeps[Seat.PONE][0]), list(keeps[Seat.DEALER][0])]
        flush = (keeps[Seat.PONE][1], keeps[Seat.DEALER][1])
        series, count, seat = (), 0, game.PONE
        for rank in played:
            ranks, weights = baseline.action_weights(
                seat, tuple(sorted(hands_now[seat])), series, count,
                opp_left=baseline.opponent_left(seat, len(series)), flush=flush[seat])
            if not ranks:
                break        # nothing playable: a go, which scores, so 120-120 ends here
            assert rank in ranks, f'{rank} was played but is not legal here'
            assert weights[ranks.index(rank)] > 0, f'{rank} was played but has no weight'
            checked += 1
            certain += int((weights > 0).sum() == 1)
            if game.lay_points(series, rank):
                break                                  # the hand would have ended at 120-120
            hands_now[seat].remove(rank)
            series += (rank,)
            count += game.PIPS[rank]
            seat = 1 - seat
    assert checked > HANDS
    print(f'\n  {checked:,} decisions checked, {certain / checked:.1%} of them a point mass')


def test_it_reproduces_the_measured_win_rate(hands):
    """
    The end-to-end check. Deals come from `version_4`, so the keeps are exactly what
    `solved+pegging` throws to; the play is this module's. The dealer's share must land on the 0.617
    the empirical run measured, and the heels share on one in thirteen.
    """
    rng = np.random.default_rng(5)
    heels = wins = 0
    for record, laid in hands:
        deal, discard, _ = rebuild(record, laid)
        if deal.starter.rank.name == 'JACK':
            heels += 1
            wins += 1                                   # his heels is two, and the dealer is out
            continue
        keeps = keeps_of(deal, discard)
        flush = (keeps[Seat.PONE][1], keeps[Seat.DEALER][1])
        winner = game.winner(keeps[Seat.PONE][0], keeps[Seat.DEALER][0],
                             baseline.choose(rng, flush))
        wins += int(winner == game.DEALER)

    rate = wins / len(hands)
    error = (rate * (1 - rate) / len(hands)) ** 0.5
    print(f'\n  dealer takes {rate:.4f} +/- {error:.4f}   (measured {MEASURED})')
    print(f'  his heels in {heels / len(hands):.4f} of hands   (expected {HEELS:.4f})')
    assert abs(heels / len(hands) - HEELS) < 4 * (HEELS * (1 - HEELS) / len(hands)) ** 0.5
    assert abs(rate - MEASURED) < 4 * error + 0.005
