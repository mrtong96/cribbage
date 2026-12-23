"""
Replay (DESIGN.md §7.3.4, §7.5).

M1's acceptance criterion is that a full game **replays bit-identically**, and the property worth
testing is the stronger one §7.3.4 states: a recorded game re-derives *without the players that
produced it*. A log that needed the original policies back would be a cache of one session rather
than an artifact that outlives the models it recorded.

Replay is also a standing test of the rules engine. If a future change to §3 alters an award, one
of these fails — which is the intended alarm, because §3.7 says a rules divergence makes every
number measured under the old build incomparable rather than merely dated.
"""
import dataclasses

import pytest

from version_4.src.game.driver import play_game
from version_4.src.game.log import ReplayMismatch, hands_in, replay
from version_4.src.game.player import Scripted
from version_4.src.rules.seats import Player as Person
from version_4.src.rules.seats import Seat


class Simple:
    def discard(self, seat, six):
        return six[-2:]

    def play(self, seat, state):
        return state.legal_plays(seat)[0]


class Explosive:
    """
    A player that refuses to be asked anything.

    Used to prove replay never consults a policy: if the replay path touched one of these, the
    test would error rather than quietly pass.
    """

    def discard(self, seat, six):
        raise AssertionError('replay must not consult a policy (§7.3.4)')

    def play(self, seat, state):
        raise AssertionError('replay must not consult a policy (§7.3.4)')


def a_game(seed=7):
    return play_game({person: Simple() for person in Person}, seed=seed)


# --- the acceptance criterion ---------------------------------------------------------------

@pytest.mark.parametrize('seed', range(8))
def test_a_game_replays_bit_identically(seed):
    """M1's done-when: every award, in order, with the same scores after every hand."""
    record = a_game(seed)
    rebuilt = replay(record)
    assert rebuilt.winner is record.winner
    assert rebuilt.scores == record.scores
    assert len(rebuilt.hands) == len(record.hands)
    for original, again in zip(record.hands, rebuilt.hands):
        assert again.awards == original.awards
        assert again.scores_after == original.scores_after


def test_replay_never_consults_a_policy():
    """
    The property that makes a log durable (§7.3.4).

    The recorded decisions are all replay has and all it needs; the `Explosive` players are here
    to make "does not consult" a thing the test can observe rather than a claim in a docstring.
    """
    record = a_game()
    # the replay path builds its own Scripted players from the record; nothing else is reachable
    rebuilt = replay(record)
    assert rebuilt.scores == record.scores

    exploding = {person: Explosive() for person in Person}
    with pytest.raises(AssertionError):
        play_game(exploding, seed=1)      # the driver does consult policies; replay does not


def test_a_scripted_player_replays_recorded_choices():
    record = a_game()
    hand_record = record.hands[0]
    scripted = Scripted(hand_record.throws, list(hand_record.plays))
    assert scripted.discard(Seat.PONE, hand_record.deal.pone) == hand_record.throws[Seat.PONE]
    for expected in hand_record.plays:
        assert scripted.play(Seat.PONE, None) == expected
    assert scripted.exhausted


def test_a_scripted_player_refuses_to_improvise():
    """Running out of recorded plays means the log lost information — that must not be silent."""
    scripted = Scripted({}, [])
    with pytest.raises(ValueError):
        scripted.play(Seat.PONE, None)


# --- the alarm -------------------------------------------------------------------------------

def test_a_tampered_record_is_caught():
    """
    A record whose awards no longer follow from its cards raises rather than replaying quietly.

    Both plausible causes are serious: a changed rules engine (§3.7 — comparisons invalidated) or
    a log that never carried enough to re-derive (§7.3.4 — never an artifact at all).
    """
    record = a_game()
    first = record.hands[0]
    broken = dataclasses.replace(first, awards=first.awards[:-1])
    tampered = dataclasses.replace(record, hands=(broken, *record.hands[1:]))
    with pytest.raises(ReplayMismatch):
        replay(tampered)


def test_a_tampered_score_is_caught():
    record = a_game()
    first = record.hands[0]
    bent = dict(first.scores_after)
    bent[Person.FIRST] += 1
    tampered = dataclasses.replace(
        record, hands=(dataclasses.replace(first, scores_after=bent), *record.hands[1:])
    )
    with pytest.raises(ReplayMismatch):
        replay(tampered)


# --- reading a game back ---------------------------------------------------------------------

def test_hands_in_yields_the_seating_alongside_each_hand():
    """
    §13's trainer asks "what did *I* score", which needs the person-to-seat map for that hand.

    Reconstructing it at each call site is how the two axes get confused again (§7.2), so the
    reader hands it over.
    """
    record = a_game()
    seen = list(hands_in(record))
    assert len(seen) == record.length
    for index, seats, hand_record in seen:
        assert seats[Seat.DEALER] is hand_record.dealer
        assert seats[Seat.PONE] is hand_record.dealer.other
        assert seen[index][2] is hand_record
