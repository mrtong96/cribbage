"""
The player protocol (DESIGN.md §11.1, §7.3.4).

Two decisions, no state, no identity — that smallness is what lets one protocol carry a heuristic,
a solved policy and a replay of somebody else's recorded choices. The tests worth having are about
what the protocol *refuses* to offer and what `Scripted` refuses to improvise.

**There is no argmax accessor, deliberately.** §11.1 makes serving part of the policy so that v3's
argmax/serving disagreement — a swept serving temperature that was inert on every row while
exploitability scored the mixed policy — is unrepresentable rather than merely discouraged. A
protocol offering a deterministic shortcut would put it straight back.
"""
import pytest

from version_4.src.game.player import Player, Scripted
from version_4.src.ladder.bots import simple_policy
from version_4.src.policy.policy import bot
from version_4.src.rules.cards import hand
from version_4.src.rules.pegging import opening_state
from version_4.src.rules.seats import Seat

PONE = hand('AH 2D 3S 8C')
DEALER = hand('9H TD QS 7C')
SIX = hand('5H 5S JD 4C 9H KS')


# --- the surface ---------------------------------------------------------------------------------

def test_the_protocol_asks_for_exactly_two_decisions():
    """Cribbage asks a player what to throw and what to lay, and nothing else (§3.1, §3.2)."""
    public = {name for name in vars(Player) if not name.startswith('_')}
    assert public == {'discard', 'play'}


def test_there_is_no_deterministic_shortcut():
    """
    §11.1: no `best()` and no argmax accessor. Everything reaches a move through a serving rule,
    which is what makes the v3 bug unrepresentable rather than discouraged.
    """
    assert not any(name in vars(Player) for name in ('best', 'argmax', 'choose_best'))


def test_a_real_bot_satisfies_it():
    assert isinstance(bot(simple_policy(), 0), Player)


def test_both_decisions_take_a_seat_rather_than_a_person():
    """
    Strategy depends on whether you deal this hand, not on who you are (§7.2). The driver owns the
    person-to-seat mapping and never leaks it here.
    """
    from inspect import signature

    for name in ('discard', 'play'):
        assert 'seat' in signature(getattr(Player, name)).parameters


# --- the scripted replay (section 7.3.4) --------------------------------------------------------------

def test_it_replays_recorded_decisions():
    """
    A log has to be re-derivable **without the policies that produced it**, which is what makes it
    a durable artifact rather than a cache of one session.
    """
    state = opening_state(PONE, DEALER)
    player = Scripted({Seat.PONE: hand('5H 5S')}, list(PONE))
    assert player.discard(Seat.PONE, SIX) == hand('5H 5S')
    assert player.play(Seat.PONE, state) == PONE[0]


def test_it_ignores_the_cards_it_is_shown():
    """A replay reproduces what happened, not what it would now prefer."""
    player = Scripted({Seat.DEALER: hand('9H KS')}, [])
    assert player.discard(Seat.DEALER, SIX) == hand('9H KS')
    assert player.discard(Seat.DEALER, hand('AH 2D 3S 4C 5H 6S')) == hand('9H KS')


def test_running_out_of_plays_raises_rather_than_improvising():
    """
    If a scripted run falls off the end of its list, the recording and the rules have disagreed —
    which is a fact worth an exception rather than a plausible substitute card.
    """
    player = Scripted({}, [])
    with pytest.raises(ValueError, match='ran out'):
        player.play(Seat.PONE, opening_state(PONE, DEALER))


def test_it_reports_when_it_is_spent():
    player = Scripted({}, [PONE[0]])
    assert not player.exhausted
    player.play(Seat.PONE, opening_state(PONE, DEALER))
    assert player.exhausted


def test_it_satisfies_the_protocol_it_replays():
    assert isinstance(Scripted({}, []), Player)
