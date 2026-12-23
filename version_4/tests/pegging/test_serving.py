"""
Serving the trained table (DESIGN.md §9.1, §11.1).

Everything here is about the trainer and the bot agreeing on the abstraction. Every failure in this
module is silent: the bot still plays a legal card, the ladder still produces ratings, and the only
symptom is that the model is worse than it should be. So the tests construct a table by hand, put
known values at known keys, and check that serving reads back exactly those.

Two traps, both §9.1's:

* **the flush bit belongs to the keep, not to what is still in hand.** It is fixed when the discard
  is made. Recomputing it mid-play agrees on the first lay and drifts after, because a subset of a
  mixed keep can be single-suited;
* **the action axis is the distinct ranks held, ascending** — not card positions. A holding with a
  pair has fewer actions than cards.
"""
import numpy as np
import pytest

from version_4.src.pegging import kernel
from version_4.src.pegging.key import flush_bucket, pack_from_state
from version_4.src.ladder.bots import simple_policy
from version_4.src.pegging.serving import TrainedPegging
from version_4.src.pegging.train import Table
from version_4.src.policy.policy import bot
from version_4.src.policy.serving import Softmax
from version_4.src.rules.cards import hand
from version_4.src.rules.pegging import PlayState, opening_state
from version_4.src.rules.seats import Seat

PONE = hand('5H 5S 9C KD')
DEALER = hand('2H 7D TS QC')


def state_with(pone=PONE, dealer=DEALER, series=(), total=0, turn=Seat.PONE, last=None):
    return PlayState(hands={Seat.PONE: pone, Seat.DEALER: dealer},
                     series=series, total=total, turn=turn, last_player=last)


def table_with(state, seat, flush, values):
    """A table holding exactly one row, at the key this state produces."""
    built = Table.empty(1 << 12)
    packed = pack_from_state(state, seat, flush)
    slot = int(kernel.probe(built.keys, np.int64(packed), True))
    built.values[slot] = np.array(values, dtype=np.float32)
    built.counts[slot] = np.ones(4, dtype=np.int32)
    return built


# --- the action axis ----------------------------------------------------------------------------

def test_values_land_on_the_distinct_ranks_ascending():
    """
    `5H 5S 9C KD` has four cards and **three** actions. A serving path that indexed by card
    position would read the king's value for the nine.
    """
    state = state_with()
    built = table_with(state, Seat.PONE, 0, [10.0, 20.0, 30.0, 0.0])
    served = TrainedPegging(built, 1.0)

    legal = list(state.legal_plays(Seat.PONE))
    values = dict(zip(legal, served.values(Seat.PONE, state, legal, {})))
    assert values[hand('5H')[0]] == pytest.approx(10.0)      # rank 4 is the lowest distinct
    assert values[hand('5S')[0]] == pytest.approx(10.0)      # the pair shares one action
    assert values[hand('9C')[0]] == pytest.approx(20.0)
    assert values[hand('KD')[0]] == pytest.approx(30.0)


def test_one_action_per_distinct_rank_not_per_card():
    state = state_with()
    legal = list(state.legal_plays(Seat.PONE))
    assert len(legal) == 4
    assert len({card.rank.order for card in legal}) == 3


# --- the flush bit ------------------------------------------------------------------------------

def test_the_flush_bit_comes_from_the_remembered_keep():
    """
    The key the trainer wrote used the keep's flush. Serving must ask the same question.
    """
    suited = hand('2H 5H 9H KH')
    state = state_with(pone=suited)
    built = table_with(state, Seat.PONE, 1, [7.0, 0.0, 0.0, 0.0])
    served = TrainedPegging(built, 1.0)

    legal = list(state.legal_plays(Seat.PONE))
    with_memory = served.values(Seat.PONE, state, legal, {'keep': suited})
    assert with_memory[0] == pytest.approx(7.0)

    # without the memory the bit reads zero, which is a different key entirely
    assert served.values(Seat.PONE, state, legal, {})[0] == 0.0


def test_a_mixed_keep_stays_unsuited_even_when_the_remainder_is_not():
    """
    The drift the memory exists to prevent: two hearts left from a four-suit keep are not a flush,
    and a bit recomputed from the remaining cards would say they are.
    """
    keep = hand('2H 5H 9C KD')
    assert flush_bucket(keep) == 0
    assert flush_bucket(hand('2H 5H')) == 1              # the remainder alone looks suited

    state = state_with(pone=hand('2H 5H'), total=8, series=hand('8S'))
    built = table_with(state, Seat.PONE, 0, [3.0, 4.0, 0.0, 0.0])
    served = TrainedPegging(built, 1.0)
    legal = list(state.legal_plays(Seat.PONE))
    assert served.values(Seat.PONE, state, legal, {'keep': keep})[0] == pytest.approx(3.0)


def test_a_bot_remembers_its_keep_across_the_discard():
    """
    The channel itself (§7.2's `Memory`). Raters are shared between bots, so this has to live on
    the `Bot` — one per player — rather than on the policy.
    """
    playing = bot(simple_policy(), 0)
    six = hand('5H 5S 9H KH 2D 7C')
    throw = playing.discard(Seat.PONE, six)
    assert set(playing.memory['keep']) == set(six) - set(throw)
    assert len(playing.memory['keep']) == 4


def test_the_memory_clears_between_hands():
    """A keep carried into the next hand would key every decision on the wrong flush."""
    playing = bot(simple_policy(), 0)
    playing.discard(Seat.PONE, hand('2H 5H 9H KH 3H 7H'))
    first = playing.memory['keep']
    playing.discard(Seat.PONE, hand('2S 5D 9C KH 3H 7C'))
    assert playing.memory['keep'] != first


# --- coverage -----------------------------------------------------------------------------------

def test_an_unvisited_key_serves_flat():
    """
    §2.3's 44%. A key the trainer never reached must read as unknown — zeros, so the serving rule
    spreads evenly — rather than as a learned preference for whatever happens to be in slot zero.
    """
    state = state_with()
    served = TrainedPegging(Table.empty(1 << 10), 1.0)
    legal = list(state.legal_plays(Seat.PONE))
    assert np.array_equal(served.values(Seat.PONE, state, legal, {}), np.zeros(len(legal)))


def test_coverage_reports_whether_the_key_is_present():
    state = state_with()
    built = table_with(state, Seat.PONE, 0, [1.0, 2.0, 3.0, 0.0])
    assert TrainedPegging(built, 1.0).coverage(Seat.PONE, state, {})
    assert not TrainedPegging(Table.empty(1 << 10), 1.0).coverage(Seat.PONE, state, {})


# --- temperature --------------------------------------------------------------------------------

def test_temperature_reaches_the_move():
    """
    §11.1: v3 found the serving temperature to be the binding abstraction, so it has to actually
    change what gets played — a table stored beside an argmax would look identical here.
    """
    state = opening_state(PONE, DEALER)
    built = table_with(state, Seat.PONE, 0, [10.0, 9.9, 9.8, 0.0])
    legal = list(state.legal_plays(Seat.PONE))

    def peak(temperature):
        served = TrainedPegging(built, temperature)
        return Softmax(temperature).distribution(
            served.values(Seat.PONE, state, legal, {})).max()

    assert peak(1e-9) == pytest.approx(0.5)       # the pair ties on the top value
    assert peak(10.0) < peak(0.05)                # hotter is flatter
