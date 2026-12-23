"""
The pegging information set (DESIGN.md §9.1).

`key.py` owns the abstraction, and §16.3's rule is that nothing else destructures it. What is worth
pinning here is the *semantics* of the two collection fields, because they differ and the
difference is easy to lose: own cards are a **set** and the pile tail is a **sequence**. Sorting
the tail, or failing to sort the holding, would each merge information sets that are not the same
one — silently, and with no effect except a worse policy.
"""
import random
from inspect import signature

import pytest

from version_4.src.pegging.key import (ABSENT, HELD, PILE_TAIL, WIDTH, InfoKey, flush_bucket,
                                       pack, pack_from_state, space, unpack)
from version_4.src.rules.cards import RANKS, hand
from version_4.src.rules.pegging import opening_state, play
from version_4.src.rules.seats import Seat


def field(**overrides):
    base = dict(seat=Seat.PONE, count=10, own_ranks=(2, 5, 9), pile_tail=(3, 7),
                opp_cards_left=3, opp_said_go=False, flush_bucket=0)
    base.update(overrides)
    return base


# --- the packing ----------------------------------------------------------------------------------

def test_a_key_fits_in_an_int64():
    """The table indexes by this; anything wider would need a different container entirely."""
    assert WIDTH < 63
    assert space() == 1 << WIDTH


def test_every_field_round_trips():
    generator = random.Random(0)
    for _ in range(5000):
        values = field(
            seat=generator.choice(list(Seat)),
            count=generator.randint(0, 31),
            own_ranks=tuple(sorted(generator.sample(range(len(RANKS)),
                                                    generator.randint(0, HELD)))),
            pile_tail=tuple(generator.choices(range(len(RANKS)),
                                              k=generator.randint(0, PILE_TAIL))),
            opp_cards_left=generator.randint(0, HELD),
            opp_said_go=generator.random() < 0.5,
            flush_bucket=generator.randint(0, 1))
        assert unpack(pack(**values)) == InfoKey(**values)


def test_own_cards_are_a_set():
    """
    Two orderings of one holding are one information set. Sorting inside `pack` rather than
    trusting the caller is what makes that true no matter who builds the key.
    """
    assert pack(**field(own_ranks=(9, 2, 5))) == pack(**field(own_ranks=(2, 5, 9)))


def test_the_pile_tail_is_a_sequence():
    """
    Pairs read the immediate tail and runs read the last `k` order-insensitively, so a multiset
    cannot serve both (§9.1). Order has to survive.
    """
    assert pack(**field(pile_tail=(3, 7))) != pack(**field(pile_tail=(7, 3)))


def test_the_tail_keeps_only_the_most_recent_cards():
    long_tail = (1, 2, 3, 4, 5, 6)
    assert unpack(pack(**field(pile_tail=long_tail))).pile_tail == long_tail[-PILE_TAIL:]


def test_absent_is_outside_the_rank_range():
    assert ABSENT > max(rank.order for rank in RANKS)


@pytest.mark.parametrize('name,first,second', [
    ('seat', {'seat': Seat.PONE}, {'seat': Seat.DEALER}),
    ('count', {'count': 10}, {'count': 11}),
    ('own_ranks', {'own_ranks': (2, 5)}, {'own_ranks': (2, 6)}),
    ('opp_cards_left', {'opp_cards_left': 2}, {'opp_cards_left': 3}),
    ('opp_said_go', {'opp_said_go': False}, {'opp_said_go': True}),
    ('flush_bucket', {'flush_bucket': 0}, {'flush_bucket': 1}),
])
def test_each_field_changes_the_key(name, first, second):
    """A field that never moves the key is a field the learner cannot use."""
    assert pack(**field(**first)) != pack(**field(**second)), name


def test_no_field_bleeds_into_another():
    """
    The layout packs seven fields into one integer; an off-by-one offset would let a large count
    overwrite a rank and produce keys that are wrong rather than merely coarse.
    """
    full = field(count=31, own_ranks=(12, 12, 12, 12), pile_tail=(12,) * PILE_TAIL,
                 opp_cards_left=HELD, opp_said_go=True, flush_bucket=1, seat=Seat.DEALER)
    assert unpack(pack(**full)) == InfoKey(**full)


# --- from a live state ------------------------------------------------------------------------------

def test_a_key_can_be_taken_from_a_play_state():
    """
    Serving comes through here (§9.1). The alternative — each caller rebuilding the seven fields —
    is how v3 ended up with three copies and a bot keyed differently from its own trainer.
    """
    state = opening_state(hand('AH 2D 3S 8C'), hand('9H TD QS 7C'))
    key = unpack(pack_from_state(state, Seat.PONE))
    assert key.seat is Seat.PONE
    assert key.count == 0
    assert key.own_ranks == (0, 1, 2, 7)
    assert key.pile_tail == ()
    assert key.opp_cards_left == 4
    assert not key.opp_said_go


def test_the_key_follows_the_play():
    state = opening_state(hand('AH 2D 3S 8C'), hand('9H TD QS 7C'))
    state, _ = play(state, hand('8C')[0])
    key = unpack(pack_from_state(state, Seat.DEALER))
    assert key.count == 8
    assert key.pile_tail == (7,)
    assert key.own_ranks == (6, 8, 9, 11)
    assert key.opp_cards_left == 3


# --- the flush signal ---------------------------------------------------------------------------------

def test_the_flush_bucket_reads_suits():
    assert flush_bucket(hand('2H 5H 9H KH')) == 1
    assert flush_bucket(hand('2H 5H 9H KS')) == 0


def test_the_flush_bucket_is_the_holders_own():
    """
    §9.1: reading the opponent's real flush would be clairvoyant — it would train beautifully and
    make `δ_peg` meaningless, because the best responder it is scored against cannot see it either.

    The signature enforces it: the function takes one holding and has no way to see another.
    """
    assert list(signature(flush_bucket).parameters) == ['cards']
