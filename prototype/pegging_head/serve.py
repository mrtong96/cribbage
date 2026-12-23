"""
The solved 4-ply head, served as a `Policy` the ladder can rate.

`head4` solves plies 1-4 over information sets keyed on
`(turn, hand, series, count, last, said_go, laid)`. A ladder policy is handed a `PlayState`, and
two of those fields are not in it:

* **`said_go` is inferred, not tracked.** If it is my turn and `state.last_player` is *me*, the
  opponent has been asked since my last card and could not answer. That is exactly what `said_go`
  means, and it needs no memory at all.
* **`laid` has to be remembered.** `state.series` holds only the cards since the last reset, so a
  thirty-one or a double go erases the record. My own lays are recoverable at any time from
  `memory['keep']` minus my current hand; the opponent's are not, so they are accumulated across
  calls as they are seen.

**The accumulation can miss cards, and says so rather than guessing.** While I am sitting on a go
the opponent lays without this policy being consulted, and if the series then resets before my next
turn those cards were never observed. The reconstruction is therefore *checked*: the opponent has
laid `4 - len(their hand)` cards, a count that is public, and if the reconstruction does not produce
exactly that many the information set is not trusted and the served table answers instead. Every
such fallback is counted, because a ladder result is only a test of the solved head to the extent
the solved head was actually consulted.

**Reading the opponent's cards would be clairvoyance.** `PlayState.hands` carries both seats, so
nothing but discipline stops a policy from looking. Only `len()` of the other seat's hand is read
here -- a public count -- and `test_serve.py` enforces it with a hand that raises if its contents
are touched.
"""
from __future__ import annotations

import numpy as np

from prototype.pegging_head import head4
from version_4.src.rules.seats import Seat

#: `head4` numbers the seats itself; this is the only place the two conventions meet
SLOT = {Seat.PONE: head4.PONE, Seat.DEALER: head4.DEALER}
KEPT = 4


class SolvedHead:
    """
    A `head4` average strategy, asked for by physical cards.

    Counts what it could not answer. `fallbacks / decisions` is the share of the ladder's pegging
    decisions that never reached the solved policy, and a run with a large share is measuring the
    served table more than it is measuring this.
    """

    def __init__(self, solved: head4.Solved, table_rate):
        self.solved = solved
        self.table_rate = table_rate
        self.decisions = 0
        self.fallbacks = 0
        self.unseen = 0

    def _laid(self, seat: Seat, state, memory) -> tuple | None:
        """`(pone laid, dealer laid)` as rank tuples, or None if the record is incomplete."""
        keep = memory.get('keep')
        if keep is None:
            return None
        mine = list(state.hands[seat])
        gone = list(keep)
        for card in mine:
            if card in gone:
                gone.remove(card)

        seen = memory.setdefault('seen', set())
        seen.update(state.series)
        theirs = [card for card in seen if card not in keep]
        # the opponent's card *count* is public and is the check on the reconstruction; its
        # identities are what had to be accumulated
        if len(theirs) != KEPT - len(state.hands[_other(seat)]):
            return None

        ranks = lambda cards: tuple(sorted(card.rank.order for card in cards))
        out = [None, None]
        out[SLOT[seat]] = ranks(gone)
        out[SLOT[_other(seat)]] = ranks(theirs)
        return (out[0], out[1])

    def rate(self, seat: Seat, state, legal, memory) -> np.ndarray:
        self.decisions += 1
        values = self._solved(seat, state, legal, memory)
        if values is None:
            self.fallbacks += 1
            return self.table_rate(seat, state, legal, memory)
        return values

    def _solved(self, seat, state, legal, memory):
        laid = self._laid(seat, state, memory)
        if laid is None:
            return None
        if len(laid[0]) + len(laid[1]) >= head4.HEAD:
            return None                                  # past the solved window

        hand = tuple(sorted(card.rank.order for card in state.hands[seat]))
        series = tuple(card.rank.order for card in state.series)
        last = -1 if state.last_player is None else SLOT[state.last_player]
        said_go = 1 if state.last_player is seat and state.series else 0
        key = (SLOT[seat], hand, series, state.total, last, said_go, laid)

        got = self.solved.get(key)
        if got is None:
            self.unseen += 1
            return None
        ranks, spread = got
        weights = dict(zip(ranks, spread))
        return np.array([weights.get(card.rank.order, 0.0) for card in legal], dtype=float)


def _other(seat: Seat) -> Seat:
    return Seat.DEALER if seat is Seat.PONE else Seat.PONE


def policy(solved: head4.Solved, table, temperature: float = 0.0,
           discards=None, label: str = 'solved-head'):
    """
    The solved head over the served table, as a ladder rung.

    Plies 1-4 come from `solved`; everything after, and anything the head cannot answer, comes from
    the same trained table `solved+pegging` serves, so the two rungs differ in exactly one thing.
    """
    from version_4.src.discard.serving import SolvedDiscards
    from version_4.src.pegging.serving import TrainedPegging
    from version_4.src.policy.policy import Policy, Unit
    from version_4.src.policy.serving import Greedy, Softmax

    served = TrainedPegging(table, max(temperature, 1e-9))
    head = SolvedHead(solved, served.values)
    throws = (discards if discards is not None else SolvedDiscards()).rate
    serving = Greedy() if not temperature else Softmax(temperature)
    name = f'{label}@T={temperature:g}' if temperature else f'{label}@greedy'
    return Policy(name, Unit.POINTS, throws, head.rate, Greedy(), serving), head
