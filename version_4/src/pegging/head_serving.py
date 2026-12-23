"""
Serving the solved opening (DESIGN.md §18.5 V7).

`head.py` solves plies 1-4 over information sets keyed on
`(series, count, turn, last, said_go, laid, fresh)`. A ladder policy is handed a `PlayState`, and
three of those are not in it.

* **`fresh` is inferred.** It means a pass just happened with nothing laid since. If it is my turn
  and `state.last_player` is *me*, the opponent was asked after my card and could not answer, so
  their pass is the most recent public event. Nothing needs remembering.
* **`said_go` needs one bit of memory.** It means a pass has happened somewhere in this series, and
  it survives a lay — the trained key was built that way (§9.1) — so it cannot be read off the
  current position. It is set when a pass is observed and cleared when the series resets.
* **`laid` needs more, and needs it in order.** `state.series` holds only the cards since the last
  reset, so a thirty-one or a double go destroys the record, and lays are accumulated as they are
  seen. They are kept in **play order**, because that is how the tree keys them — a sorted key
  matches every node whose cards went down ascending and silently finds nothing for the rest.

**The window check comes first, and uses only public counts.** How many cards are down follows from
my own hand and the *size* of the opponent's, so a decision past ply four is outside the head's
scope whether or not the record survived. Deciding that from the reconstruction instead files a
whole hand's late decisions as reconstruction failures — and since three cards reach thirty at most,
a thirty-one can only reset the series *after* the window has closed, so that is most of them.

**The reconstruction is checked, and declines rather than guessing.** While this policy sits on a go
the opponent lays without being consulted, and if the series then resets those cards were never
observed. So the accumulation is verified against numbers that *are* public — each seat has laid
`HELD - len(their hand)` cards — and a mismatch falls back to the served table. Every fallback is
counted: a ladder result is a test of the solved head only to the extent the solved head answered.

**Reading the opponent's cards would be clairvoyance.** `PlayState.hands` carries both seats, and
only discipline stops a policy from looking. Only `len()` of the other hand is read here — a public
count — and `test_head_serving.py` enforces it with a hand that raises if its contents are touched.
"""
from __future__ import annotations

import numpy as np

from version_4.src.pegging import head
from version_4.src.pegging.key import HELD, SLOT
from version_4.src.rules.seats import Seat


class Solved:
    """
    A solved head, addressed by node rather than flattened per information set.

    Four thousand nodes against a million information sets, with the per-holding mixture built on
    demand and remembered. A served policy asks once per decision it makes, so rebuilding a
    dictionary each time would cost more than the lookup saves.
    """

    def __init__(self, nodes, average: dict):
        self.by_node: dict = {}
        for index, sigma in average.items():
            node = nodes[index]
            self.by_node[(node.series, node.count, node.turn, node.last, node.said_go,
                          node.laid, node.fresh)] = (sigma, tuple(node.acts))
        self.seen: dict = {}

    def get(self, key, hand):
        """`(ranks, probabilities)` for this information set, or `None` if it is not one."""
        got = self.seen.get((key, hand))
        if got is not None:
            return got
        found = self.by_node.get(key)
        if found is None:
            return None
        sigma, acts = found
        row = head.WHERE[len(hand)].get(hand)
        if row is None:
            return None
        live = [(rank, float(sigma[row, slot])) for slot, rank in enumerate(acts)
                if sigma[row, slot] > 0.0]
        got = (tuple(rank for rank, _ in live), tuple(share for _, share in live))
        self.seen[(key, hand)] = got
        return got


class OpeningPegging:
    """
    Plies 1-4 from a solved head, everything after from the table it was solved against.

    Counts what it could not answer. `fallbacks / decisions` is the share of pegging decisions that
    never reached the solved policy; a run with a large share is measuring the served table.
    """

    def __init__(self, solved: Solved, served):
        self.solved = solved
        self.served = served
        self.decisions = 0
        self.fallbacks = 0
        self.outside = 0        # past ply four, where the head has nothing to say by design
        self.unrecorded = 0     # the lay record was short, so the information set was not trusted
        self.unkeyed = 0        # keyed, but the solved head has no such node

    @property
    def coverage(self) -> float:
        """Share of all pegging decisions the solved head answered."""
        return 1.0 - self.fallbacks / max(self.decisions, 1)

    @property
    def inside(self) -> float:
        """
        Share of the decisions *within the window* that it answered.

        The number that says whether the reconstruction works. `coverage` mixes it with plies five
        to eight, where declining is the design rather than a failure.
        """
        window = self.decisions - self.outside
        return 1.0 - (self.unrecorded + self.unkeyed) / max(window, 1)

    def values(self, seat: Seat, state, legal, memory) -> np.ndarray:
        self.decisions += 1
        got = self._solved(seat, state, legal, memory)
        if got is None:
            self.fallbacks += 1
            return self.served.values(seat, state, legal, memory)
        return got

    def _laid(self, seat: Seat, state, memory):
        """`(pone laid, dealer laid)` as rank tuples in **play order**, or `None` if short."""
        keep = memory.get('keep') if memory is not None else None
        if keep is None:
            return None

        # Play order, not sorted. `head.build` extends a seat's record as `laid[turn] + (rank,)`
        # -- "play order, as `window.Route` keeps it" -- because `blocked` indexes into it, so a
        # sorted key misses every node whose two cards went down descending and hits the rest.
        # That is not a rare corner: it was 7.3% of in-window decisions, and it fails *silently*,
        # by finding no node rather than the wrong one.
        #
        # `state.series` is itself in play order and a reset only ever appends, so extending a
        # remembered list with whatever it does not already hold preserves the order globally.
        order = memory.setdefault('lay_order', [])
        for card in state.series:
            if card not in order:
                order.append(card)

        mine = tuple(card.rank.order for card in order if card in keep)
        theirs = tuple(card.rank.order for card in order if card not in keep)
        # Both card *counts* are public, and are what check the reconstruction; the identities and
        # their order are what had to be accumulated. Own lays could be recovered as a set from
        # `keep` minus the hand even after a reset, but a set is not what the key wants.
        if len(mine) != HELD - len(state.hands[seat]):
            return None
        if len(theirs) != HELD - len(state.hands[seat.other]):
            return None

        out = [None, None]
        out[SLOT[seat]] = mine
        out[SLOT[seat.other]] = theirs
        return (out[0], out[1])

    def _flags(self, seat: Seat, state, memory) -> tuple[int, int]:
        """`(said_go, fresh)`, one inferred and one remembered."""
        if not state.series:
            memory['said_go'] = 0                       # a reset clears it
        fresh = 1 if (state.last_player is seat and state.series) else 0
        if fresh:
            memory['said_go'] = 1
        elif memory.get('last_hand') == tuple(state.hands[seat]) and state.series:
            memory['said_go'] = 1                       # my own hand did not move: I was passed over
        memory['last_hand'] = tuple(state.hands[seat])
        return int(memory.get('said_go', 0)), fresh

    def _solved(self, seat: Seat, state, legal, memory):
        memory = {} if memory is None else memory
        # How many cards are down is public without any reconstruction: my own hand, and the
        # *size* of theirs. Ask that first. Asking it of `_laid` instead files every decision past
        # ply four whose record had gone short as `unrecorded` rather than `outside` — and since a
        # thirty-one can only reset the series *after* the window closes, that is most of them.
        if 2 * HELD - len(state.hands[seat]) - len(state.hands[seat.other]) >= head.HELD:
            self.outside += 1
            return None                                  # past the solved window

        laid = self._laid(seat, state, memory)
        if laid is None:
            self.unrecorded += 1
            return None

        said_go, fresh = self._flags(seat, state, memory)
        hand = tuple(sorted(card.rank.order for card in state.hands[seat]))
        key = (tuple(card.rank.order for card in state.series), state.total, SLOT[seat],
               -1 if state.last_player is None else SLOT[state.last_player], said_go, laid, fresh)

        got = self.solved.get(key, hand)
        if got is None:
            self.unkeyed += 1
            return None
        ranks, spread = got
        weights = dict(zip(ranks, spread))
        return np.array([weights.get(card.rank.order, 0.0) for card in legal], dtype=float)


def policy(solved: Solved, table, temperature: float = 0.0, discards=None,
           label: str = 'solved-opening'):
    """
    The solved opening over the served table, as a ladder rung.

    Returns `(policy, opening)` — the second so a caller can read `coverage` afterwards, which is
    what says whether the rung was measuring the solved head or the table underneath it.
    """
    from version_4.src.discard.serving import SolvedDiscards
    from version_4.src.pegging.serving import TrainedPegging
    from version_4.src.policy.policy import Policy, Unit
    from version_4.src.policy.serving import Greedy, Softmax

    served = TrainedPegging(table, max(temperature, 1e-9))
    opening = OpeningPegging(solved, served)
    throws = (discards if discards is not None else SolvedDiscards()).rate
    serving = Greedy() if not temperature else Softmax(temperature)
    name = f'{label}@T={temperature:g}' if temperature else f'{label}@greedy'
    return Policy(name, Unit.POINTS, throws, opening.values, Greedy(), serving), opening


def signature(nodes) -> str:
    """
    A short digest of the tree's shape, stored beside a solved head and checked when it is loaded.

    An `average` is a dict keyed on **node index**, so it is only meaningful against the tree it was
    solved on. `head.build` is deterministic, but its chance blocks come from `served_keeps`, and a
    change anywhere upstream of that renumbers the nodes without changing their count. The failure
    would be silent -- every lookup answers, with another position's strategy -- which is the one
    kind of bug this module has already produced twice.
    """
    import hashlib

    digest = hashlib.blake2b(digest_size=8)
    for node in nodes:
        digest.update(repr(node.key()).encode())
    return digest.hexdigest()


def save(path, average: dict, nodes) -> None:
    """Write a solved head as one flat block plus the shapes to cut it back into."""
    order = sorted(average)
    blocks = [np.asarray(average[index], dtype=np.float32) for index in order]
    np.savez_compressed(
        path,
        index=np.array(order, dtype=np.int32),
        rows=np.array([block.shape[0] for block in blocks], dtype=np.int32),
        cols=np.array([block.shape[1] for block in blocks], dtype=np.int32),
        flat=np.concatenate([block.ravel() for block in blocks]),
        signature=np.array(signature(nodes)))


def read(path, nodes) -> dict:
    """Read one back, refusing a tree it was not solved on."""
    with np.load(path) as data:
        index, rows, cols = data['index'], data['rows'], data['cols']
        flat, stored = data['flat'], str(data['signature'])
    if stored != signature(nodes):
        raise ValueError(
            f'{path} was solved on a different tree ({stored} against {signature(nodes)}), so its '
            f'node indices name other positions; re-solve rather than serving it')
    out, at = {}, 0
    for node, height, width in zip(index.tolist(), rows.tolist(), cols.tolist()):
        out[node] = flat[at:at + height * width].reshape(height, width)
        at += height * width
    return out
