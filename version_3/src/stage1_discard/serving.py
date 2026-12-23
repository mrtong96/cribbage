"""
Serving a real hand against a solved policy (DESIGN.md §5.6).

The solver stores everything in canonical space, but every consumer — the bots of §11, the GUI
of §12, the trainer of goal 4 — arrives holding six actual cards and needs an answer about
*those* cards. That round trip is easy to get wrong silently, which is why §5.6 specifies it
and why `test_serving.py` checks it rather than trusting it.

    actual 6 cards -> canonicalize -> node -> the 15 discards -> back to actual cards

The three requirements from §5.6, and where each is met:

  1. the canonicalization returns its permutation — `cards.rotate_with_mapping`
  2. the 15 discards are enumerated in exactly one place — `tables.DISCARD_PAIRS`
  3. lookups go through the canonical form, not through a table of all C(52,6) hands

Because this also produces the per-option regret, it is goal 4's trainer surface: the regret
shown for a move is exactly the per-decision term δ₁ aggregates over all hands (§4.2).
"""
from dataclasses import dataclass

import numpy as np

from version_3.src.core import cards, tables
from version_3.src.stage1_discard.nodes import DiscardNodes
from version_3.src.stage1_discard.solver import DEALER, NON_DEALER, DiscardSolver

#: 6 bits per card is enough for the raw `suit << 4 | rank` encoding (max 0x3C)
_CARD_BITS = 6
_PACK_SHIFTS = np.arange(6, dtype=np.int64) * _CARD_BITS


def pack_hand(hand) -> int:
    """A canonical 6-card hand -> one int64 key. Order-independent: the cards are sorted."""
    key = 0
    for slot, card in enumerate(sorted(int(c) for c in hand)):
        key |= card << (slot * _CARD_BITS)
    return key


class NodeIndex:
    """
    Canonical six-card hand -> its node (§5.6.3).

    A dict from all C(52,6) hands would be neither worth building nor worth storing;
    canonicalizing at serve time is microseconds. Sorted int64 keys plus `searchsorted` beat a
    963k-entry python dict on both memory and lookup, and the keys are unique because canonical
    hands are distinct.

    **The miss check is the point of having this in one place.** `searchsorted` returns an
    insertion point, so a key that is absent comes back as the position of its neighbour — a
    lookup without the check does not fail, it quietly returns a *different hand's* policy. The
    ladder had a second copy of this that omitted exactly that check.
    """

    def __init__(self, nodes):
        packed = (nodes.rotated_cards.astype(np.int64) << _PACK_SHIFTS).sum(axis=1)
        self._order = np.argsort(packed)
        self._sorted_keys = packed[self._order]

    def __len__(self) -> int:
        return len(self._sorted_keys)

    @property
    def keys(self) -> np.ndarray:
        """The packed keys, sorted. Exposed so the collision guard can be asserted."""
        return self._sorted_keys

    def of_canonical(self, rotated) -> int:
        """The node for an already-canonicalized hand."""
        key = pack_hand(rotated)
        position = int(np.searchsorted(self._sorted_keys, key))
        if position >= len(self._sorted_keys) or self._sorted_keys[position] != key:
            raise KeyError(
                f'no node for canonical {cards.format_cards(rotated)} — '
                f'is this six distinct cards?'
            )
        return int(self._order[position])

    def of_hand(self, hand) -> int:
        """The node for six actual cards, canonicalizing on the way."""
        rotated, _ = cards.rotate_with_mapping(hand)
        try:
            return self.of_canonical(rotated)
        except KeyError:
            raise KeyError(
                f'no node for {cards.format_cards(hand)} '
                f'(canonical {cards.format_cards(rotated)}) — is this six distinct cards?'
            ) from None

    #: so it can stand in for the plain callable the bots take
    __call__ = of_canonical


@dataclass(frozen=True)
class DiscardOption:
    """One of the 15 discards, named in the cards the player is actually holding."""
    discard: tuple[int, int]
    keep: tuple[int, int, int, int]
    ev: float
    regret: float          # best_ev − ev; 0 for the recommended discard
    hand_ev: float
    crib_ev: float
    heels_ev: float
    peg_ev: float
    policy_weight: float   # what the solved (softmax) policy plays this at

    def describe(self) -> str:
        return (
            f'discard {cards.format_cards(self.discard):<6s} '
            f'keep {cards.format_cards(self.keep):<12s} '
            f'ev {self.ev:6.3f}  regret {self.regret:5.3f}  '
            f'[hand {self.hand_ev:5.2f} crib {self.crib_ev:+5.2f} '
            f'heels {self.heels_ev:+5.2f} peg {self.peg_ev:+5.2f}]'
        )


@dataclass
class DiscardAdvice:
    hand: tuple[int, ...]
    is_dealer: bool
    node_index: int
    options: list[DiscardOption]   # best first

    @property
    def best(self) -> DiscardOption:
        return self.options[0]

    def describe(self) -> str:
        seat = 'dealer' if self.is_dealer else 'non-dealer'
        lines = [f'{cards.format_cards(self.hand)}  ({seat})']
        lines += [f'  {option.describe()}' for option in self.options]
        return '\n'.join(lines)


class DiscardServer:
    """
    Answers "what should I discard from these six cards?" against a solved policy.

    Args:
        nodes: the stage-1 node table.
        opponent_dists: (2, 169) — the solved discard marginals. `opponent_dists[seat]` is
            what a player in `seat` is up against, i.e. the *other* seat's distribution.
        peg_ev: (1820, 2); zeros while stage 2 is unsolved.
        discard_weights: (2, N, 15) solved policy, for reporting `policy_weight`.
    """

    def __init__(self, nodes: DiscardNodes, opponent_dists: np.ndarray,
                 peg_ev: np.ndarray = None, discard_weights: np.ndarray = None,
                 solver: DiscardSolver = None):
        self.nodes = nodes
        self.solver = solver if solver is not None else DiscardSolver(nodes)
        self.opponent_dists = np.asarray(opponent_dists, dtype=np.float64)
        self.peg_ev = (
            np.zeros((cards.NUM_RANK_COMBOS, 2), dtype=np.float32) if peg_ev is None
            else np.asarray(peg_ev, dtype=np.float32)
        )
        self.discard_weights = discard_weights
        self.index = NodeIndex(nodes)

    def node_index(self, hand) -> int:
        """The node for a hand of six actual cards."""
        return self.index.of_hand(hand)

    def advise(self, hand, is_dealer: bool) -> DiscardAdvice:
        hand = [int(c) for c in hand]
        if len(set(hand)) != 6:
            raise ValueError(f'need six distinct cards, got {cards.format_cards(hand)}')

        seat = DEALER if is_dealer else NON_DEALER
        rotated, source = cards.rotate_with_mapping(hand)
        node = self.node_index(hand)

        terms = self.solver.evaluate_breakdown(
            node, node + 1, seat, self.opponent_dists[seat], self.peg_ev,
        )
        ev = terms['total'][0]
        best_ev = float(ev.max())

        weights = (
            self.discard_weights[seat][node] if self.discard_weights is not None
            else np.full(tables.NUM_DISCARDS, np.nan)
        )

        options = []
        for slot, (left, right) in enumerate(tables.DISCARD_PAIRS):
            # §5.6.1: `source` maps canonical position -> the card actually held there
            discard = (int(source[left]), int(source[right]))
            keep = tuple(int(c) for i, c in enumerate(source) if i not in (left, right))
            options.append(DiscardOption(
                discard=discard,
                keep=keep,
                ev=float(ev[slot]),
                regret=best_ev - float(ev[slot]),
                hand_ev=float(terms['hand'][0, slot]),
                crib_ev=float(terms['crib'][0, slot]),
                heels_ev=float(terms['heels'][0, slot]),
                peg_ev=float(terms['peg'][0, slot]),
                policy_weight=float(weights[slot]),
            ))

        options.sort(key=lambda option: option.ev, reverse=True)
        return DiscardAdvice(tuple(hand), is_dealer, node, options)

    def best_discard(self, hand, is_dealer: bool) -> tuple[int, int]:
        return self.advise(hand, is_dealer).best.discard
