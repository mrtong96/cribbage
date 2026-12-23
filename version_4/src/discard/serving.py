"""
Playing the solved discard at a real table (DESIGN.md §3.7, §6.3, §11.1).

The solver works in canonical space: 962,988 nodes, each standing for the 24 suit relabellings that
pose the same problem. A player holds *physical* cards. §3.7 lists the mapping between the two
among the rules most likely to fail quietly, and it is right to — a canonical form that cannot be
un-applied is useless for serving, and one that is un-applied wrongly throws the correct pair of
the wrong hand.

So this module does the round trip and nothing else:

  * fold six physical cards into the canonical key the node table is built on;
  * find the node — by ranking the six canonical positions and searching a sorted array, rather
    than by a dictionary of a million tuples;
  * price the fifteen throws for that node against the solved opponent distribution;
  * hand each value back attached to the **physical pair** it belongs to.

**Values, not probabilities.** The solver's own output is a distribution, but what a `Policy` wants
is a value per option so that its serving rule means something (§7.2, §13.3). Returning the softmax
weights would hand a policy numbers whose scale is already an artefact of the solver's final
temperature, and `Unit.POINTS` would be a lie. So the EV is recomputed for the node at hand, which
costs one blocker count and one small matrix product.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from version_4.src.discard.nodes import CHOOSE_SIX, THROWS, nodes
from version_4.src.discard.solve import NUM_KEEPS, DiscardSolver, SLOT
from version_4.src.policy.serving import Greedy, Softmax
from version_4.src.rules.cards import DEALT, DECK, RANKS, SUITS, Card
from version_4.src.rules.seats import Seat

#: where the solved stage-1 policy is kept. A **model** artifact, not a rules constant (§7.3.1):
#: it moves whenever the pegging model it is priced against moves, so it is versioned rather than
#: cached beside the rules tables.
SOLUTION = (Path(__file__).resolve().parents[2] / 'resources' / 'models' / 'stage1_throws.npz')


def _rank_six(positions) -> np.ndarray:
    """
    Colexicographic rank of six deck positions — the same scheme `showtable` uses for four.

    The binomial table is `nodes.CHOOSE_SIX`, a module constant. It used to be rebuilt inside this
    function on every call, which cost 13.6% of hand generation to recompute something that never
    changes.
    """
    ordered = np.sort(np.asarray(positions), axis=-1)
    return sum(CHOOSE_SIX[ordered[..., i], i + 1] for i in range(DEALT))


@lru_cache(maxsize=1)
def _index() -> tuple[np.ndarray, np.ndarray]:
    """`(sorted codes, node for each)` — the lookup from a canonical holding to its row."""
    codes = _rank_six(nodes().cards.astype(np.int64))
    order = np.argsort(codes)
    return codes[order], order


def canonical_view(six: tuple[Card, ...]) -> tuple[int, tuple[Card, ...]]:
    """
    `(node, cards in canonical order)` for a physical holding.

    The returned cards are the *player's own*, permuted into the order the node's canonical
    positions are in — which is what makes the mapping back exact. Suits are relabelled by sorting
    the four per-suit rank tuples, empty suits included, exactly as the node table was built.
    """
    grouped = []
    for suit in SUITS:
        held = sorted((card for card in six if card.suit is suit), key=lambda c: c.rank.order)
        grouped.append((tuple(card.rank.order for card in held), held))
    grouped.sort(key=lambda entry: entry[0])

    positions, physical = [], []
    for label, (_, held) in enumerate(grouped):
        for card in held:
            positions.append(label * len(RANKS) + card.rank.order)
            physical.append(card)

    order = sorted(range(len(positions)), key=lambda i: positions[i])
    codes, rows = _index()
    code = int(_rank_six(np.array([positions[i] for i in order])))
    slot = int(np.searchsorted(codes, code))
    if slot >= len(codes) or codes[slot] != code:
        raise KeyError(f'{six} does not canonicalize onto any node')
    return int(rows[slot]), tuple(physical[i] for i in order)


@lru_cache(maxsize=1)
def solved(iterations: int = 12, path: Path = SOLUTION) -> np.ndarray:
    """
    The solved opponent distribution, `(2, 169)`.

    Persisted, because serving needs only this — a few hundred numbers — while producing it costs a
    forty-second solve over 962,988 nodes. Anything that merely *plays* the stage-1 policy would
    otherwise pay for the whole fixed point on every process start, which is most of what a ladder
    run and the test suite each spend their time on.

    It is a **model** artifact (§7.3.1): it moves whenever the pegging value it is priced against
    moves, so M9's outer loop must rewrite it rather than reuse it.
    """
    if path is not None and path.exists():
        with np.load(path) as data:
            return data['throw_dist']
    distribution = DiscardSolver().solve(iterations=iterations, verbose=False).throw_dist
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, throw_dist=distribution)
    return distribution


class SolvedDiscards:
    """The solved stage-1 policy, priced for physical hands."""

    def __init__(self, peg_ev: np.ndarray = None, iterations: int = 12):
        self.solver = DiscardSolver()
        self.opponent = solved(iterations)
        self.peg_ev = (np.zeros((NUM_KEEPS, 2), dtype=np.float32)
                       if peg_ev is None else peg_ev)

    def values(self, seat: Seat, six: tuple[Card, ...]) -> dict[frozenset, float]:
        """
        What each of the fifteen throws is worth, keyed by the **physical pair** it names.

        A frozenset because a throw is unordered and the caller's option list may present the two
        cards either way round.
        """
        node, ordered = canonical_view(six)
        # each seat is priced against the *other* seat's distribution, as in the solve
        against = self.opponent[1 - SLOT[seat]]
        priced = self.solver.values(node, node + 1, seat, against, self.peg_ev)[0]
        return {frozenset((ordered[a], ordered[b])): float(priced[slot])
                for slot, (a, b) in enumerate(THROWS)}

    def rate(self, seat: Seat, six: tuple[Card, ...], options, _memory=None) -> np.ndarray:
        """`Policy.rate_throws`: a value per option, in the caller's own ordering."""
        priced = self.values(seat, six)
        return np.array([priced[frozenset(option)] for option in options], dtype=float)


def throw_distribution(temperature: float = 0.0, peg_ev: np.ndarray = None,
                       chunk: int = 200_000) -> np.ndarray:
    """
    `(2, 962988, 15)` — what each seat throws at each node, as a distribution.

    A *distribution* and not a chosen throw, deliberately. §2.4 records that v3's regret-matching
    work found mixed strategies genuinely exist at a minority of information sets, and §5.7 keeps
    that machinery in scope, so anything downstream that could only consume an argmax would have to
    be rewritten the moment a mixed policy arrives. Greedy is simply the cold end of this: at
    `temperature = 0` all the mass sits on one throw.

    Priced in one pass over the node table rather than per hand. A served policy consults it for
    every discard it makes, and doing the matrix product each time put 41% of hand generation into
    a computation whose answer never varies.

    **Policy-dependent, so it goes stale** (§7.3.2). §6.1's outer loop must rebuild it whenever
    stage 1 moves; the deal tables it is used beside are policy-free and do not.
    """
    solver = DiscardSolver()
    opponent = solved()
    if peg_ev is None:
        peg_ev = np.zeros((NUM_KEEPS, 2), dtype=np.float32)

    serving = Greedy() if not temperature else Softmax(temperature)
    total = len(solver.nodes)
    out = np.zeros((2, total, len(THROWS)), dtype=np.float32)
    for seat in Seat:
        slot = SLOT[seat]
        against = opponent[1 - slot]
        for lo in range(0, total, chunk):
            hi = min(lo + chunk, total)
            values = solver.values(lo, hi, seat, against, peg_ev)
            out[slot, lo:hi] = np.stack([serving.distribution(row) for row in values])
    return np.cumsum(out, axis=2)
