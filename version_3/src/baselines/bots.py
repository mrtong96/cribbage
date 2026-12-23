"""
The opponents of §11's ladder.

The ladder is a 2x2 over the two things version_3 adds, plus a floor, so a bot here is exactly
a **discard strategy paired with a pegging strategy**:

| | heuristic pegging | learned pegging |
| --- | --- | --- |
| discard without the `peg_ev` term (v2's objective) | (a) | (d) |
| discard with it (v3) | (b) | full |

plus (c), uniformly random. (a) versus (b) isolates goal 1 — pricing pegging into the discard —
and (b) versus full isolates goal 2. (d) completes the factorial, without which there is no way
to tell whether the two contributions are additive or interact.

Almost none of this is new code, which is the point: (a) is a stage-1 solve with `peg_ev = 0`,
(b) is the full solve with the pegging half swapped out, and the heuristic pegger already exists
as §6.4's fallback for unvisited keys — so the ladder also measures how good that fallback is.
"""
from dataclasses import dataclass

import numpy as np

from version_3.src.core import cards, tables
from version_3.src.core.seats import DEALER, NON_DEALER
from version_3.src.game.player import DiscardContext, PlayContext
from version_3.src.stage2_pegging import policy as policy_module


# --------------------------------------------------------------------------------------
# discard strategies
# --------------------------------------------------------------------------------------

class RandomDiscard:
    """Uniform over the 15 choices. Part of bot (c), the floor everything must beat."""

    def __init__(self, rng: np.random.Generator = None):
        self.rng = np.random.default_rng() if rng is None else rng

    def choose(self, context: DiscardContext) -> tuple[int, int]:
        left, right = tables.DISCARD_PAIRS[self.rng.integers(tables.NUM_DISCARDS)]
        hand = sorted(context.hand)
        return hand[left], hand[right]


class SolvedDiscard:
    """
    The greedy discard from a solved stage-1 policy.

    Serving goes through §5.6's round trip — canonicalize, look up the node, map the chosen
    canonical slot back to cards actually held. The per-node argmax is precomputed once, so a
    decision is a dict lookup rather than a re-evaluation of the node's fifteen options.
    """

    def __init__(self, nodes, discard_weights: np.ndarray, node_index):
        self.nodes = nodes
        self.node_index = node_index
        # (2, N) best slot per node per seat
        self.best_slot = discard_weights.argmax(axis=2).astype(np.int8)

    def choose(self, context: DiscardContext) -> tuple[int, int]:
        rotated, source = cards.rotate_with_mapping(context.hand)
        node = self.node_index(rotated)
        seat = DEALER if context.is_dealer else NON_DEALER
        left, right = tables.DISCARD_PAIRS[int(self.best_slot[seat, node])]
        return int(source[left]), int(source[right])


# --------------------------------------------------------------------------------------
# pegging strategies
# --------------------------------------------------------------------------------------

class RandomPeg:
    def __init__(self, rng: np.random.Generator = None):
        self.rng = np.random.default_rng() if rng is None else rng

    def choose(self, context: PlayContext) -> int:
        legal = context.legal_plays()
        return legal[self.rng.integers(len(legal))]


class PolicyPeg:
    """
    Wraps any stage-2 policy so it can play a real hand.

    One difference from training worth noting: the flush bucket here is *known* rather than
    sampled. A bot holding its own four cards can see whether they are a flush, where §6.5 had
    to draw the flag from `p_flush` because its deals carry no suits. This is the serving side
    of the train/serve mismatch that section flags.
    """

    def __init__(self, policy):
        self.policy = policy

    def choose(self, context: PlayContext) -> int:
        key = policy_module.serving_key(context.hand, context.own_cards)
        return self.policy.best(key, context.hand, context.legal_plays())


class SamplingPeg:
    """
    Plays a policy by **sampling** its distribution rather than taking its argmax.

    `PolicyPeg` takes the argmax, which makes it a pure strategy and makes the softmax
    temperature *irrelevant* to it — the same table served at τ=1 and τ=7 produces byte-identical
    play. That is why the two rungs tied at exactly +0.0000. δ₂, by contrast, is measured on the
    mixed strategy the policy actually defines, so the ladder and the exploitability metric were
    describing two different objects.

    This closes that gap, and makes the ladder able to see a temperature at all. Expect it to
    *lose* ground against weak fixed opponents: mixing buys unexploitability in the worst case
    and pays for it against an opponent that was never going to exploit anything.
    """

    def __init__(self, policy, rng: np.random.Generator = None):
        self.policy = policy
        self.rng = np.random.default_rng(0) if rng is None else rng

    def choose(self, context: PlayContext) -> int:
        key = policy_module.serving_key(context.hand, context.own_cards)
        legal = context.legal_plays()
        if len(legal) == 1:
            return legal[0]
        return self.policy.sample(key, context.hand, legal, self.rng)


def heuristic_peg(which: str = policy_module.DEFAULT_HEURISTIC) -> PolicyPeg:
    return PolicyPeg(policy_module.HeuristicPolicy(which))


# --------------------------------------------------------------------------------------
# a bot is one of each
# --------------------------------------------------------------------------------------

@dataclass
class Bot:
    """A `Player`: a discard strategy and a pegging strategy, named for the ladder."""
    name: str
    discarder: object
    pegger: object

    def discard(self, context: DiscardContext) -> tuple[int, int]:
        return self.discarder.choose(context)

    def play(self, context: PlayContext) -> int:
        return self.pegger.choose(context)
