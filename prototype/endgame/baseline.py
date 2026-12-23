"""
`solved+pegging`'s play, reproduced exactly enough to be optimised against.

The trained table is consulted the way `version_4.src.pegging.kernel` consults it — the same packed
information key, the same probe — because a best response is only meaningful against the policy that
is actually played. A paraphrase of the opponent would produce a real number about a fictional
opponent.

**It is a distribution, not a card**, and that is not a modelling choice. Served at `T = 1e-9` the
softmax collapses to an argmax, but the draw that follows is uniform over whatever ties — and two
cases tie constantly:

  * an **unseen key** leaves every weight at zero, so the policy plays uniformly at random among
    its legal cards. With 4.7M keys trained, the endgame reaches plenty it has never seen;
  * genuine ties between equally-valued actions.

Treating either as "the first legal card" would invent a determinism the opponent does not have, and
would flatter a best response computed against it.

**The flush bit is in the key even here.** At 120-120 nobody ever shows, so a flush cannot score and
the *game* needs only 1,820 rank multisets — but the table was trained with the flush in its key, so
reproducing what it plays needs all 2,535 `(ranks, flush)` classes.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from prototype.endgame.game import HELD, PIPS
from version_4.src.pegging import kernel
from version_4.src.pegging.serving import load

TABLE = 'version_4/resources/models/peg_table.npz'

#: how many cards of the current series the key keeps — the truncation the *table* was trained
#: with. The solver above it uses the whole history; this reproduces the opponent, not the optimum.
PILE_TAIL = kernel.PILE_TAIL


@lru_cache(maxsize=1)
def table(path: str = TABLE):
    return load(path)


def _pack(seat, count, hand, series, opp_left, said_go, flush):
    own = np.array(hand, dtype=np.int64)
    laid = np.array(series, dtype=np.int64)
    return kernel.pack(np.int64(seat), np.int64(count), own, np.int64(len(hand)),
                       laid, np.int64(len(laid)), np.int64(opp_left), np.int64(said_go),
                       np.int64(flush))


def action_weights(seat, hand, series, count, opp_left, flush, said_go=0):
    """
    `(ranks, probability)` for one information set, matching what the served table would draw.

    A single legal rank is not a decision and never reaches the table — `kernel.play_hand` skips
    keying it, so the key would not be there to find.

    **Only the tail of the series reaches the key.** `kernel.pack` keeps the last `PILE_TAIL` cards
    and nothing before them, so two histories with the same tail are the same information set as far
    as the *table* is concerned — which is what lets this be cached. The solver above still carries
    the whole history; the truncation belongs to the opponent being reproduced, not to the search.
    """
    return _weights(seat, tuple(hand), series[-PILE_TAIL:], count, opp_left, flush, said_go)


@lru_cache(maxsize=1 << 21)
def _weights(seat, hand, tail, count, opp_left, flush, said_go):
    legal = tuple(sorted({rank for rank in hand if count + PIPS[rank] <= kernel.MAX_COUNT}))
    if not legal:
        return (), np.zeros(0)
    if len(legal) == 1:
        return legal, np.ones(1)

    held = table()
    slot = kernel.probe(held.keys, _pack(seat, count, hand, tail, opp_left, said_go, flush),
                        False)
    weights = np.zeros(len(legal))
    if slot >= 0:
        for index in range(len(legal)):
            seen = held.counts[slot, index]
            if seen > 0:
                weights[index] = held.values[slot, index] / seen

    best = weights.max()
    tied = weights >= best - 1e-12
    return legal, tied / tied.sum()


def opponent_left(seat, laid):
    """
    How many cards the opponent still holds, which the key needs and both players can see.

    Play strictly alternates at 120-120 — a go would score and end the hand — so the pone has laid
    `ceil(laid / 2)` and the dealer `floor(laid / 2)`.
    """
    from prototype.endgame.game import PONE
    theirs = laid // 2 if seat == PONE else (laid + 1) // 2
    return HELD - theirs


def choose(rng, flush=(0, 0)):
    """
    A `game.winner`-shaped chooser that draws the way serving draws.

    Args:
        flush: the flush bit of each seat's keep. Inert for the outcome at 120-120, but part of the
            trained key, so the opponent's own choices depend on it.
    """
    def pick(seat, hand, series, count):
        ranks, weights = action_weights(seat, hand, series, count,
                                        opp_left=opponent_left(seat, len(series)),
                                        flush=flush[seat])
        return int(rng.choice(ranks, p=weights))
    return pick
