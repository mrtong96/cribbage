"""
The exact best response at 120-120.

The hero's strategy has to be measurable with respect to what the hero can *see* — own four cards
and the public history — so this is not a per-hand-pair solve. A separate answer for each opponent
holding would be clairvoyance, and clairvoyance is worth far more than any real policy could be.

So the walk carries a **belief**: a weighted list of the opponent's possible remaining cards, split
at every opponent decision by the probability their policy plays each card, and pruned when a
holding becomes impossible. At a hero node the belief is untouched — the hero's own choice reveals
nothing about the opponent — and the value is the maximum over legal cards of the belief-averaged
continuation. That maximum *is* the best response.

**The tree is walked, not memoised, and that is not an oversight.** The history is the path, so two
different lines never reach the same node; there is nothing to share. What makes it affordable is
that the game ends at the first point (§README), so every line is short.

Three terminal conditions, each worth stating because two of them are easy to get backwards:

  * the hero lays a scoring card -> the hero wins;
  * the opponent lays a scoring card -> the hero loses;
  * **either player cannot lay** -> the other takes the go, and wins. At 120-120 a go is worth one
    point and one point is the game, so this is a terminal and not a reset.
"""
from __future__ import annotations

from prototype.endgame import baseline
from prototype.endgame.game import PIPS, legal, lay_points, without


def walk(hero_seat, hero_keep, hero_flush, candidates, optimise=True, against=None):
    """
    `P(the hero takes the first point)`, with the hero playing best response or its own table.

    Args:
        candidates: `[(ranks, flush, weight)]` for the opponent, from `priors.belief`.
        optimise: `True` for the best response; `False` to have the hero play the same policy as
            the opponent, which is how a baseline value is computed through the *same* code — so a
            difference between the two is the strategy and not the machinery.
        against: the opponent's policy, `(seat, hand, series, count, opp_left, flush) -> (ranks,
            probabilities)`. Defaults to `solved+pegging`. Parameterised so the same solver measures
            exploitability against a *learned* policy, which is what an equilibrium needs.
    """
    act = baseline.action_weights if against is None else against
    opponent = 1 - hero_seat

    def recurse(series, count, turn, mine, live):
        total = sum(weight for _, _, weight in live)
        if total <= 0.0:
            return 0.0

        if turn == hero_seat:
            options = legal(mine, count)
            if not options:
                return 0.0                       # cannot lay: the opponent takes the go
            values = []
            for rank in options:
                if lay_points(series, rank):
                    values.append((rank, 1.0))
                else:
                    values.append((rank, recurse(series + (rank,), count + PIPS[rank],
                                                 opponent, without(mine, rank), live)))
            if optimise:
                return max(value for _, value in values)
            ranks, weights = act(
                hero_seat, mine, series, count,
                baseline.opponent_left(hero_seat, len(series)), hero_flush)
            spread = dict(zip(ranks, weights))
            return sum(spread[rank] * value for rank, value in values)

        # the opponent acts, and each holding it might have acts differently
        taken = 0.0
        branches: dict[int, list] = {}
        for ranks, flush, weight in live:
            options, spread = act(opponent, ranks, series, count, len(mine), flush)
            if not options:
                taken += weight                  # cannot lay: the hero takes the go, and the game
                continue
            for rank, chance in zip(options, spread):
                if chance > 0.0:
                    branches.setdefault(rank, []).append(
                        (without(ranks, rank), flush, weight * chance))

        for rank, sub in branches.items():
            if lay_points(series, rank):
                continue                         # the opponent scores: the hero takes nothing
            mass = sum(weight for _, _, weight in sub)
            taken += mass * recurse(series + (rank,), count + PIPS[rank], hero_seat, mine,
                                    tuple(sub))
        return taken / total

    start = tuple(candidates)
    return recurse((), 0, 0, tuple(sorted(hero_keep)), start)
