"""
Reporting δ₁ — the discard oracle gap (DESIGN.md §4.2, §8.4).

δ₁ as a single number says how converged stage 1 is. This module answers the more useful
question: *where* the remaining gap lives. That matters for three things the design already
asks for:

  * §4.3 schedules on the gap, so knowing whether it is spread thinly or concentrated in a few
    hand types tells you whether more iterations or a higher temperature is the right lever;
  * §8.4 wants the invariant checked, not assumed;
  * goal 4's trainer shows the same per-decision regret to a human, so the worst hands here are
    exactly the hands worth explaining.

Nothing here is on the hot path; it reads the arrays a solve already produced.
"""
from dataclasses import dataclass

import numpy as np

from version_3.src.core import cards
from version_3.src.core.seats import SEAT_NAMES, SEATS
from version_3.src.stage1_discard.nodes import DiscardNodes


@dataclass
class GapConcentration:
    """How the weighted gap is distributed over the 962,988 nodes, for one seat."""
    seat: int
    total: float                    # δ₁: the weight-averaged regret, points per hand
    max_node_regret: float          # worst single hand, unweighted
    share_from_worst_1pct: float    # fraction of δ₁ contributed by the worst 1% of weight
    share_from_worst_10pct: float
    weight_above_tenth_point: float  # fraction of deals whose regret exceeds 0.1 points
    worst_nodes: list[tuple[str, float, float]]  # (cards, regret, share of δ₁)

    def describe(self) -> str:
        lines = [
            f'{SEAT_NAMES[self.seat]}: δ₁ = {self.total:.5f} points/hand',
            f'  worst single hand      {self.max_node_regret:.4f}',
            f'  from worst 1% of deals {self.share_from_worst_1pct:6.1%}',
            f'  from worst 10%         {self.share_from_worst_10pct:6.1%}',
            f'  deals above 0.1 pts    {self.weight_above_tenth_point:6.2%}',
        ]
        if self.worst_nodes:
            lines.append('  worst hands:')
            lines += [
                f'    {hand:<20s} regret {regret:.4f}  ({share:.3%} of δ₁)'
                for hand, regret, share in self.worst_nodes
            ]
        return '\n'.join(lines)


def concentration(nodes: DiscardNodes, node_regret: np.ndarray, node_weight: np.ndarray,
                  seat: int, worst: int = 5) -> GapConcentration:
    """
    Where seat `seat`'s δ₁ comes from.

    Args:
        node_regret: (2, N) or (N,) — per-node regret, unweighted.
        node_weight: (N,) — normalized deal weight per node.
    """
    regret = np.asarray(node_regret[seat] if node_regret.ndim == 2 else node_regret, dtype=np.float64)
    weight = np.asarray(node_weight, dtype=np.float64)

    contribution = regret * weight
    total = float(contribution.sum())

    # order nodes by regret, worst first, and walk down until we have covered 1% / 10% of deals
    order = np.argsort(-regret)
    cumulative_weight = np.cumsum(weight[order])
    cumulative_gap = np.cumsum(contribution[order])

    def share_at(fraction: float) -> float:
        if total <= 0:
            return 0.0
        cut = int(np.searchsorted(cumulative_weight, fraction))
        cut = min(cut, len(cumulative_gap) - 1)
        return float(cumulative_gap[cut] / total)

    worst_nodes = [
        (
            cards.format_cards(nodes.rotated_cards[index]),
            float(regret[index]),
            float(contribution[index] / total) if total > 0 else 0.0,
        )
        for index in order[:worst]
    ]

    return GapConcentration(
        seat=seat,
        total=total,
        max_node_regret=float(regret.max()),
        share_from_worst_1pct=share_at(0.01),
        share_from_worst_10pct=share_at(0.10),
        weight_above_tenth_point=float(weight[regret > 0.1].sum()),
        worst_nodes=worst_nodes,
    )


def describe_solution(nodes: DiscardNodes, solution: dict, node_weight: np.ndarray) -> str:
    """A δ₁ summary for a solved stage 1, both seats."""
    lines = []
    for seat in SEATS:
        lines.append(concentration(nodes, solution['node_regret'], node_weight, seat).describe())
    return '\n'.join(lines)


def check_invariants(gaps: dict, tolerance: float = 1e-9) -> None:
    """
    §8.4's assertion, as a callable so the solver and the tests share one definition.

    δ₁ and its mixing part are non-negative by construction — both are `max_d EV` minus a
    convex combination of the same EVs. A negative value means the policy and the EVs were
    computed against different opponent distributions, which is a wiring bug and not something
    to be discovered later as a slightly odd number.
    """
    for seat, gap in gaps.items():
        if gap.total < -tolerance:
            raise ValueError(
                f'δ₁ for {SEAT_NAMES[seat]} is negative ({gap.total!r}). The max over discards '
                f'cannot be beaten by a mixture of the same discards, so the policy and the EVs '
                f'were priced against different opponent distributions.'
            )
        if gap.mixing < -tolerance:
            raise ValueError(
                f'δ₁_mixing for {SEAT_NAMES[seat]} is negative ({gap.mixing!r}); the softmax was '
                f'not built from the EVs it is being scored against.'
            )
