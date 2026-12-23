"""
How per-action values become a distribution over plays (DESIGN.md §11.1, §13.3, §7.5).

**Serving is part of the policy.** v3 kept the two apart and paid for it: its ladder took the
argmax, which no temperature can move, so a swept serving grid was inert on every row while the
exploitability metric was scoring the mixed policy. The two were measuring different objects and
nothing in the types said so.

So the unit here is a *rule* for turning values into probabilities, carried by the policy that
owns them. A deterministic bot is `Greedy` — the degenerate case where the distribution is a point
mass — rather than a separate kind of thing with its own code path (§11.1). There is no argmax
shortcut to forget to update, because there is no argmax path at all: only `Policy.play` returns a
card, and it samples.

**Temperature is standard here, unlike in v3.** The weight on an action is `exp(value /
temperature)`, so:

  * **higher temperature flattens** — the limit is uniform play;
  * **lower temperature sharpens** — the limit at zero is greedy;
  * temperature is in the *units of the values*, which makes it comparable across models rather
    than a free-floating dial.

v3's parameter was an **inverse** temperature under the name "temperature", so larger meant
sharper and every intuition about it ran backwards. §7.5 asks for the standard convention, and
this is it. Training and serving temperature stay separate settings regardless — v3 §6.9.7
measured them as different jobs with different optima.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

#: below this, `Softmax` is greedy rather than dividing by something indistinguishable from zero
MIN_TEMPERATURE = 1e-9


@runtime_checkable
class Serving(Protocol):
    """Turns per-action values into a probability over the same actions."""

    def distribution(self, values: np.ndarray) -> np.ndarray:
        """Probabilities, same length as `values`, summing to one."""


def _normalise(weights: np.ndarray) -> np.ndarray:
    total = weights.sum()
    if total <= 0 or not np.isfinite(total):
        return np.full(len(weights), 1.0 / len(weights))
    return weights / total


@dataclass(frozen=True, slots=True)
class Greedy:
    """
    All the mass on the best action — a mixed strategy that happens to be pure.

    Ties split evenly rather than by position, so a greedy bot does not inherit a preference from
    whatever order the legal moves were generated in.
    """

    def distribution(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        best = values == values.max()
        return best / best.sum()


@dataclass(frozen=True, slots=True)
class Uniform:
    """Ignores the values entirely. The floor of the ladder, and a useful control."""

    def distribution(self, values: np.ndarray) -> np.ndarray:
        return np.full(len(values), 1.0 / len(values))


@dataclass(frozen=True, slots=True)
class Softmax:
    """
    Weight `exp(value / temperature)`, the standard convention.

    Values are shifted by their maximum before exponentiating, which changes nothing about the
    result and keeps the exponential from overflowing when the temperature is small.

    At `temperature = 0` this is exactly `Greedy`, which is why the two are the same family rather
    than a policy and an exception to it.
    """

    temperature: float = 1.0

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError(f'temperature must be non-negative, got {self.temperature}')

    def distribution(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        if len(values) == 1:
            return np.ones(1)
        if self.temperature < MIN_TEMPERATURE:
            return Greedy().distribution(values)
        return _normalise(np.exp((values - values.max()) / self.temperature))

