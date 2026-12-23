"""
Calibrating the ladder (DESIGN.md §11.3).

Every number the ladder reports is a claim about an instrument nobody has checked. §11.3's answer
is to point the instrument at a difference that is **known to be exactly zero** — a policy against
itself — and ask whether it says so.

That is a stronger test than it looks, because it exercises the pairing and the sizing formula at
once. Under the null the likelihood of superiority should be uniform on `[0, 1]`, so a threshold of
0.95 should be crossed by about 5% of runs. Cross it far more often and the ladder manufactures
differences that are not there; far less often and it is too conservative to resolve the ones that
are, and §11.3's pair counts are all underestimates.

The failure this catches is specific and quiet. A pairing that reshuffled between halves, or shared
one random stream across both bots, would still run, still produce plausible tables, and still
order the field correctly — while silently mis-stating every interval. Ordering is not evidence of
calibration; only the null is.

**Self-play splits far more often than a general matchup.** Measured here: 58% for the random bot,
82% for the one-ply bot, against the 50% §11.3's worked table assumes. That is the pairing doing
its job — both halves are dealt identical cards, so a policy facing itself usually takes one of
each — and it makes runs *cheaper* than the design estimated, since the split rate enters
`n ~ z^2 (1 - d) / delta^2` only through `(1 - d)`.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
from scipy.stats import binom, kstest

from version_4.src.ladder.elo import direct_los, fit, pairs_needed
from version_4.src.ladder.pairs import play_series
from version_4.src.policy.policy import Policy

#: thresholds a ladder result would actually be read against
THRESHOLDS = (0.90, 0.95, 0.975)

#: confidence for the band drawn around each expected rejection rate
BAND = 0.95


@dataclass(frozen=True, slots=True)
class Row:
    """One threshold's expected and observed crossing rate, with the band between them."""

    threshold: float
    expected: float
    observed: float
    low: float
    high: float

    @property
    def in_band(self) -> bool:
        return self.low <= self.observed <= self.high

    @property
    def verdict(self) -> str:
        if self.in_band:
            return 'in band'
        return 'anti-conservative' if self.observed > self.high else 'conservative'


@dataclass(frozen=True, slots=True)
class Calibration:
    """The null distribution of a LOS, and what it implies about §11.3's sizing."""

    label: str
    replications: int
    pairs: int
    split_rate: float
    los: np.ndarray
    rows: tuple[Row, ...]

    @property
    def mean(self) -> float:
        """Should sit at a half: the null is symmetric, so neither side is favoured."""
        return float(self.los.mean())

    @property
    def uniformity(self) -> float:
        """
        Kolmogorov-Smirnov p-value against `Uniform(0, 1)`.

        A shape check rather than a tail check — the rows below can all pass while the middle of
        the distribution is wrong.
        """
        return float(kstest(self.los, 'uniform').pvalue)

    @property
    def passed(self) -> bool:
        return all(row.in_band for row in self.rows)

    def table(self) -> str:
        lines = [f'{self.label}: {self.replications} runs of {self.pairs} pairs '
                 f'(splits {self.split_rate:.0%})',
                 f'  mean LOS {self.mean:.3f} (want 0.500), '
                 f'uniformity p={self.uniformity:.3f}',
                 f'  {"threshold":>10}{"expected":>10}{"observed":>10}{"band":>16}   verdict']
        for row in self.rows:
            band = f'[{row.low:.3f}, {row.high:.3f}]'
            lines.append(f'  {row.threshold:>10.3f}{row.expected:>10.3f}{row.observed:>10.3f}'
                         f'{band:>16}   {row.verdict}')
        return '\n'.join(lines)


def _renamed(policy: Policy, suffix: str = "'") -> Policy:
    """
    The same policy under a second name.

    A rating fit needs two distinct competitors; a series whose two sides share a name has a
    rating difference of zero by construction and would test nothing.
    """
    return dataclasses.replace(policy, name=policy.name + suffix)


def _band(expected: float, replications: int, confidence: float = BAND) -> tuple[float, float]:
    """
    How far the observed crossing rate may stray by chance alone.

    A finite number of replications cannot pin a 5% rate exactly, so a fixed tolerance would either
    fail good runs or pass bad ones depending on how many were done. The binomial interval scales
    with the evidence actually collected.
    """
    tail = (1.0 - confidence) / 2.0
    low, high = binom.ppf([tail, 1.0 - tail], replications, expected)
    return float(low) / replications, float(high) / replications


def self_play(policy: Policy, replications: int, pairs: int, seed: int = 0,
              pooled: bool = True) -> Calibration:
    """
    Play a policy against itself `replications` times and collect the LOS of each run.

    Args:
        pooled: report the LOS the ladder actually publishes — from the fitted model (§11.2.3) —
            rather than the pairwise sign test. The fitted one is what needs to be trustworthy;
            `direct_los` is only ever used for sizing. Note the rating prior makes the fitted LOS
            mildly *conservative* under the null, which is the safe direction.
    """
    other = _renamed(policy)
    values, splits = [], []
    for run in range(replications):
        series = play_series(policy, other, pairs=pairs, seed=seed + run)
        splits.append(series.split_rate)
        if pooled:
            values.append(fit([series], reference=policy.name).los(other.name, policy.name))
        else:
            values.append(direct_los(series.wins, series.losses))

    los = np.asarray(values)
    rows = []
    for threshold in THRESHOLDS:
        expected = 1.0 - threshold
        low, high = _band(expected, replications)
        rows.append(Row(threshold, expected, float((los > threshold).mean()), low, high))
    label = f'{policy.name} vs itself ({"pooled" if pooled else "pairwise"})'
    return Calibration(label, replications, pairs, float(np.mean(splits)), los, tuple(rows))


def report(policy: Policy, edge: float, replications: int = 200, seed: int = 0) -> Calibration:
    """
    Size a run with §11.3's formula, then check the ladder is calibrated at exactly that size.

    The two halves belong together: a pair count is only meaningful if the interval it was chosen
    to achieve is the interval actually delivered.
    """
    probe = play_series(policy, _renamed(policy), pairs=64, seed=seed + 9_999)
    pairs = pairs_needed(edge, probe.split_rate)
    print(f'sizing for edge {edge:+.2f} at a measured split rate of '
          f'{probe.split_rate:.0%}: {pairs} pairs')
    outcome = self_play(policy, replications=replications, pairs=pairs, seed=seed)
    print(outcome.table())
    return outcome
