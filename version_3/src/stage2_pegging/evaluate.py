"""
Producing `peg_ev` — the interface stage 2 hands back to stage 1 (DESIGN.md §6.6).

`peg_ev[c, s]` is the expected pegging **differential** (my points minus theirs) for a player
in seat `s` holding keep-combo `c`, averaged over opponents drawn from the current
`keep_dist`. Each episode yields exactly two samples: `+d` for the dealer's combo and `-d` for
the non-dealer's, where `d` is the dealer's differential.

Two things §6.6 asks for and one it does not:

  * **shrinkage** toward the seat mean, so a combo seen a handful of times cannot inject noise
    into 963k discard decisions;
  * **common random numbers** (§4.5): the deal sequence is generated from its own seed, so it
    is identical across outer iterations regardless of how the policy changes. What stage 1
    needs is the accuracy of *differences* between the keeps reachable from one hand (§4.3),
    and shared deals resolve those far better than the levels;
  * **stratified coverage** — see `PER_CELL` below. Sampling deals from `keep_dist` alone
    leaves the keeps the policy avoids with no data at all, which is backwards: those are
    exactly the keeps the pegging term is supposed to argue against.

**Which prior applies where.** Three distributions are in play and confusing them is silent:
`keep_dist` is the real one; the stratified pass deliberately over-samples rare keeps to fill
the table; the training pass (§6.5) uses `keep_dist`. Any *aggregate over keeps* — the
shrinkage target here, and δ₂'s hand sampling in §6.7 — must be weighted by `keep_dist`, never
by whatever distribution the samples happened to be drawn from. Per-cell means are unaffected,
since each cell is conditioned on its keep.
"""
from dataclasses import dataclass

import numpy as np

from version_3.src.core import cards
from version_3.src.core.seats import DEALER, NON_DEALER, SEAT_NAMES, SEATS
from version_3.src.stage2_pegging import env

#: pseudo-observations pulling a cell toward its seat mean (§6.6)
SHRINKAGE = 50.0

#: Weight on the uniform component of the *agent's* keep distribution (§6.6).
#:
#: Not in §6.6 originally, and necessary. Stage 1 looks up `peg_ev` for all 15 discards of every
#: node, including keeps its own policy would never choose — and a keep the policy avoids gets
#: almost no mass under `keep_dist`, so its cell would be pure shrinkage, i.e. the population
#: mean. That is backwards: the EV of a bad keep is exactly what the pegging term needs in order
#: to argue against keeping it. Measured: without this, 150 dealer and 68 non-dealer cells had
#: zero samples after 300k episodes.
#:
#: Only the agent's hand is regularized. The opponent stays on the true prior, so each cell is
#: still the EV of holding that keep against a realistic opponent — only the visit frequency
#: changes, not the quantity being estimated.
REGULARIZATION = 0.5

@dataclass
class PegEvTable:
    """`peg_ev` and everything needed to judge whether to trust it."""
    values: np.ndarray      # (1820, 2) float32 — shrunk; this is what stage 1 consumes
    raw_mean: np.ndarray    # (1820, 2) float64 — unshrunk, nan where unseen
    counts: np.ndarray      # (1820, 2) int64
    stderr: np.ndarray      # (1820, 2) float64 — per cell, inf where unseen
    seat_mean: np.ndarray        # (2,) pooled over every episode; exactly opposite
    population_mean: np.ndarray  # (2,) keep_dist-weighted; the shrinkage target
    population_stderr: np.ndarray  # (2,) its standard error, for the §8.4 check
    episodes: int
    shrinkage: float
    skipped_strata: int = 0      # cells with no feasible opponent (§ env.InfeasibleStratum)

    def coverage(self, minimum: int = 30) -> np.ndarray:
        """Fraction of cells per seat with at least `minimum` samples."""
        return (self.counts >= minimum).mean(axis=0)

    def describe(self) -> str:
        lines = [f'peg_ev from {self.episodes:,} episodes (shrinkage k={self.shrinkage:g})']
        for seat in SEATS:
            counts = self.counts[:, seat]
            lines.append(
                f'  {SEAT_NAMES[seat]:<11s} mean {self.seat_mean[seat]:+.4f}   '
                f'samples/cell min {counts.min():>5,} median {int(np.median(counts)):>6,}   '
                f'cells >=30 {self.coverage()[seat]:6.1%}   '
                f'median s.e. {np.median(self.stderr[np.isfinite(self.stderr[:, seat]), seat]):.4f}'
            )
        spread = self.values.max(axis=0) - self.values.min(axis=0)
        lines.append(f'  spread across keeps   dealer {spread[DEALER]:.3f}   '
                     f'non-dealer {spread[NON_DEALER]:.3f} points')
        if self.skipped_strata:
            lines.append(f'  strata with no feasible opponent: {self.skipped_strata}')
        return '\n'.join(lines)


def estimate_peg_ev(sampler: env.DealSampler, policy, episodes: int,
                    deal_seed: int = 0, play_seed: int = 1,
                    shrinkage: float = SHRINKAGE,
                    regularization: float = REGULARIZATION) -> PegEvTable:
    """
    Play `episodes` hands and average the differential per (keep, seat).

    `deal_seed` and `play_seed` are separate generators on purpose. The deals then depend only
    on `deal_seed`, so two policies — or the same policy at two outer iterations — are
    evaluated on identical cards. That is §4.5's common random numbers, and it is what makes
    `peg_ev` differences comparable across iterations rather than swamped by resampling noise.
    """
    deal_rng = np.random.default_rng(deal_seed)
    play_rng = np.random.default_rng(play_seed)
    deals = env.DealSampler(sampler.keep_dist, sampler.p_flush, regularization=regularization)

    shape = (cards.NUM_RANK_COMBOS, 2)
    counts = np.zeros(shape, dtype=np.int64)
    totals = np.zeros(shape, dtype=np.float64)
    squares = np.zeros(shape, dtype=np.float64)
    skipped = 0

    for index in range(episodes):
        # alternate which seat is the agent, so both halves of the table get covered
        agent_seat = index % 2
        try:
            deal = deals.sample_regularized(agent_seat, deal_rng)
        except env.InfeasibleStratum:
            skipped += 1
            continue
        episode = env.play_episode(policy, deal, play_rng)

        # Record only the AGENT's cell. The opponent's cell would have been sampled against an
        # agent drawn from the regularized distribution, not the true prior, so pooling it in
        # would contaminate exactly the common cells that matter most.
        differential = float(episode.differential)
        value = differential if agent_seat == DEALER else -differential
        combo = episode.deal.combos[agent_seat]
        counts[combo, agent_seat] += 1
        totals[combo, agent_seat] += value
        squares[combo, agent_seat] += value * value

    seen = counts > 0
    seat_mean = totals.sum(axis=0) / np.maximum(counts.sum(axis=0), 1)

    raw_mean = np.full(shape, np.nan)
    raw_mean[seen] = totals[seen] / counts[seen]

    stderr = np.full(shape, np.inf)
    multiple = counts > 1
    variance = np.zeros(shape)
    variance[multiple] = np.maximum(
        squares[multiple] / counts[multiple] - raw_mean[multiple] ** 2, 0.0
    )
    stderr[multiple] = np.sqrt(variance[multiple] / counts[multiple])

    # The shrinkage target is the *population* mean — the cell means weighted by how often each
    # keep actually occurs — not the pooled mean, which stratification deliberately skews
    # toward rare keeps.
    population_mean = np.array([
        float(np.average(np.nan_to_num(raw_mean[:, seat], nan=seat_mean[seat]),
                         weights=sampler.keep_dist[:, seat]))
        for seat in SEATS
    ])

    # Standard error of that weighted mean: sqrt(sum w_c^2 sigma^2 / n_c). It is not
    # sigma/sqrt(N), because the samples come from the regularized distribution while the
    # weights come from `keep_dist` — common cells are deliberately under-sampled relative to
    # their weight, which inflates the variance. The §8.4 check scales with this rather than
    # with a fixed constant.
    #
    # The per-cell `stderr` above cannot serve here: it is undefined for a cell seen once, and
    # at modest episode counts most cells are seen once or twice. Dropping them would leave the
    # standard error far too small and the invariant check far too strict. So use a **pooled**
    # within-cell variance, which every sample contributes to.
    within = np.maximum(squares - np.divide(totals ** 2, counts, where=seen, out=np.zeros(shape)), 0.0)
    degrees = max(int(counts.sum()) - int(seen.sum()), 1)
    pooled_variance = float(within.sum() / degrees)

    population_stderr = np.array([
        float(np.sqrt(np.sum(
            (sampler.keep_dist[seen[:, seat], seat] ** 2)
            * pooled_variance / counts[seen[:, seat], seat]
        )))
        for seat in SEATS
    ])

    # §6.6: pull each cell toward the population mean by `shrinkage` pseudo-observations
    denominator = counts + shrinkage
    with np.errstate(invalid='ignore', divide='ignore'):
        values = (totals + shrinkage * population_mean) / denominator

    # A cell with no samples *and* no prior has no estimate, and 0/0 would store a NaN that the
    # stage-1 solve would then carry into every EV touching that keep. The population mean is
    # the only information available about such a cell, and it is exactly what any positive
    # shrinkage converges to as its count goes to zero — so the fallback is the continuous
    # choice, not an arbitrary one. Only reachable at `shrinkage == 0`, a diagnostic setting.
    values = np.where(denominator > 0, values, population_mean)

    if not np.isfinite(values).all():
        raise ValueError(
            f'peg_ev has {int((~np.isfinite(values)).sum())} non-finite cells; '
            'this is a solver error, not a value stage 1 should be asked to consume'
        )

    return PegEvTable(
        values=values.astype(np.float32),
        raw_mean=raw_mean,
        counts=counts,
        stderr=stderr,
        seat_mean=seat_mean,
        population_mean=population_mean,
        population_stderr=population_stderr,
        episodes=int(counts.sum()),
        shrinkage=shrinkage,
        skipped_strata=skipped,
    )


def check_invariants(table: PegEvTable, sigmas: float = 5.0) -> None:
    """
    §8.4: `peg_ev` is a differential, so the two seats must be equal and opposite in aggregate.

    Every episode adds `+d` to one dealer cell and `-d` to one non-dealer cell, so the totals
    are exactly opposite by construction. A violation means the sign convention has been
    broken somewhere between the episode and the table — which would leave stage 1 rewarding
    exactly the keeps it should avoid.
    """
    # The check is on the *population* means, not the pooled ones. Each seat's samples are
    # averaged over a regularized hand distribution, and the two regularized populations
    # differ, so the pooled means have no reason to be opposite. Reweighting each seat's cell
    # means back to `keep_dist` puts both on the true prior against a realistic opponent, and
    # *those* must be opposite — up to sampling noise, since only the agent's cell is recorded
    # and the seats alternate. A sign error shows up immediately; a few hundredths does not.
    dealer, non_dealer = table.population_mean[DEALER], table.population_mean[NON_DEALER]
    combined = float(np.sqrt((table.population_stderr ** 2).sum()))
    allowed = sigmas * max(combined, 1e-9)
    if abs(dealer + non_dealer) > allowed:
        raise ValueError(
            f'population means are not opposite: dealer {dealer!r}, non-dealer {non_dealer!r} '
            f'(sum {dealer + non_dealer:+.4f}, allowed {allowed:.4f} = {sigmas:g} sigma). '
            f'peg_ev is a differential; reweighted to the true prior the two seats must sum to '
            f'zero. A sign error trips this at any episode count; noise does not.'
        )
    if table.counts.sum() != table.episodes:
        raise ValueError('every recorded episode must contribute exactly one cell sample')


CACHE_NAME = 'peg_ev.npz'


def save_peg_ev(table: PegEvTable, path) -> None:
    """Persist `peg_ev` and its diagnostics next to the stage-1 solution."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        values=table.values,
        raw_mean=table.raw_mean,
        counts=table.counts,
        stderr=table.stderr,
        seat_mean=table.seat_mean,
        population_mean=table.population_mean,
        population_stderr=table.population_stderr,
        episodes=np.array(table.episodes),
        shrinkage=np.array(table.shrinkage),
        skipped_strata=np.array(table.skipped_strata),
    )


def load_peg_ev(path) -> PegEvTable:
    with np.load(path) as data:
        return PegEvTable(
            values=data['values'],
            raw_mean=data['raw_mean'],
            counts=data['counts'],
            stderr=data['stderr'],
            seat_mean=data['seat_mean'],
            population_mean=data['population_mean'],
            population_stderr=data['population_stderr'],
            episodes=int(data['episodes']),
            shrinkage=float(data['shrinkage']),
            skipped_strata=int(data['skipped_strata']),
        )
