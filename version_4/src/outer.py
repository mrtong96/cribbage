"""
The outer loop, with the opening solve in it (DESIGN.md §18.5 V6, §6.1 step 7).

M9 alternates two things: solve the discard, then train the pegging table against the keeps it
produces. This adds a third — solve plies 1-4 exactly against the trained table — and closes the
cycle by pricing the discard with what the solved opening says a keep is worth in the play.

    peg_ev  ->  DiscardSolver.solve  ->  keep_dist  ->  pegging/train  ->  tail table
                                                                              |
            <----------  4-ply head solve  <------------------------------------

**`peg_ev` has never been supplied before.** `discard/solve.py` has taken the argument since §6.3
and `by_keep.peg_ev`'s docstring records that it "has always been accepted and never been given --
it defaults to zeros, which is exactly `solved+pegging`'s discard policy". Every discard this
project has served was priced believing that a keep pegs the same as any other.

**The instrument moves with the model, and a falling number is not by itself progress.** Window
exploitability is measured against the keep distribution *that round's own discard produced*, so
between rounds the game being measured has changed too. `peg_ev` movement is the honest convergence
signal, and the ladder is the honest comparison (§4.5's rows are not interchangeable).

**Retraining is optional and off by default.** Stage two costs episodes and forces the tail table to
be rebuilt with it, which is the expensive half of a round. With `episodes=None` the tabular model
is held fixed and the loop closes discard against opening alone -- enough to see whether `peg_ev`
settles at all, and cheap enough to run before committing to the full three stages.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from version_4.src.discard.solve import NUM_KEEPS, DiscardSolver
from version_4.src.pegging import head, serving, tail, tail_table


@dataclass
class Round:
    """What one pass of the loop produced, in the units §4.5 names."""

    index: int
    discard_gap: float           # `δ_discard`, the worse seat's stale part, points a hand
    frozen_window: float         # window exploitability before the opening solve
    solved_window: float         # and after it
    value: float                 # pegging differential to the pone, per hand
    moved: float                 # mass-weighted change in `peg_ev` against the previous round
    worst: float = 0.0           # and the largest single-keep change, which is a different thing
    seconds: float = 0.0

    def __str__(self) -> str:
        return (f'round {self.index}: delta_discard {self.discard_gap:.5f}  '
                f'window {self.frozen_window:.4f} -> {self.solved_window:.4f}  '
                f'value {self.value:+.4f}  peg_ev moved {self.moved:.5f} '
                f'(worst keep {self.worst:.4f})  ({self.seconds:.0f}s)')


@dataclass
class Trail:
    """The whole run, and why it stopped."""

    rounds: list[Round] = field(default_factory=list)
    stopped: str = 'budget spent'

    @property
    def settled(self) -> bool:
        return self.stopped.startswith('peg_ev')


def run(rounds: int = 4, iterations: int = 100, episodes: int = None,
        discard_iterations: int = 12, tolerance: float = 1e-3, verbose: bool = True) -> Trail:
    """
    Alternate the discard and the opening solve until `peg_ev` settles or the budget is spent.

    Args:
        iterations: regret-matching passes over the head, per round.
        episodes: retrain the tabular model on this many self-play hands each round, rebuilding the
            tail table with it. `None` holds it fixed, which is much cheaper and still closes the
            discard-to-opening half of the cycle.
        tolerance: `peg_ev` movement, in points a hand, below which the loop is called settled.

    **Convergence is judged mass-weighted, and that is not a detail.** A maximum over the 1,820
    keeps reports whichever single one swings most, and that is a keep the deal almost never
    produces, whose value the head estimates from a sliver of the joint. Measured that way an
    otherwise settling loop reads as oscillating -- two rounds moving by an identical 1.9907, which
    is one keep flipping between two values, not a distribution failing to settle.

    **Oscillation is the failure to watch for, not divergence.** `DiscardSolver` anneals rather than
    best-responds, so it is not the naive alternation that made a prototype head *worse* in one
    round -- but this wraps it in an outer alternation that has never been run, so the movement is
    tracked rather than assumed to decay.
    """
    layout = tail.plan(4, verbose=verbose)          # policy-free, so it is planned once
    table = serving.load('version_4/resources/models/peg_table.npz')
    values, loaded = (None, None)
    if episodes is None:
        values, loaded = tail.load()
        assert len(loaded) == len(layout), 'the stored table is not this layout'

    solver = DiscardSolver()
    peg_ev = np.zeros((NUM_KEEPS, 2), dtype=np.float32)
    previous = None
    trail = Trail()

    for step in range(rounds):
        started = time.perf_counter()
        result = solver.solve(peg_ev=peg_ev, iterations=discard_iterations, initial=previous,
                              verbose=False)
        previous = result.throw_dist

        if episodes is not None:
            from version_4.src.pegging.train import train
            table, _ = train(episodes, throw_weights=result.weights, verbose=False)
            values = tail_table.build(layout, table, verbose=False)
            loaded = layout

        weights = head.joint(result.keep_dist)
        nodes, root = head.build(weights)
        blocks = head.leaves(nodes, loaded, values)
        frozen = head.trained(nodes, table)
        before = sum(head.exploitability(nodes, root, blocks, frozen)[:2])

        average = head.solve(nodes, root, blocks, iterations=iterations)
        gain_pone, gain_dealer, live = head.exploitability(nodes, root, blocks, average)
        nxt = head.peg_ev(nodes, root, blocks, average, weights)

        # weighted by how often each keep is actually dealt, so a keep nobody holds cannot decide
        # whether the loop has settled
        mass = np.stack([weights.sum(axis=1), weights.sum(axis=0)], axis=1)
        share = mass / mass.sum(axis=0, keepdims=True)
        change = np.abs(nxt - peg_ev)
        got = Round(step, result.stale, before, gain_pone + gain_dealer, live,
                    float((change * share).sum(axis=0).max()), float(change.max()),
                    time.perf_counter() - started)
        trail.rounds.append(got)
        if verbose:
            print(got, flush=True)
        peg_ev = nxt

        if got.moved < tolerance:
            trail.stopped = f'peg_ev moved {got.moved:.5f}, under {tolerance}'
            break
        if len(trail.rounds) >= 3:
            recent = [entry.moved for entry in trail.rounds[-3:]]
            if recent[-1] > recent[0]:
                trail.stopped = f'peg_ev movement grew: {recent[0]:.5f} to {recent[-1]:.5f}'
                break
    return trail
