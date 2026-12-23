# `nopeg` — the discard solve with no pegging term

Bot **(a)** in §11.1's ladder: version_2's objective, reproduced correctly. The stage-1 fixed
point solved with `peg_ev = 0`, so a discard is chosen on hand plus crib plus his heels alone,
with no account of how the kept cards will peg.

Produced by running `DiscardSolver.solve(peg_ev=None)` — the same solver and the same corrected
scoring as the default model, differing only in that one term.

## Files

| file | what it is |
| --- | --- |
| `stage1_solution.npz` | the discard policy, plus `keep_dist`, `keep_discard_dist` and `p_flush` |

There is no `peg_policy.npz` or `peg_ev.npz` here, and there cannot be: this variant is defined
by *not* having a pegging valuation. Bot (a) pairs this discard policy with the `simple`
heuristic pegger, and bot (d) pairs it with the learned one.

## What it measures

| | dealer | non-dealer |
| --- | --- | --- |
| δ₁ stale | 0.0008 | 0.0012 |
| δ₁ total | 0.0056 | 0.0082 |

The totals are far smaller than the default model's because this solve ran to a higher
temperature — the mixing term shrinks as τ rises, and it is most of the total. It says nothing
about which discard policy plays better; that is what the ladder is for.

## Why it exists

It is the control for goal 1. (a) versus (b) holds the pegging strategy fixed and varies only
the discard policy, which is the only clean way to measure what pricing pegging into the discard
is actually worth.
