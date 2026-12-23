# `tabular` — every-visit Monte-Carlo pegging, and the discard solve that used it

The default model (`tables.DEFAULT_MODEL`). Produced by `python -m version_3.src.pipeline`,
which alternates the two stages until the outer loop settles on its noise floor (DESIGN.md §4).

## The pegging model

A lookup table from information set to per-rank action values — no function approximation, no
features beyond the key itself (§6.3, §6.4).

| | |
| --- | --- |
| information sets | 404,888 |
| fingerprint | `8d6656e08365a18d` |
| key | `(seat, count, own_ranks, pile_tail[4], opp_cards_left, opp_said_go, flush_bucket)` |
| learning | every-visit Monte Carlo on the point differential from each decision to the end of the hand |
| prior | the `simple` heuristic at 5 pseudo-observations, so an unvisited key is never undefined |
| softmax temperature | 1.0, **constant** — unlike stage 1's τ, this never anneals |

Two known limitations, both deliberate and both recorded in the design. The key drops the play
history, so the policy cannot infer the opponent's hand (§9.4.4) — the largest single strength
loss in the design. And both seats share one table, which §9.4.6 notes converges to a fixed
point that need not be an equilibrium.

## Files

| file | what it is |
| --- | --- |
| `peg_policy.npz` | the policy above: int64-packed keys plus summed returns and visit counts |
| `peg_table.npz` | the **converged** pegging table — 2^30 episodes, 5,764,561 information sets (DESIGN.md §6.8.5). Four columns of float32/uint32 rather than thirteen of float64; load with `fast.load_table`, serve with `fast.FlatPolicy` |
| `peg_ev.npz` | `peg_ev[1820, 2]`, the pegging valuation this policy produces, with per-cell counts and standard errors |
| `stage1_solution.npz` | the discard policy solved *against* that `peg_ev` — 962,988 nodes x 15 discards x 2 seats, plus `keep_dist`, `keep_discard_dist` and `p_flush` |

## The converged pegging model (`peg_table.npz`)

Same algorithm, same key, same prior — 2,650 times the episodes. Produced by
`fast.train_table_parallel` in **402 seconds** on ten cores (DESIGN.md §10.7).

| | milestone 9 | 2^30 |
| --- | --- | --- |
| episodes | ~2 million | 1,073,741,824 |
| information sets | 404,888 | 5,764,561 |
| δ₂ (40 hands/seat, seed 11) | +0.8080 ± 0.0200 | **+0.6478 ± 0.0161** |
| margin over milestone 9 | — | **+0.2971 ± 0.0094 pts/hand** |
| 121-point games won vs milestone 9 | — | 54.4% ± 0.8% |

**It is converged, not merely bigger.** The last quadrupling of episodes moved δ₂ by 0.009
against a standard error of 0.031. The residual δ₂ ≈ 0.65 is the cost of the information set
dropping the play history (§9.4.4) and will not fall further with more episodes.

`peg_ev.npz` and `stage1_solution.npz` were produced against `peg_policy.npz` and have **not**
been re-solved against this table; doing so is a full outer-loop run (§4).

## What it measures

| | dealer | non-dealer |
| --- | --- | --- |
| δ₁ stale (genuine non-convergence) | 0.0018 | 0.0016 |
| δ₁ total (includes the τ-dependent mixing term) | 0.128 | 0.146 |
| δ₂, the pegging oracle gap (§6.7) | ≈ 0.81 | ≈ 0.82 |
| mean pegging points per hand, self-play | 3.74 | 2.43 |

`peg_ev` spans about 2.9 points across the 1,820 keeps, and `peg_ev` was estimated from 600,000
episodes with every cell covered (§6.6's regularized sampling).

**Read δ₁ on the stale column, not the total.** The total carries the price of the softmax
deliberately randomizing at the current temperature, which is a function of τ rather than of how
converged the solve is.

The decomposition is the useful summary: δ₁ ≈ 0.002 per seat against δ₂ ≈ 0.82 per seat, so
essentially all of the ~1.6 points/hand a best responder gains is pegging. Stage 1 is solved to
within its own abstraction; the pegging policy is not.
