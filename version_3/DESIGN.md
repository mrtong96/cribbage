# version_3 design

## 1. Goals

1. **Multi-stage solver.** Dealer and non-dealer discard decisions both price in the
   expected value of the *pegging* (play) phase, not just hand + crib.
2. **Reinforcement learner** for the pegging phase that iterates on the priors produced by
   the discard phase, and feeds its results back into it.
3. **Objective is expected points only.** No board position, no endgame, no "I need exactly
   3 to win". Maximize expected point differential per hand.
4. **Usable as a cribbage trainer.** Every move a player makes should be reviewable — after the
   game, or during it for debugging — showing the EV of each alternative and what the move
   chosen actually cost. This is a first-class goal, not a UI garnish: it means the solver has
   to expose a per-action EV surface, not just a policy.

Goal 4 is cheaper than it looks, because the quantity a trainer displays is one the solver
already has to compute. "What did this move cost you" is `max_a EV(a) − EV(a_played)` — the
same per-decision regret that §4.2's δ₁ and δ₂ aggregate over all hands. The trainer and the
equilibrium-gap machinery are one implementation seen from two ends.

Non-goals for v3: game-state-aware strategy, multi-hand planning, opponent modelling of a
specific human, exact equilibrium in the imperfect-information sense (see §9).

### 1.1 Notation

| symbol | meaning |
| --- | --- |
| **BR** | *best response* — the strategy maximizing value against a **fixed** opponent strategy |
| exploitability | how much a best responder gains against you; **NashConv** = the sum over both seats, zero exactly at equilibrium |
| `peg_ev[c, s]` | expected pegging **differential** (my points − theirs) for keep-combo `c` in seat `s` |
| `keep_dist[c, s]` | probability a player in seat `s` reaches pegging holding keep-combo `c` |
| δ₁, δ₂ | the discard and pegging oracle gaps, both in **points per hand** (§4.2) |
| π, σ | a discard policy / a pegging strategy |
| τ | softmax temperature — higher is greedier (§5.2) |
| α | outer-loop damping on `peg_ev` (§4) |
| β | how much tighter than its input noise a stage is solved (§4.3) |
| ρ | observed outer-loop contraction factor (§4.4) |
| seat | `0` = non-dealer, `1` = dealer, everywhere |

---

## 2. What version_2 already gives us

`version_2` solved stages 1–2 (discard + starter reveal) with pegging ignored. The pieces
that carry over essentially unchanged:

| v2 file | role | v3 status |
| --- | --- | --- |
| `card.py` | card encoding (`suit << 4 \| rank`), suit-rotation canonicalization | ported → `src/core/cards.py`, plus rank-multiset indexing |
| `card_pair.py` | 169-class discard-pair abstraction, blocker counts | ported → `src/core/pairs.py`, bug-fixed + vectorized |
| `scoring_five_cards.py` | 5-card show scoring, 4-card EV vector, 169×169 crib matrix | ported → `src/core/scoring.py` |
| `suit_rotation_node.py` | per-rotation discard node, softmax over discard EV | generalized → `src/stage1_discard/nodes.py` |
| `first_two_stages.py` | fixed-point loop over the discard distribution | generalized → `src/stage1_discard/solver.py` |
| `action.py`, `play_node.py`, `main.py` | exploratory pegging state-space counting | **not** ported; replaced by `src/stage2_pegging/` (see §6.1) |

### 2.1 Key state-space facts (from `version_2/notes.txt`, kept here for reference)

- 6 cards: 20,358,520 combinations → **962,988 suit rotations** (one stage-1 node each).
- 4 cards: 270,725 combinations → **16,432** suit rotations.
- 5 cards: 2,598,960 combinations → **134,459** suit rotations.

> The 4- and 5-card figures correct version_2's notes, which claimed 20,410 and 204,087. The
> true counts are the orbit counts of S4 acting on k-subsets of the deck by relabelling suits,
> confirmed two ways: Burnside's lemma, and brute-force canonicalization of all C(52,4) hands
> by minimizing over all 24 suit permutations. Both agree with `cards.get_suit_rotation`.
> **The 6-card figure was correct**, which is what matters most — it is the stage-1 node count
> and every memory estimate below rests on it.
- 4 cards ignoring suits: **1,820 rank multisets** — the pegging state key.
- Full pegging decision-node count (v2's estimate): ~542M dealer / ~76M non-dealer. This is
  why stage 2 is a learner over an abstraction rather than an exact table.

### 2.2 Rules conformance

Scoring is the foundation every other number rests on, so v3 states the ruleset explicitly
and tests against it. The reference is the **American Cribbage Congress** rules, which is the
standard tournament ruleset; the parts that matter here are stable across Hoyle/Pagat too.

**The show** (hand and crib, 4 cards + starter):

| rule | value |
| --- | --- |
| fifteens | 2 per distinct subset summing to 15 (A = 1, T/J/Q/K = 10) |
| pairs | 2 per distinct pair of equal **rank** — trips = 6, quad = 12 |
| runs | 1 per card, per distinct run of 3+ consecutive **ranks** (double run of 3 = 6, etc.) |
| flush | 4 hand cards of one suit = 4, +1 if the starter matches. **In the crib only the 5-card flush counts** |
| nobs | 1 for a Jack in the hand/crib whose suit matches the starter |

**His heels** (2 to the dealer when the cut is a Jack) is scored at the cut, *before* pegging.
It is a game-level term, not part of the show, and v3 keeps it out of `score_show`.

**The play** (pegging): 15 → 2, 31 → 2, pair/trips/quad on the trailing equal ranks → 2/6/12,
run of `k ≥ 3` → `k` for the longest trailing window of distinct gapless ranks in any order.
Runs use **ranks** (J, Q, K are distinct, and ranks do not wrap K→A); the count uses **values**.
Non-dealer leads. On a go, the player who cannot play says go, the opponent keeps playing while
able, and when neither can play the last player to have played scores 1. **A 31 scores 2
instead of the go/last-card point.** After a reset, the player who did not play last leads.
The final card of the hand scores 1.

### 2.3 Scoring bugs in v2's show scorer

Auditing `version_2/scoring_five_cards.py` against the above turned up four defects. These are
not stylistic — they change hand values, so every discard weight v2 produced is affected.

1. **Runs are dropped after a gap in the ranks.** `compute_run_score` resets
   `run_length = 0, run_count = 1` when the ranks break, but the card causing the break
   *starts* the next run, so it should be `run_length = 1, run_count = count`. Every run that
   is not the first group of consecutive ranks is undercounted by one card and loses its
   multiplicity. Verified: `A♣ 3♦ 4♠ 5♥ + K♣` scores **4** in v2; the 3-4-5 run makes it **7**.
2. **Fifteens are undercounted when the hand totals 30.** `compute_fifteen_score` uses
   `elif` between the 2-card and 3-card checks, so when a pair sums to 15 *and* its 3-card
   complement also sums to 15, only one is counted. Verified: four 5s with a Jack starter — the
   28-hand — scores **20** in v2 instead of **28**.
3. **Nobs is missing entirely.** No rule anywhere checks for a Jack in the hand matching the
   starter's suit. This is decision-relevant (it is a reason to keep a particular Jack), unlike
   his heels. Consequence: v2 cannot score the 29 hand.
4. **His heels is mislabelled as a crib rule.** `compute_jack_score` returns 2 when the
   *starter* is a Jack and `is_crib` is set. That is his heels, not nobs (which is 1 point and
   depends on a Jack in the hand). Folding it into the crib scorer gets both the denominator and
   the conditioning wrong — it averages over the 48 cards outside the crib, when the right
   conditioning is the 46 a seat cannot see — and it makes the crib score vector unusable for
   anything else. v3 pulls it out of the scorer and carries it as an explicit per-node term
   instead (§3.0); it is dropped from neither place, just moved to the right one.

v3 implements all five show rules in `src/core/scoring.py` with a `score_breakdown` that
returns each component separately, so a test failure names the rule that broke.

### 2.4 Solver defects in v2 that v3 fixes

1. **`build_blocker_vector` mutates its input.** It does `vector_counts -= ...` in place on
   the shared class-level `CARD_PAIR_VECTOR_COUNTS`, so every node permanently corrupts the
   global count table for every node built after it. v3 copies.
2. **One shared discard distribution for both seats.** `first_two_stages.py` alternates
   dealer/non-dealer passes but writes both into a single `discard_vector`, so the dealer is
   being reweighted against a distribution that is half its own. v3 keeps two distributions
   and each seat reweights against the *other* seat's.
3. **Hand EV averages the starter over 48 cards instead of 46.** The 4-card score table is
   keyed only on the keep, so it can't know the two discards are unavailable as the starter.
   v3 applies a per-node correction (§5.3) — cheap and exact.
4. ~~NaNs in the crib matrix.~~ **Withdrawn — this was my error, not v2's.** I claimed
   `score_matrix / counts_matrix` divides by zero for unreachable pair-class combinations.
   Measured: every one of the 169×169 cells is reachable, with a minimum count of 6, so the
   division is always safe. v3 still guards the divide, but as a cheap invariant rather than a
   fix. The lesson is filed under §8.4: assert the property, do not assume the bug.
5. **No vectorization** ("for now, screw vectorization"). 963k nodes × 15 discards × 169
   dot products per iteration in a Python loop is the reason v2 takes hours. v3 runs stage 1
   as chunked numpy (§5.4).

Because of §2.3, **§4.1's "v2 parity" check has to be parity with v2's *structure*, not its
numbers** — v3's hand and crib EVs will legitimately differ once the scoring is correct.

---

## 3. The model

One hand is worth, to a player:

```
points(seat) = show_points(keep + starter)
             ± crib_points(my discard, their discard, starter)     [+ if dealer, − if not]
             ± 2 · 1[starter is a Jack]                            [his heels, to the dealer]
             + peg_points(seat) − peg_points(other seat)
```

The discard decision therefore maximizes

```
dealer:      hand_ev(keep) + crib_ev(discard) + heels_ev(hand) + peg_ev[keep, DEALER]
non-dealer:  hand_ev(keep) − crib_ev(discard) − heels_ev(hand) + peg_ev[keep, NON_DEALER]
```

`peg_ev` is a **differential** (my pegging points minus theirs), which matches the sign
convention v2 already uses for the crib. All four terms are then in the same units and the
discard decision is a plain argmax over the 15 possible discards.

### 3.0 His heels

His heels — 2 points to the dealer when the cut is a Jack — is carried explicitly, which v2 did
not do correctly (§2.3.4). It is a **per-node constant**, not a global one:

```
heels_ev(hand) = 2 · (4 − jacks_in_my_six) / 46
```

A seat knows its own 6 cards, so the starter is uniform over the 46 it cannot see, and holding
Jacks yourself lowers the chance of cutting one. Two consequences worth stating up front:

- **It changes no decision.** It depends on the 6 cards dealt, not on which 2 go to the crib, so
  it adds the same constant to all 15 options in a node. The argmax is untouched, and so is δ₁
  (§4.2), where a per-node constant cancels between the max and the weighted mean.
- **It does change every reported number.** Expected points per hand, the dealer/non-dealer
  split, and any comparison against real game results are all wrong without it, by roughly
  ±2·(4/46) ≈ 0.17 points per hand per seat. That is the reason to carry it: the solver's EVs
  should be the EVs that actually get realized at the table.

The two seats condition on different information — each divides by its own unseen 46 — so they
compute slightly different values for the same physical event. That is correct, not an
inconsistency: each is its own conditional expectation.

### 3.1 Why `peg_ev` can be keyed on the keep alone

- The starter is never played during pegging, so it does not enter.
- Suits are irrelevant to pegging scoring, so a keep matters only through its **rank
  multiset** — 1,820 classes.
- Given the keep is fixed, the discard affects pegging only by removing two cards from the
  opponent's possible holdings (a blocker effect). We treat that as second-order and drop it,
  the same approximation family v2 already lives in. (`src/core/pairs.py` blocker machinery is
  available if we later want to condition on it.)

So the interface between the two stages is a single array:

```
peg_ev : float32[1820, 2]     # [rank_combo_index, seat]  seat: 0 = non-dealer, 1 = dealer
```

This is exact *given* an opponent keep distribution and a pegging policy — both of which are
what the outer loop iterates on.

---

## 4. Architecture: the outer fixed point

The two stages are mutually dependent: what you keep depends on how pegging pays, and how
pegging pays depends on what both players keep. Structure it as an alternating fixed point.

```
peg_ev ← 0                                    # v3 starts as v2 and bootstraps up
tol_1, tol_2 ← TOL_START                      # points/hand, loose at first (§4.3)

for k in range(MAX_OUTER):
    # each stage is solved only as tightly as ITS OWN inputs justify — the two tolerances
    # come from different error sources and are not interchangeable (§4.3)
    discard_policy, delta_1 = stage1.solve(peg_ev, tol=tol_1, max_iters=iters(tol_1))
    keep_dist, p_flush      = stage1.keep_distribution(discard_policy)   # float64[1820,2] each

    peg_policy, delta_2 = stage2.train(keep_dist, p_flush, tol=tol_2, budget=episodes(tol_2),
                                       warm_start=peg_policy)
    peg_ev_new, se      = stage2.evaluate(keep_dist, peg_policy, seeds=FIXED_SEEDS)

    peg_ev = (1 − alpha) * peg_ev + alpha * peg_ev_new           # alpha = weight on the NEW value
    gap    = delta_1.total + delta_2.total                       # points/hand (§4.2)
    tol_1  = next_tol_1(peg_ev_within_node_se(se), drift(peg_ev))       # §4.3
    tol_2  = next_tol_2(keep_dist_drift())                              # §4.3
    if converged(gap, se, contraction()):                        # §4.4
        break
```

`keep_dist` is the *prior* referred to in goal (2): the probability that a player in a given
seat arrives at the pegging phase holding each of the 1,820 rank multisets. Stage 2 samples
its self-play deals from it, so the learner is trained on the hands that actually occur under
the current discard policy rather than on uniform random hands.

Damping (`alpha ≈ 0.3–0.5`) is needed because `peg_ev_new` is a Monte-Carlo estimate; without
it the outer loop chases sampling noise.

### 4.1 Bootstrap

Outer iteration 0 with `peg_ev = 0` is v2's problem, and the pipeline still starts there. It is not a numeric regression test —
v2's show scoring is wrong (§2.3), so v3's hand and crib EVs legitimately differ. What must
match is the *structure*: the same 15 discards per node, the same 169-class blocker
arithmetic, and a discard ordering that only differs on nodes where a v2 scoring bug applies.

### 4.2 Measuring the gap

In the differential formulation the game is zero-sum — the dealer's differential is exactly
minus the non-dealer's — so exploitability is well defined. Everything below is in the same
unit, **points per hand**, which is what makes the two stages comparable at all.

Both stages use the **same definition**: freeze the opponent's strategy, derive the strategy
that maximally exploits it — its **best response**, abbreviated **BR** throughout — and take
the difference between that oracle's value and the value of what we actually play. How much a
best responder gains against you is your **exploitability**; summed over both seats it is
conventionally called **NashConv**, and it is zero exactly at equilibrium.

```
δ(seat) = E_hands [ V_oracle(hand | opponent frozen) − V_current_policy(hand | opponent frozen) ]
```

They differ only in how the oracle is obtained: for discards it is an enumeration, for pegging
it needs a belief-state DP.

**δ₁ — discard gap. Exact and free**, because a discard best response *is* the max over the 15
options the solver already prices:

```
δ₁(seat) = Σ_nodes w_node · [ max_d EV(node, d) − Σ_d π(node, d) · EV(node, d) ]
```

Both terms use the same `EV`, evaluated against the frozen opponent discard distribution.
There is no sampling anywhere: the opponent's whole effect is already summarized in the
169-class vector, and 15 options per node are enumerable, so this is the exact oracle gap over
every one of the 963k nodes — not an estimate of one.

**Decomposing δ₁ is worth the two extra lines it costs.** A softmax policy is deliberately
suboptimal, so δ₁ has a floor that is nothing to do with convergence. Recomputing the softmax
from the *current* EVs separates the two:

```
δ₁_mixing = Σ_n w_n [ max_d EV − Σ_d softmax(τ·EV)_d · EV_d ]   # price of randomizing at τ
δ₁_stale  = δ₁ − δ₁_mixing                                       # everything else
```

`δ₁_mixing` is a deterministic function of the EV spread and τ, so this says whether the
remaining gap means "raise the temperature" or "run more inner iterations" — which is exactly
what §4.3 needs to schedule τ, and it replaces an assertion there with a measurement.

**δ₂ — pegging gap.** Computed by **sampled best response** against a frozen opponent, in
full in §6.7. The short version: freeze one seat's mixed strategy, which turns the other
seat's problem into a single-agent decision problem, so its best response is *exactly*
computable by dynamic programming over the belief. Sample hands from `keep_dist`, compute
`V_BR(h) − V_σ(h)` exactly for each, and take the prior-weighted mean. The only error is
sampling over hands, which comes with a reportable standard error.

Between full evaluations, the nearly-free **one-step deviation gap** —
`max_a Q(s,a) − Q(s, a_played)` averaged over visited decision points — serves as a per-
iteration signal. It only catches deviations one move deep, so it is a lower bound. The three
measures sandwich the truth and the ordering is worth watching:

```
one-step gap   ≤   δ₂ (belief BR, §6.7)   ≤   clairvoyant gap
```

A one-step gap near zero while §6.7's δ₂ stays large means the abstraction is hiding
multi-move exploits, and §6.3's information-set key is the thing to revisit.

**The headline number** is `gap = δ₁(D) + δ₁(ND) + δ₂(D) + δ₂(ND)`: how many points per hand a
best responder gains against the current profile.

> **Measured after milestone 7, and it decides where the remaining work is.** δ₁'s stale part
> is ≈ 0.002 per seat; δ₂ is ≈ 0.82 per seat (**revised to ≈ 0.65 by §6.8.5's converged table**,
> which does not change the conclusion below). So the gap is ≈ **1.6 points per hand and
> essentially all of it is pegging** — stage 1 is, to within its own abstraction, solved, and
> the discard policy is not what is costing points. That is an argument for spending the next
> effort on §6.8's model bake-off and §9.4.4's information-set abstraction rather than on
> anything in stage 1, and it is what §9.4.4 predicted when it called the dropped play history
> the biggest strength loss in the design. Summing across the two *seats* is standard
NashConv and is exact for a zero-sum game. Summing across the two *stages* within a seat is
not: δ₁ freezes the pegging policy and δ₂ freezes the discard policies, but a joint best
responder deviates in both at once, and the stage-1 oracle's value would itself move if the
pegging policy it prices were also best-responding. So

```
BR_gain(seat)  ≥  max( δ₁(seat), δ₂(seat) )
BR_gain(seat)  ≈  δ₁(seat) + δ₂(seat)      # the aggregate we report; additivity is a heuristic
```

Two further caveats to carry with the number: δ₂'s per-iteration proxy is a lower bound, and
the whole thing is a gap measured *inside* the abstractions of §3.1 and §6.3. It says nothing
about how much a real opponent could exploit the abstractions themselves.

### 4.3 Tolerance scheduling — solve no tighter than your inputs

This is the point of the whole section. Driving stage 1 to a 1e-6 fixed point against a
`peg_ev` that is itself only accurate to ±0.4 points/hand is wasted work, and worse than
wasted: the annealing temperature hardens a policy around numbers that are about to move, and
the next outer iteration has to unwind it. Symmetrically, spending 10M episodes learning to peg
against a `keep_dist` that is about to shift is throwing away most of those episodes.

So each stage gets a tolerance derived from **the error in its own inputs**:

```
tol₁(k) = max(TOL_FLOOR, β · input_error_for_stage1(k))    # error in peg_ev
tol₂(k) = max(TOL_FLOOR, β · input_error_for_stage2(k))    # movement in keep_dist
```

with `β ≈ 0.3` — "resolve about 3× finer than your input noise, and no finer." Each inner
solver returns as soon as its own δ drops below its tolerance, or its budget runs out.

δ₂ is now trustworthy (§6.7) but still does **not** drive the schedule, for a different reason:
at ~8 minutes per evaluation it cannot run every outer iteration. `tol_2` is driven by the drift
in `keep_dist` and `tol_1` by the within-node standard error of `peg_ev`, both of which are free
by-products of the iteration itself.

**The tolerances must be monotone non-increasing, and this section originally omitted that.**
Recomputing each tolerance freshly from the current drift lets it *loosen* again, which closes a
feedback loop: a large `keep_dist` drift loosens `tol_2`, which cuts the episode budget, which
makes `peg_ev` noisier, which loosens `tol_1`, which lowers τ, which re-softens the discard
policy, which enlarges the `keep_dist` drift. Measured, that cycle made the outer loop oscillate
indefinitely — τ bouncing between 0.7 and 2.5, and δ₁'s stale part going *negative*, which is
the signature of scoring a softer softmax against a policy that was sharpened at a higher
temperature. Clamping each tolerance to `min(previous, computed)` fixes it: τ then rises
monotonically and the drift decays cleanly.

The same applies to τ itself, which follows from the tolerances once they are monotone. A
temperature that goes down is not annealing.

**What "input error" means for stage 1 is subtle and worth getting right.** A discard node
only ever compares its own 15 options, so what matters is not the accuracy of `peg_ev[c]` but
the accuracy of the *differences* `peg_ev[c_a] − peg_ev[c_b]` among keeps reachable from one
6-card hand. A common bias across all 1,820 combos shifts every option equally and changes no
decision. So the stage-1 input error is the keep-distribution-weighted standard error of those
within-node differences, not of the levels:

```
input_error_for_stage1 = max( SE[ peg_ev(c_a) − peg_ev(c_b) ] over within-node pairs,
                              ‖peg_ev_k − peg_ev_{k−1}‖_within-node )
```

This is much smaller than the level error when §4.5's common random numbers are used, and it
is the number that should drive the schedule.

Two budgets follow from the tolerance rather than from an iteration counter:

| stage | budget | scaling |
| --- | --- | --- |
| 1 | inner fictitious-play iterations | roughly `log(1/tol)` — it contracts geometrically |
| 2 | self-play episodes | `∝ tol⁻²` — Monte Carlo, so halving the tolerance costs 4× |

That quadratic is the binding constraint. With a per-hand pegging differential of σ ≈ 3.5
points, resolving a single one of the 1,820 × 2 cells to ±ε needs ~(σ/ε)² samples: **±0.1
points/hand is ≈ 2M episodes; ±0.05 is ≈ 9M.** Quote these when picking `TOL_FLOOR` — there is
no point setting a floor the episode budget cannot buy.

**The temperature must be scheduled with the tolerance, not independently.** The softmax in
§5.2 deliberately keeps mass on suboptimal discards, which puts a floor under δ₁ that has
nothing to do with convergence. Demanding `δ₁ < tol` while that floor sits above `tol` spins
forever. §4.2's decomposition makes this a measurement rather than a guess: the floor *is*
`δ₁_mixing`, computed on the same pass. So the inner loop tests `δ₁_stale < tol₁`, and raises
τ whenever `δ₁_mixing` climbs above a fraction of `tol₁` — annealing driven by the measured
price of randomizing rather than by an iteration counter.

### 4.4 Contraction estimate and stopping

Track the observed contraction of the outer loop:

```
ρ_k = ‖peg_ev_k − peg_ev_{k−1}‖ / ‖peg_ev_{k−1} − peg_ev_{k−2}‖
```

If `ρ̄ < 1` the alternating scheme is contracting and the distance still to travel is bounded
geometrically, which gives an a-posteriori estimate of the remaining gap:

```
remaining ≲ ρ̄ / (1 − ρ̄) · ‖peg_ev_k − peg_ev_{k−1}‖
```

Stop when `gap` and `remaining` are both under the target *and* both are above the Monte-Carlo
noise floor — i.e. when tightening further would be measuring sampling error rather than
policy change.

`ρ̄ ≥ 1` is the failure signal, and it has three plausible causes worth distinguishing before
reaching for a bigger budget: damping too weak (**lower** `alpha` — it is the weight on the
new estimate, so smaller means more damping), temperature annealing too fast
(the two stages are chasing each other's hardened policies), or a genuine cycle, which in an
imperfect-information game is exactly what naive self-play Q-learning does and is the argument
for the regret-matching path in §6.4. Averaging the outer iterates, not just the inner ones,
is the cheap first remedy.

### 4.5 Variance control

`peg_ev` is a Monte-Carlo estimate, so a naive `‖peg_ev_k − peg_ev_{k−1}‖` measures sampling
noise plus policy change, and bottoms out at the noise level while looking like a stalled loop.
Two mitigations, both cheap and both necessary for §4.4 to mean anything:

1. **Common random numbers.** Evaluate every outer iteration on the *same* fixed set of deal
   seeds. The sampling error then largely cancels in the difference, so the drift measures real
   policy change. This is also what makes the within-node differences of §4.3 far better
   resolved than the levels, since the same opponent deals are used across keeps.
2. **Noise-corrected drift.** Report `‖Δ‖² − 2·Var̂` rather than `‖Δ‖²`, and treat
   `‖Δ‖² ≲ 2·Var̂` as "at the noise floor: spend more episodes, not more iterations." The
   evaluation pass already produces the per-cell standard error needed for `Var̂`, and it is
   the same quantity the §6.6 shrinkage uses.

---

### 4.6 The loop, run end to end on a compiled stage 2

`pipeline.run` alternates the stages; until now it trained stage 2 through `learner.train`, which
at any budget worth using is the slowest part of the loop by two orders of magnitude. Routed
through §10.7's compiled trainer with a **fixed 2^25 episodes** an iteration — warm-started, so
eight iterations is 2^28 episodes of training in total — and serving at τ = 7 rather than the
untuned 1.0 (§6.9):

| iteration | δ₁ stale | keep drift | peg drift | δ₂ dealer | δ₂ non-dealer | **δ₂ sum** |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | +0.2083 | — | 0.8031 | 0.2558 | 0.1930 | **0.4488** |
| 1 | −1.0896 | 5.41e−1 | 0.5007 | 0.2234 | 0.1568 | 0.3802 |
| 2 | +0.1017 | 5.80e−1 | 0.3147 | 0.2239 | 0.1539 | 0.3778 |
| 3 | −0.2449 | 2.26e−1 | 0.2105 | 0.2094 | 0.1462 | 0.3557 |
| 4 | +0.0093 | 9.88e−2 | 0.1487 | 0.2050 | 0.1458 | 0.3508 |
| 5 | +0.0095 | 9.49e−2 | 0.1239 | 0.2020 | 0.1445 | 0.3465 |
| 6 | +0.0069 | 9.02e−2 | 0.1051 | 0.2012 | 0.1436 | 0.3448 |
| 7 | +0.0032 | 8.91e−2 | 0.1009 | 0.2000 | 0.1423 | **0.3424** |

**25 minutes for the whole loop**, against roughly five hours if stage 2 had been trained
interpreted at this budget.

**Training budget and pricing budget had to be separated**, and that is a trap worth naming.
`estimate_peg_ev` is an interpreted loop filling 1,820x2 cells; handing it the 2^25 training
budget would have run for hours to estimate numbers that settle in a few hundred thousand hands.
`run` now takes `episodes` and `ev_episodes` separately.

##### What it shows, and one thing it cannot

**δ₂ falls monotonically, 0.4488 → 0.3424 — 23.7%.** That is the useful result: the loop is not
merely reaching a fixed point, it is reaching a *better* one, which §4.2's drift diagnostics
cannot tell you and §9.5 warns explicitly not to infer.

**The loop is close to stalled but not converged.** Peg drift contracts steadily — ρ of 0.62,
0.63, 0.67, 0.71, 0.83, 0.85, **0.96** — and lands at 0.1009 against a calibrated noise floor of
0.0783. Keep drift plateaus around 0.089 rather than falling. So it stopped on the iteration
limit with roughly one contraction-length of movement left, not because there was nothing to
resolve.

**δ₁'s stale part goes negative twice**, −1.0896 at iteration 1 and −0.2449 at iteration 3,
before settling to +0.003. `pipeline.run`'s own comments identify that signature: scoring a softer
softmax against a policy that was sharpened at a higher temperature, as τ climbs 1.0 → 2.1. It is
self-correcting here, but a negative "gap" is a measurement artefact rather than a strategy that
beats the oracle, and reading it as progress would be wrong.

**The δ₂ column is not measured on a fixed population, which limits what it proves.** Holdings are
enumerated from `solved.keep_dist`, and that distribution is exactly what stage 1 is changing each
iteration — so the trend blends "the pegging policy improved" with "the population it is scored
against moved". Both directions are plausible contributors and this run cannot separate them. A
clean version would score every iteration against one frozen keep distribution, at the cost of
measuring a gap the loop is not actually optimizing.

## 5. Stage 1 — discard solver

### 5.1 Nodes

One node per (6-card suit rotation, seat) as in v2 — 962,988 × 2. A node stores, for each of
its `C(6,2) = 15` discards:

| field | dtype | shape | meaning |
| --- | --- | --- | --- |
| `discard_pair_index` | int16 | (N, 15) | 169-class id of the discarded pair |
| `keep_hand_ev` | float32 | (N, 15) | expected show points of the 4 kept cards + starter |
| `keep_combo_index` | int16 | (N, 15) | 0..1819, the pegging key for the keep |
| `weight` | int32 | (N,) | how many of the C(52,6) deals map to this rotation |
| `heels_ev` | float32 | (N,) | `2·(4 − jacks)/46`, per node not per discard (§3.0) |
| `flush_keep` | bool | (N, 15) | whether this keep is a 4-card flush (§9.4.3) |
| `discard_weights` | float32 | (N, 15) | the policy — what we are solving for |

Total ≈ 200 MB at float32/int16, which fits in memory. Blocker vectors (N × 169) are *not*
stored; they are rebuilt per chunk (§5.4).

### 5.2 Per-iteration update

For a node held by seat `s`, against opponent distribution `q` (the *other* seat's discard
distribution over the 169 classes):

```
blocker  = pair_counts − (pairs containing one of my 6 cards)      # inclusion/exclusion
q_node   = normalize(q * blocker / pair_counts)                    # opponent's discards, given my blockers
crib_ev  = q_node · CRIB_MATRIX[discard_pair_index]                # 169-vector dot
ev       = keep_hand_ev ± crib_ev ± heels_ev + peg_ev[keep_combo_index, s]
weights  = softmax(ev * temperature)
```

`heels_ev` is broadcast over the 15 discards, so it shifts the node's EV level without
reordering anything (§3.0). It is in the expression rather than added at reporting time so
there is exactly one definition of "the EV of this discard".

`temperature` anneals upward (v2 used `1 + iteration`), so this is logit best response
converging toward a hard argmax. v3 additionally keeps a **running average** of the discard
distribution (fictitious play) rather than using the last iterate, which damps the oscillation
visible in v2's `discard diff` prints.

### 5.3 Hand EV starter correction

`FOUR_CARD_NON_CRIB_SCORE_VECTOR[keep]` is the mean show score over all 48 non-kept cards as
the starter. But the two discards are known to be gone, so the correct denominator is 46:

```
corrected = (48 * table[keep] − score(keep, d1) − score(keep, d2)) / 46
```

Two extra `score()` calls per (node, discard). Cacheable on the 6-card rotation, so it is
computed once at node-build time, not per iteration.

### 5.4 Vectorization

Everything above is a batched numpy op over a chunk of ~4096 nodes:

- blockers: `PAIR_MATRIX_COUNTS[cards_chunk].sum(axis=1)`, then the 15 inclusion/exclusion
  corrections (which are exactly the node's own discard pair indexes) scattered back in;
- crib EV: contract the chunk's `W` against `CRIB_MATRIX` rows.

Both scatter-adds and the contraction have two candidate kernels, and **§10 owns that choice**,
not this section. In particular do not reach for `np.add.at` (§10.3) and benchmark the crib-EV
contraction as a dense GEMM before assuming a gather is cheaper (§10.2).

The arithmetic is ≈ 963k × 15 × 169 ≈ 2.4 GFLOP per iteration in the gather form — seconds in
numpy, versus hours in v2's Python loop. This matters because the outer loop now runs stage 1
repeatedly.

### 5.5 Keep distribution output

```
keep_dist[combo, seat] = Σ_nodes  node.weight · discard_weights[node, d]
                         over discards d whose keep has rank-combo index `combo`

p_flush[combo, seat]   = the same sum restricted to discards where flush_keep is set,
                         divided by keep_dist[combo, seat]
```

both normalized per seat — one scatter-add over the `(N, 15)` arrays, kernel per §10.3.

`p_flush` is the bridge §9.4.3 needs: the learner conditions on a flush signal that `keep_dist`
does not split into separate classes, so stage 1 has to emit the marginal that lets §6.5's deal
sampling and §6.7's belief set that feature consistently. It is one extra float per cell.

### 5.6 Serving a real hand

The solver stores everything in *canonical* space, but every consumer — the bots of §11, the GUI
of §12, the trainer of goal 4 — arrives holding six actual cards and needs an answer about those
actual cards. That round trip is easy to get wrong silently, so it is specified here rather than
left to whoever writes the bot.

```
actual 6 cards → canonicalize → rotation id → discard_weights[node] → map back to actual cards
```

Three requirements fall out:

1. **`get_suit_rotation` must also return the mapping.** v2's version returns only the rotated
   cards and throws the permutation away, which makes the last step impossible. v3 needs
   `rotate(cards) -> (rotated, actual_for_position)` so a canonical discard can be named in
   actual cards. Where the canonicalization has a tie — two suits holding identical rank sets —
   the mapping is ambiguous but the ambiguity is harmless, because the cards it swaps are
   interchangeable for every purpose. It still has to be resolved *deterministically*, or the
   round-trip test below is flaky rather than failing.
2. **The 15 discards are enumerated in exactly one place.** Node construction and serving must
   agree on the order of `combinations(6, 2)`, so it is a shared constant rather than two loops
   that happen to match today. This is the single most likely source of a silent
   wrong-discard bug, and it would not show up in any aggregate metric.
3. **Look up by canonical tuple, not by hand.** Canonicalizing a hand at serve time is
   microseconds; a dict from all C(52,6) six-card combinations to node ids is not worth building
   or storing. The serving map is the 963k-entry canonical dict.

The test that matters: for random hands, canonicalize → pick a discard by canonical index → map
back → confirm the returned cards are a subset of the original hand, and that re-canonicalizing
the remaining four reproduces the node's `keep_combo_index`.

---

## 6. Stage 2 — pegging reinforcement learner

### 6.1 Why not the v2 approach

`version_2/action.py` + `main.py` enumerate the pegging tree exhaustively and concluded
~542M dealer decision nodes; the notes end with *"This is too hard for now... table it over a
week."* v3 does not enumerate. It learns a policy over an **abstraction** of the information
set, by self-play, which is what goal (2) asks for.

### 6.2 Rules module (`src/core/pegging.py`)

New code — v2 has no pegging scorer. Standard rules, one point for go / last card:

- 15 → 2, 31 → 2, pair → 2 / trips → 6 / quad → 12 (trailing run of equal ranks in the
  current count), run of `k ≥ 3` → `k` (longest trailing window that is a gapless set of
  distinct ranks, in any order).
- Runs use **ranks** (J, Q, K are distinct); the count uses **values** (T/J/Q/K = 10).
- Non-dealer leads. On a go, the player who cannot play says go, the opponent keeps playing
  while able, and when neither can play the last player to have played scores 1. A 31 scores
  2 *instead of* the go point. After a reset, the player who did not play last leads.
- The final card of the hand scores 1 (the same rule as the go).

The API is fixed by the tests that were written before it (`tests/test_pegging_scoring.py`):
`score_play(pile_ranks, count=None)` for one card, and a `PeggingHand` state machine exposing
`to_act`, `legal_plays()`, `count`, `pile`, `is_done`, `points[seat]`, and `play(rank)`. Two
details the tests depend on:

- **`play()` advances through gos automatically**, awarding go points and resetting the count
  until it reaches a seat that actually has a legal card. So `to_act` always has a real decision
  and the learner never sees a forced move.
- **`events`** logs `(seat, points, reason)` with `reason` in `{play, go, last_card}`, and
  **`closed_on_thirty_one`** records whether the hand ran out on exactly 31. That pair is what
  makes "a 31 scores 2 *instead of* the last-card point" testable rather than merely asserted.

This module is pure and exhaustively unit-tested against hand-worked sequences; it is the one
place where a rules bug would silently poison every downstream number.

### 6.3 Information-set abstraction

At a decision point the acting player truly knows: their remaining cards, everything played
so far, the count, whose turn it is, and whether a go is pending. The learner's key drops the
full play history (which is what makes the space enormous) and keeps what scoring depends on:

```
key = (seat,                  # 0 non-dealer / 1 dealer
       count,                 # 0..30
       own_remaining_ranks,   # sorted tuple, ≤ 4 ranks
       pile_tail,             # ordered ranks played since the last reset, last 4 kept
       opp_cards_left,        # 0..4
       opp_said_go,           # bool
       opp_flush_bucket)      # coarse P(opponent kept a flush), from our own suits (§9.4.3)
action = rank to play
```

`opp_flush_bucket` is the one place suits enter the play. It is computed from the acting
player's **own** cards — how many of one suit we hold bounds how many are left for the opponent
to have flushed with — so it is legitimately part of our information set, and it sharpens a rank
distribution that `keep_dist` otherwise averages over two quite different populations (§9.4.3).
It must never read the opponent's actual flush status.

Its exact definition is constrained by what abstracted self-play can supply, which is less than a
real hand carries; §6.5 sets out that train/serve mismatch and recommends defining it from own
flush status alone so both sides agree. Keep it to ~3 buckets either way: it multiplies the
tabular state space, and §4.3's episode budget scales with the number of cells to fill.

`pile_tail` of 4 is enough for every scoring rule except a run of 5+ inside one count, which
is rare and only costs us the extra run points, not legality. Dropping the opponent's played
ranks means the learner **cannot infer the opponent's hand** — a real strength loss, and the
first thing to revisit (§9). The abstraction is behind a single `info_key()` function so it
can be swapped without touching the learner.

Decision points are only recorded when there are ≥ 2 *distinct* playable ranks; forced plays
carry no information.

### 6.4 The learner

Self-play, both seats sharing one table (the seat is in the key). Every-visit Monte Carlo
action values:

```
return(decision) = (my points from here to end of hand) − (their points from here to end)
Q[key][action]  ← running mean of return
policy(key)      = softmax(Q[key] * temperature)
```

This deliberately mirrors stage 1's softmax-over-EV update so the two stages anneal the same
way and share diagnostics. The update rule sits behind a `Learner` interface with two
implementations planned:

- `MonteCarloLearner` (above) — the prototype default; simple, warm-startable across outer
  iterations, and adequate for a fixed opponent distribution.
- `RegretMatchingLearner` — outcome-sampling regret matching. Pegging is an
  imperfect-information game, so naive self-play Q-learning converges to a fixed point that is
  not an equilibrium and can cycle. Regret matching is the theoretically right tool and is the
  intended default once the prototype is validated.

Unvisited keys fall back to a hand-written heuristic policy (lead low, avoid leaving 5 /
21-count, take pairs and 15s) so early episodes are not pure noise and so evaluation never
hits an undefined state.

### 6.5 Deal sampling

Per episode: draw a dealer keep and a non-dealer keep independently from `keep_dist[:, seat]`,
reject if any rank's combined count exceeds 4, resample. Then draw each keep's flush flag from
`p_flush[combo, seat]` (§5.5), so the feature §6.3 conditions on has a defined value in self-play.
Each seat derives its `opp_flush_bucket` from its **own** flag, never from the opponent's —
reading the opponent's flag would be precisely the clairvoyant feature §9.4.3 forbids, and it
would look excellent in training while making δ₂ meaningless. Own-flush is nonetheless real
evidence: holding a 4-flush means holding four of one suit, which strongly suppresses an opponent
flush in it. Rank-count feasibility is exactly the right constraint here, since suits are gone
(§9.3.2).

This exposes a **train/serve mismatch worth resolving deliberately**. §6.3 describes the bucket
as a function of the acting player's full suit profile, which a real hand has (the GUI and the
§11 bots hold actual cards) but which abstracted self-play does not — the sampler draws rank
multisets, not suits. A feature that is richer at serve time than at train time is a classic way
to ship a model that underperforms its offline numbers. Two resolutions, and the first is
recommended until measurement says otherwise:

1. **Define the bucket identically in both**, as a coarse function of own flush status only.
   Train and serve agree by construction; the feature is weaker than it could be.
2. Carry a per-seat suit profile through the sampler — stage 1 would emit the marginal over
   profile buckets alongside `p_flush`. Richer, and still a marginal rather than a new class of
   hand, but it is more machinery for a signal that has not yet been shown to move δ₂. This ignores the correlation
between the two hands beyond rank feasibility — acceptable, and worth measuring later against deals
generated by actually dealing 6+6 and running both discard policies (slower, unbiased; a good
validation harness rather than the training path).

### 6.6 Producing `peg_ev`

Run evaluation episodes with the trained policy and accumulate the mean differential per
(keep combo, seat). With 1,820 × 2 cells, rare combos get few samples, so shrink toward the
seat mean:

```
peg_ev[c, s] = (Σ returns[c, s] + k * mean[s]) / (n[c, s] + k)
```

with `k ≈ 50`. This keeps a badly-sampled combo from injecting noise into 963k discard
decisions. Report `min(n)` as a diagnostic — if it is tiny, raise the episode count or widen
the shrinkage.

**Regularized sampling (added at milestone 5; this section was wrong without it).** Sampling
evaluation deals from `keep_dist` alone leaves the keeps the policy avoids with no data at all
— measured, 150 dealer cells and 68 non-dealer cells at zero samples after 300k episodes, with
only ~62% of cells reaching 30. Those cells then fall back to the population mean, which is
exactly backwards: **the EV of a bad keep is what the pegging term needs in order to argue
against keeping it.**

So the *agent's* hand is drawn from a regularized distribution — the union of `keep_dist` and a
uniform — while the **opponent's is drawn from the true prior**. That asymmetry is the whole
point. `peg_ev[c, s]` is conditioned on holding `c`, so widening the distribution our own hand
comes from changes only how often a cell is visited, never what the cell means. Widening both
hands would measure every cell against an opponent nobody would hold, biasing the estimate
rather than re-weighting the sampling.

Two consequences follow, and both are easy to get wrong:

  * **Only the agent's cell is recorded.** The opponent's cell would have been sampled against
    an agent from the regularized distribution rather than the prior, so pooling it in would
    contaminate exactly the common cells that matter most. The seats alternate as agent so both
    halves of the table get covered.
  * **Every aggregate over keeps must be reweighted to `keep_dist`.** The shrinkage target is
    the population mean, not the pooled mean of a regularized sample. §8.4's "the two seats are
    equal and opposite" therefore holds for the population means, approximately, rather than for
    the pooled means, exactly — so its tolerance is derived from the estimator's own standard
    error rather than being a constant. That standard error uses a **pooled** within-cell
    variance, because most cells are seen once or twice and a per-cell variance is undefined
    there; using only the well-sampled cells understates it badly and makes the check far too
    strict.

### 6.7 Measuring the pegging gap: sampled best response

Freezing one seat's mixed strategy turns the other seat's problem into a **single-agent**
decision problem — the opponent becomes a known stochastic environment — so its best response
is exactly computable rather than something that has to be learned. That is what makes δ₂ a
real oracle gap and not another estimate.

> **Resolved (milestone 7).** This section was split across two milestones because the belief
> was built from `keep_dist` and so inherited §9.4.2's blocker defect — mass on opponent hands
> that cannot exist, because the four discarded cards were not modelled — and the policy being
> evaluated was trained on deals from the same sampler, so both sides of the comparison carried
> it. Milestone 6 therefore delivered only the machinery and its structural properties;
> milestone 7 corrected the belief and asked what the number meant.
>
> The answer: **the correction was worth less than the sampling error.** Same policy, same
> hands, belief conditioned on four ranks versus six — non-dealer 0.8594 ± 0.0303 → 0.8173 ±
> 0.0240, dealer 0.8162 ± 0.0319 → 0.8133 ± 0.0293. The defect was real and worth fixing, since
> a sampler that deals impossible hands is a bad foundation; it was not what stood between the
> solver and playing well. `initial_belief` now takes `my_discard` and conditions on all six
> ranks whenever the joint is available.

**Which prior to use, and why it is easy to get wrong.** Three distributions now exist:
`keep_dist` (the real one), the stratified coverage distribution of §6.6, and the training
**What "a hand" counts here.** One hand is a single sampled **keep for the BR seat** — four
ranks, a flush flag and the 169-class we discarded — and nothing else. The opponent is never
drawn: `initial_belief` builds their entire feasible keep distribution, ~2,500 entries, and the
recursion takes an exact expectation over all of it. So every δ₂ in this document is Monte Carlo
over *our own holding only*, and its error bar is the spread across those holdings. "40 hands a
seat" means 80 tree searches, not 80 games; the ladder's "20,000 mirrored deals" (§11) is a
different unit entirely — real deals, dealt and played out twice with the seats swapped.

distribution. δ₂ must use **`keep_dist`** for both the hands it samples and the belief it
carries. Exploitability is what a best responder gains *in real play*, so it has to be weighted
by how often each hand actually occurs; evaluating on the stratified distribution would weight
rare keeps equally with common ones and report a gap for a game nobody plays. The failure is
silent — the number still looks like a gap — so `best_response` takes `keep_dist` directly
rather than accepting a sampler that might already have coverage sampling folded into it.

The same rule applies anywhere an aggregate over keeps is taken: §6.6's shrinkage target is the
`keep_dist`-weighted population mean, not the pooled mean of a stratified sample. Per-cell means
are unaffected, since each cell is conditioned on its own keep.

```
1. sample M hands h for the BR seat from keep_dist[·, seat]   (fixed seeds, reused across k)
2. belief_0(b, f) ∝ keep_dist[b, other] · P(flush flag f | b) · 1[rank counts of b compatible with h]
       where P(f | b) comes from p_flush — the belief carries the flush flag because the policy
       being evaluated conditions on it (§6.3), and a BR that could not see it would be pricing
       a different strategy than the one we play
3. expand the play tree from the root:
       BR-seat node        V = max over legal ranks
       opponent node       V = Σ_b belief(b) · Σ_a σ_opp(a | b, history) · V(child_a)
                           and split the belief by the observed rank via Bayes
4. V_BR(h)  = root value
   V_σ(h)   = the same pass with the max replaced by Σ_a π(a | history) · V(child_a)
5. gap(h)   = V_BR(h) − V_σ(h)     ≥ 0
6. δ₂(seat) = mean over the M sampled hands, with its standard error
```

Because `h ~ keep_dist`, step 6 is a plain Monte-Carlo mean of a bounded non-negative quantity,
so the prior weighting is already in the sampling and the only error is over hands — no
per-decision variance, and a reportable standard error.

**The one thing that must not be got wrong: the max belongs at the BR seat's information set,
not at the (h, b) pair.** Taking the max after conditioning on the opponent's actual hand
computes the *clairvoyant* gap — what you could gain if you could see their cards. That is an
upper bound which folds in the irreducible cost of imperfect information, is typically several
times the true exploitability, and would drive the tolerance schedule badly. The belief-carrying
formulation above maxes over decisions indexed by what the BR seat actually knows, which is the
real best response. Computing both once is worthwhile — they sandwich the truth (§4.2) — but
only the belief version should be scheduled on.

**Tractability.** The belief collapse is not a hope — it is countable. Every card the opponent
plays is a *hard* constraint: only rank multisets containing it survive. Of the 1,820 multisets,
those containing a given rank number `C(15,3) = 455`; adding a second distinct observed rank
leaves `C(14,2) = 91`, then `13`, then `1`. So across their four cards the support falls

```
1820  →  455  →  91  →  13  →  1
```

(that chain is for distinct observed ranks; a repeated rank constrains differently but no less).
Belief work is therefore concentrated almost entirely in the first two plies, and pruning entries
below a threshold — carrying the truncated mass as an explicit error term rather than silently
renormalizing — costs little after that.

**The cost is real, and now measured (milestone 6).** The estimate below was close: against a
trained policy on the real prior, **620k nodes and 6.1 s per hand** at `prune = 1e-4`, single
core. At M = 200 hands × 2 seats that is ~40 minutes per full δ₂ evaluation.

**But pruning turns out not to be the free lever this section assumed.** It does not merely
trade accuracy for speed — it moves δ₂ in a known direction. Dropping low-probability opponent
hands leaves the best responder optimizing against a narrower belief than reality, so it looks
better informed than it is and `V_BR` comes out too high:

| prune | nodes/hand | s/hand (before caching) | s/hand (after) | δ₂ |
| --- | --- | --- | --- | --- |
| 1e-4 | 620k | 6.1 | **3.0** | 0.787 |
| 1e-3 | 290k | 2.2 | **1.2** | 0.843 |
| 1e-2 | 51k | 0.37 | — | 1.168 |
| 3e-2 | 4.3k | 0.05 | — | 2.036 |

So **`prune ≤ 1e-3`**, which buys a 2.8x speedup for a ~7% inflation and, with the caching
below, puts a δ₂ evaluation at roughly **8 minutes** (200 hands x 2 seats). Above that the number stops meaning anything. The original estimate of
~10⁶ node visits per hand stands; what does not stand is lever 1 below as a way of escaping it.

Three levers were proposed; **measurement kept one and a half of them**:

1. ✅ run it **every few outer iterations**, not every one, with the cheap one-step gap covering
   the gaps between — this alone makes the cadence affordable;
2. ❌ **memoize whole subtrees** on `(position, belief signature)`. Implemented and removed: it
   came out 6–11% *slower* at every belief-width threshold. Nodes are visited 1.99 times each so
   the saving looks like ~50%, but the states that repeat are the ones with a narrow belief —
   and a narrow belief means the support has already collapsed, so the subtree below it is
   small. Each saving is tiny while the key cost is constant.
   ✅ What *did* pay, 2x, is caching what repeats **within** a node rather than whole subtrees:
   the policy's answer per information set (~40% of the search, and many distinct opponent
   combos collapse onto one information set — 376k nodes hold only 84k of them), plus
   `their_remaining` (98% hit rate) and `score_pile` (90%).
3. ✅ drop M and report the wider standard error honestly, or move the kernel to numba/torch
   (§10.4) — this is exactly the irreducibly recursive workload that section describes.

If none of that is enough, the fallback is the one-step gap plus a periodic clairvoyant bound;
that pair still brackets δ₂ (§4.2), just more loosely.

**It pays for itself twice.** The BR policy computed here is a policy-improvement operator, not
just a diagnostic — it can be fed back as a training target, which is a double-oracle step and
the cleanest upgrade path from Monte Carlo to something with an actual equilibrium guarantee
(§6.4). The same tree machinery also serves the richer information-set abstraction of §9.1,
since it is already carrying the belief that the abstraction currently throws away.

#### 6.7.1 Revisiting the belief pruning threshold

`PRUNE` drops opponent hands whose posterior share falls below it. It was set at **1e-4** when a
single hand cost seconds, and never revisited; §10.7 and §10.8 have since made the search fast
enough that the trade can simply be measured rather than assumed.

It is worth seeing why 1e-4 was not obviously safe. A root belief holds around 2,500 hands, so
the *mean* share is 4e-4 — the threshold sat a quarter of the way **below the average entry**,
not out in a tail. Swept on the champion table served at τ = 7, 40 hands a seat:

| prune | δ₂ | nodes | truncated mass | seconds |
| --- | --- | --- | --- | --- |
| **1e-4** (old) | +0.2524 | 1,607,429 | 9.71 | 30 |
| 3e-5 | +0.2502 | 1,940,257 | 2.82 | 37 |
| **1e-5** (now) | +0.2497 | 2,021,715 | 0.90 | 39 |
| 3e-6 | +0.2496 | 2,465,294 | 0.25 | 43 |
| 1e-6 | +0.2496 | 2,585,231 | 0.08 | 45 |
| none | **+0.2496** | 3,319,146 | 0 | 64 |

**The old threshold cost +0.0028 of accuracy and the whole thing converges by 1e-5.** Tightening
to 1e-5 leaves +0.0001 for 30% more time, which is now cheap; going all the way to no pruning
doubles the cost to buy another 0.0001. `PRUNE` is therefore **1e-5**.

**The bias is policy-dependent, as §6.8.3 warned, but bounded.** Measured as (δ₂ at 1e-4) minus
(δ₂ unpruned): **+0.0007 at τ=1, +0.0028 at τ=7, +0.0009 at τ=50.** It peaks in the middle, where
the policy is sharp enough to push many belief branches to small shares but not so sharp that
they round to zero. Every δ₂ recorded before this change carries up to +0.003 — worth knowing
when quoting a number to three decimals, and nowhere near enough to reorder a comparison, since
the differences those numbers were used to establish run from 0.04 to 0.4.

**It does not buy a better strategy, which was the actual question.** Solving the opening
(§6.9.2) with the tighter threshold moved the result by 0.0002:

| solve run at | resulting δ₂, measured unpruned | time |
| --- | --- | --- |
| prune 1e-4 | +0.1199 | 234 s |
| prune 1e-5 | +0.1197 | 305 s |

So the niche opponent hands the old threshold discarded carried enough probability to shift the
*measurement* by a thousandth and not enough to change **which action is best** anywhere it
mattered. That is consistent with §10.8 from the other direction, where loosening the threshold
twenty-fold still left the collected gradient 0.989 cosine aligned: this search is far more
robust in its argmax than in its value.

##### Checked against no pruning at all

The sweep above compares thresholds to each other. Measured against **`prune = 0`** — every belief
entry kept — on a 2^30 τ=7 table over the 150 likeliest holdings a seat:

| prune | dealer | non-dealer | sum | against exact | truncated mass | minutes |
| --- | --- | --- | --- | --- | --- | --- |
| **none** | +0.1913 | +0.1408 | **+0.3321** | — | 0 | 3.8 |
| 1e-6 | +0.1913 | +0.1408 | +0.3321 | +0.0000 | 0.24 | 2.5 |
| **1e-5** (shipped) | +0.1914 | +0.1408 | +0.3322 | **+0.0001** | 2.79 | 2.2 |
| 1e-4 (previous) | +0.1932 | +0.1411 | +0.3343 | +0.0022 | 30.6 | 1.7 |
| 1e-3 (solve passes) | +0.2354 | +0.1535 | +0.3888 | **+0.0567** | 297 | 0.9 |

**The shipped threshold costs one ten-thousandth of a point.** The previous 1e-4 cost 0.0022, and
the loose 1e-3 used for *solve* passes costs 0.057 — which is why §6.9.6 insists a solve-pass δ₂
is never quoted as exploitability.

For scale, two independently seeded 2^30 τ=7 tables differ by 0.0032 on the same population.
**Seed-to-seed variation is thirty times the measurement bias at 1e-5**, so the threshold has
stopped being a meaningful source of error in anything reported here.

**No pruning at all does not scale, and the reason is structural.** The same measurement over the
full 2,535-holding enumeration had to be abandoned: with nothing dropped the belief never
narrows, so every node carries ~2,500 entries, and the run reached 18 GB of compressed memory
with cores idling. Pruning is not only an optimization — some of it is what makes the search
terminate in bounded memory at all.

One claim that did **not** survive contact: pruning is often described as biasing δ₂ upward, and
it does in aggregate, but not hand by hand. A test asserting the direction failed on a hand where
the pruned answer came out 8e-8 *lower* — dropping a belief entry moves both `V_BR` and
`V_policy`, and which moves further is a property of the position.

### 6.8 Experimental feature engineering

Whether a tabular learner over a hand-designed abstraction beats a model that learns its own
representation from a raw encoding is genuinely open here, and the answer depends on a sample
budget that §4.3 shows is expensive. So this section defines the **candidates and the protocol
for deciding between them**, not a conclusion.

`info_key()` (§6.3) generalizes to `features(state, action) -> vector`, with the tabular key as
the degenerate one-hot case. That keeps one learner interface across every model class below.

#### 6.8.0 The measured case for leaving the table

The bake-off was framed as genuinely open. One measurement narrows it: **the tabular abstraction
cannot be brought to adequate per-cell support by spending episodes.**

Over the trained policy's 405k keys and 989k (key, action) cells, the median cell rests on **one**
real observation and 94.7% rest on five or fewer. That is not a training shortfall to be fixed by
running longer. Training a fresh policy and watching the table grow, the number of distinct cells
scales as **E^0.67** in episodes — sublinear, so support does improve, but only as E^0.33:

| episodes | observations per cell |
| --- | --- |
| 700 thousand | 2.4 |
| 7 million | 5.3 |
| 70 million | 11.3 |
| 700 million | 24.4 |

Reaching ~30 observations a cell needs roughly **1.3 billion episodes, about 31 hours on one
core** — and that is for the information set *as it stands*. Widening it to carry play history,
which §9.4.4 lists as the largest remaining approximation, multiplies the state space and makes
the arithmetic strictly worse. Play history is only affordable *because* a model generalizes;
the two changes are one change.

**Slow is not stuck, and an earlier draft of this section conflated them.** Swept over three
orders of magnitude, with 40 evaluation hands a seat so the error bars are ±0.02:

| episodes | keys | cells | δ₂ | memory |
| --- | --- | --- | --- | --- |
| 5,000 | 17,127 | 19,558 | +0.906 | 0.2 GB |
| 20,000 | 51,967 | 62,712 | +0.884 | 0.2 GB |
| 80,000 | 142,105 | 180,887 | +0.850 | 0.5 GB |
| 320,000 | 353,416 | 472,724 | +0.807 | 1.0 GB |
| 1,280,000 | 776,183 | 1,105,822 | +0.761 | 1.9 GB |
| 5,120,000 | 1,490,849 | 2,260,932 | **+0.715** | 3.6 GB |

δ₂ falls by a steady **−0.046 per quadrupling** and is *still falling* at five million episodes;
the increments are not shrinking. Earlier five-hand measurements suggested a plateau near 0.81
and that was noise, not convergence. The relationship is log-linear —
`δ₂ ≈ 0.906 − 0.046 · log₄(E/5000)` — which extrapolates to roughly **3 billion episodes to
reach δ₂ = 0.5**, about 54 hours of training at the measured 17,100 episodes a second, and far
past the memory the table would need by then. So the tabular route is bounded by cost rather
than by its abstraction, and every learned model in §6.8.06 is being compared against a baseline
that has not stopped improving.

**But generalization does not remove the uncertainty — it hides it.** A tabular cell wears its
support on its sleeve, which is what lets §12.3 refuse to call a difference an error when it is
smaller than the noise in it. A network returns a confident-looking float everywhere, including
in regions it has never seen. Swapping the model without replacing that signal would not fix the
thin-evidence verdicts; it would stop reporting them, which is worse for a trainer than the
problem it replaced. So a candidate model owes an uncertainty estimate as well as a value —
an ensemble, a variance head, or a coverage estimate over the input.

The model-agnostic alternative is to stop asking the policy how sure it is and **measure it**:
freeze the weights and, for the decision under review, roll the frozen policy out from that exact
position. Prototyped on a position whose stored Q had *zero* real observations, 2,000 rollouts an
action took 257 ms and returned a standard error of **0.04** against a nominal 3.25 — and the
stored prior had ranked the wrong card, by 4.9 points. That path gives an empirical error bar
whatever produced the value, which is exactly what `ValuedPolicy.support` is a poor substitute
for. It costs about 50 ms a decision to get inside the noise floor, so it belongs to §12.2's
"deep analysis" tier: affordable per decision, not for corpus sweeps.

Two caveats on that prototype. It held the opponent's real cards fixed, which makes it
clairvoyant; an honest version draws their holding from §6.7's belief, which raises the spread
from 2.24 to nearer 3.11 and so roughly doubles the rollouts needed. And it measures the value of
the *frozen policy*, not of optimal play — the right quantity for a trainer, and the same
quantity the stored Q holds, just estimated properly.

#### 6.8.05 Scoping the on-demand valuation

The rollout idea (§6.8.0) turns out to be mostly *already built*, and the exact version is
cheaper than expected. §6.7's `BeliefTree.value` computes the expected value of a position under
a belief over the opponent's holding **exactly**, by enumeration — no sampling error at all, so
no `RETURN_SIGMA` and no evidence test. Measured cost against the trained policy:

| position | belief size | nodes | time |
| --- | --- | --- | --- |
| non-dealer's opening lead (4 mine, 0 seen) | 2,528 | 525k | **3,900 ms** |
| dealer's first reply (4 mine, 1 seen) | ~700 | — | **355 ms** |
| 3 cards left | 674 | 12k | **164 ms** |
| 2 cards left | 146 | 431 | **4 ms** |
| 1 card left | 20 | 17 | **<1 ms** |

Cost falls roughly 24x per card played, because the belief narrows by Bayes as fast as the tree
shrinks. **Exact evaluation is interactive from the second decision onward.**

The one expensive case is the opening lead — and it is exactly the case that is *enumerable*. At
the lead the position is fully described by `(keep combo, seat)`, which is `peg_ev`'s own index:
1,820 x 2 = 3,640 positions. `peg_ev` already stores the value at that root; what review wants is
the per-action breakdown, a `lead_ev[1820, 2, 13]` table built once per model for roughly four
single-core hours on the same pipeline. So the hard case is precomputed and the easy cases are
computed on demand, and rollouts are not needed for the tabular policy at all.

**What actually has to be built**, in order of size:

1. `position_from_history(my_cards, my_discard, plays) -> (Position, belief)`. The only genuinely
   new logic. Descending mid-hand means replaying the observed plays through the same Bayes
   update `_their_node` already performs internally; it is that update, lifted out of the
   descent so a caller can arrive at an arbitrary position.
2. Per-action values. `_our_node` already computes every child's value and then takes the max —
   the vector review wants is computed and discarded. Surfacing it is a public
   `action_values(position, belief, seat)` over the existing loop.
3. A valuer interface so `PeggingAdvisor` can take either the fast table or the exact tree,
   which is what §12.2's "fast advice while playing, deep analysis on demand" already promised.
4. The `lead_ev` table and its builder, mirroring `evaluate.py`'s `peg_ev` pipeline.
5. Wiring: a "analyse this properly" control in the GUI, and the same path for `Profile.replay`.

**Three things to decide rather than assume.** The tree's max at our nodes prices a move against
*best continuation*; averaging under the policy instead would price it against *how we would
actually have continued*. They are different questions and one flag apart, and the trainer
probably wants the former. The tree prunes low-probability belief mass (`PRUNE`), which is right
for δ₂ over many hands and wrong for a single decision under a microscope — it already tracks the
`truncated` mass, so review can either set `prune=0` or report it. And the tree assumes the
opponent follows `policy`, which is exactly true when reviewing a human's game against the bot.

**Rollouts remain the fallback, not the plan.** A candidate model from §6.8.2 evaluates its
distribution per node, where the tabular policy does a dict lookup behind a cache; if that makes
the tree too slow, the rollout path gives an empirical error bar for any model. Keeping the
valuer interface (3) model-agnostic is what preserves that option.

#### 6.8.06 First results

Run with `stage2_pegging/bakeoff.py`, on shared deals (seed 11), 5 evaluation hands a seat.

**δ₂ against episodes.** Lower is less exploitable.

| model | 5k | 25k | 100k | size |
| --- | --- | --- | --- | --- |
| tabular | +0.876 | +0.821 | +0.814 | 165,740 keys |
| linear | +1.237 | +1.237 | +1.229 | 45 weights |
| mlp | +1.386 | +1.221 | +1.111 | 3,054 weights |

The classes cross, which is why §6.8.3 asks for curves. The linear model is **flat to three
decimal places over a twentyfold increase in data** — a representational ceiling, not a
sample-size limit. The MLP starts *worse* than it, passes it between 5k and 25k, and is still
descending at 100k. The tabular policy beats both throughout.

That refutes §6.8.2's stated prior, but precisely: the prior was about *sample efficiency*, and
the linear model is sample-efficient exactly as predicted — it reaches its ceiling inside 5,000
episodes. What the prior got wrong is that the ceiling would be low enough to matter.

**Per-rank identity does not pay at this budget.** Every other feature is an aggregate, so a
natural suspicion is that the vector cannot express rules about *specific* cards. Three 5x13
blocks were added to test it — one-hot per rank over how many there are — split so the ablation
could price each: cards I have played (blockers I already knew), cards they have played
(blockers *and* evidence), and what I would still hold.

| addition | δ₂ | Δ | params | train |
| --- | --- | --- | --- | --- |
| base | +1.062 ± 0.056 | — | 3,054 | 23 s |
| + `cards_played_mine` | +1.108 ± 0.069 | +0.046 | 7,279 | 82 s |
| + `cards_played_theirs` | +1.103 ± 0.065 | +0.041 | 7,279 | 82 s |
| + `cards_keep` | +1.112 ± 0.061 | +0.050 | 7,279 | 82 s |
| + all three | +1.146 ± 0.058 | +0.084 | 15,729 | 134 s |

All four are slightly *worse*, and all three together are worst. No single row clears its own
error bar, but four rows agreeing on the sign is itself the finding, and it fits what the
capacity sweep showed independently: held-out variance explained peaks at 64 hidden units
(25.6%) and *falls* by 1,024 (21.7%), so the model is data-limited rather than capacity-limited
at 100,000 episodes. Adding 195 sparse binary inputs to a data-limited model costs more in
diluted signal than the identity is worth.

There is also a reason to expect little: **in pegging, a card's behaviour is almost entirely its
pip value and its adjacency to other ranks**, and both are already encoded. Rank identity beyond
that — that a card is specifically a jack — pays in the *show*, through nobs and the flush, not
in the play. The blocks are kept and left off by default; the honest reading is that they do not
earn their place at this budget with this architecture, not that per-rank identity is useless.

**Leave-one-out ablation**, run against both model classes:

| feature set | linear, 25k | Δ | mlp, 100k | Δ |
| --- | --- | --- | --- | --- |
| all | +1.306 | — | +1.062 | — |
| without `count` | +1.483 | +0.177 | +1.346 | **+0.284** |
| without `inference` | +1.419 | +0.113 | +1.331 | **+0.269** |
| without `shape` | +1.305 | −0.001 | +1.082 | +0.020 |
| without `situational` | +1.304 | −0.002 | +1.084 | +0.022 |
| all + `prior` | +1.275 | −0.031 | **+0.966** | **−0.096** |

Standard errors are ±0.09 on the linear rows and ±0.05 on the MLP ones.

**`shape` and `situational` are dead on both** — 19 of 45 columns, contributing nothing either
model can use. §6.8.3's discipline says delete them, and two independent model classes agreeing
is as much evidence as this experiment can produce.

**Running the ablation twice was the point.** Against the linear model, `inference` looked
marginal (+0.113, about one standard error) and the discard prior looked worthless (−0.031, well
inside the noise, for twenty times the training cost). Against a model with capacity to spare
both roughly double: `inference` becomes the joint-largest contributor and the prior turns into
the best non-tabular result in the table. "Does not help a model that is already at its ceiling"
is not "does not help", and an ablation run only against the cheapest model class would have
deleted the most principled feature in §6.8.1a.

The prior's −0.096 is still only about 1.3 standard errors, so it is a direction rather than a
finding; it costs 14x the training time (331 s against 23 s). The honest reading is that it is
worth keeping and worth measuring again with more hands, not that it is established.

#### 6.8.07 Can the prior be improved? Predicting well is not playing well

The table's prior is what it believes about a cell before any data arrives, and 44% of real
decisions land on a cell that never gets any (§12.3) — so the prior is most of what a finished
table says, not a detail of early training. That makes it worth asking whether `simple` can be
beaten.

**As a regression it looks easy, but the first measurement was contaminated.** Train the table
to a million episodes, then predict its action values from §6.8.1a's features. Held-out cells
with at least twenty real observations, heuristics affinely recalibrated first since they are
scored in rough point units rather than points of pegging differential:

| predictor | MSE | variance explained | correlation with Q |
| --- | --- | --- | --- |
| predict the mean | 2.457 | 0.0% | — |
| `greedy`, recalibrated | 1.839 | 25.1% | 0.501 |
| `simple`, recalibrated | 1.778 | 27.6% | 0.526 |
| linear on features | 0.592 | 75.9% | 0.871 |
| MLP, 16 hidden | 0.247 | 89.9% | 0.949 |
| MLP, 64 hidden | 0.165 | 93.3% | 0.966 |
| MLP, 256 hidden | **0.131** | **94.7%** | 0.973 |

Capacity appears to pay here where it did not in §6.8.06 — but the split was by *position*, and
the same information set recurs across episodes with identical features, so train and test shared
keys. A model with capacity to memorize was being scored on cells it had trained on. Splitting by
key instead (§6.8.08) collapses the MLP's advantage entirely. The genuine part of the difference
stands: fitting *returns* saturates near 25% because three quarters of that variance is the
opponent's hidden cards, while fitting a converged table's *means* has the noise averaged out.

**As a prior, it fails.** Handing the trained MLP to a fresh table as its prior makes the table
worse at every budget:

| episodes | `simple` prior | MLP prior |
| --- | --- | --- |
| 5,000 | +0.906 | +0.995 |
| 20,000 | +0.884 | +0.983 |
| 80,000 | +0.850 | +0.949 |
| 320,000 | **+0.807** | +0.891 |

The MLP alone measures δ₂ +0.996 against `simple`'s +0.888. **It predicts the converged table's
values with 94.7% accuracy and plays worse than the heuristic it beat on every regression
metric**, and the table inherits the playing, not the predicting.

Two reasons, and the second is a mistake in the experiment worth keeping written down.

* δ₂ depends on the *argmax within a position*, not on absolute accuracy. Most of the explained
  variance is easy structure — a play that scores two points now is easy to predict and easy to
  choose. Exploitability lives in the close decisions, which are the residual.
* The regression was measured on cells with **at least twenty observations**, a filter added to
  stop the heuristic predicting itself, since an unvisited cell's value *is* the prior. But that
  same filter selects the cells where the prior does not matter. It measured fit on the
  frequently-visited population and then applied the conclusion to the unvisited one.

The useful conclusion is narrower than the table suggests, and §6.8.08 measures it properly.

#### 6.8.08 The same question, asked where a prior is actually used

An unvisited cell has no ground truth — its action value *is* the prior — which is why §6.8.07
filtered to well-visited cells and thereby measured fit on the one population where the prior
does not matter.

The way out is that "unvisited" is relative to a budget. Train a **small** table (50,000
episodes) and a **large** one (3,000,000, 1.18M keys) on the same sampler. Cells the small table
never saw, but which the large table has twenty or more real observations for, are the unvisited
population *with* ground truth. Predictors are fitted only on what the small table saw — all a
prior designer could ever have — and judged on what it did not. The train/test split is by
**key**, not by position, or a model that memorizes scores perfectly on cells it trained on.

Two metrics, because they disagree: MSE, which a regression optimizes, and **argmax agreement**,
how often the predictor picks the card the converged table picks. δ₂ depends on the choice within
a position, not on absolute accuracy.

| predictor | visited MSE | var | **argmax** | unvisited MSE | var | **argmax** |
| --- | --- | --- | --- | --- | --- | --- |
| `greedy` | 1.655 | −1% | 47% | 1.739 | −5% | 41% |
| `simple` | 1.492 | 9% | 51% | 1.528 | 7% | **54%** |
| linear | 0.178 | 89% | **69%** | 0.655 | 60% | 47% |
| MLP, 64 hidden | 740 | — | 66% | 73,920 | — | 38% |

Three findings, on 4,018 unvisited positions, where a proportion carries about ±0.8%.

**`simple` is the best predictor of the converged choice on the cells that matter** — 54%
against the linear model's 47% and the MLP's 38%. That is roughly nine standard errors, and it
explains §6.8.07's bootstrap failure exactly: the table seeded with an MLP played worse because
the MLP chooses worse in precisely the states a prior governs.

**MSE and choice quality genuinely diverge.** The linear model explains 60% of the variance on
unvisited cells — real generalization, five times the heuristic's — and still picks the worse
card more often. Fitting the *level* of a value function is not the same as ordering the options
within a position, and only the second is what a policy does.

**The MLP does not generalize out of distribution at all.** Its MSE is 740 on held-out visited
keys and 73,920 on unvisited ones: running standardization plus an unbounded linear skip
extrapolates without limit on inputs outside the training range. Its *ranking* survives better
than its magnitudes (66% argmax on visited), which is why this never showed up in §6.8.06's δ₂
curves — a softmax over wrong-by-thousands values still ranks. Any future use of this model class
as a prior, or anywhere its magnitudes are read rather than compared, needs bounded outputs.

#### 6.8.085 How large is the search for a fixed keep?

If the states reachable from one four-card keep were few enough to enumerate, the tabular
policy's dict — a million hashed frozen dataclasses — could become an array. Measured by
exhaustive search over all feasible opponent hands:

| keep | pip total | positions | our information sets |
| --- | --- | --- | --- |
| `A234` | 10 | 186,124 | **32,016** |
| `2345` | 14 | 164,403 | 20,895 |
| `A23K` | 16 | 230,936 | 15,453 |
| `3456` | 18 | 143,636 | 10,874 |
| `AA22` | 6 | 48,672 | 10,042 |
| `4567` | 22 | 105,429 | 4,521 |
| `A5TK` | 26 | 103,313 | 2,025 |
| `AAAA` | 4 | 6,843 | 1,405 |
| `789T` | 34 | 53,727 | 712 |
| `5TJQ` | 35 | 58,902 | 674 |
| `TJQK` | 40 | 42,267 | 395 |
| `5555` | 20 | 5,714 | 303 |
| `KKKK` | 40 | 3,375 | **41** |

**The spread is about 800x**, and an early measurement that sampled only the three most *common*
keeps put it at "about 700" — the common keeps are ten-card heavy, which is the cheap end of the
range. Frequency and difficulty are anticorrelated here, so sampling by frequency understates
the problem badly.

Two drivers, and they are not the same one. **Pip total** dominates: low cards fit under
thirty-one, so sequences run longer and more distinct piles are reachable — `A234` at ten pips
reaches 32,016 information sets against `KKKK`'s 41 at forty. **Repeated ranks** collapse it
independently: `5555` reaches 303 despite twenty pips, and `AAAA` only 1,405 despite the lowest
pip total in the deck, because identical cards make orderings indistinguishable.

For the array idea this is the awkward answer: per keep it is enumerable — even the worst case
fits comfortably — but a scheme sized for the common case would be fifty times too small for
`A234`, so it needs to be variable-sized per keep.

Grouping training episodes by the agent's keep, to shrink the dict's working set, was measured
separately at **1.04–1.06x**. The locality is real but the lookup was never the bottleneck.

#### 6.8.09 The prior race, on the metric that decides it

Argmax agreement is a crude test, and the objection is fair: the solver samples from a softmax,
so a prior that spreads its mass correctly over several near-equal moves is doing its job even
when its top choice differs. The measurement that settles the question is δ₂ convergence.

Four priors, one fresh table each, identical deals and seeds. The linear and MLP priors are
fitted by least squares to a **converged** table's action values (2M episodes, 972k keys), so
this is not a cold-start recipe — it asks the question directly: given a good prior, does the
table get there faster?

| prior | 0 eps | 5,000 | 20,000 | 80,000 | 320,000 |
| --- | --- | --- | --- | --- | --- |
| `greedy` | +1.010 | +0.997 | +0.970 | +0.936 | +0.873 |
| **`simple`** | **+0.894** | +0.899 | **+0.883** | **+0.850** | **+0.807** |
| linear fit | +1.092 | +1.082 | +1.062 | +0.999 | +0.898 |
| MLP fit | +0.922 | +0.943 | +0.930 | +0.902 | +0.859 |

`simple` leads at every budget, and **the ordering set at zero episodes persists throughout** —
no prior converges *faster*, they converge in parallel from different starting points. The spread
narrows from 0.198 to 0.091 across the sweep, which is the prior mattering less as data arrives,
exactly as it should, and it has not closed by 320,000 episodes.

Checked again on the softmax itself rather than the argmax, over unvisited positions:

| prior | KL(table ‖ prior) | top-2 mass error |
| --- | --- | --- |
| `simple` | **0.044** | **0.029** |
| linear | 0.067 | 0.033 |
| MLP | 2.178 | 0.062 |

So the objection is answered on its own terms: the linear model is *not* better at spacing the
good moves, it is about 50% worse by KL, and the MLP is not close. Four metrics — argmax, KL,
top-2 mass, and δ₂ at five budgets — agree.

One result does move. Fitting to a converged table produces a better *policy* than reinforcement
learning on returns does: the fitted MLP opens at +0.922 where the RL-trained one measured
+0.996. Distillation beats direct learning for this model class. It still does not beat thirty
lines of cribbage.

The honest summary of all three sections: a fitted model is a better *description* of a converged
table on the states it has seen, which is worth having for compression or for review. The
hand-written heuristic remains the better *prior*, and it is better exactly where a prior is
used — which is the part of the state space nothing has data for.

#### 6.8.1 Candidate features

**A. Count reachability** — state × hand interactions, where the scoring actually lives. The
general form is *how many subsets of my remaining cards sum to `15 − count` or `31 − count`*;
"sums to 11 or 15" is that specialized to the counts that actually occur, since 15 and 31 are
the only scoring totals and 31 − 20 = 11 is where hands stall after two ten-cards.

- can I reach 15 / 31 right now, and with how many distinct cards
- distance to 15 and to 31 from the current count
- number of legal plays (cards with `value ≤ 31 − count`)
- **the count I leave the opponent**, bucketed by danger. Leaving 5 or 21 hands them a 15 or a
  31 to any of the 16 ten-cards; leaving 0–4 is cheap. This one feature encodes most of what
  "don't lead a 5" and "don't leave 21" mean.

**B. Hand shape** — my remaining cards, count-independent:

- rank histogram summaries: number of 5s, number of ten-cards, number of aces and deuces (the
  escape cards that let you keep playing near 31)
- pair potential: do I hold a pair — playing into a pairs-royal is a different risk from playing
  a singleton
- run potential: pairs of my cards adjacent or within a gap of 2, and the longest near-run
- value spread (min / max / mean) — low, flexible cards are worth more as the count climbs

**C. Opponent inference** — the highest-value group, because §9.4.4 names the dropped play
history as the biggest strength loss, and features are far cheaper than widening the tabular key:

- a summary of the ranks the opponent has played (ten-cards shown, whether a 5 has appeared)
- **whether and at what count the opponent has passed.** A go is the single most informative
  event in pegging — it bounds every card they hold — and the current key keeps only a boolean
  for the *current* count, discarding it at every reset
- `opp_flush_bucket` (§9.4.3)
- opponent cards remaining

**D. Positional**: seat, cards left, whether this is the last count of the hand.

#### 6.8.1a Enumerated candidates, with provenance

Drawn from three places: `HEURISTIC_NOTES` in `stage2_pegging/policy.py` (refinements the
`simple` heuristic knowingly omits), the groups above, and Michael Schell's Cribbage Forum —
the Royal Cribbage 3.1 review linked in §14, plus the *Card frequency*, *Leading a 5* and
*Defending against a two-on-one* articles it links to. Numbered so the bake-off can refer to
them, and marked **[E]** where the feature is exactly computable from information we already
hold rather than estimated.

*Count and reachability*

1. Can I reach 15 or 31 now, and with how many distinct cards. **[E]**
2. Distance to 15 and to 31; number of legal plays. **[E]**
3. The count I leave, bucketed by danger (5 and 21 hand a ten-card two points). **[E]**
4. **The safe band.** No single card scores on the count alone from 15 to 20, and 20 is the top
   of it — the highest count from which 31 is unreachable, needing an 11. `simple` penalizes the
   danger counts and rewards this not at all. **[E]** *(HEURISTIC_NOTES 1)*
5. **Graded go pressure**: above ~26 the odds of winning the go improve the closer to 31 you
   get; `simple` applies one flat bonus. **[E]** *(HEURISTIC_NOTES 2)*
6. **Magic eleven**: a subset of my remaining cards summing to 11, which is what lets me take 31
   after two ten-cards. Royal Cribbage preferred `2-2-6-7` over a hand worth more in the show
   for exactly this. **[E]** *(review)*

*Hand shape*

7. Rank histogram summaries: 5s, ten-cards, aces and deuces (the escape cards near 31). **[E]**
8. Pair held — playing into a pairs-royal is a different risk from playing a singleton. **[E]**
9. Run potential by spacing: adjacent ranks give two completing replies, a gap of 2 gives one,
   so adjacency is worth about twice a gap. **[E]** *(HEURISTIC_NOTES 3)*
10. Value spread (min / max / mean) — low flexible cards gain value as the count climbs. **[E]**
11. **Run-vulnerability of a rank**: runs do not wrap, so A and K sit in one three-run each while
    middle ranks sit in three. This is why leading the 10 from `5-5-10-Q` and saving the more
    run-proof Q beats the natural Q lead. **[E]** *(review; Card frequency)*
12. **Trap holdings**: pairs and near-pairs that punish a specific opponent rank — `4-6-6` is a
    five-trap worth five guaranteed points against `5-x-x-x`. Expressible as, for each opponent
    rank, the points I collect if they hold it. **[E]** *(review)*

*Opponent inference*

13. Ranks the opponent has shown; whether a 5 has appeared. **[E]**
14. **The go bound.** A go at count c proves they hold nothing of value ≤ 31 − c. That is a hard
    constraint on their whole hand, not the boolean the current key keeps and throws away at
    each reset — the single most informative event in pegging. **[E]** *(§6.8.1 C; Defending
    against a two-on-one turns it into concrete play)*
15. **Per-rank holding probability, seat-conditioned.** Measured card frequencies differ sharply
    by seat: pone holds a 5 about 38.5% of the time against the dealer's 28.2%, and a king 13.4%
    against 27.0%. We can do better than the published tables — `keep_dist` with the blocker
    correction gives this *exactly*, conditioned on our own six cards. It is the principled
    replacement for the heuristics' fixed "sixteen ten-cards punish leaving a 5". **[E]**
    *(Card frequency; HEURISTIC_NOTES 4)*
16. **Trap exposure of each candidate**: how many two-card opponent holdings make a 15 with the
    card I am about to play. This is why the lower card goes first when forced into an early go —
    an ace gives up a fifteen to `7-7`, `6-8`, `5-9` or `4-x`, a four only to `5-6`. **[E]**
    *(Defending against a two-on-one)*
17. **Retaliation**: if this play lets them score, do I hold an answer? Royal Cribbage prefers
    the 6 to the 5 partly because a 7 reply for fifteen can then be met with the 5 for a
    twenty-three. **[E]** *(review)*
18. `opp_flush_bucket` (§9.4.3), and opponent cards remaining. **[E]**

*Situational*

19. **Colvert's rule as a feature**: opponent down to two cards, no ten-card shown, and I hold a
    `5-x` — the case where leading the five is right because they are hunting it. **[E]**
    *(Leading a 5)*
20. **Two-on-one**: who holds last card, and whether I face two of their cards against one of
    mine on the coming series. **[E]** *(Defending against a two-on-one)*
21. Seat, cards left, whether this is the final count of the hand. **[E]**

*Deliberately out of scope for v3*

22. Board position and game equity. Royal Cribbage's strength rests on a table of win
    probability by score, and its discard and pegging choices maximize that rather than points.
    §9.4.10 excludes this by design and §14 keeps it for v4.
23. Playing on / playing off. The review notes that Schempp's pegging averages assume both sides
    play cautious offense, which is the same assumption v3 makes — worth naming as an
    approximation rather than an oversight.

**A caution the review supplies for free.** Schempp built pegging averages over all 1,820 keeps
by seat — structurally the same table as `peg_ev` — and Schell's critique of them is a checklist
for ours: values are depressed where the algorithm *misplays* a hand rather than where the hand
is genuinely weak (he suspects `4-5-6-6` is undervalued because the algorithm will not find the
six lead); the numbers assume a single style of play; and disregarding suit under-represents
hands that would have been flushes. The first is the one to watch, because it is
self-confirming: a policy that misplays a keep prices that keep low, and stage 1 then avoids it,
so the misplay is never sampled enough to be corrected. That failure mode would appear in §11's
ladder as a *discard* difference and is worth checking directly against the heuristics.

*(Sources: Michael Schell, [Royal Cribbage 3.1: a
review](http://www.cribbageforum.com/RoyalCribbage31.htm),
[Card frequency in cribbage](http://www.cribbageforum.com/CardFrequency.htm),
[Leading a 5](http://www.cribbageforum.com/Leading5.htm),
[Defending against a two-on-one](http://www.cribbageforum.com/DefendingTwoOnOne.htm),
cribbageforum.com.)*

#### 6.8.2 Candidate models

| # | model | generalizes | sample cost | dependency |
| --- | --- | --- | --- | --- |
| 1 | tabular over §6.3's key | no | high | none — the baseline |
| 2 | tabular over a coarser/finer hashed key | weakly | tunable | none |
| 3 | linear `Q(s,a) = w · φ(s,a)` on A–D | yes | low | numpy only |
| 4 | shallow MLP or boosted trees on A–D | yes, with interactions | medium | new dep |
| 5 | network on a raw encoding, no feature design | learns its own | highest | torch |

The prior worth stating, so the experiment can refute it: with a state space this small and a
payoff this structured, (3) is likely to reach a given δ₂ with **orders of magnitude fewer
episodes** than (5), and (5) only wins if there is structure the features miss. That is exactly
what the sample-efficiency curve below measures.

**Run the heuristics as a rung of the bake-off, not merely as a baseline.** §11.1.2 measured
`simple` at 81% of the current tabular policy's edge over random pegging — but against a ceiling
δ₂ says is low, so that share is a ratio to a target these model classes exist to move. Two
consequences for the experiment. A model that beats the tabular policy only slightly has not
earned its complexity, because thirty lines of cribbage already do most of what the tabular
policy does. And the interesting measurement is not any single model's margin over `simple` but
**how that margin grows as the information set widens** — which is the same axis §9.4.4 names,
and the reason the bake-off and the abstraction work belong in the same milestone rather than in
sequence.

Torch is now a declared dependency for exactly this reason — version_2 had no machine learning
in it, so there was nothing to justify one. That removes the *policy* objection to (4) and (5)
but not the *cost* one: they still need far more episodes, and §4.3's `tol⁻²` scaling is what
sets the bill. It also is not installed in the working environment yet (§10.4).

#### 6.8.3 Protocol

The comparison is only meaningful if it is run properly, and three things make it so:

1. **Judge on δ₂, never on training reward.** Training reward is not comparable across model
   classes. §6.7's best-response gap is, and it has a property that makes it the right referee:
   the BR oracle is computed by belief-state DP that knows nothing about how the policy is
   represented, so it is unbiased between a tabular policy and a network.
2. **Compare curves, not points.** Plot δ₂ against episodes on shared axes. The classes will
   likely cross — engineered features win early, a richer model may win late — and "which is
   better" has no answer that is not a budget.
3. **Same deals for everyone** (§4.5's fixed seeds), so differences are model differences.

**Ablation is the discipline that stops the feature list growing forever.** Add one group at a
time, measure Δδ₂, and delete anything that does not move it. Report the table.

**Leakage guard, and it should be automated.** Every feature must be computable from the acting
player's information set. The check: recompute the feature with the opponent's hidden cards
replaced by any other hand consistent with the observed history — the value must not change. A
feature that fails this is clairvoyant, and it will look excellent in training while making both
the policy and §6.7's δ₂ meaningless. This is the same trap §9.4.3 flags for the flush bucket.

**Read the linear weights.** Model (3) gives something the tabular baseline cannot: check the
learned coefficients against known cribbage heuristics — leaving 21 should be penalized, leading
a 5 should be penalized, holding low cards should be valued as the count rises. Wrong signs mean
a bug upstream in the rules or the reward, not a modelling subtlety. This is worth building even
if a different model class ultimately ships.

#### 6.8.4 Scope: what milestone 11 has to build

The audit left the codebase closer to this than it looks. Five things are already in place and
are the reason the estimate below is construction rather than redesign: `Policy` / `ValuedPolicy`
say what a model must provide; `serving_key` is the single door from a real hand to an
information set, so widening the abstraction is one function rather than three; `info_key` is the
only definition of that abstraction, which is what makes an ablation over it meaningful;
`best_response` judges a policy through the `Policy` protocol alone, so the referee is unbiased
between a table and a network; and `learner.train` already takes the policy as a parameter.

**1. `features(state, action) -> vector`** — the abstraction §6.8 promised and never defined.
The tabular key is the degenerate one-hot case, so this subsumes `info_key` rather than replacing
it. Everything else depends on this, and its shape decides how much of the rest is cheap. *~1 d.*

**2. The feature groups**, §6.8.1a's 23 candidates, as composable blocks switched on and off by
name — the ablation is only tractable if the switch exists from the start rather than being
retrofitted.

They split into **two families by what they depend on**, and the split is the organizing
principle rather than packaging. `GROUPS` is *self-contained*: computable from the rules and what
has been played, which is every heuristic anyone would write by hand. `PRIOR_GROUPS` *depends on
stage 1's discard statistics* — what the opponent is likely holding, which no amount of studying
the current trick can supply. Several quantities appear in both on purpose: the risk of leaving a
count, measured first against "four of each rank exist, less what I can see" and then against
what an opponent who discarded well would really keep. Kept apart, the ablation answers a
question worth asking — *what does knowing the discard prior buy over playing the cards in front
of you?* Mixed together, the answer is unrecoverable. Asking for a prior group without supplying
a prior raises, because a feature that quietly degrades to a constant shows up in the ablation as
"the prior does not help", which is the one conclusion this must never manufacture. *~1–2 d.*

**3. The leakage guard, automated** (§6.8.3). Recompute each feature with the opponent's hidden
cards replaced by any other holding consistent with the observed history; the value must not
move. This belongs in the test suite from the first feature, not at the end — a clairvoyant
feature looks excellent in training and quietly makes δ₂ meaningless. *~0.5 d.*

**3a. The feature layer is the hot path, not the search.** Profiling δ₂ for a feature-based
policy put **62% of the entire best-response search inside `FeatureSet.pairs`** — not the tree,
the belief, or the rules, but building feature vectors. Two things followed.

*Numpy is the wrong tool at this size.* Every feature works on three or four cards, and there
`np.mean` costs 1.17 µs against 0.037 µs for `sum()/len()` — thirty times slower. The groups now
use plain Python and the view caches its derived counts.

*A JIT kernel is worth it.* §10.2's criteria fit exactly: a small fixed branch-heavy numeric
routine called millions of times. Computing all 45 features for all legal actions in one pass
takes **4.27 µs against 38.06 µs** for the Python path — **9.3x**, or 12.6x on the feature work
once the shared view construction is subtracted. End to end that is **2.4x on training and 1.8x
on δ₂ evaluation**; the gap between 9.3x and 1.8x is Amdahl, since feature work falls from 62%
of the search to about 15% and the tree then dominates. The kernel must agree with the reference
element by element — a kernel that quietly disagreed would train a model on one set of features
and judge it on another, which is the slowest possible bug to find because nothing breaks — so
that agreement is asserted over whole hands rather than spot-checked.

**3c. Batching the episode loop: measured potential.** §10.5 anticipated a batched episode
player. Prototyped, the pieces divide sharply — and the split matters because vectorizing at
*decision* size has failed twice in this project (§6.7's belief, the feature groups). What works
is vectorizing **across episodes**, where the arrays are thousands of rows rather than three.

| operation | serial | batched | gain |
| --- | --- | --- | --- |
| deal sampling | 9.72 µs | 0.19 µs | **51x** |
| scoring a played card | 1.63 µs | 0.96 µs | 1.7x |
| linear forward pass (per row) | 0.149 µs | 0.008 µs | **19x** |

The batched scorer agrees with `pegging.score_play` on all 20,000 random piles tested, so the
1.7x is real but small — the run check still walks each row in python.

Where an episode's time actually goes, which decides what is worth batching:

| | rules | policy | total |
| --- | --- | --- | --- |
| tabular | 21.1 µs (49%) | 22.3 µs (51%) | 43.4 µs |
| linear | 21.1 µs (15%) | 123.4 µs (85%) | 144.5 µs |
| mlp | 21.1 µs (11%) | 179.3 µs (89%) | 200.4 µs |

So the answer differs by model. **A tabular policy is a dict lookup, which does not batch** — its
ceiling is the deal and the rules, perhaps 1.5–1.8x overall. **A feature-based policy spends
85–89% of an episode in the model**, and that part batches nineteenfold, so 4–6x is plausible for
exactly the models the bake-off exists to compare.

The obstacle is structural rather than numerical: a policy must be consulted *between* cards, so
an episode cannot be batched with itself. It has to be batched **across** episodes in lockstep —
a thousand hands all making their first decision, then their second — with masking for hands that
have ended or gone. That is a real rewrite of `env.play_episode`, and it is the single largest
remaining throughput lever.

**3d. Where the search's time is, and why node counts lie.** Instrumenting the belief tree by
how many cards the opponent has left:

| their cards left | node visits | share | median belief | time if removed |
| --- | --- | --- | --- | --- |
| 4 | 5 | 0.0% | 2,529 | — |
| 3 | 208 | 0.0% | 552 | — |
| 2 | 11,686 | 1.8% | 81 | — |
| 1 | 104,257 | 16.4% | 14 | **−45%** |
| 0 | 519,016 | **81.7%** | 1 | −4% |

**98% of node visits are in states the opponent cannot really act in**, which looks like an
enormous opportunity and mostly is not. Stubbing out the 0-card layer — four fifths of every
visit — saves 4%, because each of those nodes is trivial: the belief has collapsed to one hand
and there is nothing to branch over. The 1-card layer is a sixth of the visits and **45% of the
runtime**. Node counts are a poor proxy for cost.

Two attempts at the 0-card layer, for the record. A closed-form endgame solver produced a
*different* δ₂: it hard-coded `opp_said_go`, which resets whenever the count does. The rules are
subtle enough that a second copy drifts, which is the failure this project has hit repeatedly, so
it was replaced by memoizing the real recursion — exact by construction, and worth 1.03%, because
those positions are nearly all distinct rather than repeated.

The win was in the expensive layer instead, and it is almost trivial: **a player with one legal
play has no decision**, so its distribution is 1.0 whatever the policy says. The search was
asking the policy about cards that play themselves, once per belief entry, and building an
`InfoKey` to do it. Skipping that — checked before the key is constructed, since building the key
is most of the cost of asking — is exact for every policy and worth **1.45x** end to end
(3,462 → 2,392 ms a hand), with δ₂ identical to six decimal places.

**3e. A JIT-friendly layout for the table, and what it is worth.** The tabular policy stores
`dict[InfoKey -> ndarray(13)]`, twice over. That is the least compilable shape available: numba
cannot reach a python dict of frozen dataclasses at all, so every lookup must happen in the
interpreter, and the values are a million small objects each carrying its own header.

The alternative is an open-addressed table over the int64 key `encode_key` already produces —
`keys[capacity]`, `totals[capacity, 13]`, `counts[capacity, 13]` — with linear probing.
Prototyped:

| | throughput | |
| --- | --- | --- |
| `dict[InfoKey]` lookup | 6.7 M/s | today |
| `dict[int64]` lookup | 13.5 M/s | 2x, from encoding the key |
| numba open addressing | **42.9 M/s** | 6.4x |
| probe + blend + softmax + sample, compiled | **4.6 M decisions/s** (0.219 µs) | against 4.19 µs in python, **19x** |

It is also smaller: 216 bytes a slot against roughly 488 a key, so a table with twice the
capacity fits in less memory — and §6.8.0's sweep found memory, not time, to be what stops a long
run.

**But replacing only the lookup is capped at 1.4x.** The decision path is 31% of training, so
Amdahl bounds it there however fast the replacement is. The layout is worth building only if the
*rules* move into the kernel with it — and they are plain integer logic, which is what numba is
for. A prototype that plays a whole hand inside one compiled function, checked against
`PeggingHand` on 3,000 random deals and agreeing on every one:

| | hands/s | per hand |
| --- | --- | --- |
| python engine today | 14,488 | 69.0 µs |
| compiled episode player | **1,092,039** | **0.92 µs** |

**75x.** Three things that prototype does not carry, so the honest projection for a real trainer
is lower: it plays greedily rather than probing the table (the compiled probe-and-sample above
costs 0.219 µs, so add roughly that), it does not record decisions or compute suffix returns for
learning, and it does not draw its own deals — though batched deal sampling measured 51x
separately. Twenty to forty times is the defensible expectation.

That is the one remaining lever of consequence for the tabular model. Everything else has been
measured and come back small: batching 0.9x, grouping episodes by keep 1.04–1.06x, belief
vectorization 0.3x, endgame memoization 1.03x, python arithmetic on the hot path 1.04x. The
profile is flat because the work is spread evenly across interpreter overhead, and the only way
past that is to stop interpreting.

**4. Model classes.** Linear `Q = w·φ` first, on numpy, because §6.8.2's stated prior is that it
wins on a budget and it is the one model whose weights can be read against cribbage knowledge.
Then the MLP. Torch is declared but not installed (§10.4). *~1 d linear, ~1 d torch.*

**5. A learner for parametric models.** `TabularPolicy.update(key, action, value)` is a running
count-based mean; a parametric model needs gradients and wants minibatches. The per-decision
signature works for SGD but wastes most of the available speed, and §10.5 already measured
batching as the main lever for stage-2 throughput. Expect to add a small replay buffer and a
batched update path, keeping the existing signature for the tabular baseline. *~1–1.5 d.*

**6. The curve harness.** Checkpoint each model at a schedule of episode counts, run
`best_response` at every checkpoint, emit δ₂-versus-episodes on shared deals and shared axes
(§6.8.3). This is the actual deliverable; everything above is scaffolding for it. *~1 d + compute.*

**7. The abstraction axis.** §6.8.2 argues the interesting measurement is how a model's margin
grows as the information set *widens*, which makes §9.4.4's dropped play history part of this
milestone rather than the next. The go bound (feature 14) is the highest-value single widening
and is a hard constraint rather than a statistic. *~1 d, and it is the part most likely to
overrun.*

**8. Uncertainty for a parametric model.** §6.8.0: a network returns a confident float
everywhere, so `ValuedPolicy.support` needs an answer that means something — an ensemble, a
variance head, or the exact valuer of §6.8.05 standing in for it. Deciding this is a
prerequisite for the trainer continuing to work against a non-tabular model, and it is easy to
forget because nothing fails when it is wrong.

**Deliberately not in scope:** regret matching (milestone 12), board position (§14), and any
model whose serving cost breaks §12's interactive path.

**Exploration is a parameter of this experiment, not a detail of it.** §6.8.1a's closing caution
— that a policy which misplays a keep prices that keep low, stage 1 then avoids it, and the
misplay is never sampled enough to be corrected — is real, and softmax exploration is what stops
it closing. Measured on the current solve, it does: **all 1,820 keeps carry mass** for both
seats, effective support is 571 and 517, and the discard policy plays its argmax only 71% (pone)
and 78% (dealer) of the time, with under a quarter of nodes near-deterministic. §6.6's
regularized sampler then deliberately over-samples the thin tail — the 359–505 keeps below 1e-4,
carrying under 3% of the mass — which is precisely the population the failure mode would eat.

Two cautions when tuning it. **`temperature` in this codebase is an inverse temperature**: it
multiplies the EV difference, so *larger is sharper*. "Keep the temperature high enough to
explore" means keeping this number **low**, and the naming will mislead anyone who does not check
(§4.3's schedule raises it as tolerances tighten, which is a *sharpening* schedule). And stage 2's
policy temperature is a constant 1.0 that is never annealed, unlike stage 1's — so the bake-off
should set it deliberately per model rather than inherit it, since a model's sample efficiency
and its exploration are being measured together whether or not that is intended.

#### 6.8.5 The tabular ceiling, measured at 2^30 episodes

§6.8.0 left the load-bearing question open. It swept to 5.12M episodes, found δ₂ falling at a
steady **−0.046 per quadrupling** and *still falling*, fitted `δ₂ ≈ 0.906 − 0.046·log₄(E/5000)`,
and concluded that the tabular route is **"bounded by cost rather than by its abstraction"** —
extrapolating to δ₂ = 0.5 at roughly three billion episodes and 54 hours of training. That was an
extrapolation from three orders of magnitude to five, and it was the premise for building the
richer models of §6.8.2. The compiled trainer (§10.7) made it directly testable: a billion
episodes is a **seven-minute** run, not a two-day one.

**Measured, on the same evaluation deals throughout (12 hands a seat, ±0.03):**

| episodes | keys | δ₂ | change per 4x | §6.8.0's model predicts |
| --- | --- | --- | --- | --- |
| 2^26 = 67,108,864 | 3,610,235 | +0.7041 ± 0.0339 | | +0.591 |
| 2^28 = 268,435,456 | 4,769,660 | +0.6786 ± 0.0313 | −0.0255 | +0.545 |
| **2^30 = 1,073,741,824** | **5,763,966** | **+0.6699 ± 0.0305** | **−0.0087** | +0.499 |

Re-measured at §6.8.0's own protocol — **40 hands a seat, ±0.02** — against the milestone-9
table on identical deals:

| model | information sets | δ₂ |
| --- | --- | --- |
| milestone 9 (`peg_policy.npz`) | 404,888 | +0.8080 ± 0.0200 |
| **2^30 (`peg_table.npz`)** | **5,764,561** | **+0.6478 ± 0.0161** |

The milestone-9 figure reproduces the ≈0.81 recorded in `resources/tabular/README.md`, which is
the cross-check that makes the pair comparable. A billion episodes buys **0.160 ± 0.026 points a
seat** of exploitability — real, about six standard errors, and roughly a fifth of what a best
responder was gaining.

**It converged, and the log-linear extrapolation did not hold.** The last quadrupling — 805
million additional episodes — moved δ₂ by **0.0087 against a standard error of 0.0305**, which is
indistinguishable from zero. The increments are no longer constant; they are collapsing. §6.8.0's
fit predicted +0.499 at this budget and the measured value is +0.670, so the linear-in-log
relationship is a local description of the first few million episodes rather than a law.

**Key discovery saturated on the same schedule.** Distinct information sets went 3.61M → 4.77M →
5.76M across two quadruplings: 32% then 21%, against the 100% that `E^0.5` would give. The
reachable `InfoKey` set is finite and a billion episodes has largely enumerated it. This also
corrects `estimate_capacity`, whose `700·sqrt(E)` rule was fitted below 30M episodes and asks for
four times too much memory out here.

> **Superseded in part by §6.9.** The δ₂ figures below are all measured at the stored softmax
> temperature τ = 1.0, which was never tuned. Retuning that one scalar takes δ₂ from 0.648 to
> 0.252 — more than a billion episodes bought — so the "floor" identified here is the floor *of
> that parameterization*, not of the information set. The claim that **more episodes do not
> help** survives and is the durable result; the attribution of the residual does not. The
> episode sweep has not been repeated at the better temperature.

**So the conclusion in §6.8.0 is now reversed on its central point.** The tabular baseline is
**not** bounded by cost. It is bounded by its abstraction, and it has reached that bound:
**δ₂ ≈ 0.67 points a seat is the floor of an information set that drops the play history**
(§6.3, §9.4.4), not a number that more episodes will bring down. What was previously read as
"still improving, given time" was the tail of a curve that has now flattened.

This *strengthens* the case for §6.8's richer models rather than weakening it, but it changes what
they have to beat and why. The target is no longer a baseline that would keep sliding if left
running; it is a fixed +0.67, and the only routes below it are the ones that change the
abstraction rather than the sample size — play history in the key, regret matching (§6.4,
§9.4.6), or a model whose generalization makes a wider key affordable (§6.8.0's "play history is
only affordable *because* a model generalizes; the two changes are one change"). A feature-based
model that merely matches +0.67 with fewer episodes is no longer interesting on its own terms,
because episodes are now cheap.

#### 6.9 The softmax is the binding abstraction, not the information set

§6.8.5 concluded that the champion's δ₂ ≈ 0.65 was the floor of an information set that drops
the play history. **That conclusion was wrong**, and the way it was wrong is worth recording
carefully, because the same mistake is available to every model in §6.8.2.

A tabular policy plays `p(a) = softmax(τ · Q(a))`. That is not a free mixed strategy: it is a
**one-dimensional curve** through the simplex, whose only freedom is a single global sharpness.
§6.8.4 noted in passing that stage 2's τ is "a constant 1.0 that is never annealed" and warned
that a bake-off should set it deliberately. Nobody ever did. Sweeping it, on the champion table,
with paired evaluation deals:

| τ | 0.25 | 0.5 | 0.75 | **1.0** | 1.5 | 2.0 | 3.0 | 5.0 | **7.0** | 10 | 15 | 30 | greedy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| δ₂ | 1.204 | .956 | .777 | **.648** | .485 | .396 | .313 | .262 | **.252** | .254 | .263 | .282 | .311 |

**A billion training episodes bought 0.160. This one untuned scalar was worth 0.396.** The stored
value sits on the steepest part of the curve, not at its minimum.

The shape is the expected tension and confirms the metric is doing its job: too soft and the
policy plays cards it knows are worse; too sharp and it becomes predictable against an opponent
that re-best-responds every time. The optimum is interior — **greedy is not optimal** (0.311),
so mixing is genuinely worth something. And the two seats disagree about where it is: the
dealer's minimum is near τ=5 (0.264) while the non-dealer's keeps falling to τ≈15 (0.210). One
global scalar is already the wrong shape for this problem.

##### The ladder was measuring a different object

Raising τ on the ladder changed **nothing** — every margin came back byte-identical, and tuned
against untuned tied at exactly +0.0000. `PolicyPeg.choose` takes the policy's **argmax**, and
an argmax is invariant to temperature. So δ₂ had been scoring the sampled mixed strategy while
the ladder scored a pure one, and the two had never been the same policy. The deployed bot's
real exploitability is the `greedy` column, **0.311** — never the 0.648 that §6.8.5 reported as
a floor.

`SamplingPeg` closes the gap, and the result is the textbook one stated as a warning rather than
discovered as a surprise (20,000 mirrored deals):

| | vs argmax, same table | vs `simple` | 121-pt vs argmax |
| --- | --- | --- | --- |
| sampled τ=1 | −0.5896 ± 0.0109 | −0.1507 | 39.1% |
| sampled τ=3 | −0.2028 ± 0.0091 | +0.2697 | 47.6% |
| sampled τ=7 | −0.0525 ± 0.0072 | +0.4254 | 48.6% |
| sampled τ=15 | −0.0200 ± 0.0053 | +0.4612 | 49.1% |
| **argmax** | — | **+0.4778** | — |

**Unexploitability and strength against a fixed opponent are different objectives, and here they
point opposite ways.** Every mixed strategy loses to its own argmax against these bots, because
mixing buys a worst-case guarantee and `simple` was never going to collect on the predictability
it pays for. δ₂ is the right metric for "how much is left on the table"; it is the wrong metric
for "which bot to ship against a known-weak opponent". Quote both, and say which is which.

##### Free weights beat the best softmax

If the curve is the constraint, the fix is to leave it. `nash.WeightPolicy` gives every
information set its **own** weight vector, warm started so `softmax(τ·w)` reproduces exactly what
the table already played — a softmax is invertible, so `w = log(p)/τ` costs nothing and changes
nothing on the first step. From there `w` ascends the exact advantages the best-response search
already computes: with `p = softmax(τ·w)` and objective `Σ_a p(a)·V(a)`, `∂/∂w_a = τ·p(a)·A(a)`.
Only keys with ≥100 real visits are taken off the table's softmax; below that the table's own
estimate is better than a gradient on thin evidence.

Two probes from τ=7, the best softmax, so any gain is the parameterization and not the sharpness:

| iteration | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| generalizing (fresh hands, held-out δ₂) | .2524 | .2513 | .2495 | .2487 | .2479 | .2477 |
| capacity (fixed hands, same hands measured) | .2524 | .2524 | .2409 | .2310 | .2230 | **.2163** |

Both descend monotonically with no sign of the cycling §9.4.6 warns about. The capacity probe is
the hypothesis test — it asks how low δ₂ goes on positions the weights can *see*, which is a
statement about the function class rather than about generalization — and it was **still falling
when stopped**, at −0.007 an iteration, on the first two cards alone, with 18,688 weights. The
generalizing run is an order of magnitude slower per iteration because coverage, not the update,
is its bottleneck: each pass creates ~26,000 weights on keys the next pass mostly does not revisit.

**So the abstraction floor is at most 0.216 and unmeasured.** §6.8.5's central claim — that more
episodes will not help — survives; its identification of *what* the residual was does not.

##### What this changes, and what is still open

* §11.1.3's per-move audit was run at τ=1. At τ=7 the profile flattens sharply (#1 .101, #2 .073,
  #3 .078 against .298/.234/.115), so a large part of what read as "the abstraction costs most
  where the opponent is most hidden" was the softmax being too soft where Q-differences are
  largest. The finding that error is front-loaded survives; the mechanism attributed to it is at
  best partial.
* **The episode-convergence sweep in §6.8.5 was measured entirely at τ=1.** "More episodes do not
  help" has not been re-checked at τ=7, and there is no reason to assume the curve is the same
  shape at a different sharpness. This is the first thing to redo.
* The counts field is deliberately untouched. It carries the prior's strength (§6.4) *and*
  §12.3's evidence signal, so a strategy updater must not rewrite it as a side effect — with the
  consequence that `support` describes the softmax the table would play, not the weights being
  served. Crediting counts from the best-response pass, and freezing updated keys against further
  Monte-Carlo sampling so the two do not fight, is the open question.
* A per-seat τ is a two-parameter model that already beats the one-parameter one (≈0.237 against
  0.252). It is not worth shipping — free weights subsume it — but it is a cheap confirmation
  that the curve, not the data, is what binds.

##### One bug this found

At sharp temperatures δ₂ came back **NaN**. Non-preferred actions get denormal rather than
exactly-zero probability, so a belief branch is created whose mass then rounds to zero, and
`_renormalize` divided by it. Any evaluation of a sharp policy would have been silently
poisoned; nothing in the suite covered temperatures away from 1.0, because nothing had ever
varied one.

#### 6.9.1 Routes to the opening equilibrium

The goal is narrow and worth stating exactly: **find the strategy at the first one or two cards
that minimizes exploitability, given everything after it.** Temperature and gradient ascent are
two attempts; this records what the problem's structure says about the rest.

##### The structure, which explains the U and constrains every method

Write δ₂(S) = V_BR(S) − V_π(S), where the best responder plays seat S and the policy plays the
other. Then:

* **V_BR(S) does not depend on our strategy at S's own nodes at all** — the best responder is
  choosing there, not us. It depends on π only as the *opponent*, at seat ¬S.
* **V_π(S) does** depend on it, and rises as we move toward the best response.

So minimizing δ₂(S) *alone*, over our play at S, is not a game at all: it is maximized by the
pure argmax. The coupling is that the same table plays both seats. Sharpening π at seat S raises
V_π(S) and lowers δ₂(S), and simultaneously makes π-as-opponent more predictable, which raises
V_BR(¬S) and so raises **δ₂(¬S)**. The quantity worth minimizing is the sum, and the two terms
pull against each other on shared parameters. That is precisely the U in the temperature sweep,
seen through a one-dimensional slice.

**This exposes a real limitation in the gradient ascent of §6.9.** Its update is
`∂/∂w = p(a)·A(a)` collected at *our* nodes in each seat's pass, so every term it sees says "move
toward the best response here". Nothing in it represents the cost of becoming predictable to the
other seat's best responder. Its fixed point is therefore an iterated-best-response fixed point,
not an equilibrium — the failure mode §9.4.6 names. The observed descent to 0.216 is real, but it
is descent along a path that happens to start far from the argmax; there is **no reason to expect
it to stay monotone**, and the greedy policy it is heading toward measures 0.311. The concrete
prediction: run the capacity probe long enough and δ₂ should stop falling and turn back up. That
experiment is cheap and should be run before any effort is spent making the update faster.

##### Cheapest first: three updaters that are already collected

`Accumulator` records `regret`, `strategy` and `best` alongside `gradient` on every pass, so the
following cost nothing to try beyond the serving rule:

* **Regret matching**, `p(a) ∝ max(R(a), 0)` on cumulative regret. Parameter-free — no step size
  to tune, which matters because a step size is a second thing to sweep and confounds every
  comparison. This is the CFR update, and with a best-responding opponent it is CFR-BR, whose
  exploitability guarantees are stronger than vanilla CFR's.
* **The average strategy**, which is the iterate CFR's O(1/√T) bound actually applies to. Plain
  ascent has no such guarantee for its last iterate; averaging is the standard repair for exactly
  the cycling described above.
* **Fictitious play**, the average of the best responses. Converges in zero-sum games, slowly.

Running all three from one collection pass and comparing exploitability curves is the obvious
next experiment, and it is a serving change rather than a search change.

##### Then: updates designed for games rather than for optimization

* **Mirror descent with a KL anchor.** Add a pull toward a reference policy: `w ← w + η·A − λ(w −
  w₀)`. The anchor is what turns an ascent with no fixed point into one with a unique fixed point,
  and variants of this have last-iterate convergence in two-player zero-sum imperfect-information
  games. It is a one-line change to `WeightPolicy.step` and the most likely single improvement.
* **Optimistic / extragradient updates**, which apply the previous gradient twice to anticipate
  the opponent's adjustment rather than chase it. Known to improve O(1/√T) to O(1/T) in this
  setting, and cheap because the previous gradient is already stored.

##### The structural lever: freeze the tail and cache the continuations

The reason iterations are slow is that each one re-walks the entire hand to value the opening.
But **if the policy from card #3 onward is frozen, those continuation values are constant across
iterations.** Cache them, and the opening becomes a small game that can be iterated thousands of
times for the cost of one pass today — which matters far more than the 12x in §10.8, because it
changes the number of iterations available by orders of magnitude rather than by a factor.

Coordinate descent makes this exact rather than approximate: optimize card #1 with #2 frozen,
then #2 with #1 frozen, recomputing the cache only when the frozen half changes. Each half is
then a genuine equilibrium computation on a fixed game.

##### And then it can simply be solved

Once the tail is frozen the opening is a finite two-player zero-sum extensive-form game of
about 35,000 information sets — 2,522 for the non-dealer's lead, 32,786 for the dealer's reply —
with payoffs supplied by the cached continuations. At that size **sequence-form linear
programming gives the exact equilibrium**, not an iterate approaching one. Its value is the thing
worth knowing more than any policy: it is the **floor of the opening under this information
set**, and it says when to stop.

That floor is emphatically not zero. The best responder conditions on the play history; our
policy cannot (§9.4.4). So even the exact equilibrium of the abstracted game remains exploitable,
and δ₂ = 0 is unreachable by construction. Every number in §6.9 is an upper bound on a quantity
nobody has yet measured, and the current best upper bound is 0.216.

##### Cheap middles between one scalar and full freedom

Free weights per information set are the most expressive option and the slowest to fit. Two
intermediate families are worth pricing first, because if either captures most of the gain the
whole problem gets smaller:

* **Per-seat and per-move-index temperature.** Two to six parameters. Already known to beat one:
  the seats' optima are τ≈5 and τ≈15, worth about 0.237 against 0.252.
* **Mix only among near-ties.** The temperature sweep says most of the loss at low τ was playing
  cards known to be worse, and most of the loss at high τ was predictability. An equilibrium
  probably mixes only between actions whose values are close. A family that plays the argmax
  unless a rival is within ε, and mixes over that set, has two parameters and expresses the part
  of the simplex that plausibly matters.

##### Know what is being bought

§6.9's ladder result stands as a caution over all of this: every mixed strategy tested lost points
to its own argmax against the fixed ladder opponents. Minimizing δ₂ buys a worst-case guarantee
and pays for it against opponents who were never going to exploit anything. The opening
equilibrium is the right object for "how much is left on the table" and for play against a strong
adaptive opponent; it is not automatically the bot to ship against `simple`.

#### 6.9.2 Solving the opening with the tail frozen

The first of §6.9.1's proposals, built and run. A table trained for **2^25 episodes at τ = 7**,
cards 3 and 4 frozen at that table, and cards 1–2 solved by regret matching against the exact
best-response oracle. 32 hands a seat, 25 iterations, 551 seconds.

##### Training at the serving temperature is worth more than 32x the episodes

| model | episodes | trained at | served at | δ₂ |
| --- | --- | --- | --- | --- |
| §6.8.5 champion | 2^30 | τ = 1 | τ = 7 | +0.2524 |
| this one | **2^25** | **τ = 7** | τ = 7 | **+0.2087** |

Thirty-two times fewer episodes and a **0.044 lower** gap, in twelve seconds of training. The
champion's action values were estimated under a behaviour policy that visited states in
proportions the served policy does not reproduce; matching the two is free *at this sharpness*
— §6.9.7 finds it stops being free once the serving temperature is high enough to starve
exploration — and beats spending
three orders of magnitude more data on the mismatch. Every δ₂ recorded before §6.9 is a
train/serve mismatch as well as a mis-sharpening.

##### The gap nearly halves, and it converges in one iteration

| iteration | 0 | 1 | 2 | 3 | 6 | 24 |
| --- | --- | --- | --- | --- | --- | --- |
| δ₂ (in-sample) | +0.2166 | +0.1231 | +0.1175 | +0.1143 | +0.1113 | +0.1136 |

**+0.2166 → +0.1137**, a 47% reduction, from touching two cards. The trajectory is essentially
complete after a single regret-matching step and then oscillates in the fourth decimal — the
average iterate settles at +0.1137 (dealer +0.1232, non-dealer +0.1042) while the current one
drifts around it, which is the expected relationship between the two and a useful sign that
nothing is diverging. Contrast the gradient ascent of §6.9, which moved 0.0036 in five
iterations on the same kind of budget: **the update rule mattered far more than the step count**,
which is the answer to whether more iterations were the missing ingredient. They were not.

Note what the residual 0.114 is. It is the exploitability left when the opening is played *by an
unrestricted mixed strategy* — so it is no longer attributable to the opening's parameterization
at all. It is cards 3–4 still playing the frozen table, plus the information set itself. Roughly
**half of the τ = 7 gap was opening parameterization; the other half is elsewhere**, and that is
the first clean split of the residual this project has had.

##### 1. Mixed strategies exist, but they are a minority

| | pure (top ≥ 0.99) | ≥ 0.95 | mixed (< 0.80) | strongly mixed (< 0.60) | mean entropy | mean support |
| --- | --- | --- | --- | --- | --- | --- |
| current iterate | 90.2% | 91.1% | 6.7% | 3.0% | 0.052 nats | 1.10 |
| average iterate | 56.4% | 70.3% | **19.4%** | **13.0%** | 0.212 nats | 1.57 |

Over 17,486 opening information sets. **The answer is yes, and the answer is also "rarely".**
Most opening decisions have one right card and the solved strategy plays it outright; genuine
randomization concentrates in roughly 7–19% of positions, presumably those where two plays are
close in value. That range is wide because the two iterates disagree by construction — the
average mixes partly because it averages over a trajectory, so it overstates equilibrium mixing,
while the current iterate understates it by being a point on that trajectory. The honest reading
is that a minority of opening sets genuinely randomize, and that minority is where the recoverable
exploitability lives.

This is the finding that retires the softmax question. A softmax over Q **cannot** produce this
distribution: it mixes everywhere, in proportion to value differences, with one global sharpness.
The solved strategy is pure almost everywhere and strongly mixed in a small subset — a shape no
member of that family has.

##### 2. It does not generalize, and that is the next problem

| | in-sample (seed 11) | held-out (seed 999) |
| --- | --- | --- |
| tabular baseline | +0.2166 | +0.2087 |
| solved (average) | **+0.1137** | +0.2119 |
| improvement | **+0.1029** | −0.0032 |

**The entire gain is in-sample.** On unseen hands the solved policy is indistinguishable from the
table it started from — very slightly worse, within noise. This is a capacity result, not a
strategy: it proves the opening gap *can* be halved by a free mixed strategy, and says nothing yet
about playing better.

The cause is coverage, and the arithmetic is unforgiving. Thirty-two hands a seat reach 17,486
opening information sets; a held-out hand lands almost entirely on sets the solve never saw, where
`RegretMatchingPolicy` falls back to the base. The opening key space is far larger — the dealer's
card-1 sets alone numbered 32,786 in the champion table and card 2 over a million.

So the next question is not "which update rule" — regret matching answers that — but **how to
cover the opening**. Three routes, in increasing order of ambition: enumerate the non-dealer's
lead exhaustively (only 1,820 keeps × ≤4 leads, small enough to solve completely rather than
sample); cache the frozen-tail continuations so that thousands of hands per iteration become
affordable (§6.9.1); or give the opening a *generalizing* parameterization, which is where §6.8's
feature models re-enter — not to replace the table, but to interpolate an equilibrium strategy
across opening sets that sampling will never all visit.

#### 6.9.3 Freezing by ply instead of by own card

§6.9.2 froze the tail at our own third card. That window spans **plays 1 through 6** of the hand
and about 1.26M information sets, which is not what "solve the opening" sounds like. Cutting by
ply instead — freeze from the third *card of the hand* — gives a 35,308-set window, 36x smaller.
`BeliefTree.collector_plies` implements that cut, and `ply_of` defines it; the two windows are
different partitions and `test_nash.py` asserts the ply one is a strict subset.

Run on the 2^25 τ=7 model, 32 hands a seat, 6 iterations:

| window | keys covered | s/iteration | δ₂ | gain |
| --- | --- | --- | --- | --- |
| none (tabular) | — | — | +0.2150 | — |
| plies 1–2 | 445 | 28 | +0.1875 | +0.0275 |
| plies 1–4 | 17,679 | 30 | +0.1293 | +0.0857 |
| own cards 1–2 | 17,486 | 31 | +0.1286 | +0.0864 |

**The window barely affects the solve time.** 28 s against 31 s for a window 40x larger, because
collection is free (§10.8) and the cost is the best-response search, which walks the whole hand
whether or not anything is being recorded. Narrowing the window buys nothing in time; it buys a
smaller thing to cover. `plies 1–4` and `own cards 1–2` land within 0.001 of each other, which is
the cross-tab in §6.9.2 showing through — own card #2 is almost entirely plays 3 and 4.

##### What is in each window

Decision nodes in the champion table (2^30, τ=1) and in the 2^25 τ=7 model, by which card of the
hand they decide:

| played card | 2^30 @ τ=1 | 2^25 @ τ=7 | acting seat |
| --- | --- | --- | --- |
| #1 | 2,522 | 2,522 | non-dealer |
| #2 | 32,786 | 32,635 | dealer |
| #3 | 111,878 | 104,285 | non-dealer |
| #4 | 1,134,370 | 591,637 | dealer, plus 25k non-dealer after a go |
| #5 | 1,378,629 | 475,401 | |
| #6 | 3,084,479 | 441,308 | |
| #7 | 19,897 | 11,558 | |
| #8 | **0** | **0** | — the last card is never a choice |
| total | 5,764,561 | 1,659,346 | |

Play #8 is empty structurally, and play #7 nearly so, for the same reason the fourth *own* card
carries no δ₂ (§11.1.3): one legal card is not a decision. The τ = 7 model is 4.8x smaller in the
tail (942,768 against 4,507,319 for plays 5+) while reaching the **same** opening — 35,157
against 35,308 — because the opening is fixed by the deal distribution and only the tail depends
on how sharply the behaviour policy explores. That is a second reason it beat the champion per
episode (§6.9.2): it is not spreading data over five million deep states the served policy
rarely reaches.

##### δ₂ by ply, which is a flatter picture than by own card

| | #1 | #2 | #3 | #4 | #5 | #6 |
| --- | --- | --- | --- | --- | --- | --- |
| tabular | .019 | .043 | .025 | .046 | .035 | .046 |
| solved plies 1–2 | .004 | .008 | **.028** | **.059** | .038 | .050 |
| solved plies 1–4 | .003 | .009 | .005 | .013 | **.043** | **.057** |

Two corrections to earlier readings. **The gap is nearly uniform across plays 1–6** (.019 to
.046), not front-loaded; §11.1.3's own-card audit made the opening look concentrated because it
folded both seats' first cards into plays 1–2. And **solving a window pushes error into the plays
immediately after it**: plies 1–2 cut its own window from .062 to .012 but raised play #4 from
.046 to .059. Leakage falls as the window widens — 46% of the gain leaked back at 2 plies, 18% at
4 — which is the coupling in §6.9.1 being internalized rather than exported.

##### Coverage, and why sampling cannot close it

Held-out δ₂ against coverage, 3 iterations:

| window | hands | keys | of window | in-sample | held-out | held-out gain |
| --- | --- | --- | --- | --- | --- | --- |
| plies 1–2 | 32 | 445 | 1.3% | +0.1941 | +0.2086 | −0.0010 |
| plies 1–2 | 128 | 1,630 | 4.6% | +0.2044 | +0.2120 | −0.0044 |
| plies 1–2 | 384 | 3,977 | 11.3% | +0.2198 | +0.2207 | −0.0131 |
| plies 1–4 | 32 | 17,679 | 2.4% | +0.1483 | +0.2088 | −0.0012 |
| plies 1–4 | 128 | 61,767 | 8.5% | +0.1602 | +0.2080 | −0.0004 |

(baseline: in-sample +0.2150, held-out +0.2076.)

**Held-out never improves, and in-sample gets *worse* as hands increase.** At 384 hands the
solved policy is worse in-sample (+0.2198) than the table it started from. The mechanism is
specific and matters: regret matching sets `p ∝ max(R, 0)`, so a key visited once or twice comes
out **pure** on whichever action happened to show positive regret. A confidently wrong pure
strategy is worse than the base softmax's mixture, and spreading a fixed iteration budget over
more keys manufactures more of them.

That is the same hazard `DEFAULT_MIN_VISITS` was guarding, removed on the reasoning that regret
matching reads exact best-response values rather than table counts. The reasoning was right about
the *values* and wrong about the *evidence*: cumulative regret needs many visits to mean
anything, wherever its per-visit numbers come from.

**Sampling hands cannot fix this, because it buys coverage and per-key evidence in fixed
proportion.** Keys per hand is roughly constant (14 at 2 plies, 550 at 4), so doubling the hands
doubles the keys needing refinement as fast as it doubles the keys reached. Per-key evidence per
iteration stays flat no matter how many hands are drawn; only iterations raise it, and iterations
cost time proportional to hands.

##### But the window should not be sampled at all

An earlier draft of this section priced full coverage by fitting `keys ≈ k₀·(hands/h₀)^0.88` and
extrapolating to ~4,550 hands for plays 1–2. That fit is arithmetically fine and conceptually
wrong, because it treats all 35,308 keys as things a sampler has to find. Decomposing them says
otherwise:

| | keys | distinct (combo, flush) | distinct (count, pile_tail) | keys per (combo, flush) |
| --- | --- | --- | --- | --- |
| play #1, non-dealer leads | 2,522 | 2,522 | **1** — `(0, ())` | 1.00 |
| play #2, dealer replies | 32,786 | 2,522 | **13** — one per led rank | **13.00** |

Play #1 *is* just the starting hand: 1,807 of the 1,820 rank combos ever occur and 715 of them
also appear as a flush, so 1,807 + 715 = 2,522. Play #2 is not — the dealer has already seen the
lead, which enters the key through `count` and `pile_tail`, giving exactly thirteen keys per
holding. So **35,308 = 2,522 + 2,522 × 13**.

**A `hand` samples only the keep** (§6.7: the opponent is a full belief, never a draw), so the
free parameter is 2,522 per seat and the factor of thirteen is supplied by the tree branching
over every possible lead inside one search. That is exactly why a hand yields ~14 plays-1–2 keys,
and why 32 hands gave 445: 32 leads plus 32 × 13 replies.

So the window is **enumerable, not samplable**. Iterating the 2,522 `(combo, flush)` specs per
seat and weighting each by its keep probability gives complete coverage with **no coupon-collector
tail and no sampling error in δ₂ at all** — 5,044 searches, about 76 minutes an iteration on ten
workers. Sampling 4,550 hands would cost more and still leave holes.

This also reverses the claim that the four-play window is more expensive. Under enumeration both
windows need the **same** 2,522 specs a seat, because one search from a given keep reaches every
key that keep can produce at any depth; the four-play window simply collects more of them. Same
cost, twenty times the coverage, three times the gain (+0.0857 against +0.0275). **Enumerate
plays 1–4, do not sample plays 1–2.**

#### 6.9.4 Alternating minimax on an enumerated opening

§6.9.3 established that the opening is enumerable rather than samplable. This is the design that
follows from it, with the costs measured on a 2^30 table trained at τ = 7 (331 s, 2,658,823 keys
— 2.2x smaller than the τ=1 champion, per §6.9.2's train/serve point).

##### One pass already is the best response

`_our_node` takes `max(br_children)`, and a best response decomposes across information sets
independently of reach probability, so **backward induction gives the complete best response for
the optimizing seat in a single traversal** — the same traversal that computes δ₂, with the
argmax already recorded in `Accumulator.best`. There are no inner iterations to run: an
alternation step *is* one pass.

This is the structural advantage of alternating over simultaneous updating. With the opponent
frozen the problem decomposes; with both sides moving it does not.

##### What alternation does to mixing, and why the last iterate is useless

Exact best response is an argmax, so under alternating BR **the current iterate is pure at every
information set**. §6.9.2 measured regret matching at 90.2% pure current against 56.4% pure
average; exact alternation drives that to 100% and 0%. All the mixing moves into the average.

So the average is not a diagnostic convenience here, it is the only place the solution lives, and
reading the final iterate returns a pure strategy that is **not** the equilibrium — for the
13–19% of opening sets §6.9.2 found genuinely mixed, it cannot be.

Two effects pull opposite ways on the cycle count. Alternating (Gauss-Seidel) beats simultaneous
(Jacobi) in this game class, which is why alternating updates are standard in CFR. But exact best
response is the most aggressive step available and is exactly what cycles against a mixed
equilibrium. **Alternating regret matching is the recommended combination**: the same alternation
and the same one-pass cost, but the iterate stays mixed and the average has a rate behind it.
Pure fictitious play converges at O(1/√T), which is a slow way to spend a day at ten minutes a
cycle.

##### Window size does not drive cost; the pass does

Measured, non-dealer, 400 holdings: **77.8 s / 77.0 s / 77.1 s** for plies 1–2, plies 1–4 and the
whole hand. One pass yields 534 keys a holding for the non-dealer and 2,464 for the dealer,
covering every ply. So a 2.8M-parameter endgame and a 200k-parameter approximation of it **cost
the same** — one pass — and the approximation buys nothing. Memory is 22 MB against 1.6 MB;
neither matters.

**Enumeration does not reduce the standard error on δ₂, it removes it.** The gap becomes an exact
weighted sum over all 2,535 holdings rather than a sample mean, so the ±0.010 of a 32-hand
estimate goes to zero, leaving only belief pruning (+0.0001 at `PRUNE`) and the abstraction. There
is no variance-against-time trade left to make.

##### The driver

`nash.minimax_opening` implements it. Three pieces were needed beyond §6.9.3's machinery:

* **`br.enumerate_specs`** — every holding a seat can have, with its true share of `keep_dist`,
  plus `limit` to keep the likeliest *n*. Size a run with `limit`, not `floor`: no single holding
  carries as much as 1% of the mass, so a floor of 0.01 keeps nothing at all.
* **Weighted δ₂.** Enumeration visits a one-in-a-million holding exactly as often as a common
  one, so averaging the gaps flat would silently re-weight the game to uniform-over-holdings.
  A holding's weight enters as the **root reach**, which is what makes this cheap: reach
  multiplies everything the collector accumulates and nothing the recursion returns, so the
  regrets come out weighted while the per-hand decomposition stays a conditional that sums to
  that hand's own gap. `BestResponseResult.stderr` is then exactly zero.
* **A seat filter on `RegretMatchingPolicy`.** Both seats' strategies live in one accumulator,
  so freezing a side is a serving restriction rather than a separate table.

The loop merges each seat's pass **before** the other seat moves — that ordering is the whole
difference from `solve_opening`, which merges both at the end and is therefore a simultaneous
update. Exact re-measurement is a whole extra pass a seat, so it runs only on the last cycle by
default (`measure_every`); every solve pass already reports its own δ₂ for free at the loose
`prune`, which is enough to watch a trajectory.

##### Surviving a crash, and knowing when to stop

A full run is hours, so `minimax_opening` takes a `checkpoint` path under
`resources/minimax/` and writes after every completed cycle. Two details are load-bearing:

* **The write is atomic** — a sibling temp file and `os.replace`. The failure this exists for is
  a crash, and a crash *during* the write would otherwise destroy the snapshot it was meant to
  protect. (`np.savez_compressed` appends `.npz` to any path not already ending in it, so the
  temp file is written through an open handle; passing the path would have written
  `run.npz.tmp.npz` and left the rename pointing at nothing.)
* **Resuming is exact, not approximate.** With holdings enumerated and `particles` unset there is
  no random draw anywhere in a pass, so a recovered run reproduces an uninterrupted one cell for
  cell — asserted in `test_nash.py` rather than assumed. The stored config is compared on resume
  and a mismatch raises, because continuing one solve with another's settings would blend two
  games into a number that still looks fine.

**Early stopping** watches the free per-cycle δ₂ — both seats, at the loose `prune`, already
computed by the solve passes — and stops when it has failed to beat its running best by
`tolerance` for `patience` consecutive cycles. The exact measurement is then taken on the cycle
it stops at, so stopping early still ends with a real number.

`average_drift` is reported next to it and deliberately does **not** trigger the stop. A
reach-weighted average necessarily moves like 1/t whether or not anything has converged, so a
small drift late in a run means only that the run is late — a useful diagnostic and a bad rule.

##### Pass economics, measured

| lever | effect |
| --- | --- |
| cache warming | 224 ms a holding at 100 → 189 at 400 → **162 at 1,200** |
| workers | 1 → 1,124 ms, 4 → 350, 10 → **197** (5.7x) |
| prune, *solve passes only* | 1e-5 → 201 ms; 1e-4 → 160; **1e-3 → 86 (2.34x)**; 2e-3 → 67 |

The tree and its distribution cache persist across blocks inside a worker, so per-holding cost
falls throughout a run and a full 2,535-holding pass extrapolates to about **6 minutes**, not the
8.2 a small-sample measurement suggests. Worker count beats cache warmth decisively, so do not
trade parallelism for warmer caches.

Pruning is the large lever and is safe *for the optimization*, because §10.8 measured the
collected gradient staying 0.995 cosine-aligned at 1e-3 while the value drifts; key coverage
barely moves either (213,675 → 208,435). Use 1e-3 for solve passes and `PRUNE` for the final
measurement. Combined: **~4 min a non-dealer pass, ~9 min a dealer pass**, so twenty alternation
steps is about two hours and a hundred is about eleven.

One further candidate, unmeasured but principled: `_branches_of` is the largest single cost
(6.3 s of 46 s profiled) and is dict-heavy. §6.7 records belief vectorization as 3.3x *slower*,
but that was measured against the median 13-entry belief; every search begins at a ~2,500-entry
root where the arithmetic favours arrays. A size-thresholded hybrid would target the top two
levels only.

##### What this will do to the per-play distribution — it will not make it uniform

§6.9.3 measured that solving a window pushes error into the plays immediately after it: solving
plies 1–2 raised play #4 from .046 to .059, and solving plies 1–4 raised plays #5 and #6 from
.035/.046 to .043/.057. Solving the first four plays exactly would therefore leave essentially
all of the residual concentrated in plays 5–6 — **less** uniform, not more.

The case for going further is that the leak has nowhere to go. Plays 7 and 8 hold 19,897 and
**zero** decision nodes, so once plays 5–6 are also solved the total has to fall rather than
redistribute. Since one pass already covers the whole hand, the natural design solves all plies
rather than two and then two.

The obstacle there is evidence, not time. The dealer's deep plays are ~2,464 keys a holding, each
visited once a pass, and §6.9.3 measured regret matching on one or two visits producing
confidently-wrong *pure* strategies that are worse than the base softmax. Plays 1–2 get one and
thirteen visits a holding respectively, which is why the shallow window behaves and the deep one
will not without far more passes.


#### 6.9.5 Dynamic programming over a frozen tail, and what it bought

§6.9.4's driver re-searched the whole hand on every cycle. That is the waste §6.9.1 named as
"the structural lever" and then did not remove: cost was **flat in the window** (77.8 s / 77.0 s /
77.1 s for plies 1–2, 1–4 and the whole hand), which reads as "the window is free" and actually
means "the window is being ignored" — the search runs to the end of the hand however little of it
is being optimized.

##### The fix, and why it needs the tail to stop maximizing

Past a frozen ply nobody deviates, so a tail position's value is a plain expectation over the
belief — **linear in it** — and each opponent holding's contribution can be computed once and
reused however the window strategy later reshuffles the belief. That linearity is exactly what a
`max` destroys: maximizing over a belief-weighted sum does not decompose. So `tail_value` caches
the *policy* value, not the best-response value, and the gap the solve then optimizes is
**window-restricted** — the responder may only deviate inside the window. It is not δ₂ and must
not be quoted as one; the measurement passes run unfrozen on a fresh tree.

Measured on 60 non-dealer holdings, serially:

| | cold pass | pass 1 | pass 2 | cache entries |
| --- | --- | --- | --- | --- |
| no freeze | 37.1 s | — | — | — |
| frozen at ply 2 | 114.9 s | **2.1 s** | 2.6 s | 348,465 |
| frozen at ply 4 | 63.4 s | **8.0 s** | 8.0 s | 1,180,656 |

A cold frozen pass costs *more* than an unfrozen one — it values every belief entry separately
instead of sharing the belief-level recursion — and every later pass is 8x to 50x cheaper. In the
real solve: **321 s for cycle 0, then 24–32 s a cycle.**

##### Memory is the new wall

The cache reached 7.7M entries and **9.3 GB** for a single arm at 150 holdings a seat and a
four-ply window. Running two arms in one process, alongside ten workers each holding the 671 MB
base for the measurement passes, exhausted 36 GB: the machine went to 81% idle with 20 GB in the
compressor and the second arm stalled mid-run. The DP cache trades time for memory and at four
plies the trade lands on memory.

Note also that **measuring now costs more than solving**: the two unfrozen exact passes took
1,026 s and 1,047 s of a 44.5-minute run, so 78% of the wall time went to evaluating four
policies rather than to improving any of them.

##### Results, plies 1–4, top 150 holdings a seat

| | dealer | non-dealer | sum | against baseline |
| --- | --- | --- | --- | --- |
| baseline | +0.1886 | +0.1403 | +0.3289 | — |
| simultaneous, current iterate | +0.2294 | +0.1629 | +0.3923 | −0.0634 |
| simultaneous, **average iterate** | +0.1573 | +0.1526 | **+0.3099** | **+0.0189** |

**Twelve cycles of solving the first four plies bought 0.019 of δ₂ — 5.7%.** Real, reproducible,
and small. The current iterate went the other way by 0.063, which is the textbook CFR split and
the reason §6.9.4 insists the average is the deliverable.

The window-restricted gap moved far more than δ₂ did, which is the whole lesson: solving the
window reduces what a responder can take *inside* the window, and §6.9.3 already measured that it
pushes error into the plays after it. Optimizing four of six live plies cannot do better than
that, however well it is optimized.

**Alternating converges faster on the window metric but has a worse transient.** Window δ₂ sum by
cycle — alternating 0.290, 0.649, 0.330, 0.233, **0.177**; simultaneous 0.204, 0.179, 0.232,
0.296, 0.322. Alternating spikes higher at cycle 1 (regret matching's first step is pure on one
observation a key, and folding one seat in before the other moves compounds it) and is then
clearly ahead by cycle 4. Its exact measurement was lost to the memory stall, so whether that
advantage survives into δ₂ is unmeasured.

##### What this says about the plan

The machinery now works and is fast enough to iterate. The result it produces is a 6% reduction
in exploitability from solving two thirds of the live plies, which sets a scale for the whole
approach: **the opening is not where the remaining δ₂ mostly is.** §6.9.3 measured the per-play
distribution as nearly flat and every window solve as leaking into the plays after it; this is
that finding arriving from the other direction. Extending to six plies — which §6.9.3 shows is
the whole hand, since plays 7–8 are all but forced — is the only version of this that has
nowhere left to leak, and it needs an array-backed accumulator and a bounded cache to fit at all.


#### 6.9.6 Fitting the six-ply window: packed storage and a bounded cache

Two things stopped §6.9.5: the strategy at 7.4M information sets is ~9.7 GB as
`dict[InfoKey -> ndarray(13)]`, and the DP tail cache grew unbounded to 9.3 GB and thrashed the
machine. Both are now bounded.

**`FlatAccumulator`** applies §6.9's compaction argument to the strategy: `own_ranks` is in the
key, so at most four actions can be legal and the rank-to-column map is a pure function of the
key. Four float32 columns behind an open-addressed table on the packed int64 key is **76 bytes a
slot** against roughly 1,300 — the same 7.4M-set window in 1.34 GB rather than 9.6. The per-pass
collection stays a dict, because a worker's block is small, and pools into packed storage on
merge; `test_nash.py` compares the two element-wise.

**The tail cache is now two generations** rather than an LRU: bounding memory is the requirement,
and an exact recency order would cost a dict reordering on every one of millions of hits to buy
an eviction policy barely better than "drop whatever went unused for a whole generation". Memory
is bounded at twice the limit, and eviction can only cost time — the test asserts the values come
back identical under a limit tight enough to force constant rotation.

**They want opposite configurations, which is worth stating plainly.** Freezing early gives a
large tail cache and a large saving; freezing at six leaves only plays 7–8 in the tail, which are
nearly forced, so the DP cache buys almost nothing and the run is better unfrozen and parallel.
Packed storage is what makes six plies *fit*; the DP cache is what makes a *shallow* window
*iterate*. Neither substitutes for the other.

##### The six-ply result

Whole live hand, top 150 holdings a seat, unfrozen and parallel: **8 cycles in 12.7 minutes at
1.8 GB** — against 44.5 minutes and 9.3 GB for a four-ply window in §6.9.5. The engineering
worked.

| window | cycles | δ₂ sum, current | δ₂ sum, **average** | against baseline +0.3289 |
| --- | --- | --- | --- | --- |
| plies 1–4 | 12 | +0.3923 | **+0.3099** | **+0.0189** |
| plies 1–6 | 8 | +0.4709 | +0.3260 | **+0.0028** |

**The wider window did worse.** Not by much, and with fewer cycles, but the direction is the
opposite of what §6.9.5 predicted when it argued that six plies is "the only version with nowhere
left to leak".

The explanation is evidence, and it was in §6.9.3 already. Enumeration gives every information
set exactly **one visit per cycle, permanently** — that is what makes coverage complete and it is
also what caps the evidence. So the parameter count is the whole story: 77,235 sets at 12 cycles
is 12 observations each on 77k parameters; 465,690 sets at 8 cycles is 8 observations each on
465k. Regret matching on a handful of observations produces confidently-wrong *pure* strategies
(§6.9.3), and widening the window multiplies the number of parameters suffering from it far
faster than it removes the leak destination.

So the leak argument and the evidence argument point in opposite directions, and at these cycle
counts **evidence wins**. A six-ply solve is not wrong in principle — it is under-trained, and
the fix is cycles rather than a narrower window.

##### What "top 150 holdings" is actually worth

Every run in §6.9.5 and §6.9.6 solves the 150 likeliest holdings a seat, and it is worth being
precise about how much of the game that is, because the headline numbers are all conditioned on
it. **41.4% of the non-dealer's keep mass and 44.5% of the dealer's — about 43% a seat.**

| seat | 25% of mass | 50% | 75% | 90% | 99% |
| --- | --- | --- | --- | --- | --- |
| non-dealer | 72 | 210 | 558 | 1,177 | 2,214 |
| dealer | 65 | 185 | 501 | 1,038 | 2,076 |

So 150 does not even reach the median holding: half the mass needs about 200 a seat and 90% needs
about 1,100. And the **joint** figure is smaller still — only 18.4% of deals have *both* players
holding a top-150 keep.

That matters more than a coverage footnote usually would, and the next section measures what it
costs. (An earlier draft here argued that rare holdings are *more* exploitable, from δ₂ = +0.1338
over the top 400 non-dealer holdings against roughly +0.23 sampled across the whole distribution.
Those two numbers came from different configurations and were not comparable; measured properly
below, on one model at one pruning threshold, the common holdings are the **more** exploitable
ones.)

##### A hundred cycles, which confirms it

Same configuration, 100 cycles: **91 minutes, 1.9 GB, 469,594 information sets.**

| measured at cycle | current iterate | **average iterate** |
| --- | --- | --- |
| 8 (§6.9.6 above) | — | +0.0028 |
| 19 | −0.0593 | +0.0620 |
| 39 | −0.0291 | +0.0862 |
| 59 | −0.0229 | +0.0939 |
| 79 | +0.0012 | +0.0967 |
| **99** | −0.0033 | **+0.0997** |

**δ₂ 0.3289 → 0.2292, a 30% reduction** — against +0.0189 for four plies at twelve cycles and
+0.0028 for six plies at eight. The under-training diagnosis was right, and the ordering it
predicted holds: with enough cycles the wider window wins, because the leak argument is real once
evidence stops being the binding constraint.

The shape is textbook. The average improves monotonically and decelerates like O(1/√T) — gains of
+0.062, +0.024, +0.008, +0.003, +0.003 between measurements — while the current iterate spends
eighty cycles *worse* than the policy it started from and only crosses over near the end. Anyone
reading the served strategy rather than the average would have concluded at cycle 40 that the
method does not work.

Convergence is not finished at 100 cycles: drift is still 0.0011 and falling, the window gap is
still descending (0.384 → 0.350), and the average was still gaining 0.003 per twenty cycles when
it stopped. The remaining question is what it converges *to*, and whether that floor is the
abstraction's.

Mixing settles at **22.2% of sets below 0.80 top probability**, mean top 0.893, entropy 0.194 —
close to the 19.4%/0.898/0.212 §6.9.2 measured on a two-card window at a twentieth of the scale,
which is a reassuring sign that the equilibrium's shape is a property of the game rather than of
the solver's budget.

##### Scored against the whole prior, the 30% is 6%

The strategy above is solved *and* measured on the same 43% of holdings. Scored against the full
2,535-holding enumeration — the real distribution — it holds up far less well. All four cells
below use `prune=1e-3`, so they are comparable to each other:

| population | policy | dealer | non-dealer | sum | change |
| --- | --- | --- | --- | --- | --- |
| top 150 (43% mass) | baseline | +0.2306 | +0.1533 | +0.3839 | |
| top 150 (43% mass) | solved | +0.1357 | +0.0894 | +0.2251 | **+0.1588 (41.4%)** |
| full (100% mass) | baseline | +0.2070 | +0.1528 | +0.3598 | |
| full (100% mass) | solved | +0.1816 | +0.1561 | +0.3377 | **+0.0220 (6.1%)** |

**About one seventh of the in-sample gain generalizes.** It is not zero — §6.9.2's four-ply solve
generalized not at all — but 100 cycles over 43% of the mass buys 6% of δ₂, not 30%.

Two details sharpen it. The gain is **entirely the dealer's**: +0.0254 there against −0.0033 for
the non-dealer, whose exploitability went very slightly *up* on the full population. And the
common holdings turn out to be the **more** exploitable ones (+0.3839 against +0.3598 over
everything), which is the opposite of what this section assumed before measuring it — so the
untouched 57% is not a harder tail, it is a differently-shaped one that the solved strategy simply
never saw.

Note also how much the pruning threshold moves the *comparison*, not just the values: at 1e-5 the
in-sample gain is +0.0997 (30%) and at 1e-3 it is +0.1588 (41%), because pruning inflates the
baseline more than the solved policy. That is §6.7.1's policy-dependent bias showing up exactly
where it was predicted to. Quote 30% for in-sample and 6% for the real distribution, both at
matched thresholds; never mix them.


#### 6.9.7 A temperature per card, and how many decisions are already made

§6.9 found the two seats wanting different sharpness — the dealer's optimum near 5, the
non-dealer's near 15 — which is evidence that one global scalar is the wrong shape. The card
index is recoverable from the key, so the smallest generalization is a `(2, 4)` grid indexed by
seat and own card. `FlatPolicy` now accepts one.

##### Coordinate descent over the six live cells

2^30 τ=7 table, 120 holdings a seat, one pass over the six cells that carry decisions (card #4
never does). δ₂ sum at each temperature, with the running best carried forward:

| cell | 1 | 2 | 3 | 5 | 7 | 10 | 15 | 20 | best |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| non-dealer #1 | .5156 | .4400 | .3957 | .3512 | .3359 | **.3336** | .3433 | .3536 | 10 |
| non-dealer #2 | .5898 | .4248 | .3735 | .3425 | .3336 | **.3307** | .3323 | .3346 | 10 |
| non-dealer #3 | .4172 | .3667 | .3481 | .3352 | .3307 | .3282 | **.3272** | .3273 | 15 |
| dealer #1 | .5459 | .4132 | .3693 | .3378 | .3272 | .3224 | **.3221** | .3236 | 15 |
| dealer #2 | .4610 | .3772 | .3496 | .3293 | .3221 | .3180 | **.3166** | .3166 | 15 |
| dealer #3 | .3836 | .3450 | .3312 | .3207 | .3166 | .3138 | .3118 | **.3110** | 20 |

**δ₂ 0.3359 → 0.3110, a 7.4% reduction from six numbers**, in 74 minutes. Small against §6.9's
original retuning (0.648 → 0.252) but free at serving time, and it needs no training.

The structure is the interesting part. Every cell is a clean U, and **the optimum sharpens
monotonically through the hand** — non-dealer 10, 10, 15; dealer 15, 15, 20 — with the dealer
consistently wanting more sharpness than the non-dealer at the same card. That is a real pattern
no single scalar can express, and it reads the way §11.1.3 would predict: later cards face less
hidden information, so predictability costs less and playing the best card matters more.

##### Training on the tuned grid is *worse*, and that bounds §6.9.2's claim

§6.9.2 measured a table trained at τ = 7 beating one trained at τ = 1 by 0.044 while using
thirty-two times fewer episodes, and concluded that matching training to serving is free. The
obvious next step is to train on the tuned grid as well. It loses:

| model | dealer | non-dealer | sum | keys |
| --- | --- | --- | --- | --- |
| τ=7 trained, τ=7 served | +0.1923 | +0.1436 | +0.3359 | 2,658,823 |
| τ=7 trained, **grid served** | +0.1851 | +0.1260 | **+0.3110** | 2,658,823 |
| grid trained, grid served | +0.2402 | +0.1341 | +0.3743 | **2,321,355** |

**Matching train to serve is not free after all — it is free only while the serving temperature
is still soft enough to explore.** The tuned grid is sharper than 7 in every cell, so a trainer
following it visits a narrower band of the game and finds **13% fewer information sets**
(2,321,355 against 2,658,823). Serving that thinner table well cannot recover what it never
learned: it comes out 0.063 worse than the τ=7 table served with the same grid.

The two temperatures are doing different jobs and should not be tied. **Training temperature
governs exploration; serving temperature governs exploitation.** §6.9's original sweep already
implied it without saying so — serving δ₂ keeps improving to τ ≈ 7 and beyond, while training
quality must peak somewhere below that or the table stops covering the game. On this evidence the
training optimum is at or below 7 while the serving optimum is 10–20 depending on seat and card,
and the right procedure is to sweep them separately rather than to assume one number.

This also explains the shape of §6.9.2's original result without contradicting it: τ = 1 → τ = 7
moved training *toward* the exploration optimum and serving toward its own, so both improved at
once. Pushing further separates them.

##### How many decisions are already decided

A node counts as *potentially mixed* at α when the served probability of its best move is below
`1 - α`. Over all **2,658,823** stored decisions (every stored key is a decision — the trainer
records nothing where the play was forced):

| α | flat τ=7 mixed | decided | tuned grid mixed | **decided** | nodes a solver would carry |
| --- | --- | --- | --- | --- | --- |
| 1e-1 | 709,675 | 73.3% | 378,714 | **85.8%** | 7.0x fewer |
| 5e-2 | 891,100 | 66.5% | 465,111 | **82.5%** | 5.7x fewer |
| 1e-2 | 1,179,664 | 55.6% | 646,556 | **75.7%** | 4.1x fewer |
| 1e-3 | 1,502,082 | 43.5% | 896,896 | **66.3%** | 3.0x fewer |
| 1e-4 | 1,722,403 | 35.2% | 1,088,137 | **59.1%** | 2.4x fewer |

Median top probability is 0.9959 flat and **1.0000** tuned; the tuned quartile is 0.9915.

**So freezing the obvious decisions is worth about 4.1x** — the α = 1e-2 row, where a
99%-confident best move is treated as settled and an equilibrium solver carries 646,556 nodes
instead of 2.66M. The larger factors in the table are not available: the next section shows the
equilibrium treats at most ~78% of nodes as decided, so anything above α = 1e-2 freezes nodes it
would want to mix. 4.1x is roughly the difference between §6.9.6's six-ply window being 469,594
sets at 43% of the prior mass and being affordable over all of it.

**A reduction in parameters is not a reduction in search**, and the two should not be conflated:
§10.8 measured collection as free and the belief tree as the entire cost, so freezing nodes
removes updates the solver was barely paying for. Whether 4.1x fewer nodes buys anything like
4.1x less time is an empirical question, answered in §6.9.8.

**Read the direction carefully: smaller α is the *stricter* test.** The threshold is `1 - α`, so
α = 1e-4 asks whether the top move is below 0.9999 — almost anything not numerically pure counts
as mixed, and only 59.1% of nodes get frozen. α = 1e-1 asks only whether it is below 0.9, and
freezes 85.8%. **Large α freezes aggressively; small α freezes conservatively.**

**"Decided at the current temperature" is not "decided at equilibrium",** and comparing the two
needs a matched threshold. §6.9.2 and §6.9.6 measured the *solved* equilibrium mixing at 19.4%
and 22.2% of sets below a top probability of **0.80**. At that same threshold:

| | mixed below 0.80 |
| --- | --- |
| flat τ=7 | 18.6% |
| tuned grid | **10.2%** |
| solved equilibrium | 19.4% – 22.2% |

So the equilibrium treats at most ~78% of nodes as decided, and a freeze is only defensible where
it stays under that. On the tuned grid that means **α ≤ 1e-2** (75.7% frozen); at α = 1e-1 the
freeze covers 85.8%, which is necessarily capturing nodes the equilibrium would mix. The
worthwhile saving is therefore the 4.1x at α = 1e-2, not the 7x — and even that is a
count-matching argument, which is necessary and not sufficient: the nodes *this* policy is
confident about need not be the ones the equilibrium is confident about.

**The tuned grid is over-confident relative to the equilibrium, and flat τ=7 is not.** 10.2%
against 18.6% against ~22%: sharpening for δ₂ moves the confidence profile *away* from the
equilibrium's even as it improves play. The two results are entangled — sharpening is itself what
makes a policy look more decided, so the tuned grid halving the mixed count is partly
definitional. Choose the grid for δ₂, but take the freeze threshold from the equilibrium's own
mixing rate rather than from the policy being frozen.


#### 6.9.8 Freezing decided nodes: 2x, not 4x

§6.9.7 counted 75.7% of decisions as settled at α = 1e-2 and predicted a 4.1x saving. Measured on
a real solve pass — plies 1–6, 120 holdings a seat, tuned grid served:

| freeze α | seconds | speedup | tree nodes | tree cut | info sets reached | δ₂ *(not comparable)* |
| --- | --- | --- | --- | --- | --- | --- |
| none | 40.7 | 1.00x | 3,014,080 | — | 350,120 | +0.3694 |
| 1e-4 | 24.4 | 1.67x | 1,484,024 | 50.8% | 78,710 | +0.2756 |
| 1e-3 | 22.6 | 1.80x | 1,331,493 | 55.8% | 59,995 | +0.2660 |
| **1e-2** | **20.0** | **2.04x** | 1,061,913 | 64.8% | 42,929 | +0.2508 |
| 5e-2 | 16.6 | 2.45x | 814,382 | 73.0% | 29,948 | +0.2118 |
| 1e-1 | 14.7 | 2.76x | 712,011 | 76.4% | 22,925 | +0.1895 |

**The answer is 2.04x, not 4.1x**, and the gap between them is instructive in both directions.

**Node counts fall faster than the prediction; time falls slower.** Tree nodes drop 64.8% (2.8x)
and information sets reached drop **8.2x** — far more than the 4.1x predicted, because freezing
compounds: a collapsed node removes its alternatives' entire subtrees, so downstream sets are
never reached at all rather than merely left un-updated. The census counted nodes independently
and so understated the structural effect.

**Time nonetheless improves only 2.04x, because the nodes removed are the cheap ones.** A decided
node is decided precisely because one action dominates, which tends to mean few legal plays and a
narrow belief; the survivors are the wide, ambiguous, expensive ones. Per-node cost therefore
rises as the freeze bites — 13.5 µs a node unfrozen against 18.8 µs at α = 1e-2. **A count of
parameters is not a measure of work**, which was the same mistake as reading §10.8's flat
cost-versus-window as good news rather than as a diagnosis.

##### The δ₂ column in that table is contaminated, deliberately shown, and must not be quoted

It falls from 0.3694 to 0.2508 as the freeze tightens, and none of that is the policy improving.
The freeze is applied at `_our_node`, where **"we" are the best responder** — so a frozen node is
one where the *oracle* is barred from deviating, and a hobbled oracle finds a smaller gap. The
freeze belongs to solve passes only, with exploitability measured on a separate unfrozen pass:
exactly the discipline `prune` (§6.7.1) and `frozen_ply` (§6.9.5) are already held to. Three
approximations in this search now share that rule, and each was tempting to read as a result the
first time it was measured.

##### Two implementation notes worth keeping

**Freezing the *update* buys nothing; freezing the *branch* is the whole point.** The first
version skipped the accumulator write at decided nodes and measured exactly 1.00x — §10.8 had
already established collection as free. The saving only appears when the node is collapsed
*before* any child is valued, turning up to four subtree evaluations into one, and when the
opponent's near-pure distribution is collapsed so the belief stops fanning out.

**A search setting that does not reach the workers is a knob that silently does nothing.** The
first profile of this returned 1.00x at every α with byte-identical node counts, because
`_parallel` builds its tree inside `_worker_init` and `freeze_alpha` was never passed —
the second time that has happened, after `collector_plies`. `test_best_response.py` now pins it
by result: the parallel path must agree with the serial one at both settings.

---

## 7. Module layout

```
version_3/
  DESIGN.md                  this file
  src/
    core/
      cards.py               encoding, suit rotation, rank-multiset index      [ported + new]
      pairs.py               169-class pair index, blockers (batched)          [ported + fixed]
      scoring.py             show scoring, 4-card EV vectors, crib matrix      [ported + fixed]
      pegging.py             play-phase rules: score_play, PeggingHand         [new]
      tables.py              build-once/cache-to-resources layer               [new]
      seats.py               the seat vocabulary, defined once
    stage1_discard/
      nodes.py               arrays-of-nodes for all 6-card rotations
      solver.py              logit fictitious-play fixed point; keep_dist, joint, p_flush
      report.py              where δ₁ lives, and its §8.4 invariant check
      serving.py             §5.6 round trip: real hand -> node -> discard in real cards
    stage2_pegging/
      env.py                 deal sampling + episode rollout on PeggingHand
      policy.py              info_key(), tabular policy, the heuristic family
      learner.py             Monte-Carlo self-play, head-to-head harness
      evaluate.py            peg_ev extraction, regularized coverage, shrinkage
      best_response.py       §6.7 belief-tree BR, used for δ₂ and as an improver
      features.py            φ(s, a) for §6.8 — **not built; milestone 11**
    game/
      player.py              the Player protocol every bot and the human satisfy
      driver.py              a hand, a 121-point game, and replay from a log row
      log.py                 §11.5's fixed-width records and their sidecar
    baselines/               the opponents of §11
      random_bot.py          uniform over legal discards and legal plays        (c)
      heuristic_peg.py       the §6.4 fallback policy, reused as an opponent
      ev_discard_bot.py      hand ± crib only, no peg_ev term                   (a)
      solver_bot.py          the full v3 policy
    game/
      player.py              the Player protocol every bot and the human satisfy
      driver.py              one hand, and a full 121-point game with correct show order
      match.py               mirrored-deal ladder harness (§11)
    pipeline.py              the outer loop of §4
  tests/                     1,279 tests; the whole suite runs in under 10 s
    cases.py                 hand-derived scoring cases (pure data, no imports)
    conftest.py              registers the `slow` marker
    test_show_scoring.py     ACC conformance for the show
    test_pegging_scoring.py  ACC conformance for the play
    test_core_invariants.py  §8.4 invariants: rotation round trip, blocker bounds
    test_serving.py          §5.6, the canonical -> real-cards round trip
    test_discard_gap.py      δ₁'s identities, and its stale/mixing split
    test_pegging_learner.py  deal sampling, credit assignment, the info-set key
    test_peg_ev.py           §6.6 shrinkage, CRN, the differential invariant
    test_sampling_distribution.py  goodness-of-fit on the sampler, with mutations
    test_best_response.py    compact rules pinned to PeggingHand; δ₂ properties
  resources/                 cached tables + solved policies (.npy / .npz)

  --- not built yet ---
    src/baselines/           §11's opponents (a)/(b)/(c)/(d)      milestone 9
    src/game/match.py        mirrored-deal ladder harness          milestone 9
    bench/                   microbenchmarks per §10.6             —
    gui/                     §12 — spectate, play, move review     milestone 10
```

Imports are absolute (`from version_3.src.core import cards`), run as
`python -m version_3.src.pipeline` and `pytest version_3/tests` from the repo root. Nothing
needs installing or a `PYTHONPATH`, which is why the source package is plain `src` rather than
a renamed distribution package. v2 mixed bare `import card` with `from version_2 import card`,
which only works from inside `version_2/`.

### 7.1 Table caching

The expensive build-once tables go to `resources/` and are loaded on subsequent runs:

| table | cost | size |
| --- | --- | --- |
| card-pair counts (64×169 and 169) | <0.1 s | 45 KB |
| 4-card rotation mapping (270,725 entries) | 1.0 s | 3.7 MB pickle |
| 4-card show EV vectors (crib / non-crib) | 3.7 s each | 16,432 float32, 66 KB |
| 169×169 crib pair matrix | 0.6 s | 114 KB |
| 6-card rotation counts (C(52,6) combos) | ~10 min (est.) | ~30 MB |

All but the last are measured; the whole set builds in about 9 seconds, so the caching exists
for convenience rather than necessity until the 6-card enumeration lands in milestone 2.

And the solver's own outputs, which the bots (§11) and the GUI (§12) load rather than re-solve:

| artifact | size |
| --- | --- |
| `discard_weights` (963k × 15 × 2 seats, float32) | ~116 MB |
| `keep_dist`, `p_flush` (1820 × 2 each) | negligible |
| `peg_ev` (1820 × 2) + per-cell standard errors | negligible |
| pegging policy (tabular dict or torch state dict) | varies by §6.8 model |

Each is written with a **content hash and the solver version**, which is what §11.5's log
sidecar records so a stored corpus stays interpretable.

Every builder takes a `limit` for smoke tests (enumerate a prefix of the combinations) — this
produces *wrong* weights and is only for wiring up the pipeline quickly. Flagged loudly.

---

## 8. Diagnostics and validation

1. **Rules conformance (written first, `version_3/tests/`).** `cases.py` holds the expected
   scores as pure data with the arithmetic that produced each one, so the numbers can be
   audited without reading the implementation. It covers the 29 hand, the 28 hand, both v2 run
   bugs, 4-vs-5-card flushes in hand and crib, nobs hit/miss/in-crib, his heels being excluded
   from the show, and for the play: 15/31/pair/trips/quad, out-of-order runs, runs resuming
   after a duplicate, no K→A wraparound, go/last-card bookkeeping and who leads after a reset.
   Plus invariants over random hands (every card played once, the count never exceeds 31, a 31
   suppresses the last-card point) and an exhaustive `-m slow` check that no hand scores 19,
   25, 26 or 27 and that 29 is the maximum.
2. ~~**v2 parity.**~~ **Not done, and now largely moot.** The idea was that stage 1 with
   `peg_ev = 0` should reproduce v2's discard *structure*. It was never run, and two things
   overtook it: v2's scoring is wrong in ways that change hand values (§2.3), and v2's solver
   would take hours to produce a comparison set. What replaced it as the real external check is
   §8.3's known-value work — the mean random hand came out **4.7692** against the published
   4.77 — plus the exhaustive `-m slow` sweep of all C(52,5) hands.
3. **Known-value checks.** Expected hand values for classic keeps (5-5-J-x, 4-5-6-x) against
   published cribbage tables — these are exact and are the strongest external check available.
   Pegging averages are a weaker check and should be treated as a smell test, not a target:
   published figures vary by source and by the strength of play assumed, but the dealer should
   come out clearly ahead of the non-dealer, and the two together should total in the low-to-mid
   single digits per hand. **Pin the actual reference numbers before using them as a test**;
   asserting a figure nobody has checked turns this diagnostic into a source of false alarms.
   What v3 currently produces, for the record rather than as a target: **dealer 3.74,
   non-dealer 2.43** per hand under self-play with the trained tabular policy.
4. **Solver invariants.** The scoring tests do not touch stage 1 or stage 2 at all, and these
   are cheap to assert continuously: blocker counts for a 6-card hand sum to `C(46,2) = 1035`;
   the 169 pair-class counts sum to `C(52,2) = 1326`; `keep_dist` and each node's discard
   weights sum to 1; `peg_ev` is a differential, so the `keep_dist`-weighted means of the two
   seats must be equal and opposite; the §5.6 round trip returns cards from the original hand;
   and δ₁ is non-negative by construction, so a negative value means the policy and the EVs
   were computed against different opponent distributions.
5. **Convergence traces.** Implemented in `pipeline.OuterStep`: per outer iteration the two
   tolerances, the episode budget, τ, δ₁ split into stale and mixing, the L1 drift of
   `keep_dist`, the `keep_dist`-weighted L2 drift of `peg_ev` against its calibrated noise
   floor, the contraction ratio ρ, and the geometric estimate of what is left to travel.
   Two lessons are baked into that list. Judge convergence on δ₁'s **stale** part — the total
   includes the temperature-dependent mixing term and makes the test a temperature detector.
   And compare drift to the noise floor on the **same weighting**; measuring one as a weighted
   L2 and the other as an unweighted RMS made the check unfireable until it was found.
6. **Ablation. Run; the term is wired in and worth almost nothing.** Solving with and without
   the `peg_ev` term does change the discard policy — the term spans about 1.9 points across the
   15 discards of a single hand (§5.6's serving path reports it per option), and the solved
   policies differ. What it does not change is the score: end-to-end, (b) versus (a) is
   **+0.008 ± 0.015 points/hand** (§11.1.1), which is zero to the precision measured.

   The two facts are consistent, and the reconciliation is the finding. The term is large where
   it is *flat* — it shifts most of a node's 15 options by a similar amount, and §3.0's argument
   about his heels then applies to the bulk of it: a constant per-node offset cannot move an
   argmax. What survives is the *spread* of the term within a node, which is small, and it only
   changes the decision on nodes where the show-EV race was nearly tied — where, by construction,
   picking the loser costs almost nothing. Goal 1 is implemented and correct; it is the premise
   that a pegging-aware discard is worth much that the measurement contradicts.

   The logs make this concrete rather than argued. Running (a) and (b) over an identical deal
   stream and diffing the hand records, **the two policies throw different cards on 9.5% of
   hands** — the term is emphatically wired in and changing decisions — and those 9.5% are
   collectively worth 0.008 ± 0.015 points a hand. A term that moves a tenth of the decisions
   and none of the score is the signature of choosing between near-ties.

---

## 9. Approximations relative to an ideal solver

### 9.1 The ideal reference

The exact object v3 is approximating is a Nash equilibrium of the full one-hand game: deal 6
cards to the dealer and 6 to the non-dealer, both discard 2 knowing only their own 6, then cut
a starter from the 40 that remain.

```
C(52,6) × C(46,6) × 40  =  20,358,520 × 9,366,819 × 40  ≈  7.6 × 10¹⁵ deals
```

An ideal solver would compute, for each of the 20,358,520 six-card hands a seat can hold, the
equilibrium mixed strategy over its 15 discards, integrating over all **9,366,819** hands the
opponent could simultaneously hold and every resulting pegging sequence, with both seats'
strategies mutually best-responding. Nothing about that is tractable; the whole of §§3–6 is a
sequence of reductions away from it. This section says which reductions are free and which
cost something.

### 9.2 The reduction ladder

| what | ideal | v3 | factor | free? |
| --- | --- | --- | --- | --- |
| our own 6 cards | 20,358,520 hands | 962,988 suit rotations | 21× | **exact** |
| opponent's holding, at discard time | 9,366,819 hands per hand of ours | 169 discard classes + blocker counts | ~55,000× | **lossy — the big one** |
| the starter | joint with both hands, 40 cards | integrated analytically into the 4-card EV tables | — | near-exact (§9.4.4) |
| a keep, for pegging | 270,725 four-card hands | 1,820 rank multisets | 149× | **exact** (§9.3) |
| a pegging decision point | the full play history | `(seat, count, own ranks, pile tail, opp cards left, go)` | large | **lossy — the other big one** |

The single biggest approximation in the design is the second row. Collapsing 9.4M possible
opponent holdings into a 169-entry marginal is what makes stage 1 tractable at all, and it is
where a careful reader should push first.

### 9.3 Reductions that are exact, and why

Worth separating out, because it is easy to mistake these for approximations and spend effort
"fixing" something that is already tight.

1. **Suit rotation of the 6-card hand.** The deck is symmetric under relabelling suits, and the
   starter is averaged over a set that is symmetric too, so two hands in the same rotation class
   have identical EVs for every discard. Free 21× reduction.
2. **Pegging ignores suits — exact for two of the three channels suits could matter through.**
   *Scoring* is purely rank-based: 15s and 31s use values, pairs and runs use ranks, and there
   is no flush or nobs in the play. *Deck composition* is suit-independent too: how many cards
   of each rank remain depends only on how many of each rank you hold, never on which suits, so
   holding the 5♣ rather than the 5♥ tells you nothing extra about the opponent's ranks. The
   third channel — **the opponent's strategy is suit-aware** — is not free, and is treated as a
   real approximation in §9.4.3.
3. **Adding hand EV and crib EV as separate starter-averaged terms.** One starter drives both,
   so these look like they should be computed jointly. Linearity of expectation says otherwise:
   `E[hand + crib] = E[hand] + E[crib]` whatever the dependence. Exact for the mean — which is
   all goal (3) asks for. It would matter only for a variance- or endgame-aware objective.
4. **Carrying his heels as a separate per-node term.** §3.0. It stays out of `score_show`,
   because it is not a show rule — but it is added to the node EV rather than dropped. Since it
   is constant across a node's 15 discards it changes no decision, so this costs nothing in
   accuracy and buys reported EVs that match realized game results.

### 9.4 Approximations, ordered by expected cost

**9.4.1 — The opponent's discard is a 169-class marginal.** The largest one. Stage 1 models the
opponent's discard as a draw from a single 169-entry vector, corrected only by card removal for
our own 6 cards. Three things are lost: (a) their discard is correlated with their whole hand,
not just with its marginal frequency; (b) the pair class records *suited/offsuit*, not which
suit, so the crib's two **suit-sensitive** scores are right on average across the population but
wrong conditional on our own suits; (c) the correlation between the two hands induced by their
coming from one deck is reduced to first-order card removal.

Point (b) got worse in v3, and it is worth being explicit about why. v2 scored no nobs at all
(§2.3.3), so the crib had exactly one suit-sensitive rule — the 5-card flush. v3 adds nobs, which
is a second one. Neither is catastrophic: nobs is capped at 1 point (only one suit can match the
starter, so at most one crib Jack scores it), and by symmetry the *choice* of which Jack to
discard is unaffected — J♥ and J♠ are interchangeable. What the abstraction cannot see is the
conditioning on our own suit distribution: holding many hearts makes a heart starter less likely,
which makes our discarded J♥ slightly less likely to make nobs. Same family of error as the
flush, same removal path below, and it compounds with the mismatched starter conditioning of
§9.4.5. *Removal path:* importance-sample actual
opponent 6-card rotations (963k of them, weighted by compatibility with our hand) for a subset
of nodes and diff against the 169-class answer. That is an unbiased measurement of this bias and
is the single most valuable validation in the document.

**9.4.2 — The two hands are drawn independently and rejected, not dealt jointly.** Milestone 7
fixed the larger half of what used to be here; what remains is narrower and worth stating
precisely.

**Fixed.** The discards are now blockers. Stage 1 emits `keep_discard_dist`, a
`1820 x 169 x 2` joint over (keep, discarded pair class), so a sampled hand carries all **six**
of its ranks rather than only the four kept. Feasibility is checked across all twelve cards on
the table. A hand of four aces can no longer be dealt opposite an opponent who discarded one —
`test_discards_block_when_the_joint_is_supplied` pins that, having previously pinned the
opposite. The discard keeps its full 169-class identity rather than collapsing to one of the 91
rank pairs: blocking needs only the ranks, but the suitedness is evidence about whether the
opponent kept a flush (§9.4.3), and discarding that to save a few megabytes would make the
signal harder to recover downstream.

**Still approximate**, in three ways, in rough order of size:

  * *The two seats are drawn independently and infeasible pairs rejected.* That converges to
    `joint_nd(a) · joint_d(b) · 1[feasible]`, renormalized — **not** to the distribution of
    hands a real deal produces, in which the two hands are correlated through the deck they
    came from. `test_sampling_distribution.py` verifies the sampler hits the first of these
    exactly; the gap to the second is unmeasured.
  * *Feasibility is a 0/1 test where the truth is a weighting.* The correct object is
    `P(opponent holds b | I hold these six)`, proportional to `keep_dist[b]` times the number of
    ways `b` can be dealt from the remaining deck. Rejection replaces that with an indicator —
    the same blocker reweighting stage 1 already does properly for discards in §5.2, not yet
    done here.
  * *Rank feasibility is necessary but not sufficient.* The sampler reasons in ranks and pair
    classes, so it cannot see that two seats have been handed the same physical card: two
    suited discards of the same rank pair could both imply the 5♥. Rank counts permit it;
    a deck does not.

The measurable symptom of the second and third is that the seats' population means (§6.6) miss
being exactly opposite by a small consistent margin, because the accepted opponent distribution
ends up conditioned slightly differently for each seat.

*Removal path.* The fully unbiased version deals 6+6 from a real deck and runs both discard
policies to get the keeps — which removes all three at once, since it never leaves card space.
It is slower and belongs in a validation harness rather than the training path: run it
periodically, compare against the sampler, and treat any divergence as a measurement of what
this approximation costs.

**How much the fix was worth (measured, milestone 7).** δ₂ was computed for the same policy on
the same hands, once with the belief conditioned on four ranks and once on all six:

| seat | blind belief | corrected belief |
| --- | --- | --- |
| non-dealer | 0.8594 ± 0.0303 | 0.8173 ± 0.0240 |
| dealer | 0.8162 ± 0.0319 | 0.8133 ± 0.0293 |

**The correction moves δ₂ by less than the sampling error.** The defect was real — the sampler
genuinely dealt hands that cannot exist — but its effect on exploitability is small, a few
percent at most and not resolved at 60 hands per seat. Worth having fixed, because a sampler
that deals impossible hands is a bad foundation to build the rest on; worth knowing it was not
what stood between the solver and playing well.

**9.4.3 — The opponent's flush is not modelled in the pegging priors.** This is the one channel
through which suits leak into the play (§9.3.2), and it is a distributional effect, not a
scoring one. Roughly **11% of six-card hands contain a possible 4-card flush**
(`4·[C(13,4)·C(39,2) + C(13,5)·39 + C(13,6)] / C(52,6)`), and a player who keeps one is keeping
four cards of a suit rather than four cards chosen to maximize rank value. Their kept *ranks* are
therefore drawn from a visibly different distribution — less concentrated on 5s and connected low
cards, more likely to be awkward to peg with. `keep_dist` averages the two populations together
and loses that.

**Externally validated.** Cribbage Forum's *Card frequency in cribbage* tabulates how often
each rank survives the discard, from three independent sources — Craig Hessel's calculation,
Tim Schempp's simulation, and George Rasmussen's record of his own over-the-board games. Our
`keep_dist` agrees to **0.69 points mean absolute error for the non-dealer and 1.14 for the
dealer**, against sources that disagree with *each other* by up to 2.4 points. It reproduces
pone's five at 38.5% exactly, and gets both large seat asymmetries right: the non-dealer keeps a
five far more often than the dealer (38.5% against 28.8%) and a king far less (15.2% against
25.0%). That is an outside check on the whole stage-1 solve, not merely on a feature, and it is
the strongest independent evidence the discard policy is right.

**Audited, and correct where it is claimed to be.** `p_flush` reproduces the node table
exactly: weighting all 963k nodes by node weight and the solved discard policy, the fraction of
kept hands that are four-flushes is **6.3314% for the non-dealer and 5.9738% for the dealer**,
and `p_flush` implies the same to five decimal places on both seats. It is also zero for every
one of the 1,105 rank combos containing a repeated rank, as it must be — two cards of one rank
cannot share a suit. The sampler's realized rates match those targets (z = +1.35 and −0.10 over
120,000 deals). None of this was covered before: the suite tested which *hands* are sampled and
how the bucket is derived, never how often a flush actually turns up.

**One approximation the audit did surface.** The two seats' flags are drawn as independent
Bernoullis given their rank combos, which ignores suit blocking between the players — two
four-flushes need eight cards from at most two suits, so the joint is suppressed relative to
independence. The error is bounded by the size of the joint itself, about 0.38% of deals, and it
can only act through the *opponent's own* play, since §6.5 forbids either policy from seeing the
other's flag. Correcting it would mean sampling suits rather than a flag, which is the thing
§9.4.1 exists to avoid.

The deliberate asymmetry in how v3 handles this:

- **Not** a separate class in the priors. `keep_dist` stays `[1820, 2]`; splitting it into
  flush/non-flush would double the cells that §4.3's `tol⁻²` episode budget has to fill, for a
  population that is ~11% of hands.
- **Yes** a training feature for the learner. `info_key` (§6.3) gains a coarse bucket of how
  likely the opponent is to be on a flush, which the acting player can compute legitimately from
  its own suits: holding few cards of a suit means more of that suit are unseen.

Making a feature the policy conditions on that the prior does not track needs one small bridge,
or self-play has nothing to set the feature from. Stage 1 emits an auxiliary
`p_flush[1820, 2]` — the probability a keep in that rank class was a flush keep, one float per
cell, aggregated from the `flush_keep` column of §5.1. Deal sampling (§6.5) draws the flag from
it, and §6.7's belief carries it, so the policy, the priors and the best-response evaluation all
condition on the same thing. That is a marginal, not a new class of hand.

Two guardrails. The feature must be derived from the acting player's **own** cards — feeding in
the opponent's actual flush status is a clairvoyant feature that would corrupt the policy and
make §6.7's BR meaningless. And every feature added to `info_key` multiplies the tabular state
space, so this one ships with a measurement: does δ₂ actually fall? If not, drop it.

**9.4.4 — The pegging information set drops the play history.** §6.3's key cannot represent
"they led a 4 and then passed on 21", so the learner cannot infer the opponent's hand at all —
the exact thing v2's notes wanted ("try to figure out which of the ~20k suit rotations the
opponent is in"). Also truncates `pile_tail` to 4, losing runs of 5+ inside one count, which is
rare. This is the biggest *strength* loss even though 9.4.1 is the biggest structural one, and
§6.7's belief machinery already computes the posterior the abstraction throws away, so the
upgrade path is short.

**9.4.5 — Starter conditioning sets do not match.** `hand_ev` averages the starter over the 46
cards we cannot see, which is correct for our seat. The 169×169 crib matrix averages over the 48
cards outside the crib, which is not conditioned on our 6 at all. The truth is uniform over the
40 cards in neither hand. Second-order, but it is a genuine inconsistency between two terms that
get added together, and it is cheap to at least measure.

**9.4.6 — `peg_ev` is keyed on the keep, not on (keep, discard).** §3.1. The discard removes two
more cards from the opponent's possible holdings; that conditioning is dropped.

**9.4.7 — Self-play Monte Carlo is not an equilibrium solver.** In an imperfect-information game
it converges to a fixed point that need not be an equilibrium, and can cycle. §4.4's `ρ̄ ≥ 1`
check is the detector; `RegretMatchingLearner` and §6.7's double-oracle step are the remedies.

**9.4.8 — Monte-Carlo error and shrinkage bias in `peg_ev`.** §6.6 deliberately pulls
poorly-sampled combos toward the seat mean. A chosen bias-variance trade, quantified by the
standard errors §4.5 already tracks.

**9.4.9 — Belief truncation in the best-response evaluation.** §6.7 prunes low-probability
opponent hands; the truncated mass is carried as an explicit error term rather than silently
renormalized.

**9.4.10 — No endgame or board position.** Out of scope per goal (3). Worth noting what it costs:
maximizing expected points is not the same as maximizing win probability near the end of a game,
and it also makes the non-dealer-counts-first ordering at the show irrelevant, which it is not
in a real game.

### 9.5 What the gap measures do and do not cover

§4.2's `gap` is computed *inside* these abstractions. A best responder restricted to the same
169-class view of the opponent and the same pegging information set is all it can find. Nothing
in it detects 9.4.1 or 9.4.3 — those need the out-of-model checks named in their removal paths.
Driving `gap` to zero means "converged", not "correct", and the two should never be conflated in
a report.

---

## 10. Performance and profiling

version_2's "for now, screw vectorization" was the right call for a prototype, but it is why a
stage-1 pass takes hours, and v3 runs stage 1 *repeatedly* inside the outer loop. The target is
that stage 1 stops being the bottleneck — the outer loop should be waiting on stage 2's episode
budget (§4.3), which is the cost that is irreducibly quadratic in the tolerance.

Everything in this section is a **hypothesis with a benchmark attached**. v2's real lesson is
that hand-written inner loops lose to standard library kernels even when they do less work, and
that is exactly the kind of claim that has to be measured rather than assumed.

### 10.1 Where the time goes

| work | shape | when | first choice |
| --- | --- | --- | --- |
| 6-card rotation counts | C(52,6) combos, canonicalize each | one-time, cached | batch canonicalization over arrays |
| 4-card tables (rotation map, EV vectors, crib matrix) | 270,725 combos | one-time, cached | numpy, then cache |
| **stage-1 blockers** | (chunk, 169) gathers + scatter-add | per inner iteration | **the dominant cost — see 10.3** |
| stage-1 crib EV | 963k × 15 × 169 | per inner iteration | dense GEMM — see 10.2 |
| stage-1 softmax + `keep_dist` | (N, 15) reduce + scatter | per inner iteration | `bincount` |
| **stage-2 episodes** | 600k × ~5 decisions | per outer iteration | **90% of an outer iteration: 54 s training + 45 s evaluating — see 10.5** |
| §6.7 best-response trees | hundreds of hands × ~2–6 × 10⁵ nodes | every few outer iterations | ~1.2 s/hand after caching; see 10.5 |

The one-time table builds are already the v2 approach (precompute into `resources/`) and it
works; the 6-card enumeration is the slow one at ~10 minutes of pure Python.

### 10.2 Crib EV: make it a GEMM — but it is not the bottleneck

> **Measured (milestone 2).** The GEMM prediction below holds: it beats the numpy gather by
> **8.2×** single-core. But the premise that crib EV is *the dominant cost* was wrong — it is
> **~8% of a stage-1 pass**. The blockers are ~68%. Benchmarking the thing the design pointed
> at is what revealed the design was pointing at the wrong thing.

`crib_ev[n,d] = W[n] · CRIB[pair_idx[n,d]]`. The obvious implementation gathers
`CRIB[pair_idx]` into `(chunk, 15, 169)` and contracts — but that materializes ~41 MB per chunk
and is memory-bound, doing almost no arithmetic per byte moved.

The alternative computes **all** 169 classes and throws most away:

```
all_ev = W @ CRIB.T          # (chunk,169) @ (169,169) — one dense GEMM, straight into BLAS
crib_ev = take_along_axis(all_ev, pair_idx, axis=1)     # keep the 15 we wanted
```

That is 11× the FLOPs — 963k × 169 × 169 ≈ 27.5 GFLOP for a full pass — and it will very likely
still be faster, because a threaded BLAS `sgemm` runs at tens of GFLOP/s while a strided gather
runs at memory bandwidth. This is precisely the "hand-written loses to the standard kernel"
case, and it is worth benchmarking both because the answer decides the shape of the whole
solver loop.

### 10.3 numpy traps to check for

> **Measured (milestone 2).** One trap dominates everything else here and it is not on the
> list below: **gathering a large intermediate and then reducing it.** It appeared twice, in
> the crib-EV contraction and again in the blockers, and both times the fix was to avoid
> materializing the intermediate at all — contract straight into BLAS, or accumulate the
> reduction one slice at a time. The blocker fix alone was 1.6× on the kernel and ~25% off the
> whole pass. Arithmetic was never the constraint; moving bytes was.

- **`np.add.at` is very slow.** It is an unbuffered `ufunc.at` and can be 10–100× slower than
  the alternative. Both the blocker inclusion/exclusion (§5.4) and the `keep_dist` aggregation
  (§5.5) are written as scatter-adds. Use `np.bincount(flat_index, weights=..., minlength=...)`
  reshaped instead, which is a single pass in C.
- **float32 softmax over 963k × 15.** Subtract the row max (v2 already does) and accumulate the
  normalizing sum in float64. The EVs themselves are fine in float32; the reduction is not.
- **Layout.** Keep the 169 axis last and arrays C-contiguous, or the GEMM in 10.2 silently
  copies. `int16` for pair and combo indices, `float32` for EVs — ≈200 MB total (§5.1).
- **Fancy indexing copies.** `CRIB[pair_idx]` allocates; prefer `np.take(..., out=buffer)` with
  a reused buffer inside the chunk loop.

### 10.4 Dependencies, and when to reach for each

`setup.cfg` and `requirements.txt` now list numpy, pandas, numba, scipy and **torch**. Torch is
new for v3 — version_2 had no machine learning in it, so there was nothing to justify the
dependency. **None of numba, scipy or torch is currently installed in the working environment**
(only numpy is), so `pip install -e .` is a prerequisite for measuring any of this.

| tool | use it for |
| --- | --- |
| numpy / BLAS | anything expressible as batched linear algebra — all of stage 1 |
| torch | the §6.8 learner *and* as an array library: the same chunked GEMM runs on GPU, and batched episode rollouts are natural as masked tensor ops |
| scipy.sparse | §6.7's belief propagation if it is reformulated as level-by-level sparse matrix products — which is where v2's notes were already heading with adjacency matrices |
| numba | the irreducibly scalar and recursive parts: `score_play`, the `PeggingHand` loop, the BR recursion |

> **Measured (milestone 2): numba is not worth it for stage 1.** A hand-written JIT gather
> kernel for crib EV is 3.97× faster than the GEMM *with 14 threads*, but **0.90× — slightly
> slower — on a single core**. The entire advantage was thread count, not the kernel, and
> stage 2's episode budget is the better claim on those threads. Since the kernel is only ~8%
> of a pass, adopting it would change a stage-1 pass by −0.9% in exchange for a dependency and
> a second implementation to keep in sync. **Stage 1 stays pure numpy.** The finding does not
> transfer to stage 2, which is genuinely scalar and recursive — that is still numba's case to
> win or lose on its own measurement.

Two notes on torch specifically. It is worth considering for more than the model — it covers
both the "JIT the scalar loop" and the "GPU the GEMM" needs with one dependency, which is a real
argument against also reaching for numba. And on this machine (darwin/Apple Silicon) the MPS
backend is float32-only in practice, which interacts with 10.3's advice to reduce in float64 —
keep reductions on CPU or in float64 explicitly.

Before JIT-ing an episode loop, **try the batched-array form first**: thousands of independent
pegging episodes vectorize across the batch even though a single episode does not. That keeps
one implementation instead of two.

Where a JIT'd or GPU kernel does land, keep the pure-Python reference and test them against each
other. §8's conformance tests are written against the reference implementation; a
`--kernel=python|numba|torch` switch is what keeps the fast path honest.

### 10.5 Stage-2 throughput: measured, and why batching is not the first lever

Milestone 4 measured the self-play loop at **79 us/episode** single-core after cheap scalar
fixes (a neighbour-scan `legal_plays` instead of set-and-sort, plain-int rank values instead of
numpy scalars, inverse-CDF sampling instead of `rng.choice(p=...)`). The decomposition:

| | us/episode | share | vectorizable? |
| --- | --- | --- | --- |
| game mechanics (legal plays, scoring, transitions) | 34 | 44% | yes |
| policy lookup + softmax | 30 | 39% | **no — a dict keyed by a python object** |
| cold-key heuristic priors | 6 | 8% | partly |
| deal sampling | 5 | 6% | yes |

**A batched episode player is capped at about 2x by Amdahl** unless the policy store is
rewritten too. Half the cost is the tabular lookup, and a `dict[InfoKey, ndarray]` does not
vectorize at any batch size. Going past 2x means encoding `InfoKey` as an int64 — every field
fits in ~45 bits — and replacing the dict with an open-addressed hash table over numpy arrays.
Batching also has to handle desynchronization: hands differ in length as gos and resets land at
different times, so lanes need masking and some go idle.

**For the tabular learner specifically, numba is the better lever**, which is what §10.4
predicted when it said the stage-1 result does not transfer. The episode loop is tight integer
and list work with data-dependent branching — the shape numba is good at and batched numpy is
bad at — and numba's typed dicts mean the policy lookup compiles too, so it attacks all of the
cost rather than half. One implementation, no lockstep masking.

**But batching is not wasted work, because §6.8 needs it anyway.** Model classes 3–5 (linear,
trees, torch) all evaluate features as a batch, so a batched environment is a prerequisite for
the bake-off rather than only a throughput optimization. The int64 key encoding is likewise
useful on its own: it turns the policy table into an array, which helps the tabular learner and
is required by every other model class.

So the order that gets the most from each piece of work: **scalar fixes (done) → numba if
tabular throughput blocks milestone 5 → int64 keys and a batched stepper as part of milestone
11, where they are needed regardless.** At 79 us, §4.3's budget of ~2M episodes is about 2.5
minutes, so nothing is blocked today.

### 10.6 Harness

- `version_3/bench/`, one microbenchmark per row of 10.1, reporting ns/element so numbers are
  comparable across machines and chunk sizes.
- Record to `resources/bench.json`; fail loudly on a >20% regression.
- `cProfile` for Python-level work; for numpy, per-phase `time.perf_counter` is more informative,
  since the time disappears inside single ufunc calls that a profiler reports as one line.
- **Profile at the real shapes.** A 4096-node chunk has completely different cache behaviour
  from the full 963k, and tuning on the small one will pick the wrong implementation.

---

### 10.7 The compiled trainer (`src/stage2_pegging/fast.py`)

§10.5 measured stage-2 training at **15,600 episodes a second** and found nothing to remove: the
cost was interpreter overhead spread evenly rather than a hot spot, and every structural fix
measured small — batching 0.9x, grouping by keep 1.04x, belief vectorization 0.3x. A flat profile
has only one exit, which is to stop interpreting.

**A layout a kernel can reach.** `dict[InfoKey -> ndarray]` cannot be touched from compiled code.
`FlatTable` is an open-addressed table over the int64 key `encode_key` already produces — `keys`,
`totals`, `counts` as flat arrays, linear probing on a multiplicative hash, doubling past half
full.

**The rules in the kernel too.** Replacing only the lookup is capped at 1.4x by Amdahl, since the
decision path is 31% of training. `play_batch` plays whole hands in compiled code — legality,
scoring, gos, resets, the table probe, the prior blend, the softmax, the CDF walk, and the suffix
returns — and hands back flat arrays of decisions.

**Then whatever became the new bottleneck.** Each fix exposed the next, and the order was
dictated by measurement rather than by guesswork:

| | before | after |
| --- | --- | --- |
| play only | 76 us/hand | **1.7 us/hand** (44x) |
| deal sampling | 9.59 us/deal (`sample`) | 0.65 (numpy block), then **0.28** (kernel) |
| rehash on growth | python loop | compiled — 181k eps/s across a growing run became 445k |
| capacity estimate | linear in episodes | `min(700*sqrt(n), 171400*n^0.169)`, fitted to seven runs |

Compiled play alone made deal sampling **93% of the run**, which is Amdahl arriving on schedule:
the 44x kernel was worth 4.2x end to end until the sampler was vectorized too.

**Multiprocessing.** `train_table_parallel` shards by seed across processes. macOS starts them
with **spawn**, not fork, so nothing is inherited and everything crossing to a worker is paid for
explicitly — which is why the base table goes by memory-mapped file (one physical copy in the
page cache) rather than through the pool. `play_batch` therefore reads a **read-only base table
plus the writable one** and writes only the second; pooling on read is exact rather than
approximate, because a sum and a count add. Rounds pool between workers to bound staleness.

**The compaction: 216 bytes a slot to 40.** Measured on a four-million-episode table, a
rank-indexed row wasted most of itself:

| per slot | bytes | share |
| --- | --- | --- |
| key (int64) | 8.0 | 3.7% |
| **cells actually written** | **24.0** | **11.1%** |
| legal, never visited | 14.2 | 6.6% |
| structurally impossible | 169.8 | 78.6% |

Per *live* key at the table's natural load of 0.32 that is 677 bytes, of which **24 carry a
learned value** — 3.5%. The fix costs nothing: `own_ranks` is already in the key, so at most four
ranks can ever be legal and the rank-to-column map is a pure function of the key (`_column_of`).
With float32 totals and uint32 counts — u16 would overflow past a billion episodes, since visits
per key grow like sqrt(E) — a slot is 40 bytes and a live key 125. δ₂ was unchanged at
+0.776 ± 0.037, and throughput rose ~7%, because a 40-byte slot touches one cache line per probe
where a 216-byte slot touched several.

**Where it ended up.**

| | episodes/s | note |
| --- | --- | --- |
| interpreted (§10.5) | 15,600 | |
| compiled, one core | ~478,000 | 30x |
| compiled, 10 workers | **2,670,000** | sustained over 2^30 episodes, 16 rounds |

2^30 episodes: **402 seconds**, 5,764,561 information sets, 671 MB of table, 4.5 GB peak RSS.
The same run interpreted would be about 19 hours.

**Serving.** `FlatPolicy` implements the policy protocol directly over the arrays. Expanding a
5.8M-key table into `dict[InfoKey -> ndarray]` to answer a question would cost ~3 GB to do what
230 MB of arrays already does, and `best_response` only ever calls `distribution`.

**What this deliberately does not do.** Workers hold private tables and pool by summation rather
than writing into one shared table. Lock-free concurrent updates (Hogwild) would remove the merge
and the per-worker memory, but insertion into an open-addressed table is not benign under a race
the way `+=` is — two workers can claim the same empty slot or corrupt a probe chain — and CPU
atomics are not reachable from numba's nopython mode. That is a real option only with a frozen,
pre-enumerated key set.

**This is a second implementation of the pegging rules, which is the failure this project has hit
more than any other** — a closed-form endgame that hard-coded `opp_said_go`, a display that
invented suits, a ladder index that skipped its miss check, and six separate confusions of seat
with role. So `tests/test_fast_kernel.py` checks it against `PeggingHand` and `TabularPolicy`
move by move rather than on final scores: same deals, same plays, same points, same decisions,
same returns, with a fresh table and a trained one; the update path compared cell by cell after a
thousand interleaved hands; both new samplers compared as distributions per seat; and the layered
read compared against reading the merged table. That discipline earned its keep — the kernel
sampler's first version wrote seat 0 into the dealer's output when `DEALER == 1`, producing hands
that were legal, feasible and drawn from the wrong seat's distribution, visible only as a 0.027
shift in the rank marginals.

### 10.8 Cost of a §6.9 descent iteration

An iteration is: for each seat, one best-response pass over N hands that both measures δ₂ and
collects the advantages. At 40 hands a seat it took **134 seconds**, which is the wrong order for
running a hypothesis a day.

**Collection is free.** Ten hands cost 21.9 s with the collector attached and 22.4 s without, on
identical node counts — the advantages are numbers the search already computes, so recording them
is a dictionary update. Anything spent optimizing the *updater* would have been spent on 0% of
the runtime. The cost is the belief tree, and inside it:

| | tottime | calls |
| --- | --- | --- |
| `_branches_of` (Bayes split) | 6.3 s | 679,608 |
| `_our_node` | 4.2 s | 1,139,531 |
| `_their_node` | 2.9 s | 679,608 |
| `apply_play` | 2.8 s | 2,792,836 |
| `_split` + `_renormalize` | 3.8 s | 2.8 M |
| **the policy itself** (`FlatPolicy._values`) | **1.0 s** | 355,336 |

Belief bookkeeping, not policy queries — the model is 12% of a pass, so a faster policy buys
almost nothing here.

**Two levers, and only one of them was free.**

*Parallelism.* Collection had been forced to `workers=1` because the accumulator is one mutable
table. Making the unit of work a block of hands, with an empty accumulator crossing in each job
and the filled one merged on return, lifts that — and the merge is exact, because every entry is
an unnormalized reach-weighted sum. Pool startup turned out to be negligible (0.7 s for ten
workers; the 671 MB policy pickles in 0.1 s), so what remains is hand-cost variance across only
40 tasks:

| workers | 1 | 4 | 6 | 10 |
| --- | --- | --- | --- | --- |
| seconds | 133.8 | 50.0 | 40.1 | **29.5** |
| speedup | 1.0x | 2.7x | 3.3x | **4.5x** |

δ₂ is identical at every worker count, to the last digit.

*Approximation, for the gradient only.* §6.8.3 rules belief pruning out of any δ₂ that will be
compared across models, because it biases the number by an amount that depends on the policy
being judged. A gradient is not that: only its **direction** matters. Measured against an exact
pass by cosine similarity on the collected gradient:

| setting | speedup | δ₂ | gradient cosine |
| --- | --- | --- | --- |
| exact (`prune` 1e-4) | 1.0x | +0.2524 | 1.0000 |
| prune 3e-4 | 1.3x | +0.2610 | 0.9996 |
| prune 1e-3 | 2.1x | +0.2859 | 0.9948 |
| **prune 2e-3** | **2.9x** | +0.3144 | **0.9889** |
| prune 3e-3 | 3.5x | +0.3403 | 0.9801 |
| prune 5e-3 | 4.5x | +0.3810 | 0.9413 |
| particles 256 | 3.9x | +0.4349 | 0.8769 |
| particles 64 | 8.5x | +0.7035 | 0.6274 |

**Pruning degrades the direction far more slowly than the value; particles degrade both.** That
asymmetry is not obvious in advance and it is the whole result: dropping belief entries below a
threshold removes opponent hands that were contributing almost nothing to *any* action's value,
so the differences between actions survive. Resampling the belief instead changes *which* hands
the opponent is thought to hold, which moves the actions relative to each other — at matched cost
(3.9x) particles are already at 0.877 where pruning is at 0.98.

Together: **134 s to about 11 s**, a 12x iteration. `nash.DEFAULT_COLLECT_PRUNE` carries the
setting; anything reported as an exploitability must come from a separate pass at `br.PRUNE` on
held-out hands.

##### Two failures that cost more than any of the above saved

**An `NpzFile` decompresses the whole array on every access.** `load_checkpoint` indexed
`data['gradient'][index]` inside its loop, so restoring a 469,618-set checkpoint re-inflated a
seven-megabyte array half a million times. Reading each array once first took the load from
minutes to **1.1 s**. It presented as a hang with one core busy, which is exactly what a
misdiagnosis looks like from the outside.

**`PhysMem ... unused` is not a memory reading.** macOS keeps it near zero by design, using free
RAM as cache, so "216 MB unused" says nothing and a run was killed on it for no reason. The
signature of real pressure is **CPU going idle while work is pending** together with a large
compressor figure — 81% idle and 20 GB compressed when a run genuinely thrashed, against 5 GB
compressed and full utilization when it was fine. Check utilization, not free memory.

Worth separating the two cases, because only one of them is a memory problem at all: a
**collection** pass holds a per-worker accumulator and is memory-bound at full enumeration, while
a **measurement** pass holds only the policy and peaked at 0.8 GB scoring all 2,535 holdings a
seat.

---

## 11. Relative performance: the bot ladder

§4.2's `gap` measures convergence *inside* the abstractions, and §9.5 is explicit that driving
it to zero means "converged", not "correct". The ladder is the out-of-model complement: actual
playing strength against opponents that do not share our abstractions.

### 11.1 The ladder

The natural design is a 2×2 over the two things v3 adds, plus a floor:

| | heuristic pegging | learned pegging |
| --- | --- | --- |
| **discard without the `peg_ev` term** (v2's objective) | **(a)** | (d) |
| **discard with the `peg_ev` term** (v3) | **(b)** | **v3 full** |

plus **(c) random** — uniform over legal discards and legal plays.

The two comparisons that matter map directly onto goals 1 and 2:

- **(a) vs (b)** — same pegging, different discards. Isolates the value of pricing pegging into
  the discard decision. This is the number that says whether goal 1 delivered anything.
- **(b) vs full** — same discards, different pegging. Isolates the value of the learned pegging
  policy, i.e. goal 2.
- **(d)** completes the factorial. The user-facing question is whether the two contributions are
  additive or interact; without (d) you cannot tell.
- **(c)** is the sanity floor. Note that random pegging is *not* as weak as intuition suggests —
  many plays are forced — so expect a smaller margin here than feels right, and do not read a
  modest gap as a bug.

**The ladder is nearly free to build.** (a) is exactly milestone 2's output, the stage-1 solve
with `peg_ev = 0`. (b) is the full discard policy with the pegging policy swapped out. The
heuristic pegging player is already needed as §6.4's fallback for unvisited keys, so reusing it
here also measures how good that fallback is. Only the random bot is new code.

### 11.1.1 Results (milestone 9)

5,000 mirrored deals per pairing, 10,000 hands, points per hand:

| comparison | isolates | margin |
| --- | --- | --- |
| **(b) vs (a)** | **goal 1** — pricing pegging into the discard | **+0.008 ± 0.015** |
| **full vs (d)** | goal 1 again, learned pegging held fixed | **+0.019 ± 0.016** |
| **full vs (b)** | **goal 2** — the learned pegging policy | **+0.216 ± 0.024** |
| (d) vs (a) | goal 2 again, v2 discard held fixed | +0.209 ± 0.023 |
| full vs (c) | the floor | +4.997 ± 0.051 |

Over 121-point games, full beats (a) and (c) comfortably; see §11.2.1 for the conversion from
these margins to win rates, and for why the win rate must be reported split by who held the first
deal rather than blended.

**Goal 1 did not deliver a measurable gain; goal 2 did.** Both framings of the discard question
land within a standard error or two of zero, while the learned pegging policy is worth about
0.22 points a hand either way it is measured. The two contributions are also not interacting —
(d) vs (a) and full vs (b) agree to within noise, so what little there is adds.

This is not the ablation failing to detect a term that was never wired in, which is what §8.6
warns about. The `peg_ev` term spans about 1.9 points across a single hand's fifteen discards,
and the two discard policies visibly differ: (a) takes 2.433 crib points a hand against full's
2.395, trading crib value for something else. It is wired in and it changes decisions; those
decisions are just close to break-even.

Three candidate explanations, in the order worth testing:

  * the within-node *differences* in `peg_ev` may be small next to the hand-and-crib differences
    they compete with, so the term rarely moves an argmax far;
  * bot (b) is mildly incoherent — it discards as though it will peg with the learned policy and
    then pegs with the heuristic — which is why **full vs (d)** is the cleaner reading of goal 1,
    and it agrees;
  * §9.4.4's abstraction may cap how much better a pegging-aware keep can actually be played.

It also sharpens where the remaining exploitability sits. §4.2 measured δ₂ ≈ 0.82 per seat
against δ₁ ≈ 0.002 — since revised to **0.648 ± 0.016** by §6.8.5's converged table, still two
orders of magnitude above δ₁ — and the ladder agrees from the other direction: the pegging half
is worth measurable points and the discard half is close to solved.

### 11.1.2 The pegging ladder

Holding the discard policy fixed at v3 and varying only how the hand is pegged, with the
heuristic family (§6.4) as the hand-written end of the range.

**Milestone 9's rungs** (5,000 mirrored deals):

| rung over rung | margin (pts/hand) |
| --- | --- |
| `greedy` over random | +0.655 ± 0.026 |
| `simple` over `greedy` | +0.417 ± 0.025 |
| learned over `simple` | +0.216 ± 0.024 |
| learned over `greedy` | +0.588 ± 0.026 |
| learned over random | +1.128 ± 0.026 |

**The converged rung** (§6.8.5's 2^30-episode table, 20,000 mirrored deals). These rungs play
their policy's **argmax** (`PolicyPeg`), which is why serving the same table at a different
softmax temperature moves nothing — see §6.9, and §11.1.4 for the mixed rungs:

| pairing | margin (pts/hand) | dealer | non-dealer |
| --- | --- | --- | --- |
| **converged over learned (milestone 9)** | **+0.2971 ± 0.0094** | +0.261 | +0.333 |
| converged over `simple` | +0.4778 ± 0.0108 | +0.291 | +0.665 |
| learned over `simple` (re-measured) | +0.2241 ± 0.0114 | +0.046 | +0.402 |
| converged over `greedy` | +0.8758 ± 0.0124 | +0.706 | +1.046 |
| **converged over random** | **+1.2851 ± 0.0120** | +1.378 | +1.192 |

At 121 points, converged beats milestone 9 **54.4% ± 0.8%** of games and `simple` **59.5% ± 0.8%**
— and both split hard on the first deal (61.5% with it against 47.4% without, versus milestone 9),
which is §11.2.1's point about how little a points-per-hand margin is worth as a win rate.

**The predicted erosion happened, and it is worth being explicit that it was predicted.** The
milestone-9 reading of this ladder was that `greedy` covers 48% of the random-to-learned distance
and `simple` 81% — with the warning that these are ratios against a moving target and "the share
should be expected to fall" as the top rung improves. Against the converged rung, `greedy` covers
**32%** and `simple` **63%**. Nothing about the heuristics changed; the ceiling moved.

**One conclusion from milestone 9 is now overturned.** That reading noted the learned policy's
entire advantage over `simple` sat in the non-dealer seat — +0.430 there against +0.002 as dealer
— and attributed it to a documented gap in the heuristic's lead scoring, since the non-dealer
leads. The re-measurement reproduces the asymmetry (+0.402 / +0.046), so the observation was
sound. But the converged table gains **+0.291 in the dealer seat**, six times what milestone 9
managed and against the same opponent. The dealer-seat parity was therefore a **training
deficit** — the table had not seen enough hands to beat a good heuristic at following — rather
than the structural consequence of the heuristic's lead-scoring gap it was read as. The
non-dealer advantage grew too (+0.665), so both diagnoses were partly right; the causal story
attached to the dealer seat was wrong.

**The top of the ladder is still not the ceiling, and now we know how far it is from one.**
§6.8.5 measures δ₂ = **+0.648 ± 0.016** a seat for the converged policy against +0.808 for
milestone 9. So a best responder still gains half again what the *entire* random-to-converged span
is worth, and §6.8.5 establishes that this residual will not come down by training longer: it is
the price of an information set that drops the play history (§9.4.4). Quote the margins, not the
percentages, and re-measure the percentages whenever the top rung changes — which it just did.

### 11.1.3 Where δ₂ lives: the per-move audit

§6.8.5 establishes that the champion's residual δ₂ ≈ 0.65 is the abstraction's floor rather than
a data floor. This locates it. `BeliefTree.value` returns the gap decomposed by **which of our own
four cards the decision played**, as a telescoping sum of one-step deviations that reconstructs
δ₂ exactly — `test_best_response.py` asserts the sum, the non-negativity of every bucket, and
that a hand with no choices attributes nothing.

> **Read with §6.9.** This audit was run at τ = 1.0. At τ = 7 the profile flattens to
> #1 +0.101, #2 +0.073, #3 +0.078 — the front-loading survives but shrinks, so a large part of
> what is attributed to hidden information below is the softmax being too soft where the
> Q-differences are largest.

**Champion (2^30), 60 hands a seat:**

| | card #1 | card #2 | card #3 | card #4 |
| --- | --- | --- | --- | --- |
| dealer | **+0.3301** (50.0%) | +0.2144 (32.5%) | +0.1158 (17.5%) | +0.0000 |
| non-dealer | **+0.2724** (41.6%) | +0.2601 (39.8%) | +0.1217 (18.6%) | +0.0000 |

**The error is front-loaded, not concentrated in the endgame** — which is the opposite of the
natural guess. Card #4 is exactly zero and always will be: with one card left there is never a
choice, only a play or a go, so there is nothing to attribute. That zero is a useful check on the
decomposition rather than a finding.

**Most of the front-loading is opportunity, not error rate.** Dividing by how often a decision
actually arises at each point — from the table's own visit counts over 2^30 episodes, so the two
distributions are comparable but not identical — flattens it considerably:

| seat | card | decisions/hand | δ₂ | **per decision** | keys | median visits | ≤5 visits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dealer | #1 | 1.000 | +0.3301 | **0.330** | 32,786 | 9,014 | 0.0% |
| dealer | #2 | 0.855 | +0.2144 | **0.251** | 1,110,056 | 128 | 4.5% |
| dealer | #3 | 0.639 | +0.1158 | **0.181** | 3,349,550 | 7 | 46.1% |
| non-dealer | #1 | 1.000 | +0.2724 | **0.272** | 2,522 | 132,976 | 0.0% |
| non-dealer | #2 | 0.987 | +0.2601 | **0.263** | 111,878 | 2,445 | 0.0% |
| non-dealer | #3 | 0.632 | +0.1217 | **0.192** | 1,157,769 | 48 | 10.6% |

**The sampling hypothesis is not merely unsupported — it is inverted.** Dealer card #3 has 3.35M
information sets at a median of **seven** visits, with 46% resting on five or fewer: by far the
thinnest data in the table, and exactly the population §6.8.0 worried about. It carries the
*lowest* regret per decision. Card #1 is saturated — 32,786 keys at a median of 9,014 visits for
the dealer, 2,522 at 132,976 for the non-dealer — and carries the *highest*.

**δ₂ tracks hidden information, not sample size.** At the first card the opponent has shown at
most one card, so an information set that drops the play history (§6.3, §9.4.4) is at its most
degenerate and the best responder's edge is largest. By the third card they have shown two or
three, most of the hidden state is resolved, and there is little left for play history to reveal —
so the abstraction costs little there however thin the counts are. Thin cells are cheap precisely
because they are cells where the decision hardly matters.

**Where the billion episodes went, which confirms the same story from the other side:**

| | card #1 | card #2 | card #3 | total |
| --- | --- | --- | --- | --- |
| dealer | −0.0396 (29%) | **−0.0887 (64%)** | −0.0095 (7%) | −0.1378 |
| non-dealer | −0.0217 (10%) | **−0.1413 (67%)** | −0.0487 (23%) | −0.2117 |

Two thirds of the improvement is at card #2 — the bucket with enough distinct keys to be
data-limited at milestone 9 and few enough to saturate by 2^30. Card #1 barely moved, because
2,522 and 32,786 keys were already saturated at two million episodes; its regret is the part no
amount of self-play addresses. Card #3 improved little despite being the thinnest, because there
is little there to win.

**What this says about milestone 12.** Effort belongs at the *opening* of the pegging phase, and
it belongs in the information set rather than in the sample budget. Adding play history to the key
is worth most where the champion is worst and where more episodes demonstrably do not help; adding
it at card #3 would multiply the state space in the bucket that already has a median of seven
visits and the least to gain. That argues for a **history feature that is coarse and early** — the
opponent's shown ranks, or their lead — rather than a uniform widening of the key.

### 11.1.4 Mixed strategies on the ladder

For most of this project the ladder could not play a mixed strategy at all. `PolicyPeg.choose`
takes `policy.best(...)` — the argmax — so every rung was a **pure** strategy, and the softmax
temperature was invisible to it. That is how a rung served at τ = 7 and one served at τ = 1 came
back tied at exactly **+0.0000** with byte-identical margins against every opponent (§6.9), and
it meant δ₂ and the ladder had been scoring two different objects for the whole of milestone 11:
δ₂ the mixed strategy the policy defines, the ladder the pure one it collapses to.

`bots.SamplingPeg` is the mixed rung: it draws from `policy.distribution(...)` instead. It shares
the roster's generator, so a stochastic roster is still reproducible — a bot that cannot be
replayed cannot be debugged. `Roster.peg_sampled` is built at `TUNED_TEMPERATURE`.

Three things are worth being careful about, and each has a test.

* **A forced play must consume no randomness and ask the policy nothing.** One legal card is not
  a decision; drawing on it would make the random stream depend on the deal in a way that breaks
  replay for no benefit.
* **Sampling must not be a deterministic function of the information set.** Deriving the draw
  from the position would make a run reproducible and the strategy *pure* — the opponent model
  in §6.7 knows our strategy, so a hash it can compute is not randomization.
* **Mirroring must still cancel.** A stochastic bot against a copy of itself has to come out
  level, or every margin against a mixed rung carries a bias that reads as skill.

**Expect a mixed rung to lose here, and read that correctly.** Measured over 20,000 mirrored
deals, every mixed strategy tested lost points to its own argmax, converging toward it as the
policy sharpens:

| | vs argmax, same table | vs `simple` |
| --- | --- | --- |
| sampled τ=1 | −0.5896 ± 0.0109 | −0.1507 |
| sampled τ=3 | −0.2028 ± 0.0091 | +0.2697 |
| sampled τ=7 | −0.0525 ± 0.0072 | +0.4254 |
| sampled τ=15 | −0.0200 ± 0.0053 | +0.4612 |
| argmax | — | +0.4778 |

This is not evidence against mixing. Mixing buys a worst-case guarantee, and `simple` was never
going to collect on the predictability an argmax pays with; the ladder measures play against
fixed opponents, δ₂ measures what a best responder could take. §6.9.2 makes the same point from
the other side: the solved opening strategy is **pure at 56–90% of information sets** and mixes
only where two plays are close, so the two objectives disagree about a minority of positions and
agree about the rest.

### 11.1.5 The tuned model: both stages, ten outer iterations

Everything §6.9 learned, run together. Ten outer iterations, **2^30 episodes of stage-2 training
each** (warm started, so 2^33 in total), trained at τ = 7 for exploration and served on §6.9.7's
per-card grid for exploitation, with stage 1 re-solved against the resulting `peg_ev` every
iteration. **87 minutes**, 2,835,543 pegging keys, saved to `resources/tuned/`.

| iteration | δ₁ stale | keep drift | peg drift | δ₂ dealer | δ₂ non-dealer | δ₂ sum |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | +0.2083 | — | 0.8163 | 0.1720 | 0.1236 | 0.2956 |
| 1 | −1.1286 | 5.63e−1 | 0.5054 | 0.1660 | 0.1268 | 0.2928 |
| 2 | +0.1035 | 5.97e−1 | 0.3217 | 0.1789 | 0.1267 | 0.3056 |
| 3 | −0.2373 | 2.23e−1 | 0.2026 | 0.1702 | 0.1184 | 0.2886 |
| 5 | +0.0036 | 9.71e−2 | 0.1207 | 0.1651 | 0.1206 | 0.2857 |
| 7 | +0.0047 | 9.05e−2 | 0.0943 | 0.1657 | 0.1201 | 0.2857 |
| **9** | +0.0048 | 8.59e−2 | 0.0944 | 0.1634 | 0.1195 | **0.2828** |

δ₂ ends at **0.2828** against 0.3110 for the same 2^30 table outside the loop (§6.9.7, same 120
holdings) — so re-solving stage 1 against the pegging model is worth about 0.028 beyond what
tuning the pegging policy alone achieved. δ₁'s stale part settles to 0.005, and the same negative
excursions §4.6 recorded appear at iterations 1 and 3 and self-correct.

**The loop stalls rather than converges**, as it did at 2^25: peg drift plateaus at 0.094 with
ρ reaching 1.01, and keep drift flattens near 0.086. More iterations at this budget will not
help; §4.6's diagnosis stands.

##### On the ladder, 20,000 mirrored deals

| tuned versus | margin (pts/hand) | dealer | non-dealer |
| --- | --- | --- | --- |
| **shipped full (v3 discard + 2^30 champion, argmax)** | **+0.2797 ± 0.0115** | +0.226 | +0.334 |
| converged peg (2^30 τ=1) | +0.0867 ± 0.0095 | +0.081 | +0.093 |
| `simple` | +0.4125 ± 0.0122 | +0.240 | +0.585 |
| `greedy` | +0.7443 ± 0.0135 | +0.599 | +0.890 |
| random | +1.1072 ± 0.0131 | +1.247 | +0.968 |

At 121 points it takes **55.1% ± 0.8%** of games from the shipped bot and 57.8% from `simple`.

**Margins do not add, and this is the clearest instance the ladder has produced.** The tuned model
beats the converged peg by +0.087, and §11.1.2 measured the converged peg beating `simple` by
+0.478 — which would predict about +0.565 against `simple`. It actually manages **+0.413**. The
~0.15 shortfall is genuine intransitivity: the tuned model gives up ground against a weak fixed
opponent to buy exploitability it only cashes against a strong one, which is §11.1.4's caution
arriving as a number rather than a warning.

**The serving grid is inert in every row of that table.** `PolicyPeg.choose` takes the policy's
argmax, which is invariant to temperature — the same fact that made a tuned and an untuned rung
tie at exactly +0.0000 in §6.9. So although δ₂ = 0.2828 was measured *through* the grid, the
ladder margins were not: they come from the τ = 7 table and the re-solved stage 1 alone, and the
grid contributes nothing until the rung samples (`SamplingPeg`, §11.1.4). The two halves of this
section are therefore measuring two different policies from the same files.

Two rows in that table are the same bot. `Roster.full` and `Roster.peg_learned` both pair the v3
discard solve with the milestone-9 pegging policy, so their margins are identical by construction
rather than by coincidence — and `full` is the **milestone-9** policy, not the 2^30 champion,
which is why +0.2797 against it and +0.0867 against `peg_converged` are both correct and only the
second is the interesting comparison.

##### What actually differs between the shipped and tuned artefacts

| | shipped (`resources/tabular`) | tuned (`resources/tuned`) |
| --- | --- | --- |
| pegging training τ | 1 | **7** |
| pegging episodes | 1,073,741,824 | **10,737,418,240** |
| pegging keys | **5,764,561** | 2,835,543 |
| stage 1 | solved once against the milestone-9 `peg_ev` | re-solved ten times against this model |
| serving grid | none | present, used for δ₂, **unused by the argmax ladder bot** |

Ten times the episodes and **half the keys**: §6.9.7's exploration effect at full scale, where a
sharper trainer covers a narrower band of the game. Stage 1 moved measurably — `keep_dist` by
0.2248 in L1 with no cell shifting more than 0.001, but `discard_weights` by 281,652 in L1 with
individual weights moving as much as 0.58.

**What the +0.087 does and does not isolate.** The tuned model brings *both* a re-solved stage 1
and a retuned stage 2, while every baseline uses the shipped discard solve. So the margin against
the converged peg is the pair, not the pegging alone, and this run cannot separate them. §11.1.1's
2x2 is the design that would.

### 11.1.6 Training on the swept grid: the temperature that costs nothing

§11.1.5's recipe with exactly one variable changed. The per-(seat, card) grid §6.9.7 swept for
*serving* — pone 10/10/15, dealer 15/15/20 across plays 1–3, the forced fourth left at 7 — is
used as the **training** temperature as well, instead of the scalar τ = 7. Same 2^30 episodes an
iteration, same ten warm-started outer iterations, same argmax serving, both stages retrained
together. **82 minutes**, 2,203,755 pegging keys, saved to `resources/gridtuned/`.

§6.9.7 measured this swap at a single 2^30 pass and it lost — δ₂ 0.3743 against 0.3110 — because
a sharper trainer explores less. What that experiment could not say is whether ten warm-started
iterations recover the coverage, or what any of it does on the ladder.

| iteration | δ₁ stale | keep drift | peg drift | δ₂ dealer | δ₂ pone | δ₂ sum |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | +0.2083 | — | 0.8067 | 0.2154 | 0.1254 | 0.3407 |
| 1 | −1.1030 | 5.54e−1 | 0.4899 | 0.2034 | 0.1280 | 0.3314 |
| 2 | +0.0988 | 5.93e−1 | 0.3188 | 0.2198 | 0.1301 | 0.3499 |
| 3 | −0.2366 | 2.20e−1 | 0.1998 | 0.2118 | 0.1210 | 0.3328 |
| 5 | +0.0049 | 9.80e−2 | 0.1198 | 0.2069 | 0.1172 | 0.3241 |
| 7 | +0.0038 | 8.54e−2 | 0.0952 | 0.2072 | 0.1153 | **0.3225** |
| **9** | +0.0027 | 8.36e−2 | 0.0927 | 0.2093 | 0.1176 | 0.3268 |

They do not recover it. δ₂ ends at **0.3268** against §11.1.5's 0.2828, and the loop stalls in
the same place and the same way — peg drift plateaued at 0.093 with ρ at 1.01. The warm start
buys the same shape of curve at a worse level.

##### The loss is entirely the dealer's

| | δ₂ dealer | δ₂ pone | keys |
| --- | --- | --- | --- |
| §11.1.5, trained at τ = 7 | **0.1634** | 0.1195 | 2,835,543 |
| trained on the grid | 0.2093 | **0.1176** | 2,203,755 |

The pone is not harmed at all — it is fractionally *better* — and the whole 0.044 sits on the
dealer. That maps straight onto the grid: the pone trains at 10/10/15 and the dealer at 15/15/20,
so the dealer is the seat whose training got much sharper than the flat 7 it had before.

The reading that fits is coverage rather than sharpness as such. The dealer holds the larger
information set — they see the lead before choosing — so a narrower exploration band leaves
proportionally more of it unvisited, and the 22% overall drop in keys lands where there was more
to cover. **Sharp training is not uniformly bad; it is bad in the seat that has more to explore.**

That suggests a configuration the sweep could not have found, because the sweep only ever varied
serving on a table trained flat: serve the dealer at 15/15/20 and *train* the dealer softer than
the pone rather than sharper. Untested.

##### On the ladder, the difference does not exist

20,000 mirrored deals a pairing, argmax served on both sides.

| pairing | margin | dealer | non-dealer |
| --- | --- | --- | --- |
| **vs §11.1.5's τ = 7 model** | **+0.0055 ± 0.0075** | +0.033 | −0.022 |
| vs converged peg (2^30, τ = 1) | +0.0725 ± 0.0097 | +0.083 | +0.062 |
| vs shipped full (milestone 9) | +0.2637 ± 0.0115 | +0.228 | +0.299 |
| vs simple | +0.3940 ± 0.0121 | +0.243 | +0.545 |
| vs greedy | +0.7176 ± 0.0133 | +0.583 | +0.852 |
| vs random | +1.0841 ± 0.0133 | +1.238 | +0.930 |

121-point games, 4,000 a pairing: **49.8% ± 0.8%** against the τ = 7 model, 54.5% against the
shipped full model (§11.1.5's was 55.1%), 57.2% against simple.

The head-to-head is inside its own error bar, and the game-level result agrees. Against every
baseline the two models finish within about 0.015 of each other, which is roughly the ladder's
resolution at this game count.

##### Why this is not §11.1.5's bug again

§11.1.5's rows were compromised because `PolicyPeg` takes the argmax and the serving grid was
therefore inert. That is not what is happening here: **both** models are argmax served, so the
comparison is clean and the grid's only effect is on the table the training produced.

This is the honest version of the disagreement §11.1.4 predicted. δ₂ is exploitability against a
best responder; the ladder's opponents are not best responders and never become them. A table 22%
smaller, whose missing keys a belief-tree oracle can find and punish for a quarter of a point a
hand, plays *identically* against every opponent that lacks the machinery to find them.

Two consequences worth carrying:

* **δ₂ and ladder margin are not redundant, and neither is a proxy for the other.** A change can
  move one by 0.044 and the other by nothing measurable. Report both, and say which one a claim
  rests on.
* **The ladder needs a rung that best-responds.** Every rung here is a fixed, weak opponent, and
  this experiment is the cleanest demonstration in the document that such a ladder cannot see a
  robustness difference at all. `best_response.py` already computes a best responder; putting it
  on the ladder is what would have separated these two models.

### 11.2 Metrics

**Primary: mean points per hand, reported per seat.** The dealer has a large structural
advantage, so an aggregate over both seats hides most of what you want to see. Report
dealer and non-dealer separately, always.

**Decompose by source** — hand, crib, his heels, pegging. This is the diagnostic that earns its
keep: if v3 beats (a) but the entire edge is in pegging and none of it is in the discard, then
goal 1 is not actually delivering and the `peg_ev` term is not doing what §8.6's ablation
claims.

**Secondary: win rate over full 121-point games.** Report it, but with the caveat attached: we
optimize expected points and explicitly ignore the endgame (§9.4.10), so a per-hand edge will
not translate proportionally into wins. The size of that shortfall is itself the most honest
estimate available of what an endgame-aware v4 would buy.

Report it **split by who held the first deal**, never blended. Cribbage's first-deal advantage is
comparable in size to the edge any of these bots has over another, so one combined number lets a
bot look strong because it dealt first.

### 11.2.1 What a points-per-hand margin is worth as a win rate

Measured across the ladder's pairings, 4,000 mirrored deals for the margin and 3,000 games for
the win rate, with the first deal alternating:

| pairing | pts/hand | win rate | with the first deal | without it |
| --- | --- | --- | --- | --- |
| equal players | 0.000 | 51.4% | 56.9% | 46.0% |
| learned vs `simple` peg | +0.188 | 54.3% | 62.1% | 46.6% |
| `simple` vs `greedy` peg | +0.448 | 58.2% | 63.9% | 52.5% |
| learned vs `greedy` peg | +0.609 | 61.6% | 67.0% | 56.1% |
| `greedy` vs random peg | +0.631 | 61.2% | 68.9% | 53.5% |
| learned vs random peg | +1.129 | 70.1% | 75.5% | 64.7% |
| full vs (c) random | +5.003 | 99.6% | 99.7% | 99.4% |

Three numbers worth carrying around:

  * **≈ 17 points of win rate per point-per-hand**, near parity. A tenth of a point a hand is
    worth about 1.7 points of win rate.
  * **the first deal is worth ≈ 11 points of win rate** on its own — 56.9% against 46.0% between
    equal players, which is why the split matters.
  * **≈ 0.64 points a hand of skill cancels not having the first deal.** That is a useful scale
    for reading the ladder: the entire measured value of pegging skill, random to learned
    (§11.1.2), is worth slightly less than twice the first deal.

The relationship is linear only near parity. By +5 points a hand it has saturated at ~99.6%, and
the conversion is meaningless there. It is also specific to a 121-point game with these bots:
part of what a margin buys is *not* converted, because none of these policies plays the endgame
(§9.4.10), and a solver that did would convert the same per-hand edge into more wins.

### 11.3 Variance control

The per-hand point differential has a large standard deviation — measure it rather than assume,
but expect something in the 6–9 point range. Resolving a mean difference to ±ε at 95% needs
roughly `(1.96·σ/ε)²` hands: at σ = 8 and ε = 0.1 points/hand, ~25,000 hands.

Two reductions, both mandatory:

1. **Mirrored deals.** Play every deal twice with the seats swapped, so both bots hold both
   hands. This removes the deal-quality variance, which is the dominant component, and is worth
   several-fold.
2. **Common deals across matchups** (§4.5's fixed seeds again). Every pair in the ladder sees the
   same deals, so all comparisons are paired at the deal level rather than only against the
   ladder's own noise.

For win rate the arithmetic is harsher: distinguishing 51% from 50% needs ~10,000 games, and
~100,000 games gets to roughly ±0.3%. That is the scale §11.5's log format is sized for.

### 11.4 What the ladder cannot tell you

Our pegging policy is trained by self-play against opponents drawn from `keep_dist`. A heuristic
or random opponent is **out of distribution** — it plays cards the self-play opponent never
would, so our belief and abstraction may be miscalibrated against it. Consequences worth stating
plainly: beating a heuristic bot decisively is not evidence of equilibrium quality, and an
unexpectedly *poor* result against a weak bot is a signal of overfitting to self-play rather than
of a rules bug. §6.7's δ₂ and the ladder answer different questions and neither substitutes for
the other.

### 11.5 Game log format

To compare bot versions over ~100k games, games are logged in a **fixed-width binary record,
one row per hand**, in a numpy structured dtype. Fixed width is the whole point: the file is
`np.memmap`-able and every analysis is a vectorized numpy expression rather than a parse loop.
The dtype *is* the schema, so it is self-describing and needs no bespoke parser — that is a
compact custom binary layout, just one that numpy already knows how to read.

**Log decisions, not outcomes.** Store the deal and each choice; everything else — scores, the
pegging sequence, who got the go — is recomputed by replaying through `game/driver.py`. Two
benefits: the log cannot drift out of agreement with the rules engine, and if a rules bug is
ever fixed the entire historical corpus can simply be re-scored instead of discarded.

| field | type | bits | notes |
| --- | --- | --- | --- |
| `game_id` | uint32 | | |
| `deal_id` | uint32 | | shared by mirrored replays — this is what makes §11.3 pairing possible |
| `hand_no` | uint8 | | |
| `dealer_seat` | uint8 | | which bot dealt |
| `cards` | uint8[13] | 78 used | dealer 6, non-dealer 6, starter |
| `discards` | uint8 | 4+4 | index into the 15 choices, per seat |
| `plays` | uint16 | 8×2 | index into `legal_plays()` at each decision, one stream in play order; gos are derivable |
| `score_before` | uint8[2] | | board state, so endgame analysis is possible later |
| `points` | uint8[2] | | this hand, per seat — derivable, stored for fast queries |

**30 bytes per hand** as built (the estimate was 24; numpy's packing of the field list is what
it is). A 121-point game runs ~10 hands, so **100k games ≈ 30 MB** — small enough to hold
entirely in memory during analysis.

**How much smaller could it be?** Prototyped and measured, because the answer bears on whether
this format survives a much larger corpus. A hand carries **68.2 bits** of real information:
52.76 for the deal (`C(52,6)·C(46,6)·40`), 7.81 for the two discards, and only 7.64 for the
plays — most pegging decisions have one or two legal options, not four. So the floor is
**8.5 bytes**, and the 30 spent are mostly identifiers that a per-game header would carry
(`game_id`, `deal_id`, `hand_no`, `dealer_seat` are 80 bits between them) plus `score_before`
and `points`, which are derivable.

| representation | bytes/hand | vs current |
| --- | --- | --- |
| current fixed-width record | 30.0 | 1.00× |
| the same, lzma'd | 17.5 | 1.71× |
| bit-packed, mixed radix | **8.66** | **3.46×** |
| information-theoretic floor | 8.53 | 3.52× |

**Not adopted, and the reason is the query cost rather than the encoder.** Fixed width is what
makes the file `np.memmap`-able and every analysis a vectorized column read; a packed stream has
to be decoded — and, because the play radices depend on the position, *replayed* — before any
question can be asked of it. Measured on 20k hands: `points[:, DEALER] > points[:, NON_DEALER]`
is 0.12 ms as a column read against ~1.1 s through the packed form, **~9,000× slower**, and
packing 10M hands would take about 9 minutes of pure encoding.

The scale where that trade flips is worth naming: at 10M hands the fixed format is 300 MB and
the packed one 87 MB. Both fit in memory on any machine that can run the solver, so the
compression buys nothing that matters and costs the property the format was chosen for.

**If a corpus does outgrow memory, shard it before compressing it.** Write part files of a fixed
number of hands — 100k is a natural unit, being 3.0 MB raw and 1.4 MB lzma'd — and compress each
part on its own rather than the corpus as a whole. That keeps every property worth having:

  * **random access survives.** Decompressing one part of a 10M-hand corpus takes ~0.05 s with
    lzma; reaching the same rows inside a single monolithic blob means decompressing all 100
    parts, ~5 s, and holding 300 MB to read 3 MB.
  * **parts decompress independently**, so a scan parallelizes across cores with no coordination
    — which is also the shape §10.5 wants for anything that has to touch every hand.
  * **appending is cheap.** A finished part is immutable; new games start a new part instead of
    rewriting a 300 MB file.
  * **the schema is untouched.** Each part is the same `HAND_DTYPE` array, so a decompressed
    part is `np.memmap`-able and every analysis stays a vectorized column read. Nothing above
    the storage layer has to know sharding happened.

Name parts by the `game_id` range they cover, and a query filtered by game can skip whole parts
without opening them. `zlib -6` is the better default over lzma here — 1.51 MB against 1.39 MB,
for a tenth of the compression time — since these files are written far more often than the
last 8% of space is worth.

Only after all that is the bit-packed form worth revisiting, and by then the question will be
whether *anything* still needs to be a column read.

A small sidecar header records what actually played: bot names, a **content hash of each policy
array**, the solver version, and the seeds. Without that, a corpus comparing "v3 vs v3" is
uninterpretable six weeks later. Per-move EV and regret are deliberately *not* stored — they are
large and re-derivable by replaying the log through any solver version, which is exactly what
makes the log useful for comparing versions rather than frozen to one.

---

## 12. Human interface

A basic GUI serving two modes: spectating bot games, and playing a human against a bot. Goal 4
makes move review a first-class part of it rather than an extra.

### 12.1 The one architectural rule

**The GUI contains no game logic.** It drives `core/pegging.PeggingHand` and `game/driver.py`
through the same `Player` protocol the bots and the benchmark harness use:

```
class Player(Protocol):
    def discard(self, hand, is_dealer, score) -> tuple[Card, Card]
    def play(self, state) -> Rank
```

A bot implements it by calling its policy; the human implements it by blocking on GUI input.
Everything then shares one driver, so spectating, playing, and §11's ladder cannot diverge in
their understanding of the rules. A second implementation of cribbage inside the view layer is
the standard way a project like this rots.

One thing the driver must get right that the *solver* is allowed to ignore: a real game needs
the 121-point board, dealer alternation, and the correct show order — **non-dealer counts
first**, which decides games where both would cross 121. §9.4.10 excuses the solver from
modelling the endgame; it does not excuse the driver from implementing it.

**Seats are fixed; roles rotate, and conflating them is the trap.** `DEALER` and `NON_DEALER`
name *seats* — which player is which — while the deal is a role that alternates between them.
Using the seat constants where the role was meant hands the crib, the second count and the
pegging dealer's position to the same seat every hand. It is silent: the rules engine is
untouched, every card is accounted for, the deal visibly alternates, and hands still score
plausibly. It showed up only as two *identical* bots finishing 126–65.

The check that catches it is cheap and belongs in any harness: **identical players, with the
first deal alternating, must be symmetric.** Alternating removes cribbage's genuine first-deal
advantage — measured here at 61% for the seat dealing first, since ~57% of games end on an odd
number of hands and that seat gets the extra crib — so anything left over is a bug rather than a
rule. A test that pins the crib to a fixed seat rather than to the dealing seat will happily
pass while the bug is live; one of ours did.

### 12.2 Move review: regret in EV terms

Every decision produces a review record, whether or not anyone is looking at it:

```
MoveReview:
    options:  [(action, ev, regret)]      regret = max_a ev(a) − ev(action)
    chosen:   action
    best:     argmax action
    breakdown: for discards, ev split into hand / crib / heels / peg
```

- **Discards** are free — stage 1 already prices all 15, and the four-way split is the useful
  part for a learner: *"keeping the flush was worth +0.6 in the hand but −0.9 in pegging."*
- **Pegging** has two sources. The learned Q over legal plays is instant and approximate; §6.7's
  belief-tree best response is exact against the current belief and slower. Offer both — fast
  advice while playing, "deep analysis" on demand in review.
- **Per-game totals** are the headline a trainer wants: *"you gave up 4.2 EV points this game —
  2.1 in discards, 2.1 in pegging"*, with the worst few moves listed. This is a straight sum of
  the per-move regrets.

Since a review record is exactly the per-decision term δ₁ and δ₂ aggregate, the same code path
serves the trainer, the debugger, and the gap measurement. Building it for the GUI means §4.2 is
already implemented.

That overlap paid off immediately as a cross-check. Replaying 1,200 logged hands and averaging
the *per-decision* discard regret gives **0.023 for the v3-discard bot and 0.022 for the
v2-discard bot** (±0.003). The first of those is pure softmax mixing cost, since that bot plays
the policy it is being scored against; the second is that same cost plus whatever using v2's
objective loses. They are equal, so the v2 objective loses nothing — which is §8.6's ablation
and §11.1.1's goal-1 result reached by a completely independent path, per decision rather than
end-to-end.

**What the discard regret does and does not mean for a bot that pegs differently.** The EV it is
measured against embeds `peg_ev` for the *learned* policy. Reviewing a heuristic-pegging bot
therefore prices its discards against a pegging future it will not have, so its regret is "what
this cost against our model", not "what this cost that bot". For a human trainer the same caveat
applies with more force, and §12.3 requires the UI to carry it.

### 12.3 Being honest about the advice

The trainer will state numbers with more authority than they deserve unless the UI is built to
prevent it:

- Pegging advice inherits §9.4.4's abstraction — the policy cannot infer the opponent's hand
  from the play history. Advice from the learned Q should be visibly marked as approximate, with
  the §6.7 exact computation available.
- **All advice is endgame-blind** (§9.4.10). Near 121 the recommendations are wrong in ways a
  human player will immediately notice, and the UI should say so rather than let the user
  conclude the solver is broken.
- A regret of 0.05 points is noise, not a mistake. Bucket the display (fine / slight / clear
  error) rather than showing four decimal places of false precision.
- **The error bar has to be calibrated, or the rule is a different kind of wrong.** The
  per-observation spread of a pegging return was set at 4.0 by guess. Measured over 153,000
  returns, the spread *within* a single (key, action) — what a Q estimate averages over, and so
  the only relevant one — is **2.24 median, 2.29 mean**, drifting from 3.1 at the lead to 2.0 by
  the sixth play as less of the hand remains to vary. The marginal spread across all decisions is
  3.11, but most of that gap is variation between *positions*, which is signal rather than noise.
  Guessing 4.0 inflated every standard error by ~1.8x and so demanded ~3.2x the evidence in
  variance terms: two-point errors were reported as guesses.
- **The prior is not data.** `TabularPolicy` seeds a new key with `prior_strength`
  pseudo-observations so the policy is never undefined, and `support` reported those as visits —
  telling the analysis that an untouched key rested on five observations when it rested on none,
  flattering exactly the cells that deserve least confidence. `support` now reports real
  observations. The two corrections pull in opposite directions: a well-supported two-point error
  is settled by ~20 observations rather than ~65, while a value that is purely the prior is never
  called an error however large the gap looks.
- **A per-hand average bounds no single decision.** δ₂ ≈ 0.82 a seat averages over every pegging
  decision, and most are near-ties. One play can be worth several points — giving up a fifteen
  and a run rather than playing safe — with no tension at all. When the catalogue shows a
  two-point error the question is *whose*: replaying a learned-versus-heuristic corpus, the
  learned policy shows 0.000 regret a decision (scored against its own Q, it plays its own argmax
  by construction) while `simple` gives up 0.14, and every clear error there is the heuristic's.
- **This is a property of the tabular model, not of review.** The thin-evidence verdicts trace
  to cells with one observation, and §6.8.0 measures why more episodes will not fix that. A model
  that generalizes removes the empty cells — but it also stops *reporting* thin evidence rather
  than stopping it, since a network returns a confident float everywhere. Whatever replaces the
  table owes this section an uncertainty estimate, or review must measure its own by rollout.
- **A gap must clear its own error bar before it is called an error.** Bucketing on size alone
  is not enough, and building it that way proved it: ranked by raw regret, *every one of the top
  twenty* logged pegging decisions rested on fewer than 30 visits, and 69% of all "clear error"
  calls did. An unvisited key sits at the heuristic prior, so two of them differ by whatever the
  prior happened to say — the largest regrets in a corpus are therefore manufactured by the
  model's own ignorance, and they land at the top of the one list a learner reads first.
  `Severity` takes the visit count into account and a "worst moves" list ranks by
  `regret − 2·se`, not by regret. Applying the rule cut clear-error calls from 5.1% of pegging
  decisions to 0.6% and moved their median support from 12 visits to 200.

### 12.4 Renderers

`gui/session.py` holds headless game state; renderers are thin views over it.

- `terminal.py` — stdlib only, and enough for debugging and spectating.
- `tk_app.py` — tkinter, also stdlib, so a windowed GUI adds **no dependency** beyond what §10.4
  already lists. That is the reason to prefer it over pygame or a web stack for a "basic GUI".

Both replay from §11.5's log, so any logged hand — including one from a 100k-game batch where a
bot did something strange — can be pulled up and stepped through with the EV surface attached.

**Hints are off by default.** The window opens on a blank `table` tab: a trainer that shows the
right answer beside every choice is a copying exercise, and the review *after* the hand is the
part that teaches. Every panel is still populated and one click away, and `--hints` opens on the
solver's view for anyone who wants it while deciding.

**Stale widgets are stale answers.** The hand row is redrawn only when the player is next
prompted, and after their final card no prompt comes — so the card just played stayed on screen
beside its own image in the pile. The display bug was the visible half of a worse one: those
leftover buttons were still *live*, so clicking one queued a rank as the answer to a question
that had already closed, and the next hand read it as its discard, crashing on
`int(c) for c in <int>`. Both halves are fixed: the row is cleared when pegging ends, and every
request now names the kind of answer it wants, drops whatever was queued before it was asked,
and ignores answers of the wrong kind. A window has buttons on it whether or not anything is
being asked, so an untagged answer queue is a bug waiting for a click.

**Seeding.** The window draws a fresh seed per game and prints it in the status bar; `--seed`
pins one to replay an exact game. The default matters: a fixed default meant every game started
from the same window dealt identical cards, so "play again" replayed the same game forever.
Spectating keeps a fixed default, since it exists to be inspected.

**Card art.** `resources/cards/` holds one PNG per card, named as `cards.format_cards` renders it
(`AS.png`), so a filename is derived from the card rather than from a table that could drift out
of step with the encoding. tkinter reads PNG natively, so the images cost no dependency either.

They are 691x1056, and decoding one at that size takes ~9.7 ms against ~0.18 ms for an
already-small PNG — half a second per deck per size, on every launch, for a result identical
every time. So the deck is downsampled **once** into `resources/downsampled_cards/<height>/` and
loaded from there: 0.55 s the first time, 10 ms afterwards. It is derived data; deleting it costs
one rebuild. Scaling uses `PhotoImage.subsample`, which divides by whole numbers only, so the
rendered height is quantised and the code picks the divisor nearest the request rather than
pretending it hit it.

Two traps worth naming, both of which produce a plausible-looking wrong picture:

  * A `PhotoImage` must stay referenced from Python. tkinter keeps only a weak association
    between a widget and its image, so one that falls out of scope renders **blank** — which
    reads as a missing asset rather than a lifetime bug.
  * The pegging history records *ranks*, because suits never affect pegging (§9.4.1) — and a
    rank must never be drawn as a card face. A rank's suit bits are zero and suit zero is clubs,
    so "fall back to the bare rank" renders **every** such card as a club: the pile came out all
    clubs and showed two aces of clubs at once, a position that cannot exist. Inventing a suit
    does not read as "suit unknown", it asserts a specific card that was never played. The suit
    is not the display's to choose, so `driver.play_hand` — which holds both seats' real cards —
    records the card actually played on each history entry, and anything without one is drawn as
    text rather than as a card.

### 12.5 Reading a hand back

Three things the interface shows that the solver has no use for, and so had to be added to the
engine rather than the view (§12.1: the GUI holds no game state):

1. **The whole hand's pegging, across count resets.** `PeggingHand` clears the pile on every 31
   and every go, because the rules only ever score against the live count. A renderer reading
   `pile` therefore shows the last fragment of the hand and silently drops what came before. The
   hand now keeps a `PegPlay` history that resets never, marking where each new count began.
2. **A running total.** Each history entry carries the points it scored, so the running score by
   role is a cumulative sum over that list, and it reconciles with `hand.points` by construction.
3. **A per-hand phase summary**, split by role: his heels / pegging / the show / the crib, for
   dealer and non-dealer. It is built from the board's own award events sliced per hand rather
   than recomputed, so it cannot disagree with the score — including when a hand is cut short by
   someone reaching 121, where it shows only what was actually won.

**The history is off by default.** Keeping it costs ~35% of the time to play a pegging hand
(13.8 -> 18.7 us), which is a real tax on a learner running millions of episodes and no cost at
all to a person reading one hand. `track_history` is therefore opt-in, set by `Session` and by
`replay_hand`, and left off everywhere the solver runs.

The summary is also a **gate**, and it takes the whole top half of the window while it is up —
the table swaps out for it rather than sharing the space. It has to describe the *entire* hand,
so that nothing about what happened needs reconstructing from another tab or from memory: the
pegging as it was played, with the count under each card and the go points where they fell; then
the non-dealer's four, the dealer's four and the crib, each shown with the starter beside it and
what that phase counted. The worker blocks until the reader dismisses it, and only then are the
cards, pile and pegging log cleared for the next deal. Dealing
the moment the last card falls takes the evidence away exactly when the reader wants it, and the
running summary and mistake catalogue deliberately survive the reset — they are the record of the
game, not of the hand.

A fourth panel catalogues **mistakes** across the game, and selecting one **shows the position it
was made in** — the cards held, the pile as it stood, the count, and the options repriced,
read-only. A catalogue that cannot show the board is a list of assertions rather than a lesson,
and by the time anyone reads it the hand is long gone, so each review keeps a `Snapshot` of the
position it was made in. The snapshot names the *cards*, not the ranks: `driver` records which
card was actually played, so working out what a seat still held never has to guess by rank and
risk removing the wrong one of a pair.

The replay gets its **own view**, never a redraw of the live table. Opening a past mistake
mid-game used to replace the hand the player was being asked to play, and a replay has no buttons
on it, so that left no way to carry on: a record of something already finished must not be able
to take the game away from you. A "back to the game" control is on screen for as long as a past
position is, and it returns to whatever was there before — the table mid-hand, or the show if the
mistake was opened at the between-hands gate.

**A review's `seat` is the seat, not the role.** Advisors build a review from a `PlayContext`,
which exposes `hand.to_act` — the pegging *role* — so a review tagged from the context alone
carries the role, and every "this player's mistakes" filter then quietly returns both players'
moves in one role instead. It was measurable: over nine hands, the reviews tagged seat 0 were
non-dealer decisions every time and those tagged seat 1 were dealer decisions every time, when
each player should hold each role about half the time. `ReviewingPlayer` is the only object that
knows which seat it speaks for, so it stamps the review; the role stays available as
`MoveReview.role`, read from the position rather than derived from hand parity. This is the fifth
appearance of §12.1's trap.

The catalogue is ranked by `confident_regret` with the raw regret as a tiebreaker. The tiebreaker is load-bearing: every thin-evidence finding has a
`confident_regret` of exactly zero, so without it the catalogue comes out in whatever order the
seats were walked in and reads as unsorted. For the same reason its total is the **raw** sum —
a confidence-adjusted total reads 0.00 whenever every finding is thin, which is precisely when it
would be misread as "no mistakes" — shown next to a count of how many are well evidenced.

Splitting the summary by **role** rather than by seat is not cosmetic: only the dealer scores the
crib and his heels, so a seat-indexed breakdown blends two structurally different distributions
together as the deal alternates. The same conflation, in the other direction, is what made a
replayed hand print the dealer's six beside the non-dealer's four kept cards — `dealt` is indexed
by role and `keeps` by seat. That is the fourth appearance of §12.1's trap, and the first in
purely display code.

### 12.6 What the interface must not re-implement

The GUI grew fastest and was designed least, so it is the layer most likely to grow a second
copy of something. Three rules, each from something that had already happened:

**The information set has one definition.** `stage2_pegging/policy.info_key` says so in its own
docstring, and both serving paths — the bot and the trainer's advisor — had written the same
seven fields out by hand anyway. Nothing was *wrong* with either copy. The danger is that §6.8
and milestone 12 both plan to widen the information set, and a stale copy does not fail: the bot
would play from one abstraction while the advisor priced another, and δ₂ measured against it
would quietly stop meaning anything. `policy.serving_key` is now the single door from a real hand
of cards to a key, and a test asserts training and serving agree.

**One object per hand, not a tuple of related ones.** `HandSummary` carries the points, the
cards, the pegging history and the hand's reviews together. It previously carried the first two
and callers passed the history alongside it, which is an invitation to pass one hand's summary
beside another hand's pegging — nothing would catch it, and the picture would simply be of a hand
that never happened.

**One renderer per thing rendered.** The window had three loops filling the options table and two
walking the pegging history. They drifted: the discard panel bucketed severity *without* the
evidence test (§12.3) that the other two applied, so the same regret was called an error in one
panel and a guess in another. A prompt is now just an undecided `MoveReview` — the same object a
finished decision produces, with `chosen = None` — so the panel that shows options before a
choice and the panel that reviews one afterwards are the same code.

**Coverage is thinner than the training totals suggest.** In real play the median pegging
decision lands on a key with **two** real observations behind it, and 44% land on a key the
learner never visited — their value is the heuristic prior. The policy holds 405k keys after
millions of episodes, so this is not a shortage of episodes but a shortage of *repeats*: the
information set is fine-grained enough that play keeps finding new cells. That is the empirical
case for §6.8's generalizing model, measured rather than assumed.

### 12.7 Player profiles

`--profile <name>` records every finished game under
`resources/game_logs/gui_user_profile_<name>/`, so play can be analysed across a season rather
than inside one game:

```
profile.json          identity and the running totals
games.jsonl           one line per game: outcome, seed, and the regret seen at the time
games/game_0007.npy   that game's hands in §11.5's format, plus its .json sidecar
```

**What is stored is hands, not mistakes.** A mistake is a statement about a *policy* — the gap
between what was played and what the current model would play — so freezing it at play time
leaves a catalogue that rots as the model improves, and a "mistake" from six weeks ago comes to
mean something different from one recorded today. §11.5's rows store the decisions instead and
`session.replay` re-prices them against whatever model is loaded, so the whole history stays
judged by one standard. The regret measured while playing is kept on the game's line too, tagged
with the model that produced it, because it is what the player was actually shown — but it is
secondary to the replay.

One game per part file, which is §11.5's own advice at this shape: parts load independently and a
crashed session cannot corrupt the games before it. Only *finished* games are recorded; an
abandoned one would skew the win rate a player is tracking.

Two things the format has to carry that a bare log does not. The **seat the player held**, since
a log holds both sides and re-derived mistakes would otherwise include the opponent's. And the
split by **who dealt first**, because that is worth about eleven points of win rate (§11.2.1) —
blending the halves would let the deal read as improvement.

`Profile.replay` and `Profile.weakest_spots` are the analyzer's foundation: the latter pools
regret per hand by decision type and by whether the player held the deal, which is the question
a single game's catalogue cannot answer.

---

## 13. Milestones

Effort is in **focused developer-days**, assuming someone who already knows this codebase (it is
theirs) and who is following the design rather than rediscovering it. Ranges are honest, not
padded — the wide ones are wide because the work is genuinely uncertain, and the note under the
table says which those are. **Compute time is not included**; §4.3's `tol⁻²` episode budgets and
§11.3's 100k-game runs are wall-clock costs that run alongside development, not instead of it.

| # | deliverable | done when | LoE | dominant cost / risk |
| --- | --- | --- | --- | --- |
| 0 | `tests/` written as the spec | cases audited; suite red only on missing modules | — | **done** |
| 1 | `src/core/` ported + `pegging.py` written | `pytest version_3/tests` green; tables cache and reload | **3–4 d** | ✅ **done** — incl. §5.6 serving; 935 tests |
| 2 | stage 1 vectorized, `peg_ev = 0` | v2 structural parity (§2.4); full pass in seconds; §10.2 benchmarked | **3–4 d** | ✅ **done** — 962,988 nodes, 1.54 s/iteration and an 18 s solve on one core |
| 3 | δ₁ reported | exact oracle gap per seat, decomposed into mixing vs. stale (§4.2) | **0.5 d** | ✅ **done** — plus `report.py` for *where* the gap lives; it is diffuse, worst 1% of deals carry 7–8% |
| 4 | `src/stage2_pegging/` self-play running | plausible peg totals; average points sane | **3–4 d** | ✅ **done** — dealer 3.71 / non-dealer 2.44 per hand, ~10k episodes/s |
| 5 | `peg_ev` extraction + shrinkage | `peg_ev[1820, 2]` with adequate sample counts | **1–1.5 d** | ✅ **done** — stratified coverage; every cell sampled |
| 6 | §6.7 best-response **machinery** | a gap *can* be computed: tree terminates, belief stays normalized, δ₂ ≥ 0, best responder provably blind to their cards | **4–6 d** | ✅ **done** — compact rules pinned to `PeggingHand` over 240 playouts; ~1.2 s/hand after caching |
| 7 | outer loop wired, tolerance-scheduled, **+ joint keep×discard blockers (§9.4.2)**, **+ δ₂ validation deferred from 6** | discard policy visibly shifts vs. milestone 2 (§8.6); `gap` and `ρ̄` traced; opponent's keep conditioned on all six known ranks; δ₂ recomputed on the corrected belief and *then* judged | **4–5 d** + tuning | ✅ **done** — converges at k=6 on the noise floor; δ₁ stale 0.006, δ₂ ≈ 0.82/seat |
| 8 | `game/` driver + `Player` protocol + §11.5 log | a full 121-point game plays out; 100k hands log and replay bit-identically | **2–3 d** | ✅ **done** — 100k hands replay exactly in 10 s; 30 B/hand, compression prototyped and declined (§11.5) |
| 9 | §11 bot ladder | (a)/(b)/(c)/(d) vs full, per seat, decomposed by source, with CIs | **1.5–2 d** | ✅ **done** — goal 2 worth +0.22 pts/hand, goal 1 not measurable (§11.1.1); ladder writes §11.5 logs |
| 10 | §12 GUI: spectate + play + move review | regret surface visible per move; replays from the log | **3–5 d** | ✅ **done** — `gui/{review,session,assets,terminal,tk_app}.py`; evidence-gated severity (§12.3); card art + full peg history (§12.4–12.5) |
| 11 | §6.8 feature/model bake-off | δ₂-vs-episodes curves for tabular / linear / torch; ablation table | **7–9 d** + compute (§6.8.4) | ✅ **mostly done** — feature layer, leakage guard, linear + MLP, batched learner, parallel referee, curves and a two-model ablation (§6.8.06). Model 5 (torch on a raw encoding) not attempted |
| 11a | §6.8.5 compiled trainer + the tabular ceiling | a billion episodes is affordable; δ₂-vs-episodes measured far enough out to tell data limits from abstraction limits | **2–3 d** | ✅ **done** — `stage2_pegging/fast.py`: 15.6k → 2.67M episodes/s (§10.7), 216 → 40 bytes a slot; 2^30 episodes in 402 s; **δ₂ converged at 0.648 ± 0.016**, +0.297 pts/hand over milestone 9 on the ladder; per-move audit in §11.1.3 puts the residual at the *opening* of the hand, not the endgame |
| 11b | §6.9 softmax as the binding abstraction | δ₂ measured against the serving parameterization rather than only against the data | **1–2 d** | ✅ **done** — τ retuned 1.0 → 7 takes δ₂ 0.648 → 0.252; argmax/sampling split found (the ladder had never played the policy δ₂ scored); free-weight ascent reaches ≤0.216 and still falling. §6.9.2: with cards 3+ frozen, regret matching halves the opening gap (0.2166 → 0.1137) in one iteration, mixed strategies confirmed at a minority of sets, no generalization yet |
| 12 | regret matching + richer info-set abstraction | v3.1 | **5 d+** | open-ended by design; deliberately out of the v3 critical path |

**Milestones 0–7 are done.** Stage 1 solves to δ₁ stale ≈ 0.006 in 18 s on one core, stage 2
self-plays at ~12.6k episodes/s, and the outer loop converges at iteration 6 on its noise floor.
The suite is 1,279 tests in under 10 s. Milestones 8–12 remain, and the original estimate of
25–35 developer-days for 1–10 still stands for what is left.

**What the measurements say to do next, which is not what the milestone order says.** §4.2's
decomposition came out δ₁ stale ≈ 0.002 per seat against δ₂ ≈ 0.82 per seat: the ~1.6 points per
hand a best responder gains is **almost entirely pegging**, and stage 1 is solved to within its
own abstraction. That points at milestone 11 (§6.8's bake-off) and at §9.4.4's information set,
not at anything in stage 1. Two cheaper things to try first, both untested:

- the pegging softmax temperature **never anneals** — it sits at 1.0 for every outer iteration,
  unlike stage 1's τ which rises 1.0 → 2.4. That leaves the policy deliberately soft, and its
  contribution to δ₂ is the same mixing cost §4.2 decomposes out of δ₁;
- §6.4's `RegretMatchingLearner` is still unwritten, and §9.4.6 is explicit that self-play
  Monte Carlo converges to a fixed point that need not be an equilibrium.

**Still true from the original plan.** Milestone 8 is worth pulling early despite its position:
the `Player` protocol is what stops §11's harness and §12's GUI from growing separate copies of
the rules, and the log format is what makes every later comparison reproducible. 9 and 10 are
parallelizable once 8 exists, and neither blocks the solver. Milestone 11 is an experiment whose
answer is unknown by construction, so it needs a time-box rather than an estimate.

**Dependencies.** Milestones 8–10 need only numpy; tkinter is stdlib (§12.4). numba is now
installed; torch and scipy are declared in `setup.cfg` but not present, and milestone 11 is the
first that needs them.

## 14. Design ideas for v4

Three threads, and they are not the same size. §14.1–§14.4 change the **objective** from expected
points to probability of winning, which is a research program with an unknown answer. §14.5 is
the list of things v3 learned the expensive way, which v4 should not have to learn again. §14.6
is a software pass that should happen regardless of whether the objective changes at all.

### 14.1 The endgame, and the win-probability objective

The whole thread is one hypothesis: that maximizing `p(win)` and treating each hand as a
probability distribution over score states beats strict EV maximization, and that the gain is
concentrated in the endgame. Everything below is in service of measuring that.

**The state at a hand boundary is exact, not approximate.** `f(p1_score, p2_score, p1_is_dealer)`
is a *complete* Markov state every time a hand ends — at 118–118 exactly as much as at 0–0.
Cribbage carries nothing between hands: the deck is reshuffled, the dealer alternates
deterministically, and no hidden information survives the show. So there is no approximation to
make at hand boundaries, and none is needed "for earlier positions".

What needs approximating is *within* a hand, and it is hardest exactly where the naive reading
assumes it is easiest. Near 121 the game ends the instant someone crosses, so the show order in
`driver.py` — the pone counts, then the dealer's hand, then the crib — decides games: a pone who
pegs out wins before the dealer ever counts a 24-hand. **A hand stops being an atomic transition
once either player is within reach of the target**, which is the same statement as "the endgame
is different", made precise.

**The score lattice is a DAG, and that is worth more than it looks.** 122 x 122 x 2 = 29,768
states, and `pegging.py`'s `PegReason` guarantees that PLAY carries the 2 for 31 while GO and
LAST_CARD are always 1 — one of them is awarded every time the pegging phase closes. So at least
one point is scored every hand and `p1_score + p2_score` **strictly increases**. Backward
induction from 121 therefore terminates in a single sweep: no value iteration, no discounting,
no convergence question, no fixed point in the score dimension. This is §6.9.5's frozen-tail DP
one level up, and it is the reason the endgame is tractable at all.

The fixed point that *does* remain is the hand-level transition kernel — the distribution over
`(delta_p1, delta_p2)` a hand produces — because it depends on the strategy, which depends on
the values. That is §4's outer loop again, one level up: bootstrap the kernel from the v3 EV
policy, solve the lattice by backward induction, re-solve policies against the lattice values,
iterate. Reuse §4.5's common random numbers and noise floor to tell a moved kernel from a
resampled one.

### 14.2 Enumerate or approximate: what the question actually is

Storage is not the question — 29,768 states is nothing. The question is whether an approximation
**significantly simplifies the space a solver has to run in**, and that is a question about the
solver's inner loop, not about the table.

Enumeration gives one hand-level solve per score state. An approximation is only a win if it
changes that count: if `p(win)` turns out to be smooth in `(p1_score, p2_score)` away from the
boundary, then a solver can share work across neighbouring states — solve on a coarse grid,
interpolate between, and refine only where the surface has structure. So the experiment to run
is not "enumerate vs. approximate" as a choice, it is:

1. solve the lattice exactly by backward induction (cheap, per §14.1);
2. **measure the curvature of the resulting surface**, and find where the solved policy actually
   changes as a function of score;
3. fit `f` to the exact answer and report where it is faithful and where it is not.

That ordering matters because it makes the approximation an output of the exact solve rather
than a prior assumption about it, and because step 2 is the thing that says how coarse a grid
the solver can get away with. Expect the surface to be smooth in the middle of the board and to
have real structure near 121, where the show order and the pegging count decide games.

**Periodic structure and the rule of 26.** Step 2's curvature map is also what tests the folklore.
The rule of 26 is cited constantly; whether the solved `p(win)` surface shows anything at the
multiples of 26 — 26, 52, 78, 104 — is a question this model can answer and almost nobody has
the machinery to ask. Two things to be careful about. First, the rule is a statement about
*average points per deal*, which is an expectation; a periodic feature in a win-probability
surface would be **evidence about pace, not a derivation of the rule**, and the write-up should
not claim more than that. Second, v3 already holds every term needed to check the EV version
directly (`peg_ev[1820, 2]` plus the hand and crib score tables), so that measurement does not
need any of §14.1's machinery and can be run today as a baseline to compare the win-rate
version against.

### 14.3 An aggression parameter, and why it is a tractability device

Solving every endgame position exactly may not be affordable, so the fallback is a model with a
single `aggressive/defensive` parameter: at zero it plays the EV-optimal strategy, and some
function of the score state pushes it toward risk when behind and toward safety when ahead.

**The caution, from v3.** A one-dimensional knob is a bet that the good strategies lie on a 1-D
curve through policy space, and v3 measured that shape of bet failing. §6.9 found the *scalar*
softmax temperature to be the binding abstraction — not the information set, not the episode
count — and widening it from one number to a per-(seat, card) grid still only moved δ₂ from
0.3359 to 0.3110. Expect an aggression scalar to under-fit the same way.

**The synthesis that makes it worth building anyway.** Do not hand-design the map from score
state to aggression. Solve exactly on the subset of endgame states §14.1 can afford, then **fit
the aggression parameter to that exact answer** — the map becomes a regression onto known-good
play rather than a guess, and the residual of that fit is a direct measurement of how much the
1-D restriction costs. If the residual is small, the parameter generalizes to the states never
solved exactly, which is the entire point. If it is large, that is the answer to the hypothesis
and it was cheap to get.

Under a `p(win)` objective, note that aggression is *determined* rather than chosen: the score
state already implies how much variance a rational player should want. The parameter is a
compression of that, not an extra degree of freedom.

### 14.4 Two objectives, two models, in that order

`p(win)` is nonlinear in the score, so **a mean is no longer a sufficient statistic** and the
stage-1/stage-2 interface does not survive the change unmodified. §4 rests on `peg_ev[1820, 2]`
being an expectation, which is legitimate only because points add. A win-probability stage 1
needs the *distribution* of the pegging differential per keep, conditioned on the score state —
and `1,820 x 2 x 29,768` is about 108M cells before anyone asks for a distribution instead of a
mean. Every metric defined on the mean-valued table goes with it: the damping in §4.4,
`peg_drift`, the CRN noise floor, and δ₁ itself. **This is a rewrite of §4, not a change of
objective function, and it should carry its own line in the milestone table.**

Which is the argument for keeping two models rather than one:

| | EV model | win-rate model |
| --- | --- | --- |
| objective | expected point differential | `p(win)` |
| scope | the whole game | a **selection of endgame states** |
| interface | `peg_ev[1820, 2]`, a mean | a distribution over differentials, per score state |
| status | v3, working | v4, unproven |

The staging follows from that. Train the EV model first (it already exists), use it to produce
the **win-percentage score distributions** — which states real games actually reach, and with
what mass — and then spend the win-rate training budget only on the endgame states that
distribution says matter. A single united model is cleaner; two is likely to be what is
affordable, and the score distribution is what makes the second one's scope a measurement rather
than a guess.

### 14.5 What v3 learned that v4 should not relearn

**Generalization works here; do it before widening the key.** §6.8.2 fitted the converged table's
own action values: `simple` explains 27.6% of their variance, an MLP on the same features
explains 94.7%. And §12.3 found 44% of real decisions landing on a key the learner never
visited, so the prior is most of what a finished table says. v4 adds score conditioning, which
multiplies the key space — so the function-approximation work has to come **first**, or the
coverage hole gets strictly worse.

**Serving is part of the policy, and v4 cannot keep argmax.** v3's deepest process bug was that
the ladder scored a different object than δ₂: `PolicyPeg` takes the argmax, which no temperature
can move, so the swept serving grid was inert on every ladder row (§11.1.5). Under `p(win)` this
stops being a measurement bug and becomes a modeling error — the endgame mixes in equilibrium,
so an argmax policy is exploitable by construction. Make *how a policy is served* an explicit
property of the policy object, so a metric and a match cannot silently disagree about which
strategy they are describing.

**The new objective makes v3's equilibrium tooling more applicable, not less.** `p(win)` is
exactly zero-sum — the two players' probabilities sum to 1 — which is a cleaner fit for §6.9's
minimax and regret matching than point differential ever was. The frozen-tail DP (§6.9.5), the
freeze-decided-nodes trick (§6.9.8) and the belief-tree best responder all port. Budget for the
**measured** speedups rather than the predicted ones: §6.9.8's freeze cut node counts 8.2x and
wall-clock only 2.04x, because the nodes it removed were the cheap ones.

**Seat vs. role caused seven bugs.** Renaming `non_dealer` to `pone` is right and insufficient —
a rename does not stop one bare int being used as two different things. Make seat and role
distinct types. v4 introduces a third axis, *which score is mine*, that will mix with these the
same way unless the type system stops it.

**Fix the temperature convention and the conflation.** v3's `temperature` is an **inverse**
temperature, so larger is sharper, and that should follow the standard convention. The subtler
half is §6.9.7: training temperature and serving temperature are different knobs with different
optima — training governs exploration (training on the swept serving grid cost 13% of the
table's information sets) and serving governs exploitation. They shared one parameter for most
of v3. Give them separate names.

**Decide what "better" means before building the thing that optimizes it.** §4.5's common random
numbers and noise floor are why every drift number in v3 is trustworthy, and a win-rate
objective is *higher* variance than a points objective — §11.3 already needs ~100k games to
resolve a margin — so v4 needs that machinery more, not less. Beyond that, the **bot ladder
should be the primary measure of relative strength**, and v3's ladder is not yet good enough for
that job:

* it scores points per hand, which stops being the objective the moment `p(win)` is; win rate
  over 121-point games has to become the headline number, with points per hand demoted to a
  diagnostic;
* every rung is a *fixed, weak* opponent, and §11.1.4 measured what that does — a mixed strategy
  **loses** to weak fixed opponents while being less exploitable, so a ladder of weak bots ranks
  robustness backwards. Add a rung that best-responds: the δ₂ machinery already computes one;
* add self-play against the previous iterate, so the ladder can see a model that has stopped
  improving rather than only a model that beats the same old baselines;
* keep §11.1.5's lesson in the harness, not just in prose: a rung and a metric that claim to
  describe the same policy should be constructed from one object.

### 14.6 Software design review

v3 was built to be a much more sophisticated system than v2, and it shows: there is a lot of
experimental scaffolding from the iterations that produced §6.8 and §6.9. v4 should take a pass
at **reducing** that complexity before adding more.

* audit which classes and objects can be consolidated without a performance cost — `Accumulator`
  and `FlatAccumulator`, `TabularPolicy` and `FlatPolicy`, and the several policy-serving paths
  are the obvious candidates;
* consider object scope deliberately; several are used across modules that should not know about
  each other;
* take another pass at the code path that actually trains the winning model, separating it from
  the experiment scaffolding that surrounds it;
* the two renames above (§14.5) belong to this pass.
