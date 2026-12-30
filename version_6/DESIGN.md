# version_6 design

> Status: complete draft. version_5 is complete and measured, and its §17 holds the decisions this
> document expands. §8 is the build order. Three items are marked **OPEN**: each names the
> milestone that closes it, and §7.1 is the fallback if the one that gates the others closes badly.
> No code is written beyond the skeleton of §4.5's settled layers; `DISPOSITION.md` records what
> happened to each version_5 component it replaces.

## 1. Goals and non-goals

version_6 keeps version_5's model and rewrites its implementation. What version_5 settled is not
reopened here: the objective (version_5 §5.1), the score lattice and its descending order
(version_5 §5.6), the discard/play fixed point (version_5 §5.8), the information-set projection
(version_5 §6.1), and the ladder's measurement discipline (version_5 §9). Those are inputs.

What version_5 did not settle is where its remaining error comes from, and the answer it arrived at
is the brief for this version.

1. **Sampling distribution accuracy is the frontier.** version_5's last months of measurement all
   converged on one thing: the tail's values are a conditional expectation over hidden state, and
   the prior that expectation is taken under matters more than the precision of the expectation
   itself. §2.3 has the number that establishes it. Everything in §4 follows.
2. **Solve the later plies rather than sample them.** With four-card keeps, plies 5 to 8 are small
   enough to compute exactly, and §4.1 gives the case analysis and the cost bound. Sampling stays
   available, because a solved tail against the wrong belief is worse than a sampled one against
   the right belief -- which version_5 measured rather than assumed.
3. **One implementation of each thing, again, and enforced this time.** version_5 had the rule and
   kept it where a linter checked it; the half left to intention drifted (§2.2). Whatever layering
   version_6 settles on is enforced the same way version_5 enforced the `oracle/` rule.
4. **Fewer components.** version_5 is 79 source files over 20,561 lines, with 47% of the source in
   one package. §4.5 is the consolidation pass.
5. **The same deliverable.** An EV model, a small band of board-aware models, and a GUI to play and
   train against. §6 is the acceptance.

**Non-goals.** A better model of cribbage; suit information in the play (§4.4); the full lattice,
which version_5 priced out of any schedule (§2.2); and any component that works only under an
affine objective (§4.3).

## 2. Summary of version_5 and learnings from it

version_5 set out to make version_4's model affordable. It succeeded at the implementation and
failed at the premise: the model is faster by large factors, and the thing those factors were meant
to buy is still out of reach.

### 2.1 What version_5 built

All twenty milestones M0 to M19 have code behind them, with tests. The shape of it:

| | files | lines |
| --- | --- | --- |
| source | 79 | 20,561 |
| tests | 68 | 14,311 |
| DESIGN.md | | 6,312 |

Against the predecessors, version_4 was 148 files over 26,439 lines and version_3 was 62 over
20,635. So version_5 carries half version_4's file count at 78% of its lines, and the consolidation
goal was met relative to version_4 even though §4.5 says it was not met absolutely.

### 2.2 What it cost, against what it predicted

**The implementation estimates were about right and the compute estimate was wrong by two orders of
magnitude.** version_5 §16.2 estimated 46 to 64 focused days for M0 to M19; the source tree spans
2026-09-10 to 2026-09-27, about eighteen calendar days. Those are different units and the
comparison should not be pressed, which is the same caution version_5 §16.5 gives about version_4.

The compute is where the project turned:

| version_5, `STANDARD` | |
| --- | --- |
| full lattice, as estimated in version_5 §16.4 | **56 days**, stated as a floor |
| a converged board, measured | 7.5 h, then **10.3 h** at 12 rounds |
| full lattice, measured | 4,563 days, then about **6,300** |

That is 80 to 110x, and it arrived after the constant-factor work was already spent: version_5 §6
took the leaf pass from 2.62 h to 61 s, the discard stage from 21.1 h to minutes, and CFR from 4.04
to 2.09 s an iteration. version_5 §16.3 reads it correctly -- "80x is not an optimisation target,
it is a scope signal" -- and version_5 §8.7 changed the deliverable from the lattice to a band.

**Two process lessons worth carrying.** version_5 §16.3 on acceptance criteria: version_5's M13
was satisfied by a leaf that valued only the play, so both sides omitted the same five of six
scoring events and
agreed by sharing a mistake. *A criterion that compares two of your own components can be passed by
a shared mistake.* And version_5 §14.3's layering table lists `sweep/` and `bot/` as packages;
neither was built, and their contents landed in `model/`. The one rule that was enforced in a
linter -- `oracle/` imports nothing from `model/` -- held for the whole project. The rest did not.

### 2.3 The findings that set version_6's scope

**The board-aware model is better where it applies and invisible where it is measured.**

| version_5 ladder, `STANDARD`, full games | |
| --- | --- |
| corner per-visit gain over the EV model | **+0.13841**, LOS 1.0000 |
| corner occupancy | one game in **672** |
| per game | **+0.000235** |
| full-game ladder, `band-240` against `ev` | **0.4959 +- 0.0011** |

**An exactly evaluated tail lost to a sampled one.** version_5 built the plies 5-8 continuation by
enumeration over the complete cell space, iterated it to a fixed point, rebuilt the boundary behind
it and re-solved the head against it, then rated the two models with each side on its own discard:

| version_5 ladder, `STANDARD`, full games | |
| --- | --- |
| `50M` sampled tail score | 0.5078 +- 0.0005 |
| edge to the enumerated tail | **-5.4 +- 0.4** |

The enumeration was exact over its cell space and used a uniform prior over rank multisets; the
sampled tail carried a reach-weighted prior and sampling noise. **Exactness against the wrong prior
lost to noise against the right one**, by about thirteen standard errors. This is the single result
version_6 is designed around, and §4.1 and §4.2 are its two consequences.

**A continuation cannot be swapped under a solved head.** version_5 §9.15 measured **-6.8** rating
points for serving a head a tail it was not solved against. Any toggle between continuations is
therefore part of a model's identity and not a runtime switch (§4.1).

## 3. Terminology

**A ply-k model solves plies k through 8.** The ply-6 model is plies 6 to 8; the ply-5 model is
plies 5 to 8 and is what version_5 §5.5 calls the tail; the window the head solves is plies 1 to 4.
One name per span, used throughout.

**The belief** at a node is the joint distribution over the two seats' hidden holdings. **The
prior** is what that distribution is drawn from before any conditioning. Where this document says a
value is *exact*, it means exact given a stated belief unless it says otherwise.

## 4. What changes

**Which size a result is from.** Every measurement in this section names the problem size it was
taken at, in the table's first column or in the sentence introducing it. Where a figure carries no
size it is `STANDARD` -- thirteen ranks, four suits, six dealt, four kept -- and a figure from
`CRAMPED`, `MINI` or `NARROW` always says so. The distinction is load-bearing rather than tidy:
the reduced sizes exist to make go edges dense or absent (§3), so a rate measured at one of them
is a statement about that size and not about the game.

### 4.1 The later plies are solved, not sampled

The ply-6 model is computed explicitly. With 3 cards remaining there are three cases:

* One player holds all 3: a maximization for that player, with no hidden state.
* The player to move holds 1: the move is forced, and the opponent then holds both remaining
  cards, so it is again a maximization.
* The player to move holds 2: compute the marginal distribution of the opponent's last card and
  maximize the expectation against it. **Exact given the belief, not exact outright** -- that card
  is whatever survived the opponent's earlier choices, so the belief is a function of their
  strategy and this is a fixed point rather than a decision problem.

Both must be available for the third case: solving against a fixed belief, and iterating the belief
by CFR or by monte carlo.

**Whose turn it is is not settled by the public state**, because a go depends on private holdings.
The case analysis above is over card splits, and the go is handled as a mask over holdings rather
than as a branch, the way version_5 §5.5 and its `model/head.py` already do.

**The ply-5 model should cost no more than 3x the ply-6 model.** The player to move holds at most 3
cards and each choice reduces to the ply-6 problem. Verified against version_5's enumeration: the
first three plies are forced to pone/dealer/pone, since three cards cannot carry the count past 30,
so the ply-5 splits are only `(2,2)` and `(3,1)` and the mover never holds 4.

| `STANDARD` | units | cells |
| --- | --- | --- |
| ply 5 | 25,314 | 199,846,556 |
| ply 6 | 198,044 | 233,964,276 |

Ply-6 states are 1.17x ply-5 states, so the bound holds at about 2.6x.

**Plies 1 to 5 are solved by CFR and not sampled.** An earlier draft had monte carlo initializing
them -- playing the whole hand by softmax over its own table, falling back to a heuristic at
information sets the sampler never reached -- with a toggle in the digest selecting between that and
an explicitly solved ply-5 model. Both the sampling and the toggle are retired; §4.1e records what
they were doing and what replaces them.

### 4.1a The window ends at ply five, because that is where the tail stops being a game

**The seam moves from ply four to ply five.** CFR solves plies one to five; the tail is the ply-6
model, which is a decision problem. The ply-4 boundary that M9 built is retired.

**Why: at a ply-4 boundary the tail is a signalling game, and at a ply-5 boundary it is not.**

| `STANDARD` | leaf cells | both seats choose |
| --- | --- | --- |
| ply 4 | 277.6M of 307.0M | **90.4%** |
| ply 5 | 0 of 784.7M | **none** |

Every ply-5 leaf is `(2,1)`, `(1,2)` or `(3,0)`: at most one seat ever has a choice, so the tail is
exact given the belief. At a ply-4 leaf both seats hold two cards and both choose, and the opponent
sees the rank laid but not the holding it came from -- so its belief is a function of the mover's
strategy, and the mover's choice a function of that.

**That game needs mixed strategies, measured two ways.** Best-response iteration cycles with period
two from 12 of 12 random starts at every leaf with a count of 21 or less, and reaches a pure fixed
point from all 12 starts above it -- so **57% of `(2,2)` leaves have no pure equilibrium**. CFR run
inside a leaf agrees from the other direction: 34 of 78 two-option classes stay genuinely mixed at a
low count, 0 of 21 at a high one. `jit/sweep.py` takes pure argmaxes and structurally cannot
express the answer on those leaves.

**The deeper window is free on the leaf values and costs nothing in extra work.**

| `STANDARD` | 4 plies | 5 plies |
| --- | --- | --- |
| raw leaf cells | 306,954,193 | 784,676,347 |
| after unit dedupe | 64.8% | 31.7% |
| after §4.4a compaction | 66.4% | 41.1% |
| **after both** | **58.0% -- 177,962,954** | **23.4% -- 183,552,165** |

Raw it is 2.6x larger; after the exact prunings it is **1.03x**. Dedupe improves from 1.5x to 3.2x
because resets wipe more history deeper in, and compaction from 33.6% to 58.9% dropped because more
gos have happened. The two stay substitutes rather than complements, as §4.4a found at ply four.
Line evaluations also fall, from about 1.80B to 1.47B.

**What the ply-4 alternative would have cost.** Solving each leaf as the game it is means CFR inside
the leaf, which converges at O(1/sqrt(T)) and is still moving at 16,000 iterations:

| `STANDARD`, iterations | mean error per cell | boundary cost |
| --- | --- | --- |
| 1,000 | 0.0139 | 1.1 core-hours |
| 4,000 | 0.0077 | 3.5 core-hours |
| 16,000 | 0.0034 | 13.2 core-hours |

and that is **per belief refresh**. The five-ply tail re-solves by an argmax over a belief-free
tensor instead, in seconds. Since the belief must be allowed to move freely -- assuming otherwise is
what §2.3 is a record of -- the ply-4 route was not affordable at any accuracy worth having.

**What the frozen belief was costing, for the record.** Against a 32,000-iteration equilibrium the
shipped pure kernel is off by a mean of **0.246** per cell and a maximum of 8.0, with residual
solver error of 0.003. Two causes, separable: mixing, which is a low-count phenomenon, and the
belief being applied unconditioned below the leaf, which costs a mean of 0.097 even where pure
strategies suffice.

**One CFR iteration, with hard constraints and no sampling anywhere.**

| `STANDARD` | entries | | |
| --- | --- | --- | --- |
| reach | 45,787,129 | float32 | 0.17 GiB |
| value | 45,787,129 | float32 | 0.17 GiB |
| regret | 46,394,090 | float32 | 0.17 GiB |
| strategy sum | 46,394,090 | float32 | 0.17 GiB |
| leaf tensor | 221,739,623 | int8 | 0.21 GiB |
| **total** | | | **0.89 GiB** |

27,566,704 information sets, and about 315M operations a pass. Dense kernels at those sizes run one
iteration in roughly 0.27 s, so a thousand iterations is minutes rather than hours -- though a real
pass gathers and scatters through the DAG rather than running contiguously, so budget several times
that. **Reach pruning is not needed and barely helps**: keeping 99% of the mass under a uniform
policy still needs 90.3% of cells, against the 4.3x the exact prunings give.

**Monte carlo is halved here and retired entirely in §4.1e.** version_5 used it for two jobs:
defining the tail, in `model/tail.py`, where plies five to eight were valued by playing the tabular
model to the end; and seeding the solved region. The first disappears the moment the tail is
solved, and it is the one §2.3 attributes -5.4 rating points to. The second was expected to remain
and cover five plies -- §4.1e measures what it is worth once §4.4a's prunings have run, finds 10%,
and drops it too.

**The ply-5 kernels, built and measured.** `sweep.five_matrix` dispatches the three shapes:

| `STANDARD`, shape | per leaf | leaves | total |
| --- | --- | --- | --- |
| `(2,1)` | 1,149 us | 578,251 | 11.1 min |
| `(1,2)` | 989 us | 79,338 | 1.3 min |
| `(3,0)` | 615 us | 14,832 | 9 s |
| **whole boundary** | | **672,421** | **~12.5 min** |

slightly under the ply-4 boundary's 14.8 minutes, as the line counts predicted. §4.3b re-measures
the same sweep at 12.8 minutes on a later build; the two are one quantity read twice and the
difference is run-to-run, not a change in the kernels.

**They take one distribution, not two.** Three cards remain, so whoever chooses is guessing at a
single opponent card and never at a holding -- `w_one`, thirteen classes, is the only belief a
ply-5 leaf has room for. Two of the three shapes hold no decision at all and are a straight
`exact_value` sweep; `(2,1)` holds one, and the only recursion anywhere in them is the stranded
mover whose go resets the count and hands the lead back.

**What this retires.** `jit/sweep.py`'s `leaf_matrix`, the `(2,2)` path, solves exactly the case
that moves inside CFR, and goes, along with `_rows31`, `_rows13` and `uneven_matrix` -- the ply-5
kernels replace them rather than reusing them, because a seat holding three cards against one is a
ply-4 shape and does not occur a ply deeper. `model/boundary.py` survives with a different
dispatch, and `model/window.py` already builds the five-ply window -- 752,070 nodes, matching
version_5.

### 4.1c The CFR pass needs compiling, measured rather than assumed

`model/solver.py` holds the passes: reach forward over `window.order_of`, values back, regret
matching, strategy averaging, with leaf values from `sweep.five_matrix` under the belief the reach
itself carries. Written in numpy with a Python loop over nodes, measured at the standard size:

| | |
| --- | --- |
| layout | 8.7 s, 752,070 nodes |
| one iteration | **9.2 s** |
| peak resident | **6.6 GiB** |
| 1,000 iterations | 2.6 core-hours |

**That is about 30x what the arithmetic costs.** §4.1a measures the work at some 315M operations a
pass, which contiguous kernels run in about 0.3 s. The gap is interpreter overhead: 9.7 us a node
at `CRAMPED`, and a node's share of the real arithmetic is nearer 0.4 us. Only 79,649 of the
752,070 nodes carry an action at all, so the loop spends most of its visits on slicing for leaves.

**Memory is the sharper constraint.** §4.1a's 0.89 GiB is a projection at float32 with an int8 leaf
store; the code allocates float64 throughout, and the measured breakdown is below. The numpy pass
additionally carries per-iteration allocation -- chiefly a fresh strategy array per node -- which
the compiled pass does not.

**Compiled, and measured again.** `jit/cfr.py` walks the same passes over flat arrays that
`model/solver.Flat` builds -- an order, per-node offsets, edges, and where a holding lands when it
crosses one. Nothing in it knows what a card is, which is what keeps it in `jit/`.

| `STANDARD` | numpy | compiled |
| --- | --- | --- |
| one iteration | 9.2 s | **0.97 s** |
| 1,000 iterations | 2.6 core-hours | **16 min** |

**9.5x**, against a theoretical 0.3 s -- so interpreter overhead is gone and what is left is memory
traffic and the scatter through the carry maps.

**Where the memory actually goes**, peak resident at each stage of the build:

| `STANDARD`, stage | peak resident |
| --- | --- |
| `window.build`, 752,070 `Node` objects | 0.76 GiB |
| `Layout`, with the per-node index maps | 2.09 GiB |
| `Flat` | 3.28 GiB |
| `Compiled`, leaf values placed | 6.12 GiB |
| one iteration | **6.95 GiB** |

**An earlier draft had the attribution backwards and it matters.** About 2.0 GiB is Python-side --
the `Node` objects and the `Layout`'s maps -- and `Flat.release` recovers all of it once the flat
arrays exist. But the single largest term is the leaf value array at **2.40 GiB**, and that is
float64 holding what §4.4a has already compacted from 784,676,347 cells to 322,110,613, a 2.44x
reduction. At float32 it is 1.20 GiB, and `place_leaves` now writes float32. Calling the resident
set "mostly Python objects" was wrong in the direction that matters, because it pointed the next
fix at the cheaper of the two.

**Releasing means clearing a cache, not dropping a reference.** `window.build` is memoized, so the
752,070 `Node` objects outlive every reference a caller holds; `release` clears that cache as well.
A `Flat` that has been released serves `Compiled` and nothing else, which is why `Compiled` now
reads the flat arrays rather than reaching back through `layout`.

The numpy version stays as the readable statement and as what the compiled one is checked against,
the same arrangement `jit/tail.py` has with `model/ply6.py` -- array for array over twelve
iterations, not just the root value, because regrets feed the next iteration's strategy and an
error in the backward pass surfaces a step after it is made.

**A third go bug, and a numerical one.** The kernel masked the stranded mover correctly but let the
*opponent's* reach flow down a go edge at nodes where **no** holding is ever stranded: the public
state permits a go, so the edge exists, but it cannot be taken. Wherever two parents shared a
reset that doubled the reach. `MINI` could not have caught it.

Then the two implementations agreed on the first iteration and diverged on the second, by a regret
of **6.9e-18**. Regret matching divides by the total positive regret, so a row holding nothing but
rounding noise produces a confident pure strategy out of it, and the two rounded onto different
actions. `cfr.TINY` is the floor that fixes it, and it is a floor rather than a tolerance: below it
a row falls through to the uniform spread, which is what the theory says any such row may play.
What it is *not* is a thing to run ten thousand iterations through: CFR converges at O(1/sqrt(T))
and §4.1a's in-leaf experiment was still moving at 16,000, so a day of compute would buy one solve
at one belief.

**Two bugs the invariants caught**, both invisible at `MINI`, which cannot reach a go:

  * the backward pass added the go-edge value for *every* holding, when only a stuck one goes
    there and the opponent's two branches are disjoint by mask;
  * it gathered the opponent's value from children the forward pass had skipped -- actions no
    admissible holding can lay, which a node may still declare because its action list comes from
    the public state and its support from §4.4a.

The guards are that **joint reach is conserved** -- not each seat's own, which survives the
opponent's branching by design -- and that **the two seats agree** with the value summed straight
off the leaves. A third error was in reading rather than computing: a counterfactual value excludes
the reach of the seat reading it, so the root value is `reach . value` and not `sum(value)`. That
one hid while the prior was all ones and appeared the moment it was normalised.

### 4.1b Epsilon is true exploitability, measured one seat at a time

**`epsilon` means exploitability**, and it is computed by freezing one seat's strategy, solving the
other's best response against it, and taking the gap. One number per seat; the pair is what M9's
"`epsilon` falls" and M15's "`epsilon` per seat per board" both refer to.

Freezing is what makes it computable. Against a fixed opponent the responder faces no hidden
decision of its own making -- the opponent's mixture is part of the environment -- so the best
response is a maximisation over the same window the solve already walks, not a second equilibrium.
It costs one extra pass per seat, not another solve.

**It is a gap against the opponent's mixed strategy, not against a purified one.** Replacing the
frozen seat's mixture with its most likely action would measure a different and easier game, and
would flatter the solver exactly where mixing is doing the work -- which §4.1a measures at 57% of
ply-4 leaves and which CFR now carries at ply five.

**Built.** `jit/cfr.best_response` carries only the responder's value vector: where the responder
acts it takes the best action, and where the opponent acts it sums, because the opponent's own
probabilities are already inside the reach it was handed. That reach is what freezes the opponent,
and it is the mixed strategy rather than a purified one. `Compiled.exploitability` returns the two
gaps and the profile value, and runs both passes with learning off -- reading the strategy must
not change it, or the next iteration is solving something else.

At `CRAMPED`, over a solve whose value settles at -1.8813:

| iterations | `epsilon` pone | `epsilon` dealer | total |
| --- | --- | --- | --- |
| 1 | 1.0351 | 1.0367 | 2.0717 |
| 50 | 0.0580 | 0.0603 | 0.1183 |
| 800 | 0.0052 | 0.0050 | 0.0103 |
| 3,000 | 0.0018 | 0.0017 | **0.0036** |

**`epsilon` falls**, which is M9's acceptance, and rather faster than the O(1/sqrt(T)) bound.

**What is tested is that it is a best response**, not that the number decreases -- a number can
fall for many reasons. Against the same frozen opponent, no other strategy for the responder may
score better, which is checked against the average itself and against random profiles. Without
that the gap is an underestimate and means nothing.

**The table above is exploitability in a fixed game, and that is not the whole quantity.** A ply-5
leaf's value is a tail solved against a belief, and the belief is a function of the strategy, so a
profile and the game it is graded in move together. Freeze the leaf values and `epsilon` measures
how well the solver did at the game it was handed; it says nothing about whether that was the
right game. Measured both ways at `CRAMPED`, the difference is not a detail:

| | `epsilon` at 8,000 iterations |
| --- | --- |
| against its own frozen leaf values | 0.0035 |
| against the boundary its own average strategy implies | **0.299** |

**85x**, and the second number does not fall with iterations at all -- 0.296 at 500 and 0.299 at
8,000. So a frozen boundary converges precisely onto an equilibrium of a game nobody is playing,
which is §2.3's uniform-prior failure in miniature and would have been reported as a converged
solve. **The self-consistent form is the one that means exploitability** and the one §4.2b's
schedules are ranked on: re-solve the boundary against the profile's own average-strategy belief,
then measure.

**So `Compiled.exploitability` does that itself** where a boundary is attached, rather than
leaving it to the caller. `_settle` has just put the average strategy's reach in place, so the
boundary is re-solved against it before the two best responses run and put back afterwards. A
caller cannot opt out, which is the point: the flattering number is the one that comes for free,
and it is the one that would get reported.

**Two measurement traps, both of which produced wrong numbers here before they were found.**

*Reading it perturbs it.* `exploitability` runs both passes, so it overwrites `reach`, `sigma` and
`value`. A caller sampling it mid-run leaves the next iteration reading the average strategy's
reach instead of the current one -- and because §4.2b's dynamic cycles rather than converging, the
perturbation does not wash out. The same configuration measured 0.0299 with one set of sample
points and 0.0313 with another. A reader must snapshot and restore, which is a stronger
requirement than running the passes with learning off.

*One sample is not the statistic.* Sampled every 125 iterations between 7,000 and 8,000, `epsilon`
swings **9.6% to 19.0%** about its mean at the reduced sizes. That is the cycle, not noise in the
usual sense -- the solve is deterministic and repeats exactly -- but it has the same consequence:
any two schedules within about 20% of each other cannot be ordered from single readings, and three
rankings taken that way in this design were wrong. **A late-window mean is the comparable number.**

At the standard size, over 752,070 nodes and with stand-in leaf values, it behaves the same way:

| iterations | wall | `epsilon` total |
| --- | --- | --- |
| 10 | 10 s | 0.4764 |
| 50 | 32 s | 0.1767 |
| 200 | 118 s | 0.0681 |

Those leaf values are stand-ins, so the table is the shape and not the quantity; §4.2e carries
the standard size read against a real prior in the self-consistent form.

**Measuring costs 1.5 s**, about one and a half iterations, so it can be read often rather than
being an event. The 6.0 GiB resident recorded here was measured before `Flat.release` and the
float32 leaf array; §4.3b carries the current figure.

### 4.1d What the five-ply decision retired

The ply-4 boundary is gone rather than left beside the ply-5 one. `jit/sweep.py` falls from 884
lines to 313: `leaf_matrix`, `uneven_matrix`, `_rows31`, `_rows13`, `_settled`, `_derived`,
`_line`, `_laid`, `_leading` and two scratch builders, with `tables_of` losing the `rest` table
only they read. `model/boundary.py` loses its two-way dispatch, and `tests/jit/test_sweep.py` goes
whole -- `tests/jit/test_five.py` replaces it.

**`window.PLIES` is five.** It was four, which made every caller pass the depth explicitly and left
the default disagreeing with the decision.

**`model/ply5.py` changes role rather than going.** It is no longer the tail; it is what
`five_matrix` is checked against, and it is checked in turn against `oracle/` at the reduced sizes.
Keeping the slow readable walk is what makes the fast one believable. Its `reachable_splits` did go:
it enumerated the `(2,2)`/`(3,1)` splits that a ply-4 boundary produces, and nothing produces them
now.

**The tests moved rather than being deleted with the kernels they were written against.** Best
response, convexity in the belief, the value of information, seat symmetry, the belief flip, the
frame -- none of those properties is about the depth, and all of them now run at the ply-5 seam
where the opponent holds a single card. Two needed more than a reparameterisation: the reference
for a three-card tail is `model/ply6.below` rather than `ply5.below_for`, and every comparison
against the Python path now carries the node's `paid`, since the kernels answer in utility over
the whole hand's pegging (§4.3a).

**What remains unused, and is not dead.** `game/driver.play_game` and `game/log.HandRecord` are
stubs the linter tracks against M13. `store.artifact.RESOURCES` is where artifacts will land.
`jit/cards.insertion_sort`, `jit/leaf.blocks`, `jit/table.capacity_of`, `rules/cards.deck_of` and
`rules/seats.seat_at` are small primitives nothing has needed yet -- recorded here rather than
removed, because version_5's lesson is that unbuilt things should be *visible*, and each is cheaper
to keep than to rediscover.

### 4.1e Monte carlo leaves the solver

version_5's sampling had two jobs, and only one of them outlived the five-ply window.

**Defining the tail.** Sampling pruned the pegging tree to "reasonable continuations" so that there
was a tail to solve against at all. The five-ply window plus the exact ply-6 tail covers every
continuation, so there is nothing left to prune *to*, and `model/tail.py` is gone. This is the job
that mattered: §2.3 charges it -5.4 rating points.

**Pruning the solved region.** Reach-weighted pruning is worth about 10%, against the 4.3x that
§4.4a's floors and unit dedupe already deliver, on a problem that fits regardless -- 6.95 GiB
resident at about 1.0 s per compiled iteration (§4.1c).

Ten percent is not the argument. Three other things are:

* **Coverage is structural.** CFR visits every information set by construction. A sampled region has
  holes, and a hole needs a fallback heuristic -- a second policy, with no error bound, in a
  codebase whose §6.5 rule is one implementation of each rule.
* **The error does not shrink.** Regret falls with iterations. A sampled prune is permanent bias.
* **Epsilon would measure the wrong game.** §4.1b's exploitability means something only against the
  full game; against a sampled subgame it measures exploitability *within the sample*, which is
  exactly the number version_5 could report cleanly while playing 5.4 points worse.

The 10% was measured under a uniform policy, and reach concentrates as CFR converges, so a late
prune would buy more than that. That argues for an optional late prune, not for sampling at the
front -- and a prune keyed to the current strategy biases the regret that then feeds it.

**Sampling stays where it is not solving:** dealing, the ladder's game play, and `oracle/`'s
verification. "No monte carlo" is a statement about the solver and not about the repository.

### 4.2 Sampling distributions are a plugged-in component

Keep and discard distributions sit behind separate implementation functions -- uniform,
model-derived, or absent where the later plies are solved explicitly -- so that swapping one does
not reach into the kernels.

**Blending is dropped, and the seam is kept.** Blending existed to approximate a belief too
expensive to use exactly. Measured at `STANDARD`, the belief costs nothing: one leaf under a
uniform, a Dirichlet-skewed and a point-mass belief takes 1.09, 1.09 and 1.10 ms, because the cost
is the tail walk and the tail walk never reads the belief. With §4.3b's split the exact
per-iteration reach is affordable, so there is no cost left for an approximation to buy off. The
`Belief` interface stays, for a different job than the one it was built for: `digest` is what keys
a stored boundary to what it was computed from, and it is what keeps `flat_weights` visibly a
placeholder instead of silently baked in.

**What this does not settle.** The *root* prior -- which four cards the opponent kept -- is not a
CFR reach. It is the discard model's output, and it sits in the outer fixed point: discard depends
on pegging value, pegging prior depends on discard. A blend there would be damping on a fixed-point
iteration rather than an approximation of something unaffordable, which is a different object than
this section is about. It waits for M11, and for evidence that the undamped iteration oscillates.

**A distribution travels in the artifact digest rather than beside it**, so that a re-solved model
refuses stale tables instead of serving them. version_5's `ladder.field.sweep_throws` already does
this, keyed to the belief itself rather than to the name of the model it came from, and it is the
pattern to generalize.

**version_5 had the hooks and left them at their defaults.** `Tabular.train` took `keeps` and
`blend`; `Exact.sweep` and `at_node` took a per-cell weight; the enumeration sweep passed none of
them, so every cell was weighted 1.0 and §2.3's -5.4 followed. The failure was not a missing
abstraction, and version_6 should not congratulate itself for building one.

### 4.2a A decision is a function of the position and the belief, and of nothing else

`model/belief.py` carries the distribution as a value with a name, and `decision.position_of` carries
what the rules read. A policy caches on the pair. The old key was one flat tuple of eight fields and
it conflated them:

```python
(seat, held CARDS, laid, total, opponent_cards, floors, starter CARD, gone CARDS)
```

Five of those the rules read. **The starter, the gone cards and the floors do not.** In
`jit/play.py` the floors are written by `decline` and read only by `floor_of` and `consistent`,
which is inference and not a rule; the starter and the gone cards never reach a kernel at all. What
they do is narrow what the opponent can hold, so they belong to the belief, and the belief's `name`
is where they now travel. They are reclassified, not discarded.

**It was keying on identity, not on information.** Measured across a pair of ply-4 leaves, the old
key shared *nothing at all* between two deals -- 5,424 and 5,305 information sets, zero in common --
because `gone` and the starter differ per deal and every entry therefore did too. A cache that never
hits is a memory leak with a lookup in front of it.

**The key reads ranks, and the cache stores a rank.** The play reads no suit, so keying on suits
splits one answer twenty-four ways. The consequence is that a cached entry cannot name a card: it
would name one from whichever holding was asked first, and the seat reading it may hold the same
rank in another suit. So the decision is stored as a rank and `rules/cards.of_rank` turns it back
into a card the reader holds. An earlier attempt at the rank key returned the stored card and was
caught by `lay` refusing it.

**What it is worth depends entirely on the belief supplied**, which is the point rather than a
caveat. `belief.deck` names the pool it drew from, which differs per deal, so it shares nothing --
correctly, because the distributions genuinely differ. `belief.over_classes` names the node and the
floor, so every deal reaching that public state shares one decision. Over a sampling phase, with one
policy kept across every hand:

| `STANDARD` | marginal ms/hand | ply-6 decisions at 2,400 hands | hits |
| --- | --- | --- | --- |
| `deck`, per deal | 29.9 | 606,951, growing linearly | 31%, flat |
| `over_classes`, shared | **16.3** | 169,823, growing sublinearly | 78%, climbing |

So **1.8x**, and the more important half is the second column: the per-deal cache never converges,
so a ten-million-hand run would hold billions of entries and in practice would have to be cleared,
making it worth nothing. 1M hands falls from 0.35 to 0.19 core-days and 10M from 3.46 to 1.88.

**What the belief is worth, as a decision rather than as plumbing.** Everything above checks that
a belief is carried, folded and keyed correctly, and none of it would fail if the weights were
carried faithfully and then ignored. So the layer is also held to a case where the decision moves:

Pone `5C 6C` leading a fresh series. Under a deck-wide prior the **six** leads, worth -1.91 against
-2.66 for the five, which is the familiar reason not to lead a five -- it is answered with a ten for
fifteen. Give the opponent a belief holding no five and nothing worth ten and that answer is gone:
the five gains **1.24** and becomes the lead, at -1.42 against -1.44. The margin on the flip is
about 0.03 and the gain is about 1.24, so the two are asserted apart.

The same flip is required of `jit/sweep.py`, because the head reads the kernel and not the model. A
leaf's row is one lay's values for every opponent class -- the mover picks once, on the belief
average, not per cell -- so the test is *which* lay's row it is, and it changes with the belief.

Alongside it a **point mass** case, where all the weight sits on one holding and the averaging
disappears: the answer must then be the answer against that holding, computed directly. The holding
is two ten-value cards, which is a hand that turns up. Leading the five into it costs exactly two
more than leading the six -- 5, ten for fifteen, 6, ten for thirty-one against 6, ten, 5, ten for
thirty-one -- which is worked out in the test rather than recorded from a run.

**One nuance, which cost a wrong number before it was found.** There are two kinds of floor. One is
*inherited* from before the leaf -- constant across every cell there, and genuinely a belief fact.
The other is *grown* inside the tail when a go happens at ply five or six, and that one is part of
the tail's own public history. On a leaf at count zero only 112 of 19,699 states carry a grown floor;
on a leaf at count twenty-two it is 13,202 of 23,377. A first measurement of the sharing used two
leaves that both had count zero and so reported a figure that the busy case does not reach.

### 4.2b The belief is the running mean of the reaches, refreshed every iteration

A ply-5 leaf's mover picks its lay by an argmax over the belief, so refreshing the boundary makes
that argmax track the opponent's strategy. How closely it should track is a free choice, and it is
the last undecided thing in the belief layer.

**Everything in this section is measured at `CRAMPED` and `MINI`, never at `STANDARD`.** A full-size
run of one schedule is some hours (below), and seven of them to a horizon where the differences
separate is not affordable yet. Every table says which size it is. What is established is the
*ordering* of the schedules at two reduced sizes; the absolute numbers are not standard-size
numbers and the ordering has not been confirmed at standard size.

**Frozen is not an option** (`CRAMPED`). Solving once against the opening belief and never
refreshing gives 0.299 and does not improve with iterations at all. It is the cheapest schedule
and the only one disqualified outright.

**Nor is a damping rate** (`CRAMPED`, self-consistent `epsilon`, single readings at each mark):

| schedule | 100 | 500 | 2,000 | 8,000 |
| --- | --- | --- | --- | --- |
| **average reach (1/t)** | 0.120 | **0.0485** | **0.0351** | **0.0295** |
| current reach, the whole way each iteration | 0.118 | 0.0543 | 0.0403 | 0.0325 |
| geometric, alpha = 1e-2 | 0.168 | 0.0708 | 0.0484 | 0.0319 |
| geometric, alpha = 1e-3 | 0.277 | 0.1627 | 0.0878 | 0.0565 |
| geometric, alpha = 1e-4 | 0.310 | 0.2591 | 0.2018 | 0.1267 |

The parameter-free time average wins at every horizon, and the rates degrade monotonically as they
fall. A rate of 1e-4 has a time constant of 10,000 iterations, so over a run of 8,000 the belief
has moved barely half way and is still mostly reporting the prior -- which is why it lands next to
frozen. The parameter buys nothing and costs a number to reason about.

**Nor a prior seed, which is the same mistake wearing better clothes** (`CRAMPED`). Seeding the
average with `k` pseudo-observations of a random agent hurts monotonically in `k` at every
horizon: 0.0295 at `k = 0` against 0.0348, 0.0385, 0.0482 and 0.0620 at 5, 20, 100 and 500. The
time average **already contains the prior** -- iteration one *is* a random agent, since regret
matching at zero regret spreads uniformly -- so a seed over-weights something already represented.

That a seed worth 0.06% of the final weight still costs 18% is the sharp part: the damage is to
the *early* belief, where `k = 5` is 4.8% of the weight, and CFR's average strategy carries every
iteration forever. Bounding the seed to hold a constant 1% share instead of decaying (`k <= m/100`)
was the natural repair and does not work either, at 0.0372.

**A distorted early belief is permanent; a merely stale one is not.** Refreshing every tenth
iteration is 26% worse than every iteration at 100 iterations and has caught most of that back by
8,000. It is the seed, which pulls toward a different answer rather than lagging the right one,
that never recovers. The two failure modes look alike early and are not alike.

**So: the plain time average, refreshed every iteration.** Two cheaper variants were measured
against it on late-window means (§4.1b) at both reduced sizes, and only one survives:

| | `MINI` | `CRAMPED` | verdict |
| --- | --- | --- | --- |
| running mean of reaches, vs. the average strategy's | +3.4% | -2.1% | **none, and 16-22% cheaper** |
| refreshing every 10 iterations rather than every one | +7.0% | +20.9% | a real loss |

The first is adopted: accumulating `avg += (reach - avg) / t` costs nothing, where re-deriving the
average strategy's reach costs a whole extra pass. The two differ in opposite directions at the two
sizes and by less than the cycle's own swing, which is what "no difference" looks like here.

The second is **declined, reversing an earlier reading of it.** A single sample made refreshing
every tenth iteration look free, at 0.02951 against 0.02953; on a window mean it is 7% worse at
`MINI` and 21% worse at `CRAMPED`, with the `CRAMPED` windows not overlapping at all. It would have
bought 3x on the dominant per-iteration cost, and by §1's standard that is an approximation of the
simplest solver bought with accuracy, so it is not taken.

**Nothing here is tuned.** The schedule has no rate, no seed and no interval -- it is the time
average of what the solve already computes. That is the outcome to prefer independently of the
measurements, and the measurements agree rather than merely permitting it.

**Built.** `Compiled` takes a `boundary.Tabulated` and `_observe` folds each pass's reach into
`belief` as `avg += (reach - avg) / t`, resolving the boundary against it before the next pass.
Without one the leaf values are whatever was placed and stay there, which is the frozen row above
-- so the default is the disqualified schedule, and a solve that means anything passes a boundary.
That is deliberate: `tests/model/test_compiled.py` holds the compiled passes to the numpy ones
array for array, and it can only do that against a boundary that does not move.

**Where the fold happens is part of the schedule, not an implementation detail.** `_observe` runs
immediately after `forward`, where `reach` is certainly this pass's, rather than at the top of the
next pass. Reading it later samples whatever ran in between -- `exploitability` overwrites
`reach` -- and §4.2c is why that does not come out in the wash. The same care makes the divisor
the count of passes *taken*: dividing by a loop index instead still looks like a time average and
still converges, so `tests/model/test_tabulated.py` pins the wired schedule against the spelled-out
one exactly rather than approximately.

**What it costs at `STANDARD`**, per iteration, from §4.3b's measured parts:

| | |
| --- | --- |
| `iterate` | 0.85 s |
| `resolve` | 2.28 s |
| accumulating the running mean | ~0.1 s |
| **total** | **~3.2 s**, so 8,000 iterations is about 7.2 hours |

**What this does not settle.** Two reduced sizes, one horizon, and the achievable `epsilon` is not
established even there -- 0.0295 at 8,000 iterations at `CRAMPED` was still falling, but at
`T^-0.125` against the `T^-0.86` the same solver manages on a fixed game. Almost nothing left at
that point is CFR regret. §4.2c is about what the rest is.

### 4.2c The belief and the strategy cycle rather than converging

Solving to convergence against a fixed boundary and then re-resolving -- the outer-loop form of
§5.8's fixed point -- makes the problem visible. Fourteen rounds of 1,500 iterations, at `CRAMPED`:

| | round 2 | round 5 | round 8 | round 11 | round 14 |
| --- | --- | --- | --- | --- | --- |
| root value | -1.94128 | -1.91125 | -1.90550 | -1.89470 | -1.89788 |
| `epsilon` within the round | 0.00674 | 0.00650 | 0.00656 | 0.00633 | 0.00654 |
| mean move in the average strategy | 0.0201 | 0.0223 | 0.0229 | 0.0236 | 0.0237 |
| share of entries that moved | 9.9% | 10.0% | 9.9% | 10.1% | 10.0% |

Each round is an honest CFR solve and `epsilon` says so, holding near 0.0065 throughout. **But the
strategy does not settle.** It moves by the same amount, across the same tenth of its entries,
every round, with no decay over fourteen rounds. The root value's swing narrows while the strategy
underneath it does not -- so reading convergence off the value, which an earlier draft of this
section did, reports the opposite of what is happening.

That is the floor under §4.2b's `epsilon`: at `CRAMPED` roughly 0.03 is the radius of the cycle
rather than a rate, which is why iterations buy so little there. Fourteen rounds of undecaying
movement is strong evidence of a limit cycle rather than proof -- very slow convergence would look
the same over that span -- and distinguishing them is open. **`STANDARD` does not cycle** -- epsilon
there halves between 240 steps and 2,000 rather than holding, so the cycle belongs to the reduced
sizes and not to the loop (§4.2e).

**§4.2 said a blend would be damping on a fixed-point iteration and should wait for evidence that
the undamped one oscillates. This is that evidence**, for the pegging belief rather than the
discard one -- though §4.2b then measured damping and found it loses anyway, so the evidence
arrived and the remedy it was supposed to justify still does not work. This is the first place in
version_6 where the honest answer is that the structure is not understood, and it is recorded that
way rather than closed.

### 4.2e `STANDARD` does not cycle, and almost all of what is left is one seat (M15 prep)

§4.2c left two things open: whether the cycle it found at `CRAMPED` exists at `STANDARD`, and what
the alternation's rounds are buying. Both are now measured at full size, on the stored tables of
three artifacts spread across one run -- `standard-r01`, `standard-r08` and `standard-r16` -- read
in §4.1b's self-consistent form, with a snapshot and bit-for-bit restore around every read.

**The reconstruction is checked rather than assumed.** Each artifact's tables are turned back into
a prior and solved, and the value that comes out has to be the one the *next* round logged, since
that is the same computation. It is, to five decimals: `r01` gives -1.41037 against round two's
-1.4104, and `r08` gives -1.43213 against round nine's -1.4321. Epsilon read off a prior that did
not reproduce its own successor would be measuring a profile the run never had.

| steps | `epsilon` pone | `epsilon` dealer | total | pone/dealer | range over the three |
| --- | --- | --- | --- | --- | --- |
| 240 | 0.03753 | 0.01793 | **0.05545** | 2.09 | 0.00071 |
| 720 | 0.02672 | 0.00767 | **0.03440** | 3.48 | 0.00049 |
| 2,000 | 0.02283 | 0.00431 | **0.02715** | 5.29 | 0.00041 |

Each cell is the mean over the three artifacts; the last column is their full range, which is
nowhere more than 1.5% of the number beside it. 240 is the step count the alternation runs.

**It falls, so `STANDARD` is not cycling.** `CRAMPED`'s 0.0065 held flat across fourteen rounds
and the 0.03 under §4.2b was a radius; this halves. So M15's tolerance is a budget and not a wall,
which is the result the milestone needed and the one that was not safe to assume. **But the rate
is the moving-boundary rate, not a fixed game's**: T^-0.44 from 240 to 720 and T^-0.23 from 720 to
2,000, against T^-0.86 on a frozen boundary. The exponent is itself still shrinking, so the
extrapolations below are a floor on cost rather than a forecast.

**The alternation does not touch it.** Sixteen rounds move the value by 0.022 and leave epsilon
within 1.5% of where round one had it, at every step count. Fictitious play and best-response
accuracy are separate axes, and the alternation is only one of them -- which is not a defect, it
is what fictitious play is for, but it means **no number of rounds will close this gap and only
steps will.**

**That bound is why the alternation stopped paying when it did.** Two profiles whose exploitability
is `e` cannot be further apart head-to-head than `e/2`, so at 240 steps no `STANDARD` model can beat
another by more than 0.0277 points a hand, about **2.8 Elo** at §4.3f's exchange rate. §4.3k found
round sixteen scoring 0.5000 +/- 0.0006 against round eight, which is 0.0 +/- 0.42 Elo -- inside a
ceiling that was already small. **"The model ships at eight rounds" now has a reason and not only a
measurement**, and the reason generalises: the whole alternation axis is capped at under 3 Elo while
the step axis below is worth more than that. Transporting a flat-game gap through a points-a-hand
exchange rate is loose, and the ceiling is loose anyway, so this orders the two axes rather than
pricing either.

**Almost all of the residual is pone, and increasingly so.** The seats start 2.1x apart and end
5.3x apart; the dealer converges at T^-0.67 and pone at T^-0.23, so the total's slow rate is
entirely pone's. At 2,000 steps the dealer is at 0.0043 and **84% of what is left belongs to one
seat.** The reading is that the dealer's residual decision is largely about its own crib, which
the belief pins quickly, while pone acts first into a response that is still moving -- pone's
regret keeps being re-litigated and the dealer's does not. §4.1b saw the seats within 4% of each
other at `CRAMPED`, so this is a property of the full game and not of CFR, and it says where a
targeted step budget would go.

**The value is not the convergence diagnostic.** Over the span where epsilon halves, `r08`'s value
moves from -1.43213 to -1.43276 -- six ten-thousandths. The number each round logs is settled long
before the strategy under it is, which is §4.2c's warning about reading convergence off the value,
in a second place and at full size.

**What a step costs, against what it buys** (§4.3k's constants; a round's sweep is 11.84 core-hours
and does not move):

| steps | solve | round | against 240 | `epsilon` | Elo | marginal, Elo per core-hour |
| --- | --- | --- | --- | --- | --- | --- |
| 240 | 0.25 core-h | 12.09 | -- | 0.0555 | 5.5 | -- |
| 720 | 0.74 | 12.59 | +4% | 0.0344 | 3.4 | 4.24 |
| 2,000 | 2.07 | 13.91 | **+15%** | 0.0272 | 2.7 | 0.55 |
| ~40,000 (extrapolated) | 41.2 | 53.0 | +338% | 0.0136 | 1.4 | 0.035 |

**So M15 should run `STANDARD` at 2,000 steps and not 240.** It costs 15% of a round to take the
model's whole exploitable surface from 5.5 Elo to 2.7, which is a fifth of what the ladder had to
spend 2.5 hours to resolve at a thinner edge. Past that the trade collapses by a further factor of
sixteen, and halving again from 2,000 needs twenty times the steps for 1.4 Elo -- so **the knee is
between 720 and 2,000 and the budget stops there**, not because 0.027 is good but because the next
tenth of it costs more than the band does.

The three logs and the script that produced them are kept at
`version_6/runs/epsilon-standard-steps.log` and `.../epsilon-standard-steps.py`, because the run
is 5.6 hours on ten cores and the next person to want these numbers should not have to pay for
them again.

**One thing M15 should test early and cheaply.** §4.3k reports a floor of about 0.010 under
`moved`, the distance between consecutive unblended best responses, and reads it as the
alternation's own noise. It may instead be solve precision: at 240 steps each round's best
response is 0.055 from best-response-proof, and two such solves differ by that much before the
sampling does anything. Two rounds at 2,000 steps answer it for about 3.6 core-hours over the
base. If `moved` drops, the floor was never the alternation's and §4.3k's stopping rule is reading
the wrong quantity.

**Tested, and it does not drop: the floor is the alternation's** (M15, 2026-12-17). Continued
from `standard-r08` for two rounds at 2,000 steps on the same 200,000 deals, as
`runs/standard-s2000-r09.npz` and `-r10.npz`, logged in `runs/moved-floor-s2000.log`:

| round | value | moved | settled |
| --- | --- | --- | --- |
| 9 | -1.4328 | -- | 0.0018 |
| 10 | -1.4324 | **0.0088** | 0.0014 |

Round 9 has no `moved` because a resumed run has no unblended predecessor (§4.3k). Round 10's
0.0088 sits inside the 0.0078 to 0.0105 the 240-step run read over rounds nine to sixteen, with an
eight-fold better solve underneath it, so **§4.3k's reading stands** -- about a percent of the mass
crossing between near-tied splits, which no solve precision removes. It is one reading and the
240-step `moved` wanders by a quarter round to round, so it rules out solve precision as the floor
and not a small share of it.

**It cost two full rounds and not 3.6 core-hours over the base.** A 2,000-step `STANDARD` solve
is single-process and took about 2.1 hours of wall here, and the rounds came to **7.54 hours of
awake wall on six sweep workers**. The machine slept through most of the 46 hours the run spanned,
which `perf_counter` does not count and the memory log does. The estimate above priced the extra
steps and forgot that the round they are added to is itself a measurement nobody needed to buy.

**And it measured what the run holds, which nothing here had recorded.** The solve peaks at
**8.27 GiB in one process**; the six sweep workers are **0.14 to 0.15 GiB apiece**, so the sweep
is cheap and the solve is the whole of the memory. The first attempt ran from an IDE terminal on a
machine with six to eight GiB to spare and died with the IDE, leaving no traceback; the second ran
under `runs/guarded.py`, detached and niced, which samples the process tree every 30 s and kills
it under a floor of available memory, and it finished with 5.95 GiB to spare at its lowest
(`runs/moved-floor-s2000.mem.log`).

### 4.2d The discard needs the pair, not the average, so the pair is computed

A CFR pass contracts the opponent's axis against its reach and reports a value already averaged
over one belief -- the global prior of §4.2b. The discard stage needs a different average: the
opponent's holdings weighted by what the **hero** holds, since six cards the hero can see are six
the opponent cannot have. One average cannot be recovered from the other, so the discard needs

    V[pone class][dealer class] = E[play | pone holds p, dealer holds d, both play sigma]

which is a conditional expectation on the pair with no prior in it anywhere. The hero-conditioned
belief is then applied where it belongs, at the discard, rather than baked into the pegging solve.

**Carrying the pair makes the recursion simpler, not harder.** In the vector form the actor's
probabilities arrive inside the opponent's reach, so the opponent's value is a plain sum over
edges and only the actor weights by `sigma`. Keeping both axes leaves nowhere to hide them, so one
weighted sum serves both -- with a go edge contributing unweighted, because a go is not an action
and nothing chose it. At the root a node's own classes **are** the root classes, which is what
makes a single backward pass enough.

**Measured at `STANDARD`:**

| | |
| --- | --- |
| one warm pass | **1.6 s** |
| cells it writes, every node | 730,222,432 (2.72 GiB float32) |
| of which leaves | 322,110,613 |
| of which interior | 408,111,819 |
| `V` itself | 1,820 x 1,820, **12.6 MiB** |
| peak resident | 6.11 GiB, unchanged from the solve alone |

**The obvious implementation is 975x worse.** Reading `V[.][d]` off the pone's counterfactual value
with a point-mass dealer prior takes one frozen pass per dealer class: 1,820 of them, about 26
minutes. Measured at `CRAMPED`, a point-mass pass leaves 0.4% of the dealer's axis live and still
costs 1.15x a uniform one, because a pass is dominated by the node loop and not by the arithmetic.
That is §4.1c and §4.3b's finding in a third place, and it is now the default suspicion: if a count
of passes appears in a cost, the loop is being paid for work that fits in one.

**The interior outweighs the leaves**, 408M against 322M, so this cannot be made cheap by treating
leaves specially. §4.4a measured 730,222,432 for a different purpose and this is its first
consumer -- the memory was costed before anything needed it.

**Checked two independent ways.** Cell for cell against point-mass solves at `MINI` and `CRAMPED`,
exact to 7e-15 -- running the solve with `e_p` and `e_d` as priors *is* conditioning on the pair,
so that is the definition checked against itself. And contracting `V` against a reach reproduces
`backward`'s vector at `STANDARD`, to 1.66e-08 on values up to 2.23. The first pins the cells and
the second pins the frame: a matrix right in one frame and read in the other passes only the first.

**`float32` carries about six digits across `V`'s range**, which spans [-33, +24]. That is ample
for a discard where candidates differ by tenths of a point, and it is the source of the 1.66e-08
above rather than any disagreement. `float64` is available at 25 MiB if M11 wants it.

**What stays approximate, and it is a choice rather than an oversight.** `sigma` was solved against
§4.2b's global prior, so the frozen model is optimal against *that* belief and then evaluated
against a hero-conditioned one. A real opponent whose belief was conditioned on their own cards
would peg differently. That is exactly the "opponent's strategy is frozen and independent of what
the player does" assumption the discard loop is built on, and §5.8's alternation is what is meant
to repair it.

**Whether that alternation converges is the open question, and the precedent is mixed.** version_5
§5.9 records that simultaneous best response does *not* converge -- version_4 measured it
flattening and then rising -- and that averaging each round into a running belief at `1 / (t + 2)`
is what fixed it. That is classical fictitious play, and it is the same running mean §4.2b arrived
at independently for the pegging belief, by measuring it against three damping rates, five seed
counts and a geometric bound. Two different loops, two projects, one schedule.

What version_5 got for it was convergence in the *keeps* and not in `epsilon`: over ten rounds at
`MINI` the churn fell 34.5% to 5.7% while `epsilon` rose from 0.058 to 0.098 and stayed, against a
stated target of 1e-3. That is the shape of §4.2c's floor, from a different loop. version_5 also
names the trap that makes it easy to misread: **a stopping rule is not a convergence proof**, and
under a 1/t average the step shrinks by construction, so falling churn proves nothing. §4.2c's
diagnostic avoids it by running undamped and watching the movement stay flat; the discard loop
should be judged the same way, on `epsilon` rather than on churn.

### 4.3 One objective, no affine-only components

No component may work only under an affine objective. version_5's `model/bulk.py` is the example:
it refuses a non-affine `U` outright, because it collapses the crib to a mean that only an affine
leaf licenses. Having it made the EV solver faster to prototype, and it is not worth the second
code path.

### 4.3a The running score is in the node, and the objective is applied at the leaf

`model/solver.py` as first written carried a scalar point differential, which collapses to a mean
and is §4.3's named failure wearing different clothes. What follows is the shape that fixes it.

**A node carries `(pone, dealer)` points already paid, in its key.** `W(scored so far + what
follows)` does not separate, so a node pooling two paths that had scored differently could not be
handed a utility at all. Carrying the pair makes each node one running score by construction.

**It is static, not threaded through each iteration.** The points paid are a function of the public
record alone -- `window.pays` reads `jit/play.award_for`, and a reset pays the go to whoever laid
last -- so they are settled once when the window is built and cost nothing per pass.

**Measured before it was assumed, which is the point.** At the standard size *no* node is reached
two ways having scored differently, at four plies or five, so the key gains a field and the window
gains no nodes: 42,545 and 752,070 stand. At `CRAMPED` 101 leaves split, because its low limit
resets the count often enough that two pre-reset lines converge. Relying on the standard size's
behaviour would have been relying on an accident of the limit, and the reduced size built to make
gos dense is exactly the one that breaks it.

**§4.3i makes it the award *order* rather than the pair**, for the reason a leaf's tail needed the
same: a hand ends where a seat reaches the target and a sum cannot say who got there first. The
pair survives as that order summed, which is what every board far from the target reads. The
sharper key costs 20 more nodes at `CRAMPED` and none at `STANDARD`.

**The objective is applied at the leaf, not on the way back.** It cannot be deferred: a ply-5
leaf's mover chooses its lay, and that argmax has to be on utility. A kernel maximising points
optimises the wrong thing the moment `W` is not affine, and no amount of converting afterwards
repairs it. So `W` reaches inside `sweep.five_matrix` as a small table over the tail's point pair,
precomputed per leaf from the board and the node's own `paid`.

Once the leaf returns utilities the passes need no change at all -- propagation is linear, and
linear propagation of utilities is correct for any `W`. The affine case recovers the EV solve,
which is M12's acceptance.

**Built.** `jit/tail.exact_pair` walks the tail carrying each seat's points separately and settles
a choice by `utility[pone, dealer]`, with `base0`/`base1` for what was paid before it started --
because a utility does not add the way points do, so a caller cannot score a prefix and sum it.
`sweep.five_matrix` takes the table and the node's own `paid`, and answers in utility.

**The same rule applies inside the walk, and at first it did not.** `exact_pair` compared siblings
at every depth on `W(base + what the subtree below pays)`, leaving out the lays between the root
and that node -- the identical prefix mistake one level down. An affine table cannot show it: a
prefix shifts every sibling by the same amount, so it cancels in the comparison and the walk
reaches the right answer for the wrong reason. A race table does not cancel. Comparing on the
subtree alone picks a **different line**:

| size, cards a side | board | lines that change |
| --- | --- | --- |
| `MINI`, 3 | (16, 6) | 53 / 400 |
| `MINI`, 3 | (14, 7) | 39 / 400 |
| `CRAMPED`, 3 | (18, 9) | 35 / 400 |
| `NARROW`, 3 | (19, 9) | 10 / 400 |
| `NARROW`, 4 | (19, 9) | 63 / 400 |

So `exact_pair` carries the running board down the stack and compares on what the whole line pays.
The running total is the entire prefix a comparison needs, because the order the points arrived in
is already spent by the time the walk starts. Every affine answer is bit-identical, which is how
the fix was separated from a model change: the suite that existed before it passed unaltered.

**Where it reaches the live kernels.** `_rows30`'s mover holds three against none and chooses
twice, so it has an interior node and its values move under a curved `W`. `_rows21` and
`tabulate_12` hand `exact_pair` a line that is forced below a single choice, where the root
comparison is the only one and the running board is the base -- so they were right already, which
is why no test caught it.

Checked four ways. The pair walk **reproduces `exact_value` exactly** under an affine table, over
300 random positions and again with a base offset applied. The ply-5 kernels still agree with
`model/ply5.py` cell for cell, now offset by the prefix -- which is asserted as the semantics
rather than inferred, since a caller that dropped the prefix would shift every value by a constant
per node and no single-leaf comparison would notice. A saturating table, the shape a win
probability takes near the target, produces a different matrix and stays inside its own bounds.
And the walk is held against an **independent minimax oracle** -- a recursion over the same rules,
comparing on the board each line reaches -- under both an affine and a race table, with the wrong
comparison asserted to pick another line somewhere so the oracle cannot agree vacuously.

At `CRAMPED` the solve now returns **-1.90**: the whole hand's pegging differential rather than the
tail's, with the two seats agreeing to 1e-16.

**What this does not yet close.** A hand's total is pegging *plus the show*, and the show is not in
the pegging tail: it depends on suits and the starter, which a `PEGGING` class does not carry. So
`W`'s argument is `paid + tail + show`, and where the show joins is M11's question rather than
something the pegging tree settles. §4.3d answers it. Flush approximations wait for M14 with it:
judging them against today's uninformed play distribution would measure the distribution rather
than the approximation.

### 4.3b `paid` belongs in the dedupe key, and the tensor is tabulated once

Two questions the five-ply window left open: whether a leaf's tabulated values can be shared across
nodes that reach it having scored differently, and whether the belief can be exact on every CFR
iteration. They have one answer.

**`paid` is an additive constant only under an affine objective.** Each leaf against the same leaf
with `paid` forced to zero: under the affine table the difference is constant across every cell,
spread exactly 0. Under a race-to-121 table -- `W` built from how many points each seat still needs,
which is not a function of the differential -- the spread reaches 0.155, and it moves the **play**:
the mover's chosen lay changes in 208 of 400 decision leaves. A tabulation shared across differing
`paid` would therefore be wrong for precisely the objective §4.3 exists to protect.

**And the key costs almost nothing.** Grouping the 672,421 leaves by the tail problem they pose:

| `STANDARD`, key | units |
| --- | --- |
| public line, count, turn, last, cards held | 216,796 |
| ...and `paid` | **218,585** |

1.0083x. Only 199 of the 216,796 problems are reached with more than one `paid` at all, because at
the standard size a series rarely closes inside five plies and the line that reaches a leaf usually
determines what was paid on it. The affine shortcut is not needed, so it is not taken.

**Refreshing the whole tail walk per iteration is not affordable.** Re-walking every leaf costs:

| mover holds | leaves | per leaf | total |
| --- | --- | --- | --- |
| 1 | 79,338 | 1.027 ms | 81 s |
| 2 | 578,251 | 1.170 ms | 677 s |
| 3 | 14,832 | 0.683 ms | 10 s |
| | **672,421** | | **12.8 min** |

792x a compiled iteration, so a thousand iterations would be nine days. The kernels hold the GIL, so
the fourteen cores do not help without `nogil`.

**So the tabulate/resolve split is adopted rather than deferred, and is built.** The tensor is
written by `sweep.tabulate_pairs` and read by `sweep.resolve_21`, with `boundary.Tabulated` owning
both and `sweep.resolve_sweep` running the whole leaf loop in one compiled call. It reads no
objective and no belief, so it is built once rather than per iteration:

| `STANDARD` | cost |
| --- | --- |
| sweep the award lines, once (§4.3i) | **2.38 min** |
| tabulate, once, over 206,085 **tensors** | **2.70 min** |
| resolve, over 672,421 **leaves** | **2.03 s** (3.02 us/leaf) |
| CFR forward and backward | **0.85 s** |

The one-time build is a fifth of the 12.8 minutes above because the tabulate is per *unit* and the
refresh is per *leaf*: dedupe is what separates them.

**How often the resolve runs is §4.2b's question, and the answer is not "every iteration."** That
was the assumption this section was written under, and it is wrong for a reason that has nothing
to do with cost.

**The resolve was measured twice and the first number was the interpreter.** Called leaf by leaf
from Python it costs 51 us, of which 3.6 us is the kernel -- the rest is `np.ix_` building index
arrays for §4.4a's compaction, 672,421 times a pass. That is §4.1c's finding again in a second
place, and the fix is the same: `resolve_sweep` walks every leaf inside one compiled call and
scatters through indices that are already arrays. 51 us to 3.02 us, **17x**.

**The second 1.11x came from re-keying what the resolve reads.** The kernel's inner access was
`utility[base0 + got0, base1 + got1]`: two loads and two adds a cell, and the adds cannot be
hoisted because they depend on the cell. Packing the pair into one `uint16` key and building
the objective as a row per base makes it one load into 128 KiB that stays in cache -- **1.64x**
on `resolve_21` itself, 2.28 s to 2.06 s over the sweep. The rows are built per base rather
than over a dense range of them, because only 122 of the bases a `STANDARD` window carries are
ever read: 15.2 MiB rather than the 300 MiB a dense cube would take.

The packing is also where a too-narrow objective is now caught. Every kernel in `jit/sweep.py`
indexes `utility[base + got]` and numba checks no bound, so a table that does not reach that
far reads past its own end and the solve is quietly wrong. `resolved_rows` knows every base and
bounds the tail, so it states the requirement once and refuses.

**What it costs in memory**, read off the built object rather than derived:

| `STANDARD`, store | holds | measured |
| --- | --- | --- |
| `store21` | the score-pair tensor, `uint16` | **0.799 GiB** |
| `base12` | one-against-two utilities, `float32` | 0.048 GiB |
| `swap21` | score pairs for a swapped stranded row | 0.045 GiB |
| `store30` | three-against-none utilities | 0.018 GiB |
| `flag12` | which cells a pass hands over | 0.012 GiB |
| `alts` | the two shared reset tensors | 0.000 GiB |
| | | **0.923 GiB** |

The tensor is 13x13x13x2 bytes, which is exactly the 169 ordered `(first, second)` pairs by the 13
cards the opponent can hold by the two bytes a packed pair takes: dense, with no waste.

**What it costs against the budget.** The ceiling is soft: about a quarter of this machine's 32 GiB
is comfortable alongside other work, and up to 16 GiB is tolerable provided nothing easy is being
left on the table. Three easy things were on it, and all three are now done:

| `STANDARD` | projected | measured |
| --- | --- | --- |
| peak resident before any of it, without a tensor | -- | 6.95 GiB |
| release the `Node` objects and the `Layout`'s maps once `Flat` exists | ~2.0 GiB | |
| hold the leaf values at float32 rather than float64 | 1.20 GiB | |
| store score pairs rather than utilities (§4.3c) | 0.85 GiB | |
| the re-keyed objective rows, 122 bases by 8.8 KiB | | +0.001 GiB |
| **peak resident with the tensor resident and a pass running** | ~4.6 GiB | **4.71 GiB** |

So the whole solve is **2.2 GiB smaller than it was before the tensor existed**, which is the part
worth stating plainly: the tabulate was paid for twice over by the three things it was weighed
against.

### 4.3c The tabulated tensor holds score pairs, not utilities

The third row above is worth more than its 0.85 GiB, for a reason that is not about memory.

**Below a two-against-one lay the tail is forced.** Three cards remain, the mover commits one, and
then each seat holds exactly one card and every remaining line is determined. Measured over 3,481
sampled positions where the mover can lay, the number branching below the lay is **zero**. That
covers every tensor there is, because the two-against-one problem is the only thing that builds
one -- reached directly, through a one-against-two leaf's stranded rows with the seats swapped, or
through the reset a go opens.

So the tensor entry is a deterministic `(pone points, dealer points)` pair, and storing the pair
rather than the utility it evaluates to has three consequences:

* **One `uint16` instead of a `float32`**, halving 1.70 GiB to the measured 0.80 GiB. The entry
  is the pair packed as `pone * 128 + dealer`, so a half is a byte -- which
  `tests/jit/test_split.py` asserts rather than assumes. The width is not the short tail it
  looks like: the widest half over every unit at every size is **89**. That is a fact about
  the enumeration and not about cribbage -- about a twentieth of the units are public lines
  the deck cannot deal, such as a series of five cards of one rank, and eight of a rank pay
  far more than three cards can. The tabulate computes them like any other unit, so the width
  has to hold them; over dealable lines alone the widest half is 65. A first attempt at 32 fit
  every sample taken and overflowed on the real window, which is what the assertion is for.
* **The tensor stops depending on the objective.** `W` is applied in the resolve, as
  `rows[slot][key]` -- still per outcome, still before the average the argmax reads, which is
  what §4.3a requires. One tabulate then serves *every* board position instead of
  one, which is the difference between three minutes once and three minutes per board in M15's
  loop. `Tabulated.restate` is that operation: it rebuilds the two objective-bound stores and
  leaves the score pairs untouched.
* **`paid` drops out of the key.** It is added at resolve time rather than baked in, so §4.3b's
  1.0083x disappears for this tensor and the units fall from 196,881 to **195,361**.

**§4.3i supersedes the pair itself**, for a reason none of the three covers: a pair cannot be
cut short at a crossing, because where it would be cut depends on the board it was built without.

**This does not reopen §4.3.** The objective still reaches inside the decision. It is read one step
later -- at the argmax rather than before it -- and the argmax is the thing that had to see it. What
moves is where the table is consulted, not whether a kernel may ignore it.

**The mover does not always know the same things, and the resolve has three argmaxes because of
it.** Where it can lay now it chooses on the belief, guessing at one opponent card. Where it is
stuck and the opponent answers, that card is on the table before the mover picks an order, so the
choice is per cell with nothing hidden. Where neither can act, the go opens a fresh series the
mover leads still guessing. A uniform argmax over the tensor would have been simpler and wrong in
the middle case, and wrong only on the 3% of rows that are ever stranded.

**Two shapes keep utilities.** With the mover holding one card against two, or three against none,
the tail below the first lay genuinely branches -- in 1,453 and 1,454 of 1,500 sampled positions --
so a choice is settled down there and the objective has to be present when it is. Those are
`base12` and `store30`, 0.066 GiB between them, and they are what `restate` rebuilds.

A one-against-two leaf is **not** wholly decision-free, which is the trap: 3% of its cells are the
pass, where the mover cannot lay and the opponent chooses two-against-one-hidden. Treating the
shape as belief-free would have frozen those cells at whatever belief built them, and nothing that
compares a single leaf against the fused kernel would have noticed.

### 4.3d The objective comes before the EV model, and the show joins at the discard

**M12 and M14 are swapped**: the kernels support a non-affine `W` before an EV model is trained
and measured, rather than after. §4.3's rule is that no component may work only under an affine
objective, and a milestone that ships a measured EV model first is a milestone that gets to
discover which components quietly do. version_5 is the record of how that goes -- `bulk.py` took
the affine shortcut because it made the EV solver faster to prototype, and the second code path
outlived the reason for it. Building the general case first makes the EV solve a special case of
one path instead of the path that exists.

**What the swap exposes immediately.** Under an affine objective the opponent's show is a constant
across the hero's fifteen splits -- all six of the hero's cards are unavailable as the starter
whichever two go to the crib -- so it cannot change which split wins and `model/discard.py` omits
it. Under a curved `W` nothing separates, and a constant that shifts both totals changes which
side crossed the target first (§5.3's order). So the omission stops being free the moment M12
lands, and the opponent's show has to be computed.

**It is computed from the policy, not from a wider axis.** The opponent's show reads suits -- a
flush and his nobs -- which a `PEGGING` class cannot express. version_5 §10.1 names this as its
deferred entry and `model/prospect.py` prices the fix at widening the head's axis to §6.3's show
class, measured there at 3.96x and declined. The same widening here:

| `STANDARD` | |
| --- | --- |
| `PEGGING` to `NOBS`, per axis | 1.91x |
| on every cell of the window | **3.67x** -- 730,222,432 to 2.68 billion, about 10 GiB |
| `P(NOBS class \| PEGGING class)`, carried alongside | **27.2 KiB** |

A policy is a function of six cards, so sweeping it gives how often each rank multiset is kept
*as* a flush, as a nobs holding, or as neither. That conditional is 3,485 numbers -- one per
`NOBS` class, since every one of them projects to exactly one rank multiset, 1.91 of them per
multiset on average and never more than four. The head's axis stays at 1,820 and the suit half
rides along in twenty-seven kilobytes.

**Which is a better trade than version_5 could see**, and not because of better arithmetic. Its
3.96x was the *window's* cell space, where the cost actually falls; the root matrix alone would
have been 0.05 GiB and affordable even then. The conditional avoids the 10 GiB rather than the
0.05.

### 4.3e What a class-level opponent show costs, measured to the last term

The conditional above trades exactness for 10 GiB, so what it gives up has to be a number rather
than an argument. It is, and finding it turned up a larger error sitting beside it.

**Every approximation, turned on one at a time.** Each rung adds exactly one assumption, so the
step between rungs is that assumption's cost and nothing else. Exhaustive at `NARROW`, eight hero
hands, as a signed error in `E[opponent show]`:

| `NARROW` | signed | absolute | this rung |
| --- | --- | --- | --- |
| keep level, starter pool corrected | +0.0000 | **0.0000** | -- |
| keep level, pool uncorrected | -0.1441 | 0.1441 | +0.1441 |
| class level, conditional and throw both hero-conditioned | +0.0000 | **0.0000** | -- |
| ...throw average from the global sweep | +0.0043 | 0.0054 | +0.0054 |
| ...suit conditional from the global sweep | +0.0078 | 0.0585 | +0.0531 |
| ...and one class representative | +0.0100 | 0.0613 | +0.0028 |

**Aggregating to classes costs nothing at all.** Zero to machine precision on every hand. §6.3's
ladder is exact for what the show reads and that survives here, so there is no class-level error
to chase -- which matters because there appeared to be one for some time, and it was something
else wearing its clothes.

**The something else: the opponent's two discards are left in the starter pool.** The starter is
cut from the deck minus the hero's six *and the opponent's six*, but a class knows only the four
kept, so the two thrown stay in as candidate cuts. They are not two arbitrary cards -- a policy
throws what does not help the keep, so they are exactly the starters that would have scored
least, and leaving them in drags every estimate **down**. Measured at -0.1441 at `NARROW` and
-0.0756 at `STANDARD`, negative on every hand of both.

**The repair is an identity rather than a heuristic**, which the first rung shows: take the two
cards back out at what they would have scored,

    (mean * n - 2 * thrown[class]) / (n - 2)

and the keep-level error is zero. `thrown[class]` is what a keep scores against its own discards,
and the policy sweep that already builds the suit conditional measures it for free. At `STANDARD`
it takes the error from 0.0756 to **0.0042**, an 18x reduction and below the sampling floor.

**What is then left is the suit conditioning, and it depends on the suits.**

| | flush share of keeps | conditioning error |
| --- | --- | --- |
| `NARROW`, two suits | 0.49 | 0.0531 |
| `STANDARD`, four suits | **0.0729** | **0.0079** |

Seven times rarer at four suits, and the term collapses with it. 0.0079 is three times the
sampling floor, about 0.09% of `E[show]`, and it is a term that does not move across the hero's
fifteen splits under an affine objective at all.

**Two corrections were tried on it and are not taken.** Bucketing the conditional by the hero's
suit profile recovers 28% of the gap at `NARROW`; a likelihood ratio on flush *availability* --
how many of the four ranks' cells in a suit the hero has removed, applied on top of the policy's
base rate rather than instead of it -- recovers 53%. At `STANDARD` the second measures 0.0081
against the uncorrected 0.0079: **no better**, because there is nothing left to fix once flushes
are rare. Neither is built, since both would be carried for a size the project does not ship.

**The error has a budget now, not just a figure.** Everything above is a measurement written in
a document; what the suite held was an *ordering* -- the repair lifts the estimate, the factorised
belief beats the lift -- which fails on a sign flip and passes on an error that has doubled.
`oracle/score.Budget` and `tests/model/test_budget.py` measure it instead, at `STANDARD`, as a
**reach-weighted RMS**: hero hands drawn from the deck's own deal distribution, so a plain mean
over the sample weights each state by how often the game reaches it, and squaring refuses to let
errors cancel between states the model treats separately. The sampled reference's own noise is
subtracted, because at `STANDARD` its standard error is larger than the term being measured and a
raw figure would mostly report how many draws were taken.

**It says the two terms fail differently**, which no single number would have shown. Measured over
80 hands at 2,500 opponent draws each, against the size of the policy sweep behind the tables:

| policy sweep | 20k | 50k | 100k | 200k | 400k | 800k |
| --- | --- | --- | --- | --- | --- | --- |
| opponent show | 0.114 | 0.043 | 0.022 | **0.000** | 0.018 | 0.024 |
| crib | 0.015 | 0.005 | 0.016 | 0.034 | **0.000** | 0.027 |

The **show's error is estimation, not approximation**: it falls like a sampled quantity and is
gone by 200k, below what 200,000 samples of the truth can resolve. The suit conditional and the
class representative cost what §4.3e says they do -- about 0.012 together at `STANDARD` -- and the
rest of what a small sweep shows is the sweep. The **crib's does not move at all**: every column
sits inside every other's interval, around 0.02, which is §4.3f's first-order reweight measured at
0.0229 by a different method entirely. A reweight is an approximation and does not improve with
more samples of the thing it approximates.

So more sweep buys the show and buys the crib nothing, which is a scheduling fact rather than an
aesthetic one, and it was not visible while both terms were pinned by orderings.

**Re-measured against the converged policy (M14, discharging §7).** Every figure above was taken
against §4.2's placeholder, and §7 held that each of the three terms would move when a real policy
replaced it. `tools/budget.py` runs the same measurement on four arms, 50 hero hands at 1,500
opponent draws each, with the reference's own noise subtracted as before:

| arm | show | its uncorrected cost | crib | its uncorrected cost |
| --- | --- | --- | --- | --- |
| placeholder, 20k sweep | **0.1139** [0.0931, 0.1314] | 0.1914 | 0.0249 | 0.2239 |
| placeholder, 200k sweep | 0.0184 [0, 0.0472] | 0.0647 | 0.0000 | 0.2239 |
| converged, hero is dealer | 0.0239 [0, 0.0500] | 0.0674 | 0.0000 | **0.5733** |
| converged, hero is pone | 0.0000 [0, 0.0410] | 0.0740 | 0.0000 | **0.7133** |

**The published figure reproduces**: 0.1139 against the 0.114 the table above records at a 20,000
sweep. That is what licenses reading the other three rows.

**The policy is not what moved these figures -- the sweep is.** The show falls from 0.1139 to
0.0184 between the first two rows, which is the sweep-size effect the table above already
measured, and the converged arms are indistinguishable from the placeholder at matched sweep.
**Four arms rather than two, because two would have reported the sweep as the policy**: the
published figure used a 20,000-deal sweep and a converged model's tables come from the 200,000 its
alternation swept, so the obvious comparison confounds them exactly.

**What did move is what §4.3f's correction is worth, and it nearly tripled.** The uncorrected crib
costs 0.2239 under the placeholder and 0.5733 and 0.7133 under the converged model. The correction
still drives the error below resolution in every arm, so it is doing its job -- but the placeholder
understated the stakes by a factor of three, because a placeholder throws nearly uniformly and the
uniform approximation is only mildly wrong against one. §4.3p measures the same thing from the
outside and puts the opponent's throw at about one point of crib value.

**A zero here is below resolution and not a zero.** At 50 hands and 1,500 draws the intervals run
to 0.03 and 0.05 while §4.3e's own terms are about 0.012, so this bounds the converged-policy error
rather than resolving it; the published figures used 80 hands at 2,500 draws and are the tighter
measurement. What is established is that nothing grew, not that nothing changed.

A third, scaling flush classes by pure card-removal combinatorics, was **much worse** -- 0.62
against 0.105 at `NARROW`. It applies a prior-level correction to a policy-conditioned quantity,
and the policy actively selects for flushes, so it over-corrects badly. Recorded because it is the
obvious thing to try.

**The repair is now taken bin by bin rather than at the mean**, which is what makes this term a
distribution and what closes §4.3j's last gap. The identity above is a statement about counts and
nothing in it needs a mean: the pool's own tally of how often each total comes up, minus what the
sweep says the policy threw, over the starters that are left.

    (pool - thrown * tossed[class]) / (n - thrown)

`tossed` is `thrown` before it was contracted -- the same sweep, tallied per total instead of
summed -- so the mean of the repaired spread *is* the mean-level repair, term for term, and every
figure above stands unchanged. `thrown` is derived from `tossed` rather than swept beside it, so
the two cannot drift.

**A bin can come out negative and is clipped there.** `tossed` is swept globally while the pool
belongs to one hero, so the sweep can report a total this hero's pool has no starter for. Clipping
and renormalising is the only repair that leaves a distribution, and it moves the mean, so the
rung is re-measured rather than assumed unchanged. Against an exhaustive enumeration of the
opponent's actual six under the same policy:

| | total variation | `E[opponent show]`, signed | absolute | clipped mass |
| --- | --- | --- | --- | --- |
| `NARROW`, pool uncorrected | 0.0300 | -0.1155 | 0.1260 | -- |
| `NARROW`, repaired | **0.0225** | **+0.0316** | **0.0701** | 0.0019 |
| `CRAMPED`, pool uncorrected | 0.0747 | -0.2877 | 0.3253 | -- |
| `CRAMPED`, repaired | **0.0618** | +0.3768 | 0.3779 | 0.0089 |

Clipping touches 0.2% of the mass at `NARROW` and 0.9% at `CRAMPED`, and the shape improves at
both. `CRAMPED`'s mean **overshoots** -- the sign flips and the magnitude grows -- which is the
same thing this section already says about that size: it takes two starters out of eight, so the
correction is too large a share of the pool to judge the term by. `NARROW` is where the figures
above were taken and it improves on both counts.

**The repair's direction only became readable once it was per bin.** While it was taken at the
mean, a comparison against the uncorrected pool divided one whole pool by `n - thrown` and so
carried a 1.2x rescale at `CRAMPED` -- large enough to swamp the term and reverse the comparison.
A spread renormalises, so the rescale is gone; the test that pins the direction had been passing
with the inequality the wrong way round and now reads as its own docstring always claimed.

### 4.3f The crib's throw table, and the correction version_5 priced highest

The show's terms are constant across the hero's fifteen splits, so under an affine objective none
of §4.3e can change which split wins. **The crib's can.** version_5 §10.1 measured what two
missing crib corrections were worth at **0.186 and 0.522 rating points**, against the 0.008 the
show's suit conditional costs, so this is where the discard's accuracy actually lives.

**Two defects, and they are the same two the show had.** The opponent's throw was taken uniformly
over every pair of unseen cards, and the starter pool left their four *kept* cards in as possible
cuts. Both are repaired from the same sweep that builds the show's tables: `pair[a, b]` is how
often the policy throws exactly those cards, `kept[a, b, c]` how often `c` was kept by a hand
that threw them -- which is precisely the weight that says `c` cannot be the cut.

**Indexed by actual cards and not by class**, because a crib reads suits across both throws and
the cut together, and no class of one throw alone can express that. At `STANDARD` that is a
1,326-entry `pair` and a 52x52x52 `kept`, about 1.1 MB.

**Given hero-conditioned tables the result is exact**, zero error on every case at `NARROW`, so
what is left is entirely the global sweep standing in for a per-hand one. A first-order reweight
closes most of it: the opponent's six must avoid the hero's six, so

    P(throw | hero) ~ pair[a, b] * prod over h in hero of (1 - kept[a, b, h] / pair[a, b])

ignoring correlation between the four kept cards. Measured as the error in `E[crib]`:

| | `NARROW` | `STANDARD` |
| --- | --- | --- |
| uniform throw, uniform cut | 0.2857 | 0.1781 |
| global tables | 0.2573 | 0.0909 |
| **global tables, reweighted** | **0.1098** | **0.0229** |
| swept per hero hand | 0.0000 | 0.0037 |

**7.8x over the uniform placeholder at `STANDARD`**, and better at four suits than at two -- 4x
against 2.3x over the unreweighted table -- which is what a first-order correction should do as
the removed share of the deck shrinks. The expectation that it would behave like the suit
conditional was wrong in both directions: that term improved with deck size because it is a
property of a *class*, and this one is indexed by cards, where removing six specific ones is a
first-order effect that does not dilute.

**Per-hand sweeping is a real floor and not an affordable one.** 600,000 deals of the 9.4 million
possible reach 0.0037, against a sampling floor of 0.0048 -- so it is essentially exact. It costs
fifteen seconds a hero hand, which is four thousand core-hours over M14's 962,988 hero classes.
The reweight recovers 75% of the gap to it for nothing.

**Checked from outside the project at M14** (§4.3p). Schell's published discard tables put the
opponent's throw at **+0.987** points of crib value and version_6 at **+1.032**, correlated at
0.635 over the 91 rank pairs -- so the correction this section argues for is one an independent
source measures at the same size. The same comparison run under §4.2's placeholder lands two to
three and a half times further from the reference, which is the evidence that the alternation
improves this term rather than merely settling it.

**The remaining 0.0229 is deferred to the ladder, and deliberately not fixed first.** The repair
is known: the reweight assumes the six events "the hero holds this card" are independent, where
`H` keeps only four cards so they are negatively correlated. Inclusion-exclusion to second order
needs `P(h and h' both kept | throw)`, which the same sweep builds by incrementing the six pairs
inside each keep -- a 29 MB table and twenty-two terms a query instead of six. Exact would need
fourth order, indexed by every four-subset of the deck, which is out of reach.

**What stopped it being worth building was that nobody knew what 0.0229 points buys.** The
obvious check is how often the choice of split changes, and that is the wrong number: a flip says
a decision moved, not that it moved the right way or by enough to matter. The instrument that
answers it is a rating, and §2.3 is this project's record of what happens when a model is judged
against an internal proxy instead -- version_5's exactly evaluated tail was better by every
measure it had and **-5.4 rating points** by the only one that counted. So the correction is a
variant of the EV model, rated beside it, and kept or dropped on what it scores.

**Scoped at M14, and the instrument had to change.** version_5 §10.1's 0.186 and 0.522 points are
the only anchor that converts this error into rating points: together they bought the span from
uniform throw and uniform cut to a per-hand sweep, which is 0.1744 of `E[crib]` error at
`STANDARD`, so the exchange rate is about **4.1 rating points an error unit**. That prices the
whole remaining gap to exact at **0.078 points**, and a second-order reweight that halves the
residual at **0.039**. The correction is real and it is very small -- which is the finding, and it
is what decides how it can be measured:

| instrument | to resolve 0.05 points at two sigma | cost |
| --- | --- | --- |
| paired games, 5% decisive | 9.7M pairs | 4,828 core-h, **14 d on 14 cores** |
| paired games, 2% decisive | 3.9M pairs | 1,931 core-h, 5.7 d |
| `ladder/lattice.py` | ~3.1M hands a seating | ~185 core-h, **13 h on 14 cores** |

Those rows are sized at 0.05 points, which is **more** than the 0.039 expected, so every cost in
them is optimistic; the split rate for the pair half is guessed, because §4.6's rule is that it
cannot be known before a pilot.

**The ladder cannot rate this variant and the lattice can**, by a factor of ten to twenty-five.
The reason is the one `lattice.py` states: a pair spends a whole game to learn one bit, and at
this separation it spends nineteen of them learning nothing, because a variant this close to its
base ties almost every pair (§4.6). The lattice spends a hand to place the board and then solves
the boards exactly, and both rungs here are board-blind, which is exactly the condition that makes
it valid. The sizing above reproduces §4.3k's measured `+/- 0.45` at 20,000 pairs from its split
rate alone, which is the check on the pair half of the table.

**Three things have to happen in order, and two of them are gates.** First build the second-order
table and re-measure the error the way the table above was measured, which costs no games: if
0.0229 does not move, nothing further is owed, and that is the cheapest possible answer. Second,
pilot the lattice's own error -- the `+/- 0.20` used here is inferred from two 50,000-hand runs
landing 0.0004 apart (0.5228 at step 7 and 0.5224 at M14), which is a two-point estimate and the
same mistake §4.6 warns about for split rates. Only then is the full run worth sizing. **The
deferred correction is not scheduled against M14**, because what it buys is smaller than what the
milestone's own acceptance clauses can see.

**One denominator, used twice, and they are not the same quantity.** `pair[a, b]` is a count of
what the sweep saw; the reweighted `weight` is not a count of anything. Taking the cut's odds
against the reweighted value divides by the correction rather than by the sweep, which is a bug
that leaves the estimate plausible -- it moved `NARROW` from 0.1098 to 0.1634 and flipped its
sign -- and `tests/model/test_discard.py` pins it.

### 4.3h The belief factorises, so it costs a table and not a sweep

**The largest error in the discard was the one labelled exact.** `keep_belief` weights each rank
multiset by how many ways the remaining deck can still deal it -- exact card removal, and exactly
the wrong opponent: it describes one who keeps *at random* from their six. Against a policy's
actual keeps that misplaces 69% of the mass at `CRAMPED`.

**Measured in points, because a distributional distance is not comparable to the other terms.**
A belief error is multiplied by the spread of `V`, which runs [-25.6, +12.9] at `CRAMPED`, so a
modest-looking fraction of misplaced mass is worth tenths of a point:

| belief | total variation | **points of pegging** |
| --- | --- | --- |
| chance alone | 0.688 | **0.535** (max 2.23) |
| the policy as a lift over chance, first order | 0.148 | 0.164 |
| factorised through the six-card rung | 0.043 | **0.039** |

The first row was 7x the crib's error and 20x the show's while sitting behind a docstring that
said "exact". Reporting a total variation beside point errors invited exactly that: the two
columns above are not the same quantity and only the second compares.

**It factorises because the pegging matrix reads ranks and nothing else.**

    P(d | hero) = sum over O of P(their six has multiset O | hero) * P(policy keeps d | O)

The second factor never mentions the hero, so it is one table from one sweep -- the same standing
as `pair_values` itself. The first is the product of binomials `keep_belief` already computes,
one rung up. Nothing here needs a per-hand sweep of the policy, which is what made the belief
look expensive: that costs fifteen seconds a hand and four thousand core-hours over M14.

**Sparse, because a six-card hand has only fifteen splits.** Dense at `STANDARD` the table is
18,564 by 1,820 at **0.14%** occupancy -- 270 MB to carry some fifty thousand numbers. As a
`scipy` CSR matrix it is about a megabyte, and the contraction is one matrix-vector product:

| | per hand | over M14's 962,988 hero classes |
| --- | --- | --- |
| dense | 112.6 ms | 30 core-hours |
| sparse | **1.11 ms** | **0.3 core-hours** |

**What is left is the suit conditioning, for the third time -- and at four suits it is nothing.**
`P(keeps d | O)` averages over the suit realisations of `O` at their deck-wide frequency, and the
hero's cards change those frequencies. Measured at `STANDARD` against a control that isolates it:

| | total variation | points of pegging |
| --- | --- | --- |
| global `from_six` | 0.01600 | 0.00116 |
| the same factorisation through a hero-conditioned sweep | 0.01177 | 0.00102 |
| **the suit conditioning** | 0.00423 | **0.00014** |

The control matters more than the figure. `P(O | hero)` is exact, so `from_six` is the only
approximate ingredient -- which means factorising through a sweep taken over the hero's own pool
must reproduce the truth, and its distance from zero is pure sampling noise. Without it the
residual reads as 0.00116, **eight times its real size**, and in the direction that makes the
approximation look worse. §4.1b records the same trap for `epsilon`: a number smaller than the
floor it was measured against is not a measurement.

**It is diluted twice, which is why it is 280x smaller than at `CRAMPED` rather than merely
smaller.** In §4.3e the conditional fed the opponent's *show*, which reads suits directly. Here
it feeds a belief that is then contracted against `V`, and `V` reads only ranks -- so suit-level
error has to survive a projection that discards exactly the information it lives in. Predicting a
shrink was right; predicting its size was not, and the second dilution is what was missed.

**And a sampled sweep does not reach every class.** One million hands at `STANDARD` reach 17,843
of 18,564 six-card classes; the 721 missing are rare and contribute no mass, so the belief simply
renormalises without them. Exhaustive at the reduced sizes.

### 4.3g What M11 leaves open

**The composition is checked against a hand played out**, which closes most of what was open
here. Each term already answers to an independent path, but nothing said they add up to a hand --
and a sign error or a dropped term survives every per-term check. So the model's value is
compared against the differential of every opponent deal, their policy's keep and every starter
left, scored through `rules/show.py`, split into two halves that each isolate one term with no
approximation of their own: `(dealer + pone) / 2` is the show differential with the crib
cancelled, `(dealer - pone) / 2` is the crib with both shows cancelled. The errors compose as the
parts predict, with no unexplained residual.

**What is still not checked end to end is the pegging term**, and it cannot be from here. It is
an equilibrium value, so the only thing that could reproduce it is the solver, and a criterion
comparing two of your own components is version_5 §16.3's named failure. Closing it needs a
*playable* policy -- the solved strategy served to a bot that plays whole hands -- which is the
ladder's, not the discard's. Recorded as the one place M11 takes the solver's word for something.

**What this holds fixed.** The policy throughout is "keep the four that count most," chosen
because it is a function of the keep alone and therefore cacheable, and because both estimates
must read the *same* policy for the comparison to mean anything. The suit conditioning is the only
rung that reads suits, so a policy that chases flushes harder -- most plausibly the real discard
policy, which values a flush through the crib as well -- would inflate that term. **Re-measure
when that policy exists rather than assuming 0.0079 transfers.**

**What the swap does not settle, and this is the hard part.** `pair_values` reports an
*expectation* per pair, and a curved `W` needs the distribution of the pegging's score pair, not
its mean. §4.3c already makes the leaf tensors objective-free score pairs, but the CFR pass
collapses them on the way up. Two routes, neither cheap:

* carry a joint distribution over `(pone pegging points, dealer pegging points)` to the root,
  which is roughly 900 slots per pair against 1,820 squared -- about 3 billion numbers;
* fold the show into `base0`/`base1` per cell, which the resolve already reads as an offset
  (§4.3c), so that `W` sees `paid + tail + show` as §4.3a requires. That works, but the show
  depends on the starter, so it is one solve per starter -- the factor of 46 §4.5 flagged, at
  about seven hours a solve.

The second is the shape of the answer and the factor of 46 is the obstacle. **§4.3j closes it**,
and neither route is the one that worked: both price an object far larger than the one the
discard actually needs.

**Measured, and it is one component rather than a class of them.** Running a board-aware `W` --
both seats one point from the target, so the first to score wins -- through the whole pegging path
at `CRAMPED`:

| | root value | `epsilon` at 120, per seat | `V` over `pair_values` |
| --- | --- | --- | --- |
| affine | -1.8710 | 0.0698 / 0.0428 | [-25.6, +12.8] |
| race at (120, 120) | +0.3430 | 0.0031 / 0.0053 | **[0.000, 1.000]** |

*Re-measured 2026-10-25 after §4.3m; the figures before it were -1.9938 and +0.8634.* The race
root moves the furthest, and in the direction the fix implies: at a board one point from the
target the **first award wins**, and closing the count at the limit is an award the window had
been dropping. Restoring it hands the dealer a scoring chance the pone's lead cannot answer, so
the pone's share falls from 0.86 to 0.34. `V` here is the spread of `pair_values`, which is what
§4.3h's belief error is multiplied by, and it does **not** move -- the extremes of that matrix are
set by hands the limit never enters.

`V` comes back as a win probability, bounded and converging, so the tabulate, the resolve, the
CFR passes and `pair_values` all carry a curved objective already. **`discard.value_of` is the
one component that refuses**, and it does so in plain sight: the pegging term arrives in
[0.906, 0.997] as a probability while the show and crib arrive as 17.25, 13.86 and 10.85 points,
and adding them yields -6.48.

**The refusal is a symptom and the cause is upstream.** Under a curved `W` the pegging term is
*already* a win probability, because `W` was applied inside the solve -- so there is nothing the
show and crib can legally be added to. `W` has to see `paid + tail + show + crib` as one total,
which is §4.3a's requirement and what the two routes above are two ways of meeting. Rewriting
`value_of` alone would produce a number that type-checks and means nothing.

**Answered by §4.3j**, and by neither route. `discard.value_under` takes the play as the board it
left behind, walks §5.3's remaining events on from there in order, and reads `W` once at the end
-- so nothing is added to anything and the question of what to add it to does not arise.
`value_of` stays as what that comes to under an affine `W`, checked against it to 1e-14.

### 4.3i The tensor holds the award order, not the sum (M12)

§4.3c's score pair is the right object for everything except the one thing the solver is being
built for. A hand **ends** the instant a seat reaches the target, so a tail played from a board
near it pays only as far as the crossing -- and where that falls depends on the board, which a
`paid`-free tabulate does not know. Summing first throws away the only thing that could answer
it afterwards. §5.3 makes the same point from the other side: who crossed *first* decides the
hand, and two numbers added cannot say.

**So the tensor holds an index into a shared table of the distinct award sequences.** The walk is
unchanged, the tabulate is still objective-free, belief-free and `paid`-free -- an order is no
more board-dependent than a sum -- and the board enters at the resolve exactly where it did.

**There are far fewer distinct lines than there are score pairs**, which is what makes the index
cheap. Counted over every tensor the tabulate builds, by every cell of it:

| | cells walked | distinct lines | longest | row |
| --- | --- | --- | --- | --- |
| `MINI` | 390,625 | 414 | 5 awards | 3.2 KiB |
| `CRAMPED` | 238,248 | 787 | 5 awards | 6.1 KiB |
| `STANDARD` | 429,208,117 | **1,131** | 5 awards | **8.8 KiB** |

So the index is two bytes, the same two the packed pair took, and `store21` does not move from
0.799 GiB. The resolve's rows *shrink*, from 15.2 MiB to **1.05 MiB** over the 122 bases a window
visits, because 1,131 lines is a smaller space than the 16,384 keys a packed pair could name. The
table the indices point into is 9 KB -- about 95,000x smaller than the indices, because it stops
growing long before the tensor does, and that ratio is the whole argument for storing an index.

**And it costs nothing to read.** `resolve_21` needed no change at all: it already read
`utility[slot, key]`, and only the key's meaning moved. Measured on the same units:

| `resolve_21`, per unit | |
| --- | --- |
| packed pair, 128 KiB row | 1.99 us |
| line index, 8.8 KiB row | 1.97 us (**1.01x**) |

The smaller row buys no speed, because a unit touches only a few hundred distinct keys and the
larger row was already warm where it mattered. What matters is that it costs none either: the
crossing is bought for free in the hot loop, and paid for once in a build.

**The build is a second pass over the problem**, not a summary of it: `boundary.lines_of` walks
every tensor by every cell to collect the lines, at **2.38 min** at `STANDARD`, which takes the
whole `Tabulated` build from 2.71 min to **5.08 min**. The two passes cannot be fused, because
an index needs the finished table.

`tabulated_to` keys it to the enumeration -- the *lines* do not depend on how the window
numbers its units, but the *indices* do -- so it would store cleanly as an artifact. **It is
deliberately not stored.** Two and a half minutes on a build that already runs five is not
worth a cache to key, invalidate and refuse loads from; the day it is, the key is already
written.

**Every cell gets an index, dealable or not.** `find_line` returns -1 for a key with no entry,
and -1 into a `uint16` store wraps to 65,535 -- a wrong number rather than a crash, and one no
downstream check could tell from a right one. So the sweep covers exactly the cells the tabulate
writes, the public lines the deck cannot deal included. Which cells are ever *read* is §4.4a's
business and not the table's. `Tabulated` asserts the coverage rather than assuming it, and that
assertion earned its place immediately: the first sweep missed the **swapped** family entirely.
A leaf whose mover holds one against two hands the choice to the opponent, which poses the same
two-against-one problem with the seats exchanged, and `swap21` is tabulated from that swapped
state. `units_of` now returns the tensors *as the tabulate builds them* -- 195,361 of one family
and 10,724 of the other, 206,085 in all -- so coverage holds by construction rather than by
remembering.

**The walking kernel had to learn the same rule**, or the fused reference would disagree with a
truncating resolve. `tail.exact_pair` now stops where a seat reaches what it needs: award by
award rather than block by block, since a block can carry several and the hand ends at the first
one that crosses. Below it a level never acts at all. This is what §4.3a's running board was
already carrying, used for the second of its two purposes.

**The threshold is a pair, not a number**, which is `boundary.needs_at`. A window is built
without a board (§4.3b) -- `paid` counts the points scored *inside* it, from zero, and the widest
is 34. So a board can only enter as a shift of `W`'s indices, and the two seats are shifted by
different amounts: at 110-60 the leader needs 11 window-relative points and the trailer 61. One
threshold is right for at most one of them, and at a standing start it is right for both, which
is exactly the board that would not have caught it. The first cut of this shipped a scalar
`target`; §4.3b's own race table had been saying otherwise all along, with thresholds of 21 for
one seat and 11 for the other.

So `needs` travels with the objective, through `restate(objective, needs)`. An objective built
for one board and a threshold taken from another would cut every line in the wrong place and
raise nothing, which is the one pairing in this section that no assertion can catch after the
fact.

**Nothing that is read moved.** At every size the target is 121, the widest board a ply-5 window
carries is 36 and the widest *dealable* tail pays 65, so no cell a solve reads can cross. The
switch-over is therefore value-identical, which is how it was checked: the whole suite passed
unaltered, including `Tabulated` against the walking boundary and the split against the fused
kernel under a board-aware objective. Crossings begin to bite in M15's board loop, where the
board is no longer near zero -- which is what this was built for.

**The packed pair is gone, not kept alongside.** `tabulate_pairs`, `tabulate_alt`,
`resolved_rows`, `scratch_pairs` and `PACK` were a second implementation of the same kernel the
moment the switch landed, and §4.5 is about exactly that. What they proved is kept as a test
instead: a line read with a target nothing reaches equals `W` at the board plus each seat's
total, which is the score pair restated.

**The window had the same ambiguity one level up, and it is closed too.** Everything above is
about the tail below a ply-5 leaf. The window's own prefix was a `paid` *pair*, and a pair cannot
say who crossed first either -- so a node where both seats are over their need was one
`W[pone, dealer]` had no honest answer for. It is reachable: 11.3% of `STANDARD`'s leaves have
both seats scoring, the widest being `(26, 14)`, and at a board of 110-110 six of them put both
seats over.

Six leaves in 672,421 is not the point; a leaf that cannot be valued is not a rounding error.
**The fix is the same one**, and it costs about as little: `window.Node` carries the prefix as a
packed line and `paid` becomes its sum. A five-ply prefix earns at most **5 awards** at
`STANDARD` and **7 at `CRAMPED`**, with the widest single award 20 points -- inside the seven
awards and the byte a tail's line already uses, so the format is reused rather than widened.

**`CRAMPED` sits on the cap**, which it did not before §4.3m: closing the count at the limit is
one more award, and that size closes it often. Seven is `MOST_AWARDS`, so there is no room left
at that size and the next award to be found there needs `LINE_BITS` revisited rather than a
constant nudged -- an `int64` holds eight bytes and the eighth is the last. The width is measured
in `tests/model/test_window.py` rather than left to `extend` raising at build time.

**Keying on the order costs 20 nodes, all at `CRAMPED`**, where two paths pay the same two points
to the two seats in the opposite order; at `STANDARD` it costs nothing, exactly as §4.3a found
when `paid` itself went into the key. 29,001 becomes 29,021 and 752,070 stands.

A leaf's base is then its prefix **cut where the hand ended inside it**, computed in `restate`
rather than at build time because where it is cut depends on the board. Everything downstream
already handled the rest: a base that is already over means `exact_pair` acts at no level and
`_walked` adds no award, so the tail pays nothing. And because scoring is monotone, every leaf
below a node that has crossed is cut at the *same* award and carries the same value -- so the
CFR pass needs no notion of a terminal node, and nothing structural moved.

The cut equals the sum at every board the window cannot reach the target from, which is every
board the EV model runs at. That is why this changed no number, and it is how the change was
separated from a model change: the suite passed unaltered.

### 4.3l The readable path carries the pair too, and the stopping rule is written once (M12)

`model/ply5.py`, `model/ply6.py` and `model/decision.py` carried a **scalar point differential**:
`below` returned points, `action_values` averaged them, `best_action` took the max of that mean.
That is §4.3's named failure in the one component whose job is to be the independent statement of
what the kernels compute -- and it did not refuse a bending `W`, which would at least have been
loud. It would have returned a number.

**What it cost was the oracle, not the path.** `tests/jit/test_five.py` checked the kernel against
`python_cells` cell for cell under an affine table, and under a bending one it could only check
that the matrix had *changed* and stayed inside the table's range. Every wrong implementation that
reads the table at all passes that. version_5 §16.3's lesson is that a criterion comparing two of
your own components can be passed by a shared mistake; a criterion comparing a component to
nothing cannot even manage that.

**Now it carries the pair.** `ply6.exact_pair` is the readable counterpart of
`jit/tail.exact_pair` -- a minimax on `utility[pone, dealer]`, carrying the board down so that a
choice at any depth is made on the whole total and not on the subtree below it -- and `ply5.rolled`
is the rollout, advancing the board as the line is laid. `below_for(utility, needs)` is what
`decision.Policy` takes, so the mover's argmax is on utility. `exact_value` and
`value_under_policy` remain as the affine *readings* of those, not as separate walks.

**`decision.position_of` gained the board**, which it had been right to omit and no longer is. A
prefix shifts every action's value by the same amount under an affine objective, so it cancels in
the comparison and one cached answer served every board; under one that bends, or that reads a
crossing, the same position two points from the target is a different decision. A key without it
returns an answer computed at another score -- and the failure is a cache *hit*, so nothing raises
and nothing looks wrong.

**One statement of the stopping rule, where there were four.** "Walk the awards in order from a
board and stop the moment a seat reaches what it needs" was written in `jit/hand.walk`, again in
`sweep._walked` over a packed line, again in `jit/tail._paid_until` over an award block, and again
inside `discard.value_under`. `rules/hand.py` already refuses to restate the *order* for exactly
this reason -- "a second statement of the order here is what lets a wrapper and a kernel disagree
about who won" -- and the same argument had not been applied to the rule that walks it.

`jit/hand.walk` is now the only one. It takes a need per seat rather than one target, which is the
general form (§4.3b: a window is built without a board, so the two seats are shifted by different
amounts and the threshold is a pair); the driver passes the target twice. `jit/line.walked` unpacks
and calls it, `jit/tail._paid_until` calls it and subtracts the base, and `model/ply6.absorbed`
adapts `Award` tuples onto it. **Measured where it could have cost something**: `_paid_until` is
the innermost loop of the tabulate, and the `NARROW` tabulate is 307.2 s delegating against 311.8 s
with its own copy -- so the call is free and the copy bought nothing.

`discard.value_under` is the one that still cannot: it walks four distributions at once in numpy,
and a kernel call per combination is the cost the vectorisation exists to avoid. It is **pinned**
to the shared rule instead of sharing it -- every board and every live total walked both ways and
required to land in the same place.

**One module for the packed line.** `jit/line.py` now owns the representation -- the byte-per-award
packing, `extend`, `summed`, `awards_in`, the interning table and the index into it -- which had
been living inside `jit/sweep.py`, the ply-5 leaf kernel. Three callers speak about the order of a
play's awards and only one of them is that sweep: `model/window.py` packs one off the public record
and `model/ply6.py` walks one in Python. Having the representation live in whichever of them was
written first makes the other two import a kernel to describe a fact about cribbage.

**A whole walk was retired.** `jit/tail.exact_value` carried the pone's differential and maximised
it -- correct only while the objective was affine, and a second explicit-stack minimax over the
same tree to say so. `exact_pair` under `boundary.affine_utility` with an unreachable need *is*
that number, so the differential became a reading rather than a walk, and `tail.scratch_of` and
`ply6.scratch_for` went with it. That is 80 lines of kernel and the last affine-only component on
the pegging path.

**What independence is left, since sharing spends some.** The two paths share the stopping rule and
the rules kernels, which is deliberate: those are statements of cribbage, and §6.5 is about rules.
What stays separate is the **search** -- a Python recursion against an explicit-stack walk, a
rollout under `decision.Policy` against an assembled matrix -- and `oracle/exact.py`, which imports
neither and derives the game from the rules alone.

**And the oracle now states the curved case, which is what pays for the sharing.** Collapsing four
copies of the stopping rule into one means a mistake in it is a mistake everywhere at once: three
agreeing implementations stopped being three tests. `oracle.walked_in_order` is what is left to
catch it, and §4.5 rule 3 forbids the oracle from importing any of it, so the comparison is worth
making. It takes a need per seat for the same reason `jit/hand.walk` does, and is written out
longhand on purpose -- a reference sharing an implementation with the thing it checks cannot
disagree with it about the shared part.

`oracle.play_pair_by_enumeration` is the second derivation of `jit/tail.exact_pair` and
`model/ply6.exact_pair`: the same enumeration carrying a pair, ranking siblings on a
`worth(pone, dealer)` **callable** rather than on a table, so the objective is visibly a function
of the board here instead of an array somebody else's kernel knows how to index. The oracle brings
its own `differential` for the affine reading rather than borrowing `boundary.affine_utility`,
since an objective taken from the thing being checked is one more place the two cannot disagree.
`play_value_by_enumeration` is that walk read affinely, not a second enumeration.

Checked exhaustively over every pair of holdings at `TINY` and `MINI`, under three readings: no
crossing, a symmetric one, and an **asymmetric** one. The third is the case a single target cannot
express -- a seat behind on points can be the one that goes out, because a board moves the two
thresholds by different amounts -- and a walk that stopped on one number would pass the first two
and fail it.

**And a solve runs under a curved objective, which nothing tested.** Every piece was separately
held to one -- the leaf kernel against the readable model, that against the oracle, the tabulate's
re-key, the discard's walk -- and §4.3g measured a whole solve once and wrote the numbers here. A
measurement in a document cannot fail when the code changes under it, so it is now a test.
`CRAMPED` from a board 21 and 11 short, beside the affine solve of the same window:

| | root | `epsilon` at 20 | at 160 | `V` over the solve's values |
| --- | --- | --- | --- | --- |
| affine | -1.8713 | 0.275 / 0.240 | 0.059 / 0.033 | [-6.71, +1.20] |
| race at `(21, 11)` | **+0.2353** | 0.0057 / 0.0055 | **0.0012 / 0.0008** | **[0.000, +0.297]** |

*Re-measured 2026-10-25 after §4.3m.* `V` here is the spread of the solve's own value array,
which is reach-weighted and so bounded well inside the objective's range -- not the `pair_values`
spread §4.3g and §4.3h quote, which is a different object.

The value comes back a **probability**, which is what makes this checkable at all: it is bounded
by construction, so a line summed past a crossing, a prefix added twice or a table read off by a
row leaves the interval rather than merely looking large. A point differential has no such edge to
fall off. The gap closes about fivefold over the same span, so the objective is being *chosen* on
and not merely read.

Three tests the curved path did not have: it agrees with `python_cells` cell for cell under a table
that bends, it agrees under a table near the target where the tail ends hands, and the bending
table used is **not a function of the differential** -- a `tanh(p - d)` is a monotone remap that an
implementation maximising points and converting afterwards reads correctly, so the old one tested
less than it looked.

### 4.3m An oracle for the solve, and what it found (M9, M12)

**The solve was the one stage that took its own word for a number.** Every other answers to
something outside itself; the solve answered to `test_compiled`, which runs the same algorithm
twice, to `test_pairs`, which runs the same kernels with the opponent's axis contracted
differently, and to `test_epsilon`, which shows the duality gap falls and that a best response
really is one. All of that is consistent with a window that solves a *different game* correctly.

**A point mass on each seat makes the window a game the oracle can enumerate.** Both seats then
know both holdings, so the Bayesian game collapses to the perfect-information one and its value is
a minimax -- and §4.1a's reason for ending the window at ply five is that the tail hides no
decision either, so the tabulate's leaf is that subgame's exact value rather than an estimate. The
whole apparatus therefore has to land on the number `oracle.play_value_by_enumeration` reaches by
recursion over `rules/play.py`, with no window, no tabulate, no regret and no belief. Held inside
the solve's **own duality gap**, which is the honest tolerance: CFR knows its value to `epsilon`
at any finite `T`, so demanding more would be demanding it be converged rather than be right.

**At `MINI` it agrees on every pair tried.** Ten sampled class pairs, each a separate point-mass
solve, each landing inside a bracket that closes around the oracle's integer as the iterations
rise.

**At `CRAMPED` it does not, and that is the finding.** Four of fourteen pairs agree and the rest
miss by **whole points**, one or two, on hands of high ranks -- the hands that reach the limit of
twelve and force a go. `MINI` cannot reach a go at all, which is why the disagreement had nowhere
to show until an oracle was pointed at the size built to make gos dense.

| | pone | dealer | oracle | solve | bracket |
| --- | --- | --- | --- | --- | --- |
| agrees | `[0,0,1,2]` | `[0,1,2,3]` | -3 | -3.036 | [-3.072, -2.966] |
| agrees | `[1,2,5,5]` | `[3,3,3,4]` | +2 | +1.996 | [+1.962, +2.034] |
| **misses** | `[0,0,5,5]` | `[3,4,4,4]` | 0 | -1.985 | [-2.002, -1.983] |
| **misses** | `[3,4,4,5]` | `[1,2,2,4]` | +1 | -0.998 | [-1.045, -0.953] |

**Two rules-level walks agree against the window.** `oracle.play_value_by_enumeration` recurses
over `rules/play.py`; `jit/tail.exact_pair` run from the root is an explicit-stack minimax over
the same position. Both say 2 for a pair the solve settles at 0.030 with a bracket of
[-0.014, +0.042]. The window is structurally the right depth -- a full line is eight lays, the
window is five plies, a leaf holds three cards -- so it is not stopping in the wrong place.

**Where it cannot be.** All three paths reach `jit/play.py` for what an award is worth, so they
cannot disagree about what a go *scores*. The disagreement has to be in how the public tree
represents one, which is the hardest thing in the window and exactly what `MINI` cannot reach:
whether a seat is stuck is a function of its private holding, so a go is **not public
information** and the tree carries it as a masked edge (§4.4a).

**It was the window, and the fix is one line.** Enumerating the sequences of one failing deal
by hand -- a fourth implementation, sharing no code with `jit/play.py`, so unlike the other three
it could disagree about what a go is *worth* and not only about how the tree is searched -- gives
0, with the pone taking the limit for two and a go for one. That located it:

`model/window.pays` read `jit/play.award_for` alone. `award_for` scores what the **card** makes --
a fifteen, a pair, a run. Reaching the limit exactly is not something a card makes, it is
something the **count** does, so `jit/play.lay` pays it afterwards out of `_close_if_over` and
`award_for` never mentions it. `pays` said in its own docstring that "a fifteen, a pair, a run and
the limit all follow from the lays", and the limit did not. Every node whose lay closed the count
carried two points fewer than the hand did.

| | series + rank | total | what `Play` awards | what `pays` said |
| --- | --- | --- | --- | --- |
| `CRAMPED` | `(5,) + 5` | 12 = limit | `(2, 2)` pair and limit | `(2,)` |
| `STANDARD` | `(10,10,10) + 0` | 31 = limit | `(2,)` limit | `()` |

**Not a reduced-size artifact.** It is worth two points on every lay that closes the count at any
size, `STANDARD` included, where reaching 31 is routine. It was invisible at `MINI` only because
four cards of values one to five cannot reach 31 at all -- which is exactly why `MINI` agreed on
every pair and `CRAMPED` did not, and why an oracle pointed at one size would have certified the
solver and learned nothing.

**The tree was already right**: `build` closes the series and hands the lead over at
`total == size.limit`. Only the points were missing, and `pays` now takes them from
`jit/play.limit_points` -- the rule rather than a restatement of it -- appended last, which is the
order `lay` writes them in. The `xfail(strict=True)` flipped to a failure the moment it was fixed,
which is what that marker is for.

**What moved, and what did not.** The window's shape is untouched: 42,545 nodes at four plies and
752,070 at five stand, the ordered key still costs 0 nodes at `STANDARD` and exactly 20 at
`CRAMPED` (§4.3a, §4.3i). What moved is the **width of a prefix**, because the limit is one more
award: `CRAMPED`'s widest goes from six to **seven**, which is `MOST_AWARDS` exactly. There is no
headroom left at that size, and `tests/model/test_window.py` now measures the width rather than
waiting for `extend` to raise.

**Every solve number measured before this is stale**, and they are not re-measured here. §4.3g's
affine and race roots, §4.3k's alternation trajectory, §4.3l's curved solve table and §4.3j's
spread figures were all taken with two points missing wherever a lay closed the count, so they are
of the right shape and the wrong size. The discard's show and crib terms are unaffected -- they
read the shows, not the play. **Re-measure before any of them is quoted**, and treat this as the
same class of entry as §7's note that the placeholder policy moves every figure it touches.

### 4.3j What the discard needs is the board the play leaves behind (M13)

§4.3g left the discard unable to compose under a curved `W`: the pegging term arrives as a win
probability and the show and crib as points, and `W` has to see one total. Both routes it priced
were too large. Neither was necessary, because both carry more than the discard can use.

**After the play, §5.3's remaining events are deterministic.** Given the two keeps and the
starter, the pone's show, the dealer's show and the crib are three fixed numbers. So everything
the play can still say about the hand is **the board it leaves behind** -- not what it was worth,
which is §4.3g's complaint, and not the order it paid in, which only mattered while the play was
still running. The object is a distribution over post-play boards, per `(pone class, dealer
class)`, and the discard walks the shows on from each one.

**That is much smaller than either route priced**, for two reasons. The first is that a board is
a coarser thing than a line:

| `STANDARD` | distinct |
| --- | --- |
| whole pegging lines, window prefix by tail | 311 x 1,131 = **351,741** |
| the score pairs they sum to | 2,709 |
| **post-play boards reachable by one root class pair** | **14.9** |

The second is the gap between the second and third rows, which is the real finding: **the play is
concentrated.** A pair of holdings does not reach 2,709 boards, it reaches a few dozen, because a
frozen strategy puts mass on few lines. Measured at `MINI` and `CRAMPED` by giving the forward
pass a one-hot prior on each seat and counting the cells that come back with mass -- which bounds
the boards from above, since many cells leave the same board:

| | root pairs | boards a deal, mean | median | max |
| --- | --- | --- | --- | --- |
| `MINI` | 70 x 70 | 23.1 | 17 | 97 |
| `CRAMPED` | 120 x 120 | 19.4 | 17 | 68 |

*Re-measured 2026-10-25 after §4.3m, and against a better instrument.* The figures here were once
**cells with mass** under a one-hot prior -- an upper bound, because many cells leave the same
board -- taken before `pair_spread` existed to count the boards themselves. They are now the
boards, which is what the row claims to be about, and the bound was loose by about two.

At `STANDARD` that is 1,820^2 root pairs by about forty entries of a board pair and a weight:
**0.74 GiB**, against §4.3g's three billion numbers. The saving is not a cleverer encoding, it is
having measured the sparsity instead of assuming the dense bound.

**It is computed for the board the solve ran at**, because where a line is cut depends on the
board (§4.3i) and a cut line leaves a different one behind. Under the EV model nothing is ever
cut -- the window cannot reach the target from a standing start -- so there the spread is
board-free and one computation serves every board, which is why M14 can use it before M15 exists.

**And it needs no re-solve per starter**, which was §4.3g's factor of 46. The starter changes the
shows, and the shows are walked on *after* the play from a board the play already left -- so they
change what each support point is worth and not where the support is. One frozen pegging strategy
answers every starter and every pair of keeps.

**What this is, in the terms the request was made in**: a backward pass over the pegging phase
under a frozen discard strategy, giving the score distribution each position leaves, which the
discard then prices. The alternation is then discard against pegging with each one frozen in
turn, which is §4.3k.

**`solver.pair_spread` is built.** It runs one forward pass under the frozen average strategy
and one resolve, with `sweep.boarded_lines` passed as the resolve's **report** -- so the mover
still chooses on the objective and what is read off the line it chose is the board it ends on.
Keyed by what was *dealt* rather than by what is still held, through `head.ascent`: a leaf knows
only the cards left, and a discard asks about four.

Held to three claims. Every deal's mass is **one**, exactly, which is what catches a reach
double-gathered across the go edges where it splits. Its expectation under the affine objective
is `pair_values` deal for deal, to **1e-14** at `MINI` and `CRAMPED` -- the only check that ties
it to a solve rather than to itself. And the support is a few dozen boards against the thousands
the window reaches.

**Measured at `STANDARD`, and it is smaller than the projection:**

| | |
| --- | --- |
| deals | 1,820 x 1,820 = 3,312,400 |
| entries | 49,371,800 |
| boards a deal | mean **14.9**, median 13, max 121, none empty |
| held wide, a board and a mass an entry and a start a deal | 0.76 GiB |
| **held as shipped, packed to `(uint16, float32)`** | **0.30 GiB** |
| to build, after the solve | **30 s** |

*Re-measured 2026-10-25 after §4.3m.* The prefix is what the fix widened, so the rows that move
are the ones counting whole lines: distinct leaf prefixes go from 242 to **311** and the score
pairs with them. The **tail** lines do not move at all -- 1,131, and 414 and 787 at the reduced
sizes -- because a tail is walked by `jit/play.lay`, which always paid the limit. Only
`window.pays` did not.

The forty a deal the reduced sizes suggested was pessimistic by about three times. Why is not
measured -- their low limits make gos frequent and a go is where a reach splits, which would
explain it, but that is a conjecture and the number above is not. It is the right direction for
a reduced size to err in either way.

One forward pass and one resolve, which is why it is seconds rather than the seven hours a solve
per starter that §4.3g priced.

**It is stored packed, now that the reader exists.** The representation was left wide while the
caller that would read it did not exist, since a representation chosen before its reader is a
guess. `model/discard.boards_for` is that reader and it takes one entry at a time through `int()`
and `float()`, so a narrow store reads exactly as a wide one did, and §4.3k's loop carries a
spread a round.

The two halves give up different things. The **board packs exactly**: it is `pone * BOARD +
dealer` and cannot reach 2^16, so it survives bit for bit and `_as_spread` refuses to build at
all if `BOARD` is ever widened past what a `uint16` holds. The **mass does not**, so the
reduction still runs in float64 and the narrowing is applied once at the end -- what is lost is
storage and not accumulated error, which is a different claim and is tested as one. Passing
`dtype=np.float64` asks for the wide form, and that is what the two tests holding the spread to
1e-12 against `pair_values` read: their claim is that the reach splits once and the resolve
reaches every leaf, which is about the arithmetic, and at `float32` it would silently become a
claim about the storage instead.

**The pack is unsigned, which is a trap worth naming.** `board // BOARD - board % BOARD` wraps
to something enormous rather than going negative, so a caller differencing the two halves widens
them first. It also costs `test_the_board_reported_is_one_the_play_could_leave` its lower bound,
which caught the first cut of this when a utility was written where a board belonged: a negative
now fails that test on the **ceiling** rather than on zero.

**What the build costs while it runs is not what it holds afterwards.** The merge dominates --
48.8 million entries sorted and reduced once at the end -- and it, not the gather, is what sets
the peak. Measured at 6.9 to 9.3 GiB with the default chunk over four runs, and 11.1 GiB with a chunk
eight times smaller, because a smaller chunk leaves the merge more pieces to concatenate.
The spread between runs is the merge's temporaries and not the result, which is identical
every time. That is inside
§4.3b's 16 GiB tolerance and above its 4.71 GiB solve, and it is the obvious thing to revisit if
a board loop ever wants a spread per board: a counting sort on the deal would replace the
comparison sort, since the deal is bounded by 3.3 million and already known.

**It needed §4.3a's second table to actually be general, and it was not.** `store30` and
`base12` -- the two leaf shapes whose tail settles a choice below the leaf -- are tabulated as
finished *utilities*, so a report had no way in: the mover-holds-three and mover-holds-one leaves
came back with a value where a board belonged, which is 14% of leaves and a negative number where
a packed board cannot be negative. `restate` now builds a board beside the utility for both, at
0.066 GiB, and `resolve_sweep` reads the report's copies. The two-table promise held for one
shape in three until something asked for the other two.

**`discard.value_under` is the composition**, and it is where §4.3g's refusal is answered. The
play arrives as the board it left behind, §5.3's remaining events -- the pone's show, the
dealer's, the crib -- are walked on from there in order, and `W` reads the total **once**. There
is no adding a probability to a point total because there is no adding at all.

Order and not sum, because the hand can end partway: a seat that reaches the target on its show
takes it, and everything after is never earned. That is `hand.walk`'s rule, vectorised over the
four distributions rather than called per combination. `hand.walk` itself now recognises a board
handed in **already decided**, which a post-play board can be and could not be before.

**All four terms are distributions.** The hero's show (`show_spread`) and the crib
(`crib_spread`) are exact over the starters; the play is exact from the spread. The opponent's
show was the gap and is closed: §4.3e's repair of the starter pool was being taken at the level
of its mean, and a mean is not a shape, so the term was carried as the two totals either side of
it -- exact under an affine `W` and an invention under any other. §4.3e now makes the same repair
bin by bin, `straddle` is gone, and the error that remains is the one that was always there
rather than one this composition introduced.

**The EV model is now that path read affinely**, which is §4.3's rule met at the last component
that refused it. Handed a differential table far from the target, `value_under` reproduces
`value_of` to **1e-14** -- the same arithmetic grouped differently, so it is asserted exactly
rather than closely. `value_of` is kept because it is the only reading available without a
spread; a caller holding one uses the walk, and `choose` takes both.

### 4.3k The discard and the play, each frozen in turn (M13)

The two stages define each other. A discard is priced off a solved play, and a play is solved
from the **prior** -- the distribution of holdings each seat arrives at the play with -- which is
exactly what a discard policy produces. Neither can be built first, which is why §4.2's
`best_show_keeper` is named a placeholder: it is where the loop starts, not what it converges to.
`model/alternate.py` is the loop, and it is the last open end of the model.

**Each seat gets its own policy and its own tables.** The two chairs do not discard alike -- the
dealer keeps the crib and the pone concedes it -- and a hero prices its opponent, so the pone
reads the dealer's tables and the dealer reads the pone's. Seeding both from one placeholder is
the only round at which they agree, and they are measurably apart by the last.

**Taken raw the loop does not converge**, and that is the finding rather than an implementation
detail. Each round's discard is an argmax, so the loop is best response against best response,
and what that does is cycle. Measured at `CRAMPED`, 1,200 deals a round, as the largest
round-to-round movement of either seat's keeps in total variation:

| round | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw, 60 CFR steps | 0.377 | 0.185 | 0.133 | 0.133 | 0.128 | 0.125 | 0.093 | 0.114 | 0.137 | 0.113 |
| raw, 240 CFR steps | 0.381 | 0.191 | 0.100 | 0.116 | 0.131 | 0.123 | 0.143 | 0.148 | 0.144 | 0.143 |
| mixed at `1 / t` | 0.377 | 0.185 | 0.113 | 0.041 | 0.037 | 0.040 | 0.027 | 0.015 | 0.020 | 0.019 |

*Re-measured 2026-10-25 after §4.3m.* It falls once and then sits between 0.093 and 0.137 for
eight rounds. **Solving the play four times as long does not lower that floor** -- it wanders
between 0.100 and 0.148 instead -- so the floor belongs to the alternation and not to the CFR's
own convergence. Nor is it a two-cycle: the distance to the round before last is the same order
as the distance to the last. `MINI` behaves the same way, a floor between 0.119 and 0.173 --
**unchanged to four decimals**, every round of both arms, because four cards of values one to
five cannot reach a limit of 31 and the fix is a no-op at that size. `CRAMPED` moved and `MINI`
did not, which is the shape a correction to the limit award should have.

**What settles it is the schedule §4.2b already found for the belief.** Every round's sweep is
mixed into the ones before it at `1 / t`, so each seat faces the *average* opponent rather than
the most recent one. Both numbers then fall -- the policy's own movement to 0.019 by the tenth
round, and what the play is solved against to 0.0031 -- because a best response to something that
is settling settles with it. The same schedule, on a third quantity, for the third time: it was
chosen for the belief against a damping rate at three settings, a prior seed at five, and a
geometric refresh bound, and it is the only one of them with nothing to tune.

**The mixture is taken over counts and not over the tables** (`discard.Counts`). Every table a
policy produces is a conditional -- `P(NOBS | PEGGING)`, the cut odds, the thrown spread -- and
the mass each row was conditioned on is exactly what normalising threw away. Averaging the
conditionals would weight a row seen once equally with a row seen a thousand times, which is the
table of no policy at all; averaging the counts is the table of a policy that plays one round's
choice part of the time and another's the rest. So `sweep_counts` is the sweep, `Counts.blend` is
the schedule, and `Counts.tables` is the normalising, in that order.

**The sample is held fixed across rounds.** The movement between rounds is the diagnostic, so
anything else that moves is noise read as signal: a fresh sample each round would mix the policy's
motion with the sample's, and a settled loop would be indistinguishable from an unsettled one.
Exhaustive deals have the question not arise, and are what the reduced sizes can afford.

**What a round costs at `STANDARD`, in three corrections (M14).** **The sweep is the round**: the
solve beside it is 60 compiled iterations at 0.97 s, about a minute, and nothing else in the loop
is measurable against either. What the sweep itself costs was measured three times and the first
two answers were wrong in ways worth keeping, because each was wrong for a reason a reader would
otherwise repeat.

| a priced deal at `STANDARD` | ms | a 200k round | over eight |
| --- | --- | --- | --- |
| as first measured, against 60-deal tables | 28.5 | 3.2 h | 25 h |
| the same code, against 40,000-deal tables | 574.3 | 63.8 h | 510 h |
| with `jit/show.crib_over_throws` | 122.9 | 13.7 h | 109 h |
| and one BLAS thread a process | 92.1 | 10.2 h | 82 h |
| and fourteen workers (8.7x) | **10.5** | **1.2 h** | **9.4 h** |

**The first figure was an artifact of the table it priced against.** `crib_spread` walks every
pair the opponent could throw and skips the ones `pair[a, b]` never saw, so a table swept from
sixty deals skips almost all 1,035 of them and a policy's real table skips none. **A cost measured
against a placeholder is not a cost**, which is the same lesson §7 records about the error figures
and is why that entry is dated.

**What was left was a Python loop, and it was the whole sweep.** 683,000 calls into `show.score` a
deal, one per throw-pair and cut, 97% of the time. Compiled into one call a split it is 8.3x on
that term and 4.7x on the deal -- the same lesson as §4.1c, §4.3b and §4.2d, in the last place it
had been left standing. `tables` of `None` folds into it as a `pair` of ones and a `kept` of
zeros rather than a second branch, and `tests/model/test_discard.py` pins the kernel against the
same walk written out through `rules/show.py`.

**The sharding then bought 1.8x on fourteen cores until the threads were counted.** Not startup
(every worker ready inside 6 s of a 98 s wall) and not imbalance (all fourteen shards finished
within 1.6 s of each other): each shard ran at 900 ms a deal against 115 ms alone. numpy links a
threaded BLAS that sizes its pool to the whole machine **per process**, so fourteen workers asked
for fourteen machines and the threads spent their time taking the cores from each other. One
thread a process is 8.7x rather than 1.8x -- and 1.3x in a single process too, since these
matvecs are small enough that launching threads for them costs more than it saves.
`store/parallel.one_thread_each` holds it over the pool's construction, because a spawned child
reads the environment at its own import of numpy and nothing our code runs in it is early enough.

**Sharding is addition, so it is exact rather than close.** Every tally is a count, the sampled
deals are sliced in order one slice a worker, and the merge keeps the earlier class representative
-- checked at `STANDARD` on a priced policy at 1, 4, 7 and 14 workers, every tally and every
representative identical to the serial sweep. The floor is `SHARD` deals a worker, since a spawned
worker pays for its own imports before it sweeps anything, and the reduced sizes stay serial
without any caller having to know to ask.

**And the sample is not what any of this is measuring**, which is worth having checked rather than
assumed, since every figure above comes from 1,200 deals of the 18,564 `CRAMPED` can produce. The
same loop over **every** deal:

| round | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| mixed, 1,200 deals | 0.377 | 0.185 | 0.113 | 0.041 | 0.037 | 0.040 |
| mixed, all 18,564 | 0.375 | 0.151 | 0.106 | 0.032 | 0.066 | 0.041 |

*Re-measured 2026-10-25 after §4.3m.* The two track each other round for round, so the 15x larger
sweep buys no change in the **shape** of the answer. `settled` behaves the same way, 0.0755
against 0.0925 at round 1 and 0.0086 against 0.0088 at round 5.

**It does buy a change in the level, and that is worth separating.** The exhaustive loop settles
at **-1.8940** and the sampled one at -1.9455, a gap of about 0.05 that does not close with more
rounds because it is not a convergence error: 1,200 deals of 18,564 estimate the policy's value
to about that precision. So the sample is the right instrument for asking *whether the loop
settles* and the wrong one for asking *what it settles at* -- which is the distinction §4.3k's
movement figures rely on and its closing value does not.

**The round reports the average strategy's value and not the last iterate's**, which was worth a
measurement to be sure of. Held at one prior and solved at five step counts, the last iterate
wanders with no trend while the average settles:

| `CRAMPED`, one fixed prior | 30 | 60 | 120 | 240 | 480 |
| --- | --- | --- | --- | --- | --- |
| last iterate | -1.9042 | -1.8599 | -1.8801 | -1.8748 | -1.8773 |
| average strategy | -1.8619 | -1.8691 | -1.8710 | -1.8719 | **-1.8724** |

*Re-measured 2026-10-25 after §4.3m.* A spread of 0.044 that does not shrink against one of
0.011 that does, and the average is monotone from the second column. Read off the iterate, a
round's value would have moved further between rounds than the policy did, and the loop would
have looked unsettled whatever it was doing -- the same point `pair_values` already makes about
which strategy means anything.

**So the fixed point has a value, and it converges with the policy.** The same ten mixed rounds,
both readings side by side:

| round | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| average strategy | -2.4718 | -1.9708 | -1.9723 | -1.9516 | -1.9472 |

| round | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- |
| average strategy | -1.9455 | -1.9439 | -1.9443 | -1.9466 | **-1.9458** |

*Re-measured 2026-10-25 after §4.3m.* Settled to within 0.003 by round 4 and wobbling in the
fourth decimal after, which is the sampled sweep rather than the loop: the raw arm's value over
the same rounds swings 0.11 and never settles at all. This is the pone's pegging differential at
`CRAMPED` under the policy the loop converges to, and it is the closing number the alternation
produces.

**What it converges to is a consistent pair and not an equilibrium**, which is §5.7's caveat and
this is the component it is about. Each stage best responds to the other held fixed, which is
fictitious play over a two-stage game rather than a solve of it. The play's interior is a CFR
equilibrium at a fixed prior; the discard is an argmax over fifteen and mixes only through the
average. The pair that comes out satisfies both stages' own criteria and need not satisfy the
game's, and no measurement here says otherwise.

**It runs under either objective**, which is the point of §4.3j leaving one path. Without a table
the round prices its fifteen with `value_of`; with a table and a spread it prices them with
`value_under`, `W` read once over a whole hand. The loop is the same code either way, and near
the target the curved reading keeps hands the differential does not.

**What it costs.** One round is one solve plus one sweep a seat, and the sweep is what dominates:
at `CRAMPED` **17.6 ms a deal** on an idle machine, of which 88% is `crib_spread`'s loop over the
opponent's possible throws. That is 42 s of sweep a round over 1,200 deals and about 11 minutes
over all 18,564. The exhaustive six-round run above took **46 minutes**, or 7.7 a round, which is
*faster* than the per-deal figure implies -- a sweep over every deal reuses the policy's cached
show means far better than a sample does. An earlier run of the same thing took 129 minutes while
sharing the machine with the test suite and six other measurements, so the honest reading is that
the per-deal figure bounds a round from above and contention sets everything else. All of this is the
reduced sizes' cost and not `STANDARD`'s, where a per-hand sweep is M14's problem and is already
priced at §4.3f's four thousand core-hours if it is done exactly.

**The loop run at `STANDARD` (M14).** Eight rounds, 200,000 deals a seat held fixed across
them, 240 CFR steps a round rather than the 60 the reduced sizes use, written one artifact a round
as `runs/standard-r01.npz` to `-r08.npz`:

| round | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| value | -1.5100 | -1.4104 | -1.4311 | -1.4345 | -1.4346 | -1.4339 | -1.4333 | **-1.4327** |
| moved | 0.2602 | 0.1256 | 0.0365 | -- | 0.0108 | 0.0102 | 0.0105 | 0.0098 |
| settled | 0.2602 | 0.0628 | 0.0194 | 0.0088 | 0.0051 | 0.0035 | 0.0025 | **0.0020** |

**`settled` falls every round and `moved` stops falling at about 0.010.** That pair is the same
shape `CRAMPED` has and not something the larger deck introduces -- the mixed arm there sits
between 0.015 and 0.027 over its last four rounds, having fallen no further since its fourth. The
floor belongs to the argmax: a discard picks one of fifteen, so about a percent of the mass keeps
crossing between near-tied splits however settled the tables underneath it are. **So `settled` is
the diagnostic and `moved` is a floor**, because what a round leaves behind is the blend and
`moved` measures the unblended best response that fed it. A reader who takes `moved` for the
convergence figure concludes this loop never converged, and the raw arm's 0.15 is what that
actually looks like.

**The value reads -1.4327 at round eight**, having moved 0.0019 over the last four rounds, which
is inside the 0.011 spread the average strategy carries at any step count -- so the solve is not
what bounds it. It is the pone's pegging differential at `STANDARD` under the policy the loop
reaches.

**"Settles" was the wrong verb, and eight more rounds say so.** The run was extended to sixteen
rounds (M14, finished 2026-12-10) and the value rose at **every one of the eleven rounds after the
fifth**, -1.4346 to -1.4299, never once reversing. That is a trend and not the wobble the paragraph
above read it as, though the steps decelerate throughout -- `+0.0007` early against `+0.0002` at
the end -- and the whole excursion of 0.0047 is still half the 0.011 spread the average strategy
carries at any step count. `settled * t` falls across the same span, 0.0255 at round five to
0.0112 at round sixteen, so the best responses underneath were still converging when the run
stopped rather than orbiting a fixed point.

| rounds 9 to 16 | | |
| --- | --- | --- |
| value, -1.4321 to | **-1.4299** | rising every round |
| `settled`, 0.0016 to | **0.0007** | falling every round |
| `moved` | 0.0078 to 0.0105 | straddling its 0.010 floor, so it carries nothing |
| total policy motion, `sum settled` | **0.0084** | against **0.1041** over rounds two to eight |

**The last figure is what sizes any measurement of this extension.** Rounds two to eight are what
the measured 4 to 5 rating points of §7 cover, and rounds nine to sixteen move the served policy
**one twelfth as far**. If rating tracks policy motion even loosely -- an assumption, and one
nothing here measures -- the extension is worth a few tenths of a point. That prediction was
written down before the duel was run, which is what makes the next paragraph a test of it.

**Measured, and the extension bought nothing the ladder can see.** `tools/duel.py` at 20,000
pairs, `standard-r08` against `standard-r16`:

| | |
| --- | --- |
| `standard-r08` scores | **0.5000 +/- 0.0006** |
| record, decisive pairs | **334-336** (`-0.08` sigma on the record alone) |
| implied | **-0.03 +/- 0.45** rating points |
| `ladder/lattice.py`, 40,000 hands a seating | 0.4986 |
| control, `r08` against itself | 0.5000 exactly |

**The split rate is the result, not the score.** 96.7% of pairs said nothing, against **85.7%**
for round one against round eight (§4.6) -- the two models play the same deck to the same winner
on nineteen pairs in twenty, and differ at all on 3.3% of decks. That is a direct, assumption-free
reading of how little eight more rounds changed, and it needs no rating scale to interpret.

It also made the run **more powerful than the sizing predicted**, not less: fewer decisive pairs
is less variance in the score, so the edge resolves to `+/- 0.45` points rather than the `+/- 0.9`
the §4.6 calibration quotes at its own split rate. The predicted few tenths of a point is
therefore *inside* one sigma and not excluded -- what is excluded is anything above about 0.9
points.

**The cost comparison is the stopping rule.** Rounds one to eight took about **123 core-hours**
and bought 4 to 5 rating points. Rounds nine to sixteen took about **122 core-hours** and bought
under 0.9. **The same compute again, for at least five times less, and plausibly for nothing** --
so the alternation's returns are spent well before sixteen rounds at `STANDARD`, and a model is
shipped at eight. The two instruments disagree in the third decimal, 0.5000 against the lattice's
0.4986, and both sit within a rating point of even; neither supports a claim of direction.

**Round 4 has no `moved`, and that is a property of what a round stores.** The run was stopped
there and resumed from round 3's artifact; `moved` is the distance from the previous round's
*unblended* sweep, and a round leaves the blend behind rather than the sweep, so nothing on disk
can supply it. `settled` crosses a resume intact, which is the other reason it is the one to read.

**10.7 hours of compute, over 25.6 of wall clock on a machine that slept.** Rounds 1 to 3 ran on
fourteen workers at 4,477 s a round and rounds 4 to 8 on ten at 4,900, so the four cores dropped
were worth 9% between them rather than the 29% their number suggests. **Worker count is the wrong
unit to size a run in** -- these cores are not interchangeable, and §6.8's point that the binding
resource is not speed holds one layer further down than it was written about.

**The same loop at a quarter of the sample**, run for §7's fidelity grid and reported here because
it is the same loop: eight rounds, 50,000 deals a seat, 240 steps, as `runs/standard-d050k-r01.npz`
to `-r08.npz`:

| round | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| value | -1.5115 | -1.4141 | -1.4351 | -1.4382 | -1.4380 | -1.4373 | -1.4366 | **-1.4359** |
| moved | 0.2632 | 0.1338 | 0.0423 | -- | 0.0127 | 0.0118 | 0.0115 | 0.0093 |
| settled | 0.2632 | 0.0669 | 0.0212 | 0.0097 | 0.0056 | 0.0038 | 0.0028 | **0.0021** |

**A quarter of the sample converges at the same rate.** `settled` tracks the 200,000-deal run round
for round to within 5% at every round and ends at 0.0021 against 0.0020, and `moved` finds the same
0.010 floor. That is the `CRAMPED` finding above repeated at `STANDARD` and across a 4x change
rather than a 15x one: the sweep's size does not set **whether** the loop settles, and a reader
sizing a run by watching `settled` would not be able to tell these two apart.

**It does move the level, by 0.0032.** The quarter sample settles at -1.4359 against -1.4327, a gap
that does not close over the last four rounds because it is not a convergence error -- it is what
50,000 deals can say about a policy's value. The direction and the smallness both match `CRAMPED`,
where a 15x coarser sample moved the level by 0.05. **So the two runs are one loop measured twice
and not two policies**, which is what licenses §7 treating them as rungs on one compute axis rather
than as separate models.

**Round 4 again has no `moved`**, for the same reason and from the same cause: this run was stopped
after round 3 to free the machine and resumed from its artifact.

**`ladder/fidelity.core_hours` does not reproduce these round times, and the gap grows as the
sweep shrinks** -- 1.32x at 200,000 deals a seat, 1.78x at 50,000. A wrong per-deal constant or
contention would scale both alike; a ratio that rises as the sweep gets smaller is the signature
of a **fixed per-round cost the model omits**. Solving the two ten-worker figures for
`a + b * deals` puts `b` near 0.107 s a deal rather than the 0.0921 recorded, and `a` near 1.7
core-hours a round -- far more than 240 CFR steps can account for, so most of it is the serial
work a round does while the workers wait: the prior, the `Compiled` build, `pair_values`, the
blend and a 50 MB save.

**Measured directly (M14, 2026-12-10), and the fit above was half right.** The paragraph above
is a two-point fit across runs taken days apart at different contention, so it was recorded as
indicative. What settles it is timing `alternate`'s own boundaries in one round and differencing
sweeps taken back to back, which cancels the fixed term exactly and cannot be forged by
contention. One round at `STANDARD`, 240 steps, on an otherwise idle machine:

| boundary | | |
| --- | --- | --- |
| 240 CFR iterations | **893.53 s** | `PER_STEP` **3.723 s**, against 0.97 recorded |
| everything else serial | **3.53 s** | prior, `Compiled`, `pair_values`, blend, together |
| sweep, 20,000 to 80,000 deals | 2,100 to 8,486 core-s | `PER_DEAL` **0.1066 s** (slope) |
| window | 320.50 s | **per run**, not per round |

**The per-deal constant was nearly right and the per-step constant was reading the wrong
quantity.** The fit above predicted 0.107 s a deal and measured 0.1066, which is as close as two
methods get. Where it went wrong was the other term: it inferred 1.7 core-hours a round of fixed
cost and read that as "the serial work a round does while the workers wait". **It is not.** A
round's serial part is 897 s and **99.6% of it is the solve** -- the prior, the `Compiled` build,
`pair_values`, the blend and the save come to three and a half seconds between them.

**And the solve's own constant was never unmeasured -- it was the wrong one of two.** `PER_STEP`
carried 0.97 s, which is §4.3b's compiled CFR pass against numpy's 9.2. But a step with a
boundary attached re-solves it against the refreshed belief first, and §4.2b prices that at
`iterate` 0.85 s plus `resolve` 2.28 s plus the running mean, **about 3.2 s** -- a number this
design has carried since §4.2b was written. Measured here at **3.723 s**, 16% above it. So the
missing per-round cost was not a missing term and not an unmeasured one: it was a constant citing
the bare pass where a round's step costs nearly four times as much. **Where two numbers describe
almost the same thing, a cost model will cite the flattering one unless something checks it.**

**Held out against the eight rounds that were never used to fit it.** The constants predict
5,161 s for a 200,000-deal round on ten workers, against rounds nine to sixteen at 4,699 to
6,084 s, mean 5,489 -- **1.06x on the mean and 0.91x on the quietest round**, which brackets the
prediction the way contention should.

**`core_hours` already had the right form, and only the constants were wrong.** The question the
paragraph above left open -- whether to charge the serial part to every idle worker -- answers
itself now that the serial part is known to be the solve: a solve occupies one core, so counting
it once and the sweep per core *is* pricing the model rather than the run, which is what the
function always did. A full-size round prices at **12.09 core-hours** against 10.30 under the old
pair, so §7's figures were understated by 15% alike and no rung's ranking moves.

**Two things the function still does not price.** The window is 320.50 s and belongs to the run,
so a one-round run is understated and a sixteen-round one is not. And a round's core-hours are
**97.9% sweep** while its *wall* on ten workers is only 83% sweep -- so the solve is a rounding
error on what a model costs and a sixth of how long it takes, which are different questions and
only the first is `core_hours`'s.

### 4.3n The boundary is built for a three-card tail, and only `kept == 4` has one

**The window is not parameterised by hand size, and nothing says so.** §4.1a's argument for ending
at ply five is that every leaf is then `(2,1)`, `(1,2)` or `(3,0)` -- at most one seat still
chooses, so the tail is exact given the belief. That is a statement about a **three-card** tail,
and the whole boundary is built around those three shapes: `sweep.tables_of` enumerates
`for held in (1, 2, 3)`, `boundary.Tabulated` carries one store per split and dispatches on
`holds` -- the acting seat's count -- and `units_of` skips any leaf whose mover holds neither one
nor two, swapping the seats for the ones that hold one because such a leaf "poses the same problem
with the seats swapped".

**`holds` identifies the split only when the tail is three cards.** Everywhere else the dispatch
reads a store built for a different problem:

| | tail | every leaf | `holds` | dispatches to | which means | point masses vs the oracle |
| --- | --- | --- | --- | --- | --- | --- |
| `kept=4` | 3 | `(2,1)` | 2 | `store21` | `(2,1)` | **8 of 8** |
| `kept=3` | 2 | `(1,1)` | 1 | `swap21`/`base12` | `(1,2)` | 1 of 8 |
| `kept=2` | 1 | `(1,0)` | 1 | `swap21`/`base12` | `(1,2)` | 0 of 8 |

At `TINY` every leaf takes the `(1,2)` path: the opponent axis is sized for the fifteen two-card
classes while the opponent holds **none**, and the seat swap is applied on a premise that does not
hold. The solve then converges, reports a duality gap near zero and returns values the rules
cannot produce -- `[0,1]` against `[0,0]` comes back at **+28.9** where the enumeration says -3.

**The guard for this exists, is correct in prose and wrong in code.** `boundary.values_at` says
"**A leaf is three cards** (§4.1a), and anything else is not a boundary this knows -- a matrix of
the wrong shape would be read happily by whatever allocated it", and then tests
`sum(held) != size.kept - 1`. That expresses `plies == kept + 1`, not a three-card tail, and the
two agree **only at `kept == 4`** -- so the check passes in precisely the cases it was written to
refuse. It would not have fired anyway: `values_at` is the numpy reference path, and the compiled
`Tabulated` carries no shape check at all.

**Fixed 2026-10-26, and the number is named once.** `jit/sweep.TAIL_CARDS` states the width in
the layer that already encoded it -- `tables_of` enumerated `(1, 2, 3)` as a literal -- and both
the sizing and the guards now read it, so a window that leaves some other tail cannot be sized
for one width and checked against another. `values_at` tests against it instead of `kept - 1`,
and `Tabulated.__init__` tests every leaf **as it reads it**, which is the path that ships and
had no check at all. The three refused cases now say what is wrong rather than failing somewhere
downstream: `kept=3` at four plies and `TINY` at three both report the leaf's shape, and `TINY`
at four plies -- where the window is the whole game and the tail is empty -- reports it too,
where it previously died on a bare `KeyError: 0` three screens away from the cause.

**What the fix does not do is make these sizes work.** It makes them refuse. A `(1,1)` or `(1,0)`
tail is *easier* than `(2,1)` -- nothing branches below it at all -- so a boundary that handled
an empty or forced tail directly would open `TINY` up, and §7 records why that is wanted: it is
the only size small enough for a normal-form oracle over a game with two decisions. That is a
feature to build and not a bug to fix, and it is not built.

**No shipping size is affected.** `MINI`, `CRAMPED`, `NARROW` and `STANDARD` are all `kept=4`, so
every leaf sums to three and the dispatch is sound; `TINY` is the only size in `rules/size.py`
that is not, and it is documented for the sweep rather than for the solve. What the entry records
is that the restriction is real, undeclared, and silent when broken -- the same shape as §4.3m's
dropped limit, found the same way, by pointing an independent enumeration at a size nobody solves.

**Two things found beside it.** `units_of` keys a unit without `node.line` while `Tabulated` adds
it for the `mine == 1` family, so the tabulate writes 1,705 families at `CRAMPED` against the
1,324 the line sweep enumerated, under a docstring promising the table "covers exactly the cells
the tabulate writes". It appears benign -- `line` is the prefix's awards, so the split families
walk the same tails and the sweep already covers them, which is what the `CRAMPED` oracle passing
says -- but it is the opposite of what the docstring claims and it is not what breaks `TINY`,
where the two counts agree exactly and the solve is wrong anyway. Separately, `Tabulated`
construction is **order-dependent**: built twice in one process at `kept=3` the first raises and
the second succeeds, and after a `kept=4` build it raises against a different line count than it
computes standalone. Never observed at `kept=4`; mechanism not established.

### 4.3o What the model says about itself, against what it is paid (M14)

A ladder number says the model plays better than something else. It does not say the model is
right about *what a hand is worth*, and nothing that fits the model would notice if it were not:
the alternation reads an argmax, and an argmax cannot see the absolute level. So the model is
audited against played hands, term by term, which is version_5 §7.4's check and `ladder/audit.py`.

**Four terms and not one total**, because the four fail for different reasons and a wrong total
says only that something is. 50,000 hands of `standard-r08.npz` against itself at nil-nil, read
uncapped through `hand.pegs` and `hand.shows` -- what the model said a hand would pay, what it
paid, and the difference a hand:

| `STANDARD`, 50,000 hands | said | paid | gap | +/- |
| --- | --- | --- | --- | --- |
| pone pegging | -1.3352 | -1.2553 | **+0.0799** | 0.0115 |
| pone own show | 8.0690 | 8.0766 | +0.0077 | 0.0114 |
| pone opponent show | 8.0065 | 8.0107 | +0.0042 | 0.0169 |
| pone crib | 4.6741 | 4.6835 | +0.0094 | 0.0140 |
| pone heels | 0.0000 | -0.1561 | **-0.1561** | 0.0024 |
| dealer pegging | 1.3325 | 1.2553 | **-0.0772** | 0.0115 |
| dealer own show | 8.0059 | 8.0107 | +0.0048 | 0.0116 |
| dealer opponent show | 8.0829 | 8.0766 | -0.0062 | 0.0165 |
| dealer crib | 4.6834 | 4.6835 | +0.0001 | 0.0132 |
| dealer heels | 0.0000 | 0.1561 | **+0.1561** | 0.0024 |

**Both controls pass, which is what licenses reading the rest.** `own_show` is exact given the
keep -- the model averages the cut over the cards the hero cannot see and the driver cuts from the
ones nobody was dealt, which have the same mean -- so its residual is the harness, the seating
join and the orientation, and it is +0.0077 and +0.0048 against errors of 0.0114. And heels, which
the model never claims because it prices from the board *after* the cut (§4.3j), comes back at
0.1561 +/- 0.0024 against the 2 x 4/52 = **0.1538** the rule predicts. A term declared in advance
is a control; the same term discovered afterwards would have been an unexplained bias.

**The two approximations the design spent the most words on cost nothing measurable.** §4.3e's
class-level opponent show is +0.0042 and -0.0062 against errors of 0.017, and §4.3f's first-order
crib reweight -- the correction version_5 priced highest, at 0.186 and 0.522 rating points -- is
+0.0094 and +0.0001 against errors of 0.013. Neither is distinguishable from zero. **This does not
discharge §7's re-measurement**, which is the exhaustive analytic comparison against the converged
policy and resolves finer than played hands can; it is the independent end-to-end statement, and
the two agreeing is worth more than either alone.

**What is left is the pegging, at seven standard errors.** The model says the dealer nets 1.3325
pegging and it nets 1.2553: **the solve overstates the dealer's pegging edge by about 0.077 points
a hand**, and the two seats agree with each other about it to 0.0027 while both being wrong by the
same amount. The term is left whole on purpose -- the lays played are the head's inside the window
and the ply-6 model's past it (§4.1a), so this is the belief's error and the window's truncation
together, and separating them needs a second bot rather than a second tally. **It is the number
§7.1 was missing**: what the window ending at ply five costs is now bounded above by 0.077 points
a hand, measured rather than argued.

**So the reported EV matches what it scores, to within 0.03, once heels is accounted for.** The
pone's total residual is -0.0821 +/- 0.0267 and the dealer's +0.0900 +/- 0.0259, and both are the
heels constant and the pegging gap and nothing else -- the rows sum to the total by construction,
which is why a reader who finds the total out by a tenth can always say which term it came from.

**The audit scales almost perfectly and the sweep does not**, which is worth putting beside
§4.3k's 8.7x on fourteen. A hand costs 413 ms in one process and 414 ms in each of ten, for 41.4 ms
a hand over the run: a worker plays whole hands against its own mounted model and shares nothing,
where a sweep's workers contend. The binding resource is memory instead -- 2.14 GiB resident a
worker, nearly all of it the layout `bot/solved.py` needs to read the head's mixture -- so §6.8's
point that worker count is bounded by memory and not by speed holds here in its original form.

### 4.3p What an outside table says about the crib (M14)

**Every strength number version_6 has is measured against version_5 or against itself.** The
champion ladder, the fidelity grid, the EV audit: all three are inside one project's lineage, and
none of them can see a bias the two versions share. The crib is the one term with a **published**
reference computed by other people from other code -- Schell's discard tables on
cribbageforum.com, blending Hessel's and Bowman's generated tables with Rasmussen's sampled from
human play -- so it is the one term where an outside check exists, and `tools/schell.py` takes it.

**Schell's two tables are policy-conditioned, and that is what makes them useful here.** A crib is
four cards and a starter whichever seat owns it, so under an opponent throwing at random the
"your crib" and "opponent's crib" tables would be *identical*. They differ on all 91 rank pairs:

| their crib minus own crib, over 91 rank pairs | mean | range |
| --- | --- | --- |
| Schell | **+0.987 +/- 0.024** | +0.29 to +1.49 |
| version_6, `standard-r08` | **+1.032 +/- 0.025** | +0.38 to +1.65 |

with a correlation of **0.635** across the pairs. That difference *is* §4.3f's correction measured
by somebody else, and version_6 reproduces its size to within 5%. It is the strongest statement
available that the term is right rather than merely self-consistent.

**Per cell, at 2,000 hero hands a pair and a sampling error of 0.003:**

| arm | mean error | rms | worst |
| --- | --- | --- | --- |
| hero is dealer (own crib) | -0.126 | 0.150 | 0.319 at A-3 |
| hero is pone (their crib) | -0.081 | 0.213 | 0.498 at 8-8 |

against a reference whose own sources disagree with each other by about 0.1 to 0.2 a cell, which
is where the tolerance comes from rather than from a number chosen here.

**The converged policy agrees with the reference far better than the placeholder does**, and that
is the finding no internal measurement could have produced. Both swept to 200,000 deals:

| vs Schell | §4.2's placeholder | `standard-r08` |
| --- | --- | --- |
| own crib | +0.280 (rms 0.303) | **-0.126 (rms 0.150)** |
| their crib | -0.708 (rms 0.724) | **-0.081 (rms 0.213)** |

Two times closer in one chair and three and a half in the other. **The alternation moves the model
toward an externally computed standard**, not merely toward a fixed point of its own dynamics --
which is a different claim from anything §4.6's ladder can make, since a ladder only ever says one
rung beat another.

**The starter-pool exclusion helps rather than hurts, which was worth checking because the
published tables do not make it.** §4.3f's "a keep is not a cut" removes the opponent's four kept
cards from the cut, and Schell's sources cut from the rest of the deck. Turning it off:

| | full | pool exclusion off | the exclusion is worth |
| --- | --- | --- | --- |
| own crib | -0.126 | -0.210 | +0.084 +/- 0.037 |
| their crib | -0.081 | -0.231 | +0.149 +/- 0.064 |

It **raises** the crib value and moves version_6 toward Schell, so without it the disagreement
would be about twice as large. That is the opposite of what the correction's description suggests
and is recorded because the obvious reading is wrong: a policy keeps cards that make its own hand,
which are not the cards that would have helped the crib.

**What this does not say.** The comparison is the crib term and nothing else -- pegging, the show
and play strength have no published table, so none of them is checked here. The residual offset is
a difference between two policies and not an error in either: a crib value is policy-conditioned
by construction, Schell's blends human play, and version_6's is a fictitious-play fixed point.
What is established is that version_6 lands inside the band the reference supports and that the
placeholder does not.

**And a published table is the only outside check available today.** A second one was available
in principle -- play a public bot and read the record -- and it is declined. The public engines
with a reputation for strength are GUI binaries with no programmatic interface, and the one
open-source engine claiming the strongest measured result publishes a benchmark table and no code.
What is left runnable is weaker than `greedy`'s neighbourhood, so the record against it would
restate what the anchor rung already says, and the adapter it needs is a translation layer whose
failures are silent -- `tools/champion.py` documents three of them for a codebase this project
wrote itself. **An external bot is not an external standard unless it is both strong and
reachable, and no public one is both.** Nor is there a corpus to read instead: no public archive
of expert games exists, and the nearest published figure for human error is a count with no point
value behind it and no stated threshold for what counts as an error.

**So the second outside check is a person, and M19 is what makes one possible** (§4.6a). The
operator playing the solver and logging it is the only external standard this project can
actually reach -- which is why M19's capture format is an acceptance clause and not a
convenience. Until then, where the project is checked from outside, it is checked against a
published table.

### 4.3q What boards the model's own play reaches (M14)

**§2.3's occupancy arithmetic is half a product and version_6 carried the borrowed half.** A band
is worth its per-visit gain times how often a game goes there; the gain at `(120, 120)` is
version_5's `+0.13841`, and the occupancy beside it was version_5's too. Occupancy needs no band,
only a policy, so `tools/occupancy.py` reads it off self-play: 2,000 pairs of `standard-r08`
against itself and 20,000 of `greedy`, every hand boundary kept.

**The band is named by `s_pone + s_dealer`, which is version_5 §8.1's induction order**, and entry
rather than visits is the figure the decision wants: a score never decreases, so a band is entered
at most once and the gap read on first entry already contains every board downstream of it.

| band `T` | `standard-r08` entry | `greedy` entry | `r08` visits |
| --- | --- | --- | --- |
| 240 (the corner alone) | 0.200% | 0.175% | 0.002 |
| 239 | 0.300% | 0.460% | 0.003 |
| 231 (version_5's ten diagonals) | **7.90%** | 7.34% | 0.079 |
| 220 | 33.35% | 29.74% | 0.337 |
| 210 | 59.25% | 55.32% | 0.643 |
| 200 | 80.35% | 77.02% | 1.006 |
| 180 | 98.10% | 96.69% | 1.754 |

**Three of version_5's landmarks reproduce, which is what makes the rest of the table credible.**
Its `rem <= 12` share of hand boundaries is 10.5% and this reads **9.72%**; its visits at `T = 180`
are 1.749 against **1.754**; and it names `T = 200` as the first band reaching one visit a game,
which reads **1.006**. None of these was tuned to and all three were measured by other code.

**The corner is worth 0.17 rating points and that settles the corner.** One game in 500 passes
through `(120, 120)` here -- against version_5's one in 672, and `greedy`'s better-determined one
in 571 over 40,000 games, all three consistent -- so `+0.13841` a visit is `+0.00025` a game. At
even, a point of rating is `0.00144` of win rate, so the whole-game effect of solving the corner
exactly is **0.17 Elo**, against a duel floor of `+/- 0.9` at 20,000 pairs. version_5 measured the
same thing from the other side and `band-240` came back at `0.4959 +/- 0.0011`.

**Occupancy is mildly policy-dependent, and in the band's favour.** `standard-r08` enters every
deep band more often than `greedy` -- 3.3 to 3.9 points more at `T` of 200, 210 and 220, which is
4.6 to 5.0 sigma and not noise. **The mechanism is game length and not a different distribution of
boards**: the two arms put the same share of their hand boundaries in the endgame, 9.72% against
9.73%, and `r08` simply plays 9.09 hands a game against 8.71. The cause is measured rather than
inferred: `r08` puts **26.18** points on the board a completed hand against `greedy`'s **27.26**,
which is 3.9% fewer and accounts for the 4.4% longer game. A policy maximising a differential
concedes points it does not have to, where one maximising its own total has no term for them.
The effect is real and it is small: it moves the bound below by a tenth of
its own value, not by an order of magnitude.

**What this bounds.** Taking the corner's per-visit gain as if it held across a whole band -- it
does not, and version_5 measured `(100, 120)` at **exactly 0.0000 with zero discordant deals**,
because the dealer needs one point and takes it whatever either seat does -- entry times
`0.13841` caps `T = 231` at **7.6 Elo** for the twenty-four days version_5 §16.3 costs it, and
caps the *entire lattice* at 96 Elo. The true figures are far under both, because the gain is
large only where the position is contested and the objective diverges, and that is a thin region
inside any band wide enough to be entered often.

So the occupancy side of §7's band question is answered and it did not need a band to answer it:
**no threshold this project could afford buys enough visits for a per-visit gain of any plausible
size to clear the ladder's floor.** What stays open is the gain's decay away from the corner,
which only a band can measure, and §2.3's conclusion stands for version_6's own policy rather
than by inheritance.

### 4.3r The board loop runs on an edge budget, and the edge is played rather than inferred (M15)

**The order is forced and the stopping rule is not.** A hand pays at least a point, so sweeping
`s_h + s_v` downwards reaches a board only once its successors are solved -- §5.6's argument,
already carried by `ladder/lattice.py`. That fixes the direction: the loop starts at `(120, 120)`
and walks towards nil-nil, which is also the direction the edge shrinks in, since §4.3j is the
statement that a board-blind model is nearly right at a standing start and §4.6a's cut rests on
the same thing. **The loop therefore spends its first compute where the answer is largest**, which
is the property that makes a budget on the edge possible at all.

**One round a board**, not eight. §4.2e is why: at nil-nil no two `STANDARD` models can be more
than about 2.8 Elo apart whatever the alternation does to them, so rounds buy less than boards do.
That ceiling was derived at nil-nil and a near-target board has a sharper belief, so the loop
**records `epsilon` per seat per board rather than assuming it transfers**. It is a convergence
diagnostic and not the acceptance clause: it says whether 2,000 steps was enough at this board,
which is a question about the solve, where the edge is a question about the model.

**The budget is an edge, not a board count.** The loop stops when the win-rate-optimised model's
edge over the EV model, from the board, falls below **1%**: `2p - 1 = 0.01`, a score of 0.505,
**3.5 rating points**. A board count has to be guessed before the thing it is guessing about is
known; this is read off the quantity the milestone exists to produce, and it lands wherever the
answer actually is.

**The threshold is the size of what is left, not a round number.** The gaps this design still
carries cluster tightly: `epsilon` at 2,000 steps is worth 2.7 Elo and the whole alternation axis
is capped at 2.8 (§4.2e), eight rounds over one bought 4 to 5 (§7), and §4.3q's band is 7.6. Finer
than that and the loop would be resolving below anything it could act on; coarser and it would not
separate any two of them. **3.5 rating points is the grain the remaining questions are asked at**,
and the things that sit under it are the ones already decided against -- the crib reweight at 0.19
to 0.52 (§4.3f), §4.3q's corner at 0.17, rounds nine to sixteen at `0.0 +/- 0.42` (§4.3k).

**And it is the grain the ladder can confirm at.** A paired score's error is
`0.5 * sqrt(p_decisive / pairs)`, which reproduces both logged edges exactly: `+/- 0.45` rating
points at 3.4% decisive and `+/- 0.93` at 14.3%, on 20,000 pairs each. Confirming a 3.5-point edge
at two sigma takes 1,300 pairs at the first rate and 5,600 at the second, and a game from a
near-target board is short. **So a board the loop declines to solve is a claim an affordable duel
can check** -- the direct confirmation §4.6 asks for at a thin edge, and the discipline §7's
withdrawn grid did not have.

**It is not the same quantity M15 already owes, and that was written here as though it were.**
The claim was that the win rate between the two from a position *is* the EV model's
exploitability at that board, so the stopping rule came free with the acceptance clause. It is
wrong twice over. `Compiled.exploitability` best-responds **inside the window with the root prior
held**, and the root prior is the discard policy -- so it sees how much better the EV model could
play the keeps it already chose, and cannot see a board-aware discard at all. And the responder
it builds is an unconstrained oracle rather than a model anybody can train, so what comes back
bounds the gap rather than measuring it.

**Measured, it would have stopped the loop at its first board.** At `(120, 120)` and 2,000
steps, `epsilon` is `0.00026` for the pone and `0.00034` for the dealer -- a quarter of a rating
point, fifteen times under the threshold, from a model nobody claims is optimal there. What that
number says is that the EV model's *play* is nearly the best play of its own keeps at a board
where one point ends the game, which is believable and is not the question. A rule reading it
would have declined the whole surface before buying one board of it.

**So the budget's quantity is the head-to-head edge, and it is read after the shell is trained.**
Train the shell, serve each of its boards against the EV model from that board, and walk to the
next shell while any board in the current one takes 1% for either seat. **The loop therefore
walks while `max(pone, dealer) >= 0.005` at any board in the shell, where each is that seat's
measured score over a half, and stops only when no seat at any board clears it.**

**The walk's own direction is what makes that playable.** A hand pays at least a point, so a
board only ever moves to a higher total -- which means every successor a board-aware seat meets
has already been trained by the time the shell below it is read. `driver.play_game` and
`pairs.observe` both take a board already. The descending order was forced by the DAG; that it
also makes the stopping rule measurable is the property the rule now rests on.

**The measurement is cheap beside the training it gates, and it cannot precede it.** A game from
a near-target board is a hand or two, so 5,600 pairs is on the order of eleven thousand hands --
under an hour of one core against the 13.91 a board's round costs (§8.2). What is gone is the
cheap map: the edge cannot be read before the model exists, so there is no surface to price
before deciding whether to build a shell. **A shell is built, then read, then the next is
decided**, and the compute that reads it is a rounding error on the compute that earned it.

**Max over the seats, not their sum.** A board-aware model is two policies and the loop is
deciding whether either is worth building, so a seat that gains nothing cannot pay for a seat
that gains 1% by halving their mean. That the two seats of this game are far apart is not an
assumption: §4.2e measured `epsilon` at **5.3x** between them at 2,000 steps, in a different
quantity but over the same asymmetry, and a pooled rule would be at its least trustworthy exactly
where that ratio is largest. A sum rule stopping at `pone + dealer < 0.01` admits one seat still
taking 0.0084 -- **5.9 rating points** -- while the max rule is 1.68x stricter at that ratio.

**`W_blind`'s sampling error cannot reach the first shells, and that is structural rather than
lucky.** The surface is sampled, so it carries an error bar -- 0.0011 at `(120, 120)` over
192,000 hands, a fifth of the threshold, confirmed to within 8% by a 400-draw block bootstrap.
But a board near the target never reads the uncertain part of it. Every hand pays at least a
point, so at needs of `(1, 1)` every line is cut on its first award and the objective is the
saturated 1 and 0 of who crossed first, which no sample can get wrong. The share of hands ending
with neither seat across is `0.00000` through five shells down, `0.00034` at nine, `0.0084` at
fourteen and `0.065` at nineteen. Four solves at `(120, 120)` -- under two independent
192,000-hand surfaces and two independent 96,000-hand halves -- returned `epsilon` identical to
five decimals and the same root value, which is that argument arriving as a measurement.

**None of this is a new module, and the functionality is what has to exist rather than the file.**
The shell walk is the board half of version_5's `loop.py` and belongs one level up from
`alternate`'s round, in the module that already owns the round. The surface a board reads where
the loop has not been is what `ladder/lattice.py` already solves for every board at once. The
edge is a paired duel from a board, which `ladder/pairs.py` already plays and `driver.play_game`
already takes a board for. `model/` may not import `ladder/` (§4.5) and does not need to:
`alternate` already takes the table as an argument, so `W` crosses as data and not as a
dependency, and the duel lives in the driver that may import both. **A `surface.py` would be a
second home for the round loop and a `bootstrap.py` a second copy of the lattice** -- §4.5's
rules 7 and 6.

**The serving half is built, and it was the first thing M15 built rather than the last**, since
without it the stopping rule cannot be read at any board. `bot/solved.py` now serves either
reading and chooses by what the artifact carries: a model with an objective prices its splits
with `discard.value_under` and reads its tail with `ply6.below_under`, and one without uses
`value_of` and the differential. There is one `throws` and one `lays` either way, because the
objective is an argument to the pricing and not a second path through it. `Boarded` is the field
-- a model per board where the walk has been, the EV model everywhere else -- dispatching on
`state.scores`, which is public and so costs the serving rule nothing (§6.1).

**One table serves every board, and only the boundary's is shifted.** `discard.value_under`
walks from the real scores and `ply6.below_under` stops at the target, so both index `W` at the
board itself; the window-relative table §4.3b describes is the solver's alone, and the two are
the same object only at nil-nil. `ladder/lattice.objective` builds both from one surface and
reads it as **next hand's dealer**, because the deal alternates. That is the one place a sign
error here would pass unnoticed -- both readings are plausible numbers near a half, and on the
measured surface they are 0.5617 and 0.4383 -- so it is pinned by a test that asserts the wrong
one is far away rather than that the right one is close.

**A spread is 310 MiB at nil-nil and shrinks toward the target, which is M17's question
arriving early.** It is a CSR over 1,820 x 1,820 pairs of deals against a whole EV artifact of 48
MiB, and what varies between boards is how many boards a deal leaves behind: 14.9 under the EV
model, where no line is ever cut (§4.3j), against **3.17 at `(120, 120)`**, where every line is
cut on its first award and all a hand can still say is who crossed. So a board model is not one
size, and the figure that was carried onto the walk was the one measured at the end of the board
it does not start from:

| needs | boards a deal | against nil-nil | packed |
| --- | --- | --- | --- |
| (1, 1) | 3.17 | 0.281 | 85 MiB |
| (3, 3) | 7.02 | 0.623 | 158 MiB |
| (4, 4) | 8.46 | 0.751 | 186 MiB |
| (5, 5) | 9.72 | 0.863 | 210 MiB |
| (7, 7) | 10.84 | 0.963 | 231 MiB |
| (9, 9) | 11.12 | 0.987 | 236 MiB |
| (61, 61) | 11.25 | 0.999 | 239 MiB |
| (121, 121) | 11.27 | 1.000 | 239 MiB |

**The collapse is over by the tenth shell, which is where the walk plausibly stops.** A board
model there is already 93% the size of one at nil-nil, so fifty-five of them come to about
fifteen gigabytes against the nineteen a flat 310 MiB would have predicted -- a fifth off, and
not the order of magnitude the first shell suggests. The `indptr` is the floor and does not move:
one `int64` a deal pair is 25 MiB however concentrated the play is.

**The lopsided boards are cheaper than the balanced one in the same shell.** `(1, 9)` leaves 7.32
boards a deal against `(5, 5)`'s 9.72 at the same needs total, because a seat needing one point
cuts a line whatever the other seat needs. So a shell's cost is its boards priced one at a time
and not its count times a per-shell figure.

**The levels are measured low and the ratios are what to trust.** These are read at 24 solve
steps, where nil-nil gives 11.27 boards a deal against §4.3j's 14.9 from a converged average
strategy -- an average mixes across iterates and has wider support than any early one, so the
absolute figures want scaling by about 1.32 and the column that survives unscaled is the third.

Residency over a long walk is a budget rather than an afterthought, which is why `Boarded` holds
models and not paths: what stays mounted belongs to the run that knows how deep it has gone,
exactly as `tools/rate.py` already decides for its rungs.

**And it is the solve that makes the spread unavoidable.** `pair_spread` reads a solved
`Compiled`, so a server cannot rebuild one at mount time without redoing the 2,000 steps that
produced it -- which is why it is persisted rather than derived, and why `model/fitted.py`
refuses to build a model carrying an objective and no spread. A board model reaching a bot
without one would fall through to `value_of` and play the EV model under another name, which no
later measurement could tell from the real thing.

**The training half is built, and the board now reaches the boundary** (`model/alternate.py`).
A round under an objective takes two readings of one surface and both are required: `table` is
the absolute one, indexed by the real scores, which the sweep prices a keep with, and `shifted`
is the window-relative one the boundary cuts its lines on. **`alternate` restates onto the
second itself**, which was the one step a caller used to have to remember. Forgetting it was the
worst kind of defect this design can hold -- a round given a board but left on a standing start's
boundary sweeps its discard at the board and solves its play at nil-nil, every array comes out
the right shape, the artifact saves, and the model merely under-performs. That is
indistinguishable from a board where the EV model was already close to right, which is the
measurement the whole walk exists to make. It is refused at the top now, before the minutes, and
`tests/model/test_alternate.py` pins the refusal; the test that first exercised the curved
objective had itself been running the hazard, and passing.

**A board model opens from the EV model's policy, which `resume` could not express.** Both start
an alternation somewhere other than `best_show_keeper` and they weight it oppositely. `opening`
carries no rounds with it, so a single round blends at `1 / 1` and the opening supplies only the
prior that round's play is solved against before its own sweep replaces it entirely. `resume`
carries every round there was, so opening a board at a converged eight-round model that way would
give the board-aware sweep **one ninth** of the say and leave the rest at a policy that never saw
the board -- and the board would then lose its duel for a reason that has nothing to do with the
board. The two are mutually exclusive rather than two spellings of one thing.

**One round a board, because that is what the budget was built on.** §4.3r's 45 boards at 626
core-hours is §4.2e's 13.91 a round once each. More rounds re-solve the play against the
board-aware prior rather than the EV one and are better; they are also linear in a figure already
measured in days, so the count is an argument and the default is the one the table assumes.

**`tools/board.py` walks the shells and is resumable at board granularity**, which is the grain
interruptions happen at. A board whose artifact is written is skipped, so a stopped walk restarts
with the same command. Boards are trained serially and the sweep takes the ten cores: a board
peaks near 11.6 GiB before its workers take a copy of the spread apiece, so **memory binds and
not cores**, and two boards at once would not fit where ten shards of one do. The shell is still
walked in order because the duel needs every successor of a board trained before that board is
fielded, and `tests/test_board.py` pins that the shells partition the board exactly once and that
every award moves a game to a shell already walked.

**The walk starts on `W_blind` and the first shells cannot tell it from `W_aware`.** M15's phase
0 established that at needs `(1, 1)` every line is cut on its first award, so only `W`'s
saturated cells are ever read and four independent surfaces returned bit-identical epsilons and
root values. Where the interior starts to matter is deeper than the first shells, and a refreshed
surface arrives at `tools/board.py` as the same `--surface` argument -- so the loop closing on
itself is a later argument to one function and not a second path.

**The duel is built, and it decides two things: how many rounds a board trains and how deep the
walk goes** (`tools/board.py`, `ladder/pairs.seated`). The first STANDARD board changed the plan
for the first. `(120, 120)` after one round read pone **+0.0722 +/- 0.0039** and dealer +0.0109
against the EV model -- a pone edge fourteen times `EDGE` -- and a gain that size after one round of
an alternation is not evidence that the alternation is done there. So **a board trains round after
round while each round beats the one before it by `EDGE` in either seat**, round one's "before"
being the EV model, and `--rounds` is a cap whose default is none. The model fielded from a board is
its last round, the one that fell short included: the rule decides whether the next round is worth
buying, and a round that gained under `EDGE` is still one more round of the averaged alternation.
The rule is not read before round three (`--min-rounds`, §4.6b: rounds one to three swing).

**A seat that regresses does not stop a round that the other seat paid for, and the EV model does
not pick the round fielded.** The target is the converged board policy, not the one that takes the
most from the EV model, so a round-over-round gain in either seat is evidence the alternation is
still moving toward it, and choosing the round that reads best against the EV model would select
for exploiting one opponent. `(120, 120)` is the case that tested it. The dealer's discard
oscillates while the pone's converges:

| reading | pone | dealer | `settled` |
| --- | --- | --- | --- |
| r01 vs EV | +0.0722 +/- 0.0039 | +0.0109 +/- 0.0039 | 0.83 |
| r02 vs r01 | +0.0112 +/- 0.0033 | **-0.0500** +/- 0.0037 | 0.46 |
| r03 vs r02 | +0.0054 +/- 0.0027 | **+0.1456** +/- 0.0036 | 0.22 |

Round two lost 0.05 from the dealer's seat and trained on, because the pone's seat gained 0.011.
The `1 / t` blend is what is expected to damp the dealer's swing, and `settled` falling by half a
round is that happening.

**Every reading isolates one board.** Both chairs field every settled board's final model and
differ only at the board being read -- round `r` against round `r - 1` while it trains, its final
round against the EV model once it has settled. Fielding the EV model everywhere in the base chair,
as the first version did, puts a successor's gain into every board above it: the corner's pone edge
reaches each game that passes through `(120, 120)`, so every board in the next shells would read as
gaining and buy a second round to find out it was not. A missing successor is still refused rather
than fielded as the EV model. **The descent is unchanged in form**: once a shell's boards have
settled, the walk descends while `max(pone, dealer) >= 0.005` at any of them against the EV model,
and `--shells` is a cap whose default is none.

**A seat's reading needs a third game a deck, because a pair cannot split itself by seat.** Both
arms change who sits where at once, so each deck is also played with the EV model in both chairs,
and since chairs are seeded by where they sit, the arm where the board-aware model deals differs
from that game in the dealer's policy alone and the arm where it waits in the pone's alone. A
seat's reading is its win less the EV model's win from the same chair on the same deck, carried as
`0.5 + diff / 2` so it is an ordinary `Observation` with its own empirical error. **That
differences out the board's lean**, which near the target is large -- the dealer wins most of
`(120, 120)` whoever deals -- and a raw per-seat win rate would report it as the model. Nothing the
pair measured is lost: its share is `pone + dealer - 0.5` on every deck, which
`tests/ladder/test_pairs.py` pins exactly, and a field that covers no board reads `0.5` on every
deck for both seats, which is the control. The third game makes a deck cost 1.5 pairs.

**It forks rather than spawns, because the field is every board model the walk has written.** A
spawned worker would load all of them; mounted once in the parent, the arrays are pages nobody
writes and ten workers cost one field. Readings are written a reading at a time beside the models
-- `<name>-gain.npz` against the round before, `<name>-vs-r00.npz` against the EV model where a
board trained more than one round -- and read back on resume, so a stopped walk resumes its
duel at the grain it resumes its training. The default is 5,600 pairs a reading, the larger of
§4.3r's two figures, because the decisive rate from a near-target board is not known until it is
played. A reading costs about 12 minutes against a round's 3.2 hours, so isolating each round
costs a rounding error and a second round bought for the wrong reason costs a board.

**Two surfaces, and neither of them is the edge.** `W_blind` is what the EV model is worth from
every board, and `ladder/lattice.py` solves it exactly from one board-blind sample -- every board
at once, nothing per board, **10.7 core-hours for 192,000 hands**, and half what a matchup costs
because a self-play sample carries the pone's awards on one axis and the dealer's on the other
and so feeds both seatings exactly. `W_aware` is the loop's own output and exists only where the
loop has been, which is a second thing the descending walk buys: a board's objective reads its
successors, and they are trained before it is.

**Differencing the two would measure nothing.** Each is a model's value against *itself*, which
reports the board's asymmetry rather than the model's strength -- `W_blind` reads `0.3871` at
`(120, 120)` because the dealer is favoured when one point ends it, and a board-aware model
playing itself would read nearly the same. The edge is one model against the other, which is a
third quantity, and it is played.

**Any seat, any board, and the maximum over both.** The edge falls towards nil-nil but it is
monotone in neither axis: the shell at 120 holds `(60, 60)`, where the game is live, and
`(120, 0)`, where it is effectively over, and the seats differ by 5.3x on top of that. Most of a
shell is lopsided and nearly decided, so a mean over either axis stops the loop early for a reason
that has nothing to do with the model. **While a 1% edge exists anywhere in the shell for either
seat, the next shell is worth walking.**

A shell here is the set of boards with one `s_h + s_v`, and is not §6's *band* -- that is M16's
handful of board-specific models, and the two words are kept apart because the loop walks many
shells to decide how few bands are worth building.

**The whole shell is solved and no representative is sampled from it.** At the depth this loop
plausibly stops the choice is not worth what it complicates: nine shells down is 45 boards and ten
is 55, so a sampling scheme buys a fifth of one shell and costs a selection rule, a transfer
argument carried inside the training loop, and a second way for the frontier to be wrong.
**Solving all of them is slower on the wall and simpler to reason about**, and simplicity is the
thing worth buying in the one part of M15 with no prior art in this project.

| shells down | lowest total | boards | core-hours | days on ten cores |
| --- | --- | --- | --- | --- |
| 9 | 232 | 45 | 626 | 2.6 |
| 10 | 231 | 55 | 765 | 3.2 |
| 11 | 230 | 66 | 918 | 3.8 |
| 15 | 226 | 120 | 1,669 | 7.0 |
| 21 | 220 | 231 | 3,213 | 13.4 |
| 41 | 200 | 861 | 11,977 | 49.9 |

**The walk runs unbounded, and the edge rule is its only stop.** Shells grow linearly, so it is
three days at ten of them and seven weeks at forty-one, and which of those it turns out to be
cannot be known until the map is read. That is accepted rather than capped: while a board-aware
model is still taking 1% somewhere in the shell, the shell below it is worth walking, and a run
that takes weeks in the background is a price worth paying for a gain that is still visible. **A
compute ceiling would stop the loop for a reason unrelated to the model**, which is the thing the
edge budget was chosen over a board count to avoid.

**So the weight moves onto resumability, and that is a requirement rather than a nicety.** A run
of this length will be interrupted, and a restart from zero is not an annoyance at seven weeks but
a month. M5's checkpoints and artifact digests are the mechanism and this is the first thing to
lean on them at a scale where they have to hold. **Each shell is committed before the next
begins**, so the frontier at any moment is a result and not a partial one, and §4.3r's three
statistics are written per shell rather than at the end. The loop can then be stopped by a person
on the evidence, which is the only reason to stop it that means anything.

**The transfer measurement is code-complete before training starts.** It asks what a model solved
at one board is worth played at another -- that model's tables under the second board's objective,
an evaluation rather than a solve, so it costs what one edge pass costs. This is the measurement
§6's "twelve boards or fewer" has always needed and never had: **band size read off data instead
of asserted.** The loop does not consume it and M16 does, so building it first is sequencing
rather than scope -- but a measurement retrofitted onto a finished run gets shaped by that run,
which is §4.6a's argument about the log format in a different place.

**The arithmetic that decides whether an edge budget is affordable at all**, at §4.2e's 13.91
core-hours a round:

| stop at total | boards | core-hours | days on ten cores |
| --- | --- | --- | --- |
| 235 | 21 | 292 | 1.2 |
| 230 | 66 | 918 | 3.8 |
| 225 | 136 | 1,892 | 7.9 |
| 220 | 231 | 3,213 | 13.4 |
| 200 | 861 | 11,977 | 49.9 |
| every board | 14,641 | 203,656 | 849 |

The last row is version_5's 6,300 days restated on this machine, and is why §6 says twelve boards
rather than all of them. **Shells grow linearly and the cost grows quadratically**, so where the
1% contour sits is the whole question: it is the difference between a day and two months, and
nothing in the design predicts it.

**So the contour is mapped before any board is solved.** A board's best-response edge needs
`W_blind`, which is free, a `restate` onto that board's objective, which §4.3c put at seconds
rather than minutes because the line stores do not move, and two passes. That is a sweep of the
whole surface for a fraction of one board's solve, and it answers the only question that can
invalidate the plan. §4.3f gated an expensive run on a cheap re-measurement for the same reason,
and §7's withdrawn fidelity grid is what happens when a run is sized before its resolution is
known. **Price one board's edge pass, then map the surface, then solve.**

**A board's prior is the board above it.** The loop arrives with every successor already fitted,
and those are the nearest thing to it that exists -- a far better start than nil-nil, and the
reason one round a board is a plausible budget rather than an optimistic one. It is also the
second claim the map can check before the loop commits to it.

**What the stop has to record, because the decision at it is deliberately left open.** Whether the
next block goes to a second round over the endgame boards, to continuing down the shells, or to
nothing is a judgement, and it wants three things on the table: `epsilon` per seat per board, so
§4.2e's ceiling can be re-derived where the belief is sharp instead of assumed; the edge against
the total, so the tail below the contour is extrapolated rather than guessed; and the cumulative
edge already recovered, so what another block would buy is comparable with what the last one did.

### 4.4 The play axis stays coarse

The head's play axis stays at the rank multiset, `C(16, 4) = 1,820`, rather than expanding to
version_5 §6.3's `(ranks, is_flush, jack suits)`. That 3,485-class quotient is built and is exact
for the **show**, and it stays.

What is declined is version_5 §10.1's "The play cannot see a suit, so it cannot infer a flush": a
real player watches the suits go down and revises what the opponent can still hold, which changes
what their show is worth. No suit is scored during the play, so this is about inference and not
about flush weighting. version_5 §10.1 prices the expansion at about **3.6x** -- 1.9x per axis, and
the head is quadratic in the axis -- which is why §1's first goal comes first.

### 4.4a Hard constraints shrink the belief, and that is a memory decision

What the play proves about a holding is used to **shrink the state the belief occupies**, not merely
to zero a term in it. A seat that declined to play at count `c` holds no card of value
`limit - c` or less, and holds none for the rest of the hand because cards do not reappear. That is
a proof, not an inference, and it is worth paying for: version_5 §6.8 records that **worker count is
bounded by memory rather than by speed**, so an indirection bought with bytes is on the right side
of this project's binding constraint.

**The class keeps its global index; the node carries a projection.** Narrowing the index itself
would make the index space a function of public history, so a class would have a different name at
every node and §6.6's DAG could no longer share a value between nodes reached two ways. Instead the
ladder's index stays global and dense, and a node holds a compact list of the admissible indices,
with `reach` and `value` sized to that list.

**The support is one scalar per seat**, the largest `limit - count` at which that seat declined to
play. So there are about ten distinct supports per seat rather than one per node, the projections
are built once and shared, and a node stores which it uses.

This is a change in what is done with a mask that already exists. version_5's `head.py` builds
"whether each holding has any card that fits under the limit -- the go mask" and multiplies reach by
it; the same indicator compacted instead of multiplied is the saving.

**Guards, because getting this wrong is silent.** A support that is too tight drops probability mass
and returns values that are merely wrong, which §3.7 lists among the failures nothing reports. So:
compacting and then expanding is the identity, and mass is preserved across the projection, both
checked rather than argued. The admissibility test is the same `play.fits` the kernel uses, not a
second copy of it -- a second copy here is the next `binomials`. And a seat holding cards cannot
decline while `count <= limit - biggest`, so a floor raised there is a bug; `biggest` is the largest
card value in the deck and not the court rank, which version_5 records as a distinction it got wrong
once and which only shows at reduced sizes.

**None of this changes the algorithm.** The game, the objective and the fixed point are version_5's.
What the floors and the compaction change is the cost of evaluating the same quantity, by dropping
holdings the play has already ruled out instead of carrying them as zeros. §6's replication
criterion binds unchanged: the brute-forced solutions come back exactly.

**version_5 already carries the constraint; what it does not do is stop paying for it.** Its reach
pass masks both seats at a go edge --

```
stuck = ~acting_can[index]
for edge, mask in ((node.pass_to, other_can[index]), (node.reset_to, ~other_can[index])):
    reach[edge][mine]   += here[mine] * stuck
    reach[edge][theirs] += here[theirs] * mask
```

-- and reach only multiplies and accumulates afterwards, so those zeros **propagate through the
reset**. The proof is not lost at a reset; it is held in the reach's zero pattern rather than in the
node key, which is why clearing the one-bit `said_go` costs nothing. What is wasted is storage: the
arrays stay full length with zeros in them.

**So compacting is a strict saving and nothing splits.** The node keeps its identity, the support is
the union over the paths reaching it, and `reach` and `value` are sized to that union. No node that
version_5 merged needs to come apart.

A tighter support is available by putting the floor in the node key, so each path gets its own
rather than the union -- at the cost of splitting nodes that version_5 merged, in a window already
42,545 nodes at ply 4 and 752,070 at ply 5. **That variant is not taken**: the union support is free
and the tighter one is not, and nothing has shown the difference is worth a larger DAG.

**Where a floor is still worth carrying** is the solvers that *enumerate* holdings instead of
propagating reach -- §4.1's explicit ply-6 walk, and any sampler. There is no reach vector to hold
zeros, so the floor shrinks the set before it is enumerated rather than after. That is what
`jit/play.py`'s `FLOOR_PONE` and `FLOOR_DEALER` are for, and `decline` is their only writer.

**Built at M9 in `model/window.py` and `model/head.py`**, and the per-node rows below are reproduced
by `head.saving` to the digit. The support is checked against an exhaustive walk over every pair of
holdings at `CRAMPED` -- the reduced size added for this, where a tenth of the window's nodes carry
a go edge -- and found to contain every holding the play can reach. At that size it is not merely a
superset but exactly the reachable projection, which is more than the union support promises and is
not relied on.

**Measured. A cell is one `(pone holding, dealer holding)` pair at one public node** -- the matrix a
node carries, `1,820 x 1,820` at the root and shrinking to `455`, `91`, `13`, `1` per axis as cards
are laid. Summing the leaves gives 306,954,193, which is the boundary version_5 allocates.
Propagating the admissibility mask forward exactly as `head` propagates reach, and unioning where a
node is reached twice:

| `STANDARD` | cells kept | saved |
| --- | --- | --- |
| ply 4, per window node | 352,616,691 of 516,546,303 | **31.7%** |
| ply 4, per `Unit` | 178,402,441 of 199,846,556 | **10.7%** |
| ply 5, per window node | 730,222,432 of 1,588,975,570 | **54.0%** |
| ply 5, per `Unit`, over 89.6% of cells | 167,212,003 of 209,626,417 | **20.2%** |

**It pays better deeper**, which is the whole shape of the result: 100% kept at depths 0 to 2 where
no go is possible, then 62.1% at depth 3, 43.6% at depth 4 and 41.1% at depth 5. Counts climb, gos
get more frequent, the proof gets stronger.

The last two figures are from the **five-ply** build, and the depth-4 layer is not the same set of
nodes in the two: 38,485 nodes at four plies and 75,589 at five. A leaf emits no go edges, so the
nodes a go reaches without laying a card -- same `laid`, different count and `said_go` -- exist only
where that depth is interior. They are the most constrained nodes at their depth, which is why the
four-ply leaf layer reads 66.4% and the five-ply interior layer reads 43.6%. Comparing a depth
across builds compares two populations.

**`Unit` dedupe and support compaction are substitutes, not complements.** At ply 4, against
306,954,193 raw leaf cells: dedupe alone saves 34.9%, supports alone save 33.6%, both together save
only 41.9%. They remove largely the same redundancy, because merging leaves that share a
continuation unions their supports and washes the constraint out. **So on top of the dedupe
version_5 already does, this is worth about 11% at the seam and 20% at ply 5** -- real, and nothing
like the per-node figures suggest.

**Compaction buys least where the matrices are largest.** The 183 nodes at depths 0 to 2 hold
49,064,925 cells, 9.5% of the ply-4 total, and not one of them can be compacted because no go has
happened yet. That is why the axis ratio (63.1%) and the cell ratio (68.3%) do not stand in the
square relation uniform supports would give: a handful of enormous unconstrained matrices drag the
aggregate toward 1. For peak memory that is the wrong shape; for the boundary it is the right one,
since the leaves are both the large object and the compactable end.

**A trade version_5 never faced**, left open: dedupe less and compact more. A unit grouping that
kept leaves with different go-histories apart would preserve tighter supports. The per-node figures,
31.7% and 54.0%, are the ceiling if dedupe were abandoned entirely -- and at ply 4 dedupe alone
already beats that, so the trade is only plausibly worth taking deeper in the hand.

**Cells saved are time saved, because the solve is array-bound.** Timed at the standard size with
the objective stubbed to zero, so the clock is the solver rather than the leaf:

```
42,545 nodes, 516,546,303 cells
2,282 ms/iter    4.42 ns/cell    53.63 us/node
```

against version_5's documented 2.09 s an iteration, which is close enough to say the measurement is
reading the real solver. The interpreter cost is loop machinery and does not depend on array size,
so the 7.38 us a node measured where arrays are tiny carries over and separates the two terms:

| `STANDARD` | | |
| --- | --- | --- |
| interpreter | 42,545 nodes x 7.38 us | **314 ms, 13.8%** |
| array | the remainder | **1,968 ms, 86.2%** |

So a cell saved is about 0.86 of a cell's time saved: roughly **27% off a head iteration**, 11% off
the tail -- which is a per-cell kernel with no node loop, so it converts outright -- and 17% at ply
5.

**And the conversion is a floor rather than an estimate.** True array cost is 3.81 ns a cell at the
standard size against 1.91 ns where the arrays are small: exactly twice, because two gigabytes do
not fit in cache and the passes go memory-bandwidth-bound. Compaction shrinks the arrays, so it buys
locality as well as cell count, and the second effect is not in the 27%.

**The interpreter term is a separate target.** 314 ms an iteration is about fifty minutes of Python
per converged board against a measured 10.3 hours -- too small to matter for compaction, large
enough to be worth vectorising the node loop by depth level, and independent of everything above.

Two caveats on the numbers. The ply-5 unit figure covers 89.6% of cells: 10.4% of units group leaves
whose axis shapes differ, and those are excluded rather than guessed. And this is the **structural**
support only -- zeros a strategy produces are not counted -- so it is a lower bound on achievable
compaction and the honest one for a static allocation.

### 4.5 Enforced rather than documented

Where a rule can be made impossible to break, that is preferred to a rule that has to be reviewed.
version_5 is the argument: the one layering rule it enforced in a linter -- `oracle/` imports
nothing from `model/` -- held for the whole project, and the half of §14.3's table left to intention
drifted far enough that two of its packages were never built at all.

**The layers.** Each may import the ones above it and nothing below.

| layer | may import | holds |
| --- | --- | --- |
| `jit/` | **nothing in this tree** | the rules a solver walks, compiled |
| `rules/` | `jit` | the readable face of them, and `Size` |
| `state/` | `rules` | the solver state and the player state (§6.1) |
| `game/` | `rules`, `state` | a hand, a game, the record |
| `oracle/` | `rules`, `game`, `jit` | the independent reference (§7.1) |
| `store/` | `rules` | artifacts, checkpoints, the process guard |
| `model/` | `jit`, `rules`, `state`, `store` | the solvers, the boundary, the sweep |
| `bot/` | `model`, `store`, `state.player` | served policies, and nothing that trains |
| `ladder/`, `trainer/` | `bot`, `game` | measurement and review |
| `gui/` | `trainer`, `ladder`, `game` | the view, which holds no rule |

**Seven rules, each one a check rather than a convention.**

1. Imports follow the table. A violation fails the build.
2. **`jit/` imports nothing outside `jit/`,** including for a type annotation. A size arrives by
   duck typing: `rules_of` reads `size.suits` and `size.ranks` without importing `Size`. This was
   worth stating because writing the skeleton broke it five times over -- annotating `size: Size`
   is the natural thing to type and it makes the bottom layer depend on a layer above it.
3. **`oracle/` imports nothing from `model/` or `bot/`.** version_5 calls this "the cheapest
   correctness guarantee in the project", and it was the one rule it enforced in a linter and the
   one that held for the whole project.

   **The independence is from the model, not from the rules**, and the table says so by letting the
   oracle reach `jit`. §6.5 leaves no second implementation of the rules to be independent *of* --
   `rules/` converts and calls the kernels -- so routing the oracle through it would add indirection
   without adding a check. version_5's table claimed the stricter form and its own
   `oracle/score.py` broke it on line 29, which is the evidence that the stricter form is not the
   one that gets kept.
4. **`bot/` may import `state.player` and never `state.solver`.** §6.1's invariant stops being a
   property a reviewer checks and becomes a property the import graph has. A served policy that
   cannot name a solver state cannot read the opponent's cards from one.
5. **`gui/` imports no rule.** version_3's one architectural rule, written as a dependency.
6. **A claimed package that is empty is an error.** version_5 listed `sweep/` and `bot/` in its
   table and built neither; their contents went to `model/`, which reached 47% of the source. A
   table is only worth enforcing if it cannot describe packages that do not exist.
7. **Duplication is checked within a package, not only across.** version_5 grew a second
   `binomials` inside `jit/`, where §6.5 is strictest, because two modules could each plausibly own
   the primitives and a third could not tell which to import.

**Rules 3 and 7 pull against each other, and rule 3 wins.** `oracle/` cannot import the model, so
it necessarily restates things the model also knows -- it enumerates holdings as cards where the
ladder enumerates them as classes, and it scores a hand without the kernels. That is not the
duplication rule 7 is for: an oracle that shared code with the thing it validates could not
disagree with it about the shared part, which is the whole reason it exists. **`oracle/` is exempt
from rule 7 and the exemption stops there** -- no other package may claim it, and a symbol the
oracle restates carries a name that says so rather than the model's name.

**The kernel beat its own estimate, and the estimate was wrong in a knowable way.** M7 put the
ceiling at about 9x by summing the component kernels -- `settle`, `can_lay`, `playable_ranks` --
against the Python walk. Measured, `jit/tail.py` runs **27.9x** at ply six and **36.6x** at ply
five. The component sum undercounted because each component was timed *called from Python*, so
every measurement carried a dispatch the compiled walk pays once rather than per call. A
component-sum estimate is a floor on the speedup, not a prediction of it.

**Wired in, the kernel is worth 2.3x and not 27.9x, and the reason is the interesting part.**
Profiling the ply-5 model at `STANDARD` found it spending **77% of its time in `Play.resume` and
`lay`** and 9.5% in the kernel they feed: a wrapper costing eight times the computation. Each of
the 116,742 ply-6 evaluations a cell performs built a fresh `Play` -- three array allocations, an
uncached rules row, a scratch block -- and then `lay` re-derived `legal()` to validate a card the
caller had just chosen from it. Replacing the walk removed the walk's own cost and left that
standing, which is Amdahl arriving on schedule.

**What actually carried the result was folding the belief to its rank classes**, which costs
nothing and is exact. Nothing the play scores reads a suit -- every use of one in `jit/play.py` is
`rank_of` decoding a card -- so two holdings with the same rank multiset are worth the same from
any position, and a two-card belief of 990 holdings is 91 classes. It survives the recursion too:
permuting an opponent's suits leaves the *unseen pool's* rank multiset alone, so every belief built
below carries the same weights. The saving therefore compounds, since the rollout's own beliefs fold
by the same factor.

**This is the `PEGGING` rung of §6.3's quotient ladder, applied to a belief rather than to a stored
key.** The head already carries its private axis as rank multisets and always did; the explicit
models written at M7 and M8 were the one place the project enumerated physical holdings where the
game reads classes. The ladder was built before the models and the models did not use it, which is
the version_5 failure mode -- a correct abstraction that a later component quietly works around --
caught here by profiling rather than by review.

Measured over eight cells, each variant returning the same card and the same value to 1e-12:

| `STANDARD` | ms per ply-5 cell | |
| --- | --- | --- |
| the Python walk over the full belief | 3,150 | |
| the kernel alone | 1,392 | 2.3x |
| the fold alone | 95 | 33.3x |
| **both, which is what is built** | **51** | **62x** |

**The lesson is the ordering.** The kernel was the optimization that had been scoped, estimated and
deferred since M7; the fold was found by profiling and is worth fifteen times more. A cost model
built from the code's structure -- "the minimax is the expensive part" -- pointed at the wrong half,
and only a measurement of where the time went corrected it.

**The wrapper, half fixed.** At 51 ms the shape repeated -- `Play.resume` and `lay` still about 63%
-- and two of the four remaining items were independent of anything the head will change, so they
are taken:

  * **`lay` does not re-derive `legal`.** It rebuilt the whole legal tuple to test one card for
    membership, then scanned the hand again with `np.flatnonzero` to find the slot: three passes
    for two questions. `jit/play.slot_of_card` answers both at once, since finding the slot already
    proves the seat holds the card and the only thing left to ask is `fits`. It is deliberately not
    `slot_of_rank`, which answers a different question -- any card of the rank, for a strategy that
    reads no suit -- and collapsing the two would let `lay` take a card a seat holds a sibling of.
  * **`rules_of` and `Size.value` are cached.** The rules row is one read-only array per size,
    shared because no kernel writes to it; `Size.value` is a table per deck shape, built from
    `value_of`, which stays the only statement of the rule. A rank outside the deck now raises
    rather than indexing the table from the end and returning another rank's value.

| `STANDARD` | before | after |
| --- | --- | --- |
| `Play.resume` + `lay` | 8.05 us | 4.66 us |
| `lay` on a branched copy | 4.29 us | 2.03 us |
| `rules_of` | 0.64 us | 0.11 us |
| `Size.value` | 0.40 us | 0.09 us |
| **a ply-5 cell** | **51 ms** | **36 ms** |

These help the uncompiled path too, so the whole comparison moved: the Python walk over the full
belief fell from 3,150 ms a cell to 2,218 ms.

**The leaf sweep, compiled: 107x.** At `STANDARD`, `jit/sweep.py` computes a whole ply-4 leaf's
91-by-91 matrix in one kernel call, at **21.2 ms** a leaf against 2.26 s through `model/ply5.py`.
The 33,523 `(2, 2)` leaves come to **11.8 minutes** on one core, against a core-day for the
boundary the Python way.

It rests on a measured fact: below a ply-4 leaf there are exactly **two** decisions taken under
uncertainty -- the mover at ply five and the opponent at ply six, each holding two cards -- and
below those every line is forced or fully observed, which `jit/tail.exact_value` already solves. So
the sweep is three passes and no recursion, and the 8,281 cells of a leaf share the strategies that
the per-cell path was re-deriving 8,281 times.

**Two structural assumptions in the first version were wrong, and both were found by comparing
against the Python path rather than by review:**

  * *A reply the count forbids is not a reply.* `kernel.lay` trusts its caller, so an illegal reply
    was laid anyway, scored a position that cannot occur, and won the opponent's argmax -- busting
    the limit looks like a bargain. 360 of 2,184 sampled cells were wrong.
  * *Whether the opponent can answer does not depend only on the lay and its own holding.* If the
    mover's **other** card also cannot be played, a go fires and resets the count, and the opponent
    then leads a fresh series instead of replying to one. That is a different information set,
    because a go is public, and it covers 22.7% of `(lay, class)` pairs.

A third case was missing rather than wrong: a mover holding no legal card at all, which is **18.8%**
of rows. It does not lay, so it never reaches the ply-five decision. The fix is not a fourth shape
-- it passes, and then either the opponent carries on at the same count or neither can play and a go
hands the lead over, and both of those are the same problem with a different seat to act. So the
kernel runs its own pass again at the state they reach, which also keeps the opponent's strategy
there consistent across every holding that arrives at it.

**Both leaf shapes are compiled, through two entry points.** `leaf_matrix` takes the 33,523
`(2, 2)` leaves at 21.2 ms each; `uneven_matrix` takes the 4,962 `(1, 3)` leaves at 39.1 ms. Which
applies is a property of the leaf, so the dispatch happens once per leaf rather than once per cell.
The whole boundary is **15 minutes on one core**, against a core-day for the per-cell path.

The `(1, 3)` shape is not the same problem relabelled. A mover holding three cards faces an opponent
holding one, and one card is no choice -- so **both** decisions are the mover's, the lay and then
what to do when the opponent cannot answer, where in a `(2, 2)` leaf the second belongs to the
opponent. It is also slower per leaf than the larger `(2, 2)` matrix, because a three-rank holding
widens the first decision while the 455-by-13 matrix narrows nothing below it.

**A `(1, 3)` leaf always has the three-card seat to act**, which is worth recording because it makes
one coded shape unreachable from the window: a seat lays three in a row only while the other is
stuck, and the turn returns to it when it can play again. The one-card mover is still built and
still needed -- the play reaches it *below* a leaf, whenever a three-card mover passes and the
opponent carries on. 37.8% of `(1, 3)` rows strand their mover that way.

**`model/boundary.py` is the seam**: it reads a window node, picks the kernel its shape calls for,
and returns the matrix in the head's frame. The kernels answer in the mover's frame, because that is
the frame the play is in, so a leaf whose node is the dealer's comes back transposed; values stay
the pone's differential and only the axes move. The whole boundary is **14.8 minutes on one core**
and 306,954,193 values, which is 0.57 GiB at `int16` -- the range measured over 1.7M sampled cells
is −29 to 18, so `int8` would fit at 0.29 GiB but has not been checked exhaustively.

**A leaf node's `turn` is the nominal turn and not who moves.** The window alternates the turn on
every lay and models a pass as an *edge*, and a leaf has no edges because the tail takes over there.
So every `(2, 2)` leaf node reads `turn == 0` while the dealer may still open ply five -- pone
`TC 7C KC QC` against dealer `JD AD AH AS` plays ten, jack, seven, ace to a count of 28, where the
pone holds two tens, passes, and the dealer leads. That is not an orientation question; it is the
kernel's stranded-row path, and conflating the two would have made a wrong claim about which leaves
need the transpose.

**Checked against `model/ply5.py` cell for cell with the same weights on both sides**, which is the
only way the question is well posed, over count bands chosen to reach each shape and under weights
that are not uniform -- uniform ones hide a mix-up of the two belief axes, which are read in the
same loop. 10,192 cells across 14 leaves agree exactly. The chain of trust runs down from there:
`model/ply5.py` and `model/ply6.py` are checked against `oracle/` exhaustively at the reduced sizes,
and the sweep is checked against them at the standard one. The sweep itself is not run at a reduced
size, because it deals the mover suits from the bottom and the opponent from the top and needs four
of them to keep two two-card hands apart.

**The two remaining wrapper items are held because their signature is about to change, not because
they are small.**
Sweeping a whole belief inside one kernel call, and having `deck_belief` enumerate rank classes
rather than building 990 holdings for the fold to merge, are both shaped around *what a belief is*.
§4.2 makes that pluggable, and when the head exists the tail stops calling `deck_belief` at all --
CFR hands it a reach-weighted vector over the 91 classes, already folded. Optimizing a call pattern
days before it changes is version_5's sweep/bot drift, which §5 lists for this reason.

**What the boundary actually costs, which is the number that should decide such orderings.** At
`STANDARD` the ply-4 window has 38,485 leaves and 306,954,193 cells, 203,879,011 after §4.4a's
compaction. A cell value is a rollout with both hands known, at 424 us; a ply-5 *decision* is the
average over the belief, at 36 ms, and is per information set rather than per cell -- roughly
38,485 leaves times 91 classes times two seats, about 7 million. So the tail is near **1 core-day
of rollouts and 3 of decisions** per solve, a few hours across thirteen workers.

A decision at 36 ms is 182 rollouts, and a rollout is almost entirely `Play`, so the same wrapper
dominates both rows and work against it is worth its multiple on the whole tail. That is the
opposite of the first reason recorded here for deferring it, which was that the saving was too
small to matter; the saving is not small, the interface is unsettled.

**One open question moves this by more than any of it.** A ply-5 information set includes the
starter and the window's public state does not, so either the tail policy is recomputed per starter
-- a factor of 46 -- or the starter folds into the belief the head supplies. Only the head settles
which, and it changes the 3 core-days by far more than the remaining wrapper work does.

**The optimizations are grouped at M9, deliberately.** The ply-5 and ply-6 solves are written at
M7 and M8 in whatever shape reads most clearly, and a kernel for them lands at M9 beside §4.4a's
compaction. Both are the same kind of work against the same solve, and a kernel shaped around ply
six alone before ply five exists would be shaped around the smaller half of the problem. M7
measured the available speedup at about **9x** so the decision rests on a number rather than a
guess, and M7's own cost -- eleven minutes a value pass at thirteen workers -- is why deferring it
costs nothing.

**`sweep/` is not claimed.** It is a driver over `model/`, and splitting it out needs the model
decomposition that §4.1 and §4.2 have not settled. It lives in `model/` until something measured
says otherwise, and version_5's 47% is the measurement to watch: if `model/` approaches that share
again, that is the signal to split rather than a reason to have claimed it early.

**`bot/` is claimed**, because rule 4 is worth having. The ladder's pegging bots live here with the
models rather than in `ladder/`, which is where version_5 let them drift.

**Column layouts are `range(n)`, not literals.**

```
SUITS, RANKS, COURT, FIFTEEN, LIMIT, JACK, TARGET, RULE_SLOTS = range(8)
```

Both forms raise on a count mismatch, so neither can silently lose a column. Only the literal form
admits a **duplicate or misordered value of the right length** -- `0, 1, 2, 3, 4, 5, 6, 6` aliases
two names and imports cleanly. Two of the defects found in version_5's `jit/` are that class: a
rules row numbered two ways across `play` and `show`, and a `SPEC_SLOTS` that drifted from the row
it described because it was assigned apart from it. Folding the width into the same unpacking makes
both unrepresentable rather than reviewable.

This departs from version_5, which spells the literals out everywhere. The cost is that `SUITS == 0`
can no longer be read off the page, which matters when inspecting a raw row in a debugger; a comment
is the answer there rather than going back to literals.

### 4.6 The ladder carries its design and loses half its modules (M13)

version_5 §9 is carried whole as a design and rewritten as code, which is §5's rule for every
section it lists. It earns an entry of its own because the rewrite is not a port: of version_5's
nine `ladder/` modules, five survive as ideas, three do not survive at all, and one leaves the
package. What drives that is the discipline §4.5 and §6.5 already apply to the kernels -- fewer
interfaces, and no idea implemented twice -- reaching a package that was written before either.

**What the measurements fix.** Each of these cost a version to learn, and none of them can be
recovered by reading the code that implements it. A rewrite is free to arrange them differently
and is not free to drop one:

* **the observation is a pair of games, not a game.** version_3 measured one matchup at 55.1%
  with the first deal and 44.4% without -- a swing of more than ten points around an overall
  49.8%. A rating fed raw games spends most of its evidence on who dealt.
* **a split is one game won each, not a draw.** It scores half, so the expected score over pairs
  *is* the win rate over games and the model is plain Bradley-Terry on the score, where 400
  points means a 0.909 expected score read off without converting anything. version_4 modelled a
  split as a draw and fitted a Rao-Kupper parameter for it; the error was upstream of the
  statistics, because a split was never a draw.
* **sizing counts decisive pairs, not pairs.** A split cancels from both the numerator and the
  denominator, and two strong bots split most of what they play -- version_4 measured 82% for a
  one-ply bot against itself. A budget set by pairs played is set by the wrong number.
* **games start at a board.** A game passes about 9.0 hand boundaries and the top three boards
  hold 0.05% of them, so roughly one game in 215 touches the corner at all; no pair count fixes
  that. version_4's first attempt at measuring a board-aware rung was unmeasurable for exactly
  this reason. Near the target it is also cheap and exact: a game started at 239 or above is a
  single hand, and 240,000 of them ran at 0.88 ms each.
* **the harness proves itself symmetric.** A policy against itself over a symmetric set of
  configurations must pool to one half, and version_5's control came back 0.4997 over six cells.
  **What is symmetric is a configuration and not a board**: a set closed under swapping the two
  scores still seats one player as the pone throughout, and at `(120, 120)` the surviving
  pone/dealer gap is the difference between 0.33 and 0.67, which duly reported a catastrophically
  biased harness that was cribbage. Each trial plays `(p, d)` with the first player dealing and
  `(d, p)` with the second, which is one game with the players relabelled.
* **a rung is named by the region it solves**, so `band-231` means the same thing forever and a
  rating table accumulated over weeks cannot silently mix two bots under one name.

**Six modules become three, and the argument for that is version_5's own.** §9.6 states that
starting a game at a board is "§9.2's differencing applied to a board instead of to a game" --
and version_5 then shipped `pairs.py` and `board.py` as separate modules, with separate result
types and two routes to a likelihood of superiority. The generalisation was written down and not
taken.

| version_5 | lines | version_6 |
| --- | --- | --- |
| `pairs.py` + `board.py` | 325 | **one module**; nil-nil is the board `(0, 0)` |
| `Pair`, `Comparison`, `Control`, `Series` | -- | **two types**: an observation and a rating |
| `Comparison.los` via `rate._normal` | -- | LOS stated **once**, in `rate` (§9.4) |
| `ledger.py`, hand-rolled JSONL | 100 | `store/artifact`, keyed to the `Size` |
| `rung.py` | 489 | the pegging chain leaves for `bot/` (§4.5) |
| `source.py` | 157 | **not built at M13** |

The first row is why `game.driver.play_game` takes a board rather than a flag: a measurement from
nil-nil is the degenerate case and not a separate mode, so there is one driver and one paired
observation rather than two of each. The last is a sequencing fact rather than a judgement --
`source.py` exists to be replaced at M17 and has nothing to serve until M16 writes a band, so
building it now would be guessing at a representation before its reader exists.

**What the ledger was for, once an observation is immutable and self-describing.** Three of its
four duties stop being code: merging two runs is adding two lists, because an observation names
both of its rungs and carries its own scores; the seed to continue from is a property of the
observation rather than a table kept beside it, which is the same fact stored twice and able to
disagree once a run is interrupted; and accumulating is what a list does. Only storage is left,
and that is `store/artifact` keyed to the **`Size`** -- the one thing that cannot be seen in the
numbers, since a score of 0.62 looks the same whatever deck produced it, so two games' results
would pool into one rating table with nothing reading wrong. A filename cannot prevent that and a
digest can. The per-pair scores are ragged across matchups, so they are stored as one flat array
plus offsets, which is how `model/solver.py` already packs a spread.

`rate.py` and `size.py` import nothing from version_5 at all -- they are Bradley-Terry and
sample-sizing arithmetic over plain numbers -- so they are the two places where carrying the
design and carrying the code are nearly the same act, and the discipline to apply is §6.5's
rather than any rearrangement.

**A bot is not a served `Policy`, and this is the one interface that has to be built rather than
moved.** §9.1's rule is that every bot plays a mixed strategy and a deterministic bot is the
degenerate case where the distribution is a point mass -- "there is no second path to a move",
which is what made version_3's argmax bug structurally impossible. `model/decision.Policy`
exposes `best(state)`, an argmax, and is the interface §9.1 was written against. So `bot/` is not
a wrapper over `Policy.best`: it samples from `decision.action_values` with a seed it can be
replayed from, and it composes the play decision with `discard.split_values`, because a `Policy`
is play-only and a bot has to do both.

**`discard` had the same argmax and now has the same shape as `decision`.** `discard.choose`
computed a price for every split and returned only the winner, so a served bot asked what the
alternatives were worth would have had to price them a second way. `split_values` publishes them
and `choose` is a reading of it, which is `action_values` and `best_action` one stage up. M13 takes
this because the obstacle is in the way of the protocol, not because the discard needed revisiting.

Exposing per-action values stays a way to **explain** a decision and never a second way to make
one (§12).

**So the bot's output is a priced action set and not a card**, and that is a decision M13 takes
on behalf of M18 and M19 rather than one they take later. version_5 §12.3 is the argument: a
distribution says what a model would *do* and not what each alternative was *worth*, two very
different value profiles produce the same distribution, so a distribution alone cannot support a
review. The protocol is therefore

    values(state) -> {action: value}    in the rung's own objective
    choose(state) -> an action, **derived** from those by the serving rule

with nothing able to reach a move except through the serving rule. One object and one source of
truth: a separate accessor into the model for the trainer would be a second path to the same
data, which is the shape of bug this project keeps producing, and it is the same shape as the
argmax bug §9.1 closes. `model/decision.action_values` is already this -- it is objective-blind
by construction, "whatever `below` answers in, this averages" -- and `best_action` already
derives from it. What `bot/` must not do is collapse them the way `Policy.best` does.

**Both units are two objectives, not two mechanisms.** §12.4 requires every error reported in win
probability *and* in expected points, neither switching by region. In version_5 that needed two
stored artifacts with different shapes; in version_6 it needs neither, because §4.3 already makes
`W` a parameter and §5.2 keeps the EV model regardless -- so points exist everywhere even where
they are not what the model plays by. The values carry the objective they are in, and "both
units" is the same decision priced by two rungs. §4.5's demotion of points to a diagnostic is
untouched: that rule governs design claims, not what a learner is shown.

**Sparsity is the support, and absence is an answer.** A bot that is solving prices every legal
action, because `action_values` iterates the legal set; a bot serving a stored strategy prices
its **support**, which is what the artifact carries. §12.6 is why that is enough for the half
that must be exact: at an equilibrium every action in the support has equal counterfactual value
and everything outside it has less, so **the support is the set of best actions** and "what
should I have done" is read off it without any value at all. What needs a number outside the
support is the *cost of a deviation*, and a cost is allowed to be an estimate -- §12.6 decides it
is sampled and §12.5 decides whether it is worth reporting at all.

**That paragraph is true of an equilibrium and false of what a solve produces** (M14), which is
worth correcting in place rather than quietly working around. The object a bot serves is a CFR
average strategy at a finite step count, and its support is every action regret matching ever
tried: the strategy sums keep what an abandoned action earned, so the support is fixed inside the
opening iterations and **never moves again**. Measured at `CRAMPED` against one prior, over the
18,188 rows the profile reaches:

| iterations | support slots | mean support | pure rows | abandoned early | weight they carry |
| --- | --- | --- | --- | --- | --- |
| 300 | 30,727 | 1.689 | 40.5% | 29.3% | 9.33% |
| 1,200 | 30,727 | 1.689 | 40.5% | 31.1% | 9.86% |
| 4,800 | 30,727 | 1.689 | 40.5% | 32.3% | 10.24% |

**And the weight those abandoned actions carry does not decay**, which is the part that reads
wrongly from the theory. `sums += reach * sigma` is reach-weighted, so an action dropped at
iteration 15 keeps its share in every row whose reach later collapses -- the profile stops
visiting that row and later iterations add nothing to it. Those are exactly the off-path rows.
Reweighting the average cannot touch it: linear and quadratic iteration weights move the early
share only from 10.40% to 10.15%, and are worse solves besides (duality gap 0.1151 to 0.2019 and
0.2787).

**So the serving rule is the mixture itself**, and the alternatives were graded the way §4.1b
grades a solve -- both seats playing the candidate, one best-responding -- at 4,800 iterations:

| what is served | mean support | TV to the mixture | duality gap | value |
| --- | --- | --- | --- | --- |
| **the mixture** | 1.689 | -- | **0.0969** | -2.0927 |
| the mixture, trimmed below 0.01 | 1.401 | 0.0002 | 0.5030 | -2.0931 |
| uniform over support > 0.01 | 1.401 | 0.0407 | 1.2474 | -2.1414 |
| uniform over the support | 1.689 | 0.1662 | **4.9634** | -1.5171 |
| the mode alone | 1.000 | 0.1499 | 1.8533 | -2.1318 |

The last two are version_3's argmax bug reached from either side. The decisive row is the fourth:
because the support is frozen after the opening iterations and the rule ignores the weights,
uniform-over-support scores **4.9634 and -1.5171 at 300, 1,200 and 4,800 iterations alike, to four
decimals** -- a model solved sixteen times as long serves as the same bot. M14 exists to fix §6's
threshold by rating fidelities against each other, so that rule would make the milestone measure
nothing.

**Purifying by restarting the average does shrink the support and does not pay for it.** Carrying
the regrets and averaging only from `T/8` -- "seed a second convergence with the first model" --
takes the mean support from 1.689 to 1.388 and the pure rows from 40.5% to 64.9%, moving the
policy by a total variation of 0.0027. But the full average's gap keeps falling with budget
(0.1732, 0.1151, 0.0969 at 300, 1,200 and 4,800) while the restarted one **stalls near 0.5 and
stops converging**. The near-zero weights are load-bearing: they are what leaves nothing to
exploit off the path, and CFR's guarantee is over the average from the first iteration.

What survives of the paragraph above is its reading half. The support is still what "what should I
have done" is read off, and absence is still an answer; what it is not is a *policy*.

M13's obligation is to carry the density rather than to resolve it: **one method whose mapping is
as dense as the rung can be**, never `values` beside a second sparse accessor, because two
methods is how the estimator for the out-of-support case ends up written twice. M13 builds no
estimator; it must only avoid foreclosing one.

**The serving rule turned out to be already written.** `jit/sampling.softmax_into` degenerates to
the argmax at zero temperature -- it was built that way for the solver -- so "all the mass on the
best-priced actions" and "a genuine mixture" are one function at two temperatures rather than two
mechanisms, and §9.1's claim that a deterministic bot is the degenerate case is a property of the
code instead of a convention. What M14 adds to it is that a rung publishing a *strategy* says so
(`bot/serving.Mixture`), because a mixture is not a price and no temperature recovers one from the
other: the kind travels with the published mapping rather than with the bot, since one bot has
both -- a model's discard is fifteen priced splits and its play inside the window is the head's own
mixture. One `serve`, told what it was handed, so there is still no second path to a move. A
mixture is also seat-oriented already, which is why `pone_side` is what the values need and what
the weights must not have: negating a strategy would serve the dealer the inverse of its own.
`draw_at` is the search, taking the uniform handed in, which is that module's stated reason for
existing. What `bot/` adds is the stream: a bot's generator is its own object, because
`rules/deck.py` seeds numba's thread-local one and a bot reaching for that would share the
dealer's randomness with its opponent.

**Bot values are the pone's differential** (§4.2), which is what `decision.action_values` already
answers in, so a model-backed bot hands its play prices over unchanged and converts only the
discard's -- `discard.split_values` is oriented to the seat that asked, like `value_of`. One
conversion, named, in one place. The alternative is what `model/discard.py` already demonstrates:
`value_of` and `value_under` disagreeing about their sign, reconciled by whichever caller noticed.

**The field is two bots and its ordering is measured, not assumed.** §9.7's uniform play anchors
zero; the heuristic keeps the hand counting most over the starters it cannot account for and pegs
what is available this instant, with no crib model and no lookahead. Through the pairing that will
rate it, over 200 pairs, it scores **0.9925 +/- 0.0043 and loses none of them** -- far enough from
even that a ladder which cannot separate these two is broken rather than unlucky, and that is the
whole of what a field owes at M13, since what skill is worth what is a finding version_5 already
recorded.

**The record stays free of all of this.** `game/log.py` holds what happened and not what it was
worth, so a review derives values from whatever model is current rather than from a verdict
frozen at play time. M18 reaches through the protocol, not through the record, which is why a
record written at M13 does not rot as the models improve.

**It stores both orientations, and that is what makes it checkable.** Inside a hand everything is
a `Seat`, because that is what `rules/hand.py` reads; across hands the only durable thing is a
`Player`, because the seats rotate underneath. So a hand records who dealt it as a person and
everything else as seats. The payoff is that `matches` is not only a re-score: it re-derives the
chain of boards through `seating`, so a record whose deal rotated one way and whose scores
rotated the other fails even though every hand in it scores correctly. That is the §13.1 defect in
its recorded form, and it is the one shape of bug a per-hand check cannot see.

**The winner is stored and then disbelieved.** The ladder reads it once per game over thousands of
games and deriving it means replaying one, so it is a field; `matches` re-derives it anyway, which
makes storing it a cache rather than a second source of truth. The same holds for a record that
carries a hand played after the game was already won -- faithful about every card, and describing
hands nobody was dealt.

**`Player` returns to `rules/seats.py`.** version_6 has `Seat`, `SEAT_SLOTS`, `slot_of` and
`seat_at`, which is everything a hand needs and not everything a game needs: a person's seat
alternates every hand while the person does not, and a paired game is defined by swapping it.
`Player` and `seating` are the one place the two meet, and they are a prerequisite for
`game/driver.py` rather than part of `ladder/`.

**The driver asks `choose(state)` and offers no list of options.** It hands over the seat's own
`PlayerState` and takes back an action -- a throw before the starter is cut, a card after it, told
apart by `state.starter` exactly as `state/solver.asked` tells them apart. Supplying the legal set
would make the driver a second place the rules are stated, which is the §13.1 failure one level up
from the view layer; a player that cannot work out what it may do is one that needs to be told the
rules. This is also why `bot/` can satisfy §4.6's protocol without a driver-shaped adapter: the
action set `values` prices is derived from the same state `choose` is handed.

**Dealing needed a readable face, because `game/` may not reach `jit/`.** §4.5 lets `rules/` import
the kernels and stops there, so `rules/deck.py` exists for the same reason `rules/play.py` does --
it converts and calls, and `jit/deck.py` stays the only dealer. That matters more than the usual
§6.5 case: a second dealer would have the oracle sampling a different game from the one the solver
trains on, and no measurement downstream would report the difference. It also puts the seed in one
place, which is what §9.2's pair needs when it holds a deck fixed across two games.

**The crossed field is not carried.** §9.8's eighteen rungs and §9.9's pegging chain were how
version_5 answered *what skill is worth what*, and that question is answered: they are findings,
and a finding is read rather than re-run. version_6 keeps the result and not the apparatus. What
M13 needs instead is bots of **known relative strength**, which is a much smaller ask, and §9.7's
minimum field names the two that exist before an EV model does -- uniform play, which anchors
zero, and a simple heuristic, which catches a bot that is broken rather than merely weak. Band
rungs wait for M16, which is also what makes `source.py` premature.

**One rung version_6 cannot build itself: version_5's champion.** §2.3 is the result this whole
project is designed around -- an exactly evaluated tail lost 5.4 rating points to a sampled one,
because exactness against a uniform prior lost to noise against a reach-weighted one. §4.1 and
§4.2 are the two consequences, and nothing so far says what they are *worth*. The only measurement
that does is version_5's champion against version_6's, on one ladder, under one set of rules.

**It is cheap, because the policy is all that crosses.** version_6 deals, plays and scores; the
other version's bot only answers "which card", so no second implementation of a rule is in play
and the two cannot disagree about what a hand is worth. Measured rather than assumed:

| | |
| --- | --- |
| version_5 imports | 0.3 s |
| its champion built from on-disk artifacts (`d-ev+p-head`, board `(0, 0)`) | **~10 s**, once |
| a discard, a lay | under 10 ms each |
| cards | `rank * suits + suit` in **both**, so no translation |
| `public` | `(seat slot, rank, count laid onto)` in **both** |
| `PlayerState` | version_6's is a superset: it adds `kept` and `floors`, and lacks only `played` |

So the bridge is a state adapter and a wrapper, not a protocol. Two things it must get right:
version_5's `PlayerState.__post_init__` **rejects a numpy integer**, so everything crossing is
coerced to `int`; and `played` is reconstructed from the driver's record rather than left empty.

**The adapter lives outside `src/`.** `tools/` is already outside the tree for a reason of exactly
this shape -- "a linter that checks the layers must not be one of them" -- and the same argument
holds here: a harness that measures two versions against each other is not a component of either.
No file under `version_6/src/` imports version_5, so §4.5's table is untouched and the dependency
cannot outlive the measurement. What this requires of `bot/` is that the ladder rate **anything
answering the bot protocol** rather than a subclass of something, which is M13's "it rates
whatever it is given" taken literally.

**It is gated on M14 and not on M13.** version_6 has no EV model to field until M14, so the
adapter is built with the ladder and fires once there is something to put against it. Carrying
version_5's bots forward is otherwise not a goal: the convention that two versions' bots are
incompatible stands, and this is one harness that crosses the line on purpose.

**The acceptance is the control, not a rating.** A ladder validated against bots whose relative
strength is already known is validated against a judgement; the symmetry control is a number the
harness owes whatever the bots are worth. Run with a deterministic rung it stops being
statistical altogether -- two arms that are exact mirrors give exactly 0.5 with no sampling
error, so an asymmetry in the driver or in the seating join shows on the first trial instead of
after ten thousand. version_5 measures 0.5000 at every diagonal for a deterministic rung and
0.4993 +/- 0.0056 for the EV model.

**It is exact for every rung here, and that is a seeding decision.** version_5's residual on the
EV model is not sampling noise in the usual sense: it seeded each bot's stream **by person**, so
swapping the two people also swapped their draws and the two arms stopped being one game. Seeding
by **chair** instead -- the dealer's seat gets one stream and the pone's the other, in both arms
-- makes a rung against itself split every single pair, for a bot that draws on every decision as
much as for one that never draws. The control then needs no sample size to be believed, and
`Control` stops being a type: it is `observe` with two instances of one rung, at one board, which
is also why §9.6's set of mirrored boards is not carried. What is symmetric is the configuration,
and one board already supplies both of its arms.

**And the measurement, run (M14 step 7).** `tools/champion.py` is the adapter and `tools/rate.py`
the field, anchored at uniform play with `greedy` between it and the two champions so that the
graph has an edge nobody wins outright -- a perfectly separated rung sends Bradley-Terry to
infinity, which a first run at 40 pairs duly produced. 4,000 pairs a matchup, four rungs,
`standard-r08` against version_5's `d-ev+p-head`, 152.6 min on six workers:

| rung | rating | above | below | vs anchor |
| --- | --- | --- | --- | --- |
| `standard-r08` | **860.9** | -- | +13.9 +/- 2.0 | 0.9930 |
| `d-ev+p-head` | 847.1 | -13.9 +/- 2.0 | +93.7 +/- 2.3 | 0.9924 |
| `greedy` | 753.4 | -93.7 +/- 2.3 | +753.4 +/- 11.8 | 0.9871 |
| `uniform` | 0.0 | -753.4 +/- 11.8 | -- | 0.5000 |

**version_6's EV model is 13.9 +/- 2.0 rating points above version_5's champion**, at a
likelihood of superiority of 1.0000 and a residual of 1.35 sigma over six matchups. A rung is
named by its file, so the model that an earlier 2,000-pair run listed as `version_6` is
`standard-r08` here; that run put the gap at 12.0 and had no error bar on it.

**The columns are gaps, not marginals, and that is the whole difference.** Each champion's own
rating carries **+/- 11.8** and the two are correlated at **0.985**, because almost all of that
spread is the one loosely-known distance from the anchor that both inherit alike. It cancels in a
difference, which is why the gap between them is known at **+/- 2.0** -- about six times better
than either rating -- and why a reader comparing the marginals would conclude the two champions
are indistinguishable when the fit separates them at 6.8 sigma.

**Three readings of one matchup, which is the check on all three.** The pooled fit, the single
edge taken alone, and the solved lattice are different estimators over different evidence:

| reading | `standard-r08` takes | as rating points |
| --- | --- | --- |
| Bradley-Terry over all six edges | 0.5200 | **+13.9 +/- 2.0** |
| that one edge alone, 4,000 pairs | 0.5216 +/- 0.0033 | +15.0 +/- 2.3 |
| `ladder/lattice.py`, 50,000 hands a seating | **0.5224** | +15.6 |

`lattice.py` samples hands and then solves the lattice of boards exactly, and is valid here
because both rungs are board-blind. The three agree inside a sigma. This is also the direct-duel
confirmation that a pooled rating is owed at a thin edge (§4.6): the edge's own 4,000 pairs are
read here without the fit, and they do not contradict it.

**The observations are kept.** `--into version_6/runs/ladder-r08-v5.npz` writes every pair, so
the gap, its error and the split rate are re-derivable without replaying 152.6 min of games -- the
earlier run printed its table and discarded its evidence, which is how it came to have no error
bar on the number it was run to produce.

**Every edge was dealt the same decks, and the error bars did not know it (fixed 2026-12-11).**
`play_game` draws its deck from the seed alone, and `tools/rate.py` started edge `at` at
`seed + at` -- so with 4,000 pairs an edge, any two edges shared **3,995 of their 4,000 decks**.
Measured on the observations above, edges that share a rung correlate at **+0.49** and
**+0.42**, and edges sharing a rung on opposite sides at **-0.29**, against a standard error of
0.016 on a correlation of zero. Edges sharing no rung come back at -0.015, which is how the
mechanism is identified rather than guessed: it is the shared deck seen through a shared player.

**What that cost, by a block bootstrap over the decks** -- resampling whole decks across all six
edges together preserves the correlation exactly and assumes nothing, and resampling each edge
alone destroys it, so the pair of them prices the overlap:

| quantity | field reports | bootstrap, decks shared | bootstrap, decks disjoint |
| --- | --- | --- | --- |
| a marginal rating | +/- 11.8 | **+/- 17.2** | +/- 11.5 |
| `standard-r08` - `d-ev+p-head` | +/- 2.04 | +/- 1.97 | +/- 1.99 |
| `standard-r08` - `greedy` | +/- 2.38 | +/- 2.75 | +/- 2.21 |

**The headline gap is unharmed and the marginals were understated by 1.46x.** A gap carried by a
direct edge barely moves, because that edge's own error is not correlated with anything; a gap
that travels through a shared opponent is understated by about 20%; and every marginal is
understated by half as much again, because all three rungs are anchored to the same `uniform` on
the same decks, so the whole field floats together and the common part never averages out. **So
§4.6's `13.9 +/- 2.0` stands as published** -- the bootstrap puts it at 1.97 -- and it stands by
luck rather than by design, which is the part worth recording.

**The fix is to stride the edges apart rather than to model the correlation.** `seed + at * each`
makes the decks disjoint and `rate.fit`'s independence assumption true, where a sandwich estimator
would have kept the overlap and corrected the arithmetic. Common random numbers across edges
*should* buy precision on a comparison, which is the only reason the offset is defensible at all,
but the bootstrap says this one bought none: disjoint decks are better on every row of the table
above. **A variance reduction nobody fitted for is just a correlation**, and this is the third
time in §4.6 that a pooled error bar has been wrong in the flattering direction.

**What the number is and is not.** §2.3 asked what §4.1 and §4.2 are worth, and this is the only
measurement that answers it -- but it answers it as a whole: the two champions differ in the tail,
in the belief, in the discard and in the loop that fitted them, and nothing here separates those.
13.9 points is what version_6's EV model is worth over version_5's, not what any one decision
inside it is worth. §9.8's crossed field is the instrument that would separate them, and §4.6
declines to carry it for the reason it gives.

**It also found a bug that four milestones of testing had not.** `boundary.affine_utility` built a
`128 x 128` table, which is `target + 7`, and `jit/hand.walk` stops *after* the award that crosses
(§5.6) -- so a seat on 120 pegging four of a rank finishes on 132 and indexes off the end. Every
test before this one deals at nil-nil, where no board comes within a hundred points of the target,
so the width had never been exercised; playing whole games is what reached it. The width is now
derived from the tariff in `boundary.board_width` -- one award *row*, since `walk` checks between
rows -- which is 134 at `STANDARD` and 128 at `CRAMPED`. **A cross-version harness turned out to
be the first thing in the project to play the EV model to a finish**, which is worth recording
because M15 and M16 are entirely about boards near the target and would have met it with far more
machinery in the way.

**A field and a matchup are two instruments, and `tools/duel.py` is the second** (M14 step 8). A
ladder reports a *pooled* quantity: it assumes strength is scalar, reads every edge through the
logistic, and shrinks each one toward what the rest of the field says. Those assumptions are what
let a rating generalise to a rung's next opponent, and they are exactly what a surprising result
needs ruled out. So the duel plays one matchup at the largest sample a budget buys and reports
**the record** -- no anchor, no field, no link function, nothing to shrink toward. A claim that
survives both instruments is a claim about the bots; a claim that appears only in the pooled
figure is a claim about the model that pooled it.

**It was built because the two disagreed, and the pooled one was wrong.** §7 records the case: a
105-edge field placed round one of the alternation `+7.19 +/- 2.63` above round eight, and 20,000
pairs of those two alone returned `0.4938 +/- 0.0013` the other way, with `ladder/lattice.py`
agreeing at 0.4928. The error bar was wrong by `4.4 sigma` and `Field.residual` reported 0.53.

**What sizes a run is the decisive pairs, and §9.5 already said so.** Two strong rungs split most
of what they play -- 85.7% here -- so 20,000 pairs are 2,856 trials, and the budget that matters
is the one after the splits are taken out. Measured at `STANDARD` between two near-identical
models: **20,000 pairs put a gap at `+/- 0.9` rating points.** That is the calibration figure to
size any future field against, and it is an order of magnitude tighter than the 228 pairs an edge
that a 105-edge round robin at 24,000 total pairs can afford.

**The split rate is a property of the pair and has to be measured per edge.** Round eight against
round sixteen split **96.7%** (§4.3k), not 85.7%, and the resolution moved with it the helpful
way: 670 decisive pairs out of 20,000 resolve that edge to `+/- 0.45` points. So the calibration
above is a figure for *its* pair and the rule underneath it is the general one -- size on decisive
pairs, which cannot be known before a pilot. A run sized at 85.7% against an edge that splits
96.7% is over-powered, and one sized the other way round is not measuring what it thinks.

Three edges now have the rate measured, and they order the way strength does:

| edge | split | decisive of the run's pairs |
| --- | --- | --- |
| round eight vs round sixteen (§4.3k) | 96.7% | 670 of 20,000 |
| round one vs round eight | 85.7% | 2,856 of 20,000 |
| `standard-r08` vs `d-ev+p-head` | **82.0%** | 721 of 4,000 |

**Two champions a version apart are further apart than two rounds of one alternation**, and even
they waste four pairs in five. The rate is a measure of how close the arms are, so it is the one
quantity a pilot is for: nothing else in the design predicts it.

**The symmetry control belongs to every run and costs nothing.** A rung against itself must score
exactly 0.5, because the two arms are one game with the labels exchanged, so anything else is the
driver, the seating join or the seeding rather than cribbage. It is exact at the first pair rather
than statistical, so a run that reports a gap without it has not earned the gap -- `tools/duel.py`
plays it beside the matchup by default.

### 4.6a Rating a human from logged play, and what the log has to carry (M19)

**The one external check this project can still reach is a person.** §4.3p declines external bots
because no public one is both strong and callable headless, and no public corpus of expert play
or measured human error rate exists either -- the nearest published thing is a rule of thumb
without a point value behind it. What M18 and M19 produce is a GUI that logs games, so the
external standard becomes the operator playing the thing, and the log is the instrument.

**A human cannot be paired, which removes the variance reduction everything else here depends
on.** `pairs.play_pair` plays one deal twice with the seats swapped; a person would remember the
cards. So a human sample is unpaired games, and unpaired games are expensive:

| games | the operator's time at 12 min | `+/-` Elo, counting games |
| --- | --- | --- |
| 100 | 20 h | **34.7** |
| 200 | 40 h | 24.6 |
| 1,000 | 200 h | 11.0 |

At 100 games a 30% score places a person at `-147 +/- 38`, which separates "above `greedy`" from
"below" and nothing finer. That is a real answer to a coarse question and it is not worth 200
hours to sharpen by counting more games.

**Hands are the lever, and `ladder/lattice.py` is already the instrument.** 100 games is 909
hands. What stops the lattice being used directly is its validity condition, stated in
`sampled`: dealt at nil-nil and **true everywhere**, because a board-blind policy awards the same
distribution at every board. A person is not board-blind.

**The repair is to use only the boards where the condition approximately holds.** version_5's
result is that away from the target the optimal win-rate policy and the optimal EV policy
approximately agree, so on early boards a board-aware player and a board-blind model are solving
nearly the same problem. Restricting the sample to hands dealt at `s_pone <= 90, s_dealer <= 90`
buys the condition back, and the occupancy data says what it costs:

| both scores at or under | share of hand boundaries, `standard-r08` | `greedy` |
| --- | --- | --- |
| 90 | **75.9%** | 75.8% |
| 100 | 83.5% | 83.8% |

**Nearly identical under two policies that are 107 rating points apart**, so the cut is a property
of the game rather than of who is playing, which is what licenses applying it to a person nobody
has measured.

**The cut costs no endgame mechanics, only endgame behaviour.** `sampled` deals every hand at
nil-nil and fills `first[1:gp + 1, 1:gd + 1]` from one walk of `hand.ladder`, so a single hand
answers the crossing-order question for **every** pair of needs at once. The lattice therefore
never needed hands played near the target; it needs award sequences, and any hand yields one.
What the restriction gives up is only the assumption that a person's awards at late boards look
like their awards at early ones.

| 100 games, 690 hands under the cut | `+/-` Elo |
| --- | --- |
| counting games instead | 34.7 |
| the lattice, pessimistic anchor | 7.2 |
| the lattice, the anchor two runs actually suggest | **2.4** |

**The bias it accepts has two parts and the argument above covers one of them.** A *strategy*
shift -- playing differently because the board is read -- is what version_5's result addresses,
and §4.3q now bounds what it can be worth: 0.17 rating points for the corner alone and 7.6 for
version_5's whole ten-diagonal band. A *skill* shift is not bounded by anything here. Counting to
the out and choosing to play on or off are their own competences, and a player may simply be
worse at them than at the midgame -- which biases the restricted reading in the flattering
direction, and which version_5's result says nothing about, because it describes where the
optimal policy's two objectives converge and not how a person's error rate varies with the board.

**So the hands above the cut are not waste, they are the control.** 100 games leaves 219 of them,
enough for a `+/- 4.3` reading of the late region -- comparable to the restricted estimate's own
precision. Build both lattices and compare: agreeing within a few points verifies the
approximation rather than assuming it, and disagreeing measures the operator's own endgame gap,
which is the quantity M16's bands are supposed to be worth. Neither is pre-registered, for
§6's reason -- fit every form and report the spread as the second error bar.

**What this requires of the log, and it cannot be retrofitted.** `lattice.sampled` *plays* the
hands it tallies and cannot ingest recorded ones, so M19 needs `Outcomes` built from observed
play; the class is counts rather than shares precisely so two samples add, so the addition is
small. The capture format is the part with no second chance: a hand must record each seat's
points, the award order within the hand, and **the board the hand was dealt at**. Without the
last field the cut cannot be applied afterwards and the twenty hours are unrepeatable.

**The deals are worth keeping too**, for a cheaper and unbiased gain: replaying each logged deal
bot against bot afterwards costs nothing and yields a control variate for deal luck, which an
unpaired human sample otherwise pays in full.

### 4.6b M18 and M19, scoped before M16 and M17 have answered

**The two milestones do not need M16's or M17's answers, only their shape.** Whatever M16 settles,
what reaches a person is a `Boarded` field: the EV model everywhere, and a board model at each board
the band covers. Whatever M17 settles, the field is resident, because a trainer jumping between
boards cannot page an artifact off disk to answer one question (version_5 §13.5). So both milestones
are built against **a field of any size**, and prototyped on the smallest real one there is: the EV
model `standard-r08` and the corner's model from M15's walk, `standard-b120-120-r04`. Nothing in
either milestone may branch on how many boards a field covers, and the tests use a `CRAMPED` field
of one board for the same reason.

**What M16 and M17 are assumed to deliver, written down so a different answer is noticed:**

| assumption | what changes if it is wrong |
| --- | --- |
| a band is a set of boards, each one fitted model, the EV model elsewhere | nothing in M18-M19; `Boarded` is the only reader |
| every board model carries the absolute objective `W` it was solved against | the discard's `W` column outside the band needs another source |
| each board's final round is the one served, and its `epsilon` sits beside it (§4.3r) | the uncertainty gate reads a different file |
| board models are paged from disk, not resident (measured below) | M17's compression changes what a page costs, not who pages |

**The prototype pages board models from disk, and the measurement says that is cheap.** Measured
as array bytes at `STANDARD`, because resident set size on macOS is muddied by the compressor:

| piece | held | load |
| --- | --- | --- |
| `Layout`, built once a size and shared by every mounted model | 0.83 GiB | 9-17 s, built |
| the EV model, always resident since it answers everywhere the band does not | 0.50 GiB | 4.5 s |
| one board model (`sigma` 0.38, `tables` 0.10, `counts` 0.10, spread 0.08) | 0.59 GiB | **0.6 s** |

So a session is 1.33 GiB before any board and 1.92 GiB with one board mounted, which matched the
measured peak of 2.14 GiB. Holding a field resident costs 0.59 GiB a board -- 26 GiB for the 45
boards M15's budget walks, which is the residency problem version_5 §13.5 anticipated -- while
paging one in costs 0.6 s, and a board only changes at a hand boundary. **The field therefore maps
a board to a file and mounts it when a hand starts there**, keeping the last few in a small cache;
`Boarded` already dispatches on the board, so only what it holds changes, from a model to a way to
get one. The training-side duel keeps full residency, where forked workers share the pages. Two
things for M17 to take from the table: `counts` is a fifth of a board model and only resuming a
run reads it, and `sigma` is two thirds and is what serving reads.

**version_5 already built both, so this is a port with three things that are genuinely new.**
version_5 §12.8 and §13.8-13.11 record a trainer (`review`, `advise`, `rollout`, `session`, 1,077
lines) and a GUI (`session`, `human`, `terminal`, `drill`, `profile`, `phrasing`, `advisors`,
`app`, 2,474 lines), and §5 carries their designs whole. What carries is the design and the list of
defects those modules found, which is the expensive half; the code is rewritten against version_6's
interfaces, which are different in exactly the three places below.

1. **A lay inside the window has no price.** version_6's head publishes a `Mixture` (§4.6), so a
   lay's *best* action is read off the support and its *cost* is what M18 adds: the out-of-support
   estimator §4.6 reserved for it. It is a rollout -- the opponent's hidden cards drawn from the
   model's own belief given the public record, the rest of the hand played by the field, priced
   in points and in `W` -- and it is the one new mechanism either milestone owns. Past the window
   (`TAIL` cards and fewer) `decision.action_values` already prices every lay exactly.
2. **`W` for a discard exists where a board model does, and not further.** The first draft of
   this scope said the EV model's discard could be priced under `W` at any board, using the
   board models' objective. Building it showed why not: `discard.value_under` walks the
   *board the play leaves behind*, which is the solve's pair spread, and a board model carries
   one while the EV model's artifact does not. So, as in version_5, the discard's `W` column is
   real inside the band and absent outside it, where the review is in points and labelled
   `fallback`. The repair is cheap and later: one solve of the EV model's own prior with its
   spread recorded gives the EV model a `W` reading at every board, because its play is
   board-blind and one spread serves them all.
3. **The uncertainty gate has a per-seat, per-board source.** §4.3r records `epsilon` for each
   seat at each board, so a cost below the asking seat's own `epsilon` at that board is not
   reported (version_5 §12.5), and a rollout's standard error gates a sampled cost the way
   version_3's `regret - 2 se` did.

**M18, the trainer (`trainer/`, which reaches `bot` and `game` only).** In build order:

  1. `bot/field.py` -- a field over files: the EV model and shared layout resident, each board's
     final round and its `epsilon` found on disk and mounted on first use, with a small cache.
     **A missing artifact shows no advice rather than refusing the game** (version_5 §13.9). In
     `bot/` because loading is `model`'s and `trainer` may not reach it.
  2. `trainer/review.py` -- `Review`, `Cost` (both units, with a standard error where sampled),
     `Doubt` (`board`, `fallback`), the buckets (`fine`, `slight`, `clear error`) and the
     reportable rule. Carried from version_5 with its tests' intent.
  3. `trainer/advise.py` -- the discard priced in both units by two rungs, exact and enumerated.
     Acceptance: at `(120, 120)`, the two units disagree on most hands, as version_5 §12.2 measured
     at 92.4%, and the cost of following the EV model's discard there is reported in `W`.
  4. `trainer/rollout.py` -- the lay estimator. Acceptance is version_5's: at `MINI`, where the
     opponent's consistent hands can be enumerated, the sampled cost lands inside 4 sigma of the
     exact one in both units. **The belief-rejection trap is carried as a typed failure**
     (version_5 §13.9): against an opponent the belief does not describe, a lay is declined rather
     than priced off a uniform draw.
  5. `trainer/session.py` -- a logged `GameRecord` replayed and priced, totals reporting their own
     coverage ("over 24 of 32"), the worst decisions ranked by what clears its bar.

**M19, the GUI (`gui/`, which reaches `trainer`, `ladder` and `game`).** version_5 §13.8's list in
its order, with the driver hook first because a renderer needs a hand boundary and the driver is
the only thing allowed to know when a game is over:

  1. `driver.play_game(on_hand=...)`, and an observing wrapper so a renderer sees each lay;
  2. `gui/human.py`, the blocking player, answering `throws`/`lays` through `PlayerState` like any
     bot; `gui/session.py`, one live game with `Reviewing` around both seats;
  3. `gui/terminal.py` (stdlib), `gui/drill.py` (EV hands from nil-nil, the mode usable before any
     band exists), `gui/phrasing.py` (one wording for both renderers);
  4. `gui/profile.py`, storing hands and not verdicts, split by who held the first deal;
  5. `gui/app.py`, the tkinter window, with version_5 §13.10's defects as its regression list:
     the game loop off the UI thread, a tagged answer queue, Tk *objects* (not just widgets) on the
     main thread, `close` unwinding a blocked worker, one sorted hand order for drawing and
     parsing, the show gated on `continue`, the cut visible before the lead.

**§4.6a's capture clause is already met.** `game/log.HandRecord` stores the board each hand was
dealt at, the award order and both seats' cards, as JSON a later reader can parse, so a profile's
games can be cut to `s <= 90` and fed to the lattice. What M19 still owes it is `Outcomes` built
from recorded play, which is small because the class holds counts.

**Items 1-3 are built** (`bot/field.py`, `trainer/review.py`, `trainer/advise.py`, with the
`epsilon` sidecar's reader moved into `model/fitted.py` and a walk's objective now written beside
its models as `<prefix>-objective.npz`). Each unit's best split is pinned to be a split that rung
itself serves -- costs and not identities, since a tie is served as a coin flip between equals --
and both seats wrapped in review play the same game as unwrapped. **Against real artifacts**, the
EV model and `standard-b120-120-r04` through the paged field, 400 deals a seat at `(120, 120)`:

| seat | units disagree | following the EV discard costs, mean | median where it costs | worst | `epsilon` |
| --- | --- | --- | --- | --- | --- |
| pone | **89.8%** | **0.1643 W** | 0.1365 | 0.6402 | 0.00032 |
| dealer | **94.0%** | **0.1234 W** | 0.1130 | 0.4545 | 0.00042 |

version_5 §12.2 measured 92.4% and 0.1005 W pooled over both seats, so the disagreement reproduces
and the cost is larger -- these are the corner's board-aware model priced by itself, not
version_5's. Read beside §4.3r's duel, where round 3 took 0.075 from each seat against the EV model
(0.15 of win rate): the discard alone is priced at most of the corner's edge, as version_5 found
(73%). A review is 0.33 s, the field opens in 13 s, and the session peaks at **2.0 GiB**, as §4.6b
predicted. The bar is the trouble the next item inherits: an `epsilon` of 0.0003 reports 90-93% of
deviations, so at the corner the gate is the bucket and not the bar.

**Item 4 is built** (`trainer/rollout.py`), and it differs from the plan in one place: **it
samples every lay that is a decision, the tail included.** Past the window the model does price a
lay exactly, but under `W` that price reads the board the *play* leaves and stops before the shows,
while a rollout plays the hand out. Mixing the two would rank the cards of one decision in two
quantities, so the review uses one and states its error. The opponent is drawn from
`discard.keep_belief` under the opponent seat's own tables, with the hero's six and the starter
removed, conditioned on the ranks it has laid and the floor its passes proved; its throw is uniform
over what is left. Every card is played out over the same worlds with the same streams, so a cost
is a paired difference and an identical card costs exactly zero. Points are priced by the EV
model's rollouts and `W` by the board model's, and an opponent the belief gives no weight to is a
typed `Inconsistent` that the advisor turns into an unpriced decision rather than a uniform draw.
**The acceptance test is weaker than the plan's**: a 120-world estimate is checked against a
2,400-world one at `CRAMPED`, inside four standard errors of the difference, rather than against an
exact enumeration at `MINI`. Enumeration would have to cover the runner's mixture as well as the
opponent's cards, since the model finishing the hand plays a mixed strategy. That checks the error
bar is honest about sampling. It does not check the belief, which is still open.

**Against real artifacts**, the board-aware field against the EV model at 200 worlds a lay:

| from | lays priced | declined | forced | time a lay | reportable |
| --- | --- | --- | --- | --- | --- |
| `(120, 120)`, six games | 32 | 0 | 16 | **0.8 s** (max 1.3) | 2, both `clear error` |
| `(60, 60)`, one game, outside the band | 24 | 0 | 8 | **0.5 s** (max 1.0) | 2, both `slight` |

At the corner, where both rungs price, the units named different best cards on 7 of 32 lays. One
reportable pone lay cost 0.34 W and 0.78 points. Another cost 0.10 W and **zero** points: there the
EV model is indifferent and the win objective is not, which is the decision §12.2 of version_5 says
the trainer exists to show. The session peaked at 1.56 GiB. A whole reviewed game is then about
forty decisions at under a second each, roughly 25-30 s, against version_5's 3 s. That is still a
post-game screen, and `worlds` is the knob if it has to be faster.

**Item 5 is built, and with it M18** (`trainer/session.py`, and `game/log.positions`). A review
reads a saved `GameRecord`, not a live driver, so any game can be re-priced from its file under
whatever field is current. The positions come from `log.positions`, which builds each hand the way
`replay` does and stops at each decision, so how a record becomes a hand is still stated once.
Two properties are pinned rather than argued. Every position a record yields is exactly the
`PlayerState` the driver showed that seat. Pricing a record afterwards gives the reviews, forced
counts and unpriced counts a live `Reviewing` wrapper gave at the table. A summary line carries its
coverage -- `0.38 pts given up over 2 of 4 decision(s), 0.2964 W across 2 priced against a board;
1 forced` -- and the worst decisions are ranked by bucket first and by cost inside a unit, since a
cost in `W` and one in points do not compare.

**Against real artifacts**: a game played from `(119, 120)` between the board-aware field and the
EV model, saved, loaded back and reviewed whole, took 6.6 s for its 10 decisions. The board-aware
seat had nothing above the bar. The EV seat had two clear errors. One was a lay worth **0.22 W**
and 0.38 points. The other was a discard worth **0.076 W and zero points**: the EV model was
indifferent between `(8, 32)` and `(28, 41)` and the corner's model was not. A game from
`(100, 100)` reached no covered board in forty seeds; both seats there are the EV model, and
reviewing the EV model against itself correctly reports nothing.

**What M18 leaves open, named rather than fixed:**

  * **Outside the band, the bar is zero.** A fallback decision is gated only by its own sampling
    error, because the EV model has no recorded `epsilon`. Recording one is a single
    exploitability pass on the EV model.
  * **The discard has no `W` outside the band** (item 2). One solve that records the EV model's
    pair spread would lift it.
  * **The belief is checked for honesty about its sampling, not for being right** (item 4).

**M19's first slice is built: a game playable and reviewable in a terminal.** In order:
`driver.play_game(on_hand=...)`, which observes each scored hand and decides nothing, so the
driver stays the only thing that knows when a game ends. `game/view.py` holds what a view may know
about the rules -- card names, seats and people, the sizes -- so `gui/` reaches `rules/` through
`game/` and the architecture check's ban on naming it stays a check. `gui/human.py` is a person as
a policy, with one sorted order for drawing and parsing. `gui/session.py` is one live game with an
observing wrapper for each move, and one advisor for the whole game: unlike version_5, the field
looks up each board itself, so a hand boundary rebuilds nothing. `gui/phrasing.py` holds the
wording and `gui/terminal.py` offers `play` and `spectate`. `trainer.session.worst` is now the one
ranking both a replayed and a live game use.

**The first spectated game found a defect of version_5's kind.** A game won on a go was rendered
with the rest of the play's awards and both shows, as though the hand had gone on. `Turn.events`
now marks each award counted or not from `Hand.resolve`'s own stopping row, so the view lists what
was earned and says the hand ended. A test holds that the counted awards add up exactly to how far
each person's score moved, hand by hand. What is pinned is the join: a watched, reviewed session
plays the driver's game exactly, whoever deals first; the deal alternates from the named dealer;
every move is observed as it happens; and the winner is a person read back through who sat first.

Two fixes came from playing it. **The prompt now shows the live score.** It had printed the
`PlayerState`'s `scores`, which is the board the hand started from -- what the models read -- and
sat still through the whole play. The driver now reports each award as the rules make it
(`on_award`: his heels at the cut, then every lay's), and the session adds them to the hand's
starting board, so the view still scores nothing. A run of digits past the hand's length, `23`,
now reads as one position per digit.

**The served EV model defaults to round sixteen**, not round eight. The two are indistinguishable
on the ladder (§4.3k), and round sixteen is further along the same alternation. Board models do not
depend on which EV model is mounted beside them, since both share one `Layout`. M15's walk still
opens from round eight and is measured against it, and that is unchanged.

**Errors are named in chess's terms, each unit by its own objective** (`trainer/review.py`).
Every deviation from the model's best is an *inaccuracy*. One outside the band of confidence is a
*mistake*. A mistake costing a point or more where the EV model answers, or **five points of win
probability** where a board model does, is a *blunder*. The two lines differ because by the boards
a board model covers, winning is the objective and points are not. version_5's buckets -- `fine`,
`slight` and `clear error` -- are retired.

**Every summary is two systems, and sums every inaccuracy.** Where the EV model answers, errors are
points, per hand. Where a board model answers, an error *is* win probability, summed as it was
given up and kept off the points line entirely. Mistakes and blunders are counted inside each total,
so the line reconciles with the list of what was shown. Only errors are summed: a split that is
best in `W` and costs points is the right play at its board, not an inaccuracy.

**The profile is built** (`gui/profile.py`, `--profile NAME`, and `report`). It stores each finished
game as its record, credited to the record's own seat whoever dealt first, and splits the
won-lost record on the first deal. `estimate` is §4.6a's early rating, ahead of the lattice: it
re-prices every saved game under the current field. The points system gives a gap a hand to the
bot, converted at §4.3k's exchange rate, 101 rating points a point a hand. The win-rate system gives
win probability given up a game, which needs no exchange. The implied win rate is the first's
expected score less the second's loss, with standard errors across games, and is printed beside the
observed one. It is a proxy and says so: the exchange rate is loose, and the bot is the reference,
not perfect play.

**The drill and the window are built, and with them M19's list.** `gui/drill.py` deals hands from
nil-nil that never finish a game. The role is said before each deal and alternates unless pinned,
stopping happens between hands, and the headline is what was given up a hand, never a score. It
needed one thing below it: `driver.play_hand(seed=...)`, since the view may not reach the deck.
`gui/asking.py` is the bridge between a game on a worker and the window, with no Tk in it: every
question carries a serial and a kind, stale answers are dropped, and `stop` unwinds a blocked
worker. `gui/assets.py` carries version_5's card images, copied into `resources/cards` and
resampled once with Lanczos to three sizes. `gui/app.py` is the window: a profile chosen or typed
in a box, `play`, `drill` or `spectate`, start and stop, an `estimate my play` button that
re-prices the profile off the main thread, the table drawn as cards, and the review log beside it.

**Two of version_5's defects arrived again, and one was new.** Tk objects finalised off the main
thread raised, so `close` drops and collects them there before destroying the window. Then the
fix itself aborted the next test: the window, its widgets and the app hold one another, and a
cycle is freed by whichever thread the collector next runs on. **A Tk interpreter freed off the
thread that made it aborts the process**, so `close` breaks the cycle and collects it on the main
thread. The new one is in testing: the tests run the window withdrawn, so none pops up, and
macOS Tk's `update` waits on events a withdrawn window never gets. They drive the app's own queue
with `drain` and `update_idletasks` instead, and run in 15 s where the `update` loop took two
minutes.

**The bot is not zero against its own review, and an estimate must say so.** A spectated game,
round sixteen against itself outside the band, was charged 17 inaccuracies and 3 blunders, 0.89
points a hand over both seats. Six self-play games put it at **0.247 +/- 0.044 a hand a seat**,
every point of it on lays: 112 discards and 248 lays best, 52 lay inaccuracies (8.04 points), 16
mistakes (8.97) and 6 blunders (11.08). Two causes, and the first was the instrument's:

  * **selection bias.** Each lay's best was the highest of its sampled means, and the maximum of
    noisy means is biased upwards, so near-ties were charged as costs and costs were clipped at
    zero. `rollout.costs` now measures from a fixed reference -- `rollout.preferred`, the card the
    answering rung would most often lay, its mixture's mode inside the window and its highest
    price past it -- and keeps the sign. `Review.reference` makes that card the best whatever the
    worlds favoured, and a deviation is an inaccuracy whatever its sign, so a total is unbiased.
    The mode and not the mixture's value is the reference: from the mixture's value the bot's play
    is free by construction, and the second cause would be hidden rather than measured.
  * **the mixture against its mode.** Inside the window the bot serves the CFR average strategy,
    which keeps weight on actions tried and dropped early in the solve, and the rollout's
    opponent is drawn from the discard's belief rather than the one the head was solved against.
    That is a real disagreement and stays in the number.

**After the change, 20 games (40 seat-games, 200 worlds) put it at 0.043 +/- 0.019 a hand a
seat**, from 0.247: about five-sixths of the old figure was the instrument. No decision reached a
board model, so the `W` baseline is zero by absence, not by measurement. What remains is
measured, not assumed: `python -m version_6.src.gui.profile baseline` plays
self-play games with both seats reviewed and files the rate in `runs/profiles/baseline.json`
under the field's name, and `Profile.estimate` subtracts it, errors added in quadrature. **Only
the exact field name is read**: the name counts the board models mounted, so each board the walk
settles retires the measurement, and an uncalibrated estimate says so.

**The reference is a rank, and a tie is not a preference.** Re-reviewing the first recorded game
found two faults in `rollout.preferred`. Same-rank cards were separate actions, so laying 3S where
the model would lay 3C was an inaccuracy of +0.00 -- but the play reads no suit, and the head
publishes one card of a rank. Weights are now summed by rank, and the chosen card stands for its
rank. And an exact 50/50 -- holding 5C 7H 5D at 8, a row the solve never moved off -- was settled
by the lower card, which named the five and charged the seven for fifteen 2.73 points it did not
lose. Within `TIE` (1e-3) of the heaviest, the tied ranks are now settled by the sampled means,
among themselves only: a maximum over a set the model could not separate, a small bias confined to
where the model has no answer. The game went from +2.00 points (net of that -2.73) to +5.40.

**A summary gives the total leak first, then its parts.** `review.tally` states the net total in
each unit, then blunders, mistakes, inaccuracies inside the band, sampled lays the rollouts
preferred to the model's own card (negative, and on their own line, because they are why a net
total can be smaller than the mistakes inside it), and the split between discards and lays. Each
review line now carries the position it was made in (`phrasing.situation`): the seat and board,
the six dealt for a discard, or the cut, the hand and the play so far, card by card with who laid
it, for a lay. **Credits were then dropped** (`Review.charged`): a total of "+1.20 pts" over a
+1.65 blunder came from two lays the rollouts read 1.40 better than the model's card, and the
person read it, rightly, as gaining on a near-optimal model. A review asks what a decision costs
against a balanced opponent, where nothing beats the model's card; a negative reading is noise, a
mixture's near-equal card, or a model gap. Such lays now count zero in every total and the
profile, are listed as "not counted", and the baseline is re-measured under the same rule so the
upward bias of clipping is subtracted with the rest.

**A credit is rechecked, and a surviving one is a model gap.** Where a lay first reads cheaper
than the model's card, `Advisor.lay` prices the two again over `rollout.RECHECK` = 3000 *fresh*
worlds -- fresh because the first pricing is why the lay was picked, so its luck must not decide
it -- and the chosen card carries the recheck's number. Beating the model's card by more than
twice the recheck's error is severity `GAP`: shown with its position ("model gap -- your 6C beat
the model's 3C by 0.40 pts; not counted against you"), never charged, and counted on its own
summary line. Inside twice the error it stays a not-counted inaccuracy.

**Why the bot does not agree with itself.** At an equilibrium every card a mixture plays is worth
the same, so reviewing the bot from its own mode would read zero inside noise. It does not:
over eight self-play games (148 seat-hands, recheck on, credits clipped) the review charged the
bot 0.106 a seat-hand -- 0.053 from cards inside real mixtures (weight 10% or more) reading worse
than the mode, 0.033 from cards it plays under 10% of the time (an average strategy's leftovers),
0.014 from uniform rows the solve never visited, 0.006 from the temperature on priced rows --
and found seven model gaps, a mixed card beating the mode by more than twice a 3000-world error
(one at 0.43/0.57 by 2.8 points). The mixtures are not indifferent under rollout pricing, so the
baseline is the bot's real distance from its own best card, not a reporting artefact; it stays
subtracted, and is re-measured under the recheck and the clipping.

**The opponent's hand is weighted by its play** (`rollout.Worlds`, `opponent`). The belief drew
the opponent's keep from the discard tables, conditioned only on legality and the floors, so a
keep the model's opponent would have led something else from was drawn as often as one it leads
this card from. Collecting every model gap in 20 self-play games and tracing each one: none sat
off the model's path (the rarest move leading to any of them had probability 3% or more), but
re-weighting each world by the chance the opponent laid what it laid moved most of them into
noise or flipped their sign (9D over AD read 2.15 better, weighted 0.43; JS over 9S read 0.81
better, weighted 0.24 *worse*). Inside the window the head is keyed by held ranks and the public
history, so that factor is one number a rank class and goes into its mass; past it the tail reads
the throw too, so it is taken world by world by acceptance. The likelihood is under the field the
person faces, which is who laid those cards. Re-run over the same 20 games: 16 gaps summing 6.8
points, down from 18 summing 12.0, and two above 0.6 instead of eight. The largest left -- the
dealer's 2 over 3 for a 2-3-4 run, a 0.43/0.57 mixture, by 1.35 +/- 0.07 -- is on-path and is the
model's. The baseline at the same 20 games and seed fell from 0.094 +/- 0.021 to 0.076 +/- 0.019
a hand.

**What is left is mostly card removal between the seats.** The window solve carries one reach
vector a seat and weights a pair of holdings by their product, so the belief about the opponent is
conditioned on the public play but never on the mover's own cards; §4.3's "`sigma` was solved
against §4.2b's global prior" is that choice, made for the discard and never measured on the play.
Each of the 16 surviving gaps was valued exactly (every opponent class, every branch of the
model's mixtures, pegging only) under three beliefs: the real one, the solve's (no removal), and
the mover's four kept cards removed. Summed over the gaps the chosen card beats the model's by 5.44
points under the real belief, 1.16 under the solve's, and 4.93 with only the kept cards removed.
The 2-3-4 case is the clearest: 2H over 3H by +1.31 really, -0.49 under the solve's belief, because
the dealer holding 2-2-3-3 makes the pone's 2-2 a 7% holding and the solve has it at 22%. A best
response for the mover after the lay moves no sum by more than 0.15, so the continuation is not
the cause. Two gaps survive every belief -- the pone's last window lay at g10 (+0.30) and g2
(+0.26), and TS over 9D at g8 (+0.53) -- and are the solve's own; three near 121 (g1, g8 lead, g17)
are read in points that stop at the game's end, which the pegging-only check does not.

**Card removal as a pair weight, prototyped at `CRAMPED`** (`runs/compat_prototype.py`). Every
value in the window solve comes from a leaf matrix `[pone class][dealer class]`, and each row and
column names a whole keep (the held class plus the ranks that seat has laid at the node), so the
joint deal is the product prior times `c(p, d) = prod_r C(S - p_r, d_r) / C(S, d_r)` -- and
multiplying every leaf entry by `c / Z` solves the joint game exactly, at one multiply a pass.
First order: the throw and the starter are not in `c`, and the ply-5 kernel's one-card belief is
still the unconditioned reach. With a three-round prior, 21.3% of leaf cells are impossible
deals. Graded in the weighted game, the strategy trained without the weight is exploitable by
1.08 points a hand (0.58 + 0.50) after 240 steps and 1.07 after 1000; trained with it, 0.14 and
0.09. Its game value moves from -1.89 to -1.15. Three suits exaggerate removal against `STANDARD`'s
four, so this sizes the mechanism and not the standard model's loss.

**Checked exact, three ways, at `MINI` and `CRAMPED`.** `c` against an enumeration of every pair
of disjoint keeps (8.8M and 3.1M deals) agrees to 9e-16, once the constant `C(N, k) / C(N - k, k)`
that `Z` absorbs is put back. The weighted solve's `pair_values` -- a separate kernel that carries
each pair through the tree -- equals `c / Z` times the unweighted one to 1.3e-6 on values up to
16.6, which is float32 leaves and says every row and column was mapped to the right whole keep.
And the weighted root value equals the prior-weighted sum of those pair values to six places.

**At `STANDARD` it costs r16 a tenth of a point** (`runs/compat-standard.py`, r16's own prior).
0.24% of the 322M leaf cells are impossible deals and the largest weight is 1.39 -- four suits
dilute removal, as expected. r16's saved strategy is exploitable by 0.057 a hand in the game it
was solved in and **0.157** in the joint one, and the game's value moves from -1.430 to -1.301. A
fresh 240-step solve with the weight -- one round's budget, about 3.2 s a step and 10.2 GiB --
reaches 0.045 in the joint game, below r16's own figure in its own game. So the abstraction, not
the solve, is most of what is left. Still first order: the ply-5 kernel's belief and the throw
and starter are not in it.

**The ply-5 kernel's belief, per two-card class** (`runs/compat_leaf.py`). In `resolve_21` the
seat holding two cards picks against the one-card seat's reach, one vector for every class it
might hold; the prototype multiplies it by `K[p, d]`, the pair weight of the two whole keeps at
that leaf. Off, it is the original kernel bit for bit; on, 163 rows over 60 `CRAMPED` leaves equal
`boundary.values_at` handed that row's own belief, exactly, and 6.8% of leaf cells change. Graded
in the fully joint game at `CRAMPED`: plain-trained 1.070 and 1.074 at 240 and 1000 steps; with
the leaf weight alone 0.170 and 0.158; with both 0.142 and 0.091. The leaf weight is most of it
and the kernel's belief is the rest, which keeps falling with steps where the other stalls.

**Why no check caught it.** The solve's games were all one game, the independent-seat one, and
every check either lived inside it or could not see a strategy's optimality. `epsilon` is a best
response *within* the window's game (§4.1b). The oracle (§4.3m) solves point-mass pairs, where
both holdings are known and card removal between them has nothing to act on. The EV audit
(§4.3o) compares what the model says a hand pays with what self-play pays: the pair values are
exact for the pair whatever the strategy, so a consistently played suboptimal strategy is priced
right, and self-play has the same flaw on both sides. Ladders and duels are relative, inside one
lineage. Sampling-error work bounds noise, not the definition of the game. §4.3's note that
`sigma` "was solved against §4.2b's global prior" named the approximation and handed it to the
alternation, which repairs the discard prior and not the conditioning on one's own hand; its
cost was never measured. What found it was the first check that priced single decisions under the
real deal -- the review's rollouts and the exact per-position values -- and asked whether a
mixture was indifferent.

**Integrated, off by default** (`model/removal.py`). `boundary.Tabulated(removal=True)` carries
`pair`, the weight of every leaf cell in resolve order (float32, 1.3 GiB at `STANDARD`), and the
two-against-one belief weights, one block per pair of laid multisets -- 49M at `STANDARD` where one
block a leaf was 778M. `resolve` takes the per-class belief always and the leaf weight only when
handed `scale`, because §4.3j's spread reads a board out of each cell and no weight may touch it.
`solver.Compiled` holds `Z` (the prior's total under the root weights) and passes `1 / Z`, and
`pair_values` divides each pair's weight back out, so the discard still reads the value given the
pair and weights pairs by its own hero-conditioned belief. `alternate(removal=True)` builds the
window so and refuses a two-deck window handed in; `tools/fit.py` and `tools/board.py` take
`--removal`. A model's file does not record it -- the run's `--tag` names it, as fidelity is named.
`tests/model/test_removal.py` pins the deal count, the kernel off against the old one bit for bit,
the kernel on against `values_at` row by row, and pair values against the weight divided out cell
by cell (to float32, 1e-6; a wrong mapping misses by whole points).

Re-measured through it at `STANDARD` (`runs/removal-standard.py`): r16 is exploitable by **0.156**
in the full one-deck game (0.157 with the leaf weight alone -- at four suits the kernel's belief
is a rounding error here, unlike `CRAMPED`), and a 240-step one-deck solve from r16's prior reaches
**0.043** (0.045 leaf weight alone), at a value of -1.303 against the two-deck game's -1.430.
1.15% of root pairs are deals one deck cannot make, and their pair values are zero.
A step costs 3.19 s one-deck against 2.87 s two-deck (30 steps each, the same prior), 11%, and
the peak is 10.7 GiB.

**Retrained one-deck, and round eight is the GUI's default.** `tools/fit.py --removal
--tag=-removal` on r16's settings (240 steps, 200,000 deals, seed 5), about 85 minutes a round;
the value settles at -1.306 by round eight, beside the -1.303 the one-deck solve reached from
r16's prior. `tools/duel.py standard-removal-r08 standard-r16` scores **0.5044 +/- 0.0012** over
20,000 pairs -- +3.1 +/- 0.8 Elo -- with a record of **1,208-1,032** in decisive pairs, `+3.72
sigma` on the record alone, and the control exactly 0.5000; against the 4-5 Elo the two-deck
alternation bought from round one to eight. 88.8% of pairs split, so the error is the pairs' own
spread, `sqrt(0.112 / 4) / sqrt(20000)`: read as 40,000 independent games it would be 0.0025 and
the edge 1.8 sigma, which is what pairing buys and why the record's sign test is quoted beside
it. The defaults the window, the terminal and the baseline tool open are now one module,
`gui/defaults.py`, since a baseline is keyed by the field's name and three copies could drift
apart silently. The field is renamed `standard-removal-r08+2`, so it is uncalibrated until its
baseline is measured; the two board models beside it are still the two-deck walk's. **Run by
`runs/walk-removal.sh` after the audits:** a fresh `W_blind` from `standard-removal-r16` (384,000
hands, `runs/wblind-sample.py`, 164 min on eight workers), round eight having been only the early
read, since the walk's objective must be the opening model's own surface and one deck moves the
points it is sampled from; then `tools/board.py --removal --tag=-removal` against it, into
`runs/boards-removal`, because `field.finals` refuses two walks in one directory and the GUI would
fail at the first removal board.

**Round sixteen finished, and is now the default.** Round 16: value -1.3033, settled 0.0006, 23.4 h
for the sixteen rounds -- the two-deck run's end (0.0007) on the same path. `runs/grade-removal.py`
grades each in the one-deck game: two-deck r16 `epsilon` 0.092 pone + 0.064 dealer = **0.156**;
removal r08 0.028 + 0.016 = **0.044**, value -1.3059; removal r16 0.028 + 0.016 = **0.044**,
value -1.3031, the one-deck solve's 0.043 reproduced. Under r16's discards instead of their own
the removal models read 0.047-0.048, so the discard is little of the gap and the play most of it.
Rounds eight and sixteen are equally exploitable and sixteen sits nearer the equilibrium value, so
`gui/defaults.py` names `standard-removal-r16`; the field is `standard-removal-r16+2`, uncalibrated
until its baseline is measured, and no direct duel of r16 has been run.

**The audits cannot see the edge.** `tools/audit.py`, seed 0, said against paid pone pegging: removal
r08 self (20,000 hands) -1.340 / -1.292, gap +0.048 +/- 0.018; two-deck r16 self -1.333 / -1.303,
+0.030 +/- 0.018; removal pone against r16 dealer (15,000, `--dealer`) -1.341 / -1.303, +0.037 +/-
0.021; r16 pone against removal dealer -1.335 / -1.313, +0.022 +/- 0.021. Every other row is inside
its error but heels, which `said` leaves out. Both models over-predict the pone's pegging loss by a
few hundredths and neither more than the other; the removal pegging edge the duel implies (the
divergence total, about 0.05 a hand over both seats) is one audit error, so these runs neither
confirm it nor contradict it. The duel and the one-deck grading are the instruments that resolve it.

**The removal surface differs only where the first point of the play decides the game.**
`runs/surface-compare.py` reads `wblind-standard-removal-r16` against `wblind-standard-r08-pooled`,
each error from its own blocks' spread (the two-deck one from its `-b` half's 24 blocks, scaled to
the pooled count). A hand's totals do not move: pone 10.163 -> 10.176 (+0.013 +/- 0.010), dealer
16.217 -> 16.226 (+0.008 +/- 0.012), the dealer's edge 6.055 -> 6.050. Nor does `W` through the
middle game: every sampled board to (115, 115) is inside 2.5 sigma, and the mean change over the
6,676 boards in play (`W` in 0.01-0.99) is 0.0005. The corner does: (120, 120) 0.3871 -> 0.3814,
**-0.0056 +/- 0.0011 (-4.9 sigma)**, and (118, 120) 0.1439 -> 0.1397 (-6.6 sigma), the largest
anywhere; 50 boards in play are past 3 sigma against about 18 by chance, gathered there. Those are
boards a hand's first award settles, and the first award comes off the opening of the play, where
the two models differ most (window overlap 0.898): one deck, the dealer takes the first point about
half a percentage point more often. Everywhere else a hand's award distribution integrates many
lays and the shifts cancel. So the objective moves by at most about 0.006, at the boards whose
edges are near 0.07 -- the two-deck boards were not badly mis-aimed for a one-deck EV model, and the
corner, where the walk starts, is exactly where the rebuilt surface counts.

**The walk is running.** `(120, 120)` round one against `standard-removal-r16`: pone **+0.0736 +/-
0.0039**, dealer +0.0034 +/- 0.0039, `epsilon` 0.00028 / 0.00031 -- the two-deck walk's first round
read +0.0722 / +0.0109. Rounds two and three alternate the seats as the two-deck board did (r03 over
r02: dealer +0.147 here, +0.117 there), about 3.2 h a round and 15 min a duel, peak near 9 GiB.

**Shells 0 and 1 settled in five rounds a board, and the walk now trains at least three.** Final
round against the EV model, pone / dealer: `(120, 120)` +0.0767 / +0.0722 (two-deck +0.0744 /
+0.0803), `(119, 120)` +0.0781 / +0.0435 (two-deck +0.0804 / +0.0460), `(120, 119)` +0.0523 /
+0.0790 (no two-deck reading: that walk stopped before it). The seat on 120 against one on 119
gains least, +0.044 and +0.052, while the seat on 119 gains +0.078 and +0.079 in either chair --
the same as the corner -- so shell 1 averages +0.063 against the corner's +0.074, 15% down.

**In a whole game the three boards are worth +0.42 +/- 0.01 Elo** (`runs/shell-value.py`). Reach is
exact given the removal surface's award distribution -- 9.08 hands a game, each of the three
boards one game in about 670, against §4.3q's sampled one in 500 at the corner -- and a seat's
reading is half the win it measures, so a board is worth `reach * (g_pone + g_dealer)`: +0.155,
+0.125 and +0.138 Elo. Near the target every board is reached about equally often, so a shell is
worth about 0.13 Elo a board times its decay, at about 18 h a board.

**The first rounds are not monotone, which is why the floor is three.**
at all three boards the dealer lost 0.046 to 0.060 to round two and won 0.117 to 0.153 back in
round three, so a board whose round one or two happened to read under `EDGE` would have stopped
on the swing rather than on convergence. `--min-rounds` (`MINIMUM`, three) is the floor below
which the edge is not read; every board so far ran past it, so the shells already written replay
unchanged. `runs/walk-removal-restart.sh` restarts the walk once shell 1 settles, since the
running process loaded `board.py` before the floor existed.

**The walk is stopped at shell 2, for the pegging.** At about 0.13 Elo a board the walk is the
cheapest gain left only if the play has none bigger, so the compute went to two questions about
the play: what the tail's deck prior costs, and what the head's blindness to the starter costs.
No shell-2 file was written; rerunning `runs/walk-removal.sh` resumes there with the floor.

**What the board models change, as a first look at storing many** (`runs/shell-compress.py`, the
four settled boards against r16, every figure weighted by r16's own self-play reach):

* **They change most of play, and by a lot.** Mean TV from r16's mixture 0.34-0.37 a decision;
  the mode moves at 37-40% of play; 63% of play sits in rows moved by over 0.05 and 56-58% by over
  0.2. By count it is a quarter of the 4.8 M reached rows (26-28%), and the moves are bimodal -- a
  row either keeps r16's mixture or leaves it by more than 0.2.
* **The boards move together, but not as one.** Cosines between their deltas 0.61-0.79, lowest
  for 118-120; a shared basis of one direction holds 78% of the energy, two 89%, three 95%.
* **A sparse delta is about 35 MiB a board** at 16 bits (index plus actions, every row past 0.005;
  error 0.0003 TV a decision), against 98 MiB for a whole sigma: 2.8x, and the threshold barely
  matters because the moves are bimodal.
* **The values are not the EV model's points rescaled.** A board's `pairs` (its `W`) fitted as
  `a + b * points` over r16's play explains 4-8% of their variance: near the target the value is
  who crosses first, which a mean cannot carry. They have to be stored per board, or rebuilt from
  something board-free -- `spread`, the boards each pair's play leaves, read through `W`.

**The boards against each other** (`runs/shell-compress2.py`, same weighting; MiB at 16 bits,
rows past TV 0.01):

* **A diff through 120-120 halves the storage.** Every board from r16 is 142 MiB for the four;
  r16 -> 120-120 (35 MiB) and 120-120 -> each other board (11-17 MiB) is 75, and the minimum
  spanning tree over all five models is exactly that tree. A board is a third as far from 120-120
  as from r16 -- 27-42% of play moved against 66-68% -- and 118-120 is the furthest (17 MiB).
* **A dictionary a row is a little smaller again: 65 MiB.** Each row's five mixtures clustered
  within 0.01: 72% of rows (26% of play) need one, 17% two, 11% three or more. The commonest
  sharing is "every board one mixture, r16 another" at 27% of play -- a canonical end-game
  mixture is real there, and the rest is board by board. **It has not saturated**: distinct
  mixtures a row, by play, go 1.67, 1.92, 2.14, 2.42 as boards are added.
* **The discard differs almost everywhere.** On 2,000 sampled hands a seat each board keeps
  other cards than r16 on 89-95% of them; boards differ from each other on 39-69%, 120-120 nearest
  the shell-one boards. Across the four boards a hand needs 2-3 distinct keeps; exact-keep
  disagreement counts near ties as differences, so these are upper figures.

**No cheap default carries a board's discard** (`runs/shell-discard-default.py`, 800 hands a seat,
each default scored on the board's own valuation; regret in win probability). A board's discard is
its `W` over four distributions -- the show and crib (exact), the opponent's tables and the play's
spread (trained) -- so the defaults keep `W` and swap the trained parts:

| default | same keep | mean regret | hands needing an override (regret > 1e-4) |
|---|---|---|---|
| r16's discard (points) | 6-12% | 0.05-0.15 | 87-93% |
| `count`: `W`, no pegging, r16's tables | 18-34% | 0.02-0.11 | 66-82% |
| a neighbouring board's spread and tables | 30-69% | 0.003-0.06 | 32-73% |

**The pegging is what makes a board's discard its own.** A counting race with nothing trained
loses 2-11% of a game a hand there; borrowing a neighbour's spread cuts that to 0.3-4%, and
keeping the target's own opponent tables beside the borrowed spread changes almost nothing (within
a few points either way), so the tables carry little and the spread carries the board. The
overrides barely move between floors of 1e-6 and 1e-3: the misses are real choices, not ties. A
dictionary of exceptions over any of these defaults would store a third to most of the hands.

**A learned model of the discard reaches 2x; no written rule does** (`runs/discard-model-data.py`,
`runs/discard-model-fit.py`). Five boards, 5,000 hands a seat each, 50 board-free features a split
(the EV tables' numbers, the cards kept and thrown, the seats' needs); a scorer picks the best of
the 15. A board's discards are a table over 962,988 six-card hands (3.91 bits a hand); a model is
priced as its bytes spread over the five tables plus its exceptions (regret over 1e-4), counted on
hands it was not fitted to, which stand for the 99.5% of each table the sample is not:

| model | bytes | unseen: same keep | exceptions | bits a hand | against the table |
|---|---|---|---|---|---|
| best EV pegging (rule) | 0 | 31% | 68% | 3.51 | 1.11x |
| trees 300 x 63 | 330 KiB | 59% | 39% | 2.71 | 1.44x |
| trees 1000 x 255 | 4.4 MiB | 70% | 22% | 5.40 | 0.72x |
| net 64 x 32 | 11 KiB | 57% | 37% | 2.35 | 1.67x |
| **net 256 x 128** | **90 KiB** | **65%** | **27%** | **1.92** | **2.04x** |
| net 1024 x 512 | 1.1 MiB | 70% | 21% | 2.48 | 1.58x |

A network is far cheaper than trees for the same fit, and the best is a 90 KiB one at 2.04x; a
miss there costs 0.7% of a game. Fitted on 0.5% of the table, so the unseen rate is the honest
figure and should fall with more data: a model fitted to whole tables, and to more boards to
spread over, is where this has room.

**Parked, not pursued** (2026-12-30): 2x at pilot scale is not enough to carry a model's
complexity. The per-position dictionary is the format to judge first, re-measured as shells 3
and 4 arrive (`runs/shell-compress2.py`); the pilot's scripts stay for a later look.

**A board round was 60% one core, and a deal was 55% interpreter** (2026-12-29). A walk round is
about 3.3 h: the discard sweep, 1.2 h on ten workers, and the 2,000-step solve, about 2 h on one
core -- `alternate`'s workers reach the sweep only, which was right at 240 steps and is not at
2,000. Three changes, each **bit for bit** what it replaced (tests in `tests/jit/test_fold.py`,
`tests/model/test_pairs.py`), so no trained model or sweep count moves:

* **the boundary resolve across threads** (`sweep.resolve_sweep_parallel`), most of a solve step:
  672,421 independent leaves, each run with its own scratch. `workqueue` is the threading layer and
  forked duel workers run it safely;
* **the board fold and the opponent's show compiled** (`jit/fold.py`): 28% and 27% of a deal, two
  Python loops over the opponent's classes. The one `ndarray.sum` is numpy's pairwise order written
  out, which is what keeps it exact;
* **the crib's rank-only score tabulated per split** (`show.ranked_crib`): fifteens, pairs and runs
  read ranks alone and the hero's two are fixed, so 13^3 counts replace ~48,000 a split; flush and
  nobs stay per card.

A board-model deal fell from about 315 ms to 70 ms (on a machine already running two walks), so a
round's sweep should fall from 1.2 h to about 0.3 h.

**The step, profiled at `STANDARD`** (`runs/cfr-profile.py`, the walk's one-deck window at
119-119, an idle machine; seconds a step):

| threads | step | resolve | match | forward | backward | observe |
|---|---|---|---|---|---|---|
| 1 | 3.055 | 2.139 | 0.104 | 0.113 | 0.575 | 0.124 |
| 2 | 1.845 | 0.965 | 0.101 | 0.106 | 0.569 | 0.103 |
| 4 | 1.447 | 0.540 | 0.101 | 0.105 | 0.579 | 0.120 |
| 8 | 1.210 | 0.307 | 0.103 | 0.111 | 0.577 | 0.113 |
| 14 | 1.157 | 0.242 | 0.103 | 0.113 | 0.587 | 0.112 |

The resolve scales 8.8x on fourteen threads and the step 2.6x. **Every parallel kernel is capped
at eight** (`jit/threads.capped`), so a training run leaves the machine room for other work.

**Then a code pass over the step** (`runs/cfr-profile2.log`, each bit for bit the code it replaced,
checked over 30 solve steps against the previous `cfr.py` and in `tests/model/test_pairs.py`):

| change | before | after |
|---|---|---|
| the belief update compiled in place (`cfr.observe`) | 0.100 | 0.019 |
| leaf values in one row-major pass, across threads (`cfr.leaf_values`) | 0.493 | 0.311 |
| the one-deck weight written with each leaf, not a second serial pass | 0.053 | 0 |
| regret matching across threads, a node's rows being its own | 0.101 | 0.014 |
| `resolve_12` skipping an unneeded swapped resolve | -- | not done: 96.8% need it |

**A step at eight threads is 0.729 s** -- resolve 0.273, match 0.014, forward 0.112, backward
0.311, observe 0.019 -- against 3.06 s serial before any of this: 2,000 steps in 0.41 h, not 1.7 h.
What is left serial is the tree itself: `forward` and the non-leaf half of `backward` walk the
window parent to child, about 0.4 s a step, and threading them means splitting the walk by depth.

Boards of one total never reach each other, so
`tools/board.py --boards` splits a shell across processes sharing `--into`; shell 2 runs that way.

**Shells 0 and 1 read again on the posterior tail, and nothing moves** (`runs/shell-reach.py`,
`shell-reach.log`). Every walk reading predates `REACH`, so both chairs had played the deck prior
at five gone. Each settled board's round five, read against the EV model exactly as the walk read
it -- same field, 5,600 pairs, duel seed 0 -- and set against the old reading pair for pair: the
largest shift is 0.0019 (119-120's dealer, -2.7 sigma) and the three boards together are still
**+0.418 +/- 0.009 Elo** in a whole game, to the third place. Near the target a hand is mostly
decided before five cards are gone, so the tail's prior hardly reaches these boards; the edge
stands as measured. Shell 2 trains with every duel on the posterior (`runs/walk-shell2.sh`).

**`runs/cut-tail-value.py` priced both, on 10,000 self-play hands of removal r16 at nil-nil.**
Every lay with two ranks to choose from was priced by paired rollouts (`trainer/rollout.py`, 200
worlds), scored twice: against worlds from the posterior (the "belief" lines) and against the
opponent's real cards, 16 continuations a card (the "truth" lines). Inside the window the best
card at the real cut, and the best card averaged over 20 cuts drawn from the unseen, are both
measured against the head's own mixture; past it, the best card against the tail's. Per hand,
summed over both seats' decisions, so **one player's gain is half of each figure**, about 50 Elo
a point a hand rather than §4.3k's 101 a player:

| | belief | truth |
|---|---|---|
| window, best at the real cut over the head | +0.0722 +/- 0.0023 | +0.0919 +/- 0.0201 |
| window, best over cuts over the head | +0.0583 +/- 0.0024 | +0.0566 +/- 0.0199 |
| window, the cut itself (difference) | +0.0139 +/- 0.0022 | +0.0352 +/- 0.0232 |
| tail, best under the posterior over the tail | +0.0875 +/- 0.0037 | +0.0814 +/- 0.0068 |

**The tail's loss is the deck prior, and it lives at one decision.** Every gain is at five cards
gone, the mover holding two against one. At six gone nothing unknown is left, the tail is exact,
and the rollouts agree with it to the last decision (45 of 45 in the first 500 hands). About
0.04 points a player-hand, roughly 4 Elo -- thirty walk boards' worth.

**So the tail can read the posterior** (`Solved(prior=REACH)`, served as `<name>+reach`). The prior
over the opponent's four is `discard.keep_belief` from its seat's tables, the same the discard is
priced against; a keep survives if it holds the ranks laid and its rest clears the floor and the
pool; and it is weighted by the head's chance of each lay it made, read by `Mounted.by_rank`,
which is `weights` without a seat's state around it. That is `rollout.Worlds`'s posterior read
exactly, and on 43 tail decisions of real play the two agree class for class to 0.0, at 5 ms a
decision; it moves the tail's card at 16 of them. Play the model gives no weight to falls back to
the deck, because a human can make it. **It wins: 0.5086 +/- 0.0006 over 20,000 pairs, +5.96 Elo**
(`runs/duel-reach-r16.log`, `tools/duel.py ...r16.npz+reach ...r16.npz`), 451-108 in decisive
pairs, the control exactly 0.5000 -- above the audit's halved 4 Elo, as a tail that answers better
at five gone also leaves its own sixth and seventh lays better placed.

**`REACH` is now the default, and no retrain follows from it.** The solve's own tail already
chooses against the posterior -- `jit/sweep.resolve_21` reads the one-card seat's reach, card
removal folded in through `kw` -- so the pair values r16's discard was priced against assumed this
tail all along, and the deck prior was a gap between the served bot and its own training. The
shipped player keeps the artifact's name; the old one is `<name>+deck` (`tools/duel.py ...+deck`).
**Every rating, duel and walk reading dated before this switch played the deck tail**, both seats
alike, so the edges stand as measured but are not this player's. The review's rollouts replay the
bot (`rollout.values`'s runner copies the prior), which cost 8x at first; with the keep filter
vectorized over `removal.counts` and the keep prior cached per hand seen, a 200-world review
reads 0.94 s a decision against the deck tail's 0.63.

**Whether the alternation needs the cut** is `runs/cut-pairs.py`: the discard is before the cut,
so it prices a pair against `sum_s P(s | p, d) V_s[p, d]`. If that matches the blind head's
`V[p, d]` -- in the game's value, per pair, and in r16's throws -- the rounds can solve blind and
only the shipped round needs per-cut heads.

**Knowing the cut is worth +0.0025 a player-hand, +0.26 Elo** (`runs/cut-heads-eval.log`). Every
rank gains in both seats, from +0.0009 / +0.0009 at the king to +0.0053 / +0.0058 at the five,
weighted pone +0.0026 and dealer +0.0025; against r16 the same to the fourth place, and the blind
control against r16 reads +0.0000 -- so r16's head is the control's equal and the gain is the cut,
not a fresher prior. The rollout audit's 0.018 +/- 0.012 a player-hand was a best response to a
fixed continuation, 1.3 sigma above this; an equilibrium head that sees the cut takes a seventh of
it. About two walk boards, for 13 solves of 14 minutes and thirteen heads to serve.

**And it does not move the equilibrium the discard prices against** (`runs/cut-pairs.log`). The
game's value cut-mixed is -1.30323 against blind -1.30310, a difference of -0.00012; the
conditioned masses sum to exactly 44 times the blind one. Per pair the two differ by 0.10 mean
absolute (rms 0.19), most of it two 0.04-epsilon solves disagreeing on individual cells, but
priced through r16's discard on 4,000 deals a seat the throw changes on 0.73% of pone and 0.38%
of dealer deals, at 0.00005 and 0.00002 a deal by the cut-mixed price. **So the alternation solves
blind**, and per-cut heads, if shipped, are solved once against the final round's keeps --
about +13% on an EV run (13 x 14 min against 16 rounds of 88 min).

**Per-cut heads are not shipped.** +0.26 Elo does not pay for thirteen more heads in memory (2.7
GiB at `float32`) and a serving path keyed on the starter. The head stays blind to the cut by
decision rather than by omission; `removal.pair(starter=)` and `Tabulated.condition` stay as the
instrument that measured it, and `runs/cut-heads/` holds the thirteen solves.

**The discard's training mixture is stale rounds, not close throws** (`runs/discard-mix.py`,
stopped at 4,000 hands of the 12,000 planned once the answer was clear). The saved counts are the
`1/t` mean of sixteen argmax sweeps, so a hand's mixture is the share of rounds that chose each
throw. Each round's choice is rebuilt per hand -- `discard.choose` under round `N`'s pairs against
the tables saved after `N - 1`, round one's against the show-only seed sweep -- on the first hands
of the training sample, which a uniform draw of distinct deals already weights by class frequency
(its distance to the exact six-card class frequencies equals a true weighted draw's, 0.416 / 0.415
at 12,000 and 0.105 / 0.106 at 200,000). The rebuild is right: each round's keeps sit as far from
the file's own sweep as a same-size draw does (round 16 pone 0.205 against 0.214). Priced by
served r16:

| points a hand | pone | dealer |
|---|---|---|
| hands whose mixture mixes | 15.9% | 11.3% |
| gap, the mixture against r16's best throw | 0.00190 +/- 0.00010 | 0.00144 +/- 0.00010 |
| of it stale: rounds 13-16 all on the best | 0.00180 (14.4% of hands) | 0.00143 (10.8%) |
| of it live: late rounds still disagree | 0.00010 (1.4%) | 0.00001 (0.5%) |
| round 16's own choice against the best | 0.05% of hands, 0.00000 | 0.00% |
| mixing only rounds 9-16 | 0.00008 | 0.00001 |

About 0.0017 a player-hand, **0.17 Elo**, 97% of it rounds one to four not yet averaged out --
choices change on 14% of pone hands from round one to two and under 1% after round five -- and
every live hand alternates between throws within 0.05. The served bot pays none of it, since it
plays r16's best throw; what the stale mass touches is the opponent model and the play's prior.
**A fresh run opened from r16's counts would clear it and is not worth 23 h for about 0.2 Elo**,
inside what a 20,000-pair duel resolves; the `1/t` schedule stands. Nor is the cheap version taken
-- r16's counts with rounds one to four subtracted, `(16 c_16 - 4 c_4) / 12`, exact because every
`Counts` field is linear, and the play re-solved once against them: under an hour, but a second
kind of model file for well under 0.2 Elo.

**A served discard prices the hand's suit class** (`discard.suit_canonical`, read by
`Solved.throws` and `Solved.expected`). The rules are symmetric in the suits, but the opponent
tables are tallied by card from a 200,000-hand sample, so r16 priced a hand and its suit
relabellings apart: a median 0.012 points and at most 0.029 over 300 random hands, picking a
different throw on 2 in 300 pone and 1 in 300 dealer hands at 0.00001 points a hand. That is the
sample's noise rather than anything the model knows, so the bot now prices the canonical
relabelling -- suits ordered by their rank masks, largest first -- and maps the throws back, and two
hands that differ by suits throw alike. Throws a suit swap maps onto each other are then exactly
tied, and the sharp rule splits evenly between them, as it does any tie. It is also what makes
cribbage_io's discard table, one row per suit class (962,988 of them, `tools/export_io.py`), agree
with this bot to float32 rounding on every dealt hand. Training is untouched: the sweep still
chooses on the dealt hand.

**cribbage_io serves the head as data** (`tools/export_io.py head`). Only the 79,649 nodes where a
seat acts are shipped -- a leaf answers nothing, so an edge into one is written as leaving -- with
each node's support as one bit per holding class and each row's ranks, largest weight last and
implied. The other weights are coded as `round(-ln w / 1.5e-4)` in 16 bits: logarithmic because the
review's tiers read a reach's order of magnitude, and a relative error under 1e-4 down to the
head's smallest weight (3.5e-4). 8.4 million weights pack to 3.7 MB, and the browser's replay of
`window.locate` agrees with `Mounted.by_rank` on 3,900 lookups, off the main lines and across goes. Its
rules engine is checked the same way: `export_io.py rules` plays 3,000 random hands through
`rules.hand.Hand` as the driver does, and the TypeScript port matches every peg, go, show item and
ending.
The tail and the posterior follow (`export_io.py tail`): each seat's keep marginal and its
six-to-keep table (30,000 nonzeros a seat, 216 kB) are all the opponent model needs beyond the
head, and on 1,881 self-play decisions -- a quarter of lays random, a third near 121 -- the port
matches `Solved.lays`, `_mass`, `own` and `line` to the head's weight code.
The review is ported too (`export_io.py review`: 40 self-play lays priced over 1,000 worlds), and
the port's costs agree within sampling (70 card costs at z = 0.01 +- 0.86). TypeScript prices a
200-world lay in about 200 ms on one thread -- faster than this package's 0.94 s -- and scales
linearly over workers, so the site needs no compiled core.
**And the port plays as the model does** (`tools/duel_io.py`): the site's bot, run in Node over a
pipe, against `Solved` on r16 over 2,000 paired games scores 0.5020 +/- 0.0037 (+0.54 sigma, 115-107
in the 222 decisive pairs), and the port against itself exactly 0.5000.

**Re-solving off the trained lines, prototyped** (`runs/resolve-proto.py`, `resolve-proto.json`).
A CFR over a window node's subtree only -- the human's holding uniform over what the bot can see,
the bot's the model's own posterior from the human's seat, leaves by the exact tail -- after a
random card injected at ply one or two, 40 positions:

| cards laid | subtree cells | leaves (s) | ms an iteration | blueprint's gap | re-solved, 100 iterations |
|---|---|---|---|---|---|
| 2 | 4.3 M | 9.0 | 44 | 0.740 | 0.023 |
| 3 | 0.34 M | 0.70 | 3.0 | 0.306 | 0.009 |
| 4 | 19 K | 0.03 | 0.1 | 0.072 | 0.003 |

(gaps are the subgame's exploitability, both seats best-responding, in points, medians; times
are this prototype's Python, not tuned). 100 iterations are enough; re-conditioning the leaves on
the solved reach at 100 moved the subgame and the gap rose again by 400, so it is dropped. The
blueprint's gap is read under the re-solve's ranges, which it was not trained for, so part of it is
the ranges and not the training: the re-solve is gated on the tier for that reason. On the user's
26 games no bot decision with fewer than three cards laid was off its trained lines (357 of 357
standard); with three or more, 20 window decisions were low or unreliable, and 43 in the tail,
where the fix is the deck belief rather than a solve.

**Played against `Solved`, the belief decides the sign** (`runs/resolve-lattice.py`, the lattice
over paired hands, 3,000 hands a seating a chunk; `resolve-lattice.log`, `resolve-ablation.log`).
Gated on combined reach below 1e-6 with three or more cards laid, 100 iterations:

| variant | chunks | acts in | share vs `Solved` | rating points |
|---|---|---|---|---|
| full: uniform range in the re-solve, deck tail | 14 | 19.7% | 0.49559 +/- 0.00028 | -3.07 +/- 0.20 |
| A: re-solve on the posterior, no deck tail | 11 | 7.8% | 0.50056 +/- 0.00011 | +0.39 +/- 0.08 |
| B: deck belief in the tail only | 12 | 19.0% | 0.49685 +/- 0.00020 | -2.19 +/- 0.14 |
| C: A, ply-5 leaves on the blueprint's reach | 14 | 7.7% | 0.50053 +/- 0.00013 | +0.37 +/- 0.09 |

(A and B stopped early by hand at 23 of 32 chunks; means of the chunk shares.) Low combined reach
is mostly the bot's own rare holding, not the opponent leaving the model, so throwing away the
posterior costs EV against an opponent who played the model: B loses outright, and the uniform range
inside the re-solve costs about another 1.2 by subtraction. A is the design's intent -- an
equilibrium opponent who happened onto an under-trained node -- and gains a little. Two gaps remain
in A: its ply-5 leaves weigh the one-card guess flat (`value_leaves` with no reach) where the trainer
and the bot's tail use the posterior, and its opponent range is conditioned on the bot's own cards,
so it is unsafe subgame solving. The first gap is closed in C (`leaf_belief`): the blueprint is
played forward from the re-solve's ranges and its reach weighs the one-card guess, at no cost (0.52 s
a hand it acts on). C beats `Solved` at 4 sigma, but paired with A on the 11 deals both played it is
+0.08 +/- 0.08 rating points (8 of 11 ahead), so the flat leaf belief was costing little. Modelling
the opponent as a blunderer, or testing against one, is out of scope: the solver assumes a
near-optimal opponent.

**C is exploitable, so the served re-solve is the safe one** (`Resolving`, `safe=True`, now the
default and what `bot/field.open_field` serves). Measured against each opponent holding's best
response to the head at the node -- its bound -- C's best-off holding gained a median 0.18 points,
0.77 at the 90th percentile and 3.4 at worst, on 24 re-solved positions: beating `Solved`, it was
more exploitable than the head it replaced. The safe form is Burch et al.'s gadget: both seats on
public ranges, the opponent's half blended with every holding the node admits (`SAFE_MIX` 0.5;
0.05 left a fifth of solves over their bound after 400 passes), each holding free to take its
bound at the root, CFR+ for 200 passes. The bound is then certified: where the worst holding still
beats it by over 0.01, the head's plan is played with probability `1 - 0.01 / worst`, which caps
every holding at 0.01 since a best response to a mixture of plans earns at most the mixture. One
solve a hand, followed to the window's end. On C's own 14 seeds (`runs/resolve-safe.log`):

| variant | share vs `Solved` | rating points | head mixed in | worst excess, median / 99th |
|---|---|---|---|---|
| S, `SAFE_MIX` 0.5 | 0.50018 +/- 0.00012 | +0.12 +/- 0.08 | 22.9%, mean 0.10 | 0.003 / 0.067 |
| S2, 0.2 | 0.50015 +/- 0.00013 | +0.11 +/- 0.09 | 36.0%, mean 0.18 | 0.006 / 0.099 |

Paired with C deal for deal, S gives back 0.24 +/- 0.07 rating points: C's extra was exploiting an
opponent that plays the model, which `Solved` always does. S keeps a small gain over the head with
no holding of the opponent more than 0.01 better off; 0.71 s a hand it acts on, 7.7% of hands.

**C is ported to the site** (`cribbage_io/src/model/resolve.ts`), for the bot's play and for the
review, which prices a qualifying lay off the re-solve's own values instead of playouts and labels
it re-solved. It builds the subtree from the shipped head's nodes over full rank-multiset class
spaces, skipping holdings no strategy brings to an ending. Against C on the same positions
(`runs/resolve-parity.py`, 57 over 400 hands) every best-valued card agrees but two near-ties
(gaps 0.000 and 0.007), with one value off by 0.11; in Node a re-solve takes a median 408 ms with
three cards down and 24 ms with four, inside the 2 s budget.

**Past 90 the EV model is shown and not counted** (`review.HORIZON`, `ENDGAME`). Where no board
model answers, the review falls back to the EV model, which reads no board -- and a user's game
showed what that costs near the end: dealer on 118 against a pone on 117 holding four to count
first, kept 5-A-2-3 for the pegging, pegged five and won, and was charged a 1.06-point blunder for
not keeping 6-A-2-3. Once either seat is past 90 at the deal, an EV-priced decision is now told with
that reason and left out of every total (`erred` is false, so `tally`, the profile and its estimate
skip it). A board model's review at a board it covers still counts, since it plays the race.

**A price in points is the whole hand, played from nil-nil** (`rollout.play_out`). The rollout
rebuilt the hand at the real board, so near 121 a hand that ended the game stopped counting the
opponent's show and crib, and that never-counted total landed in the points differential. A user
found it as a 5.26-point "model gap": pone on 110 against 106, holding 7-Q-6 after 8-7, cut 5H; the
head plays 7C with 0.995 of its mass, and the rollouts priced 6H (the run) 5.17 better at the real
board, 2.48 better averaged over cuts -- and 0.35 *worse* at 0-0 and at 60-56. The model was right
for EV; the run took the pone's show past 121 and the dealer's 14 never counted. Points rollouts now
play from 0-0 (the EV model reads no board, so its play is unchanged); `W` rollouts keep the real
board, since reaching it is what `W` measures.

**The head is untrained off its own path, and averaging cannot fix that** (`runs/linear-average.py`).
A user's note found the dealer holding 4-J-Q after A-J-A (count 12) mixing 25/34/41 over 4/J/Q,
where the rollouts price the 4 0.70 better at the real cut and 0.73 cut-blind, and the solve's own
game, read exactly, prices it 0.95 better (-0.08 against +0.90 and +0.87, pone-side). The dealer's
own reach there is 6e-6 against the pone's 1e-2: the user got there by laying J on the ace, which
the review had flagged. CFR's regrets, weighted by the opponent's reach, did learn -- the last
iterate plays the 4 with all its mass -- but the average strategy is weighted by the mover's own
reach, which vanished as the dealer stopped making that lay, so the node's average froze at the
early, near-uniform iterates. Linear averaging (iteration `t` weighted `t`) does not unfreeze it
(31/32/37) and is worse overall: epsilon 0.0429 + 0.0104 = **0.0533** against uniform averaging's
0.0277 + 0.0158 = 0.0435 at the same prior and steps; the last iterate alone reads 0.356. So the
served head stays uniformly averaged, and the cost lands where a person deviates: a review's "best"
card after one's own off-path lay is the head's, and the head has no answer there.

**How far the head is from equilibrium, position by position** (`runs/node-gaps.py`). One CFR
pass with learning on, into scratch arrays, reads every holding's local gap at every window node --
how much the best card beats the head's mixture in the solve's own game, per unit of the opponent's
reach -- over 2,565,856 reachable decisions with a choice. Weighted by how often play reaches them,
the median gap is 0.006 and the mean 0.011, and 1% of play is off by more than 0.1: r16 is close to
equilibrium where it is played. Unweighted, 39% of reachable decisions are off by more than 0.25,
and they are 0.3% of play. The divide is the mover's own reach, the average strategy's weight:

| own reach | decisions | play | mean gap | 90% | over 0.25 |
|---|---|---|---|---|---|
| above 1e-3 | 4.0% | 56.2% | 0.020 | 0.041 | 1.3% |
| 1e-4 to 1e-3 | 16.1% | 39.8% | 0.022 | 0.042 | 1.6% |
| 1e-5 to 1e-4 | 13.0% | 3.6% | 0.066 | 0.163 | 6.7% |
| 1e-6 to 1e-5 | 23.2% | 0.28% | 0.456 | 1.225 | 48.6% |
| below 1e-6 | 43.7% | 0.05% | 0.52-0.58 | 1.25-1.39 | 58-61% |

Below about 1e-5 the head is untrained -- note 2's dealer sat at 6e-6 -- and above 1e-4 it is within
a few hundredths. On the 22 games of one user's profile, 80% of their window decisions with a
choice had own reach above 1e-4, 8% between 1e-5 and 1e-4, 7.6% below 1e-5 and 4.8% at zero (after
a keep or lay the model never makes): the 12% a review cannot price against the head. A per-lay
probability threshold is the wrong measure -- at 5% it would have excused 38%, most of it keeps the
model would not make from that six but meets often enough from others to have trained.

**So a reviewed lay carries the model's own reach, in three tiers** (`Solved.line`,
`Review.reach`, `Review.confidence`). The reach is the keep's prior times the head's chance of each
lay the chooser made inside the window. **Standard** at 1e-4 and above; **low confidence** from 1e-5 to
1e-4, counted and said so; **unreliable** below 1e-5, told and never counted, and measured against
the rollouts' own best rather than the head's card, which is untrained there -- note 2 reads "the
rollouts read 4H best, +0.63 over your QS" when the model's card is played, and "the rollouts agree
with your card" for the 4. **The tier rides the rest of the hand**: the reach only falls, the tail's
lays add no factor, and the last three lays are priced from beliefs and a continuation the window's
lays set up, so a hand once unsettled stays unsettled through its last lay. Discards carry none and
count as before, being priced exactly.

**Superseded: the tier now reads both seats' reach** (`Solved.line` is `own` times the opponent's
factor, the summed `_mass` of `reach`'s posterior; `review.CONFIDENT, UNTRAINED = 1e-6, 1e-7`). Own
reach alone left a hole: after the opponent's blunder every decision still read standard, though
the position is one the model's own play seldom reaches. The product is how often play reaches the
decision -- exactly node-gaps' weight -- and it separates the trained from the untrained more
cleanly than own reach did:

| combined reach | decisions | play | mean gap | 90% | over 0.25 |
|---|---|---|---|---|---|
| above 1e-6 (standard) | 9.6% | 97.4% | 0.014 | 0.026 | 0.7% |
| 1e-7 to 1e-6 (low confidence) | 10.3% | 2.2% | 0.057 | 0.132 | 5.9% |
| below 1e-7 (unreliable) | 80.1% | 0.37% | 0.445 | 1.211 | 47.6% |
| *own reach above 1e-4, the old standard* | 20.1% | 96.1% | 0.022 | 0.042 | 1.6% |

Below 1e-8 the mean gap is 0.45-0.53. **Past the window the number is read as the window left
it**: the opponent's later lays still rule keeps out, but that is the deal being revealed rather
than the model's play, so the opponent's factor counts only the first five lays and the gos they
showed (`_floor_through`, which reads a go off the record and agrees with `jit/play`'s floors). The
user decides only by tier; the GUI says the tier and never the number. On the user's profile (26
games, 617 decisions with a choice) the split barely moves -- 76.7% / 8.3% / 15.1% against own
reach's 76.3% / 8.6% / 15.1% -- but 68 decisions (11%) change tier, both ways: 24 low to standard,
20 standard to low, 12 unreliable to low, 10 low to unreliable, 2 standard to unreliable. In the
model's own self-play (300 hands) 89.0% of decisions are standard, 9.2% low and 1.8% unreliable.

**A reviewed lay shows what the model believed the bot held** (`rollout.posterior`,
`Advisor.posterior`, `phrasing.show_posterior`; the window's review and the terminal's worst-five
list). It is `Worlds`' own belief, the one the review's worlds were drawn from: the chance of at
least one card of each rank, and the likeliest rank combinations. A user's notes asked, of one
blunder, whether the model expected the bot to hold jacks; the line reads `J 27%  Q 33%  T 30%`,
and with one card left that 27% times a four-point swing (pair it, or be paired) is the 1.1 the
review charged. Exact over classes where the opponent laid only inside the window; past it, read
off 2,000 drawn worlds, since a tail lay is weighed by acceptance.

**The window has a gap of its own, and the cut is a small part of it.** Blind to the cut, the
best card beats the head's mixture by 0.057 +/- 0.020 on real hands -- about 0.03 a player-hand,
2.8 sigma -- and the cut adds 0.035 +/- 0.023 more, which is 1.5 sigma. The rollout's best card is
a best response to a fixed continuation rather than an equilibrium move, so the first figure is a
ceiling on what a better head could take, not a defect the head would show to a balanced opponent.

**The cut is measured exactly, by thirteen heads** (`runs/cut-heads.py`). `removal.pair` takes a
starter rank: given both keeps the cut is uniform over the other 44 cards, so the weight gains the
factor `S - p_s - d_s`, which summed over the ranks is the constant `N - 8`, and the thirteen games
together weight the deals as the blind one does (`tests/model/test_removal.py`).
`Tabulated.condition` rewrites the leaf weights and the two-against-one belief on a window already
built, so one window serves every rank. Each head is solved 240 steps against r16's keep prior, the
discard being before the cut; beside them a blind head from the same prior and steps is the
control, since r16's own head was solved against round fifteen's keeps. In each rank's game every
cross -- one head on the pone's nodes, another on the dealer's -- is valued as `exploitability`
values a profile, settled, the boundary re-solved against its reach, and settled again, so the
cut's value per seat and rank comes with no sampling error. The 240-step heads are themselves about
0.04 from equilibrium, which bounds how small a gain the comparison can call real.

**What the round-one comparison showed, and did not.** Against two-deck round one, 3.0% of pone
and 1.7% of dealer deals changed throw. Most were round one's own transient: round one prices
against the placeholder opponent tables, and a saved model is the 1/n blend of every round, so
its choice lingers in every later file. The pone's 2-3-4-5-6-7 is the example -- two-deck round one
kept 2456 and every later round 3456. Compare the latest round's own pick, `N c_N - (N-1)
c_(N-1)`, not the blend. `runs/playout.py` played that hand both ways 10,000 times on common
deals: 3456 is better by 0.51 +/- 0.04 under r16 (priced 0.55) and pegs 0.99 +/- 0.03 worse
(priced 0.93), so the price matches the play.

**Where removal round eight wins against two-deck r16.** `runs/agreement.py`, 4,000 deals: the
same throw on 97.1% of pone and 97.7% of dealer deals, costing about 0.002 a deal by each model's
own price; window pegging overlap (sum of min(p, q)) 0.898, under 0.5 at 5.3% of positions, and
1.000 past the window, where both use the shared ply-6 model. Two-deck r08 against r16 is 99.1%,
99.7% and 0.985. `runs/divergence.py --every` replayed the first 2,000 duel pairs (17,897 hands,
uncapped, removal won 131 and lost 87) and classed each hand by its first difference. Swing a
hand, for removal: discard 4.6% of hands, +0.41 +/- 0.17; window play with overlap under 0.5,
12.4%, +0.03 +/- 0.06; 0.5 to 0.8, 14.0%, +0.13 +/- 0.05; 0.8 or more, 11.5%, +0.12 +/- 0.06;
identical hands 57.6%, exactly 0. The total is +951 +/- 270 points, 0.48 a pair, about a third
each from discards and from partial disagreements, a quarter from near-draws (a 0.8 overlap still
moves a fifth of the weight, and the later lays of the hand differ too), and nothing measurable
from the confident disagreements. A sample of decisive pairs only overstates every row toward the
winner -- discard +0.82, partial +0.31 on 300 pairs.

**A model gap can be the cut, which the window cannot see, and its size is shown high.** The head's
mixture is keyed by the public history, the count and the seat's held ranks (`Mounted.weights`);
the starter only narrows the opponent's holding, and the head averages over it. The rollout draws
its worlds with the starter removed, so a review can find what the head cannot. A played game's
pone lead from T J K 5, cut KD, at 88-98: removal r08 mixes T 0.83 / K 0.16 whatever the cut, and
the review called KH a 0.11 +/- 0.04 gap on its recheck. Six independent 3,000-world pricings of
KH against TH pool to -0.04 +/- 0.016 (the recheck's -0.110 the lowest of them); the same lead
re-priced at cut 4C or 9S is even, and at TD or JD costs KH +0.08 -- lead the rank the cut
depleted. So the sign is real and the cost is a few hundredths: keying the head on the starter's
rank would be 13 times the window for that. The shown size is inflated by selection, not by bias:
each recheck is fresh and unbiased, but only those beyond two errors are shown, so the ones a
learner sees drew the luckier worlds. The same game's 3C-over-4C at count 26 (cost 0.96) checked
out against its crib: the pone held 5-Q behind its K-T, and a kept 4-6 catches the 5 for a run
of three in the next series, where 29 against 30 changes nothing.

**A game ends at the peg that reaches the target, and the play stops there.** `resolve` always
stopped the *count* at 121, so scores and winners were right, but `driver.play_hand` laid until the
play was spent: a person who pegged out at 121 watched the bot lay the rest of its hand. The loop
now stops on `Hand.over`, which adds the board, his heels and the play's awards. A go is the one
case a lay does not record -- `lay` settles a closed series only at the next card -- so `over` reads
it off a copy of the play and settles it for real only when it ends the game, leaving the play as
the next seat would have seen it otherwise. `log._walk` calls `over` after a record's lays so a
replay records the same go. Outcomes cannot change; a record's last hand is shorter, and a duel
draws fewer times from a bot's stream after a game is decided. `test_driver` replays near-target
games lay by lay: no lay after `over`, a hand ended mid-play, and one ended on a go.

**The pile is drawn from every move.** The table was redrawn only when the person was asked, so
after their last real choice -- the bot's lays, their own forced last card -- a hand ended with the
pile part-way through it. `_moved` now redraws the pile, the count, the backs and the hand on every
lay, whoever made it.

**A go is reported, though nobody is asked for one.** The rules never ask a seat that cannot lay,
so a pass was never a move and the window and the terminal said nothing when one happened.
`driver._passes` reads it off the holdings after each lay short of the limit -- the other seat
passes if it holds cards and none fits; if it is blocked, the seat that laid passes too when it
holds cards and none fits -- and reports `on_pass(seat, count)`, threaded through `play_game`,
`Session` and `Drill` as `on_award` is. The test checks it against the kernel's own record: every
rise in a seat's floor between two lays has a reported pass by that seat, and every reported pass
leaves the floor covering the room it could not fill. The window logs each go and tags the pile
after the card it followed; the terminal prints it.

**A mistake is one click from its position** (version_5 §13.10). Beside the log, a list collects
your mistakes and blunders as each hand ends; picking one, or stepping with previous and next, puts
its position back on the table -- the cut, the pile, the count, the hand with your choice framed
gold and the model's green -- and writes every alternative's cost into the log. It refuses while a
move is being asked for, since the table is then the live position.

**The re-measured baseline is 0.051 +/- 0.019 a hand a seat** under the rank and tie rules, 20
games: the tie rule settles 50/50 rows by the worlds, which the bot's own coin flip then loses
about half the time, and that is most of the change from 0.043.

**A finished run offers the next one where `continue` was** -- `new game`, `new drill` or
`watch another`, starting whatever the bar is set to -- so the next game starts where the eye
already is. And `Doubt.FALLBACK` reads `EV model`, not `outside the band`: beside mistakes defined
as errors outside the band of confidence, the old tag read as a statement about the error rather
than about which model answered.

**The table scrolls, and its buttons do not.** A hand-end counting, three rows of cards, pushed
the action buttons below a short window, because a packed frame squeezes whatever was packed
last. The buttons are now packed first, pinned under the table, and the rows sit in a canvas
that scrolls with the wheel.

**Effort, against version_5's: M18 3 days, M19 4-5.** The port saves the design work and none of the
integration, and integration is where version_5 found every defect worth listing. The first slice
worth building is M18's items 1-3, because it is the one that tests the assumptions above against
real artifacts: if the corner's model cannot be loaded beside the EV model and priced in both
units in a session's memory, the rest is built on the wrong residency.

## 5. What carries unchanged

The design carries and the implementation is rewritten; no source file is copied. This is the
mapping, section by section: each entry names what carries, and a *superseded* line follows only
where §4 changes it, so what is displaced is called out rather than left to be discovered.

* **§3 the game** -- all of it. The rules, the scoring, the state-space facts, and §3.7's list of
  what fails quietly.
* **§4 metrics** -- the two states, the antisymmetry, exploitability as the convergence target,
  error bars, and §4.8's split between policy-conditional and structural claims.
* **§5.1 one kernel, one objective** -- the leaf functional as a parameter.
  *Superseded:* §4.3 tightens it -- no component may refuse a non-affine objective.
* **§5.2 the two models and the seam** -- the EV model as a product and as the fallback.
* **§5.3 a hand, decomposed** -- the six events and their order.
* **§5.4 the discard** -- the same maximization one event earlier.
* **§5.5 the play** -- the window solved exactly over a continuation.
  *Superseded:* §4.1 -- the continuation is solved rather than sampled, with §7.1 as the fallback.
* **§5.6 the leaf** -- the order-aware resolution, and that a summing leaf is wrong at a crossing.
* **§5.7, §5.8 induction and loops** -- the board induction, the discard/play fixed point, and
  §5.7's caveat that a fixed point need not be an equilibrium.
  *Sharpened by measurement:* §4.3k finds the loop has no fixed point at all taken raw -- an
  argmax against an argmax cycles, and a floor of about 0.15 in total variation persists however
  long the play is solved. Mixing at `1 / t` is what produces one, and §5.7's caveat then applies
  to it as stated.
* **§5.9 convergence** -- the damping schedule and what it is measured against.
* **§5.10 trained vs served** -- that the served policy is the trained one.
* **§6.1 three states** -- the projection, the invariant, and that the observer level is
  `rules.hand.Hand`.
  *Superseded:* §4.4a adds `floors`; §4.5 rule 4 makes the invariant a layering check.
* **§6.2 the lattice** -- two arrays.
* **§6.3 card classes** -- one canonicalization and a ladder of quotients.
  *Superseded:* §4.4 declines the suited play axis; the ladder becomes one module.
* **§6.4 the leaf** -- how much of the award order it carries.
* **§6.5 one implementation** -- the rule, including that it makes no exception for one-liners.
  *Superseded:* §4.5 makes it a linter rule, within packages as well as across.
* **§6.6 kernels** -- the linearized DAG passes, parents-first and no recursion.
* **§6.7 artifacts** -- generate once, store, keep the generator, refuse a changed digest.
  *Superseded:* §4.2 extends it -- a belief travels in the digest.
* **§6.8 which resource binds** -- that worker count is bounded by memory, not speed.
  *Superseded:* §4.4a acts on it.
* **§6.9 precision** -- `float32`, and the budget it is inside.
* **§6.10 algorithmic levers** -- that the head is bandwidth-bound, which §4.4a's timing confirms
  at 86%.
* **§7 testing** -- the oracle first, the reduced sizes, and §7.4's check that the model's number
  matches what it scores.
  *Superseded:* §4.5 rule 3 makes the oracle's independence a layering check.
* **§8 the sweep** -- order, parallelism, resume, and §8.7's partial sweep as a product.
  *Superseded:* §6 fixes the band at 12 boards or fewer.
* **§9 the ladder** -- paired games, a split is not a draw, Bradley-Terry with a residual, LOS,
  measuring at a board.
  *Not carried:* §9.8's crossed field and §9.9's pegging chain, which answered what each skill is
  worth. That answer is a finding and is read rather than re-run (§4.6).
  *Superseded:* §4.6 keeps every one of those and rewrites the package around them -- measuring
  at a board absorbs measuring from nil-nil, the pegging bots move to `bot/`, and the serving
  layer §9.1 requires is built rather than carried, because `decision.Policy` is an argmax.
* **§10 approximations** -- the discipline of listing them, and §10.2's rule not to report noise
  as a mistake.
  *Superseded:* §2.3 retires the exact-tail entry by measuring it.
* **§11 storage** -- two storage problems, lossless first, a derived budget.
* **§12 the trainer** -- both units everywhere, the best action read from the stored strategy's
  support, and nothing reported below its own uncertainty.
* **§13 the GUI** -- no rule in the view layer, review existing whether anyone looks, one session
  and two renderers.
  *Superseded:* §4.5 rule 5 makes the architectural rule a dependency.

**What is deliberately not carried.** version_5 §9.15's conclusion that an exactly evaluated tail is
worth 13.7 rating points: §2.3 shows it was measured against a benchmark that assumed its own
answer, and the ladder says the opposite. The figure is retired rather than restated, and §10 of
version_5 keeps the entry as a record of how it was reached.

**These will change slightly even so.** §4.5 puts `ladder/`, `trainer/` and `gui/` above `bot/`,
which sits on `model/`, so wherever the kernel rewrite moves an interface its callers move with it.
That drift is in the coupling and not in the design, and a change that cannot be described that way
is a signal the design did not in fact carry. The exception is `oracle/`, which rule 3 forbids from
importing `model/` at all: it should feel a `rules/` or `jit/` change and nothing else, and if a
`model/` rewrite reaches it, the guarantee has been broken.

## 6. Acceptance

* **Iterate on EV model approximations to find the strongest one on the ladder.** Not "solve an
  optimal EV model" -- optimality is the thing no version has been able to certify, and the ladder
  is the measurement that exists.
* **A small set of band models, 12 or fewer**, converged against an epsilon goal comparable to the
  one used for the EV model.
* **The EV model solved to much higher fidelity than any single band**, spending more compute on
  that one board than on the others. **The threshold is TBD, and the ladder has been tried and
  cannot supply it** (§7, M14 step 8). Solving at several fidelities and rating those versions
  against each other was the method, and it was run: thirteen rungs spanning 32x in compute landed
  inside a band 16.5 rating points wide, which is narrower than the noise that placed them, and a
  direct 20,000-pair duel reversed the sign of the headline gap. Separating rungs four points
  apart needs roughly 309 core-hours of paired games and two points about 1,900, against a model
  that costs 82 to build. **So there is no knee to read, and the threshold returns to being a
  budget decision** -- taken openly, with the one thing the measurement did establish: eight
  rounds of the alternation are worth about 4 to 5 rating points over one.
* **Servable in the GUI**, to play and to train against.

What replication of version_5 means:

* **Exact** for the brute-forced solutions: the reduced-size explicit solves the tests run, and the
  controlled-cell enumeration that agreed to 1.1e-07.
* **Approximately matching** for ladder performance. Statistically similar is enough, and a
  difference is worth chasing only where it points at a bug in version_5's implementation.

**Tests.** Port the tests that check logic explicitly. Do not port the tests that check statistical
similarity, nor those that assert the solver's own logic: those encode version_5's implementation,
and porting them would constrain the redesign rather than check it. All kernels support running
different sized games, and the explicit solves at reduced sizes are the reason why.

## 7. Open questions, and what happens if they close badly

* **OPEN, and the method it was given does not reach it. Measured and withdrawn 2026-12-08.** The
  fidelity threshold in §6: how much higher the EV model is solved than any single band. M14 step
  8 built the grid, ran it, and **the grid could not answer the question** -- not because the
  answer is subtle but because the rungs are closer together than any affordable measurement can
  resolve. What follows is the measurement, the wrong conclusion it first produced, and the check
  that caught it.

  **What was run.** Fifteen rungs over 105 edges, 23,940 paired games, spanning 2.6 to 84
  core-hours: the alternation at 200,000 deals after 1, 2, 4, 6 and 8 rounds, the same at 50,000
  deals, three CFR-step variants, and `uniform` and `greedy` as anchors. It fitted cleanly --
  residual **0.53 sigma** over 105 matchups -- and placed the thirteen model rungs inside a band
  **16.5 rating points** wide.

  **What it appeared to show, and did not.** Rating fell as rounds rose: `-2.14 +/- 0.57` points
  per doubling of rounds (`-3.77 sigma`), with the deal count worth nothing (`+0.25 +/- 0.45`),
  and round one pooled `+7.19 +/- 2.63` above round eight. Both sample series agreed
  independently. Taken at face value that says the alternation makes the model worse, which would
  have been M14's headline result.

  **The direct check says the opposite.** `tools/duel.py` played the one matchup at 20,000 pairs
  with no field and no fit: round one scores **0.4938 +/- 0.0013**, a record of **1,303-1,553** in
  decisive pairs, which is `-4.68 sigma` the other way. `ladder/lattice.py`, which solves the win
  rate rather than playing it and shares none of the same machinery, reads **0.4928** on the same
  pair. The symmetry control is exactly 0.5000, so the apparatus is not the cause. **Round eight
  is about 4.3 to 5.0 points above round one**, which is the direction the design predicted.

  **The grid's edge was an ordinary draw and not an anomaly.** Under the measured score of 0.4938
  a 228-pair edge expects 14.3 of its 29 decisive pairs; it got 19, which is `+1.74 sigma`.
  Nothing malfunctioned. The round robin simply never had the resolution, and every rung in it was
  placed by edges of that quality.

  **The power it would have needed**, from the duel's own measured spread -- 20,000 pairs put a
  gap at `+/- 0.9` points at an 85.7% split rate:

  | to separate | pairs an edge | over 105 edges |
  | --- | --- | --- |
  | 5 points at 2 sigma | 2,756 | 309 core-hours |
  | 2 points at 2 sigma | 17,220 | 1,929 core-hours |
  | *what was run* | **228** | 26 core-hours |

  **So the curve was never reachable**, and the revision this bullet used to record -- read the
  threshold off a fitted curve rather than off a failed comparison -- was right about the concept
  and wrong about the cost. "Where the ladder stops telling them apart" really is a statement
  about the budget rather than about the model. The practical consequence is the part that was
  missed: at **any** budget this project can spend, these rungs are not separable, so there is no
  curve to fit and no knee to find. §6 does not get its threshold from the ladder.

  **The methodological finding, which is the part worth carrying** (§4.6). A pooled rating's
  error bar was wrong by `4.4 sigma` here, and none of the diagnostics caught it:

  * **a clean `Field.residual` is not evidence the field is well measured.** It came back 0.53
    sigma over 105 matchups and 0.45 over the 45 inner edges, and at 29 decisive pairs an edge it
    has almost no power to be anything else. It tests whether strength is scalar, not whether the
    ratings are resolved, and reading it as reassurance is how a 16-point band of noise passes
    for a field;
  * **pooling does not rescue thin edges.** The Bradley-Terry covariance describes sampling error
    *given* the model, so when every edge carries `+/- 9` points the assumptions are doing the
    work and the quoted uncertainty describes the fit rather than the measurement;
  * **a monotone ordering across five rungs is not a pattern** when each step is under one sigma.
    Against `greedy` the rungs ordered perfectly by rounds, which looked like corroboration and
    was the same noise read a second way.

  **What survives as established**: more alternation rounds help, by roughly 4 to 5 points from
  round one to round eight, measured directly and confirmed by a second instrument. Nothing else
  the grid appeared to show is established -- not the deal count's null, not the CFR-step
  ordering, and not any rung's placement relative to another.

  **One construction finding stands, because it is a cost measurement and not a rating one.** At
  `STANDARD` the sweep is the round, so moving the head's iterations by a factor of 32 -- 30 steps
  against 960 -- moves a model's total cost by a few per cent. CFR steps are therefore not a
  compute axis. Whether they are a *quality* axis is exactly the question the grid could not
  answer, and the apparent 9-point gap between 30 steps and 120 carries the same 228-pair edges as
  everything else in it.

  **`src/ladder/fidelity.py` is kept rather than deleted.** Its curve machinery is tested against
  synthetic fields whose knee is known, and it recovers one; what it lacks is data, which is a
  statement about the budget and not about the code. It is the thing to point at a family whose
  members are further apart -- M16's bands, where §2.3's occupancy arithmetic predicts gaps far
  larger than four rating points.
* **CLOSED, 2026-10-26.** Whether the belief in §4.1's third case -- the mover holding two
  against one -- is iterated by CFR, by monte carlo, or by a safe-resolving gadget. **The
  question was dissolved rather than answered**, by §4.1a moving the seam from ply four to ply
  five, and it should have been struck then. It was posed when the boundary was at ply four,
  where both seats hold two cards and both choose: there the opponent's belief is a function of
  the mover's strategy and the mover's choice a function of that belief, which is a genuine
  signalling game and is what needs iterating. §4.1a measures that at **90.4%** of ply-4 leaf
  cells and at **0 of 784.7M** at ply five. At the ply-5 seam §4.3c measures the branching below
  a two-against-one lay at **zero**, so the tail is not a fixed point and carries no belief at
  all: the tabulated entry is a deterministic `(pone, dealer)` pair per class pair (§4.3b keys it
  to the enumeration and the objective, "and neither to a belief"). The only contraction over the
  opponent's holding is CFR's own reach across the class axis. So the design is exactly **CFR for
  plies one to five over a tail solved explicitly for ply six**, with no second mechanism and
  nothing for M7 to choose between.
* **CLOSED, 2026-10-22.** The EV model and the band were both accepted on a ladder number while
  the ladder came three milestones later, which §8.1's diagram agreed with and both clauses
  contradicted. **The ladder moves ahead of the EV model**, to M13. It needs no model to exist
  first -- it rates whatever it is given -- and §4.3d's argument for sequencing the objective
  ahead of the EV model applies here with more force: an instrument acquired after the result it
  was meant to check is not a check.
* **OPEN, method settled 2026-10-26.** Whether the band is worth its compute at all. §2.3's
  occupancy arithmetic is the argument against, and version_5 §16.3 leaves it as the decision the
  sweep exists to inform. **M16 answers it by rating the band models against the EV model on the
  ladder**, which is what version_5 §16.3 set out to do and did not finish -- so the question is
  inherited together with its method, and what version_6 adds is an instrument that exists before
  the result it judges (M13, moved ahead for that reason). A band that cannot be told from the EV
  model on the ladder has not earned its compute whatever the occupancy arithmetic says.

  **Half of it is now answered, and without a band** (§4.3q, M14). Occupancy needs only a policy,
  so it was measured on `standard-r08`'s own self-play rather than inherited: the corner is one
  game in 500 and worth **0.17 rating points**, `T = 231` is entered by 7.9% of games, and even
  the whole lattice caps at 96 points under the absurd assumption that every board is worth the
  corner. version_5's landmarks reproduce, so §2.3's arithmetic now holds for version_6's own
  policy. **What is still open is only the gain's decay away from the corner**, which no amount
  of self-play can see and a band can.
* **CLOSED, re-measured 2026-12-09, and the expectation in it was wrong.** **Every sampled error
  in §4.3e and §4.3f was taken against a
  placeholder policy** -- "keep the four that count most" -- because the comparison needs both
  estimates to read the same policy and a real one did not exist. The date is on it because the
  figures are only as good as that policy: they are not properties of the game. Each of the three
  terms depends on it differently and none is safe to assume transfers. The **show**'s suit
  conditional is the only rung that reads suits, so a policy valuing a flush
  through the crib would inflate the 0.0079; the **crib**'s tables are indexed by actual cards
  rather than by class, so a change in which pairs get thrown moves them more than it moves
  anything class-level; and the **pegging** term reads a belief that is now derived from the same
  sweep (§4.3h), so a policy that keeps differently moves it directly and by the largest amount
  of the three.
  **Re-measured at M14 against `standard-r08`'s own discard policy**, with the new figures beside
  the old in §4.3e rather than replacing them. **The shift did not happen.** The show term reads
  0.0239 and 0.0000 against the placeholder's 0.0184 at a matched sweep -- indistinguishable -- and
  the crib term is below resolution in every arm. What moved the published figure was the **sweep
  size** and not the policy: 0.1139 at 20,000 deals against 0.0184 at 200,000, which is the
  sweep-size table in §4.3e read a second way.
  **The paragraph above reasoned correctly from a true premise to a false conclusion**, and it is
  kept for that. The policy really does move 0.377 in total variation away from the placeholder on
  the first round, and "nothing measured against the placeholder should be expected to survive
  unchanged" really is the prudent default -- but these terms are **class-level and
  starter-averaged**, and a policy that keeps different cards moves which classes are *visited*
  far more than it moves what each class is worth. The quantity being measured was less
  policy-sensitive than the policy was unstable, and no amount of care about the premise would
  have revealed that without the measurement.
  **One thing did move, and the bullet did not predict it**: what §4.3f's correction is *worth*
  nearly tripled, from 0.2239 uncorrected under the placeholder to 0.5733 and 0.7133 under the
  converged model. The error stays below resolution because the correction absorbs it, so the term
  is fine and the **stakes** were understated threefold. §4.3p confirms the same thing from
  outside the project, at about one point of crib value.
* **CLOSED, 2026-10-26.** Whether the solve's certification should extend from the **value** to
  the **mixing**. §4.3m's oracle collapses the window to a perfect-information game with a point
  mass, so nothing it says bears on whether regret matching finds the right mixture when a seat
  genuinely cannot see. **Out of scope**, and the reason is a cost that was measured rather than
  guessed. The cheap identities do exist: with one seat a point mass the window has one-sided
  incomplete information, so `V(p) = min over tau of p*f_A(tau) + (1-p)*f_B(tau)` is concave in
  `p`, sits above the chord by the value of the hidden holding, and meets the point-mass oracle at
  both ends -- a two-point prior whose classes have **disjoint rank supports** is fully separating
  and its value is the chord exactly. Those are necessary conditions and no more; all three hold
  with the mixture still wrong. Pinning the mixture needs either a sequence-form LP or a normal
  form small enough to enumerate, and the second wants a two-decision game, which no supported
  size provides: `TINY` is the only size with one and §4.3n is why it does not run. So the honest
  price is a sequence-form LP, and it buys a property the **ladder** also exercises end to end.
* **CLOSED, 2026-10-26.** Whether the belief term joins §4.3i's error budget. **It does not**, and
  §4.3h's own table says why: its two columns are different quantities. The **total variation** is
  an accuracy claim about a distribution, it is checkable exhaustively at a reduced size, and it
  stays in the suite. The **points of pegging** column is that error multiplied by the spread of
  `V` -- which is a claim about how much the belief is *worth*, and a strength question belongs to
  M13's ladder rather than to a test that would have to carry a `STANDARD` solve to ask it. This
  is the general rule and not one term's exemption: **the suite owns whether a component is right,
  the ladder owns what being right is worth.**
  **What is in scope and not yet done**: `test_the_factorisation_beats_the_first_order_lift` holds
  `whole < first < chance` against an exhaustive policy-conditioned truth at `CRAMPED` -- an
  **ordering**, which is the weakness §4.3i named for the show and the crib before `Budget`
  replaced it, since it fails on a sign flip and passes on an error that has doubled. The
  accuracy half should pin the total variation itself.

### 7.1 If the explicit later plies do not pay

§4.1 is the one part of version_6 that is new rather than carried, and its cost is an estimate. M7
exists to replace that estimate with a measurement, before anything is built on top of it. If the
measurement comes back badly, the fallback is **not** a worse version of version_6: it is
version_5's tail with the defect version_5 actually had.

**The fallback.** Keep the sampled tail -- 1.6 minutes for 50M episodes, measured -- and spend the
effort on §4.2's belief instead. §2.3 is the reason this is a real fallback rather than a
retreat: the enumerated tail was exact over its whole cell space and **lost by 5.4 rating points**
to the sampled one, because it took a uniform prior where the sampled tail carried a reach-weighted
one. Exactness against the wrong prior lost to noise against the right one. So the measured defect
is the prior, and a sampled tail with a corrected prior attacks it directly at version_5's cost.

**What that keeps.** §4.2's pluggable distributions, §4.4a's compaction and floors, §4.5's
layering, and the whole of §5 are independent of §4.1 and survive it unchanged. §4.4a in particular
is a saving on the head, which the fallback still has.

**What triggers it.** M7 reports the cost of a converged ply-6 model against the budget §6's
fidelity threshold sets. Over budget by a factor the threshold cannot absorb, M8 is not attempted
and M9 proceeds against a sampled tail. The decision is recorded with its number either way, so a
later version does not re-derive it from scratch -- which is what §2.2 records version_5 having to
do about the lattice.

**What it costs to find out.** M7 is 4 to 6 focused days and it is the seventh milestone of
nineteen. The fallback is reached before the work that depends on it, which is the whole reason the
measurement is sequenced where it is rather than where it would be convenient.

## 8. Milestones

The build order, with acceptance conditions and effort in **focused days of implementation**,
excluding compute. §8.2 holds the compute, which is the larger number and the one version_5 got
wrong by two orders of magnitude.

### 8.1 What gates what

```
rules + oracle + the linter  ->  shared machinery  ->  the later plies (M7, M8)
                                                            |
                                        the head and the belief (M9, M10)
                                                            |
                        the objective (M12)  ->  the ladder (M13)
                                                            |
                              the EV model (M14)  ->  the board loop  ->  the band
                                                            |
                                          storage, trainer, GUI
```

The later plies come **before** the head, which inverts version_5's order. There the tail was a
sampled constant and the head was the work; here the tail is the open question and the head is
carried, so the unknown is sequenced first.

Each is the deliverable, then what it is done when, then the estimate.

* **M0** the rules and the kernels (§3) -- **3-4 d**
  Exhaustive at the reduced sizes, hand-worked at full size, one implementation of each rule.
* **M1** the oracle (§7 of version_5) -- **1-2 d**
  It scores real deals through the rules and imports nothing from `model/`.
* **M2** the layering linter (§4.5) -- **1 d**
  All seven rules fail the build, including the empty-claimed-package rule and intra-package
  duplication.
* **M3** the quotient ladder (§6.3 of version_5) -- **3-4 d**
  One module, four rungs, `index_of` and `unindex` round-trip exhaustively at the reduced sizes.
* **M4** the states and the invariant (§6.1, §4.4a) -- **2 d**
  A player state holds no path to the opponent's cards; `floors` carried; a seat with cards
  cannot decline below `limit - biggest`.
* **M5** artifacts, checkpoints, the process guard -- **2 d**
  An artifact refuses a changed digest, a killed run resumes, and a nested pool runs serial
  **and says so**.
* **M6** the order-aware leaf (§5.6 of version_5) -- **3-4 d**
  It resolves crossings exactly against the oracle at the reduced sizes, including double
  crossings.
* **M7** **the ply-6 model, and its cost** (§4.1), with the information-set key and its table
  -- **4-6 d**
  It agrees with the oracle exhaustively at the reduced sizes, and the cost of a converged one is
  **measured** against §6's budget. §7.1 is taken or declined here, with the number recorded.
  *Extended by §4.3l:* that agreement was over the expected-points reading alone, because the
  oracle could state no other. It now covers an objective that bends and one that ends the hand
  inside the play, with a need per seat -- which is what M12's clause means at the depth M7 owns.
* **M8** the ply-5 model (§4.1) -- **2-3 d**
  No more than 3x M7, verified rather than asserted; splits are only `(2,2)` and `(3,1)`.
* **M9** the head, with compaction (§4.4a) -- **4-5 d**
  `epsilon` falls; compacting and expanding is the identity and mass is preserved; the saving is
  **27% or explained**.
* **M10** the belief layer (§4.2) -- **3-4 d**
  A distribution is swapped without touching a kernel, and travels in the digest so a stale table
  is refused rather than served. The split boundary keys to what it actually depends on (§4.3c):
  the score pairs to the enumeration alone, the whole object to the enumeration and the objective,
  and neither to a belief. And the belief follows a stated schedule (§4.2b) rather than whatever
  the caller happened to pass.
* **M11** the discard stage -- **2-3 d**
  Priced off the solved head and checked against a direct evaluation on a sample.
* **M12** the objective as a parameter (§4.3) -- **2 d**
  One kernel produces both, an affine `W` reproduces the EV solve, and **no component refuses a
  non-affine objective**. *Moved ahead of the EV model; §4.3d records why.* The last two that did
  are closed: `discard.value_of` by §4.3j's walk, and the readable ply-5/ply-6 path by §4.3l --
  which also retires `jit/tail.exact_value`, the one remaining kernel that only an affine
  objective could use, and leaves the stopping rule stated once rather than four times.
* **M13** the ladder (§4.6), with `bot/`, the game driver and the record it replays -- **5-7 d**
  The field rates, with paired games, a residual diagnostic and LOS; a recorded game still
  reproduces its own awards; and §4.6's symmetry control returns exactly 0.5 for a deterministic
  rung. *Moved ahead of the EV model, which is accepted on a ladder number and cannot be accepted
  on an instrument that does not exist yet (§7).* The **ladder** needs no model of its own and
  rates whatever it is given; the bots it is validated against do, which is why `bot/` lands here
  and why the estimate is not the 3 days this carried while that was overlooked. §4.6 says which
  of version_5's modules survive, and the serving layer §9.1 requires is the part that is built
  rather than carried.
* **M14** **the EV model, end to end** -- **2 d**
  It stands on **M13's** ladder against version_5's, and its reported EV matches what it scores:
  **13.9 +/- 2.0 rating points above version_5's champion** (§4.6), with the error bar on the
  *gap* rather than on either rating, and agreed to within a sigma by the single edge read alone
  and by the solved lattice. The pairs behind it are kept, so the number is re-derivable.
  Its converged discard policy is then what §4.3e and §4.3f's error figures are re-measured
  against, since every one of them was taken against a placeholder (§7) -- **done, and the shift
  §7 expected did not happen**: the sweep size moved those figures and the policy did not, though
  what §4.3f's correction is worth nearly tripled. The crib term is also checked against a
  **published** table at §4.3p, which is the only measurement in the project taken against
  something outside its own lineage. §4.3f's deferred crib correction was **scoped here and
  released from this milestone**: the exchange rate from `E[crib]` error to rating points prices
  it at 0.039, and 0.039 points is below what paired games resolve at any affordable budget -- so
  it moves to `ladder/lattice.py`, behind a free gate that re-measures the error first.
  The loop that converges it is §4.3k's and is
  built; what M14 adds is a per-hand sweep affordable at `STANDARD`, which is the one cost the
  reduced sizes do not expose.
  **Fidelity was attempted here, on the ladder, and did not close.** The model was solved at
  several fidelities, its convergence behaviour recorded, and those versions rated against each
  other; the rungs proved closer together than the measurement can resolve at any affordable
  budget, so §6's threshold stays a budget decision rather than a knee (§7). What the step did
  establish is the direction and rough size of the gain -- eight rounds are worth 4 to 5 rating
  points over one -- and an instrument, `tools/duel.py`, built when the field and the raw record
  disagreed in sign.
  **And where the alternation stops paying is now measured rather than assumed** (§4.3k). The run
  was extended to sixteen rounds for about the same compute again, and round sixteen scores
  `0.5000 +/- 0.0006` against round eight on 20,000 pairs, splitting 96.7% of them. **The model
  ships at eight rounds**, and §4.2e later supplies the reason: at 240 steps no two `STANDARD`
  models can be more than about 2.8 Elo apart whatever the alternation does to them. And §4.3q
  settles the occupancy half of M16's question before M16 starts.
* **M15** the board loop and convergence -- **2-3 d**
  A board-aware model per board, and a shell's measured edge over the EV model, or the budget to
  get one. **The solve's tolerance is no longer free to choose** (§4.2e): `STANDARD` falls rather
  than cycling, so it is a budget question, but 240 steps buys only 0.055 and the knee is at
  2,000 for 15% of a round. M15 solves at 2,000 and tests early whether §4.3k's `moved` floor was
  solve precision all along. §4.3i's prefix crossing is already carried, and at a near-target
  board it **cuts work rather than adding it** -- 127 distinct prefix bases at nil-nil against 11
  at `(120, 120)`, because almost every line stops on its first award.
  **The loop sweeps `s_h + s_v` downwards, one round a board, and stops on an edge rather than a
  board count** (§4.3r): it walks to the next shell while a board-aware model **takes** 1% over
  the EV model -- `max(pone, dealer) >= 0.005`, so 3.5 rating points -- **anywhere in the current
  shell, for either seat**. Per seat and not pooled, because a seat that gains nothing must not
  pay for one that gains 1%. **The edge is played and not inferred**: `exploitability` holds the
  discard prior and so cannot see a board-aware keep, and measured at `(120, 120)` it reads
  0.00034 and would stop the walk at its first board. So a shell is trained, then served against
  the EV model from each of its boards, and the next shell is decided on what that pays --
  **there is no cheap map that comes first**. **Every board in a shell is solved and none is
  sampled**, because at the depth this stops -- nine shells is 45 boards and ten is 55 -- a
  selection rule costs more than it saves. **The walk is otherwise unbounded** -- the edge is the
  only stop, so the run is a background one and every shell commits before the next begins. The
  transfer measurement M16 needs for band size is code-complete before any training runs.
  **Built: all three halves, and nothing has run at scale** (§4.3r). Serving is `bot/solved`'s
  `Boarded`, a model per board with the EV model as the named fallback. Training is
  `tools/board.py`, opened from the EV model's policy and resumable at the round, **training
  each board round after round while a round beats the one before it by 0.005 in either seat**
  -- a change made after the first board, whose single round took 0.072 from the pone seat. The
  duel is the same tool, with both chairs differing only at the board being read, through
  `ladder/pairs.seated`: **each seat is read against the EV model in the same chair on the same
  deck**, a third game a deck, because a pair cannot split itself by seat and a raw per-seat win
  rate would report the board's lean as the model's. The descent reads each settled board's
  final round against the EV model. `--shells` and `--rounds` are caps whose default is none,
  so the edge is the only stop on either. All of it has run end to end at `MINI` on
  10-step models, which shows the plumbing and nothing about the edge. **Running:** the first real walk, started 17 Dec under
  `runs/guarded.py`. Shell 0 under the one-round rule: `(120, 120)` value +0.3711, `epsilon`
  0.00026 / 0.00034, pone **+0.0722 +/- 0.0039** and dealer **+0.0109 +/- 0.0039** against the EV
  model, 3,977 decisive of 11,200, 3.2 h to train and 12 min to read -- about +29 Elo in games
  played from the corner and about **0.1** over whole games, since §4.3q's occupancy has one game
  in 500 reaching it. Restarted under the round rule after shell 1's first board, reusing every
  round already written. `(120, 120)` settled after round five (`r05` over `r04`: pone +0.0024,
  dealer +0.0033). The walk then died in the round-five-against-EV duel with `LLVM bitcode
  parsing error`. A GUI had been started from a second interpreter on the same Python, with numba
  0.68 on LLVM 22, and it overwrote cached kernels the walk's numba 0.60 on LLVM 14 could not
  read. `jit/__init__.py` now keeps the cache per numba version, and the walk resumed from disk. The two-round test of §4.3k's `moved` floor is done (§4.2e): 0.0088 at 2,000 steps,
  inside the 240-step band, so the floor is the alternation's and not the solve's. It also
  measured the round's memory -- 8.27 GiB in the solve, 0.15 GiB a sweep worker -- which is why the
  real walk, whose board peaks near 11.6 GiB, wants a machine it does not share with an IDE.
  `epsilon` is recorded per seat per board as §4.3r asks: read off each round's solve after its
  model is written, kept beside it as `<name>-epsilon.npz` under the model's own digest, and
  printed beside the edge when the shell is read -- a diagnostic, never the stop.
* **M16** the band (§6) -- **3-4 d**
  12 boards or fewer, converged against M15's epsilon goal, and **whether the band earns its
  compute** answered with a ladder number -- the bands rated against the EV model, which is what
  version_5 §16.3 set out to do and did not finish.
* **M17** storage and residency -- **2 d**
  A decision with a derived budget behind it, not an asserted one.
* **M18** the trainer -- **3 d**
  **Scoped in §4.6b**, against a field of any size and prototyped on the EV model and M15's
  `(120, 120)` model, so it does not wait on M16 or M17. **Built:** a paged field
  (`bot/field.py`), reviews in both units with the `epsilon` and sampling-error gates
  (`trainer/review.py`), the discard priced exactly by two rungs (`trainer/advise.py`), every
  lay priced by paired rollout (`trainer/rollout.py`), and a saved game reviewed whole
  (`trainer/session.py`). Three seams are left open and named in §4.6b.
  Both units on every decision, and nothing reported below its own uncertainty. The interface it
  reads is M13's (§4.6): values are what a bot produces and the served distribution is derived
  from them, so the trainer adds the out-of-support cost estimator and nothing else. Both units
  are two objectives over one path (§4.3), not a second mechanism.
* **M19** the GUI -- **4-5 d**
  **Scoped in §4.6b** with M18; a port of version_5's GUI with its defect list as the tests.
  Play, spectate and review over one session, with no rule in the view layer.
  **It is also the last instrument**, because its logs are how the operator becomes the project's
  external standard (§4.6a): §4.3p found no public bot worth calling and no corpus of human play
  to read, so the only reachable outside check is a person playing this and the games being
  recorded. That makes the capture format an acceptance clause rather than a convenience -- a
  hand records each seat's points, the award order, **and the board it was dealt at**, because
  the board is what lets the sample be cut to where a board-blind reading is valid, and no amount
  of later work recovers a field that was never written. Logged deals are kept for the same
  reason: replayed bot against bot they are a free control variate for deal luck, which an
  unpaired human sample otherwise pays in full. Rating the operator then needs `Outcomes` built
  from recorded play rather than from `lattice.sampled`, which plays its own.

**About 51 to 64 focused days**, plus compute.

### 8.2 What the estimates exclude

Compute, which does not respond to implementation effort and is where version_5's planning failed:
it estimated the full lattice at 56 days and measured it at 4,563, then 6,300. **version_6 does not
plan a number it has not measured.** M7 and M16 exist to produce the two that matter before
anything is scheduled against them.

What is known, carried from version_5's measurements: a converged board was 10.3 hours, the
boundary rebuild 5.5 minutes, a sampled tail 1.6 minutes at 50M episodes, and a head iteration
2.28 seconds of which 86% is array work (§4.4a). §4.4a's compaction is expected to take about 27%
off the last of those, and that is the only compute improvement version_6 claims in advance.

**Those are version_5's numbers and version_6 now has its own** (§4.3k, §4.2e). A round at
`STANDARD` is **13.91 core-hours** at the 2,000 steps §4.2e settled on, of which 11.84 is sweep
and 2.07 is solve, from `PER_DEAL` 0.1066 s and `PER_STEP` 3.723 s -- both fitted at `alternate`'s
own boundaries and validated against held-out runs. **Schedule against §4.3k's constants and not
against the paragraph above**, which is kept because it is what the plan was written from and
because the 10.3 hours is still the only figure for a board solved to version_5's standard. The
gap between the two is the measure of what M14 bought: `core_hours` already had the right form,
and only its constants were wrong.

### 8.3 Calibration against version_5

version_5 estimated 46 to 64 focused days for nineteen milestones and its implementation estimates
were about right; the source tree spans eighteen calendar days, though that is a different unit and
§2.2 says why the ratio should not be used to plan.

version_6's 51 to 64 is slightly higher at the low end, which is the honest shape: M0 to M6 are
faster because the design is settled and a skeleton exists, and M7 to M10 are new work with no
predecessor to copy. The risk is not in the estimate but in M7, which is why §7.1 exists and why
M7 sits seventh rather than where it would be convenient.
