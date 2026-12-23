# version_5 design

> Status: complete draft. No code written; §16 is the build order.

## 1. Goals and non-goals

version_5 keeps version_4's model and replaces its implementation. version_4 answered *what to
solve*: maximize the probability of winning, with the discard priced against a solved opening and a
tabular tail, over a score lattice walked in descending `s_h + s_v`. That design is settled and is
not up for revision here. What version_4 did not answer is how to do it affordably -- it never ran
the sweep it was built for -- and every goal below either follows from that or is carried across
unchanged.

1. **The same model, for less.** Not a better player. version_4's model design is the input to this
   version, and the deliverable is the same answers at a resource cost that makes the full lattice
   reachable. §1.1 states the acceptance criterion; §1.2 gives the numbers it is measured against.
2. **A formulation before an implementation.** version_4 was built iteratively without one, and the
   cost showed up as cases nobody had accounted for, found by sanity checks failing rather than by
   argument. The mathematics of the solvers gets written down and argued over before a kernel is
   written (§5).
3. **One implementation of each thing.** version_4 accumulated several -- the rules exist as
   straightforward Python *and* as compiled kernels, the lattice ordering is spread across a module
   that need not exist, and the state a solver receives changed repeatedly as the model grew. The
   goal is one representation per concept, with the shared contracts stated rather than implied
   (§6).
4. **One solver, two objectives.** Expected points and win probability differ only in the leaf
   functional the kernel maximizes, and they should share everything else. The EV model is not
   scaffolding: it is trained separately, stands on the ladder in its own right, and is what the
   board-aware model falls back *to* (§5).
5. **The full lattice, solved.** Every `(s_h, s_v, seat)` state, in descending `s_h + s_v` so that
   successor values are constants rather than estimates (§8). Because the EV model is the fallback,
   a partial sweep is a usable product rather than a failed one -- which makes the sweep's extent a
   schedule decision instead of a bet.
6. **A model that ships.** Small enough to sit in memory inside the trainer, which is a far harder
   constraint than storing it on disk and is what §11 is written against.
7. **Correctness argued against the rules, not against version_4.** An independent oracle, built
   first, with every table validated against it before anything consumes it (§7).

### 1.1 Acceptance

version_4's relative model performance is **assumed**, not re-measured. The basis is that version_5
can carry equivalent correctness tests for the solvers and can train by version_4's methods -- not
that its outputs are reproduced.

version_4's own numbers are deliberately not used as targets, for the same reason version_3's were
not: both accumulated small implementation and mathematical bugs that nothing tested for. version_4
tightened this considerably and §7 is where version_5 argues it has tightened it further. This is
the one place version_5 departs from how version_4 treated its predecessor, which *did* adopt v3's
measured results as acceptance criteria for the rebuilt EV model.

### 1.2 Resource baselines

What makes "for less" checkable rather than a slogan. **version_4's resource numbers are usable as
baselines even though its model numbers are not**, and the distinction is worth stating: wall clock
and resident memory are measured directly rather than derived by the model about itself, so they do
not fail the way `W` and `epsilon` fail.

| | version_4 |
| --- | --- |
| one board, eight outer rounds | 990 s, and not converged |
| peak memory, one sweep worker | 10.5 GB |
| workers that fit, on 36 GB | 3 |
| `rem <= 12` (2,977 boards) | about 11 days |
| the full lattice (14,641 boards) | never attempted |

Set version_5's targets against these before implementation starts, since moving them is the point.
Note the first row carries its own warning: 990 s bought a board that had not converged, so the
figure to beat is worse than it looks and the convergence budget is itself unknown (§5).

### 1.3 Non-goals

Several follow from decisions already made, and are recorded so the rewrite does not grow into them.

* **Reusing version_4's code**, or anything from the prototypes. version_4 is a reference to read,
  not a library to import -- the same relationship version_4 had to version_3.
* **Interoperating with version_4 at runtime.** The ladder compares version_5's models against each
  other and does not need to score version_4's. Constants are regenerated rather than copied, so
  the two versions share no artifacts either.
* **Beating version_4 on playing strength.** The target is the same answers for less resource cost;
  a strength improvement would be a pleasant accident, not a requirement.
* **Re-measuring version_4's models** to establish the above. See §1.1.
* **A general-purpose game solver.** The code is specialised to this problem deliberately. The one
  axis of generality in scope is the mini-game parameterization (§7), and that exists to make
  correctness checkable rather than to support other games.
* **Three- and four-handed cribbage**, and **rule variants** beyond the mini-game parameters.
* **Opponent modelling and deliberately exploitative play.** The model is equilibrium-based and its
  metrics are computed over belief priors.

The last three are deferred rather than rejected: if they are wanted they belong to a future
version, not to this one.

## 2. Summary of version_4 and learnings from it

version_4 set out to replace version_3's objective -- expected point differential -- with the
probability of winning, and it succeeded at that: the model design works, it is theoretically
computable on the hardware available, and it beats every other rung on version_4's own ladder. What
it did not do is run. The sweep the whole win-rate architecture exists to feed was never executed
over a complete band, so version_4 ends as a validated design with three solved boards rather than
a solved game. That gap is version_5's brief.

The learnings below cost more to obtain than the code did, and most of them are invisible from
reading the source.

### 2.1 What version_4 built

Three tiers of milestone, all of which shipped with tests:

* **M0 to M10** -- the rules engine, the game driver and log, the ladder with paired games and
  BayesElo, the discard solver, the pegging trainer and its information-set key, the compiled
  kernel extraction, the lattice sweep and the gate, and a converged EV model.
* **V1 to V7** -- the four-ply opening solved by CFR over a public tree, the tail table it is
  solved against, and the solved head served as a policy. This is where the pegging model stopped
  being tabular everywhere.
* **W1 to W9** -- the same head re-valued against win probability rather than points: the tail
  table valued as an outcome *pair*, the hand boundary, the discard priced off a crib basis, the
  per-board outer loop, the sweep driver, and the storage and serving of a solved board.

The suite finishes at **842 tests passing**, 65 deselected as slow.

### 2.2 What it measured

The results version_5 inherits as orientation, with the caveat from §1.2 that the model numbers are
not acceptance criteria.

| | |
| --- | --- |
| lattice states, and games | 29,282 states, **14,641 games** -- one solve fixes a dealer and yields both seats |
| antisymmetry of the surface | 2e-14 |
| solved-opening coverage, after the reconstruction was fixed | 74.2% to **98.4%** |
| pegging exploitability, occupancy-weighted | **+0.00493** on the lead, +0.00583 mid-hand |
| the corner board `(120, 120)`, eight outer rounds | `W = 0.367348`, **not converged** |
| the board-aware rung at the corner, over 240,000 games | **+0.0982** win rate, splitting +0.0556 opening and +0.0396 discard |
| one board's opening strategy | 17,035,382 cells; 1.73 MB compressed, **17.0 MB resident** |
| occupancy of `rem <= 12` | **10.5%** of hand boundaries, 2,977 boards |
| occupancy of the top three boards | 0.05% of boundaries, about one game in 215 |

The corner result is the clearest statement that the objective change was worth making: at
`(120, 120)` a single peg point ends the game, and a head solved for point differential is answering
a different question. It is also the narrowest -- weighted by occupancy those three boards are worth
0.00005, so the gain has to hold across the band to matter to a game.

### 2.3 What it did not finish

* **The sweep never ran over a complete band.** Three boards of the top corner are solved and
  stored; the other 14,638 are not.
* **The corner did not converge.** All three boards stopped on the round cap rather than the
  tolerance, at three outer rounds and again at eight, and `(120, 120)` moved 0.019 between them.
  The convergence budget is therefore unknown, and the cost estimates built on it are floors.
* **Parallel speedup was never measured.** Two attempts were killed by the memory ceiling before
  producing a number.
* **Named residuals.** Nobs is suit-selected the way the flush is and never got the equivalent fix
  (worth roughly +0.064 in the shows). The tail ordering falls back beyond four plies.
* **version_4's M11 to M14** remain open, including its trainer, which §12 carries into this version.
  (Not to be confused with this document's M11 to M14, which are different deliverables -- §16.)

### 2.4 The learnings that changed this design

**Build the oracle first.** The three worst bugs in the win-rate solver all had correct mathematics
and wrong inputs: heels folded into the boundary (exact for the value, wrong about the order --
0.4109 against the engine's 0.3871), shows read off the uniform-suit conditional rather than
conditioned on the flush bit, and shows averaged across seats, which erased a real 0.15-point
pone/dealer difference. No amount of arguing over the formulation would have caught any of them.
What caught them was scoring real deals through the rules engine, about twenty seconds a
measurement. It was built twelfth. The underlying failure is that every reference was itself
unvalidated, so most debugging compared one derived number against another and could not say which
was wrong. §7 is written against this.

**Damp the outer loop; simultaneous best response does not converge.** Both stages answering each
other's last move at once flattened and then rose: 1.539, 1.360, 1.295, 1.253, then **1.271 and
1.299**. Damping each round's best response into the running distribution at `1 / (t + 2)` fixed it.
version_4's discard solver already damped for this reason, and its §18.5 records the mistake being made
and undone once before W7 made it a second time -- which is why it belongs here as a design fact
rather than as a property of the code.

**Two different averaging mechanisms live in this model and should not be conflated.** The inner one
is CFR's own: the reach-weighted uniform time average of the strategy sequence, which is equation 3
of Lanctot, Waugh, Zinkevich and Bowling, *Monte Carlo Sampling for Regret Minimization in Extensive
Games* (NIPS 2009), and which version_4 implements as written. The outer one is the alternation
between the discard stage and the pegging stage, where each best-responds to the other's current
belief. MCCFR is about how to sample within a single run and says nothing about that outer loop;
`1 / (t + 2)` is not from it.

**The durable finding is that the outer loop needs damping, not that `1 / (t + 2)` is the right
damping.** That schedule is exactly the running mean of the best responses, which makes it classical
fictitious play, and it is the obvious first thing to try rather than a tuned choice -- version_4
compared it against nothing. Other schemes are available and untested here: a fixed step size, which
tracks rather than averages; `1 / t^a` for `a` in `(0.5, 1]`; linear weighting that favours later
rounds, as CFR+ does inside the inner loop; and predictive or extrapolated updates. Given that
version_4's corner boards never met their tolerance at all, the outer-loop schedule is a reasonable
place to look for the missing convergence, and §5 should treat it as a parameter to measure rather
than a constant to inherit.

**A point pair carries no order, and near the target that is fatal.** Whoever crosses first ends the
hand, so a leaf that stores only `(points_h, points_v)` cannot price the endgame. Retrofitting order
cost a 980 MB table, a four-ply horizon and a sentinel for "never", and it still falls back past
that horizon. §5 requires the leaf to carry order natively.

**Suit-dependent rules cannot be patched one at a time.** The keep class was a rank multiset with
the flush bolted back on as a separate probability. That worked because somebody noticed the flush.
Nobs is suit-dependent in exactly the same way and nobody noticed, so it is still wrong. A
representation that is correct only where someone remembered to make it correct fails silently
wherever they did not. §6 replaces the enumeration with an isomorphism.

**Memory was the binding resource, not speed.** One sweep worker peaks at 10.5 GB, so a 36 GB
machine runs three workers and not ten, and two sweeps were killed with no traceback before anyone
measured it. The figure was wrong three times first, each version an undersampled peak. Whether the
same resource binds version_5 is open; the lesson that survives is to measure which one does before
optimising the other.

**Measure the storage question rather than reasoning about it.** version_4's §14.1 proposed delta-encoding a
board's strategy against its neighbour, on the sound premise that adjacent boards barely differ --
and only 5.75% of cells do differ. The conclusion was still wrong: flat `uint8` compressed to
1.73 MB where the `int8` delta reached only 2.01 MB, because the compressor already exploits the
repetition a delta destroys. The companion idea, four bits a decision because most nodes are pure,
failed too: **only 15% of rows** put more than 0.999 on one action.

**Artifacts need to be resumable, not merely readable.** A strategy keyed on node index is silently
wrong against a renumbered tree -- it answers every lookup with another position's move -- which
needed a tree digest stored beside it. A shelf of solved policies written without their values
cannot be resumed from at all, because the boards below would read their successors out of a stale
surface with nothing downstream noticing.

**Served models must report their own coverage.** The opening head was keyed on the lay record
sorted rather than in play order, silently failing to key 7.3% of in-window decisions. Nothing about
the games looked wrong. The counters that exposed it are nearly free.

### 2.5 What carries as knowledge rather than as code

version_5 is a full reimplementation, so the useful list is not what stays the same but what
transfers as knowledge. The line that matters runs between claims that hold under any policy and
claims measured under version_4's.

**Carries.**

* **The rules and the state-space facts.** Properties of cribbage and of its representation, true
  regardless of implementation: 14,641 games over the lattice, 962,988 suit-isomorphic six-card
  hands, the keep-class sizes at each level of suit detail (§6), and §3.4's argument that every hand
  awards at least one point -- which is what makes the descending sweep acyclic and finite.
* **The model design**, including the descending-order induction that turns successor win rates into
  constants. This is the input to version_5, not a hypothesis it re-tests.
* **version_4's resource measurements** (§1.2), for the reason given there.
* **version_4's negative results** (§2.4), which are worth as much as its positive ones and cost as
  much to obtain -- the outer loop needing damping, delta-encoding making a strategy *larger*, only
  15% of rows being pure, and a point pair without award order being fatally wrong near the target.
  Note the negative results carry as *findings*, not as settled parameters: that the outer loop must
  be damped carries, while `1 / (t + 2)` being the way to damp it does not.
* **The bug classes** (§2.4), as things to design against rather than test for -- suit-dependent
  rules patched one at a time, information-set keys that answer with the wrong position's move,
  artifacts that cannot be resumed from, and coverage gaps that show up in nothing.

**Does not carry.**

* **Any code, or any artifact.** Constants are regenerated (§6).
* **version_4's model numbers as acceptance criteria** -- `W`, `epsilon`, expected values. §1.1.
* **version_4's occupancy and coverage figures as targets.** They are measured under version_4's
  policies and shift with the policy; useful for orientation, not for acceptance.

## 3. The game

version_5 rebuilds the rules engine from scratch (§1.3), so this document is the specification for
re-deriving it. This section is that specification: what cribbage is, what a hand is worth, and
which of those facts every later section quietly depends on. It is carried from version_4's §3
largely unchanged, because the rules did not change -- with two additions noted where they occur,
the parameterization in §3.1 and the minimum hand in §3.4.

Everything here is a **rule**, which in this version means it is also the oracle. §1.1 declines to
use version_4's numbers as acceptance criteria, so the rules are the only external reference
version_5 has, and §7 is built on scoring real deals against them.

### 3.1 Setup and the deal

Two players, a standard 52-card deck, first to **121** points. The first deal is decided by cutting
for low card; the deal alternates every hand thereafter, so `seat` (§4) flips each hand and is not a
property of a player.

Each hand: six cards each, and **both players discard two** to the **crib**, which counts for the
dealer. The pone then cuts the remaining deck and the dealer turns up the **starter**. The starter
is never played -- it joins both hands and the crib at the show. If it is a Jack the dealer
immediately pegs **2 for his heels**.

Ranks are `A, 2 ... 10, J, Q, K`. Two different notions of a card's identity matter and confusing
them is the classic implementation bug:

* **value**, for the running count during pegging: ace is 1, pip cards their face, and `J`, `Q`, `K`
  are all **10**;
* **rank**, for pairs and runs: thirteen distinct ranks, ace **low**, and runs **do not wrap** --
  `Q-K-A` is not a run.

**New in version_5: the game's size is parameterized.** version_4 could not check its solvers
against exact answers, so it built a separate small game to solve exhaustively -- in a parallel
package, which meant the thing being tested was never the thing that shipped (§7). Here the
dimensions are parameters of one implementation and the standard game is one setting of them. The
candidates, with the parameter set itself a §6 decision rather than settled here:

| | standard | version_4's small game |
| --- | --- | --- |
| ranks | 13 | 5 |
| suits | 4 | 4 |
| cards dealt each | 6 | 6 |
| cards kept | 4 | 4 |
| target | 121 | 121 |

The two pegging thresholds (15 and 31) and the show's five-card count are tied to the rules rather
than to the deck, and whether they can be parameterized coherently at small rank counts is an open
question -- a five-rank deck has a different relationship to 31 than a thirteen-rank one.

**The split of ownership: §6 decides the parameter set, §7 decides what it is for.** The set runs
through every kernel signature and every table shape, so it is settled before code exists (§6.6);
what the small settings are used for, and which properties get checked exhaustively there, is §7.2's.
Profiling decides whether the parameterization costs anything in the compiled path, which is the
check that says whether the approach survives at all.

### 3.2 Pegging

The pone leads. Players alternate laying one card face up on a shared pile and announcing the
running total, which **may never exceed 31**.

Scoring as cards are laid, counting only within the current series -- that is, since the last reset:

| event | points |
| --- | --- |
| total reaches exactly 15 | 2 |
| total reaches exactly 31 | 2 |
| card matches the rank of the previous card (pair) | 2 |
| third consecutive card of that rank | 6 |
| fourth consecutive card of that rank | 12 |
| the last `k >= 3` cards form consecutive ranks in any order (run) | `k` |

Runs are detected over the last `k` cards **regardless of the order they were played in**, the
longest such `k` counts, and an intervening card that does not fit breaks the sequence.

**Go, and the reset.** A player unable to play without exceeding 31 says *go*; the opponent
continues playing while able. When neither can play, the last player to have laid a card scores
**1 for the go** -- or **2 for the 31** if the total is exactly 31, *instead of* the go point, not in
addition to it. The count then resets to zero and **the player who did not lay the last card leads
the new series.** Play continues until all eight cards are gone; the final card scores 1, or 2 if it
made 31.

Note that pegging is the one phase that reads no suits at all. That is what licenses §6's coarser
keep class for the pegging solver, and it is a rules fact rather than an approximation.

### 3.3 The show

Each of three holdings is counted **with the starter**, as five cards:

| | points |
| --- | --- |
| every distinct subset summing to 15 (by **value**) | 2 each |
| every distinct pair of equal **rank** | 2 each -- so a triple is 6 and a quad is 12 |
| every distinct run of 3 or more consecutive ranks, counted with multiplicity | 1 per card in the run |
| flush: all four cards of a **hand** sharing a suit | 4, or **5** if the starter matches too |
| flush in the **crib** | **5 only** -- all four crib cards *and* the starter. There is no 4-point crib flush |
| **his nobs**: holding the Jack of the starter's suit | 1 |

The maximum is 29. The crib's flush rule is the one asymmetry in the scoring and the one most often
implemented wrong.

**The order is fixed and it matters: the pone counts first, then the dealer's hand, then the dealer's
crib.** That is not a presentational detail -- §5 makes the whole endgame turn on it.

**Exactly two rules in the entire game read a suit: the flush and his nobs.** version_4's §3 states
this correctly and its implementation then took it as licence to discard suits from the keep class
and patch the flush back on. Nobs is the other half of the same sentence and never got patched,
which is where roughly +0.064 of error in the shows comes from. The list is short enough to enumerate
and that is exactly why enumerating it failed -- see §6.

### 3.4 Ending the game

A player wins the moment their score **reaches or exceeds 121**, and play stops immediately. Not at
the end of the hand, not at the end of the count -- immediately, mid-pegging or mid-show.

This single rule is what makes the win-probability objective a different problem from the EV one. It
means the pone counting first can win before the dealer counts a 24-hand; it means the dealer's crib
is worth nothing if the pone counts out first; and it is why a hand is not an atomic transition near
the target.

**New in version_5: every hand awards at least one point, and the structural minimum is exactly
one.** The lower bound comes from §3.2 -- the last card always pays, so no hand can score nothing --
and that bound is what makes the descending sweep acyclic and finite (§8): every hand strictly
increases `s_h + s_v`, so no board is its own successor.

The *exact* minimum is worth stating separately because version_4 got it wrong in a way nothing
caught. Both hands and the crib can score zero, and the play can yield only the single last-card
point, so a one-point hand is possible by the rules. version_4's measured transition kernel puts the
smallest total gain at **two**, at mass 1.5e-07 -- fifteen occurrences in 100 million sampled hands
-- and version_4 then quoted that two as though it were structural, which propagated into a design
claim, a measurement design and a test assertion that would never have failed. §7 records the general
form of that mistake. The rule is one; the measurement is two; they are not the same statement.

### 3.5 What a hand is worth

In §4's notation, the hero's points from one hand:

```
points_h = show_points(hero's keep + starter)
        +/- crib_points(hero's discard, villain's discard, starter)  [+ if hero deals, - if not]
        +/- 2 * 1[starter is a Jack]                                 [his heels, to the dealer]
        + peg_points(hero) - peg_points(villain)
```

Under an EV objective this decomposes cleanly and additively, which is what lets the EV model split
into a discard stage and a pegging stage joined by a single mean-valued array. Under win probability
it does not, and §5 is where that stops being enough.

Two subtleties worth carrying, both of which version_2 got wrong and version_3 fixed:

* **his heels is a per-node constant, not a global one.** A player knows their own six cards, so the
  starter is uniform over the 46 they cannot see, and holding Jacks lowers the odds of cutting one:
  `2 * (4 - jacks_in_my_six) / 46`. Under EV it changes no discard decision -- the same constant is
  added to all fifteen options -- but it changes every reported number, by roughly +/-0.17 points a
  hand a seat. The two players compute different values for the same physical event because each
  conditions on its own unseen 46, and that is correct rather than inconsistent;
* **the crib sign flips with `seat`**, and the pegging term is a **differential**, so that every term
  is in the same units and the discard is a plain argmax.

**The linearity shortcuts do not survive the objective, and version_4 proved it the hard way.**
Several terms above are decision-irrelevant under EV *precisely because* expectation is linear. His
heels is the clearest case: a common additive term across all fifteen discards cancels in an argmax
over expectations, but under `p(win)` it sits *inside* `W`, and a common random term does not cancel
out of a nonlinear function. `E[W(score + heels + option)]` need not rank the options the way
`E[W(score + option)]` does, and the heels event is correlated with the show scores through the
shared starter.

version_4 folded heels into the hand boundary -- which is exact for the *value* and wrong about the
*order*, since heels is pegged before a card is laid -- and read 0.4109 at `(120, 120)` where the
rules engine plays 0.3871. The fix was to price two boards and mix them. So the warning is not
hypothetical: **audit every "constant across options, so ignore it" shortcut against this argument
before carrying it**, and expect the error to appear as a plausible number rather than as a failure.

### 3.6 State-space facts

Facts about cribbage and its representation, not about any implementation, and therefore the part of
§2.5's carried knowledge that survives the rewrite untouched. Every count below was re-verified by
enumeration rather than inherited from version_4's document:

| | count |
| --- | --- |
| 6-card suit rotations | **962,988** |
| 5-card suit rotations | 134,459 |
| 4-card suit rotations | **16,432** |
| discard-pair classes, as `(rank multiset, suited?)` | 169 |
| score states, both seats | **29,282** = 121 x 121 x 2 |
| games to solve, using antisymmetry | **14,641** |

The keep class has more than one defensible size, because how much suit detail it needs depends on
which phase is asking. §6 owns the choice; the ladder is:

| 4-card keep class | count | flush | nobs |
| --- | --- | --- | --- |
| rank multiset only (what version_4 used) | 1,820 | needs patching | wrong |
| `(ranks, is_flush)` | 2,535 | exact | wrong |
| `(ranks, is_flush, jack suit counts)` | 3,485 | exact | exact |
| full suit rotation | 16,432 | exact | exact |

Because only the flush and his nobs read a suit (§3.3), canonicalizing by suit rotation is **exact**
rather than an approximation, and it is what makes the discard stage tractable at all. The
14,641 follows from §4's antisymmetry: one solve fixes a dealer and yields both seats' strategies.

### 3.7 What the implementation must reproduce exactly

The drift version_5 accepts is drift in *structure*, not in *rules*. Everything in §3.1 to §3.4 is a
rule, and there is no room to be approximately right about any of it -- because §1.1 gives up
version_4's numbers as a reference, which makes the rules the only oracle there is. A rules engine
that is subtly wrong does not produce a wrong answer that some other model contradicts; it produces
a wrong answer that everything downstream agrees with.

The items most likely to be got wrong, in rough order of how quietly they fail:

* **the crib's five-card flush rule** -- a four-card crib flush is worth nothing, unlike in hand;
* **his nobs**, which is the suit-dependent rule that gets forgotten because the flush is the one
  people remember;
* **the go and the reset** -- that 31 pays 2 *instead of* the go's 1 rather than as well as, and that
  the player who did **not** lay the last card leads the next series;
* **runs order-insensitively over the last `k`**, longest wins, broken by an intervening card;
* **value versus rank** -- `J`, `Q`, `K` are all 10 for the count and three distinct ranks for pairs
  and runs, and aces are low with no wrap;
* **the suit canonicalization and the mapping back to physical cards**, which fails by returning a
  legal discard -- the right pair of the wrong hand -- and is the reason §6 adopts a published
  isomorphism rather than a hand-built one;
* **the show order**, and that scoring stops the instant a player reaches 121.

version_4's §3 noted that the last item had no version_3 counterpart to test against, because
version_3's objective did not care who crossed first. version_5 has no such gap: the rules engine
scores a real deal and says who won, so every item on this list is directly checkable, and §7's
strategy is to check them before anything is built on top rather than after something disagrees.

## 4. Metrics and definitions

The vocabulary the rest of the document uses. Nothing gets measured before this section says what is
being measured, and **this section is the authority** -- where another section disagrees, the other
section is wrong.

Carried from version_4's §4 with three changes: `epsilon` is given one definition (§4.4), because
version_4 used the name for three different quantities; two symbols are dropped rather than carried,
for reasons given in §4.7; and the distinction between policy-conditional and structural claims is
promoted from an informal habit to a definition (§4.8).

### 4.1 Two states, one value function

The design needs both a hand-boundary state and a within-hand state, and conflating them is the
mistake §5 exists to prevent. They get separate letters:

* **`S`, the lattice state**, holds between hands. It is complete there and it is what the sweep
  walks over;
* **`H`, the within-hand state**, holds during a hand. It carries the *live* scores -- points are
  awarded mid-hand and the game can end mid-hand -- plus where in the hand play is and what the
  acting player knows.

`W` is written against both. It is one quantity -- the hero's probability of winning -- and which
state it is evaluated at does not change what it means, so there is no second letter for it. `W(S)`
is `W(H)` at the boundary where a hand begins.

**The two models sit at the two levels, and that is the cleanest way to say what they are.** The EV
model works at `S`: a hand collapses into one draw and never has to be represented from the inside,
which is what makes it cheap. The board-aware model works at `H`, because the game can terminate
before the hand does and a hand near the target is not an atomic transition (§3.4). `H` is what the
extra cost buys, and §5's fallback rule is therefore a statement about which level a decision is
answered at.

### 4.2 Notation

Two conventions behind the choices below. **No numeral indexes two different things** -- the two
players are `h` and `v` rather than 1 and 2, so a subscript is never ambiguous between "which player"
and "which stage", and the gaps are named for their stage rather than numbered. **Quantities that
pair are one symbol with two subscripts**, so that the swap in §4.3 is visibly a swap.

| symbol | meaning |
| --- | --- |
| hero, villain | the player a value is written from, and their opponent. Subscripted `h` and `v` |
| `s_h`, `s_v` | the two scores, each in `[0, target]` |
| `seat` | `PONE` or `DEALER`: which role the hero holds this hand. A distinct type, never a bare `0`/`1`. **The only dealer indicator in the design** -- there is no separate dealer bit |
| `S = (s_h, s_v, seat)` | the hand-boundary state. **Live** when both scores are below the target; there are 29,282 |
| `H = (s_h, s_v, seat, phase, key)` | the within-hand state: live scores, which phase (pegging / pone's show / dealer's show / crib), and the acting player's information set |
| `W(S)`, `W(H)` | the hero's probability of winning, from a hand boundary or from inside a hand |
| `points_h`, `points_v` | points the two players score in one hand. **Not** `delta_h` -- see below |
| `K(S)` | the hand-level transition kernel out of `S`, a joint histogram over `(points_h, points_v)`. **Narrower in version_5 than in version_4** -- see §4.7 |
| `mu(S)` | **visited mass**: the probability real games pass through `S`. Policy-conditional (§4.8) |
| `epsilon_discard_h`, `epsilon_pegging_h` | the **hero's** per-stage exploitability, in win probability per hand (§4.4) |
| `epsilon_discard_v`, `epsilon_pegging_v` | the **villain's**, same units |
| `epsilon_h`, `epsilon_v` | one player's total: `epsilon_discard_h + epsilon_pegging_h`, and likewise for `v`. **The convergence target binds these** (§4.4) |
| `epsilon` | `epsilon_h + epsilon_v`, the pooled gap over both players -- the standard zero-sum convergence measure (§4.4) |
| `delta_discard_h`, `delta_pegging_h` | the EV model's analogues for the hero, in **points per hand** |
| `delta_discard_v`, `delta_pegging_v` | the villain's, same units |
| `delta_h`, `delta_v` | one player's total: `delta_discard_h + delta_pegging_h`, and likewise for `v` |
| `delta` | `delta_h + delta_v`, the pooled gap for the EV model |
| LOS | likelihood of superiority: `P(A is stronger than B)` given the results (§9) |

`epsilon` and `delta` are **not comparable and never summed**: one is a probability, the other is
points a hand. A single number mixing them is always a bug.

### 4.3 The zero-sum identity

```
W(s_h, s_v, seat) + W(s_v, s_h, other(seat)) = 1
```

Swapping hero and villain swaps both the scores and the seat, and exactly one player wins. Terminal
conditions are `W = 1` once `s_h` reaches the target and `W = 0` once `s_v` does; both cannot hold,
because play stops the instant either is reached (§3.4). The identity holds at `H` as well as at `S`,
which is what makes it assertable inside the within-hand solve.

Stated here because three later sections lean on it: §8 asserts it on every state as the sweep
computes it and uses it as a cheap check on a partial surface, §9 uses it as the correctness check a
ladder cannot provide, and it is the signature of the seat/role confusion that produced seven
version_3 bugs. It is also what reduces 29,282 states to **14,641 solves**: one solve fixes a dealer
and yields both seats.

### 4.4 Exploitability, and the convergence target

version_4 had three distinct quantities in play that a target could plausibly have been stated
against -- a throws-only objective gap, a pooled two-seat exploitability, and a keep-movement
stopping tolerance -- and never said which one a target meant, which made any target unfalsifiable.
There is one definition here.

**A player's exploitability is the sum over their two decision stages:**

```
epsilon_h = epsilon_discard_h + epsilon_pegging_h        and likewise for v
epsilon   = epsilon_h + epsilon_v
```

`epsilon_h` is the most the villain could gain by best-responding to the hero's strategy, expressed
as win probability per hand, and `epsilon` is the pooled gap over both players. **The target binds
the per-player quantities: `epsilon_h <= 1e-3` and `epsilon_v <= 1e-3`** -- no strategy in the model
should be exploitable for more than a thousandth of a win per hand.

Both are worth reporting, and the pooled one is not a worse version of the per-player one. In a
two-player zero-sum game `epsilon` is the duality gap, and a profile whose players each have
exploitability at most `x` is a `2x` equilibrium -- Theorem 1 of Lanctot, Waugh, Zinkevich and
Bowling (NIPS 2009) states exactly this. So `epsilon` is the standard convergence measure and the
right thing to plot, while `epsilon_h` and `epsilon_v` are what a *bar* has to be stated against,
since a pooled figure cannot certify that either player individually clears one. version_4 computed
the pooled quantity, which was correct as a convergence measure; what it lacked was the per-player
components, so it could never say which side of the model was the exploitable one.

Three further properties the definition pins down. version_4's implementation satisfied all three
-- its exploitability routine takes whatever units the leaves carry, so it reported win probability
in the win-rate solver and points in the EV one -- so these are stated to keep them true rather than
to correct anything:

* **In win probability, not points**, which means the pegging term is expressed in win-rate units at
  the board rather than as a point differential converted afterwards.
* **Per hand.** It composes over a game only as an upper bound, and only if the opponent exploits at
  every hand -- so "about nine hands, therefore a one percent edge" is a ceiling and not an estimate.
  This is the one version_4 stated loosely, in prose rather than in code.
* **Against a best response, not against a named opponent.** A ladder result says one model beats
  another; `epsilon` says how much room anyone has against this one. They answer different questions
  and §4.5 keeps them apart.

`delta` carries the same four-way structure in points per hand for the EV model, so that the two
objectives are diagnosed the same way. The units never mix (§4.2).

**The sum is a proxy for the joint gap, and that is an assumption rather than an identity.** A single
best response that exploits both stages together is free to coordinate across them, so its gain is
not in general the sum of the two per-stage gains. The assumption here is that **at convergence the
two are close**, which is the regime the target is stated in: a model with little to exploit in
either stage has little joint coordination to offer either. Away from convergence the proxy is
looser, which matters for reading the curve but not for reading the stopping test.

This is a choice made on practicality, not preference -- **computing the joint quantity is not
tractable against this model**, since a joint exploiter would have to best-respond across the discard
and the whole pegging tree at once rather than against one stage with the other held fixed. §10
carries it as a named approximation rather than leaving it implicit here.

**A calibration, so the target is not merely aspirational.** version_4's measured pegging
exploitability alone was roughly **5e-3** in win probability, occupancy-weighted (+0.00493 on the
lead, +0.00583 mid-hand), before any discard term. The target is therefore about five times tighter
than version_4 reached on one of the two stages, and version_4's corner boards never met even their
much looser stopping tolerance. Whether 1e-3 is reachable is an open question and §5 owns it.

### 4.5 What "better" means, and in what units

Three claims, three units, not interchangeable:

| claim | unit | instrument |
| --- | --- | --- |
| this model is closer to optimal | `epsilon`, probability | best-response search (§7) |
| this model beats that one | Elo + LOS | the paired-game ladder (§9) |
| this model implements the rules | exact agreement | the oracle (§7) |

**The third row is where version_5 differs from version_4.** version_4's equivalent row read "the
rebuilt EV model is correct" with version_3's numbers as the instrument -- it inherited its
predecessor's outputs as acceptance criteria. §1.1 declines that, so correctness is established
against the rules instead, which is a stronger check and the reason §7 is built the way it is.

**Points per hand is a diagnostic, not a headline**, from the moment win probability is the
objective. It remains the right unit for the EV model considered on its own terms.

The trap this subsection exists to prevent is quoting one row and meaning another. version_3 supplies
the worked example: a model 0.044 worse in exploitability was indistinguishable from its rival on the
ladder, so "better" was simultaneously true and false depending on the instrument. **Every
comparative claim in this document names its row.**

**A converged policy says what a seat does and not why, and no row here carries the difference.**
§5.8's loop is a fixed point: both seats adapt to each other over rounds, so a behaviour in the
answer is jointly caused by the game and by the opponent that co-evolved with it, and the two are
not separable by looking at the result. The worked example is the corner's discard. Against the EV
solution it keeps a card worth four or less on **90.4%** of hands rather than 66.0%, and throws 1.24
points higher on average -- the two policies agree on 9.0% of hands, so it is a different discard and
not a tilted one. It is tempting to read that as denying the dealer an immediate fifteen, since a
lead under five cannot be answered to fifteen with any card. But the **dealer shifts by as much**
(+0.2496 against the pone's +0.2440), and a dealer facing an opponent that now hoards low cards has
a pairing reason to hold low cards that has nothing to do with fifteens. Both stories fit; the
solve cannot choose between them.

**Only an intervention can**, which is why §9.2's differencing is built the way it is: hold one
seat at a fixed policy and best-respond with the other, as the `AE` and `EA` arms did for the play
at §7.4. Absent that, a converged policy supports correlational claims about what it does and
causal ones about nothing. Stating a mechanism anyway is the same error as quoting the wrong row,
and it is easier to make because the story usually sounds right.

### 4.6 What an error bar means here

Each instrument needs its own answer to "how much evidence settles this", and they differ by orders
of magnitude:

* **`epsilon`** is a search over an enumerated population, not a sample. Its uncertainty is *which
  states were enumerated*, not sampling noise -- so it carries a coverage caveat rather than an error
  bar, and reporting it with one would be a category error;
* **Elo and LOS** are sampled, and LOS *is* the confidence statement -- there is no separate interval
  to quote alongside it. §9 owns how many pairs a given threshold needs; the reference point is that
  version_3 needed roughly 100k *unpaired* games to resolve a margin at all;
* **`mu`** is sampled and policy-conditional, so it carries both an interval and the name of the
  policy it was measured under (§4.8).

### 4.7 Notation differences from version_4

Recorded rather than changed silently, because each of these was load-bearing in version_4 and a
reader coming from that document will look for them.

**`points_h` and `points_v` replace version_4's `Delta_h` and `Delta_v`** for the points scored in a
hand. version_4 distinguished the hand award from the per-stage gaps by case alone -- capital delta
against lowercase -- which does not survive being written in plain text, and a symbol that means two
things is exactly what §4.2's first convention forbids. The gaps keep the `delta` name.

**Two symbols are gone.**

* **`a`, the aggression parameter.** version_4 carried a low-dimensional fitted surface as the
  fallback for the region the exact solve could not reach. version_5's fallback is the EV model
  (§5), which is a full model rather than a one-parameter approximation, so there is nothing for `a`
  to parameterize.
* **`sigma`, the swing.** version_4 used it to decide where to spend training effort, since it could
  not solve everywhere. §1 assumes the full sweep, which removes the allocation problem that `sigma`
  existed to solve. If it returns it will be for the trainer -- "how much did this decision matter"
  is the same quantity seen from the user's end -- and not for the solver.

`K(S)` survives but does less. version_4 needed it to *compute* `W` over the lattice; version_5
computes `W` by solving each board explicitly (§8), so the kernel is needed only for occupancy and
for orientation. That is a genuine simplification and it should be reflected in how much machinery
gets built around it.

### 4.8 Policy-conditional and structural claims

A distinction used throughout, promoted to a definition because version_4 blurred it and paid for it.

* A **structural** claim follows from the rules and the state space, and holds under any policy.
  The counts in §3.6 are structural. So is "every hand awards at least one point", and so is the
  antisymmetry in §4.3.
* A **policy-conditional** claim is measured, and is a property of whoever was playing. `mu` is
  policy-conditional. So are coverage figures, hand counts per game, and every ladder result.

The rule is that a policy-conditional number is cited with the policy it was measured under, and is
never quoted in a structural position. version_4's worked failure: the smallest total gain in a hand
was *measured* at two, quoted as though it were a rule, and used to justify a claim about which
boards end in one hand. The structural minimum is one (§3.4). Nothing about the numbers was wrong,
and the unjustified step still propagated into a design claim, a measurement design and a test
assertion that would never have failed. §7 carries the general habit that prevents it.

## 5. The version_5 model

The model, stated as mathematics before it is stated as code (§1, goal 2). It is version_4's model:
nothing here is new except the parameterization in §5.8 and the convergence target in §5.9. What is
new is that it is written down.

### 5.1 One kernel, one objective parameter

Every solver in this document maximizes the same thing -- the expectation of a **leaf functional**
`f` applied to what a hand produces -- and the two models differ only in which `f` they pass:

```
EV model            f(points_h, points_v)  =  points_h - points_v
board-aware model   f(points_h, points_v)  =  W(s_h + points_h, s_v + points_v, other(seat))
```

The second is a **table lookup, not a model**, because the sweep visits boards in descending
`s_h + s_v` and every successor is therefore already solved (§5.7). This is the whole reason the two
objectives can share an implementation: the kernel does not know which one it is running.

Two consequences that §6 has to honour. `f` closes over the board, so the board has to reach the
kernel -- that is what the score parameters are for. And `f` is **not** a function of
`(points_h, points_v)` alone near the target, for the reason §5.6 gives, which is the single most
expensive thing version_4 got wrong about its own leaf.

### 5.2 The two models, and the seam between them

| | EV model | board-aware model |
| --- | --- | --- |
| objective | `points_h - points_v` | `W` |
| state it works at | `S`, the hand boundary | `H`, within the hand (§4.1) |
| board-dependent | no | yes, one solve per board |
| cost | one model | 14,641 solves |

**The EV model is not scaffolding.** It is trained separately, it stands on the ladder in its own
right, and it is what the board-aware model falls back *to* in two cases: where the board-aware
solver has low coverage, and wherever the sweep has not reached. The second case is what makes a
partial sweep a product rather than a failure, and it turns the sweep's extent into a schedule
decision (§8).

The seam is therefore a real design surface and not an implementation detail. Two things about it
need specifying and neither is settled here: the **fallback rule** -- what triggers a handover, at
what granularity -- and how the handover is **measured**, since a rung that is board-aware in 10% of
its decisions and EV-optimal in the rest is neither model and has to be evaluated as itself.

**What `W` is where nothing has been solved, which is a third thing and is now settled.** A reader
outside the band still needs a number: a rollout ends by valuing the board its hand hands on to
(§5.6), so the lattice it reads is where every win probability it reports comes from. The stand-in
was `Lattice.affine` -- `0.5 + 0.002 * (h - v)` -- which exists to make M13's acceptance provable
and is a model of nothing. `model/bootstrap.py` computes it instead, and `scripts/bootstrap.py`
re-runs it as the band fills.

The EV model is board-blind, so **what a hand awards has the same distribution at every board** and
one sample of it drives all 14,641 cells. Two histograms are enough:

  * `joint[gp, gd]` -- how often a hand leaves the pone `gp` points and the dealer `gd`;
  * `first[x, y]` -- how often, when the pone needed `x`, the dealer needed `y`, and both got
    there, the pone got there first. §5.3's award order decides that and nothing else does.

The second is not a per-board question: §5.6's ladder records the dealer's total at each rung the
pone passed, so `ladder[x] < y` settles the race, and because the ladder is monotone **one sampled
hand answers a whole rectangle of boards** rather than a point. That is what makes a few hundred
thousand hands enough to fill a table the entire lattice reads.

Given those, `W` satisfies §5.6's recurrence everywhere and the lattice is a DAG -- §5.3's play
awards the last card to somebody, so every hand strictly increases the total and a board depends
only on boards nearer the end. **Sweeping totals downwards solves it exactly in one pass**: no
iteration, no tolerance, 14,641 boards in 0.14 s. Solved boards are pinned to their own value and
the recurrence is not evaluated there, so this is a bootstrap *off* the band and improves as the
band fills.

**Measured**, 400,000 hands at the standard size: 119 s to sample at 3,349 hands a second, 0.14 s
to solve, 0.21 MB stored for the whole lattice.

**It is checkable at exactly three boards, and that is the check.** The sweep has solved
`(119, 120)`, `(120, 119)` and `(120, 120)` for `W`; held out of the boundary, the recurrence says
`-0.0089`, `+0.0780` and `+0.0417` against what the solve found. That difference is the
board-blindness itself -- a board-aware seat at `(120, 119)` plays for one point and the EV model
does not -- so it is the abstraction gap of §12.6 with a number on it, at the only boards where the
number can be had. Those three are overridden in the shipped lattice, so the error is confined to
boards nothing has solved.

**What the fixture could not represent.** The affine `W` is flat at one half along the diagonal and
gives every board with the same lead the same value. The real one is neither: near the target it
runs between **0.19 and 0.75** over twenty-five adjacent diagonal boards, and it turns repeatedly.
That is not sampling noise -- 20,000 hands and 200,000 hands agree on it to three decimals -- it is
the parity §5.6 creates. A pone needing thirteen is losing badly, because thirteen is under its own
average and well under the dealer's; a pone needing six is winning, because **the pone shows
first** and gets there before the dealer's show and crib are counted. §3.5 says the curvature is
where the linear shortcuts die, and this is what the curvature looks like.

**`(0, 0)` is not a boundary condition**, though it sits in `resources/boards` with the rest. It is
the EV model, solved against the affine fixture as a stand-in for the differential, so its stored
value is an affine image of a point differential that happens to land in `[0, 1]`. Nothing in the
round file says so -- `__meta__` carries a digest and no objective -- so `surface.OTHER_OBJECTIVE`
names it, and the round format wanting an objective field is the real fix.

### 5.3 A hand, decomposed

One hand at board `S = (s_h, s_v, seat)` is a **sequence of scoring events in a fixed order**, and
the order is part of the model rather than a presentational detail (§5.6). Writing it as a sequence
rather than as a set of phases is deliberate: this list is what the leaf has to be able to replay.

| # | event | scores | kind |
| --- | --- | --- | --- |
| 0 | deal, and both players discard two of six | nothing | **decision** (both seats) |
| 1 | the pone cuts, the dealer turns the starter | nothing | chance |
| 2 | **his heels**, if the starter is a Jack | **2, to the dealer** | chance |
| 3 | the play, plies 1 to 8 | pegs, to whoever earns them | **decision** (alternating) |
| 4 | the pone's show | to the pone | determined |
| 5 | the dealer's show | to the dealer | determined |
| 6 | the crib | to the dealer | determined |

The hand's award is the pair `(points_h, points_v)` accumulated over events 2 to 6, and that pair is
what `f` consumes. Two decision points belong to the hero: the discard at event 0, and each lay at
event 3 where it is their turn. Everything else is chance or the villain.

**Play stops the instant either score reaches the target** (§3.4). That is what stops the hand being
a clean sum: the events are ordered, the game can end in the middle of the sequence, and everything
after that point scores nothing. So `points_h` and `points_v` alone do not determine the outcome --
§5.6 is the consequence.

**Heels sits at event 2, before any card is laid, and that placement is load-bearing.** It is the
one award that arrives before the first decision of the play, so a model that folds it into the hand
boundary has it in the wrong place in the sequence -- exact for the total, wrong for the order. That
is not hypothetical: version_4 folded it and read 0.4109 at `(120, 120)` where the rules engine plays
0.3871, and the fix was to price the heels and no-heels boards separately and mix them (§5.6).

### 5.4 The discard: the same maximization, one event earlier

The discard is **not a different kind of problem from the play**. Both are decisions inside one hand,
both are scored by what the hand eventually awards, and both maximize the expectation of §5.1's leaf
functional over the same objective parameter. Writing them as one design is the point of §5.1; giving
the discard its own machinery is how version_3 and version_4 ended up with a stage 1 and a stage 2
that had to be reconciled afterwards.

Event 0 of §5.3, and the hero's only decision before the play. Six cards are held and two thrown, so
there are `C(6, 2) = 15` candidates, each a partition into a **keep** `k` of four and a **throw** `t`
of two. Both players discard and all four thrown cards form the crib, which scores to the dealer.

**The value of a candidate is the same expression the play maximizes:**

```
V(k, t, seat)  =  E[ f(points_h, points_v) | k, t, seat ]

    EV model            f  =  points_h - points_v
    board-aware model   f  =  W(s_h + points_h, s_v + points_v, other(seat))
```

Identical `f`, identical objective parameter, and the same order-aware leaf underneath (§5.6). The
hero maximizes `V` in both cases; nothing about the discard needs to know which objective is running,
which is the property §5.1 exists to preserve.

**The crib basis is how that expectation is computed, not a second design.** §5.3's award sequence
splits cleanly on one fact: the crib (event 6) depends on the two throws, and every other event
depends on the keep. So the expectation factors over the crib's contribution `c`:

```
V(k, t, seat)  =  sum over c  of  P(crib scores c | t, seat) * U(k, c, seat)
```

with `U(k, c, seat) = E[ f | keep k, crib contributes c ]`. The throw enters **only** through the
crib's point distribution and the keep only through `U`, so pricing all fifteen candidates is a
matrix product rather than fifteen evaluations. That is an efficiency claim about the expectation
above, and it holds for either objective.

**Under expected points the basis collapses; under `W` it does not.** With `f` linear the sum over
`c` is just the crib's mean, `U` loses its `c` argument, and the discard becomes four independent
additive terms -- hand, crib, heels, play -- which is exactly the shape version_3's EV discard has.
Win probability is not linear, so the *distribution* of `c` matters rather than its mean: two throws
with equal expected crib can differ in `W` because one of them occasionally produces the eight points
that end the game. The basis over crib scores is what carries that, and it is the same reason §3.5
gives for why the linearity shortcuts do not survive the objective.

**`U` is read off the solved play, which is what couples the two stages.** A keep is priced by what
it is worth to actually play, against an opponent also playing well -- not by a sampled average over
holdings. The alternative is what version_4 served for most of its life: its pegging value defaulted
to zeros, so **every discard was priced believing a keep pegs the same as any other**. Because `U`
depends on the solved play and the play is solved against a keep distribution the discard produces,
the two are a fixed point rather than a pipeline, which is what §5.8's loop alternates over.

Two approximations enter here and §10 names both: the factorization treats the crib's contribution
and the play as **conditionally independent given the keep** when they share the starter, and
`P(crib scores c | t, seat)` marginalizes over **the opponent's throw**, losing the correlation
between what they threw and what they kept.

**The EV discard is a matrix product and the `W` discard cannot be, and M13 priced the difference.**
`model/bulk.py` refuses a curved `U` at construction, and it is worth being precise about why,
because only one of its three reasons is the one it checks. It collapses the crib to its mean, which
is exact for an affine `U` and silently wrong otherwise -- that is the check. It also contracts
against a table of cell *means*, and carrying the distribution instead takes the GEMM from **3.04 to
118.62 Gflop a batch**, which is the whole of the 12.9x that justifies the module. And -- the reason
no check can catch -- *every other term is collapsed too*: the hero's show is pre-averaged over the
starter, `Pegging` reduces the head's keep-pair matrix to one scalar per keep, heels is a weighted
constant, and the four are **added**. Under `W` none of those is legal, because §5.3's order decides
who crossed first and a sum cannot express it. A `Bulk` that accepted a curved `U` would still be
wrong three ways over.

**The shape a `W` discard has instead, validated at M13 against the rules.** The opponent's keep is
marginalised out *first*, into a board-free object per `(seat, keep, hero suit half, starter rank)`
with heels and both shows folded in §5.3's order -- the same move §5.6 makes against the board,
applied one level up. Contracting that against the lattice gives `G(keep, starter, crib)`, and a
hand's fifteen splits are then a contraction against `G`, which *is* `bulk`'s shape. Measured:

| stage | board-free | cost |
| --- | --- | --- |
| keep-pair cells | yes | 26 s, once |
| the marginalised objects -- 236,600 of them, 828 outcomes each | yes | ~0.8 h, **8.6 GB** |
| `G` across all 14,400 live boards | no | 0.2 h at 14 threads |
| sweeping 962,988 hand classes against `G` | no | 1.5 h, fused |

About **2.5 hours a pass**, against 144 h *per board* for the naive form that charges a full
evaluation to every keep pair -- four orders of magnitude, and the marginalisation is all of it. Two
kernels carry the rest: the crossing test compiled is **flat at 27-37 us** whether nothing crosses or
everything does, where in Python it tracked the crossing fraction from 333 us to 22,202, so §5.6's
hard case stops being the expensive one; and fusing the `G` gather with its contraction is 23x,
because the numpy path materialises a 249 MB intermediate it immediately reduces away.

**Validated end to end**, not piecewise: against `rules.hand.play` dealing the opponent six, cutting
and playing the policy the tail models, the signed bias is **at most 0.0006 at both seats and both
early and late boards**, inside the 0.0079 Monte-Carlo noise floor of the check itself. It is not
built -- the §5.8 loop that would drive it needs the `W`-side keep prior it produces -- but the
method is no longer a sketch.

**What is shared between boards is 32% of that, and the limit is the prior.** The marginalised
objects read no score, so one build serves every board -- except that under `W` the opponent
discards differently near the target, so the weights carry a board index in principle. Measured: the
chosen discard differs from the nil-nil choice on **8.3% of boards**, and that region is contiguous
and near the target. So the objects are reusable across roughly 92% of the lattice and the sweep
wants blocking rather than a rebuild per board.

### 5.5 The play: an exactly-solved window over a fixed continuation

The play is split at ply 4:

**Plies 1 to 4 are solved exactly**, by CFR over a public tree. An information set is the public lay
sequence together with the acting player's own hand; the go is a *mask* on the available actions
rather than a public branch. The solve produces an average strategy per information set, and §4.4's
`epsilon_pegging` is measured against it by best response.

**Plies 5 to 8 are a fixed continuation, not a solve.** Their value is
`tail(public state after four lays, both holdings)`, defined as what the hand yields when **both
seats play the tabular model to the end**. This is precomputed, and it supplies the leaf values that
the ply 1-4 tree is solved against.

Two properties of the continuation worth stating because they are easy to assume away:

* **It is an expectation over the belief priors, not a minimax.** Neither side is shown the other's
  cards. The value is computed for a *pair* of holdings, but the policy is only ever asked about the
  acting seat's own information set, so what comes out is what a real strategy scores rather than
  what a clairvoyant one could. A tail valued by revealing both hands would bound a different game,
  and a window solved against it would inherit the optimism silently.
* **It is score-free.** The tail stores point *pairs*; the board enters only when §5.6 converts a
  pair into a win probability. That separation is what allows the expensive stage to be shared
  across all 14,641 boards (§5.8), and preserving it is a constraint on §6's redesign rather than an
  accident of version_4's.

The window is four plies because the tree is affordable there and not at eight. That is a cost
boundary, not a modelling claim, and §10 records the frozen continuation as an approximation.

### 5.6 The leaf: from a point pair to a win probability

Given the award pair and the board, the successor board is

```
S' = (s_h + points_h, s_v + points_v, other(seat))
```

-- the **seat** flips because the deal alternates, and nothing else moves -- and
`W(S) = E[W(S')]` over the hand's outcomes, with `W(S') = 1` if the hero has crossed and `0` if the
villain has.

**Only the seat flips, and this is exactly the place to be careful.** `S` is written from the hero's
side (§4.2), so after a hand the same person is still the hero, at `s_h + points_h`. What alternates
is which *role* they hold. The coordinate swap belongs to a different relation entirely -- §4.3's
antisymmetry, `W(s_h, s_v, seat) + W(s_v, s_h, other(seat)) = 1`, which describes one position seen
from the two sides rather than one position followed by the next. Confusing a role change with a
perspective change is the error §4.3 records as the source of seven version_3 bugs, and the two
formulas sitting a page apart is how it happens.

**And a point pair is not sufficient to decide which.** If both players would cross, the winner is
whoever crossed *first*, which depends on the order the awards happened in: the play precedes the
shows, the pone shows before the dealer, and the crib is last (§3.3). Two hands with identical
`(points_h, points_v)` can therefore have different winners.

This is the single most expensive thing version_4 got wrong. Its leaf stored totals only; retrofitting
order cost a 980 MB side table, a four-ply reach horizon, a sentinel for "never", and it still falls
back beyond that horizon. **version_5's leaf carries award order natively**, and §6 owns the
representation. The cost of order is bounded: it only matters when both players could cross, so it is
a near-target concern -- but near the target is exactly where this model earns its keep.

Heels is the clearest instance rather than a special case: §5.3 places it at event 2, and version_4's
error was placing it at the boundary instead. Anything that reorders an award has the same failure
mode, so the leaf's job is to preserve §5.3's sequence and not merely its total.

**Built at M13, and the leaf splits in two.** What the play produces is stored **board-free** --
`(points_pone, points_dealer, ladder)` with no score anywhere -- so one evaluation serves all 14,641
boards, and a board turns it into a probability by reading the lattice. `model/boundary.py` is that
object and `model/closing.py` applies §5.3's remaining events to it.

**The shows factor out of the boundary exactly, and that is the whole size argument.** The play never
reads the starter and the shows read nothing else, so given the keeps the two are independent and
storing the shows per cell repeats one shared table 307 million times. Measured at **83.1 GB against
6.75**, for the same answer. The crib factors out for a different reason -- being last in §5.3's
order it cannot reorder the ladder, only shift the dealer's total -- so a caller convolves it in at
use time and one boundary serves every throw distribution as well as every board.

**The affine check is evidence only once both sides enumerate the same hand.** §16's acceptance is
that an affine `W` reproduces the EV solve, and while the leaf valued the play alone that test passed
*vacuously*: an affine `W` of a play-only outcome is proportional to a play-only EV, so both sides
omitted the same terms and agreed exactly. It pinned the plumbing and said nothing about the model.
It became a real check when the EV leaf was rebuilt over the same starter enumeration, the same
shows and the same crib (`board.points_for`), and the leaves then agree to **2e-16**.

**Two things the completed leaf turned up, both of which look like bugs and are not.**

*An undealable keep pair is a real cell.* A head enumerates the cross product of both seats' keeps,
and joining back what each laid, both seats keeping four aces wants eight. The continuation plays it
out, scores six aces as six-of-a-kind and returns totals that cross the target -- which broke the
affine check, which is how it was found. **7.0% of leaf cells at the mini size, 1.15% at the
standard one.** Both leaves now answer that the hand did not happen; the real fix is a keep prior
that puts no mass there, which §5.8's is.

*An exact tie breaks differently under the two encodings.* Regret matching is scale-invariant, so an
affine `W` should give identical strategies. It does not, and the cause is a discontinuity rather
than drift: the rule is "no positive regret, play uniform", and a genuinely **tied** action has
regret zero, which computed two ways lands on either side of it -- measured at `+4.3e-18` under the
EV encoding and `-2.6e-18` under `W` for the same action. Exact ties are common under integer point
differentials and essentially absent under `W`, so this reaches **3.83% of rows after one step**.
Both choices are optimal, so the root value is unaffected -- which is why M13 is accepted on the
value and not on the strategies. Pinned rather than fixed: a tolerance would trade a discontinuity
at zero for one at the tolerance, chosen per objective, which is §6.9's question and not this one's.

### 5.7 The board induction

`W` is defined by backward induction over the lattice, ordered by descending `s_h + s_v`:

```
solve S in descending order of (s_h + s_v)
  every successor S' of S has s'_h + s'_v > s_h + s_v          (§3.4: a hand awards >= 1)
  so W(S') is already known when S is solved, and is a constant
```

Acyclicity is what makes this finite and exact rather than a fixed-point iteration, and it rests on
a **rule** rather than a measurement -- every hand awards at least one point because the last card
always pays (§3.4). The antisymmetry in §4.3 halves the work: 29,282 states, 14,641 solves.

### 5.8 The loops, and what is parameterized

Two nested loops, and the split between them is set by what depends on the board:

```
global round:
    (optional) retrain the tabular model on self-play against the current keeps
    (optional) rebuild the tail from it
    for each board S, in descending s_h + s_v:
        board round:
            solve the discard against the current head
            solve plies 1-4 against the tail, at this board
        until the board's stopping rule fires (§5.9)
until the tabular model stops moving
```

**The retraining stage is a parameter, per iteration.** version_4 shipped it as a boolean defaulted
off (`episodes=None`) and then omitted it from the win-rate solver entirely; here it is an explicit
knob with different expected settings for the two models. It is likely to be worth running for the
EV model, where there is one model to converge, and likely impractical per board, where there are
14,641 of them and the tail is the expensive artifact in the system. **That expectation is not a
measurement** -- the project has never run a controlled comparison of retraining on against off -- so
it is a default rather than a conclusion.

The global/board split is only possible because the tail is score-free (§5.5). If a redesign makes
the continuation board-dependent, this structure collapses and the retraining stage has to be paid
per board.

### 5.9 Convergence

The target is §4.4's: `epsilon_h <= 1e-3` and `epsilon_v <= 1e-3`, in win probability per hand.

**The board loop is damped, and the schedule is a parameter rather than a constant.** Both stages
best-responding to each other simultaneously does not converge -- version_4 measured it flattening
and then rising -- so each round's best response is averaged into the running belief. version_4 used
`1 / (t + 2)`, which is the running mean and therefore classical fictitious play, and compared it
against nothing (§2.4). Since version_4's corner boards never met their tolerance at all, this
schedule is a plausible place the missing convergence is hiding, and §7 should measure it rather than
inherit it.

Report both the per-player gaps and the pooled `epsilon`: the pooled one is the duality gap and the
right thing to plot, the per-player ones are what the bar is stated against (§4.4).

**A stopping rule is not a convergence proof, and version_4 confused the two.** It stopped on the
movement of what a keep is worth, which is a proxy: it can go small because the iteration settled or
because the damping shrank the step. The stopping rule should be stated on `epsilon` itself wherever
that is affordable, and where a proxy is used the document should say so.

**Run for the EV model, and judged by §7.4 rather than by its own proxy** (`model/loop.py`). Ten
rounds at the mini size, each solving the head against the previous round's keep prior and sweeping
both seats' discards against it:

| round | epsilon | churn | keeps moved | crib gap | play gap | TOTAL gap |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.0580 | -- | -- | +1.877 | +0.666 | **+2.335** |
| 1 | 0.1080 | 34.5% | 0.1332 | +0.642 | +0.459 | +0.835 |
| 4 | 0.1036 | 8.4% | 0.0315 | +0.717 | +0.203 | +0.639 |
| 9 | 0.0977 | 5.7% | 0.0098 | +0.723 | +0.209 | **+0.666** |

**The fixed point is worth 3.5x on what the model misprices**, and the play term -- the one §5.4 says
the coupling exists for -- closes from +0.666 to +0.209. Round zero is the cold start with a uniform
keep prior and no opponent model, which is the configuration §10.1 records as worse than the
marginal it replaced; the loop is what leaves it.

**Damping is load-bearing, which is the comparison version_4 never ran.** Undamped, each round a pure
best response, the policy keeps turning over **34-48% of its hand classes every round** and never
settles; damped at `1 / (t + 2)` that falls to 5-7%.

**But even damped the churn plateaus rather than reaching zero, and the reason matters.** The classes
that keep flipping have a median top-two margin of **0.003 to 0.08** against **0.66 to 1.26** for the
ones that hold still, with 75-100% of them inside 0.05. What is still moving is *near-indifference* --
two splits worth the same to within noise, tipped by the last creep in the belief. That is harmless
for the value and fatal for a stopping rule stated on movement, which is precisely why the rule
belongs on `epsilon`.

### 5.10 Whether the trained policy is the served policy

Left open in the skeleton, and the lean was yes. The evidence from version_4 supports it, with one
complication.

**For:** at the corner, the board-aware rung beat a strong non-equilibrium opponent by +0.098 win
rate over 240,000 games, splitting +0.056 opening and +0.040 discard. An equilibrium-trained policy
did well against play that was not equilibrium, which is the usual worry about serving one directly.

**Built at M12.** `window.locate` finds a served decision's node by **replaying the play's public
record through the edges `build` already made**, rather than computing a key from the view. A node's
key carries `said_go` and `fresh`, which are facts about what the rules did rather than about what
was laid, so computing one would mean restating the go rule beside `build`'s copy of it -- and §6.1
records version_4 falling over on exactly this, its served head keying on the lay record *sorted*
rather than in play order and losing 7.3% of in-window decisions with nothing about the games looking
wrong. That required one addition to the state: `PlayerState.public`, the `(seat, rank, count laid
onto)` of every lay. All three parts are public -- both seats watched every card go down -- and all
three are needed: who laid it, because the head keys on what *each* seat has laid and `laid`/`gone`
cannot say; and the count laid onto, because that is what separates a series that continued from one
a go reset, with no rule restated to tell them apart.

**The complication is not training versus serving, it is the seam.** version_4's served head answered
92-98% of in-window decisions and fell back to the tabular model for the rest, so "trained equals
served" was only ever true where the window reached. Any design that keeps a solved window over a
tabular tail has the same discontinuity, and §5.2's fallback rule is where it gets specified. The
question to answer is therefore not "which policy do we serve" but "what does the served policy do at
the boundary of what was solved", and it has the same shape as the EV fallback one level up.

## 6. Software design concepts

The shared contracts, and the design principles that hold across the solvers. §5 says what is
computed; this says what it is computed *over*, and it is where §1's goal 3 -- one implementation of
each thing -- is either kept or lost.

**Performance lives here rather than in its own section**, because redesigning large components is
where this version's gains are supposed to come from. An optimization pass applied afterwards is a
different and much weaker thing, and version_4 already demonstrates the ceiling on it.

### 6.1 Three states, and the invariant they enforce

version_4 changed which fields reached which solver repeatedly as the model grew, and ended with no
statable contract. The proposal is three levels, each derivable from the one above:

| | holds | who may read it |
| --- | --- | --- |
| **observer state** | everything: both hands, the crib, the starter | the driver, the oracle, logging |
| **solver state** | what the solver needs to define the game it is solving | a solver, during training |
| **player state** | the subset one seat can legally see: their own cards, the public sequence, the public counts | a policy, when acting |

What matters is that the derivation runs one way: a player state is *projected* from a solver state,
never assembled beside it.

**One state type per level, shared by every bot.** An earlier draft made the lower two per-solver and
subclassable, on the theory that a random policy's player state is stateless because it needs
nothing. That is true and it is not worth the cost. Several state types mean several projections, and
a projection that exists twice can disagree with itself -- which is the failure this section is
written around. Carrying a field a particular bot ignores costs nothing measurable, so narrowing by
subclass is held back until a measurement asks for it.

**The observer level is `rules.hand.Hand`, not a type of its own.** It already holds exactly what the
table above asks for -- both keeps, the crib, the starter -- and `log.HandRecord` sits beside it. A
third full-information record of one hand would be three implementations of one thing, against §1's
goal 3, and the redundancy would not even be informational: a solver state carries both seats'
discards, so there is no card an observer state could hold that one cannot already derive. The level
stays as a statement about who may see what; the type it names is the one that already existed.

**The invariant this exists to enforce: a serving policy never reads the opponent's cards.** The
public card *count* is legal; the cards themselves are not, at any ply, for any solver. version_4
held this as a convention that a reviewer had to notice, which is the wrong mechanism, because a
violation does not fail -- it produces a stronger bot and a meaningless measurement. Stated as an
invariant on a type, it becomes hard to violate rather than merely discouraged.

**Every served model reports its coverage**, as part of the same contract: decisions answered,
decisions outside the model's scope by design, and decisions it could not key. version_4's opening
head was keyed on the lay record sorted rather than in play order and silently failed to key 7.3% of
in-window decisions, with nothing about the games looking wrong; the counters that exposed it cost
nothing. A model that cannot say what fraction of decisions it actually answered cannot be measured,
because a ladder result is then a blend of it and its fallback (§5.2).

**`Policy` and `Serving` merge into one `bot` class with `train` and `serve`.** version_4 split them
because it was running a bake-off: several model families needed to share the same serving
strategies, so rating an action and choosing among the ratings were separate concerns. version_5
trains one model family, and that split now costs more than it buys -- a bot is the thing that gets
trained, served, put on the ladder and measured for coverage, and version_4 needed a factory
function per rung to assemble one from its parts.

Merging the types must not drop what the split was carrying. **Choice temperature stays a
parameter**: greedy is what gets measured, but a coverage run needs a positive temperature, because
a policy served at zero visits only the states it already prefers and therefore cannot report what
it would do anywhere else. That is a knob on `serve`, not a separate type.

The bot is also where §5.2's fallback seam lives, since a rung that is board-aware where the sweep
reached and EV-optimal elsewhere is **one bot** rather than two composed at the call site -- and it
is what owns the coverage counters above, because it is the only object that knows which of its
parts answered.

### 6.2 The lattice, as two arrays

The lattice needs almost no machinery. Two arrays over `(s_h, s_v)` are enough:

* **`W`** -- the win probabilities the sweep writes and reads;
* **the visiting order** -- the board indices, sorted by `s_h + s_v` descending, which is the whole
  of §5.7's induction expressed as a sort.

version_4 spread this across a module of its own, and almost all of that module was the ordering
logic. Expressed as a sorted index array it is a few lines, and §8's sweep becomes a loop over it.

**Storing one seat's plane rather than two is possible, and it is a trade rather than a win.**
§4.3's antisymmetry gives `W(s_h, s_v, DEALER) = 1 - W(s_v, s_h, PONE)`, so the dealer plane is a
transpose and a complement of the pone plane. Storing one halves the array and makes antisymmetry
structural rather than checkable -- and that second half is the cost, because version_4 used the
independently-computed agreement between the two planes as a free correctness check and measured it
at 2e-14. Removing a bug detector to save 117 kB is a bad trade; do it only if the array size ever
matters, which at `121 x 121 x 2` floats it does not.

**No separate endgame solver.** version_4 carried one because its lattice sweep and its exact solve
were different machines. Here the objective is a parameter (§5.1) and the induction runs over every
board, so the endgame is not a special region -- it is where the recursion bottoms out. What is
needed instead is a **terminal test per state**, so the solve can exit early rather than building a
tree for a board that is already decided.

### 6.3 Card classes: one canonicalization, several quotients

**Suit canonicalization follows Waugh's hand isomorphism algorithm**
(`https://www.cs.cmu.edu/~kwaugh/publications/isomorphism13.pdf`), not the hand-built scheme carried
forward from version_2. It gives an index and an unindex that are exact inverses, over an index range
equal to the number of equivalence classes exactly, in linear time, and it handles multi-round deals
-- which is what six dealt cards followed by a starter is.

Two reasons to replace rather than tidy:

* **The round trip stops being a test obligation and becomes a property of the construction.**
  version_2's scheme fails in the way this project keeps getting burned by: an un-applied permutation
  returns a legal discard, the right pair of the wrong hand, and nothing downstream notices.
* **It replaces a hand-built scheme that is already doing this job.** version_4's discard node table
  holds 962,988 entries, exactly the number of suit-isomorphic six-card hands -- so the
  canonicalization is not missing, it is home-grown and checked only by tests written after the fact.

**Measured at M2, and the margin is larger than correctness alone would justify.** Twenty thousand
six-card holdings, best of five:

| | per holding | against version_4 |
| --- | --- | --- |
| version_4's `canonical_view` | 8.885 us | -- |
| this, called from Python | 0.437 us | 20x |
| this, called from inside a kernel | 0.085 us | **105x** |

**The reason matters more than the number.** version_4 canonicalizes by building a code and
**binary-searching a sorted array of all 962,988 of them** -- so the table is not an optimization,
it is the algorithm, and it costs 7.70 MB. Waugh's index is arithmetic: shape, then two nested
rankings, with no search and nothing to look up. Its whole apparatus is the shape layout and a
binomial table, **110 kB, seventy times smaller**.

Note what that does and does not buy. Canonicalization is not the solver's inner loop -- the CFR walk
is -- so this is not 105x on anything §8 is waiting for. What it *is* is one fewer multi-megabyte
table resident per worker, and §6.8 records that worker count is bounded by memory rather than by
speed.

**One canonicalization, and a ladder of quotients under it.** Exactly two rules read a suit (§3.3),
so the full isomorphism distinguishes far more than most consumers can use, and each coarser class
below is **exact for the rules it covers** rather than an approximation of the one above. The choice
is therefore not a trade of size against accuracy: it is picking the coarsest sufficient statistic
for what a given consumer actually reads.

| consumer | suit rules it reads | class | count |
| --- | --- | --- | --- |
| the play (§3.2) | none | rank multiset | 1,820 |
| the show, flush only | flush | `(ranks, is_flush)` | 2,535 |
| the show (§3.3) | flush, nobs | `(ranks, is_flush, jack suits)` | 3,485 |
| naming physical cards | all of them | full isomorphism | 16,432 |

**The keep ladder terminates at 3,485.** Since flush and nobs are the only rules that read a suit and
both are exact there, the remaining 12,947 classes of the full isomorphism separate holdings that no
rule distinguishes. So nothing about a *keep* needs the full class -- it is needed where physical
cards have to be named again, which is the deal's problem (§6.3's opening) rather than the keep's.

**version_4's error was taking the play's quotient and using it for the show.** Its keep class is the
1,820 rank multisets, which is exactly right for pegging and blind to both suit rules, so the flush
was patched back alongside it and nobs was not. The patch is the tell: a class that needs a patch is
the wrong class for that consumer, and the missing patch is where the +0.064 sits (§2.4).

**Both intermediate classes have a dense, table-free index**, and deriving them is worth writing
down. In each case the secondary attribute is *constrained by the rank multiset*, and the
construction is to find the stratification where that constraint becomes constant.

**`(ranks, is_flush)`, in two lines.** A flush forces four *distinct* ranks, so the flush half is
ranked among the `C(13, 4) = 715` **sets** while the rest is ranked among all 1,820 multisets:

```
index = multiset_index(ranks)              when not a flush   -> [0, 1820)
      = 1820 + colex_index(ranks)          when a flush       -> [1820, 2535)
```

**`(ranks, is_flush, jack suits)` stratifies by `(flush, jacks)`.** With `j` jacks the other
`m = kept - j` cards spread over the twelve non-jack ranks, so there are `C(11 + m, m)` multisets to
rank -- and if the holding is a flush those ranks must be distinct, which drops it to `C(12, m)`.

A flush also *fixes every suit*, so a held jack's count is `kept` and the tuple is determined. Where
it is not a flush the tuple width depends on `d`, the distinct non-jack ranks: a jack's suit-count is
one plus however many of the others join its suit, and two cards of a rank cannot share one. So only
the non-flush strata split.

| flush | jacks | multisets | split by `d`, as multisets x tuples | block |
| --- | --- | --- | --- | --- |
| yes | 0 | `C(12,4)` = 495 | x 1 | 495 |
| yes | 1 | `C(12,3)` = 220 | x 1 | 220 |
| no | 0 | `C(15,4)` = 1,365 | every `d` x 1 | 1,365 |
| no | 1 | `C(14,3)` = 364 | 12x2 + 132x3 + 220x3 | 1,080 |
| no | 2 | `C(13,2)` = 78 | 12x3 + 66x4 | 300 |
| no | 3 | `C(12,1)` = 12 | 12x2 | 24 |
| no | 4 | `C(11,0)` = 1 | 1x1 | 1 |

Two or more jacks cannot make a flush -- there is one jack per suit -- so those rows do not exist.

Within a stratum the index is `multiset_rank * tuples + tuple_rank`; across them it is a running
offset. Every block is a product of binomials, so the offsets come from the game's parameters rather
than from measuring the deck, and the strata sum to exactly 3,485.

**Built at M11, and two details of the sketch above needed settling.** First, `tuples` varies with
`d` *inside* a `(flush, jacks)` stratum, so the stratification runs to `(flush, jacks, d)` and the
multiset is ranked as "which `d` ranks" times "how the cards divide among them" -- a colex over
`C(R, d)` and a colex over `C(m - 1, d - 1)`. Both are still arithmetic. Second, the valid tuples per
stratum are **enumerated rather than counted by formula**: three constraints interact there -- a cap
from the distinct ranks, a budget from the cards held, and the exclusion that keeps a flush out of
the non-flush strata -- and a closed form for their intersection is a thing to get wrong once and
then trust. The enumeration is over at most four jacks and costs nothing.

**Verified exhaustively, both halves.** The index is a bijection onto `[0, 3,485)` -- every class
reached -- and the class is **sufficient for the show**: all 270,725 four-card holdings agree with
their class on the exact show total against every starter. Weighted by class occupancy the table
reproduces the oracle's exhaustive mean to the last digit, **4.769152**, which the oracle takes 16.6 s
to compute and the table 30 ms to build.

**What it was worth.** The discard's hand term was `kept x unseen` scorings a decision -- 83.1 ms at
the standard size, 95% of the whole decision, which is 22.2 hours to price one board's 962,988 hand
classes. Through the table it is a lookup: **0.146 ms a decision, 568x**, and 2.3 minutes a board.
Compiling the show (`jit/show.py`, 9.5x over the Python one) is part of that but the smaller part --
the table is what removed the work rather than speeding it up.

The nobs statistic is "for each jack held, how many of my own cards share its suit", which is what
fixes the chance the starter matches it. It is sufficient for the *marginal* treatment and would need
re-deriving if the model conditions on more.

**M13 asked whether the head's own axis should become this class, and the answer is not yet.** The
head keys its private state on the rank multiset, which is exact for the play and blind to the show's
suit half -- so a board-aware leaf on that axis cannot price a flush, and near the target four points
of flush decide who crossed first. What the class would buy was checked rather than assumed, by
handing `closing.Closing` the exact conditional the class determines. Against a caller holding cards,
over 250 keep pairs at `(110, 110)`:

| suit half | mean | p99 | worst |
| --- | --- | --- | --- |
| off | -0.00003 | 0.2397 | 0.3636 |
| a uniform-suit table | +0.00063 | 0.2379 | 0.3580 |
| §6.3's show class | -0.00031 | **0.0081** | **0.0114** |

**The class removes it, 30x on the tail.** Two things in that table are worth carrying. A table that
assumes suits are independent of the keep is **near-worthless where it matters** -- it moves the mean
and leaves p99 at 0.238 against 0.240 -- because a keep is *chosen*, and it is wrong exactly when the
hand is a flush. And the **means are 400x smaller than p99**, so an aggregate measurement of this
term reports nothing; §7.7's warning about a number that bounds nothing, in a new costume.

**What it costs is the reason it waits.** The axis multiplies each seat's holdings, and a node
carries a `rows x cols` matrix, so the cells go as the square. Computed per node rather than by
scaling a ratio -- the classes per rank multiset run 1 to 4 and correlate with which multisets are
common, so a flat 1.915x understates it:

| | rank axis | show class | ratio |
| --- | --- | --- | --- |
| leaf cells | 306,954,193 | 1,392,807,401 | **4.54x** |
| stored | 1.54 GB | 6.19 GB | 4.01x |
| total | 1.78 GB | 7.06 GB | **3.96x** |
| workers in 36 GB | 20 | 5 | |

§6.8 converts memory to workers one for one, so it is 3.96x memory *and* a 4x cut in parallelism.
Deferred on that, with the note that this term's aggregate cost is ~0.001 while §10.1's larger
entries are unmeasured -- the ordering argument, not a claim that the tail does not matter.

**The throw needs no such ladder, and the crib's problem is not a class problem.** A throw is two
cards, and version_4's 169 throw classes are already the complete two-card isomorphism -- so there is
nothing coarser being patched and no gap of the keep's kind. The difficulty is that a crib is formed
from **both** players' throws, and its flush rule needs all four of those cards *and* the starter in
one suit (§3.3). That is a joint property of two throws, which no per-throw class can carry however
fine it is made. So the crib flush sits with §10.1's marginalization over the opponent's throw rather
than here: refining a class cannot fix it, and only conditioning on the pair would.

**Class size controls bias, not convergence, and the two should not be argued together.** version_4's
shows read 4.11 high from the flush and about +0.064 from nobs; those are conditioning errors and a
finer class removes them. Its corner boards failed to converge for an unrelated reason -- the outer
loop hitting its round cap (§5.9). Refining the class should be expected to fix the first and do
nothing for the second.

### 6.4 The leaf, and how much of the award order it carries

§5.6 requires the leaf to determine *who crossed first*, not merely the totals. This section owns how
much of §5.3's award sequence has to survive into the representation.

The requirement is narrow, which is what makes it affordable. Order matters only when **both**
players could cross in the same hand; otherwise the totals decide the successor and the sequence is
irrelevant. So the leaf can be a totals pair plus, conditionally, enough of the ordered prefix sums
to resolve a double crossing.

version_4 arrived at this shape by retrofit, and the retrofit is visible in the artifacts: it holds
**three separate arrays over one index** -- a `float32` differential, a `uint8` total, and a `uint16`
ordering, 3.4 GB between them -- added in three passes, with the pair recovered arithmetically from
the first two and the order bolted alongside. It also got the bound wrong, storing ordering for a
fixed four-ply reach with a sentinel for "never", and still falls back beyond that horizon. Two things to
settle here that version_4 settled by accident. **How far the ordering has to reach** -- which is a
function of how many points can be scored after the earliest possible crossing, and is a structural
question rather than a sampled one (§4.8). And **where the ordering is stored** -- beside the totals,
or as a richer leaf type -- which §11 has an interest in, since it is per-leaf and the leaves are the
large object.

### 6.5 One implementation of each rule

version_4 has the rules twice: as straightforward Python, and again inside compiled kernels. That was
not a mistake at the time -- the simple one came first and the fast one was written against it -- but
it leaves two things that can disagree, and the tests were written against whichever the author had
in mind.

version_5 keeps **one**: the compiled implementation, with version_4's rule tests ported onto it.
The obvious-description role that version_4's plain Python played is taken by the oracle (§7), which
is a better fit for it, because the oracle exists to be read and disbelieved rather than to be fast.

What gets deleted, and the audit runs from an import graph rather than from memory:

* **`score_histogram` is replaced, not removed as dead.** It has nine importers outside its own
  package in version_4 and the winning model is among them. The replacement is §5's score parameters
  -- a sampled histogram keyed by keep exists because the kernel could not see the board, and once it
  can, most of what the histogram precomputes is derivable. Each of the four things it currently
  carries needs a destination: the per-keep show distributions, the crib distribution, the phase
  tables, and the flush-conditioned shows.
* **the lattice module** collapses into §6.2's two arrays. The *ordering* it encodes is load-bearing
  (§5.7) even though the module is not.
* **`mini_pegging`** disappears into the game parameters (§7).

**A shared *precondition* is a rule too, and M13 found one stated in four places and honoured in
three.** `jit/sorting.py` says sorted order is a precondition several unrelated things share, and
`jit/play.playable_ranks` walks a hand assuming it -- so the action set comes out in hand order, and
a policy's stored values are indexed by action *position*. `model/tabular` sorts in its trainer, in
`act` and in `preferred`. `jit.play.opening` and `Tail.resume` build the same arrays those kernels
take, and did not.

The failure is the one §6.1 already names in another costume: an unsorted hand reads the **right**
table slot against the **wrong** cards and lays a different one. Not a crash -- a different policy,
on **7% of opening decisions**, with the slot found. It stayed invisible because every internal
caller reaches the kernels through `tail.cards_for`, which hands out cards in rank order; it appeared
the moment a caller with *real* cards did, which is the discard phase and any rules rollout. Both
constructors now sort, and the regression test permutes a holding and asserts the cell is unchanged.

The lesson for the audit above: an import graph finds a rule written twice, and does not find a rule
written once and depended on silently. Preconditions want the same treatment as rules -- stated where
the arrays are *built*, not only where they are read.

### 6.6 Kernels and shared subroutines

The kernel is the unit of optimization, and the goal is fewer of them doing more.

version_4 started this and stopped a third of the way. Its `jit/` package holds four genuinely shared
primitives -- `sorting` (insertion sort on a small hand), `ranking` (binomials and colexicographic
rank), `dealing` (shuffle, take, draw a throw from a CDF) and `isotonic` -- and seven modules import
them. **But the three largest compiled modules import none of it**: `pegging/kernel.py`,
`pegging/tail_table.py` and `pegging/head_kernel.py` share nothing with `jit/` or with each other.
That is where the remaining duplication lives, and an audit of version_4 turns up five candidates.

**1. Two open-addressed hash maps.** `kernel.probe` with `kernel._hash` (splitmix64 finalizer, `-1`
as the empty sentinel, returns `-1` when absent) against `tail_table._find` with `_store` (a single
multiply-xor mix, generation stamps for the empty test, returns `~slot` when absent). The same
algorithm -- linear probing on a power-of-two capacity, bounded by the capacity so a full table
reports rather than spins -- written twice with different conventions for every detail. The
generation-stamp variant is a real feature and not an accident, since it clears a table in O(1)
between boards, so the shared version is one map with that as an option rather than two maps.

**2. Two `int64` key packers.** `kernel.pack` and `tail_table._encode` both shift four-bit rank
nibbles into a hand-maintained bit layout, one using named shift constants and the other using
literals. A packed key is a schema, and two hand-maintained schemas for the same information set is
the kind of thing that stays correct only while one person holds both in their head.

**3. Two representations of a holding, with the same operations on each.** `kernel._distinct` and
`_remove` work on an array of ranks; `tail_table._nib`, `_held` and `_drop` work on a nibble-packed
integer. Distinct ranks, remove one card, count what is left -- the same three operations, twice,
because the two modules chose different representations without the choice being made anywhere.

**4. Two inductions that advance a board by an award and detect a crossing**, and this one is not
merely repetition. `lattice/sweep._induct` takes a *joint* draw over `(gain_hero, gain_villain)` and
therefore cannot tell who crossed first, which is why it carries `ambiguous` mass and a `credit`
parameter to split it. `win_values._award_one`, `_award_play`, `_award_joint` and `_walk` advance the
same board *phase by phase* in §5.3's order and therefore resolve crossings exactly, with no fudge
needed. **The duplication is a symptom of the order-blind leaf**, so consolidating these is the same
piece of work as §5.6 and §6.4: with an order-aware leaf there is one operation -- advance a board
along an ordered award sequence, splitting off crossings -- and the `credit` parameter disappears
rather than being shared.

**5. Sampling is shared, wrapping it is not.** `pegging/train.py` and `score_histogram/generate.py`
both import `shuffle`, `take` and `draw_throw`, which is the pattern working. They then wrap them in
their own `_deal_one` and `play_one`, and `train._draw` re-implements the CDF sampling that
`draw_throw` already does. The primitive was consolidated and the composition around it was not.

****Where the five landed** (M5). One, two and three are `jit/table.py`, `jit/packing.py` and
`jit/holding.py`. Two and three consolidate into largely one piece of work rather than two: a holding
packed as a nibble-per-rank multiset *is* an `int64` key, so a holding no longer has to be packed
into a key and there is one schema instead of two. Four is deferred to M7 on this section's own
reasoning -- it is a symptom of the order-blind leaf, and consolidating it is the same work as §5.6.
Five arrived already done, since version_5 has one sampler and one wrapper around it by construction.

A sixth turned up in version_5's own code when the audit was re-run: `rules/hand.py` tracked the live
board in Python -- applying his heels, adding each award, testing the target -- to know when to stop
asking for cards, while `jit/hand.resolve` did the same three things authoritatively. `reached`,
`over` and `apply_heels` are now shared. The lesson worth keeping is that this duplication was
*created* rather than inherited, by a wrapper that needed a rule the kernel already owned.

**The decision DAG is linearized once, and the traversal is two flat loops over that order.**
version_4 does this and it is worth carrying deliberately rather than rediscovering: `order_of`
produces a topological order parents-first and asserts acyclicity, and the pass then runs forward
over it for strategies and reach and backward for values and regrets, with no recursion and no
refcounted container in the inner loop.

**It is a correctness fix before it is a performance one**, which is the reason it belongs in the
design rather than in an optimization pass. The tree is a DAG, so a recursive descent visits a node
reached by two parents twice -- and under regret matching it updates that node's regret between the
visits, so the second visit reads a strategy the same iteration already moved. A node's value does
not depend on how it was reached and the counterfactual weights simply add, so the correct pass
computes each strategy once, accumulates reach over parents, and updates every regret at the end.
With a fixed strategy the recursive and linearized passes agree exactly; under learning they differ,
and the linearized one is right.

Two habits follow, and one connection:

* **Small operations are inlinable jit functions rather than methods**, which is what `jit/` already
  does well for the four primitives it holds.
* **Array structures replace object keys wherever a kernel touches them.** version_4 packs `int64`
  keys inside kernels and keeps object keys outside; that boundary should be drawn once,
  deliberately, rather than per module.
* `jit/ranking.colex_rank` is the indexing primitive, and **§6.3's isomorphism is the same code
  grown up**. Adopting Waugh's algorithm is not a separate piece of work from consolidating the
  ranking kernel; it is that work, done properly.

The parameterization of §7's mini game runs through every kernel signature, so it is a §6 decision to
make before code exists and not a §7 decision to retrofit.

### 6.7 Artifacts, and the caching pattern

version_5 regenerates its own constants rather than copying version_4's (§1.1), which puts the
generators in scope and makes the caching pattern a first-class concern: a constant is generated
once, stored, and reused, with the generator kept alongside.

**Every artifact carries what is needed to resume from it, not merely to read it.** version_4 lost
time twice to artifacts that did not:

* a strategy keyed on node *index* is silently wrong against a renumbered tree -- it answers every
  lookup with another position's move -- which needed a tree digest stored beside it and checked on
  load;
* a shelf of solved policies stored without their values could not be resumed from at all, because
  the boards below would read their successors out of a stale surface with nothing noticing.

So the convention is that an artifact records the policy or generator that produced it, the digest of
anything it is keyed against, and whatever a later run needs to continue rather than restart.
version_4's transition kernel already stored its generating policy, sample count and seed; that is
the pattern, generalised.

**The head's leaf pass is stored this way, and the interesting part is what it is keyed against.**
`artifact.RESOURCES` points at `resources/`, and `Head(..., cache=<dir>)` reads a valued leaf set
from there or builds and stores one. The key is **the objective's own digest**, which
`board.leaf_for` sets from the size, the window's depth, the board, the tail's training spec and
the lattice -- because a board-aware leaf reads `W` out of the lattice, so a lattice that has moved
is a different set of values -- together with the head's float width, since a `float32` store handed
to a `float64` head is a silent precision loss rather than a miss.

**An objective that cannot name itself is computed and never stored.** `leaf_for` sets the digest
only when given the tail's spec, and `points_for` and a test's own leaf have none; a head handed one
of those ignores its cache entirely. That is §6.7's first failure -- an artifact keyed on something
that does not identify it -- refused at the point where it would be created rather than detected on
load.

What this buys is per board: only `keeps` moves between §5.8's rounds, so every round after the
first values an identical leaf set -- 0.71 h of them at the standard size (§6.8). It is a large and
short-lived artifact, about 1.23 GB there against 0.57 MB at the mini size, so it is worth keeping
for the rounds of one board and not for the sweep.

**Determinism belongs here too.** A board should re-solve bit-identically, or a resumed sweep is a
mixture of runs and a bug found in it cannot be reproduced. That is a mild concern at three boards
and a serious one at 14,641.

**A digest keys what an artifact was built *against*, not the code that built it, and that gap is
live.** The boundary shards key on `(size, plies, spec)` and a cached leaf pass on the size, the
window's depth, the board, that spec and the lattice. None of them names the continuation's
implementation -- so when §7.4's ordering fix changed every stored cell, 8.3 GB of shards and leaves
would have loaded silently and answered with the old game. They were deleted by hand, and nothing
would have refused them. This is §6.7's own failure one level below where §6.7 discusses it: the
digest is exact about the inputs and blind to the generator, and the generator is the thing that
changed. A version stamp on the generator, bumped when its answers move, is the cheap fix; the
expensive alternative is remembering.

**The same gap runs the other way, and that one has a cost already paid twice.** Adding
`window.identity` to `board_digest` was correct -- a round carries the play indexed by node
position, so a renumbered tree must refuse rather than serve another node's move. But a digest
recipe is shared by every artifact it keys, so changing it **invalidates every checkpoint written
before the change, at every board, silently and retroactively**. It cost 199 minutes at
`(120, 120)`, where three finished rounds were replayed; then, a day later, it cost 3.5 hours at
`(0, 0)`, where four finished rounds were re-solved -- the second time on a run that had been
launched believing they would resume.

Nothing was wrong on either occasion. The checkpoints refused, which is what they are for, and the
values they refused were probably still good. That is the awkward part: the refusal is
indistinguishable from the one that matters, so the only safe response is to redo the work, and the
only way to avoid the bill is to not change the recipe -- or to know, when changing it, exactly what
it strands.

Two cheap habits follow, and they are the inverse of the version stamp above:

  * **Changing a digest is a migration, not an edit.** Before a recipe changes, list the artifacts
    keyed by it; after, they are stale by construction. `Checkpoint.sweep_unusable` already reports
    what a directory has lost, and running it deliberately is better than discovering it when a
    resumed run prints round zero.
  * **A stale key is not evidence of a stale value**, and the two need separating at the point of
    refusal. What decides whether the old values can be re-keyed is whether the *generator* moved,
    which is the thing the digest does not record -- so the answer has to come from outside it, and
    in a tree without version control that means it cannot be answered at all. The `(0, 0)` rounds
    were re-solved for exactly this reason: `window.py` had been edited between the writing of round
    two and round three, almost certainly additively, and "almost certainly" is not a warrant for
    seeding a surface.

### 6.8 Performance, and which resource binds

**Measure which resource binds before optimizing a different one.** In version_4 it was memory and
not speed: one sweep worker peaked at 10.5 GB, so a 36 GB machine ran three workers rather than ten,
and two sweeps were killed with no traceback before anyone measured it. Cutting per-worker footprint
converted one-for-one into workers; making the kernel faster would not have.

Whether the same resource binds version_5 is open -- a leaner state representation could move the
bind to compute -- and that is exactly why it gets measured rather than assumed. §1.2 holds the
baselines.

**The measurement discipline, from four traps version_4 fell into.** The 10.5 GB figure was wrong
three times before it was right, each version an undersampled peak: counting only memory-mapped
arrays as private, using a rusage call that does not see dense blocks, and sampling every five
seconds a peak that lasts two. Prefer measuring `nbytes` of what is actually allocated; where
sampling is unavoidable, sample often enough to catch the peak.

The other three traps are worth naming because they are not about memory. A metric measured *after*
the update it is meant to describe reads zero by construction. A maximum over a table reports its
noisiest cell rather than its distribution -- version_4's outer loop read as oscillating on a max
while the mass-weighted figure was falling monotonically underneath it. And an optimization whose
saving is not measured before and after is a guess: version_4's chance-block hoist measured no saving
at all and its comment claims one.

**What version_4's worker actually held, measured.** The 10.5 GB above is a peak without a
breakdown, and §1.2 asks for baselines rather than recollections. Rebuilding the depth-4 head tree
and summing `nbytes` gives one, at the `float32` the sweep actually runs:

| object | GB | share |
| --- | --- | --- |
| `leaf_pairs` -- the tail's point pair, per leaf cell | 2.456 | 31.5% |
| `flat.value` | 2.066 | 26.5% |
| `nodes[].chance` -- the tree's own copy | 2.066 | 26.5% |
| `flat.chance` | 0.838 | 10.8% |
| `regret`, `total`, `sigma`, `score` together | 0.273 | 3.5% |
| everything else | 0.09 | 1.2% |
| **total** | **7.79** | |

**Four objects are 95% of it and the regret family is 3.5%**, which is worth saying because the
regret arrays are the ones a reader expects to dominate. They are per *information set*, sized by
`acting seat's holdings x actions`; `value` and `chance` are joint, sized by `my holdings x their
holdings`. The ratio is actions over holdings, near 1%. **Size the arrays before optimizing one.**

**Five findings, each measured.** They are recorded as findings rather than as a plan, because
version_5 does not inherit this code -- what transfers is the shape of the mistake.

1. **Dead data, 1.23 GB.** `build` and `rechance` gather a chance block for *every* node, but
   `Flat.__init__` and `refresh_chance` both skip leaves, and no other caller in the sweep path
   reads one. A third of the largest array was gathered every round and never read.
2. **A staging copy, 0.84 GB.** What remains of `nodes[].chance` exists only to be copied into
   `flat.chance` each round. Writing the gather straight into the flat array removes it, and with
   (1) the tree's copy disappears entirely.
3. **A gather is not data, ~150x.** A node's chance block is `weights[rows, cols]` -- a selection of
   rows and columns from **one** 13.25 MB keep joint, where `rows` and `cols` depend only on what
   each seat has laid. At depth 3, 196 MB of blocks carry no information not already in 13.25 MB of
   base plus 7,735 indices. Reading through the indices instead measured **0.93-0.98x** on the large
   nodes -- free, because the base row being gathered is 7.3 kB and stays in L1.
4. **Liveness, on the decision half only.** `value` splits cleanly: the 4,060 nodes at 0-3 cards
   laid are all decisions (209.6M cells) and the 38,485 at four cards are all boundary (307.0M).
   Of the decision cells only **14.08M need be live at once** -- the root plus its thirteen
   children, which is the widest node plus everything it consumes, and is the same figure at depth 3
   and depth 4. The boundary half does **not** compress: `revalue_ordered` writes it once a round
   and the sweep reads it ~100 times, so deriving each leaf on demand measured **2.4x slower**
   despite being 1.03x faster on a single pass. **Amortisation decides materialise-versus-derive,
   and one pass is the wrong unit to measure it in.**
5. **A predicate, not a magnitude.** `leaf_pairs` holds two `float32` arrays over 307M leaf cells.
   Every consumer reads them as `rint(a)`, `rint(b)`, or `abs(a - rint(a)) > 1e-6` -- the rounded
   value, or *whether* the cell is fractional, which is how a tie in the frozen tail is detected.
   The fractional **magnitude** is never read. Two `uint8` arrays plus one bit a cell carries the
   same information in ~0.65 GB. Note this is the trade `pairs`' own docstring declines on
   principle; at 1.8 GB a worker it deserves deciding rather than inheriting.

Together these are about **3.4x** on the measured 7.79 GB, which by the arithmetic above is the
difference between three workers and ten.

**Whether a pool starts at all is a claim worth testing, and M13 found four copies of it wrong.**
A spawned child re-imports the module that started it, so a `build` at import scope would spawn a
pool from every child -- and the guard against that tested `'__mp_main__' in sys.modules`. But
`import multiprocessing` puts that key into **every** process, parent included, so the test was true
everywhere and every `workers=N` call in the codebase ran in one process. Measured on the boundary
sweep: two workers took 65.1 s for work one worker did in 33.8 s, exactly serial, while a pool driven
directly did the same four shards in 18.3 s.

What is actually true, checked rather than reasoned about: inside a worker after bootstrap
`parent_process()` is set; during a child's re-import it is still `None`, but CPython's own
`spawn._check_not_importing_main` raises there with a message that names the fix. So the hole the
guard was aimed at is already closed, and closed better -- an error beats a silent serial run. The
test a library still needs is `parent_process()`, and it lives once in `store/parallel.py`. The
regression pins the thing that hid it: `'__mp_main__' in sys.modules` is asserted **true** while
`nested()` is asserted **false**.

This is §6.5's argument applied to an operational concern: four copies of a two-line rule, all wrong
the same way, and the wrong answer was *slow* rather than *incorrect*, so nothing reported it.

**Parallelism is a resource claim too, and M11 measured it twice with opposite answers.** Both of the
discard's tables are embarrassingly parallel and look alike; only one is worth a process pool.

| table | serial | 14 workers | |
| --- | --- | --- | --- |
| the crib basis, 169 rows of 58,800 crib scorings | 22.6 s | **2.4 s** | 9.3x, identical output |
| §6.3's keep table, 270,725 holdings | 30 ms | 15 ms | pool overhead eats it |

The keep table looked like the expensive one -- it is the larger enumeration, and version_4 stored
962,988 entries to avoid it -- and it is 30 ms because the sweep is one compiled call and the class
index is arithmetic. **Compile first, then measure, then parallelize the thing that is still slow.**
Reversing that order would have bought a pool for a job that finishes before the pool starts.

**What one discard iteration costs, on one thread.** Pricing every one of the 962,988 six-card
classes for both seats -- the dealer best-responding to a frozen pone and then the pone to a frozen
dealer -- is **8.0 minutes** taken seat after seat and about **6 minutes** interleaved, at **0.250 ms**
a decision. Interleaving wins because the crib rows depend on the hand and not on the seat: only the
sign does (§5.4), so pricing both seats for one hand reuses the contraction. §5.8 runs this to a
fixed point, so the per-iteration constant is what matters rather than one pass.

Where a decision goes, measured piece by piece rather than inferred from the call graph:

| piece | us | share |
| --- | --- | --- |
| the crib: condition on the hand, then fifteen rows | 138.4 | **55.4%** |
| -- the mixture over `(their class, starter rank)`, once a hand | 38.6 | 15.5% |
| -- `contract`, once per distinct throw class (about thirteen) | 61.8 | 24.7% |
| -- normalising and copying each row out | 26.4 | 10.5% |
| the objective, fifteen times | 30.8 | 12.3% |
| the pegging lookup, fifteen times | 11.7 | 4.7% |
| the show lookup, fifteen times | 11.7 | 4.7% |
| heels, over every unseen starter | 5.6 | 2.2% |
| everything else, mostly the loop itself | ~40 | ~16% |

**Solved in bulk it is 44 s, and the restriction that buys it is the objective.** `model/bulk.py`
prices a batch instead of a hand: **23.0 us against 296**, a **12.9x** that comes almost entirely
from amortising dispatch -- fifteen isomorphism calls a hand become one fancy-index over a 52x52
table, fifteen keep-class calls become one kernel entry, and the fifteen crib rows become one GEMM.
One iteration of both seats over all 962,988 classes drops from **9.5 minutes to 44 seconds**, and
enumerating the class representatives through `isomorphism.unindex` is 1.0 s of that.

It works because **`U` is affine in the crib score under expected points**, so the distribution
collapses to its mean before it meets the objective and the crib contributes one number a split
rather than thirty-nine. `bulk._affine` refuses a curved `U` at construction rather than silently
averaging one, because §5.4's other objective is exactly the curved case and a wider table is not
the answer there -- §10.1 records what the `W` version would cost.

**And the sparse-versus-dense answer reverses again.** `crib.contract` is a scatter because its
output is a 3.5%-occupied distribution; here the output is a scalar, so there is nothing to scatter
into and the sparsity buys nothing. Contracting against a table of cell *means* is 6x quicker, and
doing all 169 throw classes as one GEMM and gathering the fifteen wanted is **14x** -- while
computing eleven times the flops it needs. Three measurements of one table, three different right
answers, each decided by the shape of the output rather than by the data.

The two solvers are a §6.5 risk taken deliberately. They share every table, so neither re-derives a
rule, and a test requires them to agree on every candidate's value at both seats. The agreement is
to `float32` and not bit-exact -- and the **batch size moves the last bits too**, since a `float32`
GEMM picks its accumulation order from the shape it is given. Two sweeps compared bit-for-bit want
the same batch size.

**No single thing dominates any more, which is the point.** Three fixes were worth 3x between them
and all three were found by profiling rather than guessed: the mixture reads only the six cards, so
computing it per *throw* repeated the same inclusion/exclusion about seven times a hand; the
objective was called once per crib score, putting its own dispatch on the critical path, and now
takes the score axis as an array; and the row cache was keyed per throw without bound, which over a
full solve would have been **4.5 GB** of rows nothing asks for twice.

That is the ordinary shape of an optimization landing where the last one left the bottleneck --
compiling the contraction to 0.050 ms simply moved the cost into what surrounded it, and what
surrounds it is now spread thinly enough that the next win has to come from a different shape of
change rather than from another constant factor.

**version_5 takes (4) unconditionally**, and it is the only one of the five that is in yet. `Head`
frees an interior value once the sweep passes its earliest parent, which reproduces the 14.08M-cell
peak against 209.6M held and takes the head's stored total from 2.33 GB to 1.54 GB. It shipped as a
parameter first, on the assumption that freeing and reallocating each pass must cost something; seven
trials at each of three sizes put the ratio at 1.045x, 0.932x and 0.966x against a within-setting
spread of up to 13%, so **there was no cost to measure and nothing to trade off**. The parameter was
removed rather than left defaulted off, because a setting nobody can distinguish is two code paths to
maintain and one of them is never exercised. The results are bit-identical either way, which is what
made that safe: freeing a value the sweep has finished reading cannot change an answer, unlike an
optimization that reorders accumulation.

**Two negative results, recorded so they are not retried.**

* **Sparse matrices do not pay -- for the keep joint.** The real keep joint is **78.1% dense**, so CSR
  would cost ~20.7 MB against 13.25 MB -- worse before the random access. The zeros are also not scattered: 98.8% of
  cells in the live sub-matrix are nonzero, and nearly all zeros are whole dead rows and columns
  (keeps the discard policy never keeps). A dense matrix over live keeps only would save ~21% with
  no indexing -- but which keeps are live is **policy-conditional** (§4.8), and `rechance` exists
  because the discard moves every round. Baking it into the index would silently zero a keep a later
  policy wants.

  **The crib joint reaches the opposite answer, and the contrast is the lesson.** Its score axis is
  **3.5% occupied**: fixing both throw classes and the starter's rank very nearly fixes the crib
  score, because the only freedom left is which suits realise the classes and suits reach a crib
  score through the flush and his nobs alone (§3.3). At most **three** distinct scores a cell, a mean
  of 1.35, and 68% of cells reaching exactly one -- so it is spikes, not a spread. Stored that way it
  is **5.6 MB against 57.9 MB**, and the contraction is a scatter-add over one or two entries rather
  than a dot product over thirty-nine. Density is a thing to measure per table, not a house style.

  **And this is where a kernel earns its place.** The same contraction measured 0.351 ms through
  numpy, 0.177 ms as a dense `njit` loop, and **0.050 ms sparse** -- so compiling alone was worth
  2x and compiling *plus* the sparsity was worth 7x. The kernel is what makes the sparsity reachable
  at all: a scatter over varying score positions is not something numpy expresses, so the layout and
  the kernel are one decision rather than two.
* **Consolidating tail subgames does not pay.** Ply-4 endpoints merge **9.56x** under bisimulation
  of scoring behaviour -- and that merge is wrong, because it unions positions whose *beliefs*
  differ. Different cards played means a different range for the opponent, which is the whole reason
  §9.1's key exists. Once who-played-what is respected the merge is **1.52x**, and once the order
  within a seat's own plays is respected (it changes the likelihood of the line, so it changes the
  posterior) it is near 1.00x. **A bisimulation over payoffs is not an equivalence over an
  imperfect-information game.**

**One positive result worth carrying into §5.5.** The ply-1..4 information set has a **dense colex
index**: `offset[public position] + flush * span + multiset_colex(own holding)`, over 3,220 public
positions, is a verified bijection onto `[0, 1,178,450)` with the head's abstraction. **99.9% of it
is reachable**, so it is not a sparse space padded out -- it is the reachable set, indexed. That
replaces a 43-bit packed key and an open-addressed table with two integers carried along the rollout
through ~300 kB of transition tables: no hashing, no probing, no capacity, no "table full" branch,
and a lookup measured at **4.3 ns against 7.3**. It does **not** extend past ply 4: the key's 4-card
tail stops determining the count there, and the dense space grows to 65.6M against ~4.7M occupied.

**The head's backward pass is allocation-bound rather than arithmetic-bound.** Auditing the CFR
solver for redundant work put `_backward` at 0.107 s of its own 0.157 s cumulative over twenty
iterations -- the time is in its body, not in the einsums it calls -- against **3,434 `np.zeros`
calls an iteration and 312 einsum entries**. Two savings came out of it, and only one is
unconditional.

* **A baseline that was already computed.** The regret update needs each holding's value under its
  own strategy, and formed it by contracting the node value against the opponent's reach -- a sum
  over *their* holdings, `cols` wide. `counter` already holds the per-action values against that
  same reach, and the strategy's own mixture of it is the same number, so
  `(counter * weights).sum(axis=1)` reads `acts` columns instead: at most 13 against 1,820. The two
  differ only at holdings that cannot act, and those carry no legal action, so `legal` discards
  them. Exact, and independent of shape.
* **Writing the action block in place is shape-dependent, and the deciding variable was a density
  nobody had measured.** Each action's block is the award everywhere plus the child's value wherever
  the holding has that rank to lay, and it was built as a zero block, filled at the moved rows, then
  added to the award. Filling with the award and adding in place at those rows saves one array per
  action -- but only when the moved rows are few enough that the masked write costs less than the
  block it replaces. **The share of holdings that hold any given rank is 19.9% at the standard size
  and 43.4% at the mini one**, and at those fractions:

  | shape | moved | as a block | in place | gathered |
  | --- | --- | --- | --- | --- |
  | 70 x 70 (mini) | 43.4% | **0.023 ms** | 0.034 | 0.033 |
  | 455 x 1,820 | 19.9% | 3.726 ms | **1.785** | 2.293 |
  | 1,820 x 1,820 (root) | 19.9% | 11.490 ms | **6.039** | 8.769 |

  A third form -- pad the child with a zero row, map the non-moving holdings onto it, and gather
  with one fancy index -- never wins: it reads the pad for the 80% that do not move.

  **The trap is that the mini size inverts the answer**, and the mini size is where a step is quick
  enough to iterate on. End to end there the change is a 4% regression -- `(120, 120)` goes from 34 s
  a round to 36 s for the same answer -- which is true and is the wrong size to decide on. The
  standard figures above are the microbenchmark only; no end-to-end standard round has been timed
  yet, so this is a decision taken on the shapes rather than on a solve, and it is the one place in
  §6.8 where that is so.

**Trying to time that standard round found a 246 GB cache instead, and the shape of the mistake is
the one this section keeps recording.** The head's own arrays are **2.39 GB** and computable from
the window without building one -- `value` 2.066 GB over 516,546,303 cells at `float32`, the regret
family 0.204, `reach` 0.086, everything else under 0.02. What actually grew was the cell memo in
`board._cells_for`, which is keyed on the unit *and both holdings*, so it holds one entry per leaf
cell -- 306,954,193 of them at a measured **801 bytes**. A build watched to 5.95% of the cells was
already at **11.2 GB** and tracking ~600 B/cell, which is 180-250 GB finished. Nothing was wrong
with the key; what was wrong is that nothing bounded it.

**And it never hit.** Over 4.79M cells in node order the hit rate was **0.0%**, and dropping the memo
entirely ran at 0.96x the time -- it was pure cost. The reuse its docstring claims is real but was
not being collected: `_value_leaves` walked leaves by node index, and a unit's leaves are scattered
through that order, so every entry was asked exactly once and then held for the rest of the build.

The reuse is worth collecting, and it is concentrated:

| | |
| --- | --- |
| leaf nodes / distinct unit keys | 38,485 / 25,314 (1.52 leaves a key) |
| cells a memo could ever hit | 107,107,637 of 306,954,193 -- **34.89%** |
| (unit, shape) groups holding exactly one leaf | 25,202 of 25,314 |
| widest single leaf block | 8,281 cells, so a unit's worth of memo is ~6.6 MB |

So the fix is an **order**, not an eviction policy. `window.leaf_units` is the grouping -- a window
fact, which is why it lives there and `boundary.units` is now it with the shapes attached rather
than a second copy of the same key. `_value_leaves` walks it, and the memo drops what it holds when
the unit changes. Measured after: RSS **flat at 0.451 GB** from 0.64% of the cells through 7.46%,
where before it was 11.2 GB by 5.95% and climbing. The head's leaf pass is now **O(1) in cells** and
the whole build fits in about 2.9 GB.

The order pays in time as well, and by more than the arithmetic suggested. `of_cell` is about a
quarter of a cell, so 34.89% of it predicted ~8%; measured, the pass runs at **23.6 us a cell
against 29.5**, which is **2.01 h against 2.56**. The reuse arrives late -- 25,202 of the 25,314
groups are singletons and the ~100 groups that carry the 34.89% sit further down the order -- so a
sample taken over the first few percent sees none of it. Sampling a skewed distribution from its
front is the same trap as §6.8's undersampled peak, one axis over.

**What this does not fix is the rest of the time.**
`_value_leaves` is a Python double loop calling `leaf_value` once per cell: 30.2 us a cell at the
standard size against 23.2 at mini -- only **1.3x** -- while the cells go from 140,625 to
306,954,193, which is **2,183x**. That is 3 s at mini and **2.6 h** at standard, and it is the
entire head build. Profiling a cell shows no compiled frame near the top: ~96 Python calls a cell,
led by `Closing.at` at 26 calls each with a `sorted` inside. The starter loop was compiled into
`over_starters` for exactly this reason; the cell loop is the same move.

**`jit.leaf.over_block` is that move, and it is 3.7x.** One kernel entry a leaf instead of one a
cell: **30.78 us a cell to 8.27**, and the standard leaf pass from **2.62 h to 0.71**. Memory is
unchanged -- the packed block is 1-3 MB and is held for one unit, like the cell memo beside it.

Most of that is not the compilation. Two of the three per-cell quantities are not per cell at all:
a seat's show reads **its own keep only**, so it is a row and a column rather than a grid, and
`_room` is the deck less each seat's histogram, which separates the same way. Only the starter
spread genuinely reads both keeps. Hoisting those is what makes a block one kernel entry; compiling
what remains is the smaller half. The block is bit-identical to the per-cell path over 124,006
cells at both sizes and five boards, and two tests hold it there -- including the undealable pairs,
which the block answers from a mask where `value`'s caller answers with an early return.

**What the kernel then exposes is that the expensive thing is built once per board and should be
built once.** With the closing compiled, `boundary.of_cell` is **82%** of the leaf pass -- `compress`
2.20 s of 6.35, `tail.outcomes` 1.98, `tail.resume` 0.75 over 207,025 cells. A boundary is
**board-free**, which is this project's own word for it: "Build it once, contract it per board."
`boundary.build` already builds and shards exactly these cells, `read` gives them back, and
`Shard.at` rebuilds one -- stored unit-major then row-major, the order `packed_block` wants.

**That wiring is now in, and it is 27x on a head build.** `boundary.Cells` maps a leaf to its unit,
its unit to a shard, and the shard's cell range straight into a `Packed` -- 1.91 s a head to
**0.07** at the mini size, and at the standard size it replaces the 0.71 h pass with a read. The
head is bit-identical either way, over 421,875 cells at three boards and over every leaf of a whole
head, which is what four tests hold.

Three things made it cheap rather than a rewrite. The store's cells already run unit-major then
row-major, so there is **no permutation** -- `packed_from` is a re-widening and a change of integer
width. `Shard.at` is not used: it rebuilds one `Boundary` per cell with a Python loop per outcome,
which is the per-cell dispatch this whole section is about, so the bulk form goes to the arrays
directly and `jit.leaf.widen` puts the ragged ladders back into a rectangle. And **one shard stays
resident**, which is enough only because `_value_leaves` walks units in order -- the same order
added earlier to make the cell memo hit. A node-order walk would fault a shard per leaf. That is
twice now that the unit walk has paid for something it was not introduced for.

The object is board-free, so unlike the leaf cache in §6.7 a single `Cells` serves every board of a
sweep: `at_board` takes one and `sweep` hands it down.


**The discard stage was two algorithmic mistakes, not a constant factor.** Once the leaf pass was
61 s, this stage was the whole of a standard round, and it measured **50 s a hero keep** -- 21.1 h
for the 1,820 of them, against `prospect.build`'s docstring claim of 0.8 h. Both causes were found
by arithmetic rather than by profiling, and both are shape mistakes this section has seen before.

* **The loop ran the wrong way round.** `Played.of` is asked about a keep *pair* and scans all
  38,485 leaves to find the few that pair reaches. Asking it once per opponent keep is
  `1,820 x 38,485 = 70M` iterations a hero keep a seat, of which **at most 546 can survive** -- a
  rejection ratio of about 128,000 to 1, and `2 x 70M / 3M per second` is the measured 50 s exactly.
  Turned around, a leaf is visited once: it fixes what each seat laid, so the hero either contains
  that or the leaf is skipped, and the opponent's keep is then a **bijection with the leaf's 91
  remainders** rather than a search over 1,820. `Played.by_opponent` is that walk, and it is
  **0.28 s** where the scan was 47.
* **The merge key carried order no board could observe.** `_fold` merges on the totals *and the
  whole ladder*, which is what a board-free object needs. But `crossed_first` reads the ladder at
  **one index**, `need_pone`, and compares it against one constant, `need_dealer` -- both fixed by
  the board. So at a given board an outcome's entire order is one bit: whether the pone got there
  first. Two outcomes agreeing on `(top, below, first)` are indistinguishable, and `compress` was
  holding them apart. Measured on a real fold of 1,820 opponent cells:

  | board | merge keys now | collapsed | | decided |
  | --- | --- | --- | --- | --- |
  | (120, 120) | 591 | **1** | 591x | 100% |
  | (110, 110) | 591 | 1 | 591x | 100% |
  | (100, 100) | 591 | 32 | 18.5x | 77.7% |
  | (90, 90) | 591 | 88 | 6.7x | 41.1% |
  | (0, 0) | 591 | 204 | **2.9x** | 0% |

  The floor matters as much as the ceiling. Even where *nothing* decides, the keys still fall 2.9x,
  because an undecided outcome's value is `W(top, below)` and its ladder is dead information. And
  §8.1 sweeps descending `s_h + s_v`, so the 591x end is where the sweep starts.

Together: **50 s a hero keep to 10.0 s**, so 21.1 h to 5.1 h serial and **0.36 h on fourteen
workers**. The collapse is not bit-exact against folding -- it sums the same terms in a different
order, measured at 2.4e-15 absolute and 6e-15 relative -- so the test holds it to 1e-12 against
`build + table` and to exactness against itself at other worker counts. `boundary` keeps its
board-free form; what is given up is one level up, where `Played` already wraps a head solved at
this board.

**An unbounded cache in a pool took the machine down, and it is the same one twice.** The parallel
`grid` ran eight workers; the host stopped responding and panicked. The panic report names it
exactly -- eight `python3.11` processes at **14-16 GB each**, about 120 GB between them, beside a
3.86 GB parent and nothing else above 9 GB:

| | |
| --- | --- |
| panic | `watchdog timeout: no checkins from watchdogd in 90 seconds` |
| free | 909 pages, **14.9 MB** |
| compressor | 1,249,783 pages, **20.5 GB** |
| reclaim | 3,091 pages wanted, **466** reclaimed |
| jetsam reports | **none** -- the kernel never got far enough to kill anything |

So it is a memory exhaustion that surfaced as a *watchdog* panic rather than an OOM kill: the system
stalled reclaiming and `watchdogd` could not be scheduled. Worth knowing, because the artifact one
looks for -- a `JetsamEvent` report naming the process -- is not written in this case, and the
evidence is instead in the panic's own stackshot (`memoryStatus` and `processByPid`).

The cause was `Played._cells`, keyed `(leaf, pone remainder, dealer remainder)` and never cleared.
That is the 199.8M-cell boundary space at about 800 bytes each, and a pool gives every worker its
own copy. **It is the same defect this section already records one level over** -- the
`board._cells_for` memo, bounded to a unit the same day, at a projected 246 GB -- and parallelising
turned one leak into eight. The `by_opponent` change made in the same session is 30x faster at
reaching cells, so it filled the cache 30x faster too: a correctness-neutral speedup made a latent
leak fatal.

**Bounded to one `(keep, seat)`, and it costs nothing, which the reuse structure predicts.** At a
leaf the hero's remainder is fixed by its keep, so one `(keep, seat)` touches `(leaf, mine, *)` --
91 cells a leaf, each exactly once -- and the 91 hero keeps sharing that `laid` cover the leaf's
91x91 cells with no overlap. The only reuse available is a cell seen once as pone-hero and once as
dealer-hero, and only when both land in the same worker. Measured at the standard size: cells held
flat at **46,137** from the first keep on, RSS +0.04 GB over twelve keeps, and **1.00x** on time.

`prospect.PER_PROCESS` is a 6 GB per-process ceiling checked after every keep in both the serial and
the pooled path. It is a guard rather than a budget: a run that dies with a traceback naming its own
footprint is strictly better than one that takes the host with it, and this one gave no warning at
all -- the last sample before the panic read 7.6 GB across all nine processes, twenty minutes before
they reached 120 GB.

**A standard board round, end to end: 88.5 minutes.** The first one ever measured, at `(120, 120)`
with 200 CFR iterations and eight workers, on a rebuilt shard store (190 shards, 6.49 GB, 378 s to
build at eight workers). Peak 8.40 GB in the parent and 1.5 GB in the worst worker.

| phase | seconds | share |
| --- | --- | --- |
| setup -- tail, 190 shards opened, 962,988 classes enumerated | 2 | 0% |
| head build: the leaf pass, read off the shards | 61 | 1% |
| 200 CFR iterations | 798 | 15% |
| **discard objects contracted into `G`, 8 workers** | **3,780** | **71%** |
| class sweep, both seats, 8 workers | 630 | 12% |
| **one round** | **5,312** | (88.5 min) |

The two phase figures for the pooled stages are read off the pool turning over rather than
instrumented -- the workers' resident size drops from ~1.5 GB to ~0.3 GB when `grid` finishes and
the sweep's pool starts, because a sweep worker holds only the mapped `G` and a crib basis.

**The discard objects are 71% of a round, and that is after this section's four fixes.** They were
21.1 h serial before the leaf-first walk and the board collapse, and 5.1 h after; on eight workers
they measure 63 minutes, against 38 predicted from ideal scaling -- so the stage scales about 5x on
eight cores, not 8x. Everything else has been optimised past mattering: the leaf pass that was 2.62 h
in the morning is **1%** of the round.

**200 iterations is not enough at this size.** The round exits at `pone 0.00174, dealer 0.00140`
against §4.4's `1e-3` per seat -- the mini size reaches 0.00030 in 1,600 iterations. So a converged
standard round is some multiple of this one, and CFR's 15% share grows with it.

**The reordering, and a lesson about the profiler that chose it.** `_pieces` built the cell list and
its weights *inside* the starter loop, though neither reads the starter -- what the starter changes
is the opponent's show and the hero's, two integer vectors. So the same ~9,000 cells were packed
thirteen times: **26 packs a hero keep where two will do**. Hoisting the build and the pack out of
that loop is worth **10.0 s a hero keep to 7.00**, a 1.43x, and it deleted the one-entry cache
`_packed` carried to compensate -- a cache that missed on every starter, because the caller rebuilt
the list it was keyed on.

**It was chosen off a cProfile reading that was wrong by 10x.** `tottime` put `_packed` at 29% of
the stage; timed without the profiler it is **3%**. cProfile charges per call, and this code makes
18.9M property reads and 44.7M appends a keep, so call-heavy Python is inflated against array work.
The first comparison of the fix then read 3% because it sampled *different hero keeps* than the
baseline -- and per-keep cost varies threefold, so keeps must be matched to compare at all.

Timed properly, one hero keep is:

| | | |
| --- | --- | --- |
| `_collapse` | 9.98 s | **66%** |
| `by_opponent` (including `of_cell`) | 4.69 s | 31% |
| `_packed` | 0.43 s | 3% |
| `over_collapsed` | 0.00 s | 0% |

**And 99% of the 66% is one numpy call.** Inside `_collapse`, `resolve_rows` takes **1.25 ms** and
`np.unique(keyed, axis=0)` takes **131.85** -- sorting 274,986 rows of three int64 columns as void
records, to find **322 distinct keys**. `(top, below, first)` are small bounded integers, so this is
a dense scatter-add and not a sort at all.

**`jit.leaf.collapse_rows` is that, and it is 2.46x on the stage.** Emit and merge run in one pass:
a row's key is an index, so summing is `acc[key] += weight` and the rows never need to exist. The
scratch is `span x span x 2` and comes back **zeroed through the keys that were touched** rather
than wholesale, so the cost is the 322 keys found and not the 121,032 slots they could have landed
in -- one buffer serves every fold of a worker's whole span. `span` is `jit.leaf.reach` and the fit
is checked rather than assumed, because §3.7's undersized buffer is a silent overwrite.

One subtlety worth the line it costs: first touch is tracked with a `seen` byte and not by testing
`acc[key] == 0`, because a row may legitimately carry no weight and the next row landing on its key
would otherwise count it twice.

**A hero keep, on matched keeps at the standard size: 10.0 s raw, 7.00 after the hoist, 2.84 after
the kernel** -- 3.5x in total, which puts the stage near 18 minutes on eight workers against the 63
measured, and a round near 43 minutes against 88.5. Verified against the sort it replaced over 228
folds at three keeps and three boards, worst disagreement **4.2e-17**, which is float reassociation
and nothing else.

`_merge` on `build`'s path looks like the same pattern and is not: its key carries the ladder, a
variable-width vector with no dense index. Measured there, an actual lexsort beats
`np.unique(axis=0)` by 3.9x and a hashed group-by by 26x -- but that path is reached only by tests
now, so neither is worth taking for round time.

**CFR: 4.04 s an iteration to 2.09, by deleting work rather than compiling it.** Once the discard
stage was cut the solve was the round's second term, and a standard iteration split 93% backward,
7% forward. Three changes, in the order they were found:

* **`chance_of` was recomputed 812,000 times a solve for an answer that cannot change.** A node's
  block is a gather from the keep joint, and `keeps` is fixed for the life of a `Head` -- yet the
  backward pass asked for all 4,060 of them on all 200 iterations. Holding them costs **0.84 GB**;
  §6.8's 2.07 GB refusal is version_4's tree, which stored a block per node of a deeper shape and
  the leaves' as well. Indexing by broadcast rather than `np.ix_` came free with it: that call
  spends real time on dtype checks, 164,000 type predicates per three iterations.
* **The `(acts, rows, cols)` options array is 2,231,315,450 cells -- 8.93 GB written and read every
  iteration**, 172 MB of it for the root alone. Both contractions are linear in it, so they
  distribute: the award is a constant per action and its share is rank one, and what remains reads
  the child only at the ~20% of holdings that can lay that rank.
* **A kernel, because numpy could not be right at both sizes.** Distributed, the pass measured
  1.78x on the root and **0.51x on a mini node** -- following the moved rows costs a masked index
  per action, which is more than the einsum it saves once the block is small. That forced a tuned
  threshold and two code paths. `jit.play.carry_slot` is faster than either form at every shape the
  window holds, 2.5x on the root and 3.9x on a mini node, because its cost is the work and not the
  shape. The threshold and the second path went with it.

| | s an iteration | 200 iterations |
| --- | --- | --- |
| before | 4.04 | 13.5 min |
| `chance_of` held, options distributed | 3.19 | 10.6 min |
| `carry_slot` | **2.09** | **7.0 min** |

The mini backward pass fell 5.83 ms to 2.98 in the same move. `c_einsum` and `chance_of` are both
gone from the profile; what remains is 83% backward, 15% forward.

**It also broke a test, and the break was the useful part.** `test_an_exact_tie_breaks_differently_
under_the_two_encodings` pinned the fraction of rows where the EV and `W` encodings disagree on a
strategy at 3.83%, from residues of `+4.3e-18` and `-2.6e-18` either side of `_strategy`'s
`total > 0`. Changing the summation order moved `counter` by **1.11e-16** -- a hundred times the
residues that decide it -- and the figure went to 0% at that size while staying at 1.08% one size
down. The tie *structure* was untouched: 489 rows hold exactly-equal counters either way.

So the number was never a fact about the game, only about the order the sums ran in, and a test
pinning it fails on any change to that order. The discontinuity in `_strategy` is the real property
and it is exactly checkable -- set a row's regret to zero and watch the uniform fallback, then nudge
one action by a denormal and watch the row go pure. That is what the test asserts now, in the module
that owns the function, and what remains in `test_board.py` is the claim M13 actually needs: the two
encodings agree on the **root value** however their strategies differ.

**(120, 120) solved at the standard size: 39.6 minutes a round, and the answer is not round 0's.**

| round | W | pone | dealer | keeps moved | seconds |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.47745 | 0.00088 | 0.00071 | 1.0000 | 2,449 |
| 1 | 0.41259 | 0.00103 | 0.00079 | 0.2590 | 2,329 |
| 2 | **0.41205** | 0.00102 | 0.00079 | 0.1467 | 2,343 |

**CFR needs 400 iterations here, not 200**, and its gap falls as `1/T` rather than `1/sqrt(T)`:
0.00341 at 100, 0.00173 at 200, 0.00088 at 400 -- halving per doubling, so reaching a tolerance
costs linearly in it. Measured without paying for the discard stage at all, by tracking the round-0
head's exploitability directly; that harness reproduces a real round's figures exactly, which is
what makes it a legitimate shortcut rather than a different quantity.

**§5.9's warning, caught in the act: the stopping rule fired two rounds early.** `at_board` stops
when the CFR gaps meet the tolerance, and at 400 iterations round 0 meets them -- while W is still
**0.065 away** from where the loop settles. Every earlier result quoted from a single round is a
converged *play* against an unconverged *discard*: the mini figure of 0.3977 reported as "converged
in 1 round" is 0.10 away from that loop's own trajectory. The two convergences are separate and only
one of them is tested.

By round 2 W moves 0.00054, inside §4.5's budget, while 14.7% of hand classes still change their
throw -- so what is left is churn between near-tied throws that the value cannot tell apart. That
is why `BoardRound.moved` is now shown: it was recorded for exactly this question and hidden behind
`keeps_shift`, which is the *damped* prior movement and therefore not comparable across schedules.

**The damping schedule was measured, and the measurement refused to answer.** §5.9 asks for this
rather than inheriting `1/(t+2)` from version_4. Five schedules over ten rounds at the mini size:

| schedule | mean tail \|dW\| | final W |
| --- | --- | --- |
| current `1/(t+2)` | 0.00182 | 0.2952 |
| mean `1/(t+1)` | 0.00090 | 0.2930 |
| linear `2/(t+1)` | 0.00208 | 0.3065 |
| constant 0.5 | 0.00750 | 0.3125 |
| constant 0.3 | 0.00570 | 0.2911 |

**None of them settles**, and they end 0.0215 apart -- twenty times §4.5's budget. So the sweep
measures the mini size's own noise and says nothing about any schedule: with 2,080 hand classes and
70 keeps, a handful of near-tied throws flipping moves the induced prior enough to keep the loop
wandering. At the standard size the same rule converges to 0.00054 in two rounds. **Mini is not a
proxy for the outer loop**, which is the same trap §6.8 records for the block kernel and the
profiler rankings, and here it inverts the conclusion rather than the magnitude.

What the exercise did establish is a real defect in the rule, independent of which family is best.
`running` is documented as "the running mean" and is not: taking round 0 whole and then stepping at
`1/(t+2)` leaves round 0 with `2/(T+1)` of the final weight against `1/(T+1)` for every other round.
**Round 0 is the one round provably worst** -- it best-responds to `dealt`, before any policy, and
is 0.065 of win probability away from the answer -- and the schedule gives it double weight.
`1/(t+1)` is the running mean. Testing schedule *families* properly needs a size between the two,
since standard costs 40 minutes a round and mini cannot see the question.

**Where the board loop is unstable, and why: the corner, because its values are coarse.** Walking
the diagonal at the mini size, six rounds a board against the affine lattice, sampling the fifteen
split values per hand class:

| board | W spread across splits | tail \|dW\| | throws moved | top two exactly tied |
| --- | --- | --- | --- | --- |
| (120, 120) | **0.4365** | 0.00550 | 19% | **56%** |
| (110, 110) | 0.2612 | **0.00776** | **58%** | 28% |
| (100, 100) | 0.2540 | 0.00362 | 15% | 28% |
| (90, 90) | 0.1429 | 0.00010 | 18% | 33% |
| (70, 70) | 0.0192 | 0.00005 | 2% | 24% |
| (40, 40) | 0.0177 | 0.00006 | 4% | 24% |
| (0, 0) | 0.0177 | 0.00006 | 4% | 24% |

**Two orders of magnitude in stability**, 0.00550 at the corner against 0.00006 far from it, and the
spread of what a discard is worth falls 25x and then **floors**: (40, 40) and (0, 0) agree to every
digit, because once nothing crosses, `W` is affine in points and the board stops entering the
choice at all.

**The corner is coarse, not finely balanced**, and the two columns that look contradictory are the
finding. It has by far the widest spread *and* by far the most exact ties: near the target a hand
ends the game, so a discard's value is the discrete question of who crosses first, which lands on a
few widely separated levels with many splits tied at each. A loop that is indifferent between
choices which are themselves far from the rejected ones is exactly one that wanders. Away from the
corner the margins *grow* before they floor -- 0.00000 at (120, 120) against 0.01016 at (100, 100)
-- which is the reverse of what "the corner is where the model is most sensitive" would predict.

The worst board is not the corner but just inside it: (110, 110) turns over 58% of its classes a
round. §8.1 starts the sweep at the corner because the EV fallback is worst there and a hand usually
ends the game; this says it also starts on the boards whose outer loop settles least willingly.

**What this does not establish.** Away from the corner the numbers are the affine fixture's, not the
game's: `W` sits at 0.498 -- the fixture's own value -- and the last two rows are bit-identical
precisely because an affine lattice has no curvature to find. Those rows measure the fixture being
trivially stable. The corner rows are the trustworthy ones, since crossing dominates there and the
fixture barely enters, and they are the ones that matter.

**The board became a long-running unit and nothing checkpointed it.** §8.3 checkpoints the sweep a
**diagonal** at a time, which was the right unit when a board was cheap. A board is now 40 minutes a
round and takes more rounds than three, so a board is itself a multi-hour thing -- and `at_board`
wrote nothing at all. A kill at round six of eight lost all six, on a machine that has already gone
down once mid-run (§6.8).

The loop's entire state is two arrays: the damped belief and the last round's throws. At the
standard size that is **57.3 MB a round**, against the 40 minutes it stands for.

| | |
| --- | --- |
| `keeps` -- 1820 x 1820 float64 | 26.5 MB |
| `thrown` -- 2 x 962,988 x 2 int64 | 30.8 MB |
| eight rounds | 0.46 GB |

**The play joins them, and it is larger than both -- which is why the round file is deflated.** A
board's servable model is the belief, the throws *and* the play, so `policy=True` packs the head's
average strategy into the same round file: 17.0M entries over 4,060 nodes at the standard size, as
`uint16` fixed point over `65535`. That is **34.1 MB**, against the 2 MB this was scoped at, and it
takes a round file to 91.4 MB and a twelve-round board to 1.1 GB -- which does not survive being
multiplied by a band.

It compresses instead of being dropped, because **80% of it is zero**: regret matching concentrates
an average strategy on a few actions per information set, so the table is mostly structural. The
whole round file deflates 5.2x.

| | flat | deflated |
| --- | --- | --- |
| the play alone | 34.07 MB | **2.70 MB** |
| `keeps`, round 0 | 26.50 MB | 13.07 MB |
| `keeps`, round 9 | 26.50 MB | **19.66 MB** |
| the throws, both seats | 30.82 MB | 2.08 MB |
| one round file, round 0 | 91.4 MB | 17.5 MB |
| one round file, round 9 | 91.4 MB | **24.5 MB** |
| a twelve-round board | 1.10 GB | **0.29 GB** |
| to write | 0.0 s | 1.7 s |
| to read | 0.0 s | 0.2 s |

1.7 s against a forty-minute round is 0.07%, so this is free where it is paid.

**The round file grows as the board converges, and it is the belief and not the play that does it.**
The play holds at 2.70 MB and 80.1% zero from the first round to the tenth: regret matching
concentrates on a few actions per information set and stays concentrated. `keeps` goes the other
way, 13.07 MB at round 0 to 19.66 MB at round 9 -- 2.03x down to 1.35x -- so **sizing this stage from
its first round underestimates it by 40%**, which is the first-round trap §6.8's measurement
discipline already records in three other forms.

**It is not sparsity, which is the obvious reading and the wrong one.** The occupied fraction is
98.85% at every round, identical to five figures: no cell fills in that was empty before. What
changes is the *entropy of the values*. Round 0's belief is a single best response, so its cells
repeat a smaller set of floats; round 9's is a damped average over ten of them, and averaging ten
numbers makes a new number almost every time. Deflate is reading the mantissas, and a fixed-point
belief would compress like the play does -- which is the same trade `head.packed_average` already
takes on the strategy and has not been asked of the belief. It is a **per
artifact** choice rather than a global one, because the trade runs the other way for everything else
in `store`: a leaf cache or a boundary shard is dense float read on the critical path of every
round, where deflate costs seconds to save almost nothing. `artifact.load` reads either, so nothing
downstream distinguishes them.

Every round keeps its play rather than only the last, because whether a converged model is
measurably stronger than an unconverged one is a question M16-19 will want to ask, and it cannot be
asked of a board that kept only its final answer.

`at_board(root=...)` records each round through the same `checkpoint.Checkpoint` the sweep uses and
picks up at the first round it has not finished. **What it is keyed against is the part worth
getting right**: the board and the tail's spec, but also the *lattice*, since the leaf reads `W`
from there and a surface that has moved makes a different loop; the hand classes, since a subset
makes a different and noisier induced prior; the iteration count, since a belief built from a
less-converged head is not the same belief; and the schedule by name, since two schedules make
different beliefs from identical responses. §6.7's recorded failures are the silent ones, and every
one of those would read as a finished board while being a mixture of two runs.

It also makes extending a solve the same mechanism as resuming one: ask for more rounds against the
same root. Given that three rounds is demonstrably not enough at `(120, 120)`, that is the common
case rather than the exceptional one.

**Tested by comparison rather than by inspection.** A run stopped at two rounds and resumed to three
reproduces the uninterrupted run to `1e-12` at every round -- including each round's `moved`, which
is the figure that would go quietly wrong if the throws were not restored, because the next round
would simply measure its churn against nothing and report a plausible number.

**Eight rounds at `(120, 120)`, and the outer loop does not reach §4.5's budget.** 302.9 minutes,
checkpointed, peak 10.38 GB.

| round | W | dW | pone | dealer | keeps moved | throws moved |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.47745 | | 0.00088 | 0.00071 | 1.0000 | |
| 1 | 0.41259 | 0.06487 | 0.00103 | 0.00079 | 0.3885 | 77% |
| 2 | 0.41098 | 0.00161 | 0.00103 | 0.00079 | 0.2038 | 74% |
| 3 | 0.41155 | 0.00057 | 0.00101 | 0.00077 | 0.1172 | 41% |
| 4 | 0.41045 | 0.00110 | 0.00100 | 0.00076 | 0.0780 | 23% |
| 5 | 0.40987 | 0.00059 | 0.00100 | 0.00076 | 0.0584 | 16% |
| 6 | 0.40923 | 0.00064 | 0.00101 | 0.00076 | 0.0444 | 15% |
| 7 | **0.40889** | 0.00034 | 0.00102 | 0.00076 | 0.0362 | 10% |

**The play converges and the discard does not.** The head's gaps sit at 0.0010 and 0.0008 from round
1 onward -- flat, converged, and measuring only plies 1 to 4 (§4.4's `epsilon_pegging`, which
best-responds *within the head* and never re-optimises a throw). Meanwhile W drifts monotonically
down from round 2, -0.0021 over five rounds at 3-6e-4 a round, with no flat region. So the value is
good to about **±0.002** and not to §4.5's 1e-3, and a single round -- which the stopping rule would
have accepted -- is 0.065 away.

**No movement bar is reachable, and that is the algorithm rather than the machinery.** Fitting the
undamped belief movement on a log-log scale gives a slope of **-0.507**: it decays as `1/sqrt(t)`.
Throws-moved decays as `1/t`. So a bar of 0.1% sits at roughly **730 rounds** on the throws and
**589,000** on the belief, and even 1% sits at 5,900. At 40 minutes a round none of those is a
target; they are fictitious play's rate, which §5.9 cites Robinson for. A convergence criterion for
this loop has to be stated against the **value** -- W stable to 1e-3 across several rounds -- and
not against how much the belief or the policy moved, both of which shrink far too slowly to bite.

`at_board(settled=...)` stops on the undamped movement for callers who want it, and reads the raw
figure rather than the reported one because `1/(t+1)` makes a damped bar self-satisfying: a
round-20 belief that moved 2.1% reports 0.1%. A test pins that distinction. But on these rates the
parameter is for diagnosis rather than for stopping.

**Twelve rounds at `(0, 0)` against the affine lattice, and this one does converge.** 442.1 minutes,
400 iterations a round, checkpointed to `resources/boards/p_0_d_0`. Reported in **points**, which is
what an affine surface is optimising: `Lattice.affine` sets `W = 0.5 + 0.002 * (pone - dealer)`, so
a value decodes as `(W - 0.5) / 0.002` and the differential is the quantity with meaning.

| round | points | d points | pone | dealer | keeps moved | throws moved |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | -1.20452 | | 0.00001 | 0.00001 | 1.0000 | |
| 1 | -1.05104 | +0.15348 | 0.00001 | 0.00001 | 0.0736 | 12.33% |
| 2 | -1.06741 | -0.01636 | 0.00001 | 0.00001 | 0.0210 | 2.81% |
| 3 | -1.07146 | -0.00406 | 0.00001 | 0.00001 | 0.0102 | 0.75% |
| 4 | -1.07316 | -0.00169 | 0.00001 | 0.00001 | 0.0062 | 0.45% |
| 5 | -1.07409 | -0.00093 | 0.00001 | 0.00001 | 0.0041 | 0.35% |
| 6 | -1.07460 | -0.00051 | 0.00001 | 0.00001 | 0.0030 | 0.27% |
| 7 | -1.07497 | -0.00036 | 0.00001 | 0.00001 | 0.0023 | 0.34% |
| 8 | -1.07524 | -0.00027 | 0.00001 | 0.00001 | 0.0018 | 0.23% |
| 9 | -1.07543 | -0.00019 | 0.00001 | 0.00001 | 0.0014 | 0.21% |
| 10 | -1.07557 | -0.00015 | 0.00001 | 0.00001 | 0.0012 | 0.23% |
| 11 | **-1.07568** | -0.00011 | 0.00001 | 0.00001 | 0.0010 | 0.18% |

**Monotone from round 2 and geometric, which the corner is not.** Each step is about three quarters
of the one before -- 0.70, 0.75, 0.69, 0.78, 0.73 over the last six -- so the drift over the final
five rounds is 0.00108 points and the untaken tail sums to roughly 0.0003. The value is good to
about **1e-3 points**, reached in twelve rounds. At `(120, 120)` the same loop drifts with no flat
region and no decaying step, which is the contrast §5.9 predicts from a board whose values are
coarse rather than one where they are smooth.

**Residual churn here is value-neutral, and at the corner it is not.** Throws-moved plateaus around
0.2% while the value settles to 1e-4 points a round, so the classes still turning over are near-ties
whose ordering swaps as the belief drifts. At `(120, 120)`, 74% of the classes that moved gained
1e-3 or more in `W`. The same 0.2% figure therefore means opposite things at the two boards, and
throws-moved is not a stopping rule on its own at either.

`epsilon_pegging` sits at 1.2e-5 and 8.1e-6 for pone and dealer across every round -- two orders
below the corner's 0.0010 and 0.0008 -- which is the head solving a much easier play problem when
nothing is near crossing.

**The bar was nearly missed because the report was rounded, not because the loop was flat.**
`BoardRound.__repr__` printed `W` at four places, and under the affine map four places resolve 0.05
points: rounds 2 through 7 all print 0.4979 while actually moving 0.0076 points. Eleven converging
rounds read as eight identical ones, and the convergence claim drawn from that was rounding rather
than evidence. The repr now carries six places. A value printed at a width finer than the quantity
it stands for is the same class of error as §6.7's silent ones -- nothing fails, and the number is
wrong in the direction that stops further work.

**What this does not establish.** The affine lattice has no curvature, so this is the general model
-- the EV solve, where nothing crosses and the board does not enter the choice -- and not a board-
aware answer. That is the intended product, and it is consistent with the diagonal above, where
`(40, 40)` and `(0, 0)` already agreed to every digit for the same reason.

### 6.9 Required precision, per intermediate

Precision is a design decision **per intermediate**, set by what the number feeds rather than by a
global default, and it is a first-class one here because §6.8 says this model is bandwidth-bound:
halving a dtype is worth about as much as compiling was.

version_4's choices, which are a reasonable starting point rather than a settled answer:

| intermediate | dtype | resolution | why |
| --- | --- | --- | --- |
| the `W` surface | `float64` | antisymmetry held to 2e-14 | the induction's accumulator: an error here is read by every board below it (§5.7) |
| CFR regrets, reach, strategy | `float32` | about 1e-7 | halves what a tree holds, and the tree is the bandwidth |
| leaf values, crib basis | `float32` | about 1e-7 | consumed and recomputed, never accumulated across rounds |
| tail totals | `uint8` at 1/8 point | near-zero, see below | the values are near-integers by construction, not rounded reals |
| tail ordering | `uint16` | exact | a class index, not a measurement |
| a sampling CDF over counts | `int32` | exact | `float32` **cannot hold these** -- see below |
| stored policy | `float32` | about 1e-7 | **reverts version_4's `uint8`**; see below and §11 |

**Three rules follow from where version_4 got caught.**

**A distribution of counts is stored as counts.** Several of this project's distributions are
integer multiplicities rather than probabilities -- how many physical six-card holdings fall in each
isomorphism class, how many deals produce each keep -- and normalising them to `float32` **loses
classes outright**. `float32` holds integers exactly only to `2^24 = 16,777,216`, while the six-card
holdings total `C(52, 6) = 20,358,520`; past that point cumulative counts collide with their
neighbours, and a class whose cumulative entry equals the previous one has zero width and can never
be drawn. Measured over the last two million: **1,499,999 collisions**.

That leaves `int32` and `float64`, both exact, and `int32` is half the bytes -- 3.85 MB against 7.70
for the isomorphism classes, on the axis §6.8 says binds. It costs about 8% a draw (97.7 ns against
90.4), which is not where the time goes. The general form: **ask whether a quantity is a count before
choosing a float for it**, because the float that is the right *size* may not span the right *range*.

**Accumulators get the wide type; everything re-derived each pass does not.** The `W` surface is
`float64` because errors compound down 241 diagonals of induction. The CFR intermediates are
`float32` because a value pass recomputes them from scratch. The one to watch is the regret and
strategy *sums*, which do accumulate across iterations: version_4 ran 20 to 50 iterations a round,
and reaching `epsilon <= 1e-3` (§4.4) may need far more. `float32` regret accumulation is fine at
hundreds of updates and is exactly the sort of thing that stops being fine at hundreds of thousands,
so it should be checked at the iteration count version_5 actually needs rather than at version_4's.

**A guard that stops guarding when the dtype changes is not a guard.** version_4 twice wrote
`x / np.maximum(total, 1e-300)`, which is safe in double precision and **silently underflows to zero
in single**, so a row with no mass divides nought by nought. It produced NaNs in the head's regret
matching, and then again in the same shape in the win-rate pricing. The fix is to **select** the
divisor rather than floor it -- `np.where(total > 0, total, 1.0)` with the result masked -- which is
correct at every width. Any epsilon written as a literal should be read as a dtype assumption.

**Not every narrow dtype is a fidelity trade, and the tail totals are the counter-example.**
Measured over **all 489,940,140** of version_4's tail cells:

| the stored total is | cells | share |
| --- | --- | --- |
| an exact integer | 468,409,569 | 95.61% |
| a half | 19,249,360 | 3.93% |
| a quarter | 2,267,433 | 0.46% |
| neither | 13,778 | **0.0028%** |

The reason is structural rather than lucky: both holdings are known inside a tail subgame and a
frozen greedy policy branches only where the table ties, so a cell averages 1.04 outcomes and a tie
splits into halves or quarters -- all of which `1/8` represents **exactly**.

**The residual is characterised rather than merely bounded**, which the companion `float32`
differential settles because it was never quantised: 99.9980% of cells sit on the `1/8` grid to
within 1e-9, and the 9,652 that do not miss it by exactly **one third**. The residue histogram says
the same thing from the other side -- residues 1 and 7 are *empty* and only 3 and 5 are populated,
which is the signature of thirds and of nothing else, since a third of a point is 2.667 eighths and
two thirds is 5.333. Genuine eighths would fill all four odd residues.

So `uint8` at `1/8` is **exact for every dyadic value**, and the sole inexactness is three-way ties
rounding by at most 1/24 of a point. Widening the dtype would buy nothing for 99.998% of the array
and 0.042 points for the rest.

**The scale is derived, not chosen.** The observed totals span 1 to 29 points, so at `1/8` they
occupy stored values 8 to 232 of the 255 a byte offers -- about 10% headroom, which version_4 guarded
by raising on overflow rather than by sizing for it. That is thin once §3.1 makes the game's
dimensions parameters, since the maximum achievable total moves with the rank count and the window.
The rule is to take **the largest power of two whose product with the maximum achievable total fits
the byte**, computed from the game's size rather than written down: at thirteen ranks that yields 8,
and a larger game yields 4 or 2 without anyone noticing it had to.

Powers of two specifically. The exactness above holds because the values are dyadic rationals, so a
scale of 10 or 100 would round halves and quarters that `1/8` stores perfectly -- turning a faithful
encoding into an approximate one for 99.998% of the array in exchange for a rounder number.

The contrast with the policy is the point. **Ask whether a dtype is rounding something, or merely
recording something that was already discrete.** Ask separately whether the rounding is recoverable:
the tail is regenerable from the tabular model in hours, so a bad choice there is cheap, while the
policy is the output of a sweep measured in weeks.

**The sweep stores `float32`, and compression is a later and separate problem.** version_4
quantised the policy to `uint8` during the sweep and justified it by calling the error small, which
is the reasoning the next paragraph rejects. Two reasons to revert it. The cost of quantising was
never derived, only asserted. And **quantisation is irreversible**: compressing a stored `float32`
artifact later operates on something that still exists, whereas quantising during the sweep destroys
information recoverable only by re-solving 14,641 boards at 990 s each. Storing at full fidelity is
the cheap side of that asymmetry even when it costs four times the bytes.

**The error budget is derived from `epsilon`, not asserted per array.** This is the piece version_4
never did, and the gap should not be carried forward. Saying "`uint8` is wrong by at most 0.002 and
that is small" compares a perturbation of a *strategy probability* against a bound on *win
probability*, which are different units -- the honest question is how much exploitability a strategy
perturbation of size `d` actually costs, and nobody has measured it. Until that is derived, a
precision choice is a guess with a plausible number attached. §7.4's instrument can answer it
directly: quantise a solved board's policy, re-measure `epsilon`, and read the cost off.


### 6.10 Algorithmic levers for the speedup

§8 needs **4x** to bring the full lattice under a fortnight and **8x** for a week, and §6.6 records
that the obvious engineering lever is already spent: version_4's 990 s a board is the linearized,
compiled, `float32` number, and linearizing bought 3x against a predicted 8x. The reason it
underdelivered is the reason this subsection exists -- **the head is bandwidth-bound at 12,580 cells
a node**, and linearization removes dispatch overhead, which was never the constraint.

So the remaining levers are algorithmic rather than mechanical, and they are candidates to measure
rather than decisions:

* **Sampling the tree instead of walking it.** Monte Carlo CFR -- outcome sampling or external
  sampling, from the same Lanctot, Waugh, Zinkevich and Bowling paper §4.4 cites for its averaging
  -- traverses a fraction of the tree per iteration in exchange for more iterations. It is the lever
  aimed at the actual constraint: fewer nodes touched is less bandwidth, where a faster loop over the
  same nodes was not. The paper's own bounds are the place to start on how many more iterations that
  costs.
* **A faster regret-matching variant.** CFR+ and its relatives converge in far fewer iterations than
  vanilla CFR on comparable games, by flooring regrets at zero and weighting later iterations more.
  Note this is the **inner** loop, and it is a different question from §5.9's outer-loop damping
  schedule even though the same paper family is involved -- conflating them is the mistake §2.4
  records.
* **Warm starting a board from its neighbour.** version_4 measured this rather than assuming it, and
  the result is narrow: warm was worth roughly 1.5x for the first two links of a chain and then
  crossed over, so that by the seventh link a warm solve was **2.2 to 2.8x more exploitable than
  simply starting cold** at the same budget. Keeping the donor's regrets while discarding its
  strategy sums roughly halved the degradation. What controlled it was the **restart interval**
  rather than the distance between boards -- what accumulates down a chain is history, not distance.
  Recorded as version_4's finding on version_4's implementation rather than as a general principle;
  a different solver may behave differently, and if version_5 tries it the measurement is cheap.

**Two things any of these has to preserve**, and they are the reason to treat the list as candidates
rather than plans. Sampling makes a solve stochastic, which collides with §8.6's requirement that a
board re-solve bit-identically -- recoverable by seeding per board, but it has to be deliberate. And
all three change what a fixed iteration budget buys, so the stopping rule has to be stated on
`epsilon` (§5.9) rather than on iterations: version_4's warm-start measurement is the cautionary
case, because a warm start converged *faster by iteration count* while landing on a worse answer.

## 7. Testing and validation strategy of solver components

§1.1 gives up version_4's numbers as acceptance criteria, which removes the reference version_4 had
and version_3 had before it. **This section is what replaces it**, and the replacement is stronger:
the rules are the only external authority, and everything is checked against them rather than against
the previous version's outputs.

That is a harder standard than it sounds. version_4 also intended to check against the rules; what it
did was build the means to do so twelfth, by which point most of its components had been validated
against each other.

### 7.1 The oracle, and why it comes first

**The oracle is a slow, obviously-correct implementation whose only job is to be believed.** It scores
real deals through the rules and reports what actually happened. It is allowed to be thousands of
times slower than the model -- version_4's took about twenty seconds a measurement -- because it is
run against samples, not in a loop.

It is built **first**, before any table it would validate. The argument is version_4's three worst
bugs, all in the win-rate solver, all of which had **correct mathematics and wrong inputs**:

| bug | what it read | what it cost |
| --- | --- | --- |
| heels folded into the hand boundary | exact total, wrong position in §5.3's order | 0.4109 against the engine's 0.3871 |
| shows off the uniform-suit conditional | the flush rate of a random hand, not a played one | shows read 4.11 high |
| shows averaged across seats | one distribution where there are two | erased a real 0.15-point pone/dealer difference |

§1's goal 2 -- write the mathematics first -- would have caught none of these, because in every case
the mathematics was right. Only playing the hand and counting caught them.

**The failure the oracle prevents is not "a component is wrong", it is "nothing can say which
component is wrong."** version_4's references were themselves unvalidated, so debugging compared one
derived number against another and the disagreement did not say which side to fix. Nine tenths of the
time went there. An oracle is the one node in that graph with an independent warrant.

### 7.2 The mini game

version_4 could not check its solvers against exact answers at full size, so it built simplified games
to solve exhaustively -- but as a parallel `mini_pegging` package beside the real one, **which means
the thing being tested was never the thing that ships**. Here the number of ranks and suits are
parameters of the game (§3.1), and the mini game is the same kernels at small settings.

Two consequences to design for rather than discover. It changes **every kernel signature and every
table shape**, so it is settled before code is written (§6.6). And profiling has to confirm the
parameterization does not slow the compiled path meaningfully -- which is the check that decides
whether the approach survives at all.

**A third, learned the expensive way: a small setting can remove a rule rather than shrink it.**
`MINI` has five ranks, so the largest card is worth five and four lays reach twenty against a limit
of thirty-one. No seat is ever stranded, the window it builds has **zero** `pass_to` and `reset_to`
edges, and every rule about being stuck -- the pass, the go, the reset, and the order they are
awarded in -- is exempt from any check that runs only there. That is not a smaller game, it is a
different one, and the failure this section warns about arrives through the *parameterised* path
just as readily as through version_4's parallel package. §7.4 records what it cost: a mis-ordered go
worth 0.13 of win probability at the corner, invisible to every mini test.

**`NARROW` is the answer and it has to be used, not merely to exist.** Thirteen ranks so the count
clears `limit - court`, two suits so the deck stays at twenty-six: the window is the standard one --
the same 42,545 nodes, the same 18,552 leaves with a stranded holding, because the window reads
ranks and the count and not suits -- while the hand classes fall from 962,988 to 115,258, which is
where the solving cost lives. It existed as a local constant in one test module for the window's
*shape* and reached no model-level check, so the ordering bug passed through it untouched. It now
sits in `rules/size.py`, and anything about the play's order is tested there as well as at `MINI`.

**The general rule this suggests**: for each rule of the game, ask which small size exercises it.
A size that cannot reach a rule is not covering it, and a test suite that runs only there will
report a coverage it does not have.

**And the opposite rule, which the sweep's tests needed: pick the smallest size that reaches the
claim, and no larger.** §8's tests are structural -- the visiting order, which two cells one solve
writes, what a partial surface says it holds, what the stopping rule reports -- so the game beneath
them only has to be a legal one. They ran at `MINI` and took **49.5 s for three boards**, which is
where the suite's wall clock was going.

**The cost was not the solve, which is why turning the rounds down had not helped.** `rounds=2,
iterations=6` is already as small as it goes; a profile put the time in `tail.walk`,
`tail.outcomes` and `boundary.compress`, called 843,750 times a board. That is the **boundary**,
which enumerates a seat's keeps against its opponent's -- so it scales with the *hand*, and neither
the round count nor the iteration count touches it.

Two shrinks that look equivalent and are not. Dropping the **target** buys nothing: the lattice is
an array and a sweep of the top diagonals solves the same three boards whatever the target is.
Dropping the **hand** is the whole effect, because it is what the boundary enumerates:

| size | deck | hand classes | one sweep of three boards |
| --- | --- | --- | --- |
| `MINI`, six dealt and four kept | 20 | 2,080 | 49.5 s |
| `TINY`, four dealt and two kept | 20 | 330 | **1.0 s** |

`rules/size.py` carries `TINY` for this. Two modules moved to it, and both are cases where the
claim never needed the larger game:

| module | before | after |
| --- | --- | --- |
| `test_surface.py`, §8's sweep | over half an hour under load | **9.4 s** |
| `test_loop.py`, the board loop's checkpointing | 229 s | **38.7 s** |

`test_loop` is the more careful of the two, because only *part* of it moved. The board-loop tests --
resume equality, the refusal to resume across a changed lattice, the round's recorded budget, and
§5.9's settled rule -- are bookkeeping and now run at `TINY`. The discard-loop tests above them are
not: they are about damping and near-indifference, which are claims about a game, and they stay at
`MINI`. One module, two sizes, and the reason written where the second one is imported.

§5.9's settled rule is the interesting one to have moved, since it is the least obviously
structural. It is safe because it asserts its own premise -- `raw[1] > damped[1]`, "the schedule is
not damping, so this test proves nothing" -- so a game too small to exhibit the effect fails the
test rather than passing it vacuously. That is the property to look for before moving a test down a
size, and the one the rule above warns is usually missing.

`TINY` is not a game to measure anything in -- two-card keeps cannot make a run, and like `MINI` the
deck cannot reach a go -- which is exactly the trap the rule above names, so it is confined to tests
whose claims are about bookkeeping.

**Measured, on the play kernel: it costs 5.7%, and the approach survives.** One million played hands,
seven repeats, best-of, run-to-run spread 1.2 to 2.2%:

| the size reaches the kernel as | per hand | cost |
| --- | --- | --- |
| an array, which is what version_5 ships | 1.469 us | **+5.7%** |
| four scalar arguments | 1.391 us | +0.1% |
| literals baked into the source | 1.389 us | -- |

**The cost is not where it looks like it should be.** The natural worry is the loss of compile-time
constants -- a literal limit lets the compiler fold and specialise where a runtime one cannot -- and
that turns out to be worth **0.1%**: numba folds a runtime scalar essentially as well as a literal.
The whole 5.7% is **array loads**, because the size is re-read from the array on each use rather than
held in a register.

Which means the residual lever, if one is ever wanted, is hoisting the values into locals at kernel
entry rather than abandoning the parameterization. Measured at roughly 2%, against a run-to-run
spread of 8% on that experiment -- **an effect smaller than the noise it was measured against**, so
it is recorded as unresolved rather than as a saving. It is not worth taking now: §8 needs a factor
of four to eight and this is a tax of one part in eighteen.

It is also the natural home for the flush and nobs bugs. Both are suit-selection errors, and a suit
count that can be dialled down to two or three makes them **exhaustively checkable rather than
statistically detectable** -- which matters, because a conditioning error of the size version_4 shipped
hides comfortably inside sampling noise.

### 7.3 What each component is checked against

Every component gets a named authority. Where two components check each other and neither has one,
that is the version_4 failure repeating.

| component | authority | method |
| --- | --- | --- |
| the rules engine | the rules | exhaustive enumeration at mini-game sizes; hand-worked cases at full size |
| the constants and tables | the oracle | exact at mini-game sizes, sampled at full size |
| a solver's **value** | its own play, through the rules | §7.4 |
| a solver's **optimality** | best response | `epsilon` (§4.4) |
| a served policy's **reach** | itself | coverage counters (§6.1) |
| relative strength | other version_5 models | the ladder (§9) |
| the sweep's surface | itself | monotonicity and antisymmetry (§8.5) |
| a solve's internals | conservation | invariants asserted in tests, not at runtime -- see below |

**Conservation invariants are cheap and belong in the test suite**, not in the solve's hot path.
The case for them is version_4's reach bug: the counterfactual reach probabilities through the head
tree summed to **1.062** rather than 1, because mass blocked at a node was sent to two successors
that were the same node. A one-line assertion over a quantity that must sum to one caught a real
double-count.

Two things about how it was found are worth keeping. The discrepancy was **exactly** 2x on the
affected leaves, and an exact ratio points at a structural error where a ragged one points at an
approximation -- worth checking which kind a discrepancy is before theorising. And it took two wrong
hypotheses before **tracing a single deal** settled it, which was cheaper than reasoning about the
aggregate and would have been cheaper still first.

### 7.4 Does the model's own number match what it scores

The check version_4 arrived at late and should have had throughout: **take the model's reported value
at a board, play games from that board under the model's own strategies, and compare the empirical
win rate to what the model claimed.** A disagreement is unambiguous -- one of the two is wrong and
the rules decide which.

Two regimes, and they test different things:

* **Where a hand ends the game**, near the target, the check is direct and cheap. One hand, played
  through the rules, is a `0` or a `1`, and the average over enough deals is the board's value with
  nothing else in the way. This is what caught the heels bug.
* **Deeper in the lattice** the check involves the whole game, so it tests the *composition* -- the
  board's own solve plus every successor value it read. That is weaker as a localiser and stronger
  as an end-to-end statement, and it is the natural regression test for a completed sweep.

**It validates the value, not the optimality.** A model can report its own value correctly and still
be exploitable, so this check and `epsilon` are complementary rather than redundant: this one says
"the model knows what its strategy is worth", `epsilon` says "the strategy is worth having".

The same instrument serves the EV model with points in place of win probability, which is what makes
it worth building once (§5.1).

**Built at M12, and it reports term by term rather than in aggregate.** The discard prices four
independent terms (§5.4), so the audit compares four -- because one number would say the model
disagrees with itself without saying where, and §7.4's whole argument for the near-target regime is
that a check which localises beats one that composes. It earned that on the first run, over 6,000
mini-size hands with the model playing itself:

| term | model said | rules paid | gap | owns it |
| --- | --- | --- | --- | --- |
| hand | 12.49 | 12.72 | **-0.23** | the show table conditions on the keep, not the hand (§6.3) |
| crib | 8.68 | 7.90 | **+0.78** | the opponent's throw enters only as a marginal (§10.1) |
| heels | 0.00 | 0.00 | 0.00 | no jack in a five-rank deck; the rule applies vacuously |
| play | 2.13 | 1.55 | **+0.58** | see below -- a wiring error, then the keep prior |

**The first run found a real bug, which is the point of the instrument.** The `play` gap was 1.974
against 1.134 because the head's leaves were valued at **zero** -- M10 was accepted on `epsilon`
falling and the DAG being linearized, and a head solved against a zero leaf satisfies both while
solving a different game. The model was reporting the window's four plies where the hand pays eight.
Wiring §5.5's continuation into the leaf (`tail.boundary`) is M12 work that M10's acceptance did not
ask for and §7.4 did.

**What remains is attributable, and the attribution is an experiment rather than an argument.**
Change only the *villain's* discard -- the hero's model untouched -- and the crib gap swings from
**+0.776 to -0.654**, 1.43 points, while the hand gap does not move by so much as a thousandth. That
is §10.1's marginalization being the thing that owns the crib term, demonstrated rather than
asserted, and it is the first time this project has priced it.

**A later audit of the served bot found two more, and one of them moved this table.** Serving the
head's average strategy by **argmax** rather than sampling it is §9.1's forbidden thing -- the rung
and its metric become two different objects, because `epsilon` is measured against the mixture and
the argmax is a different policy. Fixing it closed the `play` gap by 0.16 on its own, from 0.74 to
0.58, which is the size of the disagreement that serving alone was causing. The other was a stream
leak: `Tabular.act` drew from the **compiled global stream that `dealing.shuffle` deals from**, so a
served policy's decisions advanced the dealer and the next hand came out different. Two runs
differing only in how the *opponent* plays then got different cards, silently unpairing any
comparison built on holding the deal fixed (§9.2). Both are the same shape of fault: a served policy
reaching for something that is not its own.

**Run at the corner, this check failed by 50 standard errors, and bisecting it found the prior.**
`W(120, 120)` reported 0.408893 at the standard size while the model's own served policies, playing
each other through the rules over 100,000 hands, won 0.3321 for the pone. The mini size disagreed
too and **in the opposite direction** -- 0.294892 claimed against 0.3524 played -- which is the fact
that killed every "a constant is folded in the wrong place" explanation at once.

Four such explanations were tested and all four are wrong, which is worth recording because each
looked strong:

| hypothesis | why it fails |
| --- | --- |
| the discard is served as a best response, not §5.9's average | mixing over rounds recovers 0.0025 of 0.0768 |
| heels in the wrong position (§2.4's version_4 bug, whose 0.4109 our 0.4089 resembles) | the mini deck has no jack, and the gap is unchanged |
| the crib missing from the leaf -- **a real defect**, `loop.py` is the only `leaf_for` caller and passes no `crib` | §5.3 scores the crib last and someone has already crossed; restoring it changes the answer bit-identically |
| `leaf_for`'s `idle` fallback, which reads the board's own unwritten lattice cell and yields 0.0 | undealable pairs carry 16.8% of the cells and 0.000000 of the mass |

**Then the same check applied layer by layer, working backwards, and every layer of the solver is
correct.** This is the shape §7.1 argues for: an instrument that localises beats one that composes.

| layer | instrument | result |
| --- | --- | --- |
| the leaf, per keep pair | `closing.exactly` against the rules | 12 of 12 exact |
| the rank axis the head consumes | `closing.drift`, 400 pairs | mean 0.0000, none above 0.01 |
| plies 5 to 8, resumed at a window leaf | brute force from live positions | 18 of 20 exact, the rest inside 1.3 sigma |
| plies 1 to 4, under the average strategy | brute force against the root block | mean 0.0010, all inside 2 sigma |

Plies 5 to 8 is the one that exercises `board.compose`, the join of the window's ladder to the
tail's, and it holds. So **conditional on a keep pair the model is right everywhere**, and the whole
error is the prior the leaves are averaged over. Averaging the identical root block under three
priors settles it:

| prior | value |
| --- | --- |
| the belief the head solved against -- what `W` reported | 0.2892 |
| the joint this round's own throws induce -- `BoardRound.against` | 0.3045 |
| **the true joint, enumerated from the deal** | **0.3391** |
| what the rules actually played | 0.3379 |

The true prior reproduces the rules to 0.0012, inside the sampling noise. So **at the mini size** the
gap is two stacked errors in the prior and nothing else: +0.0153 from reporting against a stale
belief, which `Head.value_under` now fixes, and +0.0346 from §10.1's independence.

**Replacing the prior with a sampled one closes the mini failure entirely, which is the
confirmation the decomposition above needed.** Solving the same board with `keeps_of` swapped for
the compiled sampler (§10.1) and nothing else changed:

| prior | `W` (belief) | `against` | what it scored | `against` - scored |
| --- | --- | --- | --- | --- |
| marginals times `surviving` | 0.2896 | 0.3041 | 0.3379 +/- 0.0021 | **-0.0338** |
| sampled | 0.3274 | 0.3292 | 0.3290 +/- 0.0021 | **+0.0002** |

The audit passes at this board for the first time: `against` is inside the measurement, and the
remaining -0.0015 on the belief side is §5.9's damping, which is what that column is for. Note the
two runs are different *models* and not two readings of one -- a better prior produces a different
solve and so a different policy, which is why what it scored moved as well.

**That explanation does not survive at the full size, and the contrast is the finding.** The same
three priors at `(120, 120)` on the standard deck, with the joint sampled over 100 million deals:

| prior | value |
| --- | --- |
| the belief the head solved against | 0.4081 |
| the joint the round's throws induce | 0.4069 |
| the sampled truth | 0.4080 |

That table **re-weights an existing head, and re-weighting is the wrong experiment** -- it asks what
the old model's value would be under a better prior while holding its strategy fixed, and so cannot
see that a different prior produces a different solve and therefore a different policy. At the mini
size swapping the prior moved the claim *and* moved what the policy scored. Re-solving round zero at
the standard size with the joint sampled instead, and auditing that model against 100,000 hands of
its own play:

| | value | minus what it scored |
| --- | --- | --- |
| `W`, against the deal prior it solved with | 0.477455 | +0.126835 |
| `against`, analytic joint of its own throws | 0.420266 | +0.069646 |
| `against`, sampled joint of its own throws | 0.415254 | **+0.064634**, 42.8 sigma |
| what it scored | 0.350620 +/- 0.003018 | |

So the prior is worth **0.0050 here, not the 0.0012 re-weighting suggested** -- four times more, and
still only **7%** of the gap. **The prior owns the mini failure and a fourteenth of the standard
one**, and the rest was a second defect, ten times larger, present at the full size and absent from
the small game.

#### What the second defect was

Found by drawing games independently rather than by inspecting positions. Ten million of them at
`(120, 120)`, binned by what the head predicted for the cell they came from:

| | predicted | realised | gap |
| --- | --- | --- | --- |
| bottom bin, 4.0M games | 0.0049 | 0.0056 | -0.0007 |
| 0.50 to 0.55 | 0.5260 | 0.4041 | +0.1219 |
| 0.90 to 0.95, 3.6M games | 0.9181 | 0.6486 | +0.2695 |
| top bin | 0.9550 | 0.5622 | +0.3929 |
| **overall** | **0.47784** | **0.34372** | **+0.13412** |

Chi-squared 5,146,290 on 20 bins. **Exact where it predicts a loss and worse the more confidently it
predicts a win** -- a shape that is worth more than the aggregate, because it says the error only
ever credits the pone a win it does not get.

**A continuation resumed at a stranded seat awarded the pending go out of order.** `jit.play.lay`
ends by passing the turn or closing the series, so a line walked from the opening always asks a seat
that can act. `tail.resume` takes the turn from a window node instead, and `window.build` models a
stuck seat with a `pass_to` or `reset_to` **edge** rather than by moving the turn -- so a resumed
continuation could begin with that invariant broken, and the go owed to the seat that laid last was
recorded *after* whatever the continuation scored next. The totals were right either way. The
**order** was not, and the order is the whole of §5.6: at a board where one point wins, it decides
the hand. `jit.play.settle` now restores the invariant before anything is decided, and
`tail.resolve` calls it each step.

Measured at the window's leaves, comparing the continuation against the rules from the same
position:

| | before | after |
| --- | --- | --- |
| leaves where the acting seat can play | mean -0.0012 | mean -0.0012 |
| leaves where it is **stranded** | mean **+0.7893**, 14 of 14 wrong | mean +0.0003, 0 of 14 |

and the same ten million games again: **predicted 0.33664, realised 0.33660, gap +0.00005,
chi-squared 10 on 20 bins**, every bin inside noise. The model moved to where the rules already
were.

#### Why every earlier check missed it

* **`MINI` cannot reach a go at all** -- zero `pass_to` or `reset_to` edges, zero leaves with a
  stranded holding -- so the entire rule was exempt from every test that ran only there. §7.2 states
  the principle; this is the case where the small game did not merely shrink the deck, it removed a
  rule. `NARROW` now exists in `rules/size.py` for it, and §5.6's ordering is tested there.
* **The plies 5 to 8 check filtered the failing positions out.** It required the located node's turn
  to match the rules', which is false exactly when the seat is stranded -- a guard added to fix a
  false alarm, which then excluded the real one. Inverting it turned 46 clean positions into 46
  clean and 14 uniformly wrong.
* **`by_the_rules` compares totals**, and this bug preserved them. An oracle for *order* --
  `crossed_by_the_rules` -- had to be written before a test could fail on it.
* **`epsilon` cannot see it**, for the same reason it cannot see a wrong prior: it best-responds
  inside the head, against the head's own leaves. It sat at 0.001 throughout.

**Neither is visible to `epsilon`,** and that is the lesson rather than the arithmetic.
`epsilon_pegging` best-responds *inside* the head against the same prior the head was solved with,
so a wrong prior is invisible to it by construction -- it sat at 0.001 while the value was 0.077
away from what the model scores. §4.5 says every comparative claim names its row; this says a
convergence claim has to name its opponent. A value is only a win probability against the opponent
it was averaged over, and §5.7's induction writes these into the lattice for every board below.

### 7.5 Sampling, and the bug class it hosted

Sampling belongs in this section rather than in §6 because it is where version_4's worst bugs entered,
and they entered as **conditioning** errors rather than as coding errors.

The discard sampler was suit-blind, so the shows were priced against the flush rate of a *random*
four-card holding rather than of a *played* one -- and those differ by a factor of four and a half,
because a played discard keeps four of a suit **7.00%** of the time against **1.5625%** for a uniform
distinct-ranked one, and a flush is worth over four points. **Nobs is suit-selected in exactly the
same way and was never fixed**, which is where roughly +0.064 of the remaining error sits.

**The condition on that baseline is not decoration**, and building M1's oracle caught this document
quoting it without one. `1.5625%` is `4 / 4^4`: the chance that four cards of *distinct ranks* all
draw the same suit, which is the right denominator when the keep class is a rank multiset with a
flush bit beside it (§6.3), because that class only asks the question of distinct-ranked holdings.
Over *every* four-card subset of the deck the figure is **1.06%**, because holdings with a repeated
rank sit in the denominator and can never be flushes. Both are correct answers to different
questions, and swapping them is §7.7's mistake in miniature -- a true number carried without the
condition that makes it true.

The proposal is priors where each four-card combination carries a flush bit and sampling runs on
`(ranks, is_flush)` -- §6.3 gives the class sizes, and notes that the same argument extends to nobs at
a cost of 950 more classes. Two things this section owns rather than §6: that the sampler and the
class it samples into are validated **together**, since a correct class sampled from a wrong
distribution reproduces the version_4 bug exactly; and that the mini game is what makes it checkable,
because at two or three suits the conditional distributions can be enumerated rather than estimated.

**A fixed seed makes a fluctuation look like a finding, and M15 lost most of a day to it.** §7.4's
audit at `(120, 120)` read the model **0.00083** below the rules. That number reproduced across five
separate measurements, survived a 28x reduction in `epsilon`, and was chased through three
hypotheses -- the tail policy, the in-window seam, the keep prior -- before anyone varied the deal
stream. Every one of those runs called `dealing.seed(11)`, so they were not five measurements. They
were one sample, scored five times.

Across six independent streams the gap runs from `-0.00053` to `+0.00068`, mean `-0.000048`, with a
spread of `0.000479` against a binomial standard error of `0.000490`. It was a **1.1 sigma draw**,
and its stability was an artifact of the seed rather than evidence of anything.

Three rules follow, and they are cheap:

* **Reproducibility and replication are different things, and a seed buys only the first.** §8.6 wants
  a board to re-solve bit-identically, which needs a fixed seed; a *claim* about a number needs
  several. Vary the stream before believing an effect, not after failing to explain it.
* **Report the error bar beside the number.** The gap was quoted for a page before it was compared
  with `sqrt(p(1-p)/N)` -- which it sat comfortably inside the whole time.
* **Pair the comparison when the sampling noise is the thing in the way.** Weighting both sides by
  the deals a run actually drew removes the deal noise and leaves the error being looked for: the
  paired figure here is `-0.000022 +/- 0.000113`, two decimal places sharper than the raw one for no
  extra hands. But a paired statistic built from the *run's own* empirical distribution cannot then
  be used to judge the distribution the model assumed -- doing that read a correlation as a
  correction, and briefly convicted a prior that is exact to `1e-18`.

The through-line with the conditioning bugs above is the same: the arithmetic was never wrong. What
was wrong was a number carried without the condition that made it meaningful -- there a denominator,
here an error bar.

### 7.6 Which version_4 tests carry

* **Rules and general cribbage facts carry directly.** They test the rules, which have not changed, and
  they are the cheapest thing in the suite to port.
* **Tests of class behaviour mostly do not.** They assert the shape of version_4's objects, and §6
  changes those deliberately.
* **Tests that encode a measured number as an expectation need re-deriving**, per §1.1. A test
  asserting version_4's `W` at a board is asserting version_4's arithmetic.
* **Tests whose stated justification is wrong get fixed rather than ported.** version_4 had one and
  it is the worked example (§7.7): an assertion that a game started at a total of 239 ends in a
  single hand, justified by an argument that does not support it. It has since been narrowed to
  (120, 120), where the rules do guarantee it, with its docstring saying why the other two boards
  are deliberately not asserted -- which is the shape a fix of this kind takes, since otherwise
  someone later "completes" the test by adding them back.

### 7.7 Checking the warrant, not only the claim

**A claim's warrant is worth checking separately from whether the claim is true**, because a true
claim resting on the wrong warrant still propagates. §4.8 defines the two piles; this is the habit
that keeps them apart.

The version_4 case that shows why. The corner measurement rested on "a game started at a total of 239
or above is exactly one hand", justified by the measured kernel's smallest total gain being two. Two
is not a rule: pegging always awards at least one point, but both hands and the crib can score zero,
so the structural minimum is one (§3.4). At `(120, 120)` the claim survives on the rules alone -- a
hand awards a point and whichever seat takes it crosses -- but at `(119, 120)` and `(120, 119)` a
one-point hand landing on the seat that needs two would leave the game alive. The kernel puts that at
mass 1.5e-07 and it has never been observed, so **every number involved was correct**.

What makes it worth recording is the blast radius of the reasoning rather than of the error. The
unjustified step propagated into a design claim, into the design of the corner measurement itself, and
into a test that asserted the one-hand property at a board where the rules do not guarantee it -- and
**none of the three would ever have failed**. Tests catch wrong answers; they do not catch right
answers held for wrong reasons.

A cheap habit that would have caught it: **when a bound comes from sampling, ask what the structural
bound is and record both.** If they differ, the sampled one is a measurement and gets cited as such.
version_4 has other sampled bounds standing in structural positions -- the four-ply ordering reach and
the histogram caps among them -- and they should be audited the same way.

## 8. The state sweep

§5 solves one board; this is the job that solves all of them, and it is the longest-running thing in
the project by a wide margin. **14,641 boards across 241 diagonals**, and version_4 took 990 s on one
of them without converging.

That arithmetic is the section's whole context:

| workers | the full lattice, at version_4's speed |
| --- | --- |
| 1 | 168 days |
| 3 (what 36 GB fits) | **56 days** |
| 8 | 21 days |
| 16 | 10.5 days |

and those are **floors**, because 990 s bought a board that had not met its tolerance (§5.9). Getting
the full lattice under two weeks on the same three workers needs a **4x** improvement; under a week,
**8x**. §1's acceptance criterion is this table, and §6 is where the improvement has to come from.

> **Superseded, and the floors were the reason.** §6 delivered rather more than 4x -- the leaf pass
> from 2.62 h to 61 s, the discard stage from 21.1 h to minutes, CFR from 4.04 to 2.09 s an
> iteration -- and the full lattice still prices at **4,563 days**, because 990 s was never the cost
> of a *converged* board and the round count was the missing factor, not the round cost. §16.3 has
> the measurement and §8.7 the scope that replaces this table: an endgame band grown against the
> ladder, not a lattice made affordable. The table is kept because the reasoning above it is still
> how the section is structured, and because a floor that was honestly labelled and still off by
> 80x is worth leaving visible.

### 8.1 The order

Descending `s_h + s_v`, which is §5.7's induction and not a scheduling choice. It is what makes every
successor's value a constant rather than an estimate, and it rests on a rule -- every hand awards at
least one point (§3.4) -- rather than on a measurement (§4.8).

### 8.2 Parallelism

**Boards on one anti-diagonal are independent of each other.** No board on a diagonal is a successor
of another, because a successor has a strictly larger total, so they can all read the same `W` and
none needs another's answer. That, rather than anything about the hardware, is what licenses solving
them together.

The diagonals are narrow at the corner where the sweep starts -- widths 1, 2, 3, ... -- and widen to
121 boards at `s_h + s_v = 120`. That looks like a parallelism problem and is not one: **only six
boards in the entire lattice sit on a diagonal narrower than three**, 0.04% of the work. The
constraint on worker count is memory (§6.8), not the shape of the lattice.

Each diagonal reads a snapshot of `W` taken before it starts, which is what makes a parallel run give
bit-identical answers to a serial one rather than merely similar ones.

### 8.3 Checkpoint and resume

**A multi-day job that cannot resume is a multi-day job that never finishes**, and a laptop that
sleeps is the common case rather than the exceptional one. At 56 days the run will be interrupted
many times, so resume is a correctness feature and not a convenience.

What a checkpoint contains is set by §6.7's rule -- enough to resume, not merely enough to read:

* the `W` surface as far as it has been written, which is the array the boards below will read;
* which boards are done, so they are not re-solved;
* each board's **policy**, or the sweep produces a value surface and nothing playable (§11);
* the provenance §6.7 requires, including the digest of the tree the policies are keyed against.

version_4 shipped a shelf of solved policies **with no values in it**, which could not be resumed
from at all: the boards below would have read their successors out of the stale artifact, and nothing
downstream would have noticed. A board that cannot supply its own `W` is a board that has to be
solved again.

### 8.4 Failure modes

**A worker dying should cost its board, not its diagonal.** The dangerous state is a partially
completed diagonal, because every board below it reads successors that were never written -- and
reads them silently, from whatever the surface held before.

So a diagonal is either complete or not started, as far as the boards below are concerned. A run that
stops mid-diagonal resumes by re-solving that diagonal's unfinished boards, and a run that is
*limited* by a board count has to be told that cutting a diagonal in half is not a safe place to
stop.

### 8.5 Validating a partial surface

* **Monotonicity.** `W` must rise in the hero's score and fall in the villain's. A value written into
  the wrong cell barely changes any number -- so nothing about the *values* looks wrong -- but it
  breaks the ordering immediately. Cheap enough to run on every checkpoint rather than at the end,
  which matters when the end is eight weeks away. Masked to the cells actually written, or a partial
  surface's zeros read as a violation of everything.

**Antisymmetry is not the second check, and M15 corrected this entry.** §4.3's identity pairs
`W(h, v, seat)` with `W(v, h, other(seat))`, and those are **the same position seen from its two
sides** -- one hand, one Nash equilibrium, two players whose win probabilities sum to one because
exactly one of them wins (§3.4). That is precisely why §4.3 reduces 29,282 states to 14,641 solves:
a solve at position `(pone p, dealer d)` writes `values[p, d, PONE] = V` and
`values[d, p, DEALER] = 1 - V` together.

So on a surface built that way the check computes `V + (1 - V)` and returns zero **however wrong the
solve was**. A check that cannot fail is worse than no check, because a clean number reads as
evidence. version_4 could use it -- §6.2 records it holding 2e-14 -- because version_4 filled the two
planes from independent solves, which is the 2x version_5 declines.

What is genuinely unconstrained is the pair with no identity: `values[p, d, PONE]` and
`values[p, d, DEALER]` come from *different* solves and are related by nothing, because the dealer
holds the crib and being the dealer at a score is worth more than being the pone at it.

**Monotonicity is reported rather than required, and that is a statement about the boards and not
about the check.** It has been run twice and been inconclusive both times, for the same reason each
time: the worst violation it finds is smaller than the round-to-round movement of the values it is
comparing. At `MINI` it reported 0.0118 at `(120, 119)` while those boards' own values were moving
0.012 to 0.014 a round. A check cannot separate a misplaced write from an unconverged neighbour when
the neighbours are still moving by more than the violation.

And the boards where the sweep starts are the worst case for it. At the corner both seats need one
point, so `W` is close to a step function of "does this hand score at all" -- §5.9's loop runs
fifteen rounds there with the discard still turning over 10% of its classes and `W - against` at
1e-3 (§8.6). **Gating M15 on monotonicity would therefore be gating it on convergence at the boards
least able to supply it**, which is a different milestone. It stays live, it is cheap, it runs on
every checkpoint, and its number is recorded with the spread of the boards it judged beside it --
so a violation that is large *relative to that spread* is still the signal it was built to be. What
it does not do is decide whether the band shipped.

Two checks replace it, and neither is free in the way antisymmetry appeared to be:

* **Determinism** (§8.6) -- a sampled board re-solves bit-identically. This is what catches a
  resumed surface being a mixture of runs.
* **§7.4's audit at the corner** -- play hands from a solved board under the model's own strategies
  and compare the empirical win rate to what the board claimed. Near the target a hand usually ends
  the game, so this is the "direct and cheap" regime §7.4 describes, and it is the check that caught
  the zero-leaf bug at M12. It is the real replacement: it tests the value against the rules rather
  than against another cell of the same computation.

### 8.6 Determinism and observability

**A board should re-solve bit-identically.** Without that a resumed surface is a mixture of runs and a
bug found in it cannot be reproduced -- a mild problem at three boards and a serious one at 14,641.
§8.2's per-diagonal snapshot is part of this: it is what makes the parallel and serial answers the
same rather than merely close.

**Keep enough per-board record to answer afterwards which boards converged and which hit the round
cap.** version_4 could not: its workers discarded the per-round movement trace and returned only a
value and a round count, so after the fact there was no way to tell a converged board from a capped
one without re-solving it. At minimum a board should record its exit `epsilon`, its round count, and
why it stopped.

**What a board stops on is the value it writes, not the head's exploitability.** `surface.Solved.met`
asked `epsilon_h <= tol and epsilon_v <= tol` -- §4.4's bar, and the wrong one at this level.
`epsilon` is one round's CFR gap: it says the *play* best-responded to the belief it was handed, and
at `(120, 120)` it is already 0.0019 at round 0 while the discard is turning over 72% of its classes
and the crib is moving by 0.4 points. Every board would have reported converged on its first round.

The bar is instead the **range of `against` over the last `patience` rounds**, which is §5.7's number
-- the one that goes into the lattice and therefore the one whose movement bounds a successor's
error. A range and not a step, because a value alternating between two numbers has a small step every
other round and has not settled at all, which is §5.9's complaint about proxies in its sharpest form.
A round restored from a checkpoint written before `against` existed carries `nan`, which reads as
*not shown* rather than as a comparison against `nan` -- false for every operator, and so silently
either converged or capped depending on which way the comparison is written.

**The bar has a floor, and it was measured rather than assumed.** `against` is the solved play priced
against a *sampled* keep joint (§10.1), re-drawn each round with the round index as its seed, so a
bar below that sample's own spread could never be met at any round count. Holding the strategies and
the throws fixed and varying only the seed isolates it: at `MINI`, twelve seeds over 2.37e6 deals
give **sd 0.000208 and a spread of 0.000661**. A default of `1e-3` sits just above it -- tight, and
reachable.

**The first band says the rounds are the binding constraint, not the bar.** Three diagonals at `MINI`
solved to twelve rounds: all six boards hit the cap, with `against` still swinging 0.005 to 0.014
over their last three rounds while the belief's total variation fell monotonically to 0.0115. Since
the sampling floor is 0.00066, that movement is the outer loop and not the draw. The same run also
priced the two keep joints against one solved play: **0.348226 sampled against 0.301173 analytic**,
so §10.1's independence assumption is worth 0.047 of win probability at this size.

It also leaves §8.5's monotonicity check unresolved rather than passed: the worst violation is 0.0118
at `(120, 119)`, and the boards' own values move by 0.012 to 0.014 a round, so the check cannot yet
distinguish a misplaced write from an unconverged one. **A monotonicity check is only evidence at
boards that have settled**, which is a constraint on when to run it rather than a weakness in it.

### 8.7 Scope as a schedule, not a bet

Because the EV model is the fallback (§5.2), **a partial sweep is a usable product**: whatever the
sweep has reached is board-aware and the rest is EV-optimal. The sweep can therefore be stopped,
shipped, and resumed later, which is what turns 56 days from a risk into a schedule.

**This is now the scope rather than the contingency.** §16.3 records the measurement: a converged
board costs 7.5 hours and the full lattice 4,563 days. That is far outside any schedule, so the
project does not attempt it. **The deliverable is an endgame band, grown a diagonal at a time from
the corner, with the ladder deciding where it stops.**

**The band is a triangle, and it is not `rem <= 12`.** §1.2 and §2.2 both size the endgame as
`rem <= 12` -- 2,977 boards, 10.5% of hand boundaries -- but that is *points before someone wins*,
so it is an L down both edges and includes boards like `(0, 108)` where one player is about to win
and the other has nothing. §8.1's order descends `s_h + s_v` and delivers the corner triangle, where
**both** players are close; it reaches the far arms of the L only after 8,755 boards (§16.3). So the
band this project can afford is the one where crossing is contested by both seats, and the lopsided
endgame boards stay on the EV fallback however long the sweep runs. That is a real limit on the
product and not a scheduling detail: it should be stated wherever the endgame gain is claimed.

Three properties this rests on, all of them already established rather than assumed:

* **The order needs no change.** Descending `s_h + s_v` is forced by the induction and already
  begins at the corner, so growing a band and running the sweep are the same activity. There is no
  separate band-selection mechanism to build.
* **Stopping is already safe.** §8.3's checkpoint makes the boundary between solved and unsolved
  explicit, and §5.2's fallback makes it harmless. Stopping after any diagonal leaves a coherent
  model, not a truncated one.
* **The increments are affordable even though the whole is not.** The diagonal at total `T` holds
  `241 - T` boards, so the band starts very cheap and the cost of the next step is always known
  before it is taken:

| band | boards | at 12 rounds a board |
| --- | --- | --- |
| the corner alone | 1 | 0.3 days |
| first 5 diagonals | 15 | 4.7 days |
| **first 10 diagonals** | **55** | **17.1 days** |
| first 15 diagonals | 120 | 37.4 days |
| first 20 diagonals | 210 | 65.4 days |
| first 30 diagonals | 465 | 144.7 days |

**And what each band is worth is now known before it is solved**, which is the other half of
"grown against the ladder". §9.6's occupancy surface is a convolution of the hand's own award
distribution, so every threshold's share of hand boundaries is available today -- at 10.3 hours a
board (§16.3):

| threshold `T` | boards | days | visits a game | ceiling on the gain |
| --- | --- | --- | --- | --- |
| 240 (the corner) | 1 | 0.4 | 0.0015 | 0.0002 |
| 239 | 3 | 1.3 | 0.0045 | 0.0006 |
| 235 | 21 | 9.0 | 0.0312 | 0.0043 |
| **231** | **55** | **23.6** | **0.0810** | **0.0112** |
| 220 | 231 | 99 | 0.3225 | 0.045 |
| 200 | 861 | 370 | 0.996 | 0.137 |
| 180 | 1,891 | 812 | 1.749 | 0.241 |
| 150 | 4,186 | 1,797 | 2.887 | 0.399 |
| 0 (the lattice) | 14,641 | 6,285 | 9.093 | -- |

**The last column is an extrapolation, not a bound, and it rests on two things that are not
established.** It prices every visit at the corner's +0.13841 and sums over visits, so read it as
"the shape of the question" rather than as a number.

*It assumes the corner is the maximum.* What is measured is +0.13841 at `(120, 120)`; what follows
from §5.1 is that the gain is **zero at nil-nil**, since an affine `W` reproduces the EV solve.
Zero at one end does not make the corner the largest, and the surface is demonstrably not monotone
in `s_h + s_v`: at `(100, 120)` the gain is **exactly 0.0000 with zero discordant deals**, because
the dealer needs one point and takes it whatever either seat does. So the gain is large where the
objective diverges most from expected points *and* the position is still contested, zero along the
lopsided arms, and zero at the origin. `(119, 119)` and its neighbours are equally contested and
equally non-EV, and nobody has measured them.

*It sums per-visit gains, which do not add.* The right decomposition is over the **first** board of
the band a game reaches -- once play is there, the gap already contains every band board downstream
of it. Expected visits and probability-of-entry coincide near the corner (0.0015 either way) and
diverge inward: 1.749 visits a game at `T = 180` means many games enter twice, and summing counts
them twice. That inflates the column, which happens to be the safe direction, but for a reason that
has nothing to do with the bound it is standing in for.

**Both gaps close with the same measurement**, and it is the one the first diagonals exist to
supply: rate `band-239` and `band-231` at §9.6 and the per-visit gain is known at three thresholds
rather than one. Until then this column says only that the corner alone is worth nothing in a full
game and that a band has to be tens of diagonals wide before the question is even measurable.

What it does settle is the shape of the decision. The corner alone buys 0.0002 of win rate and is
unmeasurable in a full game; ten diagonals buy at most 0.011 for 24 days; the first band whose
occupancy reaches one visit a game is `T = 200`, and it costs a year. **So the question after M16 is
which threshold repays its compute, not whether any does**, and the answer turns entirely on the
decay this table cannot see.

**The stopping rule is a ladder measurement, not a compute budget.** §9.6 measures at a board, which
is what makes this decidable at all: a full-game ladder cannot resolve a thin region of the lattice,
and near the target a game is a single hand at 0.88 ms, so a diagonal's worth can be measured in
minutes after costing days. After each band, rate the board-aware rung against the EV model **on the
boards that band added**, and weight by §2.2's occupancy. version_4's corner figure -- `+0.098` win
rate per visit at `(120, 120)`, against 0.05% of hand boundaries -- is the first point on that curve
and already shows its shape: large per visit, negligible weighted. The question the sweep exists to
answer is where per-visit gain falls off faster than occupancy rises, and **that point is measured
from the band, not predicted before it**.

This is deliberately a diminishing-returns criterion rather than a coverage one. The triangle's own
occupancy is **not** §2.2's 10.5%, which belongs to the L and is therefore an overstatement of what
this band buys; the triangle's share has not been measured and is one of the first things the band
should report. If the first ten diagonals capture most of the per-visit gain, the rest is paid for
at a far worse rate and should not be bought merely because it was named. §15.2's risk -- that the
whole-game gain is under a point of win rate -- is then answered incrementally instead of after the
fact, and answered against a measured weight rather than a borrowed one.

No prioritization scheme is needed to make that work, because **the order is already the right one**.
Descending `s_h + s_v` is forced by the induction, and it happens to solve the endgame boards first --
exactly the boards where the fallback is worst. version_4 measured that directly: at the extreme
corner the board-aware model was worth **+0.098** win rate per visit over the score-free one.

Note this is *not* an occupancy argument, and occupancy would give the opposite answer: those boards
carry 0.05% of hand boundaries. The value is per visit and it is highest where the EV model is most
wrong, which is why a sweep that stops early still buys something worth having.

## 9. Ladder design

Carried from version_4's §11 largely unchanged, because it worked. Three things differ, and they all
follow from decisions made elsewhere in this document: the field contains only version_5's models
(§1.3), a rung is one merged bot rather than a policy plus a serving rule (§6.1), and the ladder
gains the ability to measure **at a board** rather than only from nil-nil (§9.6) -- which version_4
needed and did not have.

This section owns relative strength. It does **not** own correctness: §7 does, and §4.5's rows are
not interchangeable. version_3 conflated them and the separation is what keeps "better" meaningful.

### 9.1 The bot interface

**How a policy is served is part of the policy.** version_3's ladder took the argmax, which no
temperature can move, so a swept serving grid was inert on every row while the exploitability metric
was scoring the mixed policy -- the rung and its metric were two different objects. §6.1 merges them
into one bot for this reason among others.

**Every bot plays a mixed strategy.** Sampling from a distribution is the interface and a
deterministic bot is the degenerate case where that distribution is a point mass, not a separate kind
of thing with its own code path. Three consequences, all of them the point:

* version_3's argmax bug becomes structurally impossible -- there is no second path to a move. A bot
  exposes per-action values because the trainer needs them (§12), but values are numbers and play
  returns a card, so exposing values adds a way to *explain* a decision rather than a second way to
  make one;
* serving temperature, and any solved mixed strategy, actually reaches the table;
* a contested endgame that must mix to be unexploitable is expressible at all.

Every bot is seeded and reproducible: a stochastic bot that cannot replay a game is not debuggable.

**A blended rung is one bot, and it is named by its threshold.** §5.2's fallback means a rung can
be board-aware where the sweep reached and EV-optimal elsewhere. That is a single bot, not two
composed at the call site, and a ladder result for it is a statement about that blend and nothing
else.

Which makes naming load-bearing. A rung called "the board-aware model" gets **stronger as the sweep
advances**, so the same name covers several different bots and a rating table accumulated over weeks
silently mixes them -- the failure §9.4 forbids for the anchor, arriving through the back door. So a
rung is named by the region it actually solves:

```
band-231     board-aware for s_h + s_v >= 231, the EV model elsewhere
band-200     board-aware for s_h + s_v >= 200, the EV model elsewhere
```

Each is immutable by construction: `band-231` means the same thing forever, whatever the sweep does
afterwards. The family is also **nested and free** -- the sweep completes diagonals in descending
order, so every threshold it passes yields a new rung over the artifacts it has already written, and
the ladder gains a rung rather than moving one. The threshold, not a coverage percentage, is the
identity.

### 9.2 The unit of observation is a paired game

**A single game is mostly a coin flip about who dealt first.** version_3 measured it: one matchup came
out **55.1% with the first deal and 44.4% without**, a swing of more than ten points around an
overall 49.8%. A rating model fed raw games spends most of its evidence on that.

So the ladder plays **pairs**, and the pair -- never the individual game -- is the observation:

* **held fixed within a pair**: one pre-generated deck sequence consumed hand by hand, so the *k*-th
  hand of both games comes from identical cards. The games diverge in length once the scores do,
  which is expected; the shared prefix is where the variance reduction comes from;
* **swapped**: which bot deals the first hand, and nothing else;
* **drawn independently**: each bot keeps its own stochastic stream. Sharing a stream across a pair
  is not well defined -- different play sequences consume different amounts of randomness, so "the
  same stream" stops meaning anything at the first divergence, and a scheme that assumes otherwise
  silently reuses draws. Seed it, record it, and let it differ.

Both large noise sources are therefore *differenced away* rather than averaged down.

### 9.3 A split is not a draw

A pair is won 2-0, split 1-1, or lost 0-2, and **a split is one game won each** rather than a third
kind of result. It scores half, and the expected score over pairs is identically the win rate over
games, so the model is plain Bradley-Terry on the score and a rating difference means exactly one
thing: 400 Elo is a 0.90 expected win rate, read directly.

version_4 reversed an earlier decision here, having first modelled the split as a draw and fitted a
Rao-Kupper parameter for it. The error was upstream of the statistics: a split was never a draw.

**Do not feed the two games of a pair as separate observations.** They are negatively correlated by
construction, so treating them as independent throws away the pairing. A series contributes one
observation, weighted by the **empirical** variance of its own pair scores -- and that weighting is
not a detail. Two strong bots split most of their pairs, and a split carries no information about
which is better; assuming binomial variance would read 16,000 pairs as 16,000 coin flips of variance
0.25 when 13,498 of them scored exactly 0.5. On a real series that is the difference between LOS 0.97
and LOS 1.000.

### 9.4 Ratings, a LOS matrix, and a fixed anchor

The output is a rating per bot and a **likelihood-of-superiority** matrix: for each ordered pair, the
probability that one is genuinely stronger. That answers the question actually being asked -- "is this
change an improvement" is a probability, not a point estimate the reader has to convert -- and it
pools evidence across the whole field, so a new bot inherits information from every game its opponents
have already played.

**Zero stays uniform play, and new rungs rate above the old ones.** Re-pinning zero to whichever rung
is currently strongest would make each iteration's numbers incomparable with the last, which is the
one thing an anchor exists to prevent.

**A fixed rung must actually be frozen.** version_4 learned this concretely: a rung priced from a live
measurement file drags every rating fitted against it when that file is regenerated. An anchor rung is
a versioned artifact under §6.7's provenance rules, not a live computation.

### 9.5 Sizing

**How many pairs a claim needs is computed before the run, not discovered after it.** Splits cancel
out of both numerator and denominator, so only decisive pairs carry information. With `d` the split
rate and `delta` the edge, the expected statistic after `n` pairs is `delta * sqrt(n) / sqrt(1 - d)`:

| split rate `d` | edge `delta` | pairs | decisive |
| --- | --- | --- | --- |
| 0.30 | 0.02 | 4,735 | 3,314 |
| 0.50 | 0.02 | 3,382 | 1,691 |
| 0.50 | 0.01 | 13,528 | 6,764 |
| 0.70 | 0.01 | 8,117 | 2,435 |

Sizing for a run *likely* to clear a threshold rather than one whose expectation just reaches it costs
about **2.3x** the pairs at 80% power.

**Calibrate rather than trust.** `d` and `delta` are unknown until bots exist. version_4's calibration
found two things worth carrying: **self-play splits far more often than the formula assumes** -- 60%
for a random bot, 82% for a one-ply bot -- and **the formula needs a floor on decisive pairs**, because
at an 82% split rate it asked for about 20.

**A flat allocation wastes most of the budget.** version_4 ran 200 pairs on every matchup in a field
whose gaps differed by three orders of magnitude; the formula wanted 22 for one of them.

### 9.6 Measuring at a board, not only from nil-nil

**New in version_5, and it is not optional.** A full-game ladder cannot resolve a claim about a thin
region of the lattice at *any* pair count, because the region is almost never visited: a game passes
about 9.0 hand boundaries, and the top three boards hold 0.05% of them, so one game in roughly 215
touches the corner at all. version_4's first attempt at measuring its board-aware rung was
unmeasurable for exactly this reason, and had to be redesigned.

The fix is to **start a game at a board**. The driver takes an opening score, and the comparison holds
the deck and the seat fixed while swapping only the policy in that seat, against a fixed opponent --
§9.2's differencing applied to a board instead of to a game.

Near the target this is exact and cheap, because a game started at a total of 239 or above is a single
hand (§3.4, with §7.7's caveat on where that is a rule and where it is a measurement): one hand played
through the rules is a 0 or a 1, and 240,000 of them ran at 0.88 ms each. That measurement is what
produced version_4's +0.098 figure, with 28.5% of pairs discordant and LOS 1.0000.

It also came with an unplanned validity check worth institutionalising: **the control pooled to
0.4997 over six cells where symmetry demands exactly 0.5.** Running a policy against itself across a
symmetric set of boards should return one half, and it is the cheapest available statement that the
harness is unbiased.

**The symmetry has to cover the seat, and the first version of this control did not.** A set of
boards closed under swapping the two scores is not a symmetric set: seat one player as the pone
throughout and the pone/dealer gap survives the pooling. At `(120, 120)` that gap is the difference
between 0.33 and 0.67, and the control duly reported a catastrophically biased harness -- which was
cribbage, not the driver. What is symmetric is a *configuration*: each trial plays `(p, d)` with the
first player dealing and `(d, p)` with the second, which are one game with the players relabelled.
Pooled, that is a half by construction whatever the board is worth to either seat.

**Run it with a deterministic rung and the check stops being statistical.** Two arms that are exact
mirrors give exactly 0.5 with no sampling error at all, so any asymmetry in the driver or the
seating join shows on the first trial rather than after ten thousand. version_5 measures
**0.5000 at every diagonal** for a deterministic rung, and 0.4993 +/- 0.0056 for the EV model.

**Reproduced, and larger.** The board-aware corner model against the EV model at `(120, 120)`,
40,000 paired deals a seat, with the EV model held fixed opposite in both arms:

| seat | edge | +/- | discordant | LOS |
| --- | --- | --- | --- | --- |
| pone | +0.13095 | 0.00284 | 34.1% | 1.0000 |
| dealer | +0.14588 | 0.00259 | 28.9% | 1.0000 |
| **pooled** | **+0.13841** | 0.00192 | | |

against version_4's **+0.098** at 28.5% discordant. The discordant rates agree, so this is the same
measurement rather than a different one; the most likely source of the extra 0.04 is §7.4's ordering
fix, which was worth 0.13 of win probability *at this board* and which version_4 did not have.

The equilibrium value makes the EV model's error concrete. EV against EV, the pone takes **0.3760**
where the solved value is `W(120, 120, PONE) = 0.3311` -- so the EV dealer hands over 4.5 points of
win probability it should not. The board-aware pone, facing that same dealer, takes **0.5070**,
well above its own equilibrium share, because it is best-responding to a weak opponent rather than
to an equal one.

#### Occupancy: convolve the hand, do not simulate the walk

**A per-visit edge is worth nothing if the visit does not happen**, so the conversion from one to the
other is the number §16.3's second decision point turns on. It does not need simulating. The per-hand
joint award `h(dp, dd)` can be measured once and propagated:

  * the EV model **reads no board** (§5.2), so `h` is the same everywhere -- this prices the
    *fallback's* occupancy, which is exactly the distribution of boards a game visits;
  * every hand awards at least one point (§3.4), so the total strictly increases and a game visits
    any cell **at most once** -- the reach probability is then the plain sum of the per-step
    probabilities, with no double counting to remove;
  * a hand's awards are cut short only by a crossing, and a hand that crosses ends the game, so the
    untruncated `h` is right for every transition that propagates and the rest simply absorb.

**The deal alternates, so a step is not a self-convolution.** The dealer of one hand is the pone of
the next, so `(p, d)` becomes `(d + dd, p + dp)`: a convolution composed with a **transpose**.
Getting that wrong yields a plausible, symmetric, wrong answer, and it is §4.3's seat/role confusion
in a new place. Awards of `target` or more collapse to one cell without loss, because they cross
from any board.

| region | by convolution | by 40,000 games |
| --- | --- | --- |
| `(120, 120)` exactly | 0.00149 | 0.00170 +/- 0.00021 |
| `s_h + s_v >= 239` | 0.00446 | 0.00483 +/- 0.00035 |
| `s_h + s_v >= 231` | **0.08103** | **0.08095** |
| `s_h + s_v >= 200` | 0.9958 | 0.9904 |
| hand boundaries a game | **9.093** | 9.08 |

One second against 105, every one of the 14,641 cells rather than the ones a sample happened to
reach, and version_4's "0.05% of boundaries, about one game in 215" confirmed independently at
0.053% and one in 224. **It is not exact**: the propagation is, but `h` is sampled from 400,000
hands and that error reaches every cell. What it removes is the error of the *walk*, and it spends
one sample on the whole lattice instead of spreading a game sample thinly across it.

The kernel is worth reading on its own: **10.114 points a hand to the pone and 16.246 to the
dealer, 26.360 together** -- the rule of 26, with a 6.13-point differential against the 6.07
measured from two million self-played hands by a different route. And `P(a hand awards nothing to
either seat)` is `0.00e+00` over 400,000 hands, which makes §3.4 measured rather than assumed.

**What it means for the corner.** One game in 672 passes through `(120, 120)`, so +0.13841 per visit
is **+0.000235 a game** from that board alone -- and head to head from nil-nil, `band-240` against
`ev` is 0.4959 +/- 0.0011 over 20,000 pairs, which is exactly the null this predicts. §15.2's risk
is not hypothetical: the per-visit gain is large, the occupancy is brutal, and only the band's
*aggregate* occupancy can close the gap. `s_h + s_v >= 231` is reached by 8.1% of games, which is
where a band starts to be worth measuring at all.

### 9.7 The reference field

The field spans the range the project can reach, weakest first, so that a new rung's rating says how
far above uniform play it sits rather than how it compares to whatever was best last week. The rungs
version_5 needs at minimum:

* **uniform play**, which anchors zero;
* **a simple heuristic**, which catches a bot that is broken rather than merely weak;
* **the EV model**, which is both a rung and §5.2's fallback;
* **the threshold family** -- `band-T` for whichever thresholds the sweep has reached, each a
  fixed rung (§9.1). Their spacing on the ladder is also the most direct read of what the sweep is
  buying per diagonal;
* **crossed variants** that differ in exactly one component, which is what makes a result readable --
  version_4's decomposition of its corner gain into +0.056 from the opening and +0.040 from the
  discard was only possible because rungs existed that changed one of the two.

### 9.8 The crossed field: six discards against three plays

§9.7 asks for "crossed variants that differ in exactly one component". This is that, made
systematic: every combination of six discard models and three pegging models -- eighteen rungs --
so the ladder answers **which skill is worth what** rather than only how strong a bot is.

**The six discards are a chain, each adding one thing to what the choice sees.** That is what
makes the ladder readable: consecutive rungs differ by one term, so the gap between them is that
term's worth.

| discard | what enters the choice | the skill it adds |
| --- | --- | --- |
| 1 uniform | nothing | -- |
| 2 own show | `hand` | keeping a hand that counts |
| 3 own crib | `hand`, `crib` when dealing | taking your own crib |
| 4 both cribs, blind | `hand`, `crib` either way, filled from the deck | not feeding theirs |
| 5 modelled crib | as 4, the crib filled from the model's own throws | knowing what they throw |
| 6 the EV model | as 5, plus `play` | discarding for the peg |

Against three plays: uniform, the heuristic, and the served head.

**Only three terms can matter, which is why the chain is exactly this long.** `Discard.rank`
computes the starters, the heels and the villain's show *before* the fifteen candidates and hands
every candidate the same values, so none of them can change a ranking -- the heels are a property
of the six cards and the starter, not of the split. What varies across candidates is `hand` and
`play` through the keep, and `crib` through the throw. Six rungs is those three terms switched on
in order, with the crib's *assumption* split into three steps of its own because that is where
most of a discard's difficulty lives.

**Most of this is already a parameter.** `Discard.__init__` takes `worth`, the functional over
§5.4's terms, and `opponent`, the villain's throw-class distribution. Discard 4 is
`opponent=None`, which the docstring already describes as the untouched deck and which is the
current default; discard 5 is the same object handed `source.throws`, with `Crib.begin` applying
the blockers it already applies; discard 6 is `additive` -- the shipped EV model. Discards 2 and 3
are new `worth` functions of about ten lines each, and `worth` already receives `seat`, which is
what lets discard 3 count the crib only when it is the dealer's.

The three plays exist outright: `RandomPlayer`, `HeuristicPlayer` and the served head.

**What has to be built** is the crossing itself: a player taking its discard from one policy and
its lay from another, delegating both untouched, plus the `Rung` wrapper and a field builder that
shares the heavy artifacts -- the crib basis, the show table and the pegging vectors are the same
objects across all eighteen. The rating machinery needs nothing: `ladder/pairs.py`, `rate.py` and
`size.py` already run and rate an arbitrary field, and `size.allocate` already spends a budget
across matchups whose gaps differ by orders of magnitude (§9.5).

**Measured, so the budget is not guessed.** A game is 3.4 ms with uniform seats, 2.6 ms heuristic,
4.6 ms with the served model. A *recomputed* discard costs 0.48 ms a decision, 12 ms a game on
top, so a recomputing rung plays at about 60 games a second against the served model's 220.
Precomputing a variant's throws over all 962,988 hand classes takes **7.7 minutes** on one core
and turns it back into a table lookup, which is what `discard.keeps_of` is for.

Eighteen rungs is 153 unordered matchups. At generous sizing that is on the order of a million
games: **four to five core-hours**, under an hour on the machine. Bradley-Terry fits a *series
list* rather than a matrix, so a sparse design against a few anchors would be cheaper again -- but
at this price the full grid is worth it, because the full grid is what separates an interaction
from a main effect.

**Discards 5 and 6 are the pair to watch, and they are not the same rung.** An earlier version of
this section predicted they might be indistinguishable, on the grounds that §5.8 makes the throw
belief a fixed point and 6 is what that loop converged to. That reasoning was about the *crib*
assumption alone and missed what 6 actually adds: the `play` term, which lets the discard keep
cards that peg well rather than only cards that count well. A hand chosen for the show and a hand
chosen for the show *and* the peg are different hands, and the gap between 5 and 6 is the price of
not thinking about the peg while discarding. That gap is one of the things this field exists to
measure.

**Expect interaction**, and expect it to be worth reading. A discard that keeps pegging cards is
worth more beside a play that can use them, so the `play` term's value should rise across the
three pegging columns. A one-at-a-time sweep cannot see that; a full grid can, and §9.7's
decomposition of a gain into components is only honest if the components were measured together.

**Estimate: about a day of code and tests, plus under an hour of compute.** The design work is
done here and in §9.7; what is new is eighteen names, one wrapper, three objectives, and a builder.

#### What it cost, and the two things the first run got wrong

Built as scoped: three objectives in `model/discard.py`, the crossing in `ladder/rung.py`, the
field in `ladder/field.py`, and `scripts/ladder.py` to rate it.

Two joins needed more than wiring. The stored throws are a **per-hand-class argmax table**, not the
class distribution `Crib` wants, and `bulk.throws_of` is the conversion -- weighted by
`cardinalities`, because classes are not equally likely and tallying without that builds a prior
over classes where the game deals over holdings. And §5.8's belief is **per seat**, so each seat's
discard is given the *other* seat's throws.

**The chain checks itself, which is the argument for building it this way.** Two of its links are
definitionally null in one seat: counting your own crib is counting nothing when you are the pone,
and counting both cribs is counting your own when you are the dealer. Over 300 hands they are null
exactly there and nowhere else, and `d-modelcrib` and `d-ev` choose differently on 15-17% of
hands, which is the pegging term reaching the discard.

The first rating run -- 150,000 pairs, 45 minutes -- resolved the top of the chain and not the
bottom:

| link | vs random peg | vs heuristic | vs the head |
| --- | --- | --- | --- |
| uniform to a hand that counts | +628 | +614 | +580 |
| to counting your own crib | +23 | +21 | +22 |
| to not feeding theirs | +11 | +9 | +7 |
| to modelling their throws | -1.3 | +1.2 | +6.8 |
| to discarding for the peg | +0.1 | -0.6 | +1.2 |

**The last two rows are noise and were reported as such.** With 9,194 pairs at a 92% split rate a
matchup resolves about 5 rating points; with 214 pairs at 81% it resolves 52. Both of those were
adjacent links, and the second got a budget two orders of magnitude too small.

Two method faults, both now fixed and both worth stating because neither is specific to this
field:

  * **Calibrating on pairs rather than on decisive pairs** (§9.5). Sixty calibration pairs at a
    92% split carry five decisive ones, so the edge estimate is mostly noise -- and `allocate`
    then spent 9,194 pairs on one near-tie and 214 on another. Calibration now runs until it has
    seen enough *decisive* pairs to mean something, and shrinks the edge by one standard error
    before sizing, which errs toward buying more pairs rather than fewer. Its pairs are kept
    rather than discarded, since at these split rates they are a fifth of the evidence.
  * **A flat budget cannot settle a ranking.** What a reader compares is neighbours, so the
    remaining budget goes where the *adjacent* LOS is low -- to that pair and to both rungs'
    other neighbours, because moving a rung against one neighbour does not say which side of the
    other it landed on.

**And every pair is kept** (`--ledger`). A run is most of an hour and the fit is a second, so a
published number should be re-derivable without being re-earned: the ledger re-fits exactly, and a
later run extends a matchup from the seed it left off at rather than replaying games it already
holds.

The second run played **482,123 pairs over all 153 matchups**, calibrated on decisive pairs and
refined four times:

|  | p-uniform | p-heuristic | p-head |
| --- | --- | --- | --- |
| `d-uniform` | 0.0 | +74.8 | +205.1 |
| `d-show` | +620.2 | +673.5 | +757.9 |
| `d-owncrib` | +641.6 | +696.8 | +772.1 |
| `d-blindcrib` | +653.3 | +704.9 | +784.7 |
| `d-modelcrib` | +653.1 | +705.4 | +784.5 |
| `d-ev` | +649.8 | +705.1 | +787.4 |

**Read down a column and the field is one big step and four small ones.** Learning to count a hand
at all is worth **+553 to +620** rating points; every discard skill after it, together, is worth
**+30 to +35**. Counting your own crib is +14 to +23, not feeding the opponent's is +8 to +13, and
the last two links -- modelling their throws, and discarding for the peg -- are **inside the run's
resolution at 0.5 points a link** even after 35,000 pairs apiece. Read across a row instead and
pegging is worth +85 to +205, and it is worth *most* to the player who cannot discard: +205 to
`d-uniform`, +134 to everyone else. The two skills are not additive, and that interaction is the
reason the field is a grid rather than a list.

**The pegging axis is not a chain the way the discard axis is, and its middle rung is weaker than
its name suggests.** `p-heuristic` lays `max(state.legal)` -- the highest-*ranked* legal card, not
the highest-scoring one. It has no lead table, no preference against leading a five, and no notion
of what a lay would award: at a count of ten holding `5C KH` it plays the king for nothing rather
than the five for a fifteen. Among a ten, jack, queen and king, all pegging-equivalent, it prefers
the king by rank index alone.

That is deliberate (§6.5): scoring a candidate lay means asking what it would award, and that
question has exactly one implementation, so a greedy pegger has to reach the kernel through
`PlayerState` rather than restate the rule. But it means the column reads **+53 to +75 for "play
your highest card" over "play at random"**, and `p-heuristic -> p-head` at +84 to +130 bundles
every real pegging skill -- fifteens, thirty-ones, pairs, runs, leads, traps -- into one step. A
pegging axis that read like the discard chain needs a rung between them that actually pegs.

The name comes from `HeuristicPlayer`'s *discard* half, which is genuinely informed -- `E[show |
keep]` over every starter, exact from §6.3's table. In the crossed field that half is never used:
`p-heuristic` contributes `choose` and nothing else.

**Four adjacent orderings remain unsettled** after refinement (LOS 0.60-0.72): `d-ev` over
`d-blindcrib` and over `d-modelcrib` at the head, and `d-blindcrib` over `d-modelcrib` under
uniform play. Those are the last two links, and the honest statement is that this field cannot
order them -- not that they are equal, but that 35,000 pairs at a 90% split rate resolve about
half a rating point and the gap is smaller than that.

**A third method fault, found in this run's numbers and not in its tests.** The ledger stored each
matchup's *first* batch of pairs under the reversed label -- `(villain, hero)` holding `hero`'s
scores -- and every batch after it the right way round. Diluted over 6,511 pairs that moves a
rating by a point; over the 83 pairs a one-sided matchup is sized for, it averages a shutout to a
coin flip. The fitted grid came out with `d-uniform+p-heuristic` **below** the all-uniform anchor,
which is the claim that learning to peg makes you worse.

What caught it was not a test but **§9.3's residual: 5.89 standard errors**, which says the series
cannot be reconciled by any one-dimensional strength -- exactly the diagnostic that field exists to
carry. The 482,123 pairs were sound; only their labelling was wrong, and deterministically enough
to repair in place. Refitting the repaired ledger gives a residual of **1.03**, and the grid above.

Two things follow. `Ledger` now lives in `src/ladder/ledger.py` rather than in the script, because
it was untested precisely for being in `scripts/`, and a matchup not yet stored now keeps the
orientation it was *played* in so that a first add needs no flip at all. And the run's refinement
budget was allocated off the corrupt fit, so it went to the wrong pairs -- the four unsettled
orderings above are unsettled partly for that reason, and a re-run would place them better.

### 9.9 A pegging chain, so the play axis reads like the discard axis

§9.8's grid has a chain down one side and two points and a gap down the other. `p-heuristic` lays
the highest-ranked legal card, which is not a cribbage heuristic at all, so the play axis measures
"play high" and then everything else at once. This is the scope for replacing it with a chain of
rungs that each add one named skill, so the same question the discard axis answers -- what is this
worth to learn -- can be asked of pegging.

**What has to be built first, and it is not the heuristic.** A rung that plays for points has to
know what a lay would award, and §6.5 permits exactly one implementation of that question. Today
it lives inside `jit.play.lay`, which mutates the hand, the series and the count in order to
answer it. The refactor is to lift the scoring half of `lay` -- the fifteen test, `pair_points`,
`run_points` and `_close_if_over` -- into a pure `award_for(series, series_n, total, rank, rules,
awards)` that `lay` then calls after it mutates, and that a new `PlayerState.would_award(card)`
calls without mutating anything. One rule, two callers, no restatement. The check is a
differential test over random positions asserting the two agree on every award, which is cheap and
is the only thing standing between this and version_4's recurring bug.

**The model is two-ply lookahead against the unseen deck, not a rule cascade.** A cascade of
"if you can make 31, do; else if you hold the pair, lead it; else ..." is easy to write, impossible
to trade off, and -- more to the point -- it asserts each heuristic instead of deriving it. Most of
the named ones fall out of one term:

    value(lay) = award(lay) - E[their best reply] + E[my best answer to it]

where the expectation is over the **ranks still unseen**, weighted by how many of each remain.
That count is reconstructable from public information plus the seat's own cards -- `held`,
`thrown`, `starter`, `gone` and `played` -- so it reads nothing §6.1 forbids.

What that single term produces, with no rule written for any of them:

  * **Do not lead a five.** A five leaves the count at five, and sixteen of the fifty-two cards
    are worth ten. Pricing `E[their reply]` over the unseen deck gives **0.745 points for a five
    lead against 0.118 for an ace through a four and 0.275 for everything else** -- the maxim,
    arrived at rather than asserted, and with the size of it attached.
  * **Do not leave the count at five or twenty-one.** The same mechanism, away from the lead.
  * **Lead a three holding a two.** A ten-card reply is the likeliest single outcome and leaves
    thirteen, where the two makes fifteen -- which is the third term, not the first.
  * **Lead a seven holding a six or a nine.** Their eight takes fifteen, and the run is worth more
    to the answer than the fifteen was to them.
  * **Lead into a pair you hold.** Their pair is two and the pair royal is six, so the net is
    positive exactly when the third card is in hand.

**What the deck prior cannot reach, and the rung that would.** Weighting replies by what is left
in the *deck* prices a ten and a king identically, and they are identical: both are worth ten,
both are four cards in fifty-two, and no run can land on a two-card series. But they are not
equally safe, because what the opponent holds is not a sample of the deck -- it is what survived
their discard. Tallying the EV model's own swept throws over every hand class, weighted by
`cardinalities`:

| rank | survives into the pone's keep | against a king |
| --- | --- | --- |
| `5` | 1.460 | 2.62 |
| `J` | 1.171 | 2.10 |
| `T` | 0.963 | 1.73 |
| `Q` | 0.818 | 1.47 |
| `K` | 0.556 | 1.00 |

The pone keeps a ten at **1.7x** the rate it keeps a king, and a jack at 2.1x -- the jack for its
nob, the ten for the runs it sits in, the king for neither. Pricing `E[their reply]` under that
distribution instead of the deck's:

| lead | deck prior | pone's keeps | dealer's keeps |
| --- | --- | --- | --- |
| `T` | 0.975 | 1.124 | 0.988 |
| `J` | 0.975 | 1.190 | 0.964 |
| `Q` | 0.975 | 1.075 | 0.964 |
| `K` | 0.975 | 0.981 | 0.976 |

**A king lead is worth 0.143 points more than a ten lead against the pone, and nothing at all
against the dealer** -- who throws into their own crib and so keeps far more evenly. That is a
real skill, it is seat-dependent in a way the folklore usually is not, and no amount of deck-prior
lookahead will find it. It earns its own rung, `p-read`, between `p-safe` and `p-setup`: the same
two-ply expectation, weighted by the opponent's keeps rather than by the deck.

**And it is the rung to be most careful with.** The keep prior is *some* discard model's, and the
one to hand is `d-ev`'s -- so `p-read` is calibrated against opponents who discard like `d-ev` and
is actively wrong against `d-uniform`. Its rating will depend on the discard mix in the field in a
way no other rung's does, which is §5.8's fixed point showing up on the play side. The grid is the
right place for that to be visible, and the crossed field is what makes it visible; it is a reason
to read `p-read`'s row across rather than to take its rating as a number.

The marginal above is also unconditioned, and a rung using it mid-series has to condition on what
it can see -- its own hand, the starter, what has been laid. Exactly, that is the blocker problem
`Crib.begin` already solves for throws; cheaply, it is rescaling the marginal by the cards no
longer available. The cheap form is what this scope assumes.

**Three things two plies cannot see, which get named terms and hand-set weights.** Going deeper is
the solved head, so the rung stops at two and adds:

  * `to_31` -- leaving a count the opponent is unlikely to be able to play onto, which is the go
    point and the reason to push a series upward rather than reset it.
  * `keep_low` -- holding a card worth four or less back for the end of a series, where it is what
    takes a go or makes thirty-one exactly.
  * `tempo` -- `opponent_cards` against the seat's own, because a seat whose opponent is out of
    cards scores everything left unopposed.

**The weights are set from cribbage reasoning and then left alone.** Tuning them against ladder
results would make the ladder a fit rather than a measurement: the rung would be optimised against
this field's opponents and its rating would say how well that optimisation went, not what the
skill is worth. If they are to be fit at all it must be on a separate self-play sample.

**The chain**, each rung adding one term to what the choice sees:

| rung | what enters | the skill |
| --- | --- | --- |
| `p-uniform` | nothing | -- |
| `p-high` | the card's rank | (today's `p-heuristic`, renamed for what it does) |
| `p-greedy` | what the lay awards now | taking the points in front of you |
| `p-safe` | minus their best reply, over the deck | not handing back more than you took |
| `p-read` | the reply weighted by their *keeps* | knowing what they kept |
| `p-setup` | plus your own answer to it | playing for the next card |
| `p-endgame` | plus the three positional terms | the end of a series |
| `p-head` | the solve | everything |

**Sizing the measurement, which is the part that does not fit.** Eight plays crossed with six
discards is forty-eight rungs and 1,128 matchups, against 153 today -- a first pass alone would be
most of a day. The chain is a property of the play, so it is measured at a **fixed discard**
(`d-ev`, eight rungs, 28 matchups), and only the ends -- `p-high`, `p-endgame`, `p-head` -- are
crossed into the full grid, which keeps it at the eighteen rungs §9.8 already sizes for. The
interaction the grid exists to find is between the *ends* of the two chains; the middle of the
play chain does not need six discards to be ordered.

**Cost.** Two plies over at most four legal lays, thirteen reply ranks and four answers is 208
scorer evaluations a decision, which is 24x the served head's 28 microseconds if written as a
loop. It has to be vectorised -- the reply grid is `(lays, ranks)` and the answer grid is
`(lays, ranks, held)`, both small and both plain numpy -- and the target is to stay inside the
head's own per-decision cost so the chain can be rated at the same pairs per second as the rest of
the field.

**What could make this not work.** The reply model assumes the opponent draws uniformly from the
unseen deck, and no opponent in the field does. That is honest for a rung that is named a
heuristic, but it means `p-setup` may price a trap that `p-head` never walks into -- so the chain
may compress against the strong plays and spread against the weak ones. That is an interaction,
the grid will show it, and it is a result rather than a defect. The risk that *is* a defect is
`would_award` disagreeing with `lay` in some corner, which is why the differential test comes
first.

**Effort**: the kernel refactor and its test is half a day; the model and its features one to one
and a half days; the rungs, wiring and tests half a day; the measurement a few hours of compute.

### 9.10 What the chain built, and where it landed

**The kernel refactor came first and is the only part that touches the rules.** `jit.play.lay`
scored a lay by mutating the hand, the series and the count, so the only way to price a candidate
was to play it. Its scoring half is now `jit.play.award_for` -- pure, reading no hands and writing
no state -- with `jit.play.limit_points` beside it for the half of the closing rule that is public.
`lay` calls both; so does `PlayerState.would_award(card)`, which is what a policy asks. One rule,
two callers.

**The go is absent from `would_award` on purpose.** Whether a series closes on a go reads the
opponent's holding, which §6.1 forbids, so a policy gets the fifteen, the pair, the run and the
limit and *estimates* the go from `opponent_cards` and its prior. `tests/state/test_would_award.py`
is the gate the rest of this rests on: every decision of a hundred random hands at two sizes,
asserting the priced value equals what `lay` paid once the unseeable awards are removed.

**The chain, as built:**

| rung | what enters | the skill |
| --- | --- | --- |
| `p-uniform` | nothing | -- |
| `p-high` | the card's rank | what §9.8 called `p-heuristic` |
| `p-greedy` | `award(lay)` | taking the points in front of you |
| `p-safe` | minus `E[their reply]`, over the deck | not handing back more than you took |
| `p-read` | the same, over their **keeps** | knowing what they kept |
| `p-setup` | plus `E[my answer to it]` | playing for the next card |
| `p-endgame` | plus the go estimate and a low card kept back | the end of a series |
| `p-head` | the solve | everything |

`tempo` did not survive contact: an opponent out of cards is already an opponent who holds no
reply, so `opponent_cards` driving the prior covers it and a separate term would double-count.
`closing` is the go estimate and `KEEP_LOW`, which is the one hand-set weight in the model.

**The named heuristics, priced rather than written.** Every lead of a four-card hand, valued by
each rung:

| holding | rung | values |
| --- | --- | --- |
| `3D 5C 7H KS` | `p-greedy` | all +0.000 -- indifferent |
| | `p-safe` | `5C` **-1.580**, `7H` -0.909, `KS` -0.807, `3D` -0.455 |
| `6D 7C TH QS` | `p-safe` | all -0.909 -- blind, nothing can be fifteened or run onto |
| | `p-setup` | `7C` **+0.198**, `6D` -0.418, `TH` -0.751, `QS` -0.754 |
| `4C 4D 9H QS` | `p-setup` | `4C` **+1.606**, `QS` -0.502, `9H` -0.610 |

The seven case is the one that isolates a single link: `p-safe` cannot tell the four leads apart
and `p-setup` separates them by six tenths of a point, because their eight takes fifteen and
leaves the run. Nothing in the model names a trap.

**One disagreement with the folklore, and it is the model's.** Given `2D 3C 8H QS` the maxim says
lead the three because a ten-card reply leaves the two for fifteen. `p-setup` prices the **two**
at +1.152 against the three at +0.977 and leads it: the same trap from the other end, on a count
their ten cannot fifteen at all. It found the heuristic and then disagreed about which end of it
to lead.

**What the chain is worth, over 1,809,146 pairs -- 3,618,292 games -- at a fixed `d-ev` discard:**

| rung | rating | link | worth |
| --- | --- | --- | --- |
| `p-uniform` | 0.0 | | |
| `p-high` | 51.9 | `p-uniform -> p-high` | **+51.9** |
| `p-greedy` | 93.3 | `p-high -> p-greedy` | **+41.4** |
| `p-safe` | 141.4 | `p-greedy -> p-safe` | **+48.1** |
| `p-read` | 146.4 | `p-safe -> p-read` | **+5.0** |
| `p-setup` | 148.0 | `p-read -> p-setup` | **+1.6** |
| `p-endgame` | 150.2 | `p-setup -> p-endgame` | **+2.2** |
| `p-head` | 154.3 | `p-endgame -> p-head` | **+4.1** |

**Every link is positive and every adjacent ordering is settled at LOS 1.000.** The shape is three
large steps and four small ones: playing a card rather than a random one is +52, pricing what the
lay awards is +41, and subtracting what the reply awards is +48. Everything after that -- reading
their keeps, setting traps, managing the last card, and the whole CFR solve -- is **+12.9 between
them**, less than any one of the first three.

That is the answer to what pegging skill is worth, and it is not how the skill is taught. Two
thirds of the value is in three rules a beginner can hold in their head: play a card, take the
points, and do not hand back more than you took.

**The residual is 3.20, which at this sample size is a finding rather than a failure.** §9.3 reads
a high residual as strength not being one-dimensional, and with 1.8M pairs a gap of two rating
points is many standard errors. The largest misfit is `p-safe` against `p-head`, where `p-safe`
scores **5.3 rating points better than its rating predicts** (6.3 standard errors); `p-read`,
`p-setup` and `p-endgame` each do slightly *worse* against the head than their ratings imply.

That is the direction §9.9 predicted. The trap-setting rungs earn their rating against opponents
who walk into traps, and the head does not walk into them -- so a single number cannot hold both
"beats the rungs below it" and "loses to the head by this much". Every other matchup fits inside
four standard errors, so the chain is very nearly one-dimensional; it is the last link that bends.

**The cost missed its target.** §9.9 asked the chain to stay inside the head's per-decision cost;
`p-setup` and `p-endgame` run at 61 to 65 pairs a second against the head's 157, so they are about
2.5x over. The two-ply grids are still Python loops over at most four lays, thirteen reply ranks
and three answers. That is affordable -- a 28-matchup chain ladder at 20,000 pairs a matchup is
under three hours -- so it is recorded rather than fixed, and vectorising those two loops is where
the next 2x is if a longer run needs it.

### 9.11 Against the published result

The only comparable published agent is Solonko and Glenn, *Toward Optimal Play of Cribbage* (IEEE
Conference on Games, 2023): Monte Carlo CFR over both the throw and the peg, reporting **+0.39
match points** against a greedy opponent. It is closed access with no preprint -- arXiv holds no
cribbage papers at all -- so what follows is measured against its abstract and the Yale project
page behind it, not against its method.

**The field already contains that matchup.** `d-ev+p-head` against `d-ev+p-greedy` is CFR pegging
against greedy pegging with the discard held fixed, which is the cleaner half of the comparison.
The ladder had it at 681 pairs, because `allocate` sizes by edge and this edge is large, so it was
measured directly over 20,000 paired decks:

| | pegging only | both stages |
| --- | --- | --- |
| | `d-ev+p-head` vs `d-ev+p-greedy` | `d-ev+p-head` vs `d-blindcrib+p-greedy` |
| games | 40,000 | 40,000 |
| win rate | 0.5874 | 0.5899 |
| mean margin | +4.872 a game | +5.042 a game |
| **ACC game points** | **+0.4043** | **+0.4166** |
| win as +1, loss as 0 | +0.1748 | +0.1799 |
| skunk rate | 9.70% against 4.30% | 9.75% against 4.14% |

**Under ACC tournament scoring -- two for a win, three for a skunk, four for a double -- the
answer is +0.404 against their +0.39.** That is close enough that the unit is probably identified,
and it says the solved head beats greedy pegging by about what their CFR agent beat greedy by.
The alternative reading, a win scored as one and a loss as zero, would make their number a 69.5%
win rate, which is far outside anything this project has measured for any pair of rungs.

Two things the comparison establishes independently of the paper.

**The discard half of it is worth almost nothing here.** Moving the weaker side's discard from
`d-blindcrib` to `d-ev` changes the differential by **+0.012 ACC points**, which is the same
statement §9.8's grid makes from the other direction: `d-blindcrib -> d-modelcrib -> d-ev` is
inside a rating point or two. A result quoted as "CFR over both stages beats greedy" is, at this
strength, almost entirely a statement about the peg.

**And the heuristic chain closes most of that gap without any solve.** Greedy pegging sits
**-60.7 rating points** under the head at this sample size; `p-endgame` sits **-4.5** over 186,190
pairs. §9.9's chain recovers about 93% of what separates a greedy pegger from a CFR one, at a
per-decision cost of microseconds against a head that is fourteen minutes a board to solve.

### 9.12 What the head does with a fifteen and a pair both on offer

An audit rather than a measurement: every decision in 14,000 self-play games where the served head
could either pair the last card laid or bring the count to fifteen, with two different cards. It
arises **0.53 times a game**, so a player meets it most hands.

| | n | fifteen | pair | neither |
| --- | --- | --- | --- | --- |
| every such decision | 7,486 | **80.4%** | 16.8% | 2.8% |
| as the dealer | 4,870 | 83.2% | 13.2% | 3.5% |
| as the pone | 2,616 | 75.0% | 23.4% | 1.6% |
| both worth two | 6,931 | 84.9% | 12.0% | 3.1% |
| the pair is worth more | 406 | 2.7% | 97.3% | 0.0% |

**The fifteen, four times in five, and more often as the dealer than as the pone.** Where the pair
would pay more -- the sequence already holds one of that rank, so pairing is trips or four of a
kind -- it takes the pair 97.3% of the time, which is arithmetic rather than judgement and is
excluded from everything below.

**Holding a second card of the rank is a real exception and a large one.** Among the even-value
choices, the pair rate goes from **9.8% holding one of the rank to 37.7% holding two** -- the
position where a pair answered with trips can be answered again with four of a kind. It is not the
whole story, though: even holding two, the head still takes the fifteen 62% of the time.

**What dominates is the count the pair would leave**, which the fifteen fixes at fifteen:

| pairing leaves | 8 | 12 | 14 | 18 | 20 | 21 | 23 | 24 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pair rate | 7.6% | 22.3% | 8.3% | 2.7% | 6.9% | **0.0%** | 35.2% | 32.9% |

**A pair leaving twenty-one is never taken** -- 0 of 201 -- which is the same fact §9.9's reply
table prices at 1.580 against a 0.455 floor, arrived at independently by a CFR solve and by a
one-ply deck prior. A pair leaving 23 or 24 is taken a third of the time, because the count is then
close enough to thirty-one that most of the opponent's hand cannot answer at all.

The two interact, and the corner is sharp: **holding two of the rank *and* pairing into a count of
twelve, the head pairs 85% of the time** (n=67); holding two but pairing into 24, it pairs 3%.
So the four-of-a-kind case is not a rule the head follows, it is one term among two, and the count
is the larger.

### 9.13 What the frozen tail was costing

§10.1 called the frozen continuation "the entry most likely to be underestimated" and marked it
unmeasured. It is now measured, and it was underestimated by a wide margin.

**One change, at the spec.** `TAIL` went from `(40_000, 1.0, 1)` to `(50_000_000, 1.0, 1, 2^24)`
-- the fourth element being the table capacity, which belongs in the spec because it changes what
is learned once the budget passes the load ceiling. Everything downstream was rebuilt against it:

| stage | cost |
| --- | --- |
| training the tail, 50M episodes | **1.6 min** |
| the boundary, 190 shards | 7.6 min, 5.83 GB |
| the `(0, 0)` solve, 5 rounds to `W-against` **+0.000009** | 3.49 h on 13 workers |

**The result, at a discard held fixed on both sides so the gap is the served head and nothing
else: +18.4 +- 0.4 rating points**, over 120,000 pairs and 240,000 games at an 86.4% split rate.

For scale: the entire solved band region -- 240, 239 and 238 together, days of compute -- is worth
**+0.63** (§9.11). Four hours spent on the tail is worth **twenty-nine times** the whole sweep so
far, and the sweep's boards were solved *against the weaker tail*.

**The mechanism, on one position that can be checked exactly.** The dealer holds `6D 7D`, the pone
leads an eight onto a fresh count and has one card left. Both replies are legal; the seven makes
fifteen. Enumerating all 48 cards the pone could hold -- and every lay after the first is forced,
so this is exact rather than sampled:

| reply | count | net to the dealer |
| --- | --- | --- |
| `6D` | 14 | +1.812 |
| `7D` | 15 | **+3.729** |

The champion plays the six **100%** of the time. Looking the key up in each table says why:

| | plays the six | plays the seven |
| --- | --- | --- |
| champion, 40k episodes | value 3.571, **7 visits** | value 0.0, **0 visits** |
| challenger, 50M episodes | value 2.425, 3,664 visits | value **4.07**, 18,786 visits |

**The champion never sampled the winning move and took an argmax over an unexplored action.** That
is §5.5's coverage contract producing a 1.92-point error in play, not a coverage statistic: at
40,000 episodes **30.6%** of warm decisions land on a key the table has never seen, and at 50M it
is **0.45%**.

**The lesson is about where effort was going.** Nothing here is a new idea -- the tail's budget is
a constant that has been in the file since M8, and `tabular.CAPACITY` carried a measurement saying
a bigger table "buys nothing", taken at 2.4M episodes and true there. What was missing was ever
re-taking that measurement after the budget could afford to move. Four minutes of compute was
sitting behind a guard sized for a run 1,250x smaller.

### 9.14 Scope: training the tail on the keeps that happen

§9.13 raised the tail's budget and bought +18.4 rating points. It did not touch the tail's
*values*, and this is what is wrong with them.

**The trainer keeps at random.** `tabular.play_hand` deals six cards and keeps the first four,
and says so at the line that does it: a placeholder, because "the holdings a pegging model must be
good at are the ones players actually keep, and uniform sampling spends most of its budget on
holdings no policy would keep."

**Measured, over 578 (position, action) pairs reached at least thirty times in 120,000 hands.**
Comparing the table's stored value against the exactly-solved two-card endgame under two priors
for the pone's last card -- uniform over the unseen deck, and the distribution self-play actually
produced:

| the exact figure is taken under | rms error | bias |
| --- | --- | --- |
| a **uniform** deck | **0.204** | -0.074 |
| the **real** reach distribution | **0.642** | +0.075 |

**The tail is three times more accurate about a game nobody plays.** And the gap is flat in the
sample threshold -- 0.642, 0.631, 0.635 at thirty, sixty and a hundred and twenty -- so it is not
noise in the estimate of the prior.

**The fix is a class-indexed throw table, and two facts make it cheap.** Hands in one isomorphism
class share a rank multiset -- checked over 60,000 hands across 58,088 classes, **zero
collisions** -- so the table can store the thrown *ranks* rather than cards, and the kernel needs
no suit relabelling at all: remove one card of each thrown rank from the dealt six. And
`jit.isomorphism.index_of` costs **0.48 us** against a training hand's 2.9, so the lookup is a 17%
overhead rather than a doubling. The table is 962,988 x 2 int8, **1.8 MB**, per seat.

  * **The source already exists.** `resources/ladder/throws-d-ev.npz` holds the argmax throw for
    every class, per seat, built for §9.8's ladder. It converts to thrown ranks in one pass.
  * **It is a fixed point, not a pipeline** (§5.8). The keeps come from a discard model built on
    the tail being trained. Bootstrapping from the current model and iterating is the shape §5.8
    already uses for the discard and the play; whether it moves after one round is a measurement.
  * **It must be a mixture, and that is the part most likely to be got wrong.** The boundary
    enumerates over *all* keep pairs, including ones no discard model would ever make, so a tail
    trained purely on-distribution would meet the award-greedy fallback across most of the shard
    sweep. The sampler needs a weight -- keep by the model most of the time, uniformly the rest --
    and that weight belongs in the spec.

**How it will be judged, and the two weightings are not the same question.** §9.13's census weights
all 1,183 endgames equally; the reach-weighted version weights them by how often self-play meets
them. They disagree, and the disagreement is not small:

| model | cost per position, uniform | cost per reach, real |
| --- | --- | --- |
| 50M at T=1 | 1.31 | **0.0219** |
| 50M at T=3 | 0.69 | **0.0220** |

**Temperature moves the first column and not the second at all.** So the uniform census is the
right instrument for the *boundary*, which enumerates keep pairs, and the reach-weighted one is
the right instrument for *playing strength*, which is what the ladder measures. A change aimed at
the values has to move the second column, and this is the first change in this sequence that is
aimed there.

**Cost.** The kernel change and the table about a day; the digest and artifact plumbing half a day
-- the keep source is part of how a tail was trained, so it belongs in `spec` beside the episodes
and the temperature, not in `POLICY`; a rebuild is 1.6 min of training, 11 min of boundary and
3.5 h of `(0, 0)`; and the ladder an hour. One iteration of the fixed point doubles the last two.

### 9.15 The exact tail, and what swapping a continuation costs

§9.13 raised the tail's episode budget for +18.4 rating points. This replaces the sampling
altogether -- and the result is a measured instance of §5.5's own warning rather than a better
model.

**Exact evaluation, and why it is affordable.** `model/exact.py` prices every legal action at
every decision of a cell by playing it and following the policy afterwards, accumulating per
information set. One-step branching *is* the whole action value here, because with four-card
keeps the tail is lays five to eight and a seat holds at most two cards: one real decision, then
forced. `follow` delegates to `tail.resolve` rather than re-walking, so the policy evaluated and
the policy served stay one object (§6.5).

| | per cell | the whole boundary |
| --- | --- | --- |
| the sampled walk it replaces | 2.3 us | 7.6 min on 8 |
| a Python prototype | 189 us | 1.3 h on 8 |
| **the kernel** | **20.7 us** | **~5 min on 14** |

Verified against brute force over all 49 continuations of a controlled cell, agreeing to
**1.1e-07** -- float32 storage precision -- and reproducing an enumeration made independently
that morning (`6D +1.812`, `7D +3.729`).

**What the sampled tail gives up, measured without favouring busy positions.** Drawing
information sets *proportional to visits* rather than taking the busiest:

| | per contested decision | share differing |
| --- | --- | --- |
| busiest 3,000 sets | 0.0058 | 16.5% |
| **visit-weighted draw** | **0.0818 +- 0.0070** | **33.7%** |

**A fourteenfold difference, and the reason is not what it looks like.** Disagreement is *more*
common on busy sets, not less -- 53.9% against 33.9% -- but each disagreement there costs 0.0096
against 0.1520, because the busy ones are ties between near-equal options and the rare ones are
real mistakes. Sampling the busiest picks up the frequent cheap errors and misses the rare
expensive ones entirely. At half of tail decisions being contested that is 0.116 points a hand,
about **13.7 rating points**.

**And swapping it in cost 6.8 rating points.** Same discard, same head, `frozen` alone changed,
over 120,000 pairs at an 89.2% split rate:

| | |
| --- | --- |
| `tail-50M` score | 0.5098 +- 0.0005 |
| edge to `tail-exact` | **-6.8 +- 0.3** |

The head was solved against the *sampled* tail: the 190 shards and the `(0, 0)` solve both used
it as the continuation. `tail.py` says what follows -- "a continuation that drifts from the
trained policy makes the head's leaf values describe a game nobody plays, and nothing would
report it." Nothing did. A continuation that is 13.7 points better in isolation is 6.8 points
worse behind a head optimised against a different one.

**So the lesson is about the seam, not the tail.** A continuation cannot be swapped under a solved
head; it has to be rebuilt behind it -- the boundary against the new tail (11 min) and `(0, 0)`
re-solved against that (3.5 h) -- before any comparison means anything. And the exact tail is
itself unconverged: what was built is one policy-iteration step from `p-greedy`, not a fixed
point, so it should be iterated to one first. §5.7's caveat survives the change intact: evaluating
exactly removes the sampling error, not the fact that the fixed point need not be an equilibrium
and can cycle.

## 10. Approximations

What makes this a non-ideal cribbage solver: the design's known distance from truth. Four groups --
what the model assumes, what the measurement assumes, what version_5 **removes** that version_4 had,
and a short list of things that look like approximations and are not.

**On the ordering.** The intent is to rank by expected cost. Only some entries are measured, so the
list below is ordered as a falsifiable guess rather than as a result, and each entry says which it
is.

### 10.1 The model's approximations

* **The EV model plays wherever the sweep has not reached** (§5.2), and expected points is provably
  the wrong objective for winning. This is the largest entry and the one it is least tempting to
  notice, because it is a scoping decision rather than a modelling error. **Measured, at one end:**
  at the extreme corner the board-aware model was worth +0.098 win rate per visit over the score-free
  one. Unlike version_4, this entry **shrinks to nothing as the sweep completes** -- it is a
  schedule, not a permanent term (§8.7).
* **The continuation past ply four is frozen, not solved** (§5.5). Plies 5 to 8 are valued by both
  seats playing the tabular model to the end, and the exactly-solved window is solved *against* that.
  **Measured at +18.4 +- 0.4 rating points** (§9.13), which is twenty-nine times the entire solved
  band region. version_4 never ran the comparison that would price it -- its retraining stage was
  off by default and absent from the win-rate solver entirely (§5.8) -- and this entry's own
  prediction, that it was the one most likely to be underestimated, held. What it priced was not
  the four-ply window as a cost boundary but the *budget the continuation was trained on*: 40,000
  episodes left 30.6% of warm decisions on keys the table had never seen.
* **The frozen tail is also *board-free*, which is a second approximation wearing the first one's
  coat** (§5.5, §5.6). The entry above says the continuation is frozen rather than solved. It is
  also the *same* frozen continuation at every board: `Tabular`'s key carries `seat, count,
  holding, tail0..3, opponent, said_go` and no score, `tail.outcomes` is documented board-free, and
  `TAIL` is one constant with one seed shared by every band. So plies 5 to 8 maximise the point
  differential everywhere, including at boards where a single peg ends the game.

  **This is §5.2's argument applied one level down and then not applied.** The whole project exists
  because expected points is the wrong objective near the end; the tail is where that objective
  survives. And it survives exactly where the sweep is working -- at `s_h + s_v = 238` a go can win
  the game, and the tail is choosing as though it were scoring points at nil-nil.

  It is this way for a reason rather than by oversight: a board-free outcome distribution is what
  lets **one 6.5 GB shard store serve all 14,641 boards**, with the board entering downstream when
  the lattice contracts the distribution into a probability. A board-aware tail gives that up.

  **Unmeasured**, and it should be measured before it is fixed -- one band's worth of shards is
  378 s and 6.5 GB, so pricing it on band 238 alone is an afternoon. The change itself is small
  where it matters: §5.5 isolates `credit` precisely so the update rule can be replaced, and
  crediting `W` at the band rather than the point differential touches that one function.
* **The keep class is a quotient, and how coarse is a choice** (§6.3). **Measured, and then
  removed:** version_4's rank-only class read the shows 4.11 high through the flush, and about +0.064
  remained through nobs. M11 built §6.3's `(ranks, is_flush, jack suits)` class -- 3,485 of them --
  and it is *exact* for what the show reads, verified over all 270,725 holdings. So this entry is no
  longer an approximation of the show at all; it stays listed because the *play* still uses the
  coarser rank multiset, which is exact for the play in turn.
* **The play cannot see a suit, so it cannot infer a flush** (§6.3, §5.5). The entry above says the
  rank multiset is "exact for the play", and that is true of the play's *scoring* -- counts, pairs,
  runs and the go read no suit -- while passing over what the play **reveals**. A real player watches
  the suits go down and revises what the opponent can still be holding, which changes what their
  show is worth; this head cannot, because its axis is the rank multiset and nothing on it carries a
  suit. `class_of` is that quotient, `window.Node.key` holds ranks, and `holdings` counts
  `C(16, 4) = 1,820` multisets. **Unmeasured**, and compounded by the suit half of the show being off
  by default: `loop.py` is the only caller of `board.leaf_for` and passes neither a `Suits` nor a
  crib, so in the board-aware model as it runs, suits enter only at the discard, where
  `closing.exactly` works from real cards.

  **What closing it would cost.** A finer information set on the head's own axes: §6.3's
  `(ranks, is_flush, jack suits)` class is 3,485 against 1,820, so about 1.9x per axis -- and the
  head's cost is quadratic in the axis, since `chance_of` and every leaf block are `rows x cols`.
  Call it **3.6x** on a solve already costing 36 minutes a round, and on a 306,954,193-cell
  boundary. That is a §6.8 decision and not a flag, which is why it wants a number before anyone
  builds it.

  **What would decide it**, and the shape the measurement has to take. Ten million self-play games
  on the **EV** model -- cheap, board-free, and the objective where a points gap is directly
  readable -- answering three things:

  1. **Is the EV model accurate at all?** The same calibration §7.4 runs for `W`: bin games by the
     value the model predicted and compare against what they scored. Until that is flat, any
     variance attributed to suits is competing with an unknown error.
  2. **How often does a flush actually happen, and how much of the variance in the predicted
     opponent score does the possibility of one explain?** A four-card flush in a kept hand is rare
     and a five-card flush rarer, so the answer is a product of a large per-event swing and a small
     rate -- and quoting either alone is §4.5's trap.
  3. **How much of the residual variance in the expected score gap over plies 1 to 4 would a
     suit-aware -- or suit-and-jack-aware -- state remove?** Compare the spread of realised gaps
     within each current rank-multiset state against the spread within the finer states it would
     split into. Variance that the finer state does not remove is variance the change cannot buy.

  **Weighted by how often each state occurs, not averaged over states.** An unweighted figure is the
  same mistake as §8.7's occupancy argument in miniature: the states a finer class splits hardest are
  the ones holding four of a suit, which are exactly the rare ones, and a per-state average would
  read as a large gain where an occurrence-weighted one reads as a small one. The number that
  decides a 3.6x spend is the weighted one.

* **The show table conditions on the keep, not on the hand** (§6.3, §5.4). A **new** entry, and the
  price of the table above: its starter is uniform over the deck minus the four kept rather than
  minus the hero's six, so the two cards thrown are still in its denominator. **Measured** over 400
  standard-size hands: 0.052 points on average, 0.122 at the 95th percentile, 0.330 at worst. Same
  shape as the crib entry below, smaller than it, and it buys the 568x that makes the discard
  computable at all.
* **The ordering reach at the leaf is finite** (§6.4). The leaf must resolve who crossed first, and
  storing the full award sequence everywhere is not affordable, so some horizon applies past which it
  falls back. version_4 fixed that horizon at four plies by construction and never derived it;
  §6.4 says derive it structurally rather than sample it.
* **`epsilon` is the sum of per-stage exploitabilities, not the joint one** (§4.4). A joint exploiter
  could coordinate across the discard and the play; the sum assumes it gains little by doing so.
  Justified at convergence, looser away from it, and adopted because the joint quantity is not
  tractable against this model.
* **The crib's starter was drawn from the wrong pool** (§5.4, §6.3). A table summed over every card
  not in the crib lets the hero's own four *kept* cards be cut, and they cannot be. **Corrected after
  M12** by giving the joint a starter-rank axis and weighting it per hand and per throw class --
  exact on ranks, since a class fixes which two the opponent threw even though it fixes no suit.

  **It read as a bias only because the keep is chosen.** With a random split the error is +0.006 and
  looks like nothing; with the policy's split it is **-0.051**, because the policy keeps fives and
  jacks and those are exactly the cards wrongly left in the pool. Measuring it the easy way would
  have concluded there was no problem. Correcting it takes the standard size from **0.085 mean
  absolute error to 0.003**, and what remains is the starter's *suit*, reachable only with a suit
  axis and worth 28x less than what it replaces.
* **The discard's expectation is factored through a crib basis** (§5.4), which treats the crib's
  contribution and the play as conditionally independent given the keep when they share the starter.
  **Measured at M11**, against a direct evaluation that conditions on all six cards -- exhaustive on
  both sides, so the gap is the conditioning and never sampling noise. Over 40 standard-size
  decisions the crib term moves by **0.133 points on average**, 0.445 at the 95th percentile and
  0.679 at worst, against a median gap of 0.888 between the best two splits; **the pick moved 0 times
  out of 40**. So it shifts candidates together far more than it reorders them, which is the property
  that makes the factorization affordable.

  **The mini size overstates this one by about three and a half times**, and that is worth recording
  as a caution about §7.2's method rather than as a result. The same measurement over 240 mini-size
  decisions reads 0.471 mean and 2.653 worst, and moves the pick **12.5%** of the time -- because six
  cards are 30% of a twenty-card deck and 11.5% of a real one, so conditioning on them matters far
  more there. A mini-size check of this approximation would have condemned it.
* **The opponent's throw enters only as a marginal** (§5.4). **Corrected after M12**, and the audit
  that found it is worth recording: version_3 and version_4 both cached a `169 x 169` crib matrix
  keyed on *both* throws and applied a per-hand blocking correction to it, and version_5 shipped M11
  with neither -- averaging the villain away instead. `model/crib.py` restores both. What is left of
  this entry is the narrower thing its wording always described: the villain's throw is conditioned
  on their *policy* and on what the hero blocks, but not on what they **kept**, so the correlation
  between a throw and the hand it came from is still lost.

  **Two corrections, and one alone is worse than neither.** Blocking raises a crib estimate and a
  policy-throwing villain lowers it, so the marginal's errors were partly cancelling. At the mini
  size §7.4's crib gap reads **+0.855** with neither, **+1.416** with blocking only, and **+0.512**
  with both -- so the exact correction, applied by itself, is a regression. A test pins that, because
  the tempting simplification is exactly the middle row.

  **Blocking is exact, not statistical.** A throw is two cards, so inclusion/exclusion over the cards
  held is complete: subtracting the per-card counts removes every pair containing a held card and
  removes the two-blocker pairs twice, and adding those back is the whole of it. Hold three fives and
  a `(5,5)` throw against you is impossible rather than unlikely -- the correction produces hard
  zeros, which is why it is worth making exactly rather than approximately.

  The joint table also turned out to be **cheaper than the marginal it replaced**: averaging over the
  villain meant enumerating `C(50, 2)` throws per row, 9.9 million crib scorings, where the joint
  makes that an axis and costs 812,175 pair-of-pairs times their starters -- **0.8 s at fourteen
  workers against 22.6 s**. The expensive direction was the one throwing information away.

  The marginal is recoverable exactly from the joint by blocking against the *throw* instead of the
  hand, which is the clearest available statement of what it was assuming, and is how `Basis` came to
  be deleted rather than kept beside it.

  **What the uncorrected version cost**, priced at M12 before any of this: the villain keeps its good
  cards and throws junk, so a dealer over-valued its own crib and a pone under-valued the dealer's,
  with the two errors carrying the signs that predicts. Swapping the villain for one that genuinely
  threw uniformly -- making the assumption true -- moved the crib gap from **+0.776 to -0.654** at
  the mini size while leaving every other term untouched to a thousandth. At the standard size the
  same two components read **0.186** for blocking and **0.522** for the policy.
* **The keep joint is a product of its two marginals** (§5.4, §5.8). The prior the head is solved
  against is built by tallying what the discard policy keeps at each seat and multiplying, so it
  assumes the two hands are independent -- which they are not, since a keep the pone holds is one the
  dealer cannot. Taken because a sample can only cover two 1,820-wide marginals, not a 1,820 x 1,820
  joint. **Corrected at M13, and the correction is exact rather than sampled**: the dependence is not
  a thing to *measure*, it is a thing to *count*. A pone holding `c` of a rank leaves `suits - c` of
  it, so a dealer wanting `w` has `C(suits - c, w)` realisations against `C(suits, w)` in an
  untouched deck, and the ratio multiplies over ranks. That is `crib.available`'s inclusion/exclusion
  on the keep axis, and it **subsumes the dealability mask**: four aces leaves `C(0, w) = 0`, so an
  impossible pair falls out of the same arithmetic rather than a separate test.

  Scored on 200,000 held-out deals, the marginal weighting is worth **+0.395 nats** over a uniform
  prior and the dependence a further **+0.045** -- an order of magnitude smaller, and the part no
  amount of sweeping supplies, since it is in neither marginal. Masking the impossible pairs *alone*
  is worth **+0.0006**: the hard zeros are the visible part of the dependence and almost none of its
  mass.

  **"Exact" was a claim about the count, not about the joint, and the difference is now measured.**
  The inclusion/exclusion is exact for what it computes -- how many ways a rank survives a keep --
  and that is not the same object as the joint a policy induces. Against the true joint, enumerated
  from the deal at the mini size, the corrected prior still sits **0.1050 in total variation** away.
  The marginals are nearly right -- 0.018 for the pone, 0.029 for the dealer -- so the whole of that
  residual is joint structure. Priced through the head's own root block at `(120, 120)`, it is worth
  **0.035 in win probability**, which is 35x §4.5's bar.

  Confirmed from the other side, on a solved board rather than a root block: taking one converged
  play and one set of throws out of §8.6's band and pricing them through `Head.value_under` against
  each joint in turn gives **0.348226 sampled against 0.301173 analytic**, a gap of 0.047. The two
  measurements are of the same thing by different routes and agree on its order, which is the point
  of making the second one.

  **The joint can be sampled instead of approximated, and that changes what the entry is about.**
  A compiled sampler deals, indexes both hands and tallies the keep pair at 33.5M deals a second --
  100 million in 3.0 seconds against a round that costs 36 minutes, so 0.14% overhead. It reaches
  the truth rather than approximating it, with `E[TV] = (SUM sqrt(p(1-p)) / sqrt(2*pi)) / sqrt(N)`,
  measured accurate to 8% and scaling as `N^-0.491` over four orders of magnitude at both sizes.
  What makes it cheap is that suit canonicalisation belongs to *building a table*, not to dealing:
  a colexicographic index plus one `int16` load replaces `isomorphism.index_of` per hand, for 40.7
  MB a seat at the standard size. So the space argument this entry opened with -- "a sample can only
  cover two marginals" -- no longer holds, and `Head.keeps` was always the full joint anyway, 26.5
  MB against a head of several gigabytes.

  **That sampler represents a pure discard and cannot represent a mixed one**, which is a real limit
  rather than an implementation detail. Its table is one keep class per hand, so it encodes exactly
  what `prospect.sweep` stores -- an `argmax`, one throw a class -- losslessly, and costs nothing
  today. But §5.9's belief is the *damped average over rounds*, which no single pure policy induces,
  so what the sampler gives is the joint of one round's best response and not the joint of the
  belief. That is the same distinction `Head.value_under` draws, arriving from the other side. With
  `1/(t+1)` damping the average is the uniform mixture over rounds, so a stack of tables -- one a
  round, drawn per deal -- would represent it, at 40.7 MB a round a seat. A genuinely *per-hand*
  mixed discard is a different problem: a distribution over fifteen splits for each of 20,358,520
  hands does not fit the table form at all.

  **The retired entry above was retired on an assumption the policy breaks, and it is the same
  mistake the crib-starter entry two bullets up records.** The argument that the thrown pair adds
  nothing runs "a seat's `kept` cards survive a **uniform** pair drawn from the rest", and a uniform
  pair does give a constant that cancels. But the pair is not uniform -- it is what the discard
  chose, and it is chosen *because* of the cards it leaves. Conditioning on a keep does not fix
  which two went to the crib, and those two are unavailable to the opponent exactly as the kept ones
  are. So the entry is un-retired: it was derived rather than measured, and the derivation assumed
  away the policy the same way the crib's starter pool did.

  **A related entry is now retired rather than carried.** The correction conditions on the keep, and
  the two cards each seat threw block the opponent too -- which reads as a remaining gap and is not
  one. A seat's `kept` cards survive a uniform pair drawn from the rest with probability
  `C(left - kept, 2) / C(left, 2)`, which depends only on counts and never on ranks, so the extra
  blocking is a **constant** over all 3.3 million pairs -- 0.8387 at the standard size, identical to
  twelve digits -- cancels on normalisation, and carries no information about the joint. Held-out
  log-likelihood is unchanged at -14.5708. Measured, then derived; a uniform thinning cannot create a
  dependence.
* **The head's keep prior was uniform whenever nobody supplied one** (§5.8). Not on any list before
  M13, because it looked like an absent parameter rather than an approximation. A uniform joint is
  not the deal and not any policy: a keep of four distinct ranks has 256 ways to be dealt and four of
  a kind has one, and it puts 1.15% of its mass on pairs no deal produces. Measured at **0.344 in
  total variation** from the deal's own prior, **0.38 points** on the EV root, and every standalone
  head carried it. **Removed**: `None` now means `head.dealt`, the deal before any policy.

  The correct prior is *harder*, and the cost is worth recording as a cost rather than a regression.
  Concentration raises `epsilon` by 1.40x at every iteration count, which is about **1.6x the
  iterations** to a given tolerance. Isolated: a prior with the hard zeros and no concentration reads
  0.05870 against uniform's 0.05885 -- **zeros are free** -- while concentration without zeros reads
  0.08205. §4.5's budget only means something in the game with the right chance node, so the cheaper
  number was a duality gap in a game nobody plays.
* **The starter is drawn from everything unseen, not from the stock** (§5.3, §5.6). Four of the cards
  neither seat kept were *thrown*, and a dealt card cannot be cut. A **new** entry at M13, found by
  the audit in §7.4's shape: measured at **-0.0031** against the true stock at `(110, 110)`, three
  times §4.5's budget at the board where it is worst. **Corrected**: `closing.starters` takes the
  expected crib composition, which `crib.Crib.in_crib` builds from §5.8's throw belief, and handed
  the crib's true composition it reproduces the stock distribution exactly. What remains is that the
  crib is *chosen* rather than dealt, so the correction is only as good as a converged belief --
  `Crib.starters` measures the same shape one phase over at **-0.051 points**, and notes that
  measuring it with a random policy reads +0.006, so the easy measurement concludes there is nothing
  there.
* **The crib was applied outside the starter loop** (§5.3, §5.4). Being last in §5.3's order the crib
  cannot reorder the ladder, which made it look separable from the cut -- and it is not: how *big*
  the crib is depends on the starter, and the same cut that improves a hand improves the crib. A
  single distribution applied across every starter averages exactly that correlation away.
  **Corrected at M13.** Against the rules at `(110, 110)` the marginal read **-0.0047** where the
  conditioned basis reads -0.0005, and on a position where the crib decides the game the two differ
  by **0.106** -- the cuts that make a `5C 5D JH 4S` crib huge are the cuts that make a
  `5S 5H 4D 6C` hand huge, so averaging hands the dealer a crib on exactly the cuts where the pone
  would already have crossed. The basis now carries its own axis, and a card-indexed one asked for a
  rank is **refused** rather than averaged: a crib flush needs five of a suit, so the average is a
  real answer to a different question.
* **The show's suit half is off the head's axis** (§6.3). The head keys on the rank multiset, which
  cannot say whether a holding is a flush, and near the target four points of flush decide who
  crossed first. **Measured at M13** and **deferred**, not removed: p99 **0.240** and worst 0.364 at
  `(110, 110)`, against 0.008 and 0.011 on §6.3's show class. The aggregate is ~0.001, so this entry
  is ranked low by expected cost and high by tail risk, and §6.3 carries the 3.96x that buys it.
* **The stored policy is not approximated at all, for now** (§11). version_4 quantised it to
  `uint8`; version_5 stores `float32` until the cost of quantising is derived rather than asserted.
  A **deferred** approximation rather than a taken one, paid for in storage.

### 10.2 The measurement's approximations

Distinct from §10.1 and easy to omit, because these are not errors in the model -- they are errors in
what the design can *know* about the model.

* **Transitivity is assumed** (§9.4). A one-dimensional rating cannot represent a
  rock-paper-scissors cycle. Accepted on the grounds that these bots sit far enough from optimal for
  raw strength to dominate matchup structure; the LOS matrix is the standing check.
* **The ladder's opponents are not best responders.** version_3 measured what that costs: a 0.044
  difference in exploitability was invisible on the ladder. This is why §4.5 keeps the rows apart.
* **`epsilon` is measured over an enumerated population**, so its uncertainty is *which states were
  enumerated* rather than sampling noise -- a coverage caveat, not an error bar (§4.6).
* **Occupancy and every ladder figure are policy-conditional** (§4.8), so they describe the policies
  that produced them and shift when those change.
* **Forcing a move and rolling out measures exploitation, not value** -- and against a self-play
  opponent it measures the opponent's blind spot. This one has bitten, so it is written out below
  rather than listed.

**Forcing an off-distribution move against a self-play opponent.** The tempting audit is: fix a
position, force each legal card in turn, play the rest out with the model on both seats, and read
off which card scored best. It looks like a best-response calculation and it is not one.

The failure is that the *opponent* is the same model. Its policy is fitted to the distribution the
model actually plays, so forcing a card the model plays **0%** of the time asks the opponent to
defend a line it has no reason to have learned. What comes back is how badly the opponent handles a
surprise, which is an exploitation figure, and it is biased upward by exactly the amount the
opponent is unprepared.

**Measured, on one position.** Dealer holds `3-7-8-J`, the pone leads an eight; the served head
plays the jack in 97% of 300 seeds, reaching count 18 so that a ten-card reply becomes 28 and the
three makes thirty-one. Forcing each reply over 3,000 deals:

| the pone played by | `8D` pair | `JD` jack |
| --- | --- | --- |
| `p-head` -- **self-play** | **+2.704** | +2.360 |
| `p-endgame` | +2.553 | **+2.603** |
| `p-greedy` | **+2.785** | +1.447 |

**The ordering is not a property of the position; it is a property of the opponent.** Read only the
first row and the head is misplaying by 0.34 points at seven standard errors, which is what this
audit concluded before the other two rows existed. The mechanism is visible in the awards: the
jack's thirty-one yield is 1.389 against the head and 1.453 against `p-endgame`, but **0.862**
against `p-greedy`, which answers a count of eighteen with its lowest card and closes the route.

Three things follow, and the third is the one that generalises.

  * **A rollout against a fixed opponent answers "does this beat *that* bot".** It cannot answer
    "is this a mistake". The instrument for that is exploitability -- a best response computed
    against the policy -- which §4.5 keeps as its own row for this reason and which this project
    does not compute for the head.
  * **Coverage bounds how much any of it means.** The dealer keeps exactly `3-7-8-J` in **0.00483%
    of deals**, about one in twenty thousand, and the position also needs an eight led into it.
    §5.5's coverage contract applies: training longer never reaches a key the sampler does not
    generate, so a policy that is 97% consistent there is exhibiting conviction rather than
    evidence.
  * **A solve is not trying to win this comparison.** CFR targets the worst case, so declining two
    certain points for a line that pays against a best responder is equilibrium behaviour, not an
    error. Calling it a misplay presumes exploitation is the goal.

### 10.3 What version_5 removes

Listed because they were load-bearing approximations in version_4, and their removal is a large part
of what this version is for.

* **The atomic hand.** version_4's lattice sweep recorded how much each player scored and not when,
  so outside a boundary region it assumed the order never decides the game -- and needed an
  `ambiguous` mass with a `credit` parameter to split the cases where it does. §5.6's order-aware
  leaf removes the assumption and the parameter together (§6.6).
* **`W` inheriting a sampled kernel's error.** version_4 computed `W` over the lattice from an
  estimated transition kernel, so `W` carried that sampling error amplified by the number of hands
  to the terminal -- with the histogram's tail both the slowest-converging part and the part that
  decides games near the target. version_5 computes `W` by solving each board (§5.7), so the kernel
  is no longer in that path at all (§4.7).
* **The one-dimensional aggression fit**, which existed as the fallback for the region the exact
  solve could not reach. The EV model is that fallback now, and it is a full model rather than a
  one-parameter surface.
* **The flush patched onto a suit-blind class**, replaced by choosing the class deliberately (§6.3).

### 10.4 What is *not* an approximation

Short, and worth stating so nobody hunts for error where none exists.

* **Suit canonicalization** -- exact. Exactly two rules read a suit, the flush and his nobs (§3.3),
  and an isomorphism preserves both.
* **The rank-only quotient for pegging** -- exact, and this one looks wrong. Discarding suits before
  the play is not a shortcut, because no pegging rule reads a suit (§3.2); it is the correct quotient
  and is nine times smaller than the isomorphic class.
* **`S` at a hand boundary** -- exact and complete. Cribbage carries nothing across the boundary, so
  there is no history worth keeping.
* **The backward induction** -- exact, given the leaf. The lattice is acyclic because every hand
  awards at least one point (§3.4), so a single pass is the answer rather than an approximation to
  it, and it introduces no error of its own.
* **The antisymmetry reduction** from 29,282 states to 14,641 solves (§4.3) -- exact, an identity
  rather than a modelling choice.
* **Scores as small integers.** Award distributions are over integer points, so the bins *are* the
  outcomes: there is no discretization error anywhere in this design, only sampling error where
  something is sampled.

## 11. Model storage and compression

The solver's output is a policy per `(s_h, s_v, seat)`, and this section is how that gets
represented. One solved board is **17,035,382 strategy cells**.

### 11.1 Two different storage problems

They have different metrics and only one of them is hard.

| | a board | the band, 2,977 | the lattice, 14,641 |
| --- | --- | --- | --- |
| `float32`, **resident** | 68.1 MB | 202.9 GB | 997.7 GB |
| `float32`, compressed at rest | 4.85 MB | 14.4 GB | 71 GB |
| `uint8`, resident | 17.0 MB | 50.7 GB | 249.4 GB |
| `uint8`, compressed at rest | 1.73 MB | 5.2 GB | 25 GB |

**At rest is not a problem at any fidelity.** 71 GB of `float32` on disk is unremarkable, and the
sweep writes each board once. This is a §6.7 artifact question -- provenance, resumability -- rather
than a compression one.

**Residency is the hard problem, and it is what this section is for.** The trainer should hold the
model while it runs rather than paging boards off disk as the user moves around the lattice (§13),
and a terabyte does not ship. Every decision below is made against the resident column.

### 11.2 The sweep stores full fidelity; compression comes after

**`float32` during the sweep**, reverting version_4's decision to quantise as it went. The argument is
an asymmetry rather than a preference:

* compressing a stored `float32` artifact later operates on something that still exists, and can be
  redone as often as the scheme changes;
* quantising *during* the sweep destroys information recoverable only by re-solving 14,641 boards at
  990 s each -- a 56-day mistake, and one that would not announce itself.

So fidelity is cheap to keep and expensive to regret, and the 4x storage is the cheap side of that
trade. It also keeps the compression work honest, because a scheme can then be measured against the
exact policy rather than against another approximation of it.

### 11.3 Lossless first, then approximation with a derived budget

A sequence rather than alternatives.

**Lossless** is tried first and has to beat the resident figures above to be worth its complexity.
version_4 measured one thing worth carrying here and one thing worth not: flat `uint8` compressed to
1.73 MB where an `int8` delta against the neighbouring board reached only 2.01 MB, because the
compressor already exploits the repetition a delta destroys. That is a **file-size** result, so it
does not settle the resident question -- but it does say that cross-board differencing is a weaker
lever than it looks.

**Approximation second, and only with a budget derived from `epsilon`** (§6.9). "The error is small"
is not a budget: it compares a perturbation of a strategy probability against a bound on win
probability, which are different units. §7.4's instrument answers it directly -- quantise a solved
board, re-measure `epsilon`, read the cost off -- and that measurement is a prerequisite for
quantising anything, not a follow-up to it.

### 11.4 What is known, and what is only suspected

**Known, and it constrains the design:** only **15%** of version_4's strategy rows put more than 0.999
on one action. An averaged CFR strategy is a mixture by construction, so a pure-strategy bitmap reaches
15% of rows and the **mixed** representation has to carry the saving. The lever is more likely the
width of a mixed row's entries than its sparsity.

**Suspected, on two boards:** 5.75% of cells differ between neighbouring boards and 8.61% from a
score-free head. That is a strong-looking premise measured at `n = 2`, near (118, 118), and boards
deep in the lattice may be far more alike than boards at the corner. Re-measure once a real band
exists rather than designing against it now.

## 12. Cribbage trainer

Carried from version_4's §13, and cheaper than it looks. Three things differ: the bot is one object
now (§6.1), the uncertainty that gates what gets reported has a different and better-characterised
source (§12.5), and what the trainer needs *stored* is less than what the solver produces (§12.6).

### 12.1 It is the exploitability machinery, seen from the other end

"What did this move cost you" is `max over actions - value of the action played`, at one decision.
That is the same per-decision regret §4.4's `epsilon` aggregates over every hand and every deal. The
trainer needs no second model, no second solver and no second number -- it needs the *unaggregated*
form of a quantity the solver already computes.

Which is why this is a goal rather than a stretch: the expensive part is already paid for.

### 12.2 What the win objective buys

**A second unit becomes available.** An EV trainer can say "that cost you 0.08 points"; this one can
also say "that cost you 0.4% of a win", which is the thing a learner wanted rather than a proxy they
have to be taught to care about.

**And a move's cost stops being a property of the cards.** The same discard is correct at one score
and a mistake at another. An EV trainer can only ever teach context-free card evaluation, because its
objective has no context to teach. This one can teach *position*, which is most of what separates a
strong cribbage player from a competent one -- and it is the most visible user-facing consequence of
the entire design.

The pedagogically interesting moment is **where the EV-best play and the `W`-best play differ**. That
is §5.2's seam made concrete, one hand at a time: "at 104-112 this discard is right; at 40-40 it is
not, and here is why."

**Measured at `(120, 120)`, where it should be sharpest, and it is.** Both seats need one point
there, so `W` rewards scoring *at all* and expected points rewards magnitude. Over 400 hand classes
in both seats, taking the EV model's throw from the `(0, 0)` solve's own stored `thrown_*` and the
win-optimal throw from `prospect.values` over the corner's `G`:

| | |
| --- | --- |
| hands where the two choose differently | **92.4%** |
| cost of following the EV model, over all hands | **0.1005** of win probability |
| median where they differ | 0.0846 |
| worst | 0.4657 |

Against §9.6's measured +0.13841 for the whole board-aware model over the EV one at this board, that
makes the **discard about 73% of the corner's edge and the play the remaining 27%**. version_4
decomposed its corner gain the other way round -- +0.056 from the opening against +0.040 from the
discard -- which is worth noting rather than asserting, since the two runs may not have partitioned
a hand identically.

So the trainer's most useful screen at this board is not a correction but a *contrast*: nine hands
in ten have a different right answer depending on which unit is being optimised, and a tenth of a
win is what the difference is worth.

**One trap in constructing that comparison, recorded because it produced a plausible wrong number
first.** `Pegging` is the *play's* contribution, which `Discard.rank` then adds hand, heels and crib
on top of -- so it must come from a head whose leaf is play-only. `board.leaf_for` is not: §6.4
carries all six of §5.3's events through it, both shows included. Building a points discard from a
board-aware head's `pegging()` therefore counts the shows twice, and the giveaway was that it
reproduced the `(0, 0)` solve's own stored throws only 82% of the time where it should have agreed
almost exactly. The comparison above takes stored throws on the EV side and needs no `Pegging` at
all.

### 12.3 The bot exposes per-action values

A distribution over legal plays says what the model would *do*, not what each alternative was
*worth*, and two very different value profiles produce the same distribution. So a distribution alone
cannot support a review, and the bot exposes per-action values with the served distribution
**derived** from them by the serving rule (§6.1).

One object, one source of truth. A separate accessor into the model for the trainer would be a second
path to the same data, which is the shape of bug this project keeps producing.

**This does not reopen version_3's argmax bug**, and the reason is worth stating because it looks as
though it might. The values accessor returns numbers; the play path returns a card. Nothing can reach
a move except through the serving rule, so exposing values adds a way to *explain* a decision rather
than a second way to make one.

### 12.4 Report both units, everywhere

Every error is reported **twice**: in win probability and in expected points lost. Both on every
decision, on every part of the board, and **neither switches on or off by region** -- a review that
changed units halfway up the board would be teaching the design's internals rather than the game.

Both are free. `W` is defined at every state, and the EV model is built and kept regardless (§5.2),
so its per-action point values exist everywhere too -- including where it is no longer what the model
plays by.

| | win probability | expected points |
| --- | --- | --- |
| accuracy | the objective itself, correct by construction | an approximation, knowingly so |
| generality | specific to this board | transfers to the next hand |
| what it teaches | position | card evaluation |

**This does not contradict §4.5's demotion of points to a diagnostic.** That rule governs *design
claims* -- whether a model is better, whether an iteration bought anything -- where quoting the wrong
unit is how version_3 misread a result. It says nothing about what a human should be shown while
learning to play, which is a different audience with a different need.

`W` is the *accurate* unit and expected points is the *teachable* one. "That cost you 0.4% of a win"
is true and hard to act on -- it is a fact about one position. "You gave up 0.3 points by keeping
that" is less accurate and generalizes into the next hand. Points are also the unit the cribbage
literature and its players already think in, and asking a learner to abandon it buys nothing.

**Where the two disagree, the disagreement is the lesson**, and showing both is what makes that
moment visible instead of hiding it inside a single number. It also makes the trainer a diagnostic
for the design: a move the EV model chose, priced in `W`, is a direct readout of what §10.1's largest
approximation costs on this hand at this score.

### 12.5 Do not report noise as a mistake

**A cost smaller than the model's own uncertainty at that state is not reported as a cost.** Say
"these are within noise of each other", which is honest and, for a learner, more useful than a false
precision implying a discipline the model does not have.

version_4 stated this rule for a reason that no longer applies: its `W` came from a sampled
transition kernel, so every trainer number was a difference of two estimates carrying that sampling
error -- worst exactly where the advice was most interesting. version_5 computes `W` by solving each
board (§10.3), so that source is gone.

**The rule survives with a better-characterised uncertainty, and this is an improvement rather than a
technicality.** version_5 knows, per board, exactly why a number might be soft:

* **the board did not converge** -- its exit `epsilon` is recorded (§8.6), so the trainer can read
  the model's own exploitability at that state and refuse to report a cost below it;
* **the board is outside the sweep**, so the answer came from the EV fallback and is being priced in
  a unit it was not optimised for (§5.2).

Both are *known per state* rather than diffuse, which means the trainer can say which of the two
applies instead of hedging uniformly. A review that says "this board is not fully solved" is more
useful than one that says "results may vary".

### 12.6 What the trainer needs stored is less than what the solver produces

The three consumers of a solved board want different things, and conflating them makes §11's
residency problem harder than it is:

| consumer | needs |
| --- | --- |
| the solver, mid-sweep | the full strategy, working precision |
| the served bot | the **mixed** strategy, since mixing is what makes it unexploitable (§9.1) |
| the trainer | the **best** action exactly, plus a *cost* per alternative |

Only the best action has to be exact for a review to be correct; the costs are what get displayed,
and a cost is allowed to be an estimate -- from the EV model, or from Monte Carlo sampling with
heuristics -- provided §12.5's rule holds and an estimate below its own uncertainty is not reported.

This is a lever on §11 rather than a detail. A trainer-only artifact does not have to carry the full
mixed strategy at all, which is the thing that makes a board 68.1 MB. Whether the shipped model is
one artifact serving all three consumers or two with different fidelities is a §11 decision, and this
section's contribution is that **it does not have to be one**.

**Decided for M18: the best action comes from the stored strategy, and every cost is sampled.** The
model is a poker trainer, not a solver readout -- the thing a learner needs is the correct decision
under expert play, and then, for the deviations they actually made, the ordering and the rough size
of what each alternative gives up. Exactness is required of the answer and not of the penalty.

**The stored artifact already answers the first half, without values.** At an equilibrium every
action in a mixed strategy's support has equal counterfactual value and everything outside it has
less, so the support *is* the set of best actions -- and the support is exactly what
`bot.Served.average` carries. So "what should I have done" is read off the round file directly, and
no per-action value accessor is needed on the critical path. The cost of a deviation is what gets
sampled, and §12.5 is what decides whether it is worth saying at all.

**Two of the three things a review prices have a closed form already stored, or nearly so**, and
sampling them would be paying to estimate what the solver computed exactly. Measured:

| what a review asks | sampled | from a stored artifact | the artifact |
| --- | --- | --- | --- |
| the discard, in points | 7.3 s | **exact, instant** | the EV model's `Pegging`, 29 KB, board-free |
| the discard, in `W` | 7.3 s | **4.75 ms, exact** | `prospect.grid`, 0.79 MB a board |
| a lay, either unit | 1.9 s | -- | nothing stored gives it |

`Pegging` contracts the 1820 x 1820 pegging matrix against the keep joint into one expectation per
keep class, so the 26.5 MB matrix is intermediate and the 29 KB of answer is what `Discard.rank`
reads.

**It is the EV model's, and there is exactly one of it for the whole lattice.** An earlier plan wrote
a pair of these per board per round, which §12.4's trap makes wrong: `board.leaf_for` carries both
shows, so a board-aware head's `pegging()` is `hand + heels + play` and `Discard.rank` counts the
shows twice. A board-aware head cannot produce a correct one and no longer tries -- the write was
removed rather than corrected, because what it would have stored does not exist at a board. What a
board *does* supply is `G`, which prices every split in `W` directly and includes the crib; points
are board-free anyway (§5.2), so one EV artifact serves every board and the per-round cost is zero.

The `W` column is the same move one level up. `prospect.values` prices all fifteen splits in `W`
from `G` alone -- that is what the discard sweep already calls -- and **`G` deflates 94x, from
73.8 MB to 0.79 MB**, which is structure rather than sparsity since only 3.9% of it is zero. At
that size the storage argument disappears: the whole `T >= 200` band, a year of compute, is 0.68 GB
of grids. It is rebuilt every round, so it belongs in one file per *board*, rewritten each round, at
0.5 s against a 2,000 s round.

What that leaves Monte Carlo is **the play, and only the play** -- the one decision with no closed
form in any stored artifact. At 1.9 s a decision that is already inside §12.7's budget, so compiling
the rollout becomes an optimisation rather than the critical path.

**Monte Carlo makes §12.5's rule enforceable rather than a hedge.** A sampled cost has a standard
error the trainer computes for itself, so "do not report a cost below its own uncertainty" becomes a
test with a number in it. That gives three *named* sources of softness, each known per state, rather
than one diffuse disclaimer:

  * the sample is too small to separate this alternative from the best one -- say so, and offer to
    sample more;
  * the board did not converge, so its exit `epsilon` bounds what any cost here can mean (§8.6);
  * the board is outside the sweep, so the answer is the EV model's and is being priced in a unit it
    was not optimised for (§5.2).

**Common random numbers across the alternatives, which is §9.2 applied to one decision.** The
fifteen splits of a hand, or the legal cards at a lay, are compared on the *same* sampled
continuations -- same starters, same opponent holdings, same draws. The shared noise then cancels in
the difference instead of being averaged down, which is the whole reason §9.2 pairs games, and it is
what makes a few thousand rollouts enough to order alternatives that a naive estimator would need
far more to separate.

**The one thing that would go quietly wrong: sampling the opponent's hand.** A rollout must draw the
opponent's holding from the **model's own belief** given the public record -- not uniformly from the
unseen cards. A uniform draw is a different game, it is wrong in the direction that flatters
whichever play beats a random opponent, and nothing about the output would look incorrect. §10.1's
keep joint is what supplies the right distribution, and `jit.joint` already deals from it at 33.5M
deals a second.

**Both seats play the best served model for the rest of the rollout, and nothing is re-solved.** The
opponent is an expert, not a sampler: it plays the board's own solution inside the band and the EV
model outside it (§5.2), which is the strongest thing available without paying for a solve. Running
CFR at review time is not on the table -- a head is fourteen minutes at the standard size, and a
review that took fourteen minutes a decision is not a trainer.

**That choice is what makes the estimator unbiased rather than merely cheap.** With both seats
playing the served average and the opponent's cards drawn from the belief that strategy induces, a
rollout is a sampled draw of exactly the counterfactual value CFR accumulates internally -- the
`counter` that `Head.step` folds into regret every iteration. The sampled cost and the exact one are
therefore the same quantity, differing only by an error bar the trainer can compute.

Which supplies M18's sharpest acceptance test, and a cheap one: **at a solved board, compare sampled
costs against exact ones from a live head.** Agreement inside the Monte Carlo error validates the
whole estimator against the solver it is standing in for, at a board where both are available. §7.1's
rule is to check a derived number against something outside the thing that derived it, and this is
the one place in the trainer where that is possible.

**The hero returns to the model immediately after the deviation**, so what is priced is the cost of
*that decision* and not of a line. A learner who wants to know what their whole hand cost gets the
sum of its per-decision costs, which is the same decomposition §4.4's `epsilon` uses and the reason
§13.2's reviewing wrapper records one term per decision rather than one per hand.

**What this does not measure, stated so it is not claimed:** the cost is against *this model*, not
against a true equilibrium. Where the model is itself unconverged the second bullet above already
bounds it, and where the board is outside the sweep the third does. The estimator inherits the
model's error and does not add to it.

**And that is the right target, because the alternative does not exist.** No one can price a cribbage
decision against a true equilibrium; the object is not computable at this size. Every trainer of this
kind -- poker included -- reports the cost against the best model it has, and the working assumption
is that a model solved hard enough is close enough to the equilibrium that the difference does not
change the advice. That assumption is this project's too, and §4.4's whole apparatus exists to make
it checkable rather than hoped for.

**But two different gaps hide behind "solved hard enough", and only one of them closes with
iterations.** They should not be quoted as one number:

  * **The solve gap** -- how far this model is from the equilibrium *of the game it solves*. That is
    what `epsilon` measures, it falls as `1 / sqrt(T)`, and more rounds and more boards genuinely
    shrink it. At `(120, 120)` it is 0.00100 pooled.
  * **The abstraction gap** -- how far the game it solves is from cribbage. §5.5's continuation past
    ply four is a frozen tabular policy and is never solved at all; §6.3's classes read a rank
    multiset where the play reads suits (§10.1's suit-inference gap); the keep joint is sampled; the
    starter is uniform over what neither seat kept. **None of these move when the solver runs
    longer.** They are a floor.

So "enough boards for enough iterations" retires the first gap and leaves the second exactly where it
was. The honest form of the hope is that the floor is *below the resolution a learner can act on* --
a cost the trainer refuses to report under §12.5 is one the abstraction gap can safely be larger
than.

**The trainer is also the instrument for measuring that floor**, which is the useful part. §12.4
already notes that a move the EV model chose, priced in `W`, is a direct readout of what §10.1's
largest approximation costs on this hand at this score. The same applies one level down: a decision
where the frozen continuation and a solved one disagree prices §5.5, one hand at a time. The gap that
does not shrink is at least visible.

### 12.7 Scope

Post-game review is the product; in-game review is a debugging affordance and is allowed to be slow.
The trainer replays from the game log, which is what makes any reviewed hand reproducible and is why
the log format carries §6.7's provenance rules -- a log that cannot be replayed against the model
that produced it is a record of an argument nobody can re-run.

### 12.8 What M18 built, and what it measures

Four modules, split along the line §12.6 draws between what is read and what is sampled:
`trainer/review.py` (what a cost *is*), `advise.py` (the discard, read from artifacts),
`rollout.py` (the play, sampled) and `session.py` (a logged game, replayed and priced).

**The acceptance test of §12.6 is met in both units.** At `MINI` the opponent's consistent hands can
be listed exhaustively, so the estimator is checked against the quantity it stands in for rather
than against itself -- and in standard errors rather than to a tolerance, since an honest error bar
is the claim and a fixed tolerance would pass a sampler that was merely lucky at this sample size.
Both `W` and the point differential land inside 4 sigma of the exact value, and the sampled ordering
agrees with the enumerated one.

**Measured at the standard size:** a whole logged game -- 8 hands, one seat, 32 decisions, 200
shared continuations a lay -- prices in 3 s, against §12.7's budget of a post-game screen. Setup is
7 s and is dominated by rebuilding the frozen tail.

**The trap that had to be found by running it: the lattice a rollout reads.** `Surface.lattice`
starts as `Lattice.of`, which is **zeros** apart from the decided edges, so a rollout handed one
values every non-terminal continuation at zero. The symptom is not an error -- it is a full column
of confident win probabilities that really say "did this hand end the game". `advise.lattice_for`
is the fix: solved where a board was solved and §5.2's bootstrapped lattice everywhere else, with
`standing` labelling those decisions `FALLBACK` so a number priced off it says so.

**And the session is what showed that the lattice under it had to be real, too.** Run against the
affine fixture, the largest cost in the game was a lay at `(88, 71)` worth **0.161 W** -- laying
the two instead of the six lets the pone's last five come down, and the pone goes out from 88 on a
24-point hand, so under §5.3's award order the dealer's hand *and* crib are never awarded. Run
against §5.2's bootstrap, the same decision costs **0.0057 W**. The second is right and the first
was an artifact of the fixture: the line that does not end the game leaves the pone on 119, where
it is winning almost as surely as if it had crossed, and only a lattice that is flat in the score
could think otherwise. The fixture valued 119 at 0.586.

**The points column did not move -- it is still 9.8 -- and that is §12.4 in one decision.** The
teachable unit says a catastrophe and the accurate unit says it hardly mattered, because the hand
was already won. A trainer carrying only points would coach this hard and be wrong; one carrying
only `W` would be right and unable to say why. Both, on every decision, is the rule this is the
argument for.

**A total over a partly swept lattice reports its own coverage.** The first honest session ran
eight hands, one of them inside the band, and summed to `nan W` -- correct arithmetic and a useless
report, since most hands are outside the band and one of them poisons the total. `review.totals`
sums the win column over the decisions that *have* one and returns how many that was, so the report
reads `0.1608 W over 24 of 32, 9.85 pts given up`. The points column, which every decision has, is
never affected by a missing price. Both wrong alternatives are recorded in its docstring: summing
an absent cost as zero flatters the session, and propagating `nan` throws away what is known.

**Two seams left open, named rather than fixed:**

  * **The win column goes degenerate near the end of the board.** At `(91, 109)` every rollout ends
    the game, so `W` has zero variance, every cost is exactly zero, and the points column carries
    the only signal -- but `unit` is `WIN` for a play, so nothing is reportable. The advice is not
    wrong, it is absent, and the region where it is absent is exactly where a learner most wants it.
  * **The discard's `W` column needs a grid the older boards do not have.** `loop.save_grid` was
    added after `(0, 0)` and `(120, 120)` were solved, so only the boards solved since carry one
    and the discard falls back to points even at a board that converged. `G` is rebuilt every round
    regardless, so this costs a round rather than a re-solve -- but until then a session's win
    coverage is its *plays*, which is what `reached` reports.

## 13. GUI design

Carried from **version_3's §12**, which is the design version_4 intended to follow and never got to.
version_3 built it: a headless session, two renderers over it, and a review record produced for every
decision whether or not anyone is looking.

§12 owns what a review *says*. This section owns the application that says it, and four things differ
from version_3: both units are reported rather than points alone, the endgame caveat **inverts**, the
uncertainty being gated on has a different source, and the application now sets a residency target
that constrains §11.

### 13.1 The one architectural rule

**The GUI contains no game logic.** It drives the same driver through the same interface the bots and
the ladder use (§6.1, §9.1). A bot implements that interface by calling its policy; the human
implements it by blocking on input. Everything then shares one driver, so spectating, playing and
rating cannot diverge in their understanding of the rules.

A second implementation of cribbage inside the view layer is the standard way a project like this
rots, and version_3 names the specific trap: **seats are fixed and roles rotate**, so using a seat
constant where the dealing role was meant hands the crib, the second count and the pegging lead to
the same seat every hand. It is silent -- the rules engine is untouched, cards are all accounted for,
the deal visibly alternates, hands score plausibly -- and it surfaced only as two *identical* bots
finishing 126-65.

The check that catches it is cheap: **identical players, with the first deal alternating, must be
symmetric.** That is the same check §9.6 arrived at independently, where a control policy against
itself pooled to 0.4997 across a symmetric set of boards. Worth noticing that the project has now
found it twice from opposite ends, which is a reason to make it a standing harness assertion rather
than a thing someone remembers.

### 13.2 Review exists whether anyone is looking

version_3's device, and it carries directly: a **reviewing wrapper** around *any* player -- bot,
human, random -- asks the advisors to price the position, records the review, then delegates the
actual decision untouched.

Three consequences, all of them the point. Spectating a bot game produces the same analysis as
playing one. The driver needs no knowledge that review exists. And the review record is exactly the
per-decision term that §4.4's `epsilon` aggregates (§12.1), so the trainer, the debugger and the gap
measurement are one code path rather than three.

### 13.3 One session, two renderers

Headless game state in one place; renderers are thin views holding no state of their own.

* a **terminal** renderer, stdlib only, enough for debugging and spectating;
* a **windowed** renderer. version_3 used tkinter specifically because it is stdlib, so a GUI added
  no dependency, and that reasoning survives.

Both replay from the game log, so any logged hand -- including one from a large batch where a bot did
something strange -- can be pulled up and stepped through with the value surface attached.

**Hints are off by default.** A trainer that shows the right answer beside every choice is a copying
exercise; the review *after* the hand is the part that teaches. Panels stay one click away, and a
flag opens on the solver's view for anyone who wants it while deciding.

Two implementation lessons version_3 paid for, worth carrying because neither is obvious:

* **The game loop must not run on the UI thread.** The driver owns the loop and calls back for each
  decision, so a human player blocks -- and blocking the UI loop freezes the window. The game runs on
  a worker that never touches a widget and posts back to the main thread.
* **An untagged answer queue is a bug waiting for a click.** Stale buttons stayed live after the last
  card, so clicking one queued a rank as the answer to a question that had already closed, and the
  next hand read it as a discard and crashed. Every request names the kind of answer it wants, drops
  whatever was queued before it was asked, and ignores answers of the wrong kind.

**An EV drill mode, and its unit is the hand rather than the game.** The board-aware trainer teaches
position (§12.2); this one deliberately teaches the other half, and to do that it has to remove the
board rather than merely ignore it. So the mode **deals hands from nil-nil and never finishes a
game**: discard, play, count, deal again.

That is not a simplification of the full mode, it is what the objective already is. The EV model
does not read the board (§5.2), so every hand it plays from nil-nil is the same problem -- which
makes each one directly comparable to the last and makes "you gave up 0.3 points" mean the same
thing on hand one and hand two hundred. A full game would carry a running score the mode cannot
teach anything about, and worse, would invite the learner to reason about a position the advice
behind it is blind to. §12.5's second caveat exists for exactly that gap; the drill closes it by
construction instead of disclosing it.

Four things follow, and each is a reason to build this mode first rather than last:

  * **It needs no band.** The EV model is one artifact and board-free (§5.1), so the trainer and the
    GUI are usable before the sweep delivers anything, and stay usable on a machine that cannot hold
    a band resident (§11). M18 and M19 are decoupled from M15's schedule entirely.
  * **It is denser practice.** A game passes about 9.08 hand boundaries (§9.6) and most of it is
    accumulating score; a drill is all decisions. Every hand offers one discard from fifteen splits
    and four to eight lays.
  * **It is a fixed opponent.** A `band-T` rung gets stronger as the sweep advances, so a learner
    practising against "the model" cannot tell their own improvement from the opponent changing
    underneath them. §9.1 forbids that for a rating table; a learner deserves the same guarantee,
    and §9.1's rung naming already supplies it.
  * **It is the control that makes position visible later.** §12.2's pedagogically interesting
    moment is where the EV-best and `W`-best plays differ. A learner who has drilled the EV answer
    until it is automatic is the one for whom "at 104-112 this discard is wrong" is a lesson rather
    than noise.

The machinery is already there: `rules.hand.play` takes a board and returns a scored hand without a
driver, which is how `bot.audit` and §9.6's award histogram already run hands in bulk. A drill is
that loop with a human in one seat and §13.2's reviewing wrapper around both.

The full-game mode then offers the whole field §9.7 builds for the ladder -- uniform play, the EV
model, and whichever `band-T` rungs exist -- which is one registry rather than two.

### 13.4 Being honest about the advice

The trainer will state numbers with more authority than they deserve unless the interface is built to
prevent it. version_3's rules carry, with one inversion.

**Bucket the display** -- fine, slight, clear error -- rather than showing four decimals of false
precision, and never report a gap smaller than the model's own uncertainty at that state (§12.5).

**A gap must clear its own error bar before it is called an error**, and version_3 proved why by
building it the other way first: ranked by raw regret, *every one of the top twenty* logged pegging
decisions rested on fewer than 30 visits, and 69% of all "clear error" calls did. The largest regrets
in a corpus are manufactured by the model's own ignorance, and they land at the top of the one list a
learner reads first. Ranking by `regret - 2 * se` rather than by regret cut clear-error calls from
5.1% of decisions to 0.6% and moved their median support from 12 visits to 200.

**The uncertainty has a different source here, and version_3 anticipated the handover:** "whatever
replaces the table owes this section an uncertainty estimate." version_5 owes it and has one --
per-board exit `epsilon`, and whether the answer came from the board-aware model or the fallback
(§12.5). That is better than a visit count, because it is a property of the state rather than of how
often a sampler happened to visit it.

**The endgame caveat inverts, and this is the most visible user-facing consequence of the whole
design.** version_3 had to warn that all advice is endgame-blind, that near 121 the recommendations
are wrong in ways a player will immediately notice, and that the interface should say so rather than
let the user conclude the solver is broken. version_5 solves the endgame first (§8.7), so near the
target is where its advice is *most* trustworthy. The caveat does not disappear -- it moves, from
"near the target" to "outside whatever the sweep has reached" -- and the interface should say which
of the two a given board is, because the answer changes as the sweep grows.

### 13.5 Residency, and what has to be resident

**The GUI holding the model in memory is what sets §11's metric**, and that is this section's main
consequence for the rest of the document: a trainer that jumps between boards cannot page a large
artifact off disk to answer one question.

But §12.6 narrows what "the model" means. The full mixed strategy is what the *served bot* needs,
because mixing is what makes it unexploitable; a *review* needs the best action exactly and a cost
per alternative, and a cost may be estimated. Those are different artifacts with very different
sizes, and the full strategy is what makes a board 68.1 MB.

So the requirement should be stated against whichever artifact the GUI actually loads, and §11 should
know which before it optimizes. Unresolved, deliberately: one artifact serving both, two with
different fidelities, or a smaller sweep coverage for play than for review.

### 13.6 Latency

**Serving a move is a lookup, not a solve**, so playing against a bot is interactive at any sweep
coverage -- the board-aware model reads a stored policy and the fallback reads a table. Nothing
solves at the table, which is what reconciles §1's non-goal of interactive latency with §1's goal of
human-versus-bot play.

That is a property of the current design rather than a general truth, and it is what would break
first: any scheme that solves a subgame during play moves solver cost onto the interaction path.
Review is allowed to be slow, and runs after the game on demand.

### 13.7 Profiles and logs

A player gets a folder that accumulates every game they finish, so a later analyzer can look for
patterns across a season of play rather than inside one game: identity and running totals, one line
per game, and the hands themselves in the log format.

**What is stored is hands, not mistakes.** A mistake is a statement about a *policy* -- the gap
between what was played and what the current model would have played -- so freezing it at play time
leaves a catalogue that quietly rots as the model improves. This matters more here than it did in
version_3, because version_5's model changes underneath the user continuously as the sweep advances:
a board reviewed today from the fallback may be reviewed next month from a solved policy. Storing
hands means those reviews are re-derived rather than stale, and §6.7's provenance is what says which
model produced any given historical verdict.

### 13.8 M19's scope, against what version_3 built

version_3's `src/gui/` is 2,622 lines over six modules with 79 tests behind it, and it is the
design this section carries. Scoping M19 is therefore mostly a question of **which of those six
modules version_5 still needs**, because the answer is not all of them.

**Two of them are already built, and not where §14.1 put them.** §14.1 lists `gui/session.py` and
`gui/reviewing.py`; M18 built both, under `trainer/`, because §13.2's wrapper and §12.1's
per-decision record are the same object seen from two sections. The correspondence is exact:

| version_3 | version_5 | state |
| --- | --- | --- |
| `gui.session.ReviewingPlayer` | `trainer.review.Reviewing` | built, 38 tests |
| `gui.session.Advisors` + `load_advisors` | `trainer.advise.Both`, `Discarding`, `Playing` | built |
| `gui.review.MoveReview`, `Severity` | `trainer.review.Review`, `Cost`, `Doubt` | built |
| `gui.session.replay`, `worst_moves` | `trainer.session.review_game`, `Session.worst` | built |
| `gui.session.Session` (live game) | -- | **M19** |
| `gui.terminal`, `gui.tk_app`, `gui.profile` | -- | **M19** |

So `gui/` is the *interactive* half only, and §14.1's tree should lose those two entries rather
than grow duplicates of them. What remains is a renderer problem, not a review problem.

**The one gap in what M19 builds on, and it is in the driver.** version_3's `play_game` took an
`on_hand` callback and its session used it to render between hands; version_5's runs the whole game
internally and returns a `GameRecord`, with no way to observe a hand boundary. A renderer needs one.

The tempting fix is for the session to drive `rules.hand.play` itself in a loop, which is exactly
what `trainer.session.review_game` does -- but that is safe only because a *replay* is told when
the game ended by the record it is replaying. A live session driving its own loop would have to
decide when the target is crossed and when `max_hands` binds, which is a second implementation of
§3.4 inside the view layer and precisely what §13.1 forbids. **So `driver.play_game` gains the
hook**, and it stays the only thing that knows when a game is over.

**What M19 builds, in the order §13.3 argues for:**

  1. `driver.play_game(on_hand=...)` -- a hand boundary the renderers can observe.
  2. `gui/session.py` -- one live game: the field from §9.7's registry in one seat, a human or a
     bot in the other, `Reviewing` around both, and the board carried between hands.
  3. `gui/human.py` -- the blocking player. It implements `discard(state)` and `choose(state)`
     against `PlayerState` like any policy, which is what keeps §13.1 true.
  4. `gui/terminal.py` -- spectate, play, and review a logged game. stdlib only.
  5. `gui/drill.py` -- §13.3's EV drill: hands from nil-nil that never finish a game. **First of
     the two modes to be usable**, since it needs no band and no sweep.
  6. `gui/profile.py` -- §13.7's folders. version_3's layout carries unchanged, including its rule
     that what is stored is hands and not mistakes.
  7. `gui/app.py` -- the windowed renderer, and the largest single piece at version_3's 996 lines.

**Four things the renderers must say that version_3's could not, all of them already computable:**

  * **Both units on every decision** (§12.4), where version_3 showed points alone. `Cost` carries
    both and `Review.unit` says which one the bar was applied in.
  * **Which side of the sweep a board is on.** §13.4's inverted caveat is a per-board question and
    `advise.standing` already answers it -- `NONE`, `UNCONVERGED` or `FALLBACK`, with the board's
    own exit `epsilon`. A renderer that does not display this is claiming uniform authority the
    model does not have.
  * **The coverage of a total.** `Session.total` is over the decisions a solved board reached and
    `Session.reached` counts them, so a session summary reads "over 24 of 32" rather than implying
    the whole game (§12.8).
  * **Nothing below its own uncertainty** (§12.5). version_3 reached this by ranking on
    `regret - 2 * se` over visit counts; `Review.reportable` is the same rule with a better input,
    since a per-board `epsilon` is a property of the state rather than of how often a sampler
    happened to land on it (§13.4).

**Which of version_3's 79 GUI tests carry** is the §7.6 question again, and the split is clean.
The review, severity and ranking tests are superseded -- `tests/trainer/` covers that ground with
version_5's own uncertainty source. What carries is everything about the **join**: that wrapping a
player does not change the game, that hand numbers advance across a game, that seats are kept apart
from roles, that the pegging history reconciles with the score, and that a hand summary's phases add
up to what was scored. Those are §4.3's bug class in the view layer, and they are why version_3
spends a paragraph on it.

**Two implementation lessons from version_3 that are not obvious and are cheap to lose**: the game
loop must not run on the UI thread -- its `tk_app` posts actions onto a queue and pumps them from
the event loop -- and hints stay off by default, because a trainer that shows the answer beside
every choice is a copying exercise (§13.3).

### 13.9 What the first pass built, and the coupling it exposed

Items 1 to 5 of §13.8, plus one module that was not in the plan. A whole game against the served
model -- ten hands, forty decisions priced at sixty rollouts a lay -- reviews in **2 s**, which is
§13.6's claim met rather than asserted.

`gui/advisors.py` is the addition, and it is version_3's `load_advisors` under a different name.
Something has to assemble the advice from what is on disk, and version_5 has more pieces arriving
at more different times than version_3 did: the EV model is one board-free file, a board's `G` is
written as the sweep reaches it, and §5.2's fallback lattice is rebuilt as the band fills. The rule
is version_3's -- **a missing artifact shows no advice rather than refusing the game** -- and what
is board-free is assembled once while what is per board is looked up per hand, so a hand boundary
does not rebuild the frozen tail.

**One artifact had to be promoted out of a scratch directory**: the EV model's `Pegging`, 28.5 KB
and board-free (§12.6). It is what prices a discard in points anywhere outside the band, which is
to say almost everywhere, and it had been living beside a script rather than in `resources/`.

**The coupling, which only integration finds: a rollout's opponent is not a free choice.** §12.6
draws the opponent's hand from the *model's own belief*, and conditions by rejecting any sampled
six the model's discard would not have kept. Against a seat that is not that model -- a uniform
player, a person -- the observed keep is routinely one the belief assigns no mass, every draw is
rejected, and the sampler cannot produce a sample at all. The first drill run against a random
opponent rejected 12,000 of 12,000.

That is not a bug in the sampler; it is the belief being correct about a different opponent. The
fix version_3 would have reached for -- draw uniformly instead -- is the one `rollout` already
refuses in writing, because it is a different game and flatters whichever play beats a random
opponent. So the failure is **typed** (`rollout.Inconsistent`), the advisor **declines** to price
that lay (§12.5 would rather say nothing), and `Reviewing.unpriced` carries the count into the
session summary so a report never implies a decision was reviewed when it was not.

It also settles what a renderer should offer by default: **the served model**, because facing it is
what keeps the play priceable. A learner who picks a weaker opponent gets discard advice and no
play advice, which is a real and explicable state rather than a silent one.

### 13.10 The profile and the window

Items 6 and 7, which finish §13.8's list.

**The log format learned to write itself down.** §13.7 asks for "the hands themselves in the log
format" and `game/log.py` had no serialisation at all, so a profile would have invented one --
which is how a second record of a game appears and then disagrees with the first. It is JSON and a
whole game to a file: version_3 reached for a packed numpy part file because it stored a corpus of
100k games, while a profile writes one game and reads it back months later, so the format that
matters is the one a later reader can still parse. A reader refuses a format it does not know
rather than returning a game missing whatever the new shape added.

**The profile stores hands and re-prices them, and the test for that is a consequence rather than
an assertion.** Freezing verdicts is easy to do and impossible to see: the numbers look right on
the day. So the rule is checked by taking one recorded game and pricing it under two models with
different exploitabilities -- §12.5's bar is what actually moves as the sweep advances -- and
requiring that they disagree about how many decisions are worth reporting. A profile with frozen
verdicts cannot produce that disagreement.

version_3's split on **who held the first deal** carries unchanged, and is worth restating because
it is a pedagogical decision rather than a statistical one: blending the two halves lets the deal
read as skill, which is the one thing a player tracking their own progress must not be shown.

**The window is where the threading rule is load-bearing rather than advisory.** The driver calls
back into a player for each decision, so a human blocks; blocking tkinter's event loop freezes the
window. The game runs on a worker thread, the person blocks on a queue, and the worker posts
closures back to the main thread. Tk enforces the half of this that could otherwise rot silently --
a widget touched from the worker raises "main thread is not in main loop" -- so the contract is
checked by the toolkit on every call rather than by review.

Three defects the window's own tests found, all of a kind that a screenshot would not show:

  * `self.start` named both the start button and the method it called, so the button called
    itself;
  * a prompt could be answered twice. The worker takes exactly **one** value off the queue, so a
    second click is read as the answer to the next question and every decision after it is off by
    one -- silent, legal, and wrong from that point on;
  * the handler for a dying worker captured its exception by closure. Python clears the name at
    the end of the `except` block, so the deferred call raised `NameError` from inside the handler
    and lost the original failure at exactly the moment it was needed.

**Phrasing is shared rather than duplicated** (`gui/phrasing.py`). Two copies of "how a review is
worded" would drift, and the drift would be in the direction that matters: one renderer would keep
gating on the model's own uncertainty while the other quietly started printing decimals.

**Every mode is reachable from every renderer.** The drill landed in the terminal first and was
reachable only there, which made §13.3's argument for building it first -- that it is the mode a
learner can use before the sweep delivers anything -- true of the wrong renderer. The window now
carries `play`, `drill` and `spectate` as a control beside the hints box, and the same three as a
positional argument.

A drill has no end of its own, so the start button becomes a stop button and the worker **watches a
flag rather than being killed**: it stops between hands, never mid-decision, and never with a
person's answer half-taken off the queue. Nothing about a drill reaches a profile, because §13.7
records games and a drill produces none.

**Four things a person using it asked for, each of which was a gap rather than a preference:**

  * **The play and the show were invisible.** The pile was text and was redrawn only when this
    seat was next asked something, so the opponent's cards appeared late and the last lays of a
    hand never appeared at all -- and the show had no drawing whatever. The session gains an
    `Observing` wrapper, §13.2's device again for a reader that *draws* rather than prices: the
    only callbacks a session otherwise has are its own prompts and the hand boundary, and between
    those two a whole play happens. The show is drawn from the hand itself and gated on a
    `continue`, since otherwise the next deal lands on top of it.
  * **The drill never said which role you held.** It alternated correctly and reported the role
    afterwards, which is the wrong end. A drill starts every hand from nil-nil, so unlike a game
    there is no board to read the role off -- it has to be *said*, and `Drill.role_of` answers it
    before the deal. Pinning it (`rotate=False`) drills one role on purpose.
  * **The selection was invisible.** A border drawn on the card's own label through
    `highlightbackground` is simply not painted by macOS Tk: the card was selected, the throw was
    armed, and nothing on screen had changed. Each card now sits in its own frame and the frame
    carries the selection.
  * **The hand was unsorted.** Sorting it collides with something already settled -- a typed
    position indexes the hand, so sorting the display alone moves every position by a card while
    keeping every move legal. The fix is not to sort in the renderer: `gui.human.shown` is the one
    order, used by the drawing *and* the parsing, so the two cannot disagree. A pile is left in
    the order it was laid, because there the order is the information.

**Five more, from playing it.** Each was a gap rather than a preference, and the fourth was a
defect in what the interface *said*:

  * **A forced lay was played without you.** §5.10 is right that one legal card is not a decision
    and it is still never priced as one -- but the card has to go down visibly, and a turn that
    passes without the person acting reads as the interface having skipped them. `Human` asks
    anyway and the answer is the only card there is.
  * **The crib was chosen over the last hand's table.** Clearing on the first throw of the next
    hand meant the previous pile and show sat above the cards being chosen, at the one moment
    they are pure distraction. `continue` owns the clearing now, which is also what it is for.
  * **A drill counted points scored.** Points scored over a session measures the *deal*: a good
    hand scores well however it is played. What a drill is for is the gap between what was played
    and what the model would have played (§12.1), which is the only number in the mode that is
    about the person. The headline is now cumulative error, per hand as well as in total.
  * **The totals did not reconcile with the list.** A session showing three mistakes worth 4.07
    announced 6.16 given up, because `given_up` summed every decision while only the reportable
    ones were printed. The missing 2.09 was twelve costs under the board's own bar -- which §12.5
    says are not costs at all, since the model cannot tell them from zero, so a dozen added
    together is accumulated model error wearing a total. The headline is now over what was shown,
    with the rest counted beside it. `totals` still sums everything for §12.1's decomposition.
  * **The log was unreadable exactly when it mattered.** Packed, the felt grew with the hand and
    squeezed the log to a few lines; the two now share a sash the person can drag.
  * **The cards were hard to read**, and the reason was the downscaler rather than the source.
    `PhotoImage.subsample` is nearest-neighbour: reaching a card in hand from a 691x1056 asset
    meant keeping one row in six and discarding the other five, so pips and court cards came out
    aliased. The deck is now resampled from the **full-resolution** source with a Lanczos filter
    where Pillow is present, and §13.3's stdlib promise is kept by falling back to `subsample`
    where it is not -- losing Pillow costs sharpness and nothing else. The cache directory is
    named for the filter, so gaining or losing Pillow rebuilds rather than reuses: the files are
    indistinguishable by name and very distinguishable to read.

    Measured against an area-averaged reference, mean per-pixel error falls from **23.5 to 4.9**,
    and the excess high-frequency energy that aliasing adds falls from 61.0 to 47.0 against a true
    46.1. Cards also grew, 86x132 to 110x168. The whole deck builds in about a second, once.

    Bigger cards then did not fit beside a three-row show, and that took two passes to get right.
    The first found one cause -- the hand was still on the table during the counting, reserving a
    full card's height for one stale card, when the show lists the whole keep anyway -- and
    shipped while the table still wanted 910 pixels of a 639-pixel pane. What gives when a pane
    is short is whatever was told to expand, which here was the counting, so the play clipped and
    then the crib row vanished entirely.

    **A card's size should follow what it is for.** The remaining cost was drawing the opponent's
    *face-down* backs from the hand's deck: 172 pixels to say nothing, at the size of the cards
    you are reading. There are now three decks -- the hand at 168, the table at 104, the counting
    at 78 -- and the table wants 752 where it has 622, with every element measured on screen
    rather than inferred from the layout.

    **The whole hand is reviewable at once**, which is the property worth stating because it is
    what a person is asking when the counting appears: the pegging pile stays up beside both
    shows and the crib, and the buttons stay under them. Checked at the *minimum* window size,
    since that is where it fails first, against real pixel positions -- the reported bug was a
    table that looked right and clipped.

    **Then it arrived a third time, and the third report found the actual cause.** Twice the fix
    had been to make the contents smaller or to reorder who gives way, and twice that only moved
    which thing lost: once the buttons fell off the bottom, once the counting vanished, and once
    the opponent's cards came out as slivers a few pixels tall beside an empty expanse where the
    pile should have been. Screenshots settled it. The table was simply **not being given the
    height a hand needs**: the two panes shared the window evenly, the table came out at 418
    pixels against contents wanting 554, and whichever row carried the slack -- the pile under
    `grid`, the backs under `pack` -- was crushed to nothing.

    So the floor is computed rather than guessed. `App._needs` adds up what the *play* requires,
    which is the binding case and not the counting: while a hand is going the table carries the
    opponent's cards, the pile and your own hand at once, where the counting has replaced two of
    those with its three rows. That number is the table pane's `minsize`, and the log is the pane
    that gives.

    The table is also laid out on a **grid** now, with the frames that hold cards sized from the
    deck rather than from whatever their children happen to request, and told not to resize to
    them. That is what stops a row of card-sized labels reporting itself as eleven pixels. Only
    one row carries weight, and it is the pile. Verified in a live drill at three window sizes
    down to the minimum: the backs stay a card tall, the pile stays whole, all three counting rows
    are on screen and so is the button.
  * **The pone could not see the cut before leading to it.** The pile was drawn only once there
    was something to draw beside the starter, and the pone leads -- so the first time it saw the
    card the whole hand is counted against was *after* it had already played to it. The cut is
    public from §5.3's event 1 and belongs on the table before the first decision that turns on
    it, which is the lead. The terminal had this right already, which is the argument for the
    renderers sharing their phrasing being worth extending to what they draw.
  * **`continue` was clipped off the bottom of the table**, at exactly the moment it was the only
    button that mattered. Tk hands out space in packing order and clips the leftovers, so
    whatever is packed *after* a frame that grows is what disappears -- and what grows here is the
    show, three rows of cards that appear only once the hand is over. The controls are now
    reserved from the bottom edge before anything above them is laid out, the show is the one
    thing allowed to give, and Return or space does whichever button is live. The regression test
    sizes the window small, fills the show and measures the button against the table's edge,
    which the old layout fails by 43 pixels.
  * **The pile said what was played and not what it scored.** The awards are one sequence for the
    whole hand and do not say which lay produced which, so the recorded play is replayed through
    `rules.play.Play` -- attributing them from the cards would be a second scorer in the view
    layer, which is what §13.1 forbids. The numbers go **in the gap the card is lifted by**: yours
    sit low so their scores go above them, the opponent's sit high so theirs go below, and the row
    costs no extra width or height. Only at the counting, since during the play a number beside
    the last card is a hint about the next one (§13.3).
  * **A replay could come up empty.** The pile was rebuilt by zipping `public` against `played`,
    which assumed the two always agree -- and a zip that is wrong is not wrong by one card, it
    yields *nothing*, so a position with a play in it replayed as a bare table. `played` is the
    play and is what gets iterated; `public` only decorates it with the slot and the count.
  * **The pegging pile said what was played and not who played it**, and it ran the series
    together. Both are information the row was throwing away: a card sits low if it is yours and
    high if it is not, and a rule is drawn where the count went back to zero. That second one is
    §5.3's go, drawn -- without it eight cards read as one run that does not add up, and the
    reader has to recount pips to find where it broke.

**And a mistake can be walked back to.** A verdict without the position it was made from leaves a
learner with a number, so `Review` carries the `PlayerState` it was priced at -- a reference, not a
copy, defaulted to `None` so a caller pricing in bulk pays nothing. The window lists the reportable
decisions as they happen and puts the hand back on the table when one is picked, with what was
played marked, the best move marked beside it, and every alternative ranked. That per-action view
is what §12.3 allows *after* the fact and §13.3 keeps off the live prompt. The phrasing changed
with it: `against 9H QS` reads as a comparison, and what a person needs is the move named -- `best
was 9H QS, you 2C JD`.

**A sixth defect, found only by running the tests together.** A `PhotoImage` or a `StringVar`
finalised after its Tk interpreter is destroyed calls into freed memory and aborts the process --
`Fatal Python error`, not an exception. Every window test passed alone and the file segfaulted. The
fixture now collects before destroying, while the interpreter that owns those objects is alive.

That was half of it. The other half survived as an *intermittent* abort, and the cause is a
property of the threading split rather than of the tests: **a worker blocked on a prompt holds the
whole window.** It is waiting on an answer that is never coming, and through `Asking` it keeps the
`App`, its decks and its variables alive past the interpreter that owns them. Closing the window
mid-hand does exactly this in the product, so the fix belongs there: `App.close` unwinds the
worker with a sentinel that `Asking` raises `Stopped` on, drops the decks, and is wired to
`WM_DELETE_WINDOW`. The fixture calls it too. Four consecutive full runs, no abort.

That earlier change found the fourth defect of the same family as §13.10's three, and the most
instructive:
the worker read the mode from a `tk.StringVar`. A `StringVar` is a Tk object, so reading one off
the worker is the same violation as touching a widget there -- and Tk raises on it, which is how it
was found rather than shipped. The mode is now snapshotted on the main thread by `start` and the
worker reads a plain string. The lesson generalises past this one variable: **a widget is not the
only thing that belongs to the main thread**, and the rule has to be stated about Tk objects. The
role control, added later, is snapshotted the same way for the same reason.

### 13.11 Using it

Two renderers over one session, three modes in each. Nothing below is a separate program: the
window and the terminal drive the same `gui.session.Session` and the same rules (§13.1).

```
python -m version_5.src.gui.app                  # a window, playing a game
python -m version_5.src.gui.app drill            # a window, drilling hands from nil-nil
python -m version_5.src.gui.app spectate

python -m version_5.src.gui.terminal             # the same three, without a window
python -m version_5.src.gui.terminal drill --hands 20
python -m version_5.src.gui.terminal spectate
```

Both accept `--seed N` (a game is re-derivable from it, §9.2), `--hints`, `--no-advice`,
`--draws N`, and `--profile NAME`. The window also takes its mode from a control beside the hints
box, so it can be changed without restarting. The terminal drill adds `--hands N` and
`--role alternate|dealer|pone`; the window has the same role control and runs until stopped.

**What the modes are for.** `play` is a game against the served model. `drill` is §13.3's mode --
hands dealt from nil-nil that never finish a game, so every hand is the same problem and the
hundredth is comparable to the first; it is the one to start with, because it needs no band and no
sweep. `spectate` runs two bots and reviews both, which is what a logged oddity gets pulled up in.

**A drill says which role you hold before the hand, and lets you pin it.** Dealing and being dealt
to are different problems -- the crib, the lead and the order of the count all move -- so the deal
alternates by default and `always dealer` or `always pone` drills one of them deliberately. It has
to be *said* rather than inferred, because a drill starts every hand from nil-nil: there is no
board to read it off, which is exactly the property the mode is built around.

**Starting costs about eight seconds**, almost all of it rebuilding §5.5's frozen tail. What
happens after that is lookups, not solves (§13.6): a whole reviewed game is about two seconds at
sixty rollouts a lay. `--no-advice` skips the load entirely and plays with no model at all, which
is the fastest way to check the rules are behaving.

**At a terminal you answer by naming cards or by position:**

```
  board: pone 12 - dealer 9
  your six: [1] 5H  [2] 5S  [3] JD  [4] 2C  [5] 9H  [6] KD
  throw 2 to the crib: 5H JD
```

`5H JD`, `1 3` and `1,3` all mean the same throw. A lay takes one card the same way. An answer
that is not legal is refused with the reason and asked again -- `-- you do not hold AS` -- rather
than being guessed at, because a misparsed answer that happens to name a legal move plays a card
nobody chose and nothing downstream would report it.

**In the window you click.** Cards in hand carry a click; selecting for the crib raises the card
and puts a gold surround on it, and arms the `throw` button once exactly two are chosen. Clicking a
selected card puts it back. During the play only legal cards respond -- an unplayable card is drawn
greyed. A drill's start button becomes `stop`, and stopping takes effect between hands rather than
mid-decision.

**The hand is drawn sorted, and a typed position means the sorted order.** They are the same order
by construction (`gui.human.shown`) rather than by two renderers agreeing to sort the same way.

**The play and the show are drawn as cards.** Every lay appears the moment it goes down, whoever
made it, with the starter to its left and the running count beneath. **Your cards sit low and the
opponent's sit high**, and a vertical rule marks where a series ended -- the count back at zero
after §5.3's go -- so the row can be read without recounting it. When the hand ends, each seat's
keep is laid out beside the starter with what it counted, and the crib under them -- then the
window waits on `continue`. Without that gate the next deal lands on top of the show, which is the
part of a hand a person most wants to read and the part that goes by fastest, since nobody is
asked anything during it.

**Afterwards the mistakes are a list you can walk back through.** Picking one puts that position
back on the table as it stood, with what you played marked, the best move marked beside it, and
every alternative ranked underneath. The cards there are dead: it is a position being looked at,
not one being played.

**Hints are off by default and that is deliberate** (§13.3): a trainer that prints the answer
beside every choice is a copying exercise. The review after each hand is the part that teaches, and
it is always shown.

**Reading a review line.** Two of them, from a real game:

```
discard: clear error -- +4.08 pts; best was 5C 7C, you 2C JD
    [outside the swept band; bar 0.01845 points]
play: clear error -- +2.17 pts / +0.0410 W; best was 5C, you 9H
    [outside the swept band; +/- 0.0193]
```

  * `clear error` is §13.4's bucket, and **the bucket is the number** -- `fine`, `slight`, `clear
    error`. The decimals are shown too, and they imply a resolution the model does not have.
  * `+2.17 pts / +0.0410 W` is §12.4's pair. **Points lead**, and which one leads is a separate
    question from which one is accurate: `W` is the accurate unit and points is the one a person
    can act on and carry into the next hand, so the headline is points and `W` follows where a
    solved board supplied it. A line with points alone is one where none did. The cost is still
    *gated* against whichever unit the model optimised (§12.5) -- displaying and gating are
    different questions, and the bar printed at the end of the line says which unit it was in.
  * `best was 5C` is what the model would have done, read from the stored strategy's support and
    not from the sample (§12.6). In the window, picking that decision out of the mistakes list
    puts the position back on the table with every alternative ranked.
  * `outside the swept band` is §12.5's doubt, and it is the caveat §13.4 **inverts**: version_3
    had to warn that advice near the target was worst, and here near the target is where it is
    best. Outside the band the answer is the EV model's, priced in a unit it was not optimised
    for. The other two readings are `the board did not converge` and nothing at all, which means
    the board was solved and met its bar.
  * `bar 0.01845 points` is the model's own exploitability at that state. **Nothing under its own
    bar is reported**, so a line appearing at all means the cost cleared it.
  * `+/- 0.0193` is the standard error where the cost was sampled, which a lay always is.

**What the `W` figure is, because it reads like a rate and is not one.** A drill's headline ends
with something like `0.0216 W across 1 priced against a board`. That is a **sum of win probability
given up**, over the decisions a solved board was able to price -- not a win rate, not a
denominator, and not a count of games. Two things keep it small and worth reading carefully:

  * **It is a sum over independent hands, not a game.** A drill deals every hand from nil-nil
    (§13.3), so the hands are not stages of one contest and the total is not "games lost". It is
    the cost in the accurate unit, added up, and it is comparable across drills because each hand
    is the same problem.
  * **Most drill decisions have no `W` at all**, which is what `across 1` is saying. The discard's
    win column needs the board's grid and nil-nil does not have one (§12.8), so at the moment only
    the *plays* -- priced by rollout against §5.2's bootstrapped lattice -- carry one. The points
    column carries every decision, which is why points lead.

A session ends with what it cost, over the decisions it actually named:

```
4.07 pts given up over 3 of 15 decision(s), 0.0331 W over 1 of them
```

**`3 of 15` is the part to read.** Twelve of those decisions cost something under the board's own
bar, and §12.5 does not report those -- the model cannot tell them from zero. So the headline is
the sum of the lines printed beneath it and nothing else, which is what makes the two reconcile.
The `W` clause carries its own coverage for the separate reason in §12.8: the points column exists
for every decision and the win column only where a solved board reached it.

**`--profile NAME` keeps a folder of finished games** under `resources/profiles/`, with running
totals split by who held the first deal -- blending them lets the deal read as skill. What it
stores is hands, so the games are re-priced against whatever model is current when they are asked
about, rather than carrying today's verdict forever (§13.7). Drills are not recorded: §13.7 keeps
games and a drill produces none.

**When advice is missing it says so rather than failing.** A board with no stored `G` gives points
and no `W`; a board outside the band says so on every line. One case is worth knowing about because
it looks like a bug and is not: **choosing a weak opponent turns the play advice off.** A lay is
priced by sampling the opponent's hand from the model's own belief (§12.6), so a seat that is not
the model can hold a keep the belief cannot explain, and the honest answer is then no price rather
than a wrong one. The count of those decisions is on the session line.

## 14. Software layout

Where the files go. §1.3 already settled that version_5 imports nothing from version_4, and §7.6
settled which tests carry; this section gives the contracts addresses and turns the layering into
rules a linter could check.

Organized around **this document's sections** rather than around version_4's package names, so a
reader who knows the design knows where to look.

### 14.1 The tree

```
version_5/
  DESIGN.md
  src/
    jit/              §6.6  the compiled implementations, owned once and shared
      cards.py              what a card is worth, and its rank and suit (§3.1)
      play.py               the play, the go, the reset -- the rules a solver walks (§3.2)
      hand.py               §5.3's award order, and who crossed first (§5.6)
      isomorphism.py        Waugh index and unindex; the class quotients (§6.3)
      sorting.py            insertion sort over a small fixed count
      ranking.py            binomials and colexicographic rank
      dealing.py            shuffle, take, draw from a CDF
      table.py              the open-addressed map, generation stamps optional
      pack.py               the one packed-key schema
      holding.py            a holding and its operations, in one representation
      advance.py            advance a board by an ordered award, splitting off crossings
    rules/            §3    the game itself; imports only `jit`
      cards.py              the integer card, and the value-versus-rank split (§3.1)
      size.py               ranks, suits, target -- the game's dimensions as parameters (§3.1)
      seats.py              Seat, hero/villain, and the seat-versus-role distinction (§13.1)
      show.py               the show, including the crib's flush rule and nobs (§3.3)
      play.py               a readable view over `jit/play.py`; **no rules live here**
      hand.py               a readable view over `jit/hand.py`; likewise
    state/            §6.1  three states, and the projection between them
      observer.py           everything
      solver.py             what a solver needs to define its game
      player.py             what one seat may legally see; the invariant lives here
    game/             §3.1, §3.4
      driver.py             hands until the target, the deal alternating, an opening score (§9.6)
      log.py                the record, replayable, carrying provenance (§6.7)
    oracle/           §7.1  slow, obvious, and built first
      score.py              a real deal scored through the rules
      exact.py              exhaustive solves at small sizes (§7.2)
    model/            §5    the model
      leaf.py               the ordered award sequence, and what it resolves (§5.6, §6.4)
      objective.py          the leaf functional: points, or W (§5.1)
      window.py             the public states plies 1-4 can reach (§5.5)
      head.py               the CFR solve over the window (§5.5)
      tail.py               the frozen continuation past it (§5.5)
      tabular.py            the trained pegging model the continuation is defined by
      discard.py            the discard stage and its crib basis (§5.4)
      board.py              one board solved: the inner loop (§5.8)
      converge.py           epsilon, the damping schedule, the stopping rule (§4.4, §5.9)
    sweep/            §8    every board, in order
      order.py              the lattice as two arrays (§6.2)
      run.py                diagonals, workers, and the outer loop (§8.2, §5.8)
      resume.py             checkpoints, and what one has to contain (§8.3)
      invariants.py         monotonicity and antisymmetry (§8.5)
    store/            §6.7, §11
      artifact.py           provenance, digests, resumability -- the convention
      cache.py              generate once, store, reuse
      policies.py           solved boards, on disk and resident (§11)
    bot/              §6.1, §9.1
      bot.py                one object with train and serve; temperature is a parameter
      fallback.py           the board-aware / EV seam (§5.2)
      coverage.py           what a served model reports about itself (§6.1)
    ladder/           §9
      pairs.py              paired games (§9.2)
      rating.py             Bradley-Terry on the score, and the LOS matrix (§9.3, §9.4)
      sizing.py             how many pairs a claim needs (§9.5)
      at_board.py           games started at a score (§9.6)
    trainer/          §12    built at M18; §13.2's wrapper lives here, not under `gui/`
      review.py             per-decision cost in both units, and what is noise (§12.4, §12.5)
      advise.py             the discard read from artifacts; the lattice a review values through
      rollout.py            the play, sampled, because nothing stored gives it (§12.6)
      session.py            a logged game replayed and priced (§12.7)
    gui/              §13    M19, and the interactive half only (§13.8)
      session.py            one live game; no rules live here (§13.1)
      human.py              the blocking player, against `PlayerState` like any policy
      advisors.py           the advice assembled from whatever is on disk (§13.9)
      drill.py              §13.3's EV drill: hands from nil-nil, never a finished game
      phrasing.py           how a review is worded, shared by both renderers (§13.4)
      assets.py             the card images, scaled once to disk
      terminal.py           the stdlib renderer
      app.py                the windowed renderer, and §13.3's threading rule
      profile.py            per-player game records (§13.7)
  tests/              mirrors src/
  resources/          artifacts, with provenance (§6.7); `artifact.RESOURCES` points here
```

**Test paths mirror source paths**, so `src/rules/show.py` is tested by `tests/rules/test_show.py`
and nowhere else. The alternative -- grouping tests by theme -- turns "is this module covered" into a
question someone has to search to answer, and §7.6's split between specification and structure only
works if you can see which module a test is speaking about.

### 14.2 What the tree says that prose did not

Four things are visible here and easy to miss elsewhere.

* **`mini_pegging` is gone.** The mini game is `rules/size.py`, threaded into `jit/play.py` as a
  packed `rules` array because a frozen dataclass cannot cross into a kernel, which is what §7.2 means by the mini
  game being the same kernels at small settings rather than a parallel package.
* **`score_histogram` is gone**, and did not become one file. Its four responsibilities went to
  different places: the show distributions to `model/discard.py`, the crib distribution with them,
  the phase tables into the leaf, and the flush-conditioned shows into `rules/isomorphism.py`'s class
  choice (§6.5). A package disappearing into several is the normal shape of a replacement, and it is
  worth showing rather than asserting.
* **`lattice/` is gone and its *order* survives**, as `sweep/order.py`. §6.2's point was that the
  ordering is load-bearing even though the module is not.
* **`aggression.py` and a separate serving layer are gone**, per §4.7 and §6.1.

### 14.3 The layering rules

What may import what, in order. Each layer may import the ones above it and nothing below.

| layer | may import |
| --- | --- |
| `jit/` | nothing in this tree |
| `rules/` | `jit` |
| `state/` | `rules` |
| `game/` | `rules`, `state` |
| `oracle/` | `rules`, `game` |
| `model/` | `rules`, `jit`, `state` |
| `store/` | `rules` (for digests) |
| `sweep/` | `model`, `store` |
| `bot/` | `model`, `store`, `state` |
| `ladder/`, `trainer/` | `bot`, `game` |
| `gui/` | `trainer`, `ladder`, `game` |

**The rule that matters most: `oracle/` imports nothing from `model/`.** That is the entire point of
it (§7.1). An oracle that shares code with the thing it validates cannot disagree with it about the
shared part, and version_4's central failure was references that were themselves unvalidated. This is
one line in a linter and it is the cheapest correctness guarantee in the project.

**Audited at M0, with one violation found and closed.** "What a rank is worth to the count" existed
twice -- `Size.value` in Python and the play kernel's own copy -- which is version_4's failure in
miniature. It now lives in `jit/cards.py` and `Size.value` delegates, at a cost of 1.39 us against
0.09 us per Python call, which is irrelevant because nothing in the solver's path makes that call.
**§6.5 makes no exception for one-liners**: a rule short enough to retype is a rule short enough to
retype differently. Two things that *look* like duplicates and are not: `show.runs` against
`play.run_points`, and `show.pairs` against `play.pair_points`. The show counts a whole holding with
multiplicity; the play counts the last cards laid in sequence. Different rules, similar names.

**The split between `jit/` and `rules/` is where §6.5's one-implementation rule is kept.** A rule a
solver *walks* -- the play, the isomorphism -- is compiled and lives in `jit/`, because a readable
copy beside it is how a project acquires two implementations that can disagree. A rule that is
*computed once into a table* -- the show -- can stay plain Python in `rules/`, since nothing walks
it. What is left in `rules/` for the compiled half is a thin view: it holds the arrays, names the
seats, and turns award rows into something a failure can be read from. **If a rule appears to be in
`rules/play.py`, that is a bug**, and the fix is to move it down rather than to keep both.

Two more worth enforcing rather than intending. **`gui/` imports no rules**, which is version_3's one
architectural rule (§13.1) written as a dependency. And **`jit/` imports nothing**, so the rules a
solver walks can be read without reading the solver -- which is what makes §3 a specification rather
than a summary.

### 14.4 Where the sizes are

For anyone deciding what to build first, the artifacts and their scale:

| | |
| --- | --- |
| solved policies | 68.1 MB a board resident, 4.85 MB compressed; 14,641 boards (§11.1) |
| the tail | three arrays over 490M entries in version_4, 3.4 GB; one object here (§6.4) |
| the `W` surface | 121 x 121 x 2 floats -- trivial, and the thing everything else exists to produce |

The last row is worth staring at. The output of the entire project is 117 kB; everything else is the
machinery for computing it, and the policies are kept because a surface cannot be played (§11).

## 15. Project risks

Distinct from §10. Those are the model's known distance from truth; these are the things that could
make version_5 not worth finishing, or finish it in the wrong shape. Where a risk has a measurement
that would resolve it, that measurement is named.

version_5's risk profile is very different from version_4's, and the difference is the point:
version_4 was mostly at risk of being **wrong**, and version_5 is mostly at risk of being
**unaffordable**. §15.5 lists what that shift retires.

### 15.1 The main risk: the solution is not computationally feasible

Two failures, separable, and either alone changes the shape of the project.

**Time.** The full lattice is **56 days on three workers** at version_4's speed (§8), and that is a
floor rather than an estimate, because 990 s bought a board that had not converged. Reaching a
fortnight needs 4x and a week needs 8x. §6 is where the improvement has to come from, and §6.6
already records that the obvious lever is spent: version_4's 990 s is *already* the linearized,
compiled, `float32` number, and linearizing bought 3x against a predicted 8x because the head is
bandwidth-bound rather than overhead-bound.

**Size.** The full lattice is about **1 TB resident** at `float32`, against a trainer that wants to
hold the model in memory (§13.5). Compressed at rest it is 71 GB, which is fine -- so this risk is
specifically about residency, and §11 is the whole response to it.

**What makes both survivable rather than fatal**, and it is the single most important de-risking
decision in the design: the EV model is the fallback, so **a partial sweep is a product** (§8.7).
Whatever the sweep has reached is board-aware and the rest is EV-optimal, and the sweep visits the
most valuable boards first because the induction order forces it to. A version_5 that solves a
tenth of the lattice ships a working, better bot. That converts a feasibility failure into a
smaller product rather than no product.

**Resolved by**: running the sweep over a real band early rather than late, and reading the rate off.
version_4 never did this, which is why every number above is an extrapolation from three boards.

### 15.2 Risks to the premise

* **The whole-game gain may be small.** The board-aware model was measured at **+0.098 win rate per
  visit at the corner**, which is large -- but weighted by occupancy the whole-game effect is bounded
  above by `10.5% x 0.098 = 0.010` and is certainly less, because the gain shrinks away from the
  corner where the EV model is less wrong. So the honest position is that the full sweep might buy
  well under one point of win rate for 56 days of compute. A good epistemic outcome and a poor
  project one. **Resolved by**: sweeping a band, rating it on the ladder at §9.6, and extrapolating
  before committing to the rest.

### 15.3 Risks to the method

* **`epsilon <= 1e-3` may be unreachable.** It is roughly **five times tighter** than version_4
  achieved on the pegging stage alone, before any discard term, and version_4's corner boards never
  met even their much looser stopping tolerance. If it is unreachable the target moves, which is
  survivable -- but a target that moves after the fact is not a target.
* **The convergence budget is unknown, and it multiplies §15.1.** Nobody knows how many outer rounds
  a board needs, because version_4 capped rather than converged. If the answer is 30 rather than 8,
  the 56 days becomes 200. **Resolved by**: converging a handful of boards properly, at the corner
  and mid-board, before sizing anything.
* **The order-aware leaf may be expensive.** §5.6 requires it and §6.4 owns how far the ordering has
  to reach. version_4's retrofit cost 980 MB for a four-ply horizon and still fell back beyond it. If
  the reach has to be large the leaf dominates memory -- and memory is what caps worker count, so
  this risk feeds directly into the time risk.
* **The frozen continuation may be worse than assumed.** Unmeasured (§10.1), and version_4 never ran
  the comparison: its retraining stage was off by default and absent from the win-rate solver
  entirely. This is the approximation most likely to be underestimated, because a four-ply window is
  a cost boundary and it is easy to start believing it is a modelling claim.
* **`float32` may not survive the iteration count.** §6.9: regret and strategy sums accumulate, and
  `float32` is comfortable at hundreds of updates and not obviously comfortable at hundreds of
  thousands -- which is what reaching a tighter `epsilon` implies.
* **The size parameterization may cost speed.** §7.2 makes the mini game the same kernels at small
  settings, which is what makes correctness checkable; if it slows the compiled path meaningfully the
  approach does not survive, and §6.6 says that check decides it.
* **The seam is visible.** §5.2 partitions the board, so at adjacent states the model plays for
  different objectives. Nothing forces the two policies to agree near the boundary, and a
  discontinuity can look incoherent to a reviewer (§12) and gives an opponent who understands it
  something to aim at.

### 15.4 Risks to the schedule

* **If the rewrite is weaker, nothing would notice.** §1.1 *assumes* version_4's relative performance
  rather than re-measuring it, and §1.3 makes the ladder unable to score version_4's models. So the
  correctness tests can pass, the ladder can be internally consistent, and the resulting bot can be
  quietly worse than version_4's with no instrument pointed at the difference. This risk is created
  by a design decision rather than discovered, which is the reason to write it down. **Partial
  mitigation**: §7.4's check that a model's reported value matches what it actually scores is
  version-independent, so a large regression would show up as a value that does not match play.
* **The reimplementation consumes the schedule before the sweep starts.** Rules, isomorphism, the
  driver, the ladder harness and the oracle are all re-derived work producing no new answer, and §8's
  sweep is the only thing that produces the actual deliverable.
* **The rebuild reconstructs what §6.5 said to leave behind.** Familiar code is easy to rewrite from
  memory, and version_4's is familiar.
* **Scope.** The trainer (§12), the GUI (§13) and the software reduction (§6) are each independently
  justified and each independently able to consume the whole schedule.

### 15.5 What version_4's risk list retires

Worth recording, because these were live risks in version_4 and their removal is a large part of what
this version is for.

| version_4 risk | why it is gone |
| --- | --- |
| kernel sampling error swamping `W`, amplified toward the terminal | `W` is solved per board, not induced from a sampled kernel (§10.3) |
| the histogram boundary coming back too wide to expand | there is no boundary; the leaf carries order everywhere (§5.6) |
| the mass being diffuse, so no small set of states carries it | the full sweep selects nothing, so concentration is irrelevant |
| the kernel being derived from EV self-play but used to value `W` play | no kernel in the `W` path at all |
| the instrument being unable to see the effect | §9.6 measures at a board, where the effect is 0.098 rather than 0.0001 |

The central hypothesis is also no longer a risk in the form version_4 carried it: playing for win
probability beats playing for points by a margin the ladder can resolve. §15.2 is the residual, and
it is about *magnitude over a whole game* rather than about existence.

### 15.6 Assumptions accepted rather than mitigated

Recorded next to the risks so nobody re-derives them as discoveries later:

* **`epsilon` as the sum of per-stage gaps** rather than the joint best response (§4.4), justified at
  convergence and adopted because the joint quantity is not tractable;
* **the frozen continuation** past ply four (§5.5);
* **the crib basis factorization**, which treats the crib's contribution and the play as
  conditionally independent given the keep when they share the starter (§10.1);
* **transitivity of strength** (§10.2), with the LOS matrix as the standing check.

## 16. Project milestones

The build order from §1, given deliverables, acceptance conditions and estimates. Levels of effort
are in **focused days of implementation** and **exclude compute**, which is tracked separately in
§16.4 because it is the larger number.

### 16.1 What gates what

Most of this list has hard dependencies, and building it in a different order is how version_4 ended
up validating derived numbers against other derived numbers (§7.1).

```
rules + oracle  ->  shared machinery  ->  the EV model  ->  the win-rate model
                                              |                     |
                                              +--------> the sweep <-+
                                                             |
                                    storage, ladder, trainer, GUI
```

The EV model comes before the win-rate model deliberately: it shares all of the infrastructure and
has the simpler objective (§5.1), so it is the cheapest way to find out whether the shared design
holds. A win-rate solver built first would be debugging two things at once.

### 16.2 The milestones

| # | deliverable | done when                                                                                                                   | LoE |
| --- | --- |-----------------------------------------------------------------------------------------------------------------------------| --- |
| **M0** | rules engine, with size as a parameter (§3, §6.5) | exhaustive at mini sizes; hand-worked cases at full size; **one** implementation, not two                                   | **3-4 d** |
| **M1** | the oracle (§7.1) | it scores real deals through the rules and imports nothing from `model/` (§14.3)                                            | **1-2 d** |
| **M2** | suit isomorphism, Waugh (§6.3) | index and unindex round-trip exhaustively at mini sizes; class counts match §3.6                                            | **2-3 d** |
| **M3** | driver, log, and an opening score (§3.4, §9.6) | a game plays and replays bit-identically; identical players with alternating deal come out symmetric (§13.1)                | **2 d** |
| **M4** | the three states and the invariant (§6.1) | a player state cannot reach the opponent's cards, enforced by the type rather than by review                                | **1-2 d** |
| **M5** | shared compiled primitives (§6.6) | the five duplications from the audit exist once each                                                                        | **2-3 d** |
| **M6** | the artifact and caching convention (§6.7) | an artifact refuses to load against a changed digest, and a killed run resumes without re-solving                           | **1-2 d** |
| **M7** | the order-aware leaf (§5.6, §6.4) | it resolves crossings exactly against the oracle at mini sizes, including double crossings                                  | **3-4 d** |
| **M8** | the tabular pegging model (§5.5) | trains, and its self-play throughput is measured rather than assumed                                                        | **3-4 d** |
| **M9** | the frozen continuation (§5.5) | agrees with the oracle's exhaustive play at mini sizes                                                                      | **2-3 d** |
| **M10** | the window and the CFR head (§5.5) | `epsilon_pegging` falls; the DAG is linearized and the pass is not recursive (§6.6)                                         | **3-4 d** |
| **M11** | the discard stage and crib basis (§5.4) | priced off the solved head, and checked against a direct evaluation on a sample (§10.1)                                     | **2-3 d** |
| **M12** | **the EV model, end to end** | it stands on the ladder, and §7.4 says its reported EV matches what it actually scores                                      | **2 d** |
| **M13** | the objective as a parameter; `W` at one board (§5.1) | the same kernel produces both, and an affine `W` reproduces the EV solve -- **done**, and §16.3 records what the acceptance had to become | **2-3 d** |
| **M14** | the board loop and convergence (§5.8, §5.9) | `epsilon_h` and `epsilon_v` are reported per board, and a board meets a stated tolerance **or** the budget to do so is known -- **done**; §16.3 has the cost measurement and the scope change it forced | **2-3 d** |
| **M15** | the sweep (§8) | a band completes at the standard size and resumes after a kill at **both** units, the board and the diagonal. **Antisymmetry is struck** -- §8.5 shows it cannot fail on a surface where one solve writes both cells. **Monotonicity is reported, not required** -- §8.5 records why a gate on it would be a gate on convergence | **3-4 d** |
| **M16** | the ladder, including at-board measurement (§9) | the field rates, and a band's gain is measurable at §9.6 rather than lost in occupancy                                      | **3-4 d** |
| **M17** | storage and residency (§11) | a decision with a derived budget behind it, not an asserted one                                                             | **2-3 d** |
| **M18** | the trainer (§12) | both units on every decision, and nothing reported below its own uncertainty -- the best action read from the stored strategy's support, every cost sampled (§12.6). Needs no band: §13.3's EV drill repeats hands from nil-nil, so this is not gated on M15 -- **done**; §12.8 has the measurements and the two reporting seams left open | **3-4 d** |
| **M19** | the GUI (§13) | play, spectate and review, over one session with no rules in the view layer. §13.8 scopes it against version_3's: the review half is already built under `trainer/`, so this is the interactive half plus §13.3's drill, which lands first because it needs no band -- **done**; §13.9 and §13.10 have the measurements and the defects integration found | **4-5 d** |

**About 46 to 64 focused days**, plus compute.

### 16.3 Two decision points, and they come early

§15's two largest risks are both resolvable long before the project ends, and the schedule should be
built to reach them rather than around them.

**M13's acceptance had to be rewritten before it meant anything, which is the general lesson.**
"An affine `W` reproduces the EV solve" was satisfied by a leaf that valued the *play* and nothing
else -- both sides omitted the same five of §5.3's six events, so they agreed exactly and the test
was measuring its own plumbing (§5.6). A criterion that compares two of your own components can be
passed by a shared mistake. The repair was to make the comparison span something outside the model:
the leaf is now checked against `jit.hand.resolve` walking §5.3's order, the closing against
`rules.hand.play` dealing and cutting, and the `W`-side discard end to end against the same, at
**0.0006 bias inside a 0.0079 noise floor**. Every acceptance from here should be read for whether
it could pass with the thing it names missing.

**After M14: is the per-board cost survivable? Measured, and the answer is no.** Every figure in §8
was extrapolated from three boards that never converged; §6.8 now records two boards solved to
completion, so the 56-day estimate is a measurement rather than a projection.

| | |
| --- | --- |
| one round, standard, 8 workers | **37.4 min** (37.9 at the corner, 36.8 at `(0, 0)`) |
| a converged board, 12 rounds | **7.5 h**, against version_4's 990 s unconverged |
| the full lattice at that rate | **4,563 days** |
| `rem <= 12`, if its 2,977 boards could be solved alone | 928 days |
| `rem <= 12`, as the induction order actually reaches it | **2,729 days**, 8,755 boards |
| speedup that would restore 56 days | **80x** |

**Re-measured on the fixed continuation, with the phases named.** The table above predates §7.4's
ladder fix and the three terms a round now also computes, and it was a single total per round, which
is exactly what could not say where the time went when a round later looked slow. `at_board(trace=)`
reports each phase as it finishes. Two consecutive rounds at `(120, 120)`, 400 iterations, 8
workers, nothing else running:

| phase | round 0 | round 1 | what it is |
| --- | --- | --- | --- |
| leaves | 1.5 s | 1.4 s | the cached leaf pass (§6.8) |
| `solve x400` | 877.9 s | 862.7 s | CFR, at 2.16 s an iteration |
| epsilon | 14.1 s | 13.5 s | the head's two gaps |
| **grid** | 990.1 s | **995.5 s** | `prospect.grid`, both seats |
| discard sweep | 604.7 s | 630.3 s | `prospect.sweep`, both seats |
| belief x1.6e9 | 80.1 s | 55.0 s | the sampled keep joint (§10.1) |
| `value_under` | 8.9 s | 4.8 s | `against` |
| crib | 10.2 s | 8.4 s | the term the reported value omits |
| **round** | **2587 s** | **2573 s** | **42.9 min** |

**`grid` is the largest phase, and it is not one §6 ever optimised.** At 16.6 minutes it is ahead of
the CFR solve at 14.4, and §6's whole optimisation history -- the leaf pass from 2.62 h to 61 s, the
discard stage from 21.1 h to minutes, CFR from 4.04 to 2.09 s an iteration -- does not touch it.
Every constant-factor argument in this section was made about the three phases that are now 36% of
a round between them. The next 2x, if one is wanted, is here and not where §6.10 is looking.

The round is **42.9 min against the 37.4 above**, and the three new terms are only 68 s of the 336 s
difference; the rest is not attributed, and §7.4's `settle` in the resumed continuation is the
candidate rather than the finding. **A board also costs more than twelve equal rounds now**, because
`tighten` doubles the budget once the discard stops moving: at `(400, 800)` the first five rounds are
400 iterations and the rest 800, so the solve phase doubles and a twelve-round board is

| | |
| --- | --- |
| rounds 0-4, 400 iterations | 42.9 min each |
| rounds 5-11, 800 iterations | 57.3 min each |
| **a converged board, 12 rounds** | **10.3 h**, against the 7.5 h above |

which moves the full lattice from 4,563 to about **6,300 days**. It does not change the decision --
§8.7 had already replaced the lattice with a band -- and it is recorded because the band's cost is
this number times the boards in it, and the band is grown against a measurement.

**The last two rows are the same region and they differ by 3x**, which is a shape error worth
stating separately from the cost. `rem <= 12` is *points before someone wins*, so it is an **L** down
both edges of the lattice and its lowest-total member is `(0, 108)`. §8.1's order descends
`s_h + s_v`, so reaching that board means solving every board above total 108 first -- 8,755 of
them. The 928-day figure prices a set the induction cannot deliver on its own, and §1.2 and §2.2
both quote that set. **An occupancy-selected region and an induction-reachable one are different
shapes**, and only the second is a schedule.

§16.3 asked what to do if it came back at 200 days. It came back at twenty times that, and no
further constant-factor work closes it: §6 has already taken the leaf pass from 2.62 h to 61 s, the
discard stage from 21.1 h to minutes and CFR from 4.04 to 2.09 s an iteration, and the round is now
dominated by work that is already compiled. **80x is not an optimisation target, it is a scope
signal**, which is how it is being read.

**The scope changes from a lattice to a band, and the band is grown against the ladder.** §8.7 holds
the decision. What matters here is that it resolves this decision point rather than deferring it:
the sweep is no longer a 56-day job to be made affordable, it is an open-ended one that is measured
as it goes and stopped when the measurement says to. M15's acceptance moves with it.

**After M16: is the gain worth the compute? Both halves are now measured, and they disagree.**
§9.6 puts the corner's per-visit gain at **+0.13841** over the EV model, larger than version_4's
+0.098 and at LOS 1.0000. It also puts the corner's occupancy at **one game in 672**, so that gain
is worth **+0.000235 a game** -- and a full-game ladder duly cannot see it, measuring `band-240`
against `ev` at 0.4959 +/- 0.0011.

So §15.2's risk is real rather than hypothetical, and **half** the arithmetic that decides it is
now available for every threshold rather than for the one board that has been solved. The occupancy
surface is a convolution away (§9.6), and it is the half that does not need the sweep.

The other half does, and it is two quantities rather than one. **How the per-visit gain varies over
the band** is unknown outside the corner -- it is zero at nil-nil by §5.1, exactly zero at lopsided
boards like `(100, 120)` where the outcome is already decided, and +0.13841 at `(120, 120)`, which
is a surface nobody has mapped rather than a curve that decays. And **the gains do not add over
visits**: a band's value decomposes over the *first* of its boards a game reaches, because the gap
measured there already contains every band board downstream. Occupancy times a per-visit gain,
summed over cells, is therefore an extrapolation with a known upward bias and not a bound (§8.7).

Both are answered by the same thing: rating `band-239` and `band-231` at §9.6 once those diagonals
exist. That is what the first two diagonals are for.

For scale: `s_h + s_v >= 231` is reached by **8.1%** of games against the corner's 0.15%, so the
band that matters is tens of diagonals wide rather than one, and the decision after M16 is which
threshold repays its own compute rather than whether any does. This is the point at which version_5
either commits further or ships a band and stops -- and because a partial sweep is a product (§8.7),
stopping is a decision rather than a failure.

Neither decision requires M17 to M19, which is why they sit after the sweep in §16.1 despite being
most of the user-visible work.

### 16.4 What the estimates exclude

Compute, which is the larger number and does not respond to implementation effort:

| | |
| --- | --- |
| the full lattice, at version_4's rate on three workers | **56 days**, and a floor (§8) |
| `rem <= 12` alone | about 11 days |
| what §6 has to buy to reach a fortnight | **4x** |

The sweep is also the one item that can run unattended, so it overlaps with M17 to M19 rather than
blocking them -- provided M6's resume works, which is why M6 sits early despite looking like
housekeeping.

### 16.5 Calibration against version_4

version_4's shipped milestones were estimated at **58 to 77 focused days** on the same scale, so
version_5's 46 to 64 is a modest reduction -- which is the right shape, since the model is known and
none of this is research.

**Two cautions on reading that against version_4's actual elapsed time.** version_4 covered its
milestones in about ten calendar days, which is not a 6x speedup of the same process but a different
process, and the ratio should not be used to plan. And version_4's estimates priced building each
deliverable **once**: they did not include the reach bug, the heels ordering, the flush conditioning,
the seat-averaged shows, three wrong memory measurements or two killed sweeps. §7 exists to make that
rework smaller, and if it works the estimates above are pessimistic; if it does not, they are
optimistic by the same amount version_4's were.

## 17. Version 6 notes

**A ply-k model solves plies k through 8.** The ply-6 model is plies 6 to 8, the ply-5 model is
plies 5 to 8 and is what §5.5 calls the tail, and the window the head solves is plies 1 to 4. One
name per span, used throughout this section.

* Similar to the previous versions, version 5 is a **design** reference and no source file is
  copied into version 6. Where a subsystem below carries over, the design carries and the
  implementation is rewritten.
* The main issue with version 5 (like all the previous versions) is that the code gets too
  complicated; it needs to be redesigned to consolidate and simplify the logic. The main goals:
  * To design the code knowing that it is likely computationally impractical to compute all
    possible boards.
  * To design the code knowing that sampling distribution accuracy is the current frontier of
    development. Keep and discard distributions should sit behind separate implementation
    functions -- uniform, blended, model-derived, or absent where the later plies are solved
    explicitly -- so that swapping one does not reach into the kernels. A distribution has to
    travel in the artifact digest rather than beside it, the way `ladder.field.sweep_throws` is
    already keyed to the belief itself rather than to the name of the model it came from, so that
    a re-solved model refuses stale tables instead of serving them. Version 5 had the hooks and
    left them at their defaults: `Tabular.train` takes `keeps` and `blend`, `Exact.sweep` and
    `at_node` take a per-cell weight, and the enumeration sweep passed none of them. The failure
    there was not a missing abstraction.
  * To keep the head's play axis at the rank multiset, `C(16, 4) = 1,820`, rather than expanding
    it to §6.3's `(ranks, is_flush, jack suits)`. That 3,485-class quotient is built and is exact
    for the **show**, and it stays. What is declined is §10.1's "The play cannot see a suit, so it
    cannot infer a flush": a real player watches the suits go down and revises what the opponent
    can still hold, which changes what their show is worth. No suit is scored during the play, so
    this is about inference and not about flush weighting. §10.1 prices the expansion at about
    **3.6x** -- 1.9x per axis, and the head is quadratic in the axis -- which is why sampling
    accuracy comes first.
  * To not implement components that work only under an affine objective. `model/bulk.py` is the
    example: it refuses a non-affine `U` outright, because it collapses the crib to a mean that
    only an affine leaf licenses. Having it made the EV solver faster to prototype and it is not
    worth the second code path.
  * In the spirit of accuracy, be able to explicitly compute the expected win rate (or affine win
    rate for the EV solver) for the ply-6 model. Three cases, of which the third is exact **given
    the belief** rather than exact outright:
    * Where one player holds all 3 remaining cards, it is a maximization for that player.
    * Where the player to move holds 1 card, the move is forced and the opponent then holds both
      remaining cards, so it is again a maximization.
    * Where the player to move holds 2 cards, compute the marginal distribution of the opponent's
      last card and maximize the expectation against that fixed belief. That card is whatever
      survived the opponent's own earlier choices, so the belief is a function of their strategy
      and this is a fixed point rather than a decision problem -- §9.15's lesson, and what
      `model/exact.py` means by "a fixed point and not an equilibrium". Both should be available:
      solving explicitly against a fixed belief, and iterating the belief by CFR or monte carlo.
  * Whose turn it is at plies 5 and 6 is not settled by the public state, because a go depends on
    private holdings. The case analysis above is over card splits, and it needs the go handled as
    a mask over holdings rather than as a branch, the way §5.5 and `model/head.py` already do.
  * The ply-5 model should be <= 3x the cost of the ply-6 model, because the player to move holds
    at most 3 cards and each choice reduces to the ply-6 problem. Verified against the
    enumeration: the first three plies are forced to pone/dealer/pone, since three cards cannot
    carry the count past 30, so the ply-5 splits are only `(2,2)` and `(3,1)` and the mover never
    holds 4. Ply 5 is 25,314 units over 199,846,556 cells against ply 6's 198,044 units over
    233,964,276 cells, so ply-6 states are 1.17x ply-5 states and the bound holds at about 2.6x.
  * Plies 1 to 4 could be initialized by the current monte carlo method, which plays the whole
    hand by softmax over its own table and falls back to the award-greedy heuristic only at
    information sets the sampler never reached. There should also be the option to run CFR against
    an explicitly solved ply-5 model, toggled on `(position, solver iteration)`. The toggle has to
    be part of the model's identity and travel in `boundary.digest_of`'s spec rather than being a
    runtime switch: §9.15 measured -6.8 rating points for serving a head a continuation it was not
    solved against.
* The current GUI, ladder, trainer, artifact, oracle, state, and game designs are good, and carry
  over with no conceptual changes. The design carries; the implementation is rewritten. Expect
  them to change slightly even so: §14.3 puts `ladder/`, `trainer/` and `gui/` above `bot/`, which
  sits on `model/`, so wherever the `jit/` and `model/` rewrite moves an interface its callers
  move with it. That drift is in the coupling and not in the design, and a change that cannot be
  described that way is a signal the design did not in fact carry. The exception is `oracle/`,
  which §14.3 forbids from importing `model/` at all: it should feel a `rules/` or `jit/` change
  and nothing else, and if a `model/` rewrite reaches it, §7.1's guarantee has been broken.
* For software design, there should be another simplification pass
  * Given the pattern of development, there are likely a lot of subroutines that are repeated
  * There was a consolidation attempt in this version; since the code has gotten more complex and
    there is a desire to redesign it to be more flexible to sampling distributions, there should
    be another pass
  * There was some drift in where code gets implemented
    * a lot of the various ladder bots (like the pegging models) ended up getting put in `ladder`
      instead of `model`
    * `sweep/` and `bot/` are layers in §14.3's table and neither was ever built. `bot.py`,
      `bulk.py`, `boundary.py` and `surface.py` all landed in `model/` instead, which is now 18
      files and 9,584 lines -- 47% of the source in one package, and the reason its class count
      is the complaint above. Version 6 either builds those layers or §14.3 stops claiming them;
      documenting a split that does not exist is worse than not splitting
    * §14.3 makes the `oracle/` rule "one line in a linter" and leaves the rest of the table to
      intention, and the half left to intention is the half that drifted. Whatever layering
      version 6 settles on should be enforced the same way the `oracle/` rule is
  * There are almost 20 different classes in the model folder and a similar number in the jit
    folder, there could probably be some conceptual consolidation.
  * Having tests that can explicitly solve simplified versions of the game is good. All kernels
    should be able to support running different sized games.
  * Port the tests that check logic explicitly. Do not port the tests that check statistical
    similarity, nor those that assert the solver's own logic: those encode version 5's
    implementation, and porting them would constrain the redesign rather than check it.

### 17.1 What version 6 is accepted on

* **Iterate on EV model approximations to find the strongest one on the ladder.** Not "solve an
  optimal EV model" -- optimality is the thing no version has been able to certify, and the ladder
  is the measurement that exists.
* **A small set of band models, 12 or fewer**, converged against an epsilon goal comparable to the
  one used for the EV model.
* **The EV model solved to much higher fidelity than any single band**, spending more compute on
  that one board than on the others. **The threshold is TBD.** It is the only item on this list
  without a number, it is a budget decision rather than a modelling one, and it has to be settled
  before the first full run because it sets how much compute everything else here is left.
* **Servable in the GUI**, to play and to train against.

What replication of version 5 means:

* **Exact** for the brute-forced solutions: the reduced-size explicit solves the tests run, and
  the controlled-cell enumeration that agreed to 1.1e-07.
* **Approximately matching** for ladder performance. Statistically similar is enough, and a
  difference is worth chasing only where it points at a bug in version 5's implementation.

