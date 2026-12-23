# version_4 design

> **Status: done. While not everything is implemented the code is in a state where it makes sense to move on
> to the next version

## 1. Goals and non-goals

v4 keeps v3's game and replaces its objective. Where v3 maximized expected points per hand, v4
maximizes the probability of winning the game — which makes the board part of every decision, and
is the change every other goal below either follows from or was carried across unchanged.

1. **A win-probability objective.** Play to maximize `p(win)` rather than expected point
   differential. A hand stops being worth a scalar and becomes a distribution over score states,
   and the value of a decision depends on the board.
2. **An endgame solver — exact where that is affordable, and the best available approximation of
   it where it is not.** Backward induction over the score lattice is exact and finite (§5.3);
   what is unknown is how much of the lattice it can be run over. Where the exact solve does not
   reach, the deliverable is whatever comes closest to it — a fitted surface, or a
   low-dimensional aggression parameter (§9.2) — with the choice made by measurement *against*
   the exact solve rather than assumed in advance. The approximation is a fallback, not a
   parallel track: it is defined by the thing it approximates.
3. **A measurement instrument worth trusting.** The bot ladder becomes the primary statement of
   relative strength, reported as Elo with likelihood-of-superiority over paired games (§11.2).
4. **The cribbage trainer**, carried from v3 and still first-class. Every move reviewable,
   showing what each alternative was worth and what the move played actually cost. Under `p(win)`
   this gets *better*, not harder — "that cost you 0.4% of a win" means more to a learner than
   "0.08 points" — and it remains the same implementation as the exploitability machinery, seen
   from the other end.
5. **A cleaner design than v3's.** Not less code — v4 solves a strictly harder problem and will
   plausibly need more of it. The goal is that the code be better *organized*: explicit shared
   contracts (§7.2), one representation where v3 accumulated several, and the shipping path
   separable from the experiment scaffolding around it.

Goal 5 is not a platitude, and it is the goal a reimplementation most easily loses. v3 grew a
model bake-off, two accumulators, two policy representations, a feature kernel and an equilibrium
prototype while answering questions that are now answered — each justified when written, none of
them designed together. v4's advantage is that it knows the answers in advance and can choose a
structure that fits them (§7.5).

### 1.1 Non-goals

* **three- and four-handed cribbage, and 61-point games.** Two-handed to 121 throughout;
* **muggins**, and **skunk scoring** as an objective. A skunk is a win in this design and nothing
  more — adding a margin term turns `p(win)` into a different objective;
* **opponent modelling of a specific human.** v4 solves against a rational opponent, not an
  observed one;
* **multi-game match strategy.** Each game is solved in isolation;
* **exact equilibrium of the full imperfect-information game**, which stays out of reach for the
  reasons v3 recorded and §12 inherits;
* **real-time interactive latency** as a design constraint. The trainer reviews finished hands,
  so the solver is allowed to be slow at the table.

### 1.2 What v4 does not re-derive

v4 is a **full reimplementation** (§16): v3 is a historical reference, not a dependency, and no
v3 code is imported. So the list that matters is not "what v4 does not change" but what carries
as *knowledge* rather than as code:

* **the rules and the state-space facts** (§3) — properties of cribbage, true regardless of
  implementation;
* **v3's measured results** (§2) — including its final numbers, which become acceptance criteria
  for the rebuilt EV model (§6.1);
* **the two-stage architecture and how it behaves** — including that it *stalls* rather than
  converges (§2.3), which is knowledge as much as a clean convergence would have been, and which
  makes rebuilding it re-derivation rather than research;
* **the information-set key design and its measured sizes** (§9.1), as the baseline any candidate
  key is compared against;
* **the compiled self-play approach** and its throughput, as the unit everything else is budgeted
  in (§6.4).

## 2. Summary of v3 and learnings from it

Written in §4's notation rather than v3's own, so that the reader is not switching dialects
between sections. v3's `δ₁`, `δ₂` are `δ_discard`, `δ_peg` here; its `non_dealer` is `PONE`.

### 2.1 What v3 is

A two-stage solver joined by a fixed point. Its objective is `E[Δ_h − Δ_v]` for a single hand —
the expected point differential — where v4's is `W`.

**Stage 1, the discard.** Every six-card hand canonicalized by suit rotation into one of 962,988
nodes; each node scores its fifteen possible discards and takes a softmax over them; the
resulting keep distribution feeds back into the opponent model, iterated to a fixed point with an
annealing sharpness. Exact given its inputs, and fast — a full solve in seconds on one core.

**Stage 2, the pegging.** A reinforcement learner over an information-set key (§9.1), trained by
Monte-Carlo self-play on the realized `Δ_h − Δ_v` from each decision to the end of the hand.
Tabular, with a heuristic prior for keys never visited. This is where the difficulty and the
compute both live.

**The interface between them**, and the piece v4 has to replace: a `[1820, 2]` array holding the
mean of the pegging part of `Δ_h − Δ_v`, for each of the 1,820 keeps and each `seat`. In §4's
terms this is `K(S)` at the **coarsest setting of all three of §5.5's axes at once**: `S` dropped,
the distribution collapsed to its mean, and the award order discarded. Legitimate only because
points add and because an EV objective never looks at the board — §5.5 is where both stop being
true, and §7.1 is what replaces it.

**The outer loop** alternates: solve stage 1 against the current mean array, train stage 2 against
the resulting keep distribution, re-extract the array, damp, repeat. Each stage is solved only as
tightly as its own inputs justify, on a tolerance schedule.

### 2.2 Where v3 finished

Ten outer iterations at 2^30 pegging episodes each, warm-started, with stage 1 re-solved every
iteration. 87 minutes on ten cores, 2,835,543 information sets.

| | |
| --- | --- |
| `δ_peg`, both seats | **0.2828** points per hand |
| `δ_discard`, stale component | 0.005 |
| where `δ_peg` lives | the **opening** of the hand, not the endgame |
| ladder margin vs the **milestone-9** model | +0.2797 points per hand |
| ladder margin vs the **2^30 pegging table** | **+0.0867** points per hand |
| 121-point games won vs the milestone-9 model | 55.1% |

The two margins are the same model measured against different opponents, and the second is the
one that means anything: the first is mostly the distance already covered before this run started.
Quoting the larger number without its baseline is the failure §6.4 exists to prevent.

A best responder still gains about a quarter of a point a hand against v3's best model, and
essentially all of it is pegging.

### 2.3 What v3 measured that v4 should not re-litigate

* the pegging **abstraction**, not the data, is the binding constraint — `δ_peg` converged at
  2^30 episodes, and retuning the serving sharpness then moved it 0.648 → 0.252, which is more
  than a billion additional episodes bought;
* **generalization works here** — an MLP explains 94.7% of a converged table's action-value
  variance where the hand-written heuristic explains 27.6%;
* **coverage is the tabular model's real problem** — 44% of real decisions land on a key the
  learner never visited, so the prior is most of what a finished table says;
* **training and serving sharpness are different knobs** with different optima: training governs
  exploration, serving governs exploitation, and training at the swept serving values costs ~13%
  of the table's information sets;
* the outer loop **stalls rather than converges** at these budgets — the contraction factor
  reaches 1.0 with drift plateaued, so more iterations at the same budget do not help;
* **predicted speedups are not measured speedups** — freezing decided nodes cut node counts 8.2×
  and wall-clock only 2.04×, because the nodes it removed were the cheap ones;
* **`seat` versus role caused seven separate bugs**, more than any other single cause in the
  project, which is why §4.2 makes `seat` a type and §4.3 gives the invariant that catches the
  confusion;
* **exploitability and the ladder can disagree**, and did, twice and for different reasons. Once
  from a bug — the ladder took the argmax, so a swept serving sharpness was inert on every row
  while `δ_peg` scored the mixed policy. Once for real — a model 0.044 worse in `δ_peg` was
  indistinguishable on the ladder, because the ladder's opponents were not best responders and
  could not collect on the difference (§11).

### 2.4 What worked in v3 and was not shipped

The most important category for v4, because these are **positive results left on the table**
rather than dead ends. v3 ran a series of minimax and regret-matching experiments over the
opening of the hand, and they moved `δ_peg` further than anything else tried:

| experiment | result |
| --- | --- |
| regret matching on an enumerated opening, later cards frozen | opening gap **0.2166 → 0.1137 in one iteration** |
| free per-action weights, replacing the softmax parameterization | **≤ 0.216** against the best softmax's 0.252, still falling when stopped |
| six-ply solve over the 150 most common holdings, 100 cycles | **30% better in-sample**, **6.1%** against the full prior mass |

None of it reached the shipped model, for three reasons worth carrying separately because they
have different fixes:

* **cost per iteration** — the descent was too slow to run the experiments the design wanted;
* **memory** — the full enumeration was attempted and had to be abandoned;
* **it did not generalize** — the solved strategies covered a small share of the reachable space
  and did not transfer to the rest, which is what the 30%-vs-6.1% gap above actually measures.

The reading v4 should take: **the method works and the obstacle is scale, not soundness.** The
ceiling is real and partially reachable, mixed strategies genuinely exist at a minority of
information sets, and the blocker is generalization and cost — both of which §9 attacks directly.
This is also the strongest argument that §5.7's equilibrium machinery is worth building on rather
than re-deciding.

### 2.5 Where v3 stopped

Open, not closed, and inherited by v4 as open:

* **regret matching in the shipped model**, for the reasons in §2.4;
* **a richer information set** — the dropped play history (§9.1) remains the largest single
  approximation in the design;
* **the 2×2 separating stage-1 from stage-2 contribution** was never run, so v3's headline ladder
  margins are the pair rather than either half;
* **function approximation on a raw encoding** was scoped and not attempted, despite §2.3's
  generalization result pointing straight at it.

## 3. The game

v4 rebuilds the rules engine from scratch (§16), so this document is the specification for
re-deriving it. This section is that specification: what cribbage is, what a hand is worth, and
which of those facts every later section quietly depends on.

### 3.1 Setup and the deal

Two players, a standard 52-card deck, first to **121** points. The first deal is decided by
cutting for low card; the deal alternates every hand thereafter, so `seat` (§4.2) flips each hand
and is not a property of a player.

Each hand: six cards each, and **both players discard two** to the **crib**, which counts for the
dealer. The pone then cuts the remaining deck and the dealer turns up the **starter**. The starter
is never played — it joins both hands and the crib at the show. If it is a Jack the dealer
immediately pegs **2 for his heels**.

Ranks are `A, 2 … 10, J, Q, K`. Two different notions of a card's identity matter and confusing
them is the classic implementation bug:

* **value**, for the running count during pegging: ace is 1, pip cards their face, and `J`, `Q`,
  `K` are all **10**;
* **rank**, for pairs and runs: thirteen distinct ranks, ace **low**, and runs **do not wrap** —
  `Q-K-A` is not a run.

### 3.2 Pegging

The pone leads. Players alternate laying one card face up on a shared pile and announcing the
running total, which **may never exceed 31**.

Scoring as cards are laid, counting only within the current series — that is, since the last
reset:

| event | points |
| --- | --- |
| total reaches exactly 15 | 2 |
| total reaches exactly 31 | 2 |
| card matches the rank of the previous card (pair) | 2 |
| third consecutive card of that rank | 6 |
| fourth consecutive card of that rank | 12 |
| the last `k ≥ 3` cards form consecutive ranks in any order (run) | `k` |

Runs are detected over the last `k` cards **regardless of the order they were played in**, the
longest such `k` counts, and an intervening card that does not fit breaks the sequence.

**Go, and the reset.** A player unable to play without exceeding 31 says *go*; the opponent
continues playing while able. When neither can play, the last player to have laid a card scores
**1 for the go** — or **2 for the 31** if the total is exactly 31, *instead of* the go point, not
in addition to it. The count then resets to zero and **the player who did not lay the last card
leads the new series.** Play continues until all eight cards are gone; the final card scores 1,
or 2 if it made 31.

### 3.3 The show

Each of three holdings is counted **with the starter**, as five cards:

| | points |
| --- | --- |
| every distinct subset summing to 15 (by **value**) | 2 each |
| every distinct pair of equal **rank** | 2 each — so a triple is 6 and a quad is 12 |
| every distinct run of 3 or more consecutive ranks, counted with multiplicity | 1 per card in the run |
| flush: all four cards of a **hand** sharing a suit | 4, or **5** if the starter matches too |
| flush in the **crib** | **5 only** — all four crib cards *and* the starter. There is no 4-point crib flush |
| **his nobs**: holding the Jack of the starter's suit | 1 |

The maximum is 29. The crib's flush rule is the one asymmetry in the scoring and the one most
often implemented wrong.

**The order is fixed and it matters: the pone counts first, then the dealer's hand, then the
dealer's crib.** That is not a presentational detail — §5.4 makes the whole endgame turn on it.

### 3.4 Ending the game

A player wins the moment their score **reaches or exceeds 121**, and play stops immediately. Not
at the end of the hand, not at the end of the count — immediately, mid-pegging or mid-show.

This single rule is what makes v4 a different problem from v3. It means the pone counting first
can win before the dealer counts a 24-hand; it means the dealer's crib is worth nothing if the
pone counts out first; and it is why a hand is not an atomic transition near the target (§5.4).

### 3.5 What a hand is worth

In §4.2's notation, the hero's points from one hand:

```
Δ_h = show_points(hero's keep + starter)
    ± crib_points(hero's discard, villain's discard, starter)  [+ if hero deals, − if not]
    ± 2 · 1[starter is a Jack]                                 [his heels, to the dealer]
    + peg_points(hero) − peg_points(villain)
```

Under an EV objective this decomposes cleanly and additively, which is what let v3 split the
problem into a discard stage and a pegging stage joined by a single mean-valued array (§2.1).
§5.5 is where that additivity stops being enough.

Two subtleties worth carrying, both of which v2 got wrong and v3 fixed:

* **his heels is a per-node constant, not a global one.** A player knows their own six cards, so
  the starter is uniform over the 46 they cannot see, and holding Jacks lowers the odds of
  cutting one: `2 · (4 − jacks_in_my_six) / 46`. Under EV it changes no discard decision — the
  same constant is added to all fifteen options — but it changes every reported number, by
  roughly ±0.17 points a hand a seat. The two players compute different values for the same
  physical event because each conditions on its own unseen 46, and that is correct rather than
  inconsistent;
* **the crib sign flips with `seat`**, and the pegging term is a **differential**, so that every
  term is in the same units and the discard is a plain argmax.

**A warning to whoever ports v3's shortcuts.** Several terms above are decision-irrelevant under
EV *precisely because* the objective is linear, and that reasoning does not survive §5.5. His
heels is the clearest case: it is a common additive term across all fifteen discards, so it
cancels in an argmax over expectations — but under `p(win)` it sits *inside* `W`, and a common
random term does not cancel out of a nonlinear function. `E[W(score + heels + option)]` need not
rank the options the way `E[W(score + option)]` does, and the heels event is correlated with the
show scores through the shared starter. So it cannot be dropped from the calculation, and near
the target it can flip decisions. **Audit every "constant across options, so ignore it" shortcut
in v3 against this argument before reusing it.**

### 3.6 State-space facts

Facts about cribbage, not about any implementation, and therefore the part of §1.2's carried
knowledge that survives the rewrite completely untouched — no re-derivation, no re-measurement:

| | count |
| --- | --- |
| 6-card suit rotations | **962,988** |
| 5-card suit rotations | 134,459 |
| 4-card suit rotations | 16,432 |
| keeps, as rank multisets | **1,820** |
| discard-pair classes | 169 |
| live score states `S` (§4.2) | **29,282** |

Suits matter only through flushes and his nobs, so canonicalizing by suit rotation is **exact**
rather than an approximation, and it is what makes the discard stage tractable at all.

### 3.7 What the reimplementation must reproduce exactly

The drift §16 accepts is drift in *structure*, not in *rules*. Everything in §3.1–§3.4 is a rule,
and any divergence makes v3's numbers **incomparable** rather than merely dated. The items most
likely to be got wrong, in rough order of how quietly they fail:

* **the crib's five-card flush rule** — a four-card crib flush is worth nothing, unlike in hand;
* **the go and the reset** — that 31 pays 2 *instead of* the go's 1 rather than as well as, and
  that the player who did **not** lay the last card leads the next series;
* **runs order-insensitively over the last `k`**, longest wins, broken by an intervening card;
* **value versus rank** — `J`, `Q`, `K` are all 10 for the count and three distinct ranks for
  pairs and runs, and aces are low with no wrap;
* **the suit-rotation canonicalization** and the mapping back to physical cards;
* **the show order**, and that scoring stops the instant a player reaches 121.

That last item is the one with **no v3 counterpart to test against**. v3 never needed the game to
stop mid-count, because its objective did not care who crossed first — so §7.4's acceptance tests,
which work by reproducing v3's numbers, cannot reach it. §7.4's *half with no oracle* is the part
of the testing strategy written for this rule and the components built on it.

## 4. Metrics and definitions

The vocabulary the rest of the document uses. Nothing gets measured before this section says what
is being measured, and **this section is the authority** — where another section disagrees, the
other section is wrong.

### 4.1 Two states, one value function

The design needs both a hand-boundary state and a within-hand state, and conflating them is the
mistake §5.4 exists to prevent. They get separate letters:

* **`S`, the lattice state**, holds between hands. It is complete there (§5.2) and it is what the
  endgame solver sweeps over;
* **`H`, the within-hand state**, holds during a hand. It carries the *live* scores — points are
  awarded mid-hand and the game can end mid-hand — plus where in the hand play is and what the
  acting player knows.

`W` is written against both. It is one quantity — the hero's probability of winning — and which
state it is evaluated at does not change what it means, so there is no second letter for it.
`W(S)` is `W(H)` at the boundary where a hand begins.

Away from §8.2's **histogram boundary**, `H` never has to be represented: the whole hand collapses
into one draw from `K(S)`, which is exactly what makes the EV model's architecture work. Inside it
does, because the game can terminate before the hand does. **`S` is the default; `H` is what the
endgame buys with its extra cost.**

### 4.2 Notation

Two conventions behind the choices below. **No numeral indexes two different things** — the two
players are `h` and `v` rather than 1 and 2, so a subscript is never ambiguous between "which
player" and "which stage", and the oracle gaps are named for their stage rather than numbered
(v3's `δ₁`/`δ₂` are `δ_discard`/`δ_peg` here). **Quantities that pair are one symbol with two
subscripts**, so that the swap in §4.3 is visibly a swap.

| symbol | meaning |
| --- | --- |
| hero, villain | the player a value is written from, and their opponent. Subscripted `h` and `v` |
| `s_h`, `s_v` | the two scores, each in `[0, 121]` |
| `seat` | `PONE` or `DEALER`: which role the hero holds this hand. A distinct type, never a bare `0`/`1` (§7.2). **The only dealer indicator in the design** — there is no separate dealer bit |
| `S = (s_h, s_v, seat)` | the hand-boundary state. **Live** when both scores are `< 121`; there are 29,282 |
| `H = (s_h, s_v, seat, phase, key)` | the within-hand state: live scores, which phase (pegging / pone's show / dealer's show / crib), and the acting player's information set (§9.1) |
| `W(S)`, `W(H)` | the hero's probability of winning, from a hand boundary or from inside a hand |
| `K(S)` | the hand-level transition kernel out of `S` — a **joint histogram over `(Δ_h, Δ_v)`** outside §8.2's histogram boundary, an ordered award sequence inside it (§7.1) |
| `Δ_h`, `Δ_v` | points the two players score in one hand |
| `μ(S)` | **visited mass** — probability real games pass through `S` (§10) |
| `σ(S)` | **swing** — see §4.4. Not a derivative |
| `a` | the aggression parameter (§9.2); `a = 0` plays the EV-optimal strategy |
| `δ_discard`, `δ_peg` | the EV model's oracle gaps, in **points per hand** — v3's `δ₁`, `δ₂` unchanged |
| `ε_discard`, `ε_peg` | their win-rate analogues, in **probability** |
| LOS | likelihood of superiority: `P(A is stronger than B)` given the results (§11.2) |

`ε` and `δ` are **not comparable and never summed**: one is a probability, the other is points a
hand. A single number mixing them is always a bug.

### 4.3 The zero-sum identity

```
W(s_h, s_v, seat) + W(s_v, s_h, other(seat)) = 1
```

Swapping hero and villain swaps both the scores and the seat, and exactly one player wins.
Terminal conditions are `W = 1` once `s_h ≥ 121` and `W = 0` once `s_v ≥ 121`; both cannot hold,
because play stops the instant either is reached. The identity holds at `H` as well as at `S`,
which is what makes it assertable inside the endgame's within-hand search.

Stated here because three later sections lean on it: §8 asserts it on every state as the sweep
computes it, §11 uses it as the correctness check a ladder cannot provide, and §12 treats its
violation as the signature of the seat/role confusion that produced seven v3 bugs.

### 4.4 Swing, and why it is not a derivative

`σ(S)` measures how much being at `S` is worth getting right — the quantity §10 weights training
by. The obvious definition is `|∂W/∂s_h|`, and it is wrong in precisely the region this project
cares about.

`W` is smooth mid-board and **not smooth near the target**. At 118 against 118, needing 3 points
and needing 4 are different games; a derivative averages across a cliff and reports the average
slope of something that is actually a staircase. Near 121 the structure is discrete — "can I get
out this hand" is a threshold question, not a rate.

So `σ` is a **discrete spread over reachable outcomes** rather than a rate:

```
σ(S) = spread of W(S') over the successor states S' that K(S) can actually produce
```

which stays correct through the cliffs, because it evaluates `W` at the points the game can reach
instead of interpolating between them. `|∂W/∂s_h|` is its smooth-region approximation: cheap and
adequate mid-board, and it should be used there and only there.

Two notes for whoever implements it. The spread is over *reachable* outcomes, so it is literally
a spread over `K`'s histogram support (§7.1.1) and inherits that histogram's sampling error. And
what §10.3 actually wants to weight by is arguably
narrower — the spread over the outcomes the *decision* controls, rather than over everything the
hand can do — which is a stronger quantity and an expensive one, since defining it needs a solved
policy. §10.3 settles this in `σ`'s favour, on the grounds that `σ` **dominates** the narrower
quantity and so over-allocates rather than starving.

### 4.5 What "better" means, and in what units

Three claims, three units, not interchangeable:

| claim | unit | instrument |
| --- | --- | --- |
| this model is closer to optimal | `ε_peg`, probability | best-response search (§11.3) |
| this model beats that one | Elo + LOS | the paired-game ladder (§11.2) |
| the rebuilt EV model is correct | `δ_peg`, points per hand | v3's numbers as acceptance criteria (§6.1) |

**Points per hand is a diagnostic, not a headline**, from the moment `p(win)` is the objective. It
stays the right unit for the EV model, which is what the third row is for.

The trap this subsection exists to prevent is quoting one and meaning another. v3 §11.1.6 is the
worked example: a model 0.044 worse in exploitability was indistinguishable from its rival on the
ladder, so "better" was simultaneously true and false depending on the instrument. **Every
comparative claim in this document names its row.**

### 4.6 What an error bar means here

Each instrument needs its own answer to "how much evidence settles this", and they differ by
orders of magnitude:

* **`ε_peg`** is a search over an enumerated population, not a sample. Its uncertainty is *which
  states were enumerated* (§10.3), not sampling noise — so it carries a coverage caveat rather
  than an error bar, and reporting it with one would be a category error;
* **Elo and LOS** are sampled, and LOS *is* the confidence statement — there is no separate
  interval to quote alongside it. §11.2's pairing is what makes it affordable and §11.3 owns how
  many pairs a given threshold needs; the reference point is that v3 needed ~100k *unpaired*
  games to resolve a margin at all;
* **`K(S)`** is sampled, and its error propagates into `W` amplified by the number of hands
  between `S` and the terminal. That amplification is unmeasured, which is why §17 carries it as
  a risk rather than a footnote.

## 5. The v4 model

What the design is, before §6 says how it is built. The order matters: the objective changes
(§5.1), which makes the score part of the state — and that state turns out to be **exact** at hand
boundaries (§5.2) and to form an **acyclic** lattice (§5.3), which is what makes the endgame
finitely solvable at all. §5.4 and §5.5 are then the two places the good news stops: inside a hand
the state is insufficient, and a mean is no longer a sufficient statistic. §5.6 and §5.7 are what
the design does about it.

### 5.1 The objective: expected points to probability of winning

v3 maximizes `E[Δ_h − Δ_v]` for a single hand. v4 maximizes `W`.

**Why EV is the right objective for the wrong game.** Maximizing points per hand is optimal for a
race with no finish line: score faster than the opponent for long enough and you win. Cribbage
has a finish line, and three things change at it.

* **Points past 121 are worth nothing.** A hand that scores 24 and a hand that scores 8 are
  identical from 118. An EV maximizer cannot express that, and pays for reach it cannot use;
* **variance preference inverts with the score.** Behind and running out of deals, you want the
  high-variance line even at a cost in mean; ahead, you want to deny variance even at a cost in
  mean. EV is indifferent to both, by construction;
* **the deal alternates**, so the number of remaining hands and who deals them is a parity
  structure that matters near the end. "I need 6 and they need 12, and I deal" is a different
  problem from the same scores with the deal reversed, and only `W` can see the difference.

None of this is a claim that the difference is *large*. It is a claim that EV is provably
suboptimal here and that the gap is concentrated where the finish line is close.

**The hypotheses, stated so they can fail.** §6.2's gate measures the first directly, before any
of the expensive work:

* **H1 — it is worth doing.** A policy maximizing `W` beats an EV-maximizing policy by a margin
  §11.2's ladder can resolve. *Falsified if* `W(0, 0, seat)` under re-solved play differs from
  `W(0, 0, seat)` under EV play by less than §11.3's resolution. Note there is no weighting step:
  the sweep already aggregates local improvements to the root, which is §6.2's whole point;
* **H2 — the gain is concentrated.** Most of that margin comes from states near the target, so
  solving a small share of the lattice captures most of the value. *Falsified if* the
  per-state contribution to the margin, weighted by `μ`, is spread evenly across the board;
* **H3 — it compresses.** A low-dimensional aggression parameter (§9.2) captures most of the
  gain, so the states that cannot be solved exactly can still be played well. *Falsified if*
  the fit residual against the exactly-solved states is large.

H1 failing re-scopes the project. H2 failing makes it much more expensive but not wrong. H3
failing is survivable if H2 holds, because then the exactly-solved region is where the value is
anyway.

### 5.2 The state, and why it is exact at hand boundaries

`S = (s_h, s_v, seat)` is a **complete** Markov state at every hand boundary. Cribbage carries
nothing across the boundary: the deck is reshuffled, the deal alternates deterministically, and
no hidden information survives the show.

This is worth stating plainly because the natural assumption is the opposite — that a
score-summary is a lossy approximation one refines with more state. It is not. `S` is exact at
118–118 exactly as much as at 0–0, and there is no "early game" caveat to attach, no accuracy
claim to hedge, and nothing gained by carrying history.

Live states are `s_h, s_v ∈ [0, 120]` times the two values of `seat`: **121 × 121 × 2 = 29,282**.
Small enough that storage is never the constraint; §8's cost is entirely in `K` and in §5.4's
expansion.

### 5.3 Why the score lattice is a DAG

The rules guarantee at least one point is scored every hand. A pegging phase always closes with
either a **go** or the **last card** — each worth 1, or 2 for a hand closing on exactly 31 (§3.2)
— and one of them always fires. So `s_h + s_v` **strictly increases** across every hand.

That makes the lattice acyclic, and it is the most important structural fact in this design.
Backward induction indexed on `s_h + s_v`, descending from the terminal states, **terminates in a
single sweep**: no value iteration, no discounting, no convergence criterion, no fixed point in
the score dimension at all. §8 is therefore a finite computation with a known number of steps
rather than an iterative approximation with a stopping rule.

The remaining fixed point is in the *strategy* dimension, not the score dimension — `K` depends
on the policy, which depends on `W` — and §6.1 handles it by iteration at a level above this one.

### 5.4 Within a hand, near the target

`S` is exact **between** hands. Inside one it is not, because points are awarded in rules order —
pegging, pone's show, dealer's show, crib — and the game stops the instant someone crosses (§3.4).
Three consequences, all of them absent from an EV model:

* a pone who pegs out wins before the dealer counts a 24-hand;
* the dealer's crib is worth nothing if the pone counts out first, which inverts the usual value
  of dealing;
* "how many points do I need" and "how many can they get before I count" are different questions
  with different answers, and only the second depends on the counting order.

So **a hand stops being an atomic transition once both players could plausibly cross 121 in it.**
Outside that region a hand collapses into one draw from `K(S)` and `H` (§4.1) never has to be
represented; inside it, the within-hand state is required and the cost rises sharply.

This is the same boundary as §7.1.2's, seen from the game side rather than the representation
side: a histogram of `(Δ_h, Δ_v)` records how much each player scored but not **when**, and once
the order decides the game the histogram stops being sufficient. "The hand is atomic" and "a
histogram suffices" are one statement, and §8.2 names the region they fail in the **histogram
boundary**.

**This is not the boundary that separates the two models.** `W` is nonlinear everywhere, so
playing for it diverges from playing for EV long before anyone can peg out — at 100–100 neither
player can win this hand, and a lower-mean, lower-variance line may still be correct because of
the position it buys for the next one. That wider region is §8.2's **win-rate solver boundary**,
it strictly contains this one, and §5.6 is where the two are put to work.

### 5.5 Why a mean is no longer sufficient

`W` is nonlinear in the score, so `E[W(outcome)] ≠ W(E[outcome])`. The mean of a hand's outcome
is not a sufficient statistic for `W`, and everything v3 built on the assumption that it is
stops being valid: the `[1820, 2]` interface, the damping, the drift metric, the noise floor, and
`δ_discard` as defined (§2.1).

**The sizing that rules out the naive fix.** Take v3's interface and condition it on the score
state:

| | cells |
| --- | --- |
| v3: mean per keep per `seat` | `1,820 × 2` = **3,640** |
| conditioned on `S`, still a mean | `1,820 × 2 × 29,282` ≈ **107M** (~427 MB at float32) |
| conditioned on `S`, as a joint **histogram** over `(Δ_h, Δ_v)` (§7.1.1) | ≈ **10¹¹** (~400 GB at float32) |

Read that table as a **ladder of abstractions** rather than as two wrong answers and one right
one. Row 1 discards both the board and the shape of the hand's outcome — crude, and sufficient
for EV, which is why v3 stopped there. Row 2 recovers the board and still summarizes each hand by
its mean: finer on one axis, exactly as crude as row 1 on the other. Row 3 keeps everything and
does not fit in memory.

**Finding the coarsest level that still answers the question is the engineering problem this
project is actually about**, and the abstraction has at least three independent axes to be coarse
or fine on:

| axis | coarse | fine |
| --- | --- | --- |
| conditioning on the board | one kernel for every state | `K(S)`, per state |
| the hand's outcome | a mean | a histogram |
| award order | totals `(Δ_h, Δ_v)` only | an ordered award sequence |

**The right level is not uniform across the board**, and that is the design's substantive claim.
§8.2's two boundaries say where each axis has to be refined — and, importantly, **they refine at
different boundaries**:

| axis | refines at | coarse outside it | fine inside |
| --- | --- | --- | --- |
| conditioning on the board | the **win-rate solver boundary** | one kernel serves every state | `K(S)`, per state |
| award order | the **histogram boundary** | totals `(Δ_h, Δ_v)` suffice | an ordered award sequence |
| the hand's outcome | **never** | — | a distribution everywhere |

Since the histogram boundary sits strictly inside the win-rate solver boundary (§8.2), there is a
middle band that is board-conditioned but still totals-only. That band is where most of the
win-rate model's work happens and it is the cheap part of it.

That last row is the one worth noticing. **The kernel is a distribution everywhere**: §8's sweep
weights `W` across successors and `W` is nonlinear on every part of the board, so a mean is never
sufficient anywhere — which is what this subsection opened by saying. v3's kernel was coarse on
all three axes; v4's outside both boundaries is coarse on two and fine on one, and that single step
is the whole of §5.5.

So the interface is **factored rather than tabulated** — §7.1 designs it — and the naive sizing
above, which assumes fine on every axis everywhere, is a cost the design never pays.

### 5.6 Two models, two objectives

The two models are not competing designs. They **partition the board**, and §8.2's **win-rate
solver boundary** is the line between them — not the histogram boundary, which sits further in and
governs representation rather than objective (§5.4).

| | EV model | win-rate model |
| --- | --- | --- |
| objective | `E[Δ_h − Δ_v]` per hand | `W` |
| scope | outside the win-rate solver boundary | inside it, weighted by `μ` (§10) |
| interface | one histogram, unconditioned, totals only | `K(S)`, conditioned; ordered awards once inside the histogram boundary too (§5.5) |
| within-hand state | never represented | required only inside the histogram boundary (§4.1) |
| exploitability | `δ_discard`, `δ_peg`, in points per hand | `ε_discard`, `ε_peg`, in probability |
| status | rebuilt from v3, targets known in advance (§6.1) | new, and the unproven part of this design |

The EV model also has a second job that has nothing to do with playing: **it generates `K`**. Its
self-play is the only source of hand-outcome distributions, so it gets built and trained whether
or not it is the final answer anywhere on the board (§6.1).

One model conditioned on score everywhere would be cleaner and is probably not affordable —
§5.5's sizing is the argument, and §6.2's gate is what says whether the affordable version is
worth having.

### 5.7 What we are solving for

The document has to say this once, plainly, because "the optimal play" means three different
things and v4 uses all three — in different places, and never interchangeably:

* a **best response** to a fixed opponent;
* a **self-play fixed point** — what v3's stage 2 converged to, and which v3 §9.4.6 is explicit
  need not be an equilibrium;
* an **equilibrium** — what a mixed strategy is unexploitable against.

**Which one applies where:**

| region | target | why |
| --- | --- | --- |
| outside §8.2's win-rate solver boundary | **self-play fixed point** | its job there is to generate `K` and to play adequately. If §5.1's H2 holds, the value is near the target and exploitability out here is second-order |
| inside it | **equilibrium** | mixing is mandatory there, see below |
| never deployed anywhere | **best response** | it is the *measuring instrument* (§4.5), not a strategy. A best responder to a fixed opponent is maximally exploitable itself, which is exactly why it makes a good adversary and a bad bot |

**The objective change helps.** `p(win)` is *exactly* zero-sum — the two players' probabilities
sum to 1 — which is a cleaner fit for minimax and regret matching than point differential ever
was, and means v3's §2.4 machinery ports directly rather than needing re-justification.

**And it makes mixing mandatory rather than optional.** The contested endgame has genuine
matching-pennies structure: whether to risk a lead that could hand the opponent the two points
they need depends on what the opponent will do about it, and a pure strategy there is exploitable
*by construction*. That is a modeling requirement, not a measurement preference, and §11.1 turns
it into an interface constraint.

**Do the two seats share a model?** They share a learner and a training loop; they do not share a
policy. `seat` is part of the key (§9.1), so `PONE` and `DEALER` index disjoint entries and the
two seats are distinct strategies by construction — the same arrangement v3 had, and the seat
split is not the concern §9.4.6 raises.

What §9.4.6 actually warns about is the **update rule**, and it is a live decision here:
simultaneous self-play, where both seats update against each other at once, converges to a fixed
point that need not be an equilibrium. Alternating updates — hold one seat, best-respond with the
other, swap — is the standard fix, and v3 measured it working (§2.4: the opening gap halved in one
iteration). Two consequences for v4:

* **outside the win-rate solver boundary, simultaneous self-play is accepted**, because the table
  above only asks for a fixed point there and the alternating cost is not worth paying for a
  second-order region;
* **inside it, updates alternate and the served strategy is the average iterate, not the current
  one.** Serving the current iterate is how a regret-matching implementation silently fails to be
  an equilibrium, and §11.1's mixed interface is what makes serving an average expressible at all.

## 6. Proposed architecture of the model

§5 says what the model is; this section says how it gets built and what it costs. The shape is a
**pipeline with one loop and a gate in the middle**: a sequence of finite computations, a decision
point that can stop the project cheaply, and a single iterative step at the end that exists only
because the kernel depends on the policy that produced it.

### 6.1 The staging

| # | step | produces | iterative? |
| --- | --- | --- | --- |
| 0 | rules engine, game driver, ladder harness | the substrate everything else is measured on | no |
| 1 | **rebuild and train the EV model** | an EV policy for both stages | no |
| 2 | derive `K` from it by self-play (§7.1) | a histogram per keep and `seat`, unconditioned | no |
| 3 | sweep the lattice by backward induction (§8) | `W` at all 29,282 states, and `σ` free alongside it (§8.4) | no |
| 4 | measure the **histogram boundary** (§8.2), and `μ` and measured `W` by playing games (§8.5, §10) | where the hand stops being atomic, where games actually go, and an independent `W` to audit step 3 against | no |
| 5 | **the gate** (§6.2), which also yields the **win-rate solver boundary** | whether steps 6–7 are worth running, and where they apply | no |
| 6 | re-solve for `W` inside the win-rate solver boundary | a win-rate policy where it matters | no |
| 7 | repeat 2–6 | | **yes** |

Only step 7 is iterative, and only because `K` depends on the policy that generated it. Everything
above it is a finite computation with a known cost.

Steps 4 and 5 are independent of each other despite the ordering: **the gate does not consume
`μ`**, because §6.2's sweep already aggregates local improvements to the root. §18.2 exploits that
by running a first gate before `μ` has been measured at all.

**Step 1 is not a formality, and this document should stop implying it is.** Because v4 is a
reimplementation (§16), "the EV model" is not something that exists and gets run — it is the rules
engine, the discard solver, the pegging trainer, the kernel extraction and the outer loop, all
**rebuilt**. It is the single largest work item in v4, it produces no new answer, and every step
below it is blocked on it. §18 sequences around that and §17 records it as the risk it is.

What *is* inherited is the design (§1.2). v3's architecture for this step is known to work, its
parameters are known, and its outputs are known **in advance** — which converts the largest work
item from research into re-derivation, and hands v4 the cheapest correctness test it will ever
get. A rebuilt EV model that does not reproduce `δ_peg ≈ 0.28` and stale `δ_discard ≈ 0.005`
(§2.2) has a bug, and that single check covers the rules engine, both solvers and the outer loop
at once.

**Why the loop closes at step 2 rather than step 1.** `K` is strategy-dependent, so a policy
re-solved inside the win-rate solver boundary invalidates the kernel it was solved against. Steps
2–6 therefore repeat, but steps 0 and 1 do not: the EV model outside that boundary is asked only
for a self-play fixed point (§5.7), and re-solving it against a slightly moved policy buys nothing
at the precision anything downstream can measure. If that assumption turns out to be wrong, §17's
handoff risk is where it will show up.

### 6.2 The gate

The measurement that decides whether steps 6 and 7 happen at all, run **before** the expensive
trainer is built.

**What it computes.** Sweep the lattice twice: once with EV play everywhere, once with play
re-solved for `W` wherever re-solving changes the choice. Then read a single number off each —
`W(0, 0, seat)`, the hero's win probability at the start of a game.

The second sweep is also what *produces* §8.2's win-rate solver boundary: the states where the two
sweeps chose differently, and by enough to pay for. Gate and boundary are one computation, which
is why the boundary cannot be an input to the gate.

**And that is the whole answer, with no weighting step.** The temptation is to average the
per-state improvement against `μ`, and it would be wrong — double-counting, because backward
induction has already done exactly that aggregation. A local improvement at some state propagates
to the root through the sweep, weighted by the probability of reaching it, which is what a sweep
*is*. So `μ` earns its keep in §10 by deciding **where to spend training budget**; it has no role
in aggregating the result. Two different jobs that look like one.

**Why it is a ceiling and not an estimate.** "Locally re-solved" means solved, not trained — the
re-solved play in the second sweep is as good as the solver can make it, which no learned model
will match. So the gap it reports is an **upper bound** on what a real win-rate model delivers,
and the true figure is somewhere below it. That asymmetry is what makes it a usable gate: a small
ceiling is conclusive, a large one is only permissive.

**The decision rule.** Compare the gap against §11.2's resolution — the difference in win rate the
ladder can actually distinguish at an affordable number of pairs. Below it, the project is
re-scoped rather than executed, because v4 could build something better and be unable to
demonstrate it (§17). Above it, steps 6 and 7 proceed, and the ceiling becomes the number every
later result is measured against.

This is a milestone (§18), not a footnote, and it is the reason §5.1's H1 is stated so that it can
fail.

#### 6.2.1 The shape of the gate, measured before paying for it

The gate is two sweeps and one number, and the second sweep is the expensive half. Its *shape* is
much cheaper: at a grid of states, price the fifteen throws of a fixed set of deals both ways and
record what an EV discard gives up.

**The reading only means something if the estimator is held fixed.** Comparing a win-rate choice
against stage 1's exactly-enumerated points ranking mixes two differences — the objective, and the
fact that the win-rate pricing marginalises over opponent holdings where stage 1 conditions on the
six cards actually held (§8.1.2). So the throws are *also* ranked on points using the **same**
sampled tables, and the difference between the two readings separates them. Choices are made on one
`by_keep` sample and scored on an independent one, so the gap is not credited with the noise that
picked it; that correction is worth +0.00003, reported rather than assumed.

1,568 states x 300 deals, every model and table `solved+pegging`. `epsilon` is the optimality gap —
both throws ranked from the *same* tables, so a win-rate optimiser could always fall back on the
points choice and it is **non-negative by construction**. The mass-weighted column is the one that
matters, and it runs about double the plain mean: visited mass sits on precisely the states where
`epsilon` is largest.

| `rem` | `epsilon` | mass-weighted | max | vs `solved+pegging` | points paid | differ |
| --- | --- | --- | --- | --- | --- | --- |
| 0–4 | 0.0140 | **0.0270** | 0.1039 | 0.0181 | 2.45 | 78% |
| 4–8 | 0.0098 | 0.0202 | 0.0916 | 0.0146 | 1.36 | 60% |
| 8–12 | 0.0039 | 0.0094 | 0.0300 | 0.0075 | 0.71 | 46% |
| 12–18 | 0.0009 | 0.0024 | 0.0154 | 0.0035 | 0.42 | 38% |
| 18–26 | 0.0005 | 0.0014 | 0.0050 | 0.0028 | 0.33 | 33% |
| 26–45 | 0.0002 | 0.0005 | 0.0021 | 0.0025 | 0.27 | 30% |
| 45–122 | 0.0001 | **0.0000** | 0.0008 | 0.0031 | 0.23 | 27% |

**`epsilon` is zero far from the target, and that is the check that licenses the rest.** Out there
`W` is affine in points, an affine transform cannot reorder fifteen throws, so the two objectives
must agree — they do, to four decimals. Near the target there is no prior to check against, which is
why it matters that there is one out here.

**The grid is graded, and it has to be.** `epsilon` swings from nothing to 0.10 across the last
dozen points while being flat at zero over the other hundred, and the visited mass concentrates in
the same place. A uniform stride-4 grid read the mean inside `rem <= 12` as 0.0022 against a
mass-weighted 0.0105 — under-resolving by five times exactly where the answer lives. `gate.BANDS`
spends the budget accordingly: every tenth point early, every point over the last eleven.

**It predicts the ladder.** The performance-difference identity turns per-decision advantages into a
game:

    W(new) - W(old)  =  decisions per game  x  sum over states of  mu(S) x advantage(S)

At 8.99 decisions a game, `epsilon` confined to `rem <= 12` predicts **+0.0085**; the ladder
measured **+0.0074** for `late-win-rate-12` over `pegging-aware` on 16,000 pairs. Fifteen percent
apart, using the *old* policy's occupancy in an identity that wants the new one. Applied
everywhere it predicts **+0.0112** over `solved+pegging`, and `late-win-rate-12` already realises
+0.0120 — so the first-order model is collecting essentially all of what this estimator can see, and
more would need a better estimator rather than a better search.

**On §6.2's "no weighting step".** That warning is against averaging per-state improvements against
`mu` *in addition to* running the second sweep: the two are the same aggregation done forward and
backward, and doing both would count the propagation twice. Doing this one **instead** of the sweep
is legitimate, and the agreement above is the evidence. It also arrives with an error bar the sweep
does not have, since it can be checked against played games.

**Two ways this was got wrong first**, both surfacing as a prediction too small to explain the
ladder: a pair is two games, so `(W - L) / N` is twice the win-rate edge and must not be compared
against a per-decision advantage; and the uniform grid above. Together they accounted for a factor
of five.

### 6.3 Stage 1 under the new objective

**Minor relative to stage 2**, and worth saying explicitly rather than leaving to inference. The
discard solver's *design* carries over intact — the 962,988-node structure and the suit-rotation
canonicalization are facts about cribbage rather than about v3 (§3.6) — though the code is
rewritten with everything else (§16).

**Outside §8.2's win-rate solver boundary, stage 1 does not change at all.** It is the EV model,
solved exactly as v3 solved it, against an unconditioned kernel. Everything below concerns the
region inside that boundary.

What survives the objective change, and what does not:

| | fate |
| --- | --- |
| the node structure and canonicalization | unchanged |
| the 15-way choice and its fixed-point iteration | unchanged |
| the opponent-model feedback loop | unchanged |
| the annealing sharpness schedule | unchanged in form, retuned |
| the value being priced against | **changes** — from a scalar mean to `W`, conditioned on `S` |
| damping on that value | **dies** — you cannot damp toward a distribution the way you damp toward a mean |
| the drift metric on it | **dies**, and needs a distributional replacement |
| the CRN noise floor | survives in form, but must be recalibrated whenever the state distribution moves (§10.4) |
| `δ_discard`, in points per hand | becomes `ε_discard`, in probability (§4.2) — a different quantity, not a rescaling |

**The cost, and why it is still minor.** The discard problem multiplies by the number of
in-boundary states rather than by all 29,282, which is what keeps it affordable. But note the
direction of the multiplication: it is the *same* 962,988 nodes re-priced per state, so the work
scales with the boundary's size and not with anything about the discard structure itself. If the
win-rate solver boundary comes back large, this is the first place the cost shows up.

**And §3.5's warning applies here first.** The discard is exactly where v3's "constant across all
fifteen options, so ignore it" shortcuts live. Under `W` they are not constants, and every one of
them has to be re-derived rather than ported.

#### 6.3.1 What the EV solve produced

Built at M4, under the EV objective with `peg_ev` zero — stage 2 does not exist until M5, so the
solve prices a hand that never pegs. The structure is the part being validated here; the policy is
not final until the pegging term is fed in.

| | |
| --- | --- |
| nodes | **962,988**, representing **20,358,520** deals — `C(52,6)` exactly |
| crib matrix | 169 x 169, every cell reachable, thinnest backed by 6 four-card cribs |
| solve | 12 iterations, 41 s |
| `δ_discard`, stale | **0.00121** — inside v3's 0.005 |
| `δ_discard`, mixing | 0.00696 at the final temperature |
| mean value of the best throw | dealer **13.40**, pone **3.79** |

Both counts are independent confirmations rather than restatements: 962,988 and `C(52,6)` are
derived here by enumeration and agree with §3.6, which is what makes the suit-rotation quotient
*exact* rather than merely a consistent hash. The dealer-pone spread of 9.6 is likewise a check —
it must come out at twice the mean crib plus heels, and it does.

**The policy plays recognisable cribbage, and nothing told it to.** Nothing in the solver mentions
fives:

* the **dealer throws `(5,5)` sixty-one times more often than the pone**, and any five nine times
  more often (12.2% against 1.3%);
* the dealer's most-thrown pairs are **connectors** — `78` (a fifteen), `23`, `68`, `A3`, `JQ` —
  cards that combine well in a crib it scores;
* the pone's are **wide junk** — `TK`, `QK`, `AK`, `7K` — cards that combine badly in a crib it
  concedes.

This is the check worth having, because a sign error on the crib term would converge, satisfy every
mechanical invariant, and play the strategy backwards.

**One structural choice worth recording.** `showtable.py` tabulates what `score_show` says for every
`(four cards, starter)` and takes means by subtracting blocked starters, rather than deriving the
mean in closed form from separable rank, flush and nobs terms. The closed form is ~200x cheaper to
build and was rejected: it is a **second description of the scoring rules**, and §3.7 names the
crib's five-card flush and his nobs as exactly the rules that fail quietly. Measured, the
tabulating route is also *faster* than v3's per-node correction — nine minutes once, against v3's
29M scoring calls — because it pays per holding rather than per node.

#### 6.3.2 What stage 1 is worth on its own

The solved discard was added to §11's ladder twice, with the play held to random and to the one-ply
heuristic. Holding the discard fixed while swapping the play is what isolates the stage.

| policy | elo | |
| --- | --- | --- |
| solved discard + one-ply play | **1111** | |
| one-ply play, crib-blind discard | 1013 | |
| solved discard + random play | 865 | |
| one-ply play at T=1 | 819 | |
| one-ply play at T=4 | 317 | |
| random | 0 | pinned (§11.2.3) |

200 pairs per series, seven series, ratings pooled over the field (§11.2.3). **These are on the
superseded draw-parameter scale** (§11.2.4.1), which ran about 1.6x wider than the score scale now
used — `solved+simple` rates 746 under it. The *ordering* and every LOS here stand; only the
spacing changed, and the numbers are left as recorded because a rating is a fact about the run that
produced it. The three comparisons that matter:

* **the solved discard alone is worth +865 ± 43 Elo** over uniform play — it beat the random bot
  190-10-0;
* **added to a bot that already pegs, it buys +98 ± 21** (LOS 1.000);
* but **it is 148 ± 21 Elo *behind* a bot that pegs heuristically and discards blind**. A solved
  discard does not compensate for random play.

### 6.4 Scale and computational complexity

The section's second job, and the one v3 only ever answered retroactively. These are v3's figures,
and the third column matters as much as the second: **almost none of them are counts of the whole
reachable space**, and carrying them forward without their qualifier is how a budget comes out
wrong by an order of magnitude.

**What v3 measured**

| quantity | value | what it actually is |
| --- | --- | --- |
| information sets, plies 1–2 | 35,490 | **projection**, not a count — per-holding counts measured over a 200-holding sample per seat, scaled to the full holding population |
| plies 1–4 | 1,307,946 | same projection |
| plies 1–6 | 7,430,250 | same projection |
| plies 1–8 | 7,473,548 | same projection |
| trained table | 2,835,543 keys | keys the trainer **visited**, not keys that exist. Coverage-limited: 44% of real decisions land outside it (§2.3) |
| storage | 40 bytes a slot | after the packed layout; the naive row was 216 |
| self-play throughput | ~478k episodes/s single core, **2.67M/s on ten** | the compiled kernel, warm |
| 2^30 episodes | 402 s | on ten cores |
| one full outer iteration at 2^30 | ~500 s | both stages plus the gap measurement |
| ten outer iterations | 87 min | |
| outer loop stalls after | ~6 iterations | contraction factor → 1.0; more iterations at the same budget do not help |
| belief-tree best response | ~1.2 s per hand | **with caching and with belief pruning at 1e−5** — not an unpruned figure |
| six-ply solve, 100 cycles | ~25 min | over the **top 150 holdings only**, which are 43% of prior mass, with a bounded cache |
| freezing decided nodes at α = 1e−2 | 2.04× wall-clock | from an 8.2× node-count reduction |

Two entries earn their place as warnings rather than as budget inputs. The **ply projections**
flatten between 1–6 and 1–8 — by the seventh card most hands are forced, so a six-ply window is
very nearly the whole problem (§9.1). And the **2.04× from 8.2×** is the standing reminder that a
node-count reduction is not a speedup, because the nodes removed were the cheap ones.

**Where v4's cost is, which is not where v3's was**

The lattice sweep — the part that sounds expensive — is **free**. 29,282 states against a kernel
support on the order of a couple of thousand outcomes is roughly 5 × 10⁷ multiply-adds: sub-second.
§8 is not a performance problem and should not be optimized.

Every real cost sits in two other places:

* **estimating `K`.** A histogram needs far more samples than a mean, and its tail converges
  slowest while mattering most (§7.1.3). This is the dominant cost of the design, and it inherits
  the throughput figures above directly, since it is the same self-play kernel;
* **the expansion inside the histogram boundary** — within-hand states and ordered awards (§8.3) —
  and, over the wider win-rate solver boundary, a discard problem re-priced per state (§6.3). Both
  are sized by §8.2's measurements, which is why those gate everything downstream.

**Rule for this section.** Every model in §9 carries a rough order of magnitude here before it is
built, quoted against a named key from §9.1 and against the harder target of §7.1.1's histogram.
Every figure added later states what it is a count *of* — the table above is the reason.

## 7. Software design concepts

The high-level concepts and contracts — the *what* and *why*. §16 has the actual file tree.

### 7.1 The hand-level transition kernel

**The interface between the hand solver and the score solver**, and v4's analogue of v3's
`[1820, 2]` mean array (§2.1). v3's most load-bearing design decision was the argument for why
that array could be keyed on the keep alone; this subsection has to do the same work for v4, and
it is the thing most likely to be got wrong.

Deliberately placed before §8 and §9: both solvers are *defined* by this interface, so it cannot
be described after them.

#### 7.1.1 The proposed abstraction: a histogram over hand outcomes

`K(S)` is a **joint histogram over `(Δ_h, Δ_v)`** — how many points each player scored in one
hand — carrying the probability of each outcome pair. The sweep in §8 then reads

```
W(S) = Σ over outcomes   K(S)[Δ_h, Δ_v] · W(s_h + Δ_h, s_v + Δ_v, other(seat))
```

which is a weighted sum against the histogram and nothing more.

Four properties make this a good abstraction, and one makes it insufficient.

**It is exact on its support, not a discretization.** Cribbage scores are small non-negative
integers, so the histogram's bins are the outcomes themselves. Unlike every continuous domain
where a histogram trades resolution for size, there is **no binning error here at all** — the only
error is sampling error (§7.1.3). That is a stronger position than it looks, and it is the main
argument for the abstraction.

**The support is bounded and sparse.** Each of `Δ_h` and `Δ_v` is bounded by what one hand can
produce, so the dense grid is on the order of 1,700 cells — but the great majority of pairs never
occur, and the representation should be sparse rather than dense. The bound and the realized
support should both be measured rather than assumed; the realized support is also exactly what
§4.4's swing is a spread over.

**It composes with the DAG.** The sum above is the entire inner loop of §8's sweep, so nothing
about the endgame solver depends on how `K` was produced. That is what lets §7.2 forbid the
endgame solver from importing a policy.

**The joint is kept, but not for the reason first given here.** This subsection used to assert
that `Δ_h` and `Δ_v` are *strongly negatively* correlated — that pegging is a differential, so a
point to one is a point denied the other — and called storing marginals the single easiest way to
get `K` wrong. Measured over 20M hands at M6, that is false in both halves:

| | correlation |
| --- | --- |
| pegging deltas | **+0.180** |
| show and crib deltas | −0.020 |
| whole-hand totals | **+0.049** |

Pegging is **not** a differential. Only the go and the last card are; pairs, runs and fifteens are
*shared opportunity*, so a live hand scores for both players and a dead one for neither — which
makes the pegging correlation positive, not negative. And the crib going to one seat raises the
dealer's mean rather than inducing dependence between the totals.

The conclusion survives, weakened and for a different reason. Against the independent product of
its own marginals the true joint has **total variation 0.025**, and in the tail regions that decide
games the two agree to within a percent — `P(either seat ≥ 24)` differs by 1%, `P(pone ≥ 20)` and
`P(dealer ≥ 28)` by less. The one region with real structure is *both* seats scoring well, where
the joint runs **9% above** independence, which is the shared-opportunity effect showing up where
it should.

So: store the joint, because 0.025 is not nothing and correlation only measures *linear*
dependence. But it is a modest correction rather than a load-bearing one, and a design that had
been forced onto marginals would have been wrong by a few percent in one corner rather than
catastrophically wrong everywhere.

#### 7.1.1.1 What `K` measured

Estimated at M6 from 100M hands of `solved+pegging` self-play (solved discard, 2^30 pegging table, served
cold), 161 seconds:

| | |
| --- | --- |
| outcomes in the support | **1,981** |
| span `(Δ_pone, Δ_dealer)` | (43, 63), against §8.2.1's ceilings of 49 and 77 |
| density of the grid the span implies | **0.70** |
| means | pone 10.35, dealer 16.35 |
| correlation | +0.061 |
| rarest observed outcome | 1.0e-8 |
| mass in outcomes rarer than 1e-5 | **0.0016** |
| seed-to-seed total variation at 10M hands | **0.0043** |

Three readings. **The support is smaller and denser than the sparse representation assumes** —
1,981 outcomes at 70% density is not the "great majority of pairs never occur" this section
originally supposed. Sparse storage still costs nothing and the span is what makes the grid
tractable, but the sparsity argument was overstated.

**The tail is thinner than feared.** Everything rarer than one in a hundred thousand accounts for
0.16% of the distribution combined. That is the empirical half of why §7.1.3's stratified sampling
was dropped: there is not much mass out there to resolve.

**Sampling error is 0.0043 in total variation** between two independent 10M-hand estimates. §4.6
notes this propagates into `W` amplified by the number of hands between `S` and the terminal, and
that amplification is still unmeasured — it is what M7's sweep will show.

#### 7.1.2 Where the abstraction fails, and why it is the same failure as §5.4

A histogram records **how much** each player scored, not **when**. Near the target, when decides
the game: a pone who pegs out wins before the dealer counts (§3.4), and a histogram that says
"pone +8, dealer +24" cannot say who crossed 121 first.

So the histogram abstraction and the atomic-hand assumption are **the same statement**, seen from
the representation side and the game side. §8.2's histogram boundary is exactly where the
histogram stops being sufficient, and inside it `K` has to be expanded into an **ordered award
sequence** — the same outcomes, with enough of the arrival order to resolve who crossed first.
§12 records these as one approximation rather than two.

The design consequence is that there are two kernels, not one: a cheap histogram everywhere
outside the histogram boundary, and an expanded form inside it. §5.5's sizing is what makes that
split necessary; the boundary's narrowness is what makes it affordable.

#### 7.1.3 Estimation, and where the cost actually lands

`K` comes from self-play under the rebuilt EV solver of §6.1 — a policy this project has to build
before it can sample from it. **The kernel is downstream of the largest schedule item in v4**,
which is worth stating because this subsection is otherwise easy to read as though the generator
already exists.

A histogram is far more expensive to estimate than a mean, and the expense is not uniform. The
body of the distribution converges quickly; the **tail** does not, and the tail is what decides
games near the target — a 24-hand from 100 is rare and matters enormously. So the sampling burden
is heaviest exactly where the accuracy requirement is strictest, which is the inverse of the usual
situation.

**The answer turned out to be speed, not cleverness, and that is worth recording because the
opposite was nearly built.** The obvious loop through `rules/hand.py` managed 2,164 hands a second,
which puts a `1e-6` cell at thirteen hours and makes stratified importance sampling look necessary.
A scope was drafted for it — weighted histograms, strata with exactly-known probabilities, an
allocation rule — about four and a half days of work whose central risk was that a wrong stratum
weight biases `K` silently, the same failure that had already appeared twice elsewhere (§10.1.1,
§7.4).

Profiling first would have shown that none of the 2,164 was the *game*. 41% was canonicalising six
cards and pricing fifteen throws whose answer never varies, 21% re-deriving show scores
`showtable` already holds, and the rest reaching the pegging table through Python objects. Every
one had an answer that already existed. `score_histogram/generate.py` assembles them into one
compiled loop and reaches **563,679 hands a second — 260 times faster** — which puts a `1e-6` cell
at **three minutes** and a `1e-5` cell at twenty seconds.

**Stratified sampling was therefore dropped rather than deferred.** Uniform sampling now resolves
the tail well past where `K`'s support runs out, at no risk of bias. If some later use needs
`1e-8`, stratification composes on top of a fast generator and nothing here forecloses it — but it
should be justified by a measured shortfall, which is precisely what the first scope lacked.

Two further points for whoever builds it:

* **`K` is score-dependent whenever the policy is.** v3's kernel could be written without `S` only
  because v3's policy never looked at the board. v4's policy inside the win-rate solver boundary
  does, so `K` there depends on `S` through the policy even before §7.1.2's ordering problem is
  considered — and that band starts well outside the histogram boundary (§8.2);
* **`K` is strategy-dependent, so it moves.** §6.1's outer iteration re-derives it as the policy
  changes, and §4.6 records that its sampling error propagates into `W` amplified by the number of
  hands between `S` and the terminal — an amplification that is currently unmeasured and carried
  as a risk in §17.

### 7.2 Shared data classes

The types that cross module boundaries, what each guarantees, and which modules are forbidden to
know about each other.

**The shared vocabulary**

| type | guarantees | owned by |
| --- | --- | --- |
| `Card`, `Rank`, `Suit` | §3.1's two identities are **separate accessors**, never one integer: `value` for the running count, `rank` for pairs and runs | rules |
| `Seat` | `PONE` or `DEALER`. A distinct type with no arithmetic and no ordering | rules |
| `Outcome` | one hand's result: totals `(Δ_h, Δ_v)`, or an ordered award sequence inside the histogram boundary (§7.1.2) | rules |
| `S` | a lattice state; live-ness is checkable, and `other(seat)` is the only way to flip a seat | lattice |
| `H` | a within-hand state; carries live scores, phase, and an `InfoKey` | rules |
| `InfoKey` | the pegging information set (§9.1). Opaque to everything except the model that consumes it | pegging |
| `Kernel` | a sparse histogram over `Outcome`, summing to 1, **plus its provenance** (see below) | kernel |
| `Policy` | maps an `InfoKey` to **per-action values**, plus the serving rule that turns them into a distribution. Only the play path returns a card; values are for explanation and measurement (§11.1, §13.3) | policy |
| `WinTable` | `W` over all 29,282 states, plus the `Kernel` it was swept from | lattice |

**Three axes that will collide unless the types stop them.** v3 had two — `seat` versus role — and
they produced seven bugs. v4 adds a third:

* **hero/villain**: whose value is being written (`s_h` versus `s_v`);
* **pone/dealer**: which role that player holds this hand;
* **player identity**: which of the two seats at the table, in the driver and the ladder.

All three are two-valued, all three are tempting to store as `0`/`1`, and any two of them being
the same type is a bug waiting for the first asymmetric test case. They are three distinct types,
none convertible to the others, and none of them an integer.

**Provenance is part of the data, not metadata**, and it is a type guarantee here rather than a
serialization convention — §13 is where the same requirement is enforced on disk. A `Kernel`
carries the policy that generated it
and the sample count behind it; a `WinTable` carries the kernel it was swept from. This is a type
guarantee rather than a bookkeeping nicety, because §6.1 iterates: a kernel re-derived from a
moved policy is a *different object* that is structurally identical to the old one, and without
provenance a stale one is undetectable. v3's inert serving grid (§2.3) was the same class of
failure — an artifact whose meaning depended on something not carried with it.

**What may not import what**

* **rules imports nothing.** Scoring, legality and the driver know about cards and seats, and
  about no solver, policy or model;
* **the endgame solver takes a `Kernel` as an argument and never imports a `Policy`.** That is
  what lets §8 be run against the EV policy, a re-solved policy, or a stub without knowing which,
  and it is the single most valuable boundary in the design;
* **the pegging model owns `InfoKey` and nothing else may destructure it**, so §9.1's key can be
  changed without touching the lattice, the ladder or the trainer;
* **the ladder constructs a rung and its metric from one `Policy` object** (§11.1), which is the
  boundary that makes v3's argmax/serving disagreement unrepresentable.

### 7.3 Artifacts and reproducibility

§7.2 makes provenance a property of the in-memory types. This subsection is the same requirement
enforced on what gets written down, plus the parts that exist only on disk — kinds, versioning,
retention. §16 gives the locations.

**An artifact is data plus everything needed to interpret it.** Not data plus a filename. v3's
most expensive measurement bug was a table whose meaning depended on a serving sharpness stored
beside it and applied by nothing (§2.3): the numbers were right and the interpretation was wrong,
which no amount of care at the call site would have caught.

#### 7.3.1 The kinds

| artifact | contains | produced by |
| --- | --- | --- |
| **rules build** | an identifier for the scoring and pegging implementation, and nothing else | §3, once per change |
| **EV policy** | discard weights and the pegging model, with its serving rule | §6.1 step 1 |
| **kernel** `K` | sparse histograms over `(Δ_h, Δ_v)` per keep and `seat`, plus the expanded form inside the histogram boundary | §6.1 step 2 |
| **win table** `W` | 29,282 values, and `σ` alongside | §6.1 step 3 |
| **boundary map** | which states lie inside each of §8.2's two boundaries | §6.1 steps 4–5 |
| **mass map** `μ` | forward-pass visit probabilities, under a named policy | §10.1 |
| **win-rate policy** | the re-solved in-boundary strategy, as an averaged iterate (§5.7) | §6.1 step 6 |
| **ladder result** | pair outcomes, ratings, the LOS matrix | §11.2 |
| **game log** | played games, packed — see §7.3.5 | §11.2's ladder, read by §13's trainer |

#### 7.3.2 What travels with each

| artifact | must carry | because without it |
| --- | --- | --- |
| any of them | the **rules build** | §3.7's drift makes figures *incomparable*, not merely dated |
| a policy | its serving rule | the same weights served two ways are two strategies (§11.1) |
| a kernel | the generating policy and the sample count | a stale kernel is structurally identical to a fresh one |
| a win table | its kernel and both boundary maps | `W` is a claim about a strategy pair, not about cribbage |
| a mass map | the policy it was measured under | `μ` is policy-dependent (§10.1); an unlabelled one weights training by the wrong distribution |
| a ladder result | every participant's full identity | a rating means nothing except relative to its field |

The first row is the one v4 needs and v3 did not. Because v4 rebuilds the rules (§16), a scoring
divergence silently invalidates every comparison against v3 rather than merely aging it — so the
rules build belongs in every result, not in a README.

#### 7.3.3 Versioning by iteration, and what to keep

§6.1 re-derives `K`, `W` and the policies every outer cycle, so **artifacts are versioned by
iteration and never overwritten.** An outer loop that clobbers its own inputs cannot be debugged;
v3's stall (§2.3) was diagnosable only because successive iterations survived.

That has a storage consequence worth deciding rather than discovering, since the kernel is the
large artifact — a sparse histogram per keep and `seat`, times every iteration:

* **keep always**: boundary maps, win tables, ladder results, and every run's settings — all small;
* **keep for the first iteration, the last, and any a published claim rests on**: kernels and
  policies;
* **anything discarded must be re-derivable** from what was kept, plus a recorded seed.

#### 7.3.4 Reproducible means re-derivable, not re-runnable

The bar is that someone holding the artifact can say what produced it and reproduce it to within
its stated sampling error — not that a command replays bit-for-bit. Seeds are recorded as
provenance, but **a result that holds only for one seed is a result about that seed**, and §11.3's
calibration is how that gets found out.

Two things follow that are easy to skip:

* **every published number names its artifact and its rules build.** §6.4's table is the model —
  its third column exists precisely because figures without provenance turned out to mislead;
* **the outer loop's settings are artifacts too.** Episode budgets, boundary thresholds and
  §10.4's stratum allocations all change results, so they version with the run rather than living
  in the memory of whoever launched it.

#### 7.3.5 The game log, packed

The log is the one artifact whose *count* is unbounded: §11.3's calibration wants thousands of
paired games per claim and the corpus accumulates across every iteration, so the format is sized
for **~10M games** rather than for the current run.

**Nine bytes a hand**, which is the entropy of a hand to within two bits:

| field | count | bits |
| --- | --- | --- |
| the deal | `C(52,6)·C(46,6)·40` | 53 |
| both discards | `C(6,2)²` = 225 | 8 |
| both play orders | `(4!)²` = 576 | 10 |
| | | **69.7 → 9 bytes** |

Everything else is **derived on read**, which is §7.3.4's *re-derivable, not re-runnable* doing
real work rather than describing an aspiration:

* **awards and scores** replay exactly, which makes every read a standing test of the rules
  engine rather than a formality;
* **who dealt** alternates (§3.1), so one flag per game settles every hand;
* **the play interleaving** is decided by the rules (§3.2), so only each player's ordering of
  their own four cards is free information. This is the field that makes nine bytes reachable:
  recording eight decisions at two bits each would cost 16 bits where the orderings cost 10.

**Measured**: 9.65 B/hand including the index, 122 B/game at 12.6 hands a game — so **1.22 GB for
10M games**, of which 80 MB is a per-game index buying O(1) random access. §13's trainer reviews
one hand out of a corpus far too large to hold, which is what the index is for.

Two design consequences worth recording. The record is **fixed-width**, so hand *i* is at a
computable offset and no scan is needed; and a **seed-only** log would be 3 B/hand but would be
re-derivable only against the same RNG and deck order, coupling the artifact to an implementation
detail §7.3 otherwise keeps out. Storing the deals is the better trade at this size.

The awkward case, and the reason it costs nothing: a game stops the instant somebody reaches 121
(§3.4), so the **last hand of every game is truncated** — cards nobody ever chose an order for.
Encoding partial orderings would cost 7 bits a player instead of 5 and push the record off nine
bytes. Instead the unplayed cards get a canonical filler order that is never read, because replay
starts from the same scores and stops at the same award. The tail is unreachable by construction.

**The question v3 could not answer** was *"is this table the one that produced that ladder row?"* —
which is exactly what the inert-serving-grid bug turned on. §7.2 makes provenance part of the
type; this subsection makes it part of the file. Between them the question is answerable by
inspection rather than by memory.

### 7.4 Testing strategy

v3's suite mostly accumulated alongside its code, which is how a large part of it ended up
asserting v3's structures rather than cribbage (§16). v4 should decide this deliberately instead
of by accretion, and the decision is a design concept because it determines what the code is
allowed to be:

* **rules and scoring get tested as specification** — from the rules, ahead of the code, against
  hand-worked cases. These are the tests that survive a refactor; §3.1–§3.4 are their source and
  §3.7 lists the ones most likely to be got wrong;
* **structural tests are for invariants, not shapes.** Assert the zero-sum identity across the
  lattice, that a belief stays normalized, that exploitability is non-negative, that a kernel's
  outcomes sum to 1 — properties that stay true when the representation changes. Do not assert
  key packing or array layouts, which is how a test suite becomes a wall against redesign;
* **v3's numbers are acceptance tests** for the rebuilt EV model (§6.1), and the strongest ones
  available: they cover the whole stack end to end and cannot be satisfied by a plausible but
  wrong implementation;
* **every measurement path needs a test that it measures what it claims.** v3's most expensive
  bug was not a wrong answer but a right answer about the wrong object — a ladder scoring the
  argmax while the metric scored the mixture. A test pinning a rung and its metric to one policy
  object would have caught it, and §11.1's interface is what makes that test writable.

**The compiled kernel is a second description of the rules, and is guarded as one.** §9.2's
throughput needs it — interpreted Python is four orders of magnitude short of 2^30 episodes — so
the duplication is forced rather than chosen. `tests/pegging/test_kernel.py` plays random deals
through the kernel, replays *its own card sequence* through `rules/pegging.py`, and requires the
awards to agree seat by seat. That test found the kernel never passing the turn, on the second card
of the first hand it ran.

**Building an oracle for that half.** `src/mini_pegging/` shrinks the *game* rather than the model:
`(ranks, copies, hand size, count limit)` become parameters, and cribbage is the case
`(13, 4, 4, 31)`. Everything smaller is small enough to solve outright — measured, a six-rank
three-card game has 3,376 information sets and a six-rank four-card game 22,415, against a real
game that is out of reach. Two properties make it worth anything:

* **it reduces exactly.** At cribbage parameters `mini_pegging/rules.py` reproduces `rules/pegging.py`
  award for award on random deals. Without that the toy would be a different game and nothing
  measured on it would transfer — the same discipline `kernel.py` is held to, and for the same
  reason: this is a third description of the rules;
* **the oracle is itself checked by brute force.** `mini_pegging/exact.py` computes exploitability by
  maximizing over belief states, which is standard and easy to get subtly wrong. On the smallest
  games every deterministic responder strategy is enumerated — 512 of them in one case — and the
  maximum must equal what the belief tree reports. It does, to nine decimal places.

That gives, for the first time, a **known answer** to compare `pegging/exploit.py` against, and
`tests/pegging/test_bridge.py` runs the production tree on shrunk games and requires exact
agreement. It found a real bug on its first run.

**`opening_belief` was not building a belief.** It took stage 1's *marginal* over opponent holdings
and masked out the infeasible ones — excluding a holding when it became impossible, while leaving
it at full weight when it merely became unlikely. A responder holding two aces believed the
opponent also held two aces **four times too often**, and the whole belief was off by a total
variation of 0.198. The correction is `availability`: reweight each holding by how much the
responder's own cards deplete the deck, which is a graded ratio rather than a gate. With it, the
production tree reproduces the exact answer to machine precision on every game tried, at both
seats, under two different policies.

This is the *same* error as the deal sampler's (§10.1), in a second place, and it is worth naming
the reason neither was caught earlier: **both were checked against simulations that shared the
mistake.** The belief tree was validated against Monte-Carlo play of the same policy, and agreed —
because the sampler drawing those hands made the same independence assumption the belief did. Only
an exactly-solved game breaks that circle.

Still unmeasured, and the next question this machinery can answer: what truncating the population
to 150 holdings a seat costs against enumerating every one.

**The half with no oracle.** The bullet above covers the rebuilt EV model, and v4's genuinely new
components — the lattice sweep, the kernel, the within-hand expansion — have **no v3 counterpart to
check against at all**. §3.7 says this explicitly of mid-count termination, and it generalizes:
the new code is the untested code, and it is where the design's whole claim lives. Four things are
available and none of them are v3:

* **a small exact case.** Truncate the lattice to a handful of points, solve it by brute force
  over full game trees, and compare against the sweep. Small enough to be exhaustive, structurally
  identical to the real thing;
* **monotonicity.** `W` is non-decreasing in `s_h` and non-increasing in `s_v`. Cheap, holds
  everywhere, and catches whole classes of index error;
* **degenerate kernels.** A kernel that always awards the same outcome makes `W` hand-computable;
  one that awards nothing is a rules violation (§5.3) and should be rejected rather than looping;
* **the histogram boundary.** Atomic and expanded valuations must agree *outside* it by
  construction — that agreement is a test, and the point where it fails is the boundary itself
  (§8.2), so the measurement and its test are the same computation.

**Stochastic components are a test category, not a special case.** §11.1 makes every bot mixed, so
seeded reproducibility and distributional assertions apply throughout rather than at one call
site. v3's warning is concrete: a recycled uniform stream reused 8,192 draws across ~40,000
decisions and passed every non-distributional test it had. Assert the *distribution* a sampler
produces, not just that it returns a legal move.

**A suite that stops being run is not a suite.** v3's was ~1,665 tests in ~150 s with the long
runs behind a marker. Keep a comparable budget and the same split: the default suite fast enough
to run on every change, everything else explicitly marked.

### 7.5 What not to rebuild

v3 accumulated a lot of experimental scaffolding while answering questions that are now answered.
Because v4 is a reimplementation (§16), none of it is inherited by default — so this is not a
cleanup task but a **specification of what does not get written**, which is why it sits with the
contracts rather than at the end of the schedule.

* **one accumulator, one policy representation.** v3 carries two of each, every pair the result
  of an optimization that outgrew its original. v4 writes one of each, and it becomes one of
  §7.2's shared types;
* **do not port apparatus.** A module is apparatus when its **question is closed**, not merely
  when its result is written down — see the criterion below, which is easy to get wrong in a way
  that deletes something required;
* **the shipping training path is the only training path.** v3's is legible only after
  subtracting the scaffolding around it; v4's should not need the subtraction;
* **the renames**, which are contract changes rather than cosmetics. The three colliding axes of
  §7.2 become three distinct types, none of them an integer. And sharpness follows the standard
  convention — v3's parameter is an *inverse* temperature, so larger is sharper — with
  **training** and **serving** sharpness given separate names, since v3 measured them as different
  knobs with different optima and shared one parameter for them anyway.

**The criterion, stated carefully.** "It produced a number now in the design" is *not* the test,
and using it would delete something v4 requires. v3's equilibrium prototype produced §2.4's
results, which are recorded — but §5.7 commits v4 to equilibrium play inside the win-rate solver
boundary, with alternating updates and an averaged iterate. That prototype is not a closed
experiment; it is an
early draft of required functionality, and §2.4's reading was explicitly that *the method works
and the obstacle is scale*. The test is whether the **question** is closed. A model bake-off whose
answer is now a design decision is apparatus; a solver whose result was "this works but does not
yet scale" is a prototype of something on the critical path.

**What must be rebuilt deliberately.** This subsection is otherwise entirely negative, which is
dangerous under a reimplementation, because v4's load-bearing infrastructure sits next to the
experiments it is told to skip. These are not optional and should be scheduled rather than
discovered:

| | needed by |
| --- | --- |
| the compiled self-play kernel | §6.4's entire budget, and §7.1.3's kernel estimation |
| the belief-tree best responder | §4.5's exploitability metric **and** §11.2's best-responding rung |
| the mirrored-deal / paired-game harness | §11.2's pairing, which is what makes Elo affordable |
| the game log format | §13's trainer and every reproducibility claim in §7.3 |
| equilibrium machinery (regret matching, averaged iterate) | §5.7, inside the win-rate solver boundary |

The control on this subsection is §1.2's "what v4 does not re-derive" list. The failure mode is
the opposite of v3's: not a cleanup that grows into a rewrite, but a reimplementation that
reconstructs the scaffolding it was supposed to leave behind — or, from the table above, one that
leaves behind the scaffolding it was supposed to rebuild (§17).

## 8. The endgame solver

The brute-force solver, described **before** §9 so that the pegging models can be understood as
approximations to it. That ordering is the point: the exact solver defines what "correct" means,
and every model in §9 is then measured by how far it departs from it.

### 8.1 The sweep

```
for total = 240 down to 0:                       # s_h + s_v, descending (§5.3)
    for each live S = (s_h, s_v, seat) with s_h + s_v == total:
        W(S) = Σ  K(S)[Δ_h, Δ_v] · W(s_h + Δ_h, s_v + Δ_v, other(seat))
```

with `W = 1` for any successor where `s_h + Δ_h ≥ 121` and `W = 0` where `s_v + Δ_v ≥ 121`. Every
successor has a strictly larger score sum, so it is already computed when it is read — that is
§5.3's guarantee, and it is what makes this one pass rather than an iteration. The inner loop is a
weighted sum against `K(S)`'s histogram (§7.1.1) and nothing else, which is what keeps the solver
independent of how the kernel was produced (§7.2).

**The one assumption hiding in that recursion.** A successor where *both* players end at 121 or
more is not a real outcome: scores only increase, so whoever crossed first won and the hand would
have stopped there. A totals-only histogram cannot say which, so the recursion is valid only where
that outcome carries negligible mass — which §8.2 makes into a measurement.

**Invariants asserted during the sweep**, all cheap, each catching a different failure:

| assertion | catches |
| --- | --- |
| `W(s_h, s_v, seat) + W(s_v, s_h, other(seat)) = 1` | the seat/role confusion behind seven v3 bugs (§4.3) |
| `W ∈ [0, 1]` | kernel mass that does not sum to 1 |
| `W` non-decreasing in `s_h`, non-increasing in `s_v` | index and orientation errors (§7.4) |
| every successor already computed when read | an ordering bug in the outer loop |

#### 8.1.1 Resolving the terminal exactly, rather than assuming it away

§8.1 above calls the both-cross successor valid "where that mass is negligible". Measured against
§8.5's oracle, it is not. A flat split costs an RMSE of **0.106 inside `rem <= 21` with a worst
case of 0.47**, and sweeping the two extremes brackets `W(0,0,dealer)` anywhere from 0.437 to 0.681.
It is the largest error the solver had.

The fix is smaller than it looks. The naive reading is that `K` must become a distribution over
ordered award sequences — far larger and far slower to estimate. It need not: the sweep never wants
the sequence, only one number per state,

    share[seat, a_hero, a_villain] = P(the hero takes `a_hero` points before the villain takes `a_villain`)

where `a = 121 - score`. That is a `(2, 122, 122)` table, measured in `score_histogram/ordered.py`
by expanding hands through `rules/hand.award_stream` — the same generator that *defines* the award
order, so nothing is re-derived. With it the sweep matches the measured oracle to an RMSE of
**0.0018 overall and 0.0010 in the endgame corner**, and `W(0,0,dealer)` lands on 0.5591 against a
measured 0.5591 ± 0.0001.

#### 8.1.2 Pricing a discard against `W`

The sweep chooses nothing, so an unconditioned `K` is all it needs. A *discard* has to compare
fifteen throws, and a kernel that averaged over all of them cannot tell them apart. So
`score_histogram/by_keep.py` measures the same hand conditioned on the choice, and
`discard/win_values.py` prices with it — using **one step of §8.1's recursion**, so the discard
stays consistent with the `W` it reads instead of becoming a second description of it.

Three things had to be got right, and each was got wrong first:

* **the crib is keyed by throw, everything else by keep.** Conditioning it all on the keep averages
  the crib over throws, blunting exactly the keep-versus-throw trade-off a discard *is*;
* **coverage requires displacing the served policy.** At `T = 1e-9` it takes one throw per node,
  so fourteen of every fifteen keeps are never observed — precisely the ones a re-priced discard
  needs. Each pass gives the measured seat a uniform throw and leaves the opponent alone, which is
  not a distortion of the experiment but its definition: the hero varies, the opponent does not;
* **the race must be conditioned on the keep.** This one cost a ladder run to find. A table keyed
  by points-needed alone assumes every keep scores on the same schedule, and they do not — the
  share of a seat's own points arriving during the **play** runs 0.175 to 0.415 across the pone's
  tenth and ninetieth percentiles. The play resolves before either show, so two keeps with equal
  totals cross a whole phase apart. `by_keep` therefore stores per-keep phase distributions and
  `_walk` plays the hand phase by phase in rules order — heels, the play, the pone's show, the
  dealer's show, the crib. Only the play can produce a tie, so the crude "call it a draw" step is
  confined to the single phase where it applies.

What stays approximate, stated rather than buried: outcome marginals are multiplied rather than
jointly measured (TV 0.025 on the unconditioned kernel), and the estimate is not conditioned on the
hero's own six cards, so it lacks the blocker information stage 1 enumerates exactly. That last one
is why the objective must not be switched on too early — see below.

#### 8.1.3 The result: an endgame-aware objective beats a strict EV one

This is §1's hypothesis reduced to something the ladder can settle. Three bots share a pegging
model, an opponent and a rules engine, and differ **only** in what the discard optimises:

| rung | discard objective |
| --- | --- |
| `solved+pegging` | expected points, with the pegging term carried as zeros |
| `pegging-aware` | expected points, with the pegging term measured and filled in |
| `late-win-rate` | probability of *winning*, once within `switch` points of the target |

At 16,000 pairs a matchup:

| matchup | W | L | edge | LOS |
| --- | --- | --- | --- | --- |
| `pegging-aware` vs `solved+pegging` | 1,371 | 1,131 | **+0.0150** | 1.0000 |
| `late-win-rate@12` vs `pegging-aware` | 569 | 332 | **+0.0148** | 1.0000 |
| `late-win-rate@12` vs `solved+pegging` | 1,501 | 1,118 | **+0.0239** | 1.0000 |

The third row is not needed for the claim but is worth having: the field is **transitive**, and the
end-to-end edge is smaller than the two steps added together, which is what a paired-game edge
should do — it is a bounded rate, not a scale that adds.

**The three rows above are direct head-to-head tallies and rest on no model.** The field ratings
below come from a **uniform round-robin**, 28 matchups of 2,000 pairs, so that neither claim depends
on how a budget was allocated (§11.2.4.1):

| policy | elo | expected win rate vs `solved+pegging` |
| --- | --- | --- |
| `late-win-rate-12` | **820** | **0.5130** |
| `pegging-aware` | **816** | **0.5081** |
| `solved+pegging` | 811 | — |
| `solved+simple` | 746 | 0.4074 |
| `simple` | 700 | 0.3461 |
| `simple@T=1` | 594 | — |
| `simple@T=4` | 209 | — |
| `random` | 0 | 0.0093 |

Zero is `random`, unchanged: these rungs join the ladder rather than re-basing it. The right-hand
column is what the scale *means* (§11.2.2) — a rating gap **is** an expected win rate, so the two
new rungs take 51.3% and 50.8% of games off the model they were built from. Adjacent LOS from the
same fit: `late-win-rate` over `pegging-aware` 0.985 and `pegging-aware` over `solved+pegging`
0.998, both 1.000 on the dedicated 16,000-pair series above.

**The rung they beat is no longer called the champion**, here or in `ladder/bots.py`. A name that
records standing has to be rewritten every time something wins; one that records construction —
the solved discard over the trained pegging table — does not. The rename reached the cached
artifacts too: `policy` is a label for the strategy that produced the data, the strategy did not
change, so the correct provenance is the new name. Rewriting that one field left every array
byte-identical, which is checked rather than asserted.

**Both steps are real and they are the same size.** Filling in a term stage 1 always accepted and
was never given is worth +0.0150; changing the objective near the target is worth about as much
again, measured against the stronger bot rather than the weaker one — which is the comparison that
makes it a claim about the *objective* rather than about pegging.

**Switching on too early destroys it, and that is the informative part.** The threshold was swept
rather than chosen:

| `switch` | 10 | 12 | 20 | 30 | 45 | always |
| --- | --- | --- | --- | --- | --- | --- |
| edge vs `pegging-aware` | +0.0100 | **+0.0148** | +0.0089 | +0.0064 | +0.0046 | **-0.0161** |

Applied everywhere the win-rate bot *loses*. Far from the target `W` is nearly affine in points, so
the objective can win nothing there, while the keep-conditioned estimate behind it is strictly
worse-informed than stage 1's exact enumeration. The gain is real exactly where theory says it can
be, and the cost is real everywhere else. An earlier version of this experiment, with the race
unconditioned on the keep, lost at every threshold (**-0.0278** at 30); the phase walk is what
turned it.

**What this does and does not establish.** It shows an endgame-aware objective beating the best
points model this project has, under a controlled swap. It does not show the *size* of the prize —
`late-win-rate` is a first-order model resting on marginals and a draw assumption, so +0.0148 is a
floor rather than an estimate, and §6.2's gate remains the thing that bounds it from above.

#### 8.1.4 The second axis: solving the opening, and crossing it with the first

§8.1.3 varies the **discard** and holds the pegging model fixed. §18.5 built the other half -- plies
1-4 replaced by a CFR solve of the four-ply window, the discard and the tabular tail untouched --
which makes the two a 2x2 rather than a longer chain. `solved-opening` is `solved+pegging` with that
swap; `solved-opening+late-win-rate-12` is `late-win-rate-12` with it.

Every cell below is **8,000 mirrored pairs against the same baseline**, `solved+pegging`, and every
one resolves. Mirrored pairs make a split carry no variance, which is why 8,000 is far past what
these edges need:

| rung | what changed | edge over `solved+pegging` | pairs needed | LOS |
| --- | --- | --- | --- | --- |
| `solved-opening` | pegging, plies 1-4 | +0.030 | 359 | 1.0000 |
| `late-win-rate-12` | discard, inside 12 | +0.031 | 457 | 1.0000 |
| `solved-opening+late-win-rate-12` | **both** | **+0.057** | 162 | 1.0000 |

**The two gains are additive.** The parts sum to 0.061 against 0.057 measured together: a difference
of 0.004 against a combined standard error of about 0.008, so additivity cannot be rejected and
sub-additivity of any practical size can be. The hybrid also beats each of its own parents directly
-- **+0.037** over `late-win-rate-12` and **+0.027** over `solved-opening`, both at LOS 1.0000 -- so
the claim does not rest on differencing two edges against a third party.

**Why this was worth measuring rather than assuming.** The two single changes came out level with
each other (+0.001 between them over 8,000 pairs, LOS 0.60), and level results have two
explanations: two independent improvements of similar size, or two routes to the same ceiling. Only
the crossed cell separates them. They are independent -- one changes what is thrown once the score
is close, the other what is laid in the first four plies -- and §14.1's case rests on that, because
that entry is the only design in the plan that has both at once.

**Note what is *not* controlled here, and which way it cuts.** The head was solved against
`served_keeps()`, the keep distribution the *served* discard produces, but the hybrid throws a
different distribution once the score is close. So its opening is solved against a continuation it
does not face, and +0.057 is a floor for this pairing rather than its ceiling. Closing that is the
same fixed point §18.5's loop already runs, and it is untested at the hybrid's discard.

**Both rungs are in `bots.roster()`,** which now tops out at ten, guarded by their own artifact list
so a run missing them still gets the whole discard experiment. The solved head is frozen to
`resources/models/head_opening.npz` -- 6.2 MB, far smaller than it looks because an average strategy
repeats heavily -- and it carries a digest of the tree it was solved on. That guard is not
defensive habit: an `average` is keyed on **node index**, so a renumbered tree does not fail to
answer, it answers every lookup with a different position's strategy.

### 8.2 Two boundaries, and they are not the same boundary

The design has **two** nested regions near the end of the game, and conflating them is easy
because both are informally "the endgame".

**The histogram boundary** — where the *representation* fails.

> A state is inside it when `K(S)` puts non-negligible mass on outcomes in which **both** players
> would reach 121 if the hand were played to completion. There, only the award order says who won,
> and §7.1.1's totals-only histogram cannot express it.

It is narrow, sitting very close to the target, and — the useful part — it is computable **without
solving anything**, because it is a property of the kernel's support and the state. Two ways to
get it, both worth having:

* **a sound outer bound needing no kernel at all** (§8.2.1). If either player provably cannot
  reach 121 this hand, at most one can cross and the state is certainly outside. Free and
  certain, and it is what breaks the circularity below;
* **the tight version, from `K`'s realized support.** Sum the mass on double-crossing outcomes
  against a threshold tied to what §11.2 can resolve.

#### 8.2.1 The sound bound, as built

The bound is `s + ceiling < 121`, so everything rests on how tight `ceiling` is. Reasoning gives a
useless one: per lay a player can take at most a quad, a count and a closing point, so four lays
cap them at 60 and a dealer at 120, which settles almost nothing. The implementation computes the
ceilings **exhaustively** instead, and the difference between the two is the difference between a
formality and a usable bound.

Three refinements, each of which moved the number:

**Per seat.** The pone leads (§3.2), so the dealer lays *second* — and laying second closes
patterns rather than opening them. Checking each player against their own seat's ceiling is
tighter than checking both against the larger.

**Per keep, and per flush.** A ceiling is a claim about a player holding *particular cards*, and
the spread is enormous: as pone, four kings peg at most 5 where `A A 2 2` reaches 20. Whether a
flush is possible is part of the key too, since four distinct ranks in mixed suits can never score
one — so the unit is `(rank multiset, suited)`, which is 1,820 unsuited plus `C(13,4) = 715`
suited = **2,535 keys**.

**Two-sided.** The boundary asks whether *both* players cross, so bounding only the holder answers
half of it. `opponent_ceiling` maximises over every keep still available given my cards: holding
all four fives denies them to the opponent.

**The maximum of the sum, not the sum of the maxima.** The keep that pegs best is not the keep that
shows best, and adding two independent maxima describes a holding nobody can be dealt. This error
appears at three levels and each was worth catching — a 29 hand beside a 29 crib needs eight fives
(60 → 53); the best pegging keep beside the best showing keep is nobody's hand (53 → 49 for the
pone, 82 → 77 for the dealer).

| term | pone | dealer |
| --- | --- | --- |
| pegging, exhaustive over every deal and line | 24 | **30** |
| show — the dealer's is show + crib + heels, jointly | 29 | 53 |
| **ceiling**, as `max` over keeps of `peg + show` | **49** | **77** |

The dealer's 30 comes from `4 4 7 7`: four sevens reach 28, nothing else fits, so the dealer takes
the quad *and* the go, and the reset lets it happen again with the fours. Every figure here is
checked against brute force through `pegging.py` and `scoring.py` themselves, which has caught
three separate bugs in the searches (`tests/rules/test_limits.py`).

**What it buys**: the bound settles **21,736 of 29,282 states, 74.2%**, leaving 7,546 unknown.
Conditioning on a keep settles more — 2,730 further states for a holding as poor as four kings.

#### 8.2.2 What the ceilings look like over real deals

A player is dealt six cards and *chooses* which two to throw, so the distribution worth knowing is
over **deals**, not over keeps. `boundary.deal_ceilings` samples `C(52,6)` and scores each deal
three ways per seat: the best ceiling reachable over the fifteen discards, and the range the
thrower can put the *opponent* in.

Over 4,000 sampled deals:

| | min | 1% | 5% | median | mean | 95% | 99% | max | sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pone — my best | 15 | 17 | 20 | 29 | 28.8 | 39 | 44 | 49 | 5.8 |
| pone — theirs, my worst throw | 72 | 72 | 73 | 76 | 77.1 | 80 | 80 | 80 | 2.4 |
| pone — theirs, my best throw | 64 | 64 | 66 | 66 | 66.7 | 68 | 68 | 76 | 1.1 |
| dealer — my best | 44 | 46 | 48 | 56 | 56.8 | 69 | 72 | 77 | 6.1 |
| dealer — theirs, either throw | 44 | 48 | 48 | 49 | 48.9 | 49 | 49 | 49 | 0.3 |

Four things worth reading off it.

**The seats are far apart.** A median deal caps the pone at 29 and the dealer at 56 — the crib,
heels and the second-lay pegging advantage compounding into roughly double.

**Own ceilings vary; opponent ceilings barely do.** The pone's own spread is 15–49 with sd 5.8,
while what they can hold the dealer to moves within a couple of points. Knowing *my* cards is
informative; inferring the opponent's ceiling from them is nearly not.

**Only the pone has a defensive lever.** The dealer's two rows are identical because their throw
lands in their own crib, so it cannot reach the pone at all. The pone's throw is two of the four
cards in the *dealer's* crib, and choosing well moves the dealer's ceiling from a mean of 77.1 to
66.7 — about **ten points**, and the single largest lever any discard has on the opponent. The
crib table alone spans 14 to 30 depending on the pair thrown.

**These opponent figures are upper bounds, and loose ones.** They add a `peg + show` maximum and a
crib maximum taken over different holdings — the same sum-of-maxima looseness §8.2.1 removes from
the ceilings, showing up here as a pone-side maximum of 80 above the dealer's true ceiling of 77.
The *gap* between the two throw rows is the meaningful quantity; the levels are not tight.

#### 8.2.3 The play on its own

Pegging deserves separating out, because it is the phase §9's models are actually about — the show
is a closed-form scoring function, while the play is the search. Same 4,000 deals, pegging term
only:

| | min | 1% | 5% | median | mean | 95% | 99% | max | sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pone — my best | 9 | 9 | 11 | 18 | 16.1 | 21 | 23 | 24 | 3.4 |
| pone — theirs | 29 | 30 | 30 | 30 | 30.0 | 30 | 30 | 30 | 0.1 |
| dealer — my best | 10 | 11 | 12 | 19 | 18.4 | 25 | 29 | 30 | 4.2 |
| dealer — theirs | 23 | 24 | 24 | 24 | 24.0 | 24 | 24 | 24 | 0.0 |

Underneath, over all 1,820 keeps without the discard choice: the pone runs 3–24 (median 12, sd
3.9) and the dealer 8–30 (median 14, sd 4.4).

**Choosing the discard is worth about six points of pegging ceiling.** The median keep pegs 12,
and the best of a deal's fifteen discards pegs 18. That gap is a lower bound on what a discard
policy has to reason about in the play alone, before the show is considered at all.

**Pegging is most of the pone's ceiling and a third of the dealer's.** A median pone deal caps at
29 overall and 18 in the play — roughly five points in eight. The dealer's median is 56 overall
and 19 in the play, about a third. The crib is what separates them, and it is why the two seats
want the play weighted so differently.

**The opponent's pegging ceiling is effectively a constant.** Both "theirs" rows have a standard
deviation at or below 0.1: whatever six cards I am dealt, the opponent can almost always still be
holding the best pegging keep available. Knowing my own cards says a great deal about my ceiling
and nearly nothing about theirs — so the two-sided bound of §8.2.1 tightens through the *show*
term, not the play.

**The win-rate solver boundary** — where the *objective* starts to matter.

> A state is inside it when playing for `W` chooses differently from playing for EV, by enough to
> be worth the cost of solving it.

This is much wider, and the reason is that `W` is nonlinear **everywhere**, not only near 121. At
100–100 neither player can win this hand, and a lower-mean, lower-variance line may still be
correct because it buys a better position for the next one. EV cannot express that at any score.
So the divergence does not switch on at some distance from the target — it fades in, and the
boundary is wherever it becomes large enough to pay for.

**They nest, and the band between them is where most of the work is:**

```
                 histogram boundary  ⊂  win-rate solver boundary  ⊂  the board
```

Inside the innermost region, hands must be expanded (§8.3) — expensive, and a small state count.
In the **middle band**, the objective is `W` and the policy is score-aware, but the histogram is
still sufficient: this is where the bulk of the win-rate model's work happens, and it is cheap in
representation terms. Outside both, the EV model plays and one unconditioned kernel serves
everything.

**They are measured at different times, and that constrains the schedule.** The histogram boundary
comes *before* any solve. The win-rate solver boundary **requires** the first sweep — there is no
way to know where the two objectives disagree until `W` under EV play exists — which makes it the
same computation as §6.2's gate rather than an input to it.

The mild circularity in the first is broken by the sound bound: `K` near the histogram boundary
depends on the policy, which depends on `W`, but the `max_hand` bound needs neither, so the first
pass has somewhere to start. §6.1's iteration tightens it afterwards.

### 8.3 Inside the histogram boundary

Where the histogram fails, the hand is expanded into its award sequence and searched: within-hand
states `H` (§4.1), imperfect information through §9.1's key, and termination checked after every
award rather than at the end of the hand.

**The economy that makes it affordable** is §5.3's, one level down. A within-hand search does not
need the whole lattice — it needs `W` at the hand-boundary states it can reach, and every one of
those has a strictly larger score sum, so the sweep has **already computed them**. The expansion
is therefore dynamic programming over a frozen tail with a depth of one hand, not a whole-game
search.

**What it costs**: the number of states inside the histogram boundary, times one within-hand
solve. v3's belief-tree responder ran ~1.2 s a hand with caching and pruning (§6.4), which is the
order of magnitude to budget against — and §8.2's boundary measurement is the only term in that
product the design controls.

### 8.4 What the sweep produces besides `W`

Three by-products, free once the sweep has run:

* **`σ(S)`, swing** (§4.4) — the spread of `W` across the successors `K(S)` reaches. The sweep
  already touches every one of them, so `σ` costs an accumulator and no extra traversal;
* **`W(0, 0, seat)`** — the win probability from the start of a game, which is §6.2's entire gate;
* **the win-rate solver boundary** (§8.2), which is a comparison against the same sweep run with
  `W`-optimal play.

**`μ` is not among them, and the reason is structural.** Visited mass is a *forward* quantity —
the probability play reaches a state — while `W` is *backward*. They traverse the same lattice in
opposite directions, and `μ` additionally depends on the policy being evaluated rather than on the
kernel alone. §10's mass measurement is a separate forward pass, and treating it as a by-product
of the sweep is a mistake the schedule should not make. What it *is* a by-product of is §8.5's
measured `W`, which walks games forward and has already counted where they went.

### 8.5 `W` measured, as the oracle for `W` solved

The sweep computes `W` from `K` under the atomic-hand assumption. §8.2 measures *where* that
assumption holds but cannot say whether the sweep implements it correctly, and §7.4 records the
project's repeated experience that self-consistency tests do not find this class of bug: the deal
sampler's conditional error and `opening_belief`'s masking error both survived every check they had,
because whatever they were checked against shared the mistake.

So `W` is also **measured**, by playing whole games through `rules/hand.py` — which stops the
instant someone reaches 121 (§3.4) — and asking how often the hero went on to win from each state.
This assumes nothing about hands being atomic, shares no code with the sweep, and stands to §8 as
`mini_pegging` stands to `δ_peg` (§7.4). Where the two disagree beyond sampling error, the sweep is
wrong.

**Ordering is paid for only where it can change the answer.** A hand's totals settle the outcome
outright unless *both* players pass 121: if neither does there is no terminal, and if only one does
that player wins whatever order the awards came in. So §7.1.3's compiled generator plays every
hand, and the rules engine is consulted only for the ambiguous remainder — **measured at 2.72% of
hands**. The run went at **16,158 games/s against ~240 for the engine alone, 67× for an exact
result**.

**The fallback replays decisions, never a seed.** The two paths draw from different generators and
consume randomness at different points, so a seed reproduces nothing across them. What carries over
is the record of what was *chosen* — the thirteen cards, the two throws, the order the cards were
laid, all of which the compiled generator already computed. This is §7.3.4's rule doing real work
rather than describing an artifact format. The alternative, re-drawing a fresh hand whenever the
first one turned out ambiguous, is the subtler error: it conditions on ambiguity and then
substitutes an unconditioned hand, which is §10.1's rejection-sampling mistake in a new place.

**Every boundary is recorded from both chairs.** A game settles both — the position `(h, v, seat)`
read from the other side is `(v, h, other(seat))`, and exactly one of the two players went on to
win it. Recording only the hero's view discards half of what each game established, and, because
the deal alternates, leaves the mirror of a well-sampled state almost never visited: measured at
20,000 games, *zero* states had both a state and its §4.4 mirror seen 50 times. The cost is that
the zero-sum identity becomes structural — true by construction, and therefore no longer able to
catch a seat/role confusion. The check that still can is the dealer's edge, which a seat swap would
invert, and it is **+0.136 mean over the 472 score pairs where both seats were seen 400 times,
positive at every one**. Who deals game one is alternated for the same reason: it is a cut, not a
property of the position, and `W` should not remember it.

#### 8.5.1 What it covered

40,000,000 games, 2,510 s, 718,840,398 recorded boundaries.

| | |
|---|---|
| `W(0, 0, dealer)` | **0.5591 ± 0.0001** (0.5590 at a tenth the games) |
| states seen at all | 22,390 / 29,282 (76.5%) |
| states holding 99% of `μ` | ~13,400 (46%) |
| both players ≥ 100 | **882 / 882 seen** |
| mean \|hero − villain\| at a boundary | 9.5 (max 78) |
| hands needing the rules engine | 2.72% |

**The coverage inverts the sweep's weakness, and that is the point.** `μ` concentrates on a
diagonal band, so far-off states stay unmeasured however long the run — but the near-target corner,
where §7.1.2's histogram abstraction fails and the sweep is *least* trustworthy, is covered
completely and densely. The oracle is strongest exactly where the thing it audits is weakest. A
sampler that had to be trusted uniformly across the lattice would be worth much less.

**What it cannot do is replace the sweep.** 23.5% of live states are never visited at all, and
`μ`-weighted coverage says nothing about the states a *better* policy would reach — the same
objection §10 raises against evaluating any model on its own visited mass. Measured `W` is an
audit, not a solution.

**`μ` does come free here**, which §8.4 says it cannot from the sweep. That remains true and for
the reason given: `μ` is forward and policy-dependent while `W` is backward. The point is that the
forward pass §10 needs and the oracle §8 needs are the *same run*, so the schedule should not budget
them separately.

#### 8.5.2 The smoothed surface, for training rather than auditing

The measurement is the right thing to *audit* the sweep against and the wrong thing to **train**
against: a quarter of the lattice is never visited, and much of the rest carries a handful of games.
A consumer needing `W(S)` at an arbitrary state — a discard priced against the score, §8.3's
within-hand search reading its frozen tail — needs a number everywhere, and one that respects what
the measurement satisfies only up to noise.

`lattice/surface.py` produces it in three steps: **fit** a logit model, **shrink** the measurement
toward it by visits, `(n·p̂ + α·q) / (n + α)`, and **project** onto the monotone cone. The result is
exact where data is thick, the model where there is none, and graded between.

**The obvious model form cannot work, and not for want of tuning.** Taking `logit W` linear in
`(higher, diff, seat)` fails on a constraint rather than a fit: recording both chairs makes the data
exactly antisymmetric, so every term *symmetric* under the mirror is forced to zero. The intercept
and the main effect of `higher` come back at 1e-17, leaving `0.112·diff + 0.325·seat` — a model with
no idea how much game is left, pricing a ten-point lead at 20-10 exactly as at 115-105, and wrong by
up to 0.41. `higher` has to enter through an interaction.

**Nor is any smooth model enough near the target.** Measured along the diagonal, `W(s, s, dealer)`
runs 0.80 at 104-104, falls to **0.23 at 115-115**, and climbs back to 0.63 at 119-119 — against a
standard error of 0.009. That is parity: how many hands remain, who deals the last one, and the
pone's priority in the award order (§3.4). At 115-115 both players need six, and the pone leads the
play and shows first. No smooth function of the score bends that way, and this is not a corner that
can be waved off: of the 13,062 states thin enough for the prior to dominate, **5,054 are in the
endgame**. So the model is smooth early and free late — a race term plus its own coefficient for
every `rem ≤ 40`. In a thinned run that halves corner error, 0.0589 to 0.0287.

**One claim this displaced.** §8.5 offers the dealer's edge as the check a seat swap could not
survive. That holds early and is false in general: at 115-115 the pone wins 77%, and 166
well-sampled states show a pone advantage beyond three sigma. The test asserts it before 90 only.

**Monotonicity was checked, not assumed.** `W` rises in the hero's score and falls in the villain's
along each axis *separately*, even where the diagonal oscillates — zero violations beyond three sigma
over 3,212 well-sampled adjacent pairs at `higher ≥ 100`. Parity lives on the diagonal, where both
scores move at once. Shrinkage alone does not preserve monotonicity, because the weights vary state
to state, so a weighted PAVA projection follows; a final symmetrization restores §4.4 exactly, which
the projection disturbs because it sweeps axes in a fixed order.

**`α` is measured, and is not a constant of the problem.** An honest half-split of the 40M run puts
the held-out optimum anywhere from 80 to 640 — a flat 0.00303 to 0.00306 — with the endgame
preferring the low end and thin states the high one; **320** is the balance. It rises with the size
of the run (160 at 400k games, 320 at 4M), which is worth stating because the opposite is the
natural assumption: the *irreducible* misfit is sample-size-free, but a model fitted on more data
carries less estimation error of its own and so earns more trust. Re-measure it when the run grows.

**What the surface is not.** It is not an input to the sweep, and §8.5's oracle role must never be
routed through it. The sweep computes `W` everywhere on its own; auditing it against a smoothed
surface would compare it to something sharing its own smoothness assumptions, and a genuine
disagreement in the endgame corner is the first thing that would be smoothed away. **Audit against
`Empirical`, train against `Surface`.**

### 8.6 Cost, and what is time-boxed

**The sweep is free** and should not be optimized: 29,282 states against a kernel support on the
order of a couple of thousand outcomes is roughly 5 × 10⁷ multiply-adds (§6.4).

Everything expensive is elsewhere — estimating `K` (§7.1.3) and the expansion inside the histogram
boundary (§8.3) — and neither is knowable before §8.2 has been measured once. So this section
carries a **time-box rather than an estimate**: run the sound bound first, get a state count, and
only then decide what the exact solve is worth attempting.

## 9. Pegging models

Pegging is the computational bottleneck, so this is where the model choices live. Each is an
approximation to §8's brute-force solver, and each carries a rough order of size and complexity
so the options can be compared before any is built.

### 9.1 The key is the model

**Choose the key before choosing the model.** v3's measured tree and table sizes depended far
more on how the information-set key was defined than on which learner consumed it — the same
search over the same game is a 35,490-node problem or a 7.4M-node problem depending on what the
key keeps. So this subsection comes first, and every size estimate below §9.2 is quoted against a
named key rather than in the abstract.

**What v3's key was.** `(seat, count, own_ranks, pile_tail[4], opp_cards_left, opp_said_go,
flush_bucket)`, packed as 4-bit rank nibbles with `0xF` for absent. What it drops is the play
history, which v3 §9.4.4 names as the largest remaining approximation in the whole design: the
policy cannot infer what the opponent is holding from what they have already played.

**What v3 measured about it.** Two numbers that have to be read together:

* the tables never saturated their own key space at any affordable budget — 404,888 keys at
  milestone 9, 5,764,561 at 2^30 episodes, and back down to 2.2–2.8M once training sharpened;
* 44% of real decisions land on a key the learner never visited.

**So v3's key is simultaneously too fine for the data and too coarse for the strategy.** That is
the central tension in pegging model design and it is not resolvable by picking a different
tabular key — a coarser key loses more strategy, a finer one worsens coverage. It is the
strongest argument in this document for §9.2's function-approximation direction, and it should
be stated here rather than left implicit.

**The axes a candidate key can vary.** Each needs a size estimate and a statement of what
strategy it buys or loses:

* *own cards remaining* — as a rank multiset; not optional;
* *running count* — exactly (0–31), or bucketed. Buckets are cheap but the actionable structure
  is irregular: 15, 21, 26 and 31 matter in ways their neighbours do not;
* *pile tail* — how many cards, and **as a sequence or a multiset**. Pairs need the immediate
  tail; runs need the last k order-insensitively; the choice of k and of ordering is the single
  largest size lever in the key;
* *rank vs. count value* — 10/J/Q/K are identical for the sum and distinct for pairs and runs, so
  collapsing them shrinks the space and destroys scoring. If the count contribution is keyed
  separately from the pair/run contribution, part of that collapse may be recoverable;
* *opponent cards left*, *opponent said go* — cheap, and both carry real information;
* *opponent's shown ranks* — a bounded subset of the dropped history that enables inference at a
  fraction of full history's cost. The obvious first widening to try;
* *full play history* — v3 §9.4.4's ideal, and the size explosion this section exists to quantify;
* *flush bucket* — v3 carries it; check whether it still earns its place.

**How fast it grows, from v3's enumeration.** Both seats, exhaustive over the reachable openings,
under v3's key:

| window | information sets |
| --- | --- |
| plies 1–2 | 35,490 |
| plies 1–4 | 1,307,946 |
| plies 1–6 | 7,430,250 |
| plies 1–8 | 7,473,548 |

The flattening between 6 and 8 plies is the useful part: by the seventh card most hands are
forced or nearly so, so the last two plies cost almost nothing and a six-ply window is very
nearly the whole problem. Any candidate key should be re-measured on this table, because the
shape of that curve is a property of the key and not of the game.

**And v4 multiplies all of it.** Score conditioning adds up to 29,282 states on top of whatever
the key already costs, so key design matters *more* in v4 than it did in v3, not less. The
factored alternatives — conditioning the value function on score features rather than crossing
score into the key — belong in this subsection as candidates, not as an afterthought in §15.

### 9.2 The model span

**Start from v3's model.** The tabular learner over §9.1's key, trained by the compiled self-play
kernel, is the known-good baseline: it is the design being rebuilt in §6.1 anyway, its performance
is measured rather than guessed (`δ_peg ≈ 0.28` after ten outer iterations), and it is what every
option below has to beat. It is also what generates the §7.1 kernel, so it gets built whether or
not it is the final answer anywhere. Everything else here is a departure from it, with the burden
of proof on the departure.

**And note what these models now have to produce.** §7.1.1 makes the interface a *distribution*
over hand outcomes rather than a value, so a pegging model owes a histogram rather than an action
value. That is a different learning problem from v3's — **variance is the estimand, not noise to
be averaged away** — and every size below is against that harder target.

#### 9.2.1 The span is a division of labour, not a competition

The five families read as alternatives and mostly are not. §8.2's three regions have different
requirements, and each family answers one of them:

| region | what is required there | family |
| --- | --- | --- |
| inside the **histogram boundary** | ordered awards, exact within one hand | complete tree |
| the **middle band** | board-conditioned, totals-only, and cheap per state | fitted surface, or the aggression parameter |
| outside the **win-rate solver boundary** | one unconditioned histogram, high coverage | tabular, or function approximation |

Read that way, "which model wins" is the wrong question almost everywhere. The real questions are
narrower: tabular versus function approximation outside; surface versus aggression parameter in
the middle band; and whether the complete tree is affordable over whatever state count §8.2
returns.

#### 9.2.2 The families

**Complete tree / exact enumeration over a window.** Enumerate every information set within the
first `k` plies, solve exactly, freeze the tail. v3 measured this: a six-ply window is ~7.4M sets
by projection, and a 100-cycle solve over the top 150 holdings ran ~25 min for 30% in-sample and
6.1% against full mass (§2.4). **In v4 this is not a competitor at all** — inside the histogram
boundary the "window" is the whole hand, so exact enumeration is precisely what §8.3 requires.
Its cost there is set by §8.2's state count and nothing else.

**Tabular over an information-set key.** v3's approach, and the one whose cost changes most under
§7.1.1. A scalar table was 2.8M visited keys at 40 bytes a slot; a *histogram* per key multiplies
the slot by its sparse support, which is a two-orders-of-magnitude change in storage for the same
key. And it fixes nothing that was already broken: the 44% coverage miss (§2.3) is a property of
the key and the sampling scheme (§10.3), not of what each slot holds.

**Function approximation.** The direction v3's 94.7%-variance result points, and it fits v4
*better* than it fitted v3. Predicting a distribution over outcomes rather than a mean is
**distributional reinforcement learning**, a well-developed setting whose usual compromise —
choosing a discretization for a continuous return — does not apply here: cribbage scores are
small integers, so the categorical parameterization is exact on its support (§7.1.1). Coverage
stops being a separate problem because the model generalizes by construction. The risk moves to
**tail calibration**, which §7.1.3 identifies as both the slowest-converging part of the
histogram and the part that decides games.

**A fitted surface over the lattice.** Share work across neighbouring `S` instead of solving each
one. This is a **middle-band technique specifically**, and §4.4 says why it cannot be pushed
inward: `W` is smooth mid-board and a staircase near the target, so a surface that interpolates
will be wrong exactly where the win-rate model exists to be right. Its size scales with the
coarseness of the grid, not with the number of states.

**A low-dimensional aggression parameter.** EV-optimal at `a = 0`, *fitted* to §8's exact answer
rather than hand-designed. v3's caution applies directly: the *scalar* serving sharpness turned
out to be the binding abstraction, and widening it to a per-(`seat`, card) grid still only moved
`δ_peg` 0.3359 → 0.3110. Expect it to under-fit. Build it anyway, because **its fit residual is a
measurement**: it says what the 1-D restriction costs, which is §5.1's H3 tested directly.

#### 9.2.3 Two rules for comparing them

**Every claim names its metric.** From v3 §11.1.6: a change that moved exploitability by 0.044
moved ladder margin by nothing measurable. Model comparisons are made in `ε_peg` against §8's
exact solve on the region the model serves, and confirmed — not established — on §11.2's ladder.
Where the two disagree, both numbers get reported and §4.5's table says which claim rests on
which.

**Every model is compared on its own region.** A model that serves the middle band is not scored
against states inside the histogram boundary it was never meant to handle, and a model quoted on
the region it was fitted to is an in-sample number (§10.3's 30%-vs-6.1% is the cautionary case).

### 9.3 What the tabular model produced

Built at M5: §9.1's key unchanged from v3, the compiled kernel, self-play Monte Carlo, and the
belief-tree measurement.

| | |
| --- | --- |
| episodes | 2^30 = 1,073,741,824, in 1,591 s |
| throughput | **675k episodes/s**, one core (v3: 478k/core, 2.67M on ten) |
| information sets visited | **4,700,694** (v3: 5,764,561) |
| pegging points per hand | pone 2.039, dealer 3.276 |
| trained artifact | 671 MB raw, **50 MB** in serving form |

**Serving form matters more than it sounds.** The trainer's table was 28% full, so three quarters
of it was empty slots, and `counts` exist to *form* the mean rather than to be read at serving
time. Dropping both leaves nothing a bot needs and makes a served model a versionable artifact
(§7.3.1) rather than a file too large to keep.

**Two decisions inside the kernel that account for most of the difference from v3's key count.**
A **forced play is not a decision** — one legal card teaches nothing, and not keying those cut the
table from 8.5M to 3.3M at a fixed budget while leaving the pegging means unchanged. And
`said_go` is **history rather than inspection**: whether the opponent has already declined this
series, not whether they *could* play if asked. Deriving it the second way reads hidden cards, and
would have trained a policy on information no real player has — the clairvoyance §9.1 forbids for
the flush bucket, in a second place. It fires on 0.83% of decisions as history against 13.9% as
inspection, so the two are not close.

#### 9.3.1 Serving temperature, measured on the ladder

v3 found the serving temperature to be the binding abstraction rather than the data: retuning that
one scalar moved `δ_peg` 0.648 → 0.252, more than a billion further episodes bought. The ladder
agrees, and puts numbers on it (§11.3.2's scheduler, 2,200 pairs, greedy as the focus):

| serve | against greedy |
| --- | --- |
| greedy (`T → 0`) | — |
| `T = 0.1` (τ=10) | −8 ± 22, LOS 0.64 |
| `T = 1/7` (τ=7) | −32 ± 22, LOS 0.93 |
| `T = 0.25` (τ=4) | −92 ± 24, LOS 1.00 |
| `T = 0.5` (τ=2) | −160 ± 26 |
| `T = 1` (τ=1, trained-as-served) | **−213 ± 31** |

Two readings. **Serving at the training temperature costs 213 Elo**, which is the ladder's version
of v3's result and confirms the two temperatures are different knobs. And **the cold end is one
indistinguishable cluster**: greedy, τ=10 and τ=7 cannot be separated at this budget, so the fixed
rung is served greedily for being the *simplest* member of that cluster rather than the measured
best. An earlier, worse-instrumented run appeared to show greedy beating τ=7 outright and was
reported as a disagreement with v3; it was an artifact of a chained comparison topology, and there
is no disagreement.

#### 9.3.2 `δ_peg`, and what it is not yet comparable to

**Pending re-measurement.** Every figure reported before §7.4's oracle existed used a belief that
was not a belief (see §7.4): `opening_belief` masked infeasible opponent holdings out of stage 1's
marginal instead of reweighting for what the responder's own cards remove from the deck. Corrected,
on an eight-holding population, `δ_peg` at τ=7 falls from 0.5885 to **0.5242** — an 11% reduction,
almost all of it on the dealer seat. The full 150-holding measurement is being re-run.

Worth noting for its own sake: the *levels* moved far more than the *gap*. The pone's best-response
value shifted by 0.25 while its gap moved 0.014, because the bad belief biased the best-response
and the policy walks in the same direction. That is exactly why comparing the tree against
simulation could never have caught it.

**And the number will not be comparable with v3's 0.2524 until M9.** §9.2.3's rule is that a model
is scored on the region it serves, and this stage 1 was solved with `peg_ev = 0` — its keeps are
EV-optimal *ignoring pegging*, where v3's converged stage 1 priced pegging in. The populations are
different regions. §18.2 already anticipates this by placing the 0.28 target at M9 rather than M5.
Training noise is not a candidate explanation: v3 measured two independently seeded 2^30 tables at
0.0032 apart on the same population, two orders of magnitude below the gap.

**What stands in for an exact match, and why it is better evidence.** Chasing v3's figure was
abandoned deliberately. Reproducing a number to two decimal places against a model trained on a
different deal distribution, measured over a different population, by a differently-implemented
best responder, would be weak evidence of anything: agreement could as easily come from two errors
cancelling as from both being right. §7.4's oracle is the stronger claim in its place — the
production belief tree, on games small enough to solve outright, reproduces the **exact** answer to
machine precision at both seats under two policies, and the brute-force enumeration behind that
oracle checks it against every deterministic strategy the responder has.

That is a statement about correctness rather than about resemblance, and it is what found the
belief bug that a v3 comparison never would have. The remaining distance to v3 is then a question
about the *model* and its population, which M9 answers, rather than about the measurement.

## 10. Sampling for training and evaluation

Which states the solver *sees* is a decision of the same rank as which model it uses, and it does
not belong to any one model family — every option in §9 faces it identically. It also spans two
jobs that must not share an answer, which is the reason it is its own section rather than a
paragraph inside §6.1's staging.

### 10.1 Three distributions, named separately

| distribution | over | set by | new in v4? |
| --- | --- | --- | --- |
| **training**, `τ(S)` | lattice states, deciding which get solver budget | §10.3's rule | **yes** |
| **the deal distribution** | hands dealt within a state | a real deck, with stage 1 throwing (§10.1.1) | no — carried in design from v3 |
| **evaluation**, `μ(S)` | the states a reported number is averaged over | where real games actually go (§8.4) | **yes** |

Three separate objects, and the first and third **must not share an answer** — §10.3 is why. The
middle one is v3's and changes only in that it now varies with `S` inside the win-rate solver
boundary.

One consequence of `μ` being a *policy*-dependent forward quantity (§8.4): there is no single
`μ`. Training uses the mass induced by the policy currently being trained, since that is where
play actually goes; evaluation uses the mass induced by the policy being *scored*. When those
differ — and between outer iterations they will — the difference is a real source of drift and
not a bookkeeping detail.

#### 10.1.1 Deals come off a deck, not out of the keep marginals

Built at M5, and corrected there after being wrong first. The obvious implementation draws each
seat's keep from stage 1's marginal and rejects pairs that cannot coexist in a deck. That enforces
*feasibility* and not the *conditional*, and the difference is not small: cards come from one deck,
so the two holdings are negatively dependent in a graded way.

Measured against real deals, with an extreme discard policy to make the effect visible:

| | a pone holding **no** kings | a pone holding **two or more** |
| --- | --- | --- |
| dealer's kings, in truth | 0.524 | 0.256 |
| dealer's kings, independent draw + rejection | 0.468 | 0.444 |

The true correlation of per-rank counts across the two seats is −0.13; the rejection sampler
reproduced −0.008. It captured essentially **none** of the dependence, because the cases rejection
removes are rare while the depletion it ignores is everywhere.

**The fix is to deal properly**: twelve cards off one deck, each six-card hand thrown by stage 1's
policy. Exact by construction, no correction needed, and it makes the flush bit exact too — read
off the cards actually held rather than sampled from a per-keep rate. It costs 448 ns an episode,
31% of the total, taking throughput from 938k to 682k episodes a second. Correctness was worth 1.4x.

`tests/pegging/test_sampling.py` guards it against ground truth built by dealing independently in
numpy, and every goodness-of-fit check is paired with a **power check against the old sampler**,
which the same test rejects at p < 1e-6.

### 10.2 The volatility hypothesis, and the two quantities it conflates

The working hypothesis is that some score positions matter far more than others, and that the
endgame is where they are. Probably right, but "volatile" is two different quantities pulling in
opposite directions, and the sampling weight depends on which one is meant:

* **swing**, `σ(S)` as §4.4 defines it — the spread of `W` across the successors `K(S)` can
  actually reach, i.e. how much the hand's outcome can move the game from here. Large near 121,
  where a couple of points decide it. Note that §4.4 defines this as a **discrete spread and not
  a derivative**, precisely because `W` is a staircase near the target and `|∂W/∂s_h|` averages
  across the cliffs;
* **outcome variance** — how uncertain the result is given the state. Often *low* near 121,
  because many endgame states are nearly decided: a player at 120 against 60 wins essentially
  always, and `W` sits at 0 or 1 with nothing to learn.

So "the endgame is volatile" resolves to something narrower: **the contested endgame is
high-swing**, meaning states near the target *and* near the diagonal. States near the target but
lopsided are the opposite — cheap to get right and worth almost no budget. A weight built from
variance alone will spend on the wrong half of the endgame.

The measurement that settles it is a map of `σ` and of outcome variance over the lattice. `σ`
comes free with §8's sweep (§8.4); the variance map does not, and needs its own pass. Do both
before choosing any weighting.

### 10.3 Train on where mistakes are expensive; evaluate on what actually happens

The proposed rule, and the one place this document is confident:

* **training weight ∝ `μ(S) · σ(S)`** — visited mass times swing, so budget goes where errors are
  both reachable and costly;
* **evaluation weight ∝ `μ(S)` alone** — a number reweighted toward where the solver
  trained is an in-sample number wearing an out-of-sample name.

v3 paid for this directly. A six-ply solve over the 150 most common holdings improved `δ_peg` by
**30% in-sample** and **6.1%** against the full prior mass — and those 150 holdings were 43% of
the mass, so the in-sample population was not even narrow. The gap was the sampling
distribution, not the solver.

The second v3 datum belongs here too: 44% of real decisions land on a key the learner never
visited. Coverage is a property of the sampling scheme as much as of the key (§9.1), and the two
have to be designed together.

#### 10.3.1 The agent's hand needs regularizing before stage 2 feeds stage 1

A third distribution hides inside the second, and v3 found it the hard way. **Stage 1 looks up the
pegging value of all fifteen discards of every node** — including keeps its own policy would never
choose — because the value of a bad keep is exactly what the discard solver needs in order to argue
*against* keeping it. But a keep the policy avoids gets almost no mass under `keep_dist`, so its
cell is estimated from nothing. v3 measured the consequence: **150 dealer and 68 pone cells had
zero samples after 300k episodes**, and every one of them fell back to the population mean, which
is precisely backwards for the argument stage 1 is trying to make.

v3's fix, and v4 should carry it: draw the **agent's** hand from a mixture of the prior and a
uniform — v3 used half and half — while the **opponent stays on the true prior**. Only the visit
frequency changes; each cell is still the value of holding that keep against a realistic opponent,
so the quantity being estimated is unchanged.

Two things to be precise about, because both are easy to get wrong:

* it applies to the pass that **builds the pegging value table stage 1 consumes**, not to training
  the pegging policy itself. v3 regularized in its evaluator and trained on the strict prior;
* it is the **opposite** of §10.3's rule for reported numbers. This deliberately over-samples where
  play does not go, so anything measured on this population is in-sample by construction and must
  not be quoted as exploitability.

**This is a prerequisite for the outer loop (M9), not for M5.** Until stage 2 feeds stage 1 there
is nothing reading those cells, and v4 currently has no regularization anywhere.

**Why `σ` and not the narrower quantity §4.4 raises.** §4.4 notes that what a training weight
*really* wants is the spread over the outcomes the **decision controls** — the achievable regret
range — rather than the spread over everything the hand can do. That is the better quantity and it
is unusable as stated: defining it needs a solved policy, and the weight is what decides where to
spend the budget that produces one.

The resolution is that `σ` **dominates** it. A decision cannot move `W` further than the full
range of outcomes the hand can reach, so `σ(S) ≥ decision spread` at every state. Weighting by `σ`
therefore over-allocates — to states that are wild but where the choice is forced or irrelevant —
and never under-allocates. That is the safe direction for a training weight, and it is available
free from the sweep (§8.4).

So: **use `σ`, and then check it.** Once any region has been solved, the decision spread is
computable there, and the two can be correlated against each other. Strong correlation retires the
question; weak correlation means `σ` is wasting budget on uncontrollable variance and the weight
should be revised. That is a measurement the design can afford, not an assumption it has to make.

### 10.4 Mechanics

**Enumerate the states; sample the deals.** 29,282 lattice states is small enough that there is no
reason to *sample* `S` at all — enumerate it and attach a weight. The sampling question is
entirely about the deals within a state, which is v3's problem unchanged. This removes a whole
class of estimator variance for free, and it is only available because §5.2's state space is tiny.

**Stratify by §8.2's regions rather than weighting smoothly.** Partition the lattice into the
three regions, allocate a budget to each, then distribute within a stratum by `μ · σ`. Two
reasons: the regions already have different *models* (§9.2.1) and different per-state costs, so a
single smooth weight would hide the decision that actually matters; and an explicit per-stratum
budget is a number someone can argue with, where an emergent one is not.

**Importance weights, and the number that says when they have failed.** Training on `τ` and
reporting on `μ` needs weights `w(S) = μ(S)/τ(S)`, and their variance is the cost of the
divergence. Report **effective sample size**, `ESS = (Σw)² / Σw²`, alongside any reweighted
figure. A collapsed ESS means the two distributions have drifted far enough apart that the
reweighted number is carried by a handful of states, which is the quantitative version of §10.3's
in-sample warning. Clip weights if necessary, and say so — a clipped weight is a bias traded for
variance, not a free fix.

**A coverage floor, because concentration and coverage pull against each other.** §10.3's weight
concentrates budget where errors are costly; §2.3 says v3's binding problem was that 44% of
decisions landed on keys never visited at all. Concentrating harder makes that worse. So every
reachable stratum takes a **minimum** allocation regardless of weight — or the model in that
region must be one that generalizes rather than memorizes (§9.2.2), which is the same trade made
in a different currency. **The choice is made per region, and it follows §9.2.1's family table.**
Outside the win-rate solver boundary the reachable space is far too large for a minimum
allocation to close a 44% miss rate, so that region needs a model that *generalizes* — which is
the coverage argument for function approximation, restated as a sampling constraint. Inside it,
the state count is small enough to enumerate (§10.4), so a minimum allocation per stratum is both
affordable and sufficient.

**Common random numbers under a moving distribution.** v3's noise floor assumed a *fixed* deal
distribution, which made successive drift figures comparable. v4 breaks that assumption twice
over: the deal distribution moves with the keep distribution as it always did, and now the
*state* distribution moves too, because `μ` follows the policy (§10.1). A drift measured across
those changes conflates three things — the policy moved, the deals moved, the states moved.

The fix has the same shape as v3's. **Fix the state sample across outer iterations**, not only the
deal seeds: common random *states* as well as common random numbers, so that consecutive
iterations are compared on identical ground. Recalibrate the noise floor whenever the distribution
is changed deliberately, and treat any iteration where it changed as non-comparable to its
predecessor rather than quietly plotting them on one axis.

## 11. The ladder design

This section owns **both** relative strength and correctness. v3 conflated them, and the
sub-headings below are what keeps them apart.

### 11.1 The bot interface

What every bot implements, and the lesson v3 paid for: **how a policy is served is part of the
policy**. v3's ladder took the argmax, which no temperature can move, so a swept serving grid was
inert on every row while the exploitability metric was scoring the mixed policy. A rung and its
metric have to be constructed from one object.

**Every bot plays a mixed strategy.** Sampling from a distribution is the interface, and a
deterministic bot is the degenerate case where that distribution is a point mass — not a separate
kind of thing with its own code path. Three consequences, all of them the point:

* v3's argmax/serving bug becomes **structurally impossible**: there is no argmax path that yields
  a move to forget to update. `Policy` does expose per-action values, because §13.3 needs them —
  but the values accessor returns numbers and the play path returns a card, so nothing can reach a
  move except through the serving rule. Exposing values adds a way to *explain* a decision, not a
  second way to make one;
* serving sharpness, and any solved strategy, actually reaches the table;
* §5.7's requirement — that the contested endgame must mix to be unexploitable — is expressible
  at all.

Every bot is therefore also seeded and reproducible: a stochastic bot that cannot replay a game
is not debuggable.

### 11.2 Scoring relative strength

#### 11.2.1 The unit of observation is a paired game

**A single game is mostly a coin flip about who dealt first.** v3 measured the size of it: one
matchup came out **55.1% with the first deal and 44.4% without**, a swing of more than ten
percentage points around an overall 49.8%. A rating model fed raw games spends most of its
evidence on that.

So the ladder plays **pairs**, and the pair — never the individual game — is the observation:

* **held fixed within a pair**: one pre-generated deck sequence, consumed hand by hand, so the
  *k*-th hand of both games is dealt from identical cards. The two games diverge in length once
  the scores diverge, which is expected; the shared prefix is where the variance reduction comes
  from and it covers most of both games;
* **swapped**: which bot deals the first hand. Nothing else;
* **drawn independently**: each bot's own stochastic stream (§11.1). Sharing a stream across the
  pair is not well defined — different play sequences consume different amounts of randomness, so
  "the same stream" stops meaning anything at the first divergence, and a scheme that assumes
  otherwise silently reuses draws, which is a bug v3 shipped once already. The cards and the deal
  assignment are the large terms; the bots' own randomness is not worth the fragility. Seed it,
  record it, and let it differ.

Both large noise sources are therefore *differenced away* rather than averaged down.

#### 11.2.2 A split is not a draw, so the model has no draw parameter

A pair is won 2–0, split 1–1, or lost 0–2 — and **a split is one game won each**, not a third kind
of result. It scores half, and the expected score over pairs is *identically* the win rate over
games:

    (W + S/2) / N   ==   (2W + S) / 2N

So the model is plain Bradley-Terry on the score, and a rating difference means exactly one thing:

    E[score]  =  1 / (1 + 10 ** (-gap / 400))

**400 Elo is a 0.90 expected win rate, read directly** — not "0.90 given the game was decisive".
That is the quantity the project is trying to measure, so it is the quantity the scale carries.

This reverses an earlier decision, which modelled the split as a draw and fitted a Rao-Kupper
`theta` for it. §11.2.4.1 records what that cost and how it was found.

**Do not feed the two games of a pair as separate observations.** They are negatively correlated by
construction, so treating them as independent throws away the pairing and recovers the unpaired
variance. The pair stays the unit even though the score is per game: a series contributes one
observation, weighted by the **empirical** variance of its own pair scores.

**That weighting is not a detail.** Two strong bots split most of their pairs, and a split carries
no information about which is better. Assuming binomial variance would read 16,000 pairs as 16,000
coin flips of variance 0.25 when 13,498 of them scored exactly 0.5 — on a real series that is the
difference between LOS 0.97 and LOS 1.000. Using the observed variance instead also absorbs the
pairing's negative correlation without modelling it, which is what lets the score be per game while
the unit stays the pair.

#### 11.2.3 The output: ratings plus a LOS matrix

Bots play each other pairwise; the pair results feed the model; the output is a rating per bot and
a **likelihood-of-superiority** matrix — for each ordered pair, the probability that one is
genuinely stronger. Better than v3's per-pairing margins for three reasons:

* it answers the question being asked. "Is this change an improvement" is a probability, not a
  point estimate with an error bar the reader has to convert;
* it pools evidence across the whole ladder instead of treating each pairing as independent, so a
  new bot inherits information from every game its opponents have already played;
* it puts every model on one scale, so "how much did this iteration buy" survives the baseline
  being replaced.

Points per hand survives as a **diagnostic**, not a headline (§4.5). §11.3 owns how many pairs a
given LOS threshold needs, and the pairing is what makes that number affordable — v3 needed ~100k
*unpaired* games to resolve a margin at all.

**Zero stays `random`, and the new rungs simply rate above the old ones.** A model that beats the
the field is not re-based against it; a new rung joins the same scale and its rating says how far above
uniform play it sits, exactly as every earlier rung's does. Re-pinning zero to whichever rung is
currently strongest would make each iteration's numbers incomparable with the last, which is the
one thing the anchor exists to prevent.

**A fixed rung must still be frozen.** `pegging-aware` is priced from a versioned
`anchor_peg_ev.npz` rather than from the live `by_keep.npz` measurement that produced it: that file
is regenerated whenever the measurement grows, and M9's outer loop rewrites it outright. A rung
that moved between runs would drag every rating fitted against it, so it is a frozen artifact under
§7.3.1 — the same discipline the trained rung is held to, and required of any rung the field is
measured through whether or not it is the one pinned at zero.

#### 11.2.4 Transitivity is assumed, and that assumption is recorded

Elo is a one-dimensional scale, so it presumes strength is transitive. A game with mixed
strategies and real exploitability does not guarantee that: A beats B, B beats C, C beats A, and a
single rating averages the cycle away silently.

**The design accepts this.** Every bot v4 will produce is expected to sit far enough from optimal
play that the dominant differences are in raw strength rather than in matchup structure, and
non-transitive cycles need near-equilibrium opponents with genuinely opposed weaknesses to appear
at all. Assuming transitivity is therefore the right call — but it is an assumption rather than a
property of the game, so it is written down here rather than left implicit.

What would invalidate it: bots close enough to equilibrium that their remaining errors are
specialized rather than general, or a deliberately exploitative rung added to the ladder. The
**LOS matrix is retained partly as the check** — a cycle shows up there as a set of confident
pairwise claims a single ordering cannot satisfy, which is visible in the matrix and invisible in
the ratings.

#### 11.2.4.1 How the draw parameter was found to be wrong

Worth recording as a method, because the defect was invisible in every test and obvious in one
number. A ladder run rated `solved+pegging` at **1591** where an earlier run had put a weaker field's
top rung at 1111. Nothing about the bots had changed that much.

`theta` was fitted once for the whole field, so the model claimed the draw rate depends on the
rating gap alone. Across this field it plainly does not: the split rate runs **3%** for anything
against `random` and **90-97%** among the top three rungs, which sit tens of Elo apart. One
parameter has to compromise, and the compromise moved the whole scale:

| fit | theta | `solved+pegging` elo |
| --- | --- | --- |
| uniform round-robin | 8.5 | **1296** |
| the same, plus three 16,000-pair series on the top links | 14.9 | **1424** |

Same bots, same games; the only difference is which matchups the pairs were spent on. Pouring pairs
into high-split matchups pushes `theta` up, a larger `theta` makes draws likelier at any gap, and
the gap down to `random` — which never draws — must stretch to keep explaining a 98% loss rate.
Under the score model that replaced it (§11.2.2), the same comparison moves it by **0.3
Elo**.

**The real error was upstream of the statistics.** A split is one game each; it was never a draw,
and fitting a draw parameter to it was modelling a category the game does not have. The 3%-to-97%
"draw rate" that no single `theta` could cover is not a draw rate at all — it is just how often two
bots of similar strength each win one game, which Bradley-Terry already predicts from the gap
without any extra parameter.

**What survives as practice.** Field ratings are reported from a **uniform round-robin**; where a
claim needs more precision than a uniform design buys, it is made on the **direct head-to-head
tally**, which involves no model at all (§8.1.3 does exactly this). The scheduler is right for
spending a budget, and was never the cause here — concentrating pairs was, and the fit should not
have cared.

#### 11.2.5 Two rungs the ladder cannot do without

Neither of these is about transitivity. Both exist because a ladder of fixed opponents cannot see
things v4 cares about:

* **a best-responding rung.** v3 §11.1.6 measured a model 0.044 worse in exploitability finishing
  level on the ladder, because none of its opponents could collect on the difference. A ladder of
  weak fixed opponents therefore ranks *robustness* backwards — a mixed strategy loses to them
  precisely because it is less exploitable. The belief-tree responder (§7.5) is the only opponent
  that scores robustness rather than averaging it out;
* **self-play against the previous iterate.** The pairing that shows a model has stopped
  improving, rather than one that shows it still beats the same old baselines.

### 11.3 Validation and diagnostics

Absolute correctness, as distinct from §11.2's relative strength. A ladder can only say which of
two bots is better; it cannot say whether either is *right*, and v3 conflated the two often enough
that they get separate subsections here.

**Invariants, which are the only absolute checks available.** §8.1's list runs during the sweep;
§7.4's small exact case and monotonicity properties run in the suite. The zero-sum identity is the
strongest of them, because it is checkable on every state at no cost and fails loudly on exactly
the confusion that produced seven v3 bugs.

**How many pairs a claim needs.** This is the number that decides whether v4 can demonstrate what
it builds, and it has a closed form. The form below is the **sizing** tool — how large to make a
single head-to-head *before* running it. It is not how the ladder reports: §11.2.3's published LOS
comes from the fitted field, which pools across every series and can speak about pairs that never
played. The two agree closely on a lone matchup, which is what makes the cheap form usable for
planning. With LOS in the usual normal approximation,

```
LOS = Φ( (W − L) / √(W + L) )
```

draws cancel out of both numerator and denominator, so only the decisive pairs carry information.
Writing `d` for the **split rate** (pairs that go 1–1) and `δ = P(A takes the pair) − P(A loses
the pair)` for the **edge**, the expected statistic after `n` pairs is `δ√n / √(1 − d)`, and
setting it to the 95% one-sided threshold `z = 1.645` gives

```
n  ≈  z² (1 − d) / δ²   ≈   2.71 (1 − d) / δ²
```

| split rate `d` | edge `δ` | pairs | decisive |
| --- | --- | --- | --- |
| 0.30 | 0.02 | 4,735 | 3,314 |
| 0.50 | 0.02 | 3,382 | 1,691 |
| 0.50 | 0.01 | 13,528 | 6,764 |
| 0.70 | 0.01 | 8,117 | 2,435 |

Two readings. A **higher split rate reduces the requirement**, because `d` only enters through
`(1 − d)` while `δ` is already defined on the decisive outcomes — pairs that split cost nothing
except the time to play them. And the `1/δ²` term is what actually governs: halving the edge you
want to detect quadruples the run.

That formula gives the point where the *expected* LOS reaches 95%, which is roughly a coin flip
on any single run. For a run that is likely to clear the threshold, replace `z²` with
`(z_α + z_β)²` — `(1.645 + 0.84)² ≈ 6.2` for 80% power, so about **2.3× the pairs**.

**Calibrate it rather than trusting it.** `d` and `δ` are unknown until bots exist, so run a bot
against itself where the true edge is exactly zero, and confirm LOS stays inside its band at the
predicted counts. That validates the pairing implementation and the formula at the same time, and
it is what §17's *"the instrument cannot see the effect"* risk is really asking for. v3's ~100k
*unpaired* games to resolve a margin is the number this has to beat.

#### 11.3.1 What the calibration found

Run at M3 (`ladder/calibrate.py`), sizing each run with the formula above and then testing the null
at exactly that size. Under a true edge of zero the LOS should be uniform, so a 0.95 threshold
should be crossed by about 5% of runs; the band around each expectation is binomial on the number
of replications actually done.

| policy | runs × pairs | split rate | > 0.90 | > 0.95 | > 0.975 | uniformity |
| --- | --- | --- | --- | --- | --- | --- |
| random, pooled | 200 × 50 | 60% | 0.080 | 0.045 | 0.005 | p = 0.15 |
| random, pairwise | 200 × 50 | 60% | 0.115 | 0.070 | 0.035 | p = 0.15 |
| one-ply, pooled | 60 × 128 | 82% | 0.067 | 0.050 | 0.017 | p = 0.55 |
| *expected* | | | 0.100 | 0.050 | 0.025 | |

Every cell is in band, so **M3's acceptance criterion is met**: the ladder neither invents
differences nor hides them, at the counts the formula predicts. Three things the run settled that
the design had only assumed:

* **self-play splits far more often than the table assumes** — 60% for the random bot and 82% for
  the one-ply bot, against the 50% used above. This is the pairing working rather than an anomaly:
  both halves are dealt identical cards, so a policy facing itself usually takes one of each. It
  makes runs *cheaper* than estimated, since `d` enters only through `(1 − d)`;
* **the pooled estimator is mildly conservative, and the pairwise one mildly is not.** The rating
  prior (§11.2.2) shrinks differences toward zero, which costs a little power and buys protection
  against exactly the false claim a ladder exists to avoid. The published LOS is the conservative
  one, which is the right way round;
* **the formula needs a floor on decisive pairs.** At an 82% split rate it asked for ~20 pairs —
  about three decisive — and the LOS grid is then far too coarse to reach 0.95 at all: every
  threshold came back conservative and uniformity failed at p = 0.02. Splits carry no information,
  so what the sign test consumes is `n(1 − d)`, and the approximation needs enough of it to be a
  continuum. `MIN_DECISIVE = 20` restores it (p = 0.02 → 0.55 on the same policy). The floor binds
  only in high-split regimes and leaves every row of the table above unchanged.

The general lesson is the one §11.2.4 makes about transitivity: **ordering is not evidence of
calibration.** A pairing that reshuffled between halves, or shared one random stream across both
bots, would still rank the field correctly and still print plausible intervals. Only the null
catches it.

**Common random numbers, and a noise floor that moves.** Carried from v3 with one addition:
§10.4 requires the *state* sample to be held fixed across outer iterations as well as the deal
seeds, because `μ` now moves with the policy. A drift figure computed across a moved state
distribution is not comparable to its predecessor and should be reported as a break in the series
rather than plotted through it.

#### 11.3.2 Sizing is not optional, and a flat allocation wastes most of it

The formula above exists to be *used*, and the first real sweep did not use it. It ran a flat two
hundred pairs on every matchup in a field whose gaps differed by three orders of magnitude in
resolvability. Measured afterwards:

| matchup | ran | the formula wanted |
| --- | --- | --- |
| the anchor's link | 200 | **22** |
| the next rung up | 200 | **54** |
| two adjacent temperatures | 200 | **13,528** |
| two more | 200 | 512 |

**324 pairs went to matchups already decided while four were starved**, and the run came back
unable to separate the cold end — the one question it was run to answer. Nothing was wrong with the
formula; it was simply never called.

`ladder/schedule.py` closes that. A short pilot measures each candidate's edge and split rate,
`pairs_needed` sizes it, and the budget is spent **cheapest first** so that as many adjacent gaps
as possible end up resolved rather than all of them ending up thin.

**The topology matters more than the allocation, and that was learned the hard way.** Three
successive schedulers were measured against the flat run on the same 2,200-pair budget, on the
gaps the sweep existed to report:

| gap, versus the greedy serve | flat | chain | chain, fixed | **star** |
| --- | --- | --- | --- | --- |
| `T=0.1` | ±25 | ±19 | ±20 | **±22** |
| `T=1/7` | ±22 | ±70 | ±47 | **±22** |
| `T=0.25` | ±40 | ±84 | ±56 | **±24** |
| `T=0.5` | ±51 | ±90 | ±26 | **±26** |
| `T=1` | ±61 | ±116 | ±67 | **±31** |

The first two schedulers were *worse than the flat allocation they replaced*, despite sizing every
matchup from the formula. The allocation rule was not the problem: the graph was. A chain of
neighbours is right for **ranking a field**, but a sweep asking "how does each of these compare to
*that* one" is a **star**, and answering it off a chain infers every comparison through the
intervening links and inherits all of their error. Naming the baseline — `run(..., focus=...)` —
halved the error at the far end, which is worth four times the pairs.

Two conclusions worth carrying past this section. **A new instrument is measured against the one
it replaces, on the question actually being asked**, before it is trusted; the flat run was a
baseline that already existed and comparing against it should have been the first step. And **a
mis-specified graph does not merely widen intervals, it moves point estimates** — the chained runs
put one gap at −357 Elo where the star put it at −213.

Three further rules fall out of it:

* **play neighbours in *rating* order**, not in the order someone listed the field. A lopsided
  series carries the sign of a gap and almost none of its magnitude, which is why connecting the
  anchor to a rung nine hundred Elo above it left every rating at ±50;
* **a settled matchup is not replayed.** The pilot ends it;
* **a pair with no measurable edge is a result, not a failure.** More pairs widen an interval
  around zero and settle nothing, so it is reported and the budget goes elsewhere.

### 11.4 The reference field

What a new model is measured against, so that a claim names an opponent rather than being made in
the abstract (§9.2.3). `ladder/bots.py:roster()` spans the whole range the project can currently
reach, and every rung is fixed: a rating only means the same thing across runs if the field it was
measured against did not move.

Rated after M5, 601 pairs, scheduled with the trained rung as the focus (§11.3.2):

| policy | elo | behind the trained rung |
| --- | --- | --- |
| **solved+pegging@greedy** — solved discard, 2^30 pegging table, served cold | **1089** | — |
| solved discard + one-ply play | 983 | 106 ± 32 |
| one-ply play, crib-blind discard | 894 | 195 ± 33 |
| one-ply play at `T = 1` | 648 | 441 ± 41 |
| one-ply play at `T = 4` | 251 | 838 ± 57 |
| random | 0 | 1089 ± 71 |

Every gap at LOS 1.000. Two readings worth carrying:

**A billion episodes buy 106 ± 32 Elo over a one-ply rule.** Real, and modest — and consistent with
§2.3's conclusion that the binding constraint is the pegging *abstraction* rather than the data. It
is the same result from the other direction as retuning one serving scalar being worth more than a
billion further episodes.

**The trained table is served greedily, and that is a choice about simplicity rather than strength.**
§11.3.2's sweep cannot separate greedy from `T = 1/7` (32 ± 22, LOS 0.93); what it *does* resolve is
that cold beats warm, with trained-as-served 213 ± 31 behind. Greedy is the simplest member of an
indistinguishable cluster. If a later measurement separates that cluster, the fixed rung should move
to whichever member wins — and every rating in this table has to be re-measured when it does.

## 12. Approximations

What makes this a non-ideal cribbage solver: the design's known distance from truth. Three groups
— what v4 inherits, what the model adds, and what the *measurement* adds — plus a short list of
things that look like approximations and are not.

**On the ordering.** The intent is to order by expected cost, and the honest position is that v4
cannot yet. §6.2's gate sizes 12.2's first entry, §8.2's measurement sizes its third, and until
both have run the ranking below is a guess. It is written as one anyway, because an ordered guess
is falsifiable and an unordered list is not.

### 12.1 Inherited from v3

* **the opponent's discard as a 169-class marginal.** v3's largest stage-1 approximation: the
  opponent's throw is drawn from one 169-entry vector corrected only for card removal, which loses
  the correlation with their whole hand and gets crib flush values right on average over the
  population but wrong conditional on the holder's own suits;
* **the dropped play history in the pegging key** (§9.1). v3 names this the largest single
  approximation in the whole design, and nothing about the objective change improves it — a policy
  that cannot infer what the opponent holds from what they have played is equally blind whichever
  objective it is blind in;
* **a self-play fixed point that need not be an equilibrium.** Note what this is *not*: the two
  seats do not share a policy — `seat` is in the key, so `PONE` and `DEALER` index disjoint
  entries (§5.7). The approximation is in the **update rule**, and v4 accepts it only outside the
  win-rate solver boundary, where §5.7's table asks for a fixed point and nothing more.

### 12.2 New to v4: the model

* **v4 plays the wrong objective over most of the board, on purpose.** Outside the win-rate solver
  boundary the EV model plays, and EV is provably suboptimal for `p(win)` (§5.1). This is the
  largest new approximation in the design and the one it is least tempting to notice, because it
  is a scoping decision rather than a modelling error. §5.1's H2 is the bet that it is cheap;
  §6.2's gate is what prices it;
* **the histogram abstraction outside the histogram boundary** — `K` records how much each player
  scored, not when, so out there the design assumes the order never decides the game. This and
  "the atomic-hand approximation" are **one** entry rather than two (§7.1.2), and §8.2's measured
  boundary is what bounds it. Note that the sound outer bound (§8.2) is *conservative*: using it
  rather than the tight version over-expands, costing time and not accuracy;
* **the kernel is estimated, not exact.** `W` inherits its sampling error, amplified by however
  many hands separate a state from the terminal — and the histogram's *tail* is both the
  slowest-converging part and the part that decides games near the target (§7.1.3);
* **the kernel is strategy-dependent**, so §6.1's last step is a fixed point with no equilibrium
  guarantee;
* **the 1-D aggression restriction**, if §9 uses it — and §9.2's fit residual measures exactly
  this one, which makes it the only entry here that prices itself.

### 12.3 New to v4: the measurement

Distinct from §12.2, and easy to leave out because these are not errors in the model — they are
errors in what the design can *know* about the model. v3's most expensive bug was of exactly this
kind (§2.3), so they get listed rather than assumed away.

* **transitivity is assumed** (§11.2.4). A one-dimensional rating cannot represent a
  rock-paper-scissors cycle, and the design accepts that on the grounds that v4's bots will sit
  far enough from optimal for raw strength to dominate matchup structure. The LOS matrix is the
  standing check;
* **`σ` stands in for the decision-controlled spread** in §10.3's training weight. `σ` dominates
  the quantity actually wanted, so the substitution over-allocates and never starves — safe, but
  it means training budget goes partly to states whose variance no decision can touch;
* **the ladder's opponents are not best responders**, except the one rung that is (§11.2.5). v3
  §11.1.6 measured what that costs: a 0.044 difference in exploitability, invisible;
* **`ε_peg` is measured over an enumerated population**, so its uncertainty is which states were
  enumerated rather than sampling noise (§4.6). A coverage caveat, not an error bar, and quoting
  it with one would misstate what is known.

### 12.4 What is *not* an approximation

Short, and worth stating so that nobody hunts for error where none exists:

* **suit-rotation canonicalization** — exact. Suits matter only through flushes and his nobs
  (§3.6), so the reduction loses nothing;
* **`S` at a hand boundary** — exact, and complete. Cribbage carries nothing across the boundary,
  so there is no history worth keeping and no "early game" caveat to attach (§5.2);
* **the histogram on its support** — exact. Scores are small integers, so the bins *are* the
  outcomes and there is no discretization error, only sampling error (§7.1.1);
* **the backward-induction sweep** — exact, given `K`. The lattice is acyclic (§5.3), so a single
  pass is the answer rather than an approximation to it; the sweep introduces no error of its own
  and inherits only the kernel's.

## 13. The cribbage trainer

Carried from v3 as a first-class goal (§1), and cheaper than it looks.

### 13.1 It is the exploitability machinery, seen from the other end

"What did this move cost you" is `max over actions − value of the action played` at one decision.
That is the same per-decision regret §4's exploitability metric aggregates over every hand and
every deal. The trainer does not need a second model, a second solver or a second number — it
needs the *unaggregated* form of a quantity the solver already computes.

Which is why goal 4 is a goal rather than a stretch: the expensive part is already paid for, and
what remains is presentation plus the two requirements below.

### 13.2 What changes under `p(win)`, and why it is a better trainer

**A second unit becomes available.** v3 could only say "that cost you 0.08 points"; v4 can also
say "that cost you 0.4% of a win", which is the thing a learner already wanted rather than a proxy
they have to be taught to care about. §13.4 keeps both rather than replacing one with the other.

**And a move's cost stops being a property of the cards.** The same discard is correct at one
score and a mistake at another (§5.1). v3's trainer could only ever teach context-free card
evaluation, because its objective had no context to teach. v4's can teach *position*, which is
most of what separates a strong cribbage player from a competent one — and it is the most visible
user-facing consequence of the entire design.

The pedagogically interesting moment falls straight out of §8.2: **the states where the EV-best
play and the `W`-best play differ.** That is the win-rate solver boundary made concrete, one hand
at a time, and the trainer is the natural interface for it — "at 104–112 this discard is right;
at 40–40 it is not, and here is why."

### 13.3 `Policy` exposes per-action values

A distribution over legal plays says what the model would *do*, not what each alternative was
*worth*, and two very different value profiles produce the same distribution. So a distribution
alone cannot support a review, and **`Policy` exposes per-action values** (§7.2), with the served
distribution **derived** from them by the serving rule.

One object, one source of truth. The alternative — a separate accessor into the model for the
trainer — would be a second path to the same data, which is the shape of bug §7.3 exists to
prevent, and it is the same argument that makes serving part of the policy in §11.1: a rung, a
metric and a review describing the same decision should be built from the same thing.

**This does not reopen v3's argmax bug**, and the reason is worth stating because it looks as
though it might. The values accessor returns numbers; the play path returns a card. Nothing can
reach a move except through the serving rule, so exposing values adds a way to explain a decision
rather than a second way to make one. §7.4's rule — that every measurement path is tested to
measure what it claims — is what keeps that true as the code changes.

**Two consequences for the model families in §9.2.** Every policy must *have* values and not
merely a distribution, which is free for a tabular model and a real constraint on anything that
learns a distribution directly. And under §7.1.1 those per-action values are themselves
distributions over hand outcomes, so what the trainer reads for one action is a histogram — which
is what makes §13.4's dual reporting possible from a single object.

### 13.4 Report both units, everywhere

Every error is reported **twice**: in win probability and in expected points lost. Both are shown
on every decision, on every part of the board, and **neither switches on or off by region** — a
review that changed units halfway up the board would be teaching the design's internals rather
than the game.

Both are free. `W` is defined at every state and each action leads to an outcome distribution, so
any action can be priced through the win table regardless of which objective chose it. And the EV
model is built and kept regardless (§6.1 step 1), so its per-action point values exist everywhere
too, including inside the win-rate solver boundary where they are no longer what the model plays
by.

**They are not redundant, because they answer different questions.**

| | win probability | expected points |
| --- | --- | --- |
| accuracy | the objective itself — correct by construction | an approximation, and knowingly so |
| generality | specific to this board | transfers to the next hand |
| what it teaches | position | card evaluation |

**This does not contradict §4.5's demotion of points to a diagnostic.** That rule governs *design
claims* — whether a model is better, whether an iteration bought anything — where quoting the
wrong unit is how v3 §11.1.6 happened. It says nothing about what a human should be shown while
learning to play, which is a different audience with a different need.

`W` is the *accurate* unit and expected points is the *teachable* one, and a trainer needs both.
"That cost you 0.4% of a win" is true and hard to act on — it is a fact about one position. "You
gave up 0.3 points by keeping that" is less accurate and generalizes: it is a lesson a learner
carries into the next hand. Points are also the unit cribbage literature and players already
think in, and asking a learner to abandon it buys nothing.

**And EV skill is not a lesser skill.** Playing for maximum expected points is largely how a
player arrives in a good endgame position in the first place; through most of the board the two
units rank actions nearly identically, which is §5.1's H2 stated from the user's side rather than
the solver's.

**Where they disagree, the disagreement is the lesson.** Near the target the rankings come apart,
and a decision where the points-best and win-best plays differ is exactly the moment worth
teaching — §8.2's win-rate solver boundary made concrete, one hand at a time. Showing both units
is what makes that moment visible instead of hiding it inside a single number.

It also makes the trainer a diagnostic for the design. A move the EV model chose, priced in `W`,
is a direct readout of what §12.2's largest new approximation costs — on this hand, at this score.

### 13.5 Do not report noise as a mistake

v3 gated the severity it displayed on the evidence behind it, and that carries over with more
force. The trainer's number is a difference of two `W` estimates, each inheriting the kernel's
sampling error, and §7.1.3 is explicit that the histogram's tail is both the least converged part
and the part that matters near the target — which is exactly where the trainer's advice is most
interesting.

So the rule from §4.6 applies to the interface, not only to the design document: **a cost smaller
than the model's own uncertainty at that state is not reported as a cost.** Say "these are within
noise of each other", which is both honest and, for a learner, more useful than a false precision
that implies a discipline the model does not have.

### 13.6 Scope

Post-game review is the product; in-game review is a debugging affordance and is allowed to be
slow (§1.1 makes latency a non-goal). The trainer replays from the game log (§7.5), which is what
makes any reviewed hand reproducible and is why the log format is on the must-rebuild list.

## 14. Model ideas

An open list, appended to as the work runs. Everything here **departs from the plan in §1–§13**:
an idea that fits the plan belongs in the section it fits, and an idea that would change what the
solver *answers* belongs here rather than being quietly folded in.

The test for this section versus §15 is whether the output changes. Different answers here;
faster answers there.

Each entry states three things, and an entry missing any of them is not ready to act on:

* **what it changes** against the plan as written, naming the section it departs from;
* **what it would buy**, in a unit from §4.5;
* **what measurement would settle it** — and, where possible, what result would kill it.

Speculative by construction. Nothing here is committed to, and entries are expected to be
abandoned as often as adopted.

### 14.1 Store the policy itself, for every score

**What it changes.** §5 and §6 entirely. The planned model is score-*free* underneath -- a discard
model and a pegging table that do not know the board -- with §8.5's gate deciding, from externally
computed statistics, when to switch to a `W`-aware objective. This replaces all of that with the
decision itself: **the optimal discard and the optimal plies 1-4 pegging policy, stored for every
`(hand, s_h, s_v, seat)`**. There is no gate, because there is nothing left to switch between; the
score is an index rather than a signal.

It is the most expensive idea in this section and the one that would simplify the most, so it is
worth knowing whether it is possible before the gate design hardens around the alternative. Three
questions decide it, and they were investigated in that order.

**Question one: could such a model be stored?** Yes, and comfortably.

| | information sets |
| --- | --- |
| discard, 962,988 canonical deals x 29,282 live states | 2.82 x 10^10 |
| pegging plies 1-4, 1,054,266 sets x 29,282 | 3.09 x 10^10 |

A discard is one of fifteen throws and a pegging choice one of at most four, so a decision is four
bits and two bits respectively. Flat that is 29.5 GB. But **the decision repeats heavily across
neighbouring scores**, which `win_values.py` predicts outright: away from the target the whole
valuation "collapses to a dot product against `W`", and a smooth `W` picks the same throw over long
stretches. Measured on ten real dealt hands, both seats, all 14,641 scores a seat, laid out in
`(s_h + s_v, s_h, s_v)` order: **914 runs over 14,641 states -- 6.2% of states begin a run, mean run
about sixteen -- and 0.88 bits a state** against a flat 3.91.

| encoding | both policies |
| --- | --- |
| flat 4-bit | 29.5 GB |
| run-length, 18 bits a run | **8.3 GB** |
| ideal per-hand entropy code | 6.5 GB |

**8.3 GB is an ordinary artefact.** Nothing here exploits redundancy *across* the 962,988 hands,
which can only reduce it further.

**Question two: could it be trained?** Not by the obvious route, and the obstacle is not the one to
guess. **The policy is small; the trainer is not.** Tabular CFR keeps cumulative regret *and*
cumulative strategy per action per information set, and neither collapses to an argmax -- the
running sums are the method:

| trainer state | size |
| --- | --- |
| float32 | **4.4 TB** |
| float16 | 2.2 TB |
| 4-bit | 0.5 TB |

Roughly **500x the policy it would produce**. Solving per score state does not fit either: the
score-free 4-ply head measured 723 s, so 29,282 of them is 245 days single-threaded, 25 days an
outer iteration on ten cores, and a fixed point over discard, tabular pegging and CFR is a matter of
months.

**Question two, revisited: the naive cost is not the only cost.** Solving each score state from
zero is what makes 245 days; three things change that, and two are now measured.

*Positions on one anti-diagonal are independent.* Any award increases `s_h + s_v`, so nothing on a
diagonal depends on anything else on it and all of them can be solved at once. The prototype's head
does **not** scale that way as written -- one instance is 6.70 GB, so the 122 positions of
`s_h + s_v = 60` are 660 GB -- but almost all of that is avoidable:

| | per position | shared | 122 positions |
| --- | --- | --- | --- |
| as written | 5.41 GB | -- | 659.6 GB |
| gather chance from indices, share point-valued leaves | 0.26 GB | 1.65 GB | **33.7 GB** |
| the same with float32 regrets | 0.14 GB | 1.65 GB | 19.3 GB |
| `W`-valued leaves instead | 1.85 GB | 0.06 GB | 226.1 GB |

The chance matrices are 447M materialised cells gathered from a keep joint of 3.3M; the gather
*indices* are score-independent and 98x smaller. **The practical limit is about 150 positions at
float64 and 300 at float32**, set by the regret and strategy sums.

The last row is the warning: this only works while the leaves are valued in **points**, so they are
score-free and shared once. If the hand boundary is `W`-valued per score the diagonal is 226 GB and
none of it fits. That is the concrete reason for storing raw `W` and EV at the boundary and
estimating the error statistics rather than storing them -- it is not a storage optimisation, it is
what makes simultaneous solving possible at all.

*Solving them simultaneously saves no computation, though.* Batching amortises per-node overhead,
and the head has almost none to amortise: **12,580 matrix cells a node against the tail subgame's
2.4**, at 88M cells a second, already within about 11x of memory-bandwidth-bound arithmetic. That is
why the compiled tail kernel won 163-323x (§15) and why the same treatment of the head should be
expected to win closer to 8x. `B` score states need `B` times the arithmetic however they are
arranged.

*Chaining them does.* Neighbouring scores should have nearly the same optimal policy, so each solve
can start from its neighbour's regrets instead of from zero. Measured, with a one percent leaf shift
standing in for a one-point move:

| iterations | cold | warm |
| --- | --- | --- |
| 20 | 0.1679 | **0.0351** |
| 40 | 0.0903 | 0.0310 |
| 60 | 0.0630 | 0.0279 |

**Twenty warm iterations beat a hundred cold ones** -- warm at 20 is better than the baseline's own
100-iteration gap of 0.0407 -- so at least 5x, and a real score step is smoother than the random
perturbation used here, which should favour it further. Two things are not modelled: the warm run
inherits strategy sums accumulated against the *old* leaves, a bias that would compound over a long
chain unless the averages are decayed or periodically reset.

**This inverts the parallel design.** The thing to run is not 122 independent solves but a *chain*
along each diagonal, each position warm-started from its neighbour, with parallelism across the 241
diagonals rather than within one. Chaining is sequential by nature; there are 241 chains to fill the
cores with.

| | all 29,282 states |
| --- | --- |
| naive, as measured | 233 days |
| on ten cores | 23 days |
| with a compiled head pass | 7.7 days |
| with warm-start chaining (>=5x, measured) | **about 1.5 days** |

**Revised down from the 8x this row first assumed.** §18.5's V4 measured the compiled head pass at
**2.4x, or 3.0x at float32** -- not 8x -- for the reason recorded there: the estimate averaged over a
tree whose large nodes were already bandwidth-bound inside numpy. Taking version_4's own figure
instead of the prototype's, one head solve at 200 iterations is **318 s at float32**, so 29,282 of
them is 107.8 days on one core and about 2.2 days on ten before chaining, 1.5 days if the measured
5x holds. Same order, three times the earlier claim.

**And that is a head solve, not a converged model.** §18.5's loop needs eight to ten rounds at
roughly 500 s each to reach 1e-3, because the discard and the opening have to reach a fixed point
together -- and under a `W` objective the discard moves with the score too, so it cannot be solved
once and shared. Taken literally that is 29,282 x 8 rounds, which is **years**, and it is the number
that decides this entry. The reason to think it is not the real cost is the same warm-start argument
as above -- a neighbouring score's discard should already be nearly right, so a chained solve should
need very few rounds rather than eight -- but **rounds-to-tolerance along a chain has not been
measured, and no other lever in this entry survives if it is large.** That measurement is the whole
of the next phase: chain a handful of adjacent `(s_h, s_v)` states, warm-started, and count rounds.

**Question three: would it converge somewhere better than v3?** By `δ_peg` (§4.5, third row), yes,
and not narrowly. Both windows solved and measured by best response:

| | plies 1-4 | plies 5-8 | indicative total |
| --- | --- | --- | --- |
| v4 as served | 0.3590 | 0.1667 | 0.53 |
| both windows solved | 0.0293 | 0.0034 | **0.033** |

against v3's best held-out `δ₂` of **0.2076**, a figure no v3 window solve ever moved (§6.9.2's
table is negative on every row). That is roughly a sixfold improvement on the proxy.

**What would settle it, and what would kill it.** Three things, in order of how cheaply they
resolve:

* **Do run boundaries line up across hands? Measured: no.** The hope was that the run structure
  compressing the storage would compress the *training* the same way -- solve a coarse grid of
  scores and refine only where the decision changes, as §8.5's graded gate does for the sweep. It
  does not, because storage and training ask different questions of the same structure. Storage
  compresses each hand on its own, so only that hand's boundaries matter. **Training cannot: one
  solve at a score produces the policy for every hand there, so a score is skippable only if *no*
  hand changes at it -- the cost is the union, not the per-hand count.**

  | hands | union of boundaries | share of 14,641 |
  | --- | --- | --- |
  | 1 | 623 | 4.3% |
  | 4 | 1,955 | 13.4% |
  | 8 | 2,955 | 20.2% |
  | 16 | 3,931 | 26.8% |
  | 24 | 5,263 | 35.9% |

  960 boundaries a hand, 23,046 laid end to end for 5,263 distinct -- 4.38x reuse, so the overlap is
  real but nowhere near enough. The union is still climbing by 100 to 300 scores a hand at 24 hands,
  which completes it within about a hundred, against 962,988 hands in the space. **Boundaries are a
  property of the hand, not the board**, and there is nothing to skip.

  What survives is narrower and still worth having: **719 scores, 4.91%, are where at least half the
  hands switch**. Those are genuine board thresholds and justify a finer grid there. They do not
  justify a coarse one everywhere else, because the other hands are switching there too.

  Two further cautions on reading this as a cost lever at all. It would have **overlapped with
  warm-start chaining rather than multiplying it** -- a chained solve already converges in almost no
  iterations at a score where little changed, which is the same saving arriving by a different
  route. And a boundary in the *discard* need not be one in the 4-ply pegging policy; this was
  measured on discards only.
* **Does the `δ` improvement reach the ladder? Measured: yes.** §18.5's `solved-opening` is the
  score-free half of this entry -- the 4-ply solve, served -- and against `solved+pegging`, which
  shares its discard and its tabular tail and differs only in where plies 1-4 come from, it wins by
  **+0.025 at LOS 0.9991** over 2,000 mirrored pairs. So the window exploitability falling 0.359 to
  0.020 does reach row two, and v3 §11.1.6 does not repeat here.

  **But it only ties the best score-aware rung.** `late-win-rate-12` is a thin patch -- `W` consulted
  inside the last twelve points and nothing else -- and over 8,000 pairs the gap to it is **+0.001 at
  LOS 0.60**. A full equilibrium solve of the opening and a `W` lookup confined to the endgame buy
  the same amount, by acting in disjoint regions of the game.

* **Are the two gains additive? Measured: yes.** `solved-opening+late-win-rate-12` is the crossed
  cell -- `late-win-rate-12`'s discard over `solved-opening`'s pegging -- and it is a rung on the
  ladder, not a one-off. Every cell below is 8,000 mirrored pairs against the same baseline, and
  every one resolves at LOS 1.0000:

  The parts are +0.030 and +0.031 over `solved+pegging`; together they are **+0.057**. That sums to
  0.061 against 0.057 measured, a difference of 0.004 against a combined standard error of about
  0.008 -- so additivity cannot be rejected, and sub-additivity of any practical size can be. The
  hybrid also beats each parent directly, so the claim does not rest on differencing two edges
  against a third party. **The full 2x2 and its caveats are §8.1.4.**

  **This is the result that makes the entry worth its cost.** The two improvements were level with
  each other and it was not obvious they were not reaching the same ceiling by different routes.
  They are not: one changes what is thrown when the score is close, the other what is laid in the
  first four plies, and the board gets both. A model that is score-aware *and* solves the opening --
  which is what this entry is -- should collect both, and nothing else in the field can.
* **Is 0.033 real?** The two windows are not strictly additive, and the head was solved against a
  *frozen* tail -- so if the tail is solved too (§14.2) the head was optimised against a
  continuation it will not face. Re-solving the head against a solved tail is a larger loop than
  anything run so far.

**The alternative it competes with is §14.2**: store almost nothing and solve the subgame in front
of you. That one needs no trainer at all, which is exactly the cost this entry cannot yet pay.

### 14.2 Solve the pegging tail at serve time instead of serving a table for it

**What it changes.** §9 serves every ply from the trained table. This serves plies 1-4 from a
solved head and **solves plies 5-8 as a subgame at play time**, against the belief the head and the
discard leave behind. Nothing for the tail is stored at all.

**What it would buy.** `δ_peg`, points per hand (§4.5 row three). Measured on 200 positions drawn by
arrival mass: **0.1667 ± 0.0105 → 0.0034 ± 0.0001, 98% of the tail gap removed**, at 200 CFR
iterations. Twenty-five iterations already take 85%.

**Why the gap is there to take.** It is the *stored table's*, not the game's. `kernel.pack` keeps
only the last `PILE_TAIL` = 4 cards of the series and carries no `last`, which decides who a go
pays; at plies 5-8 the series runs to eight cards, so the key aliases positions a solver separates.
Plies 1-2 never notice, because the series is nought or one card long there. The tail also carries
about 78% of all pegging information sets on the thinnest data. A solver has neither problem: four
cards remain, so the window enumerates outright.

**Cost.** 1.4 s a hand in the prototype: 0.60 s to build and flatten the subgame in Python, 0.76 s
to solve it in a compiled kernel (median 46,067 nodes, 3.8 ms an iteration). Tree construction is
the larger half and is still interpreted.

**What would kill it.** A ladder run (§11.2) where the composite -- solved head, live tail -- fails
to beat the served table on Elo. Exploitability and the ladder are different rows of §4.5 and v3
§11.1.6 is the standing warning that they can disagree.

**Known unsoundness, stated rather than buried.** The subgame takes its arrival belief as given, so
this is unsafe subgame solving: it answers "what would a live solve win against an opponent that
played the head as modelled", not "what survives an opponent free to steer the belief".

### 14.3 Solve the opening plies over an enumerated window rather than a sampled one

**What it changes.** §9's opening. v3 §6.9.3 solved a 35,308-set window by *sampling* it -- 1.3% to
8.5% of keys -- and §6.9.2 records the result: in-sample `δ₂` fell from 0.2150 to 0.1293 while
**held-out never improved on any row**, the best being -0.0004. What it bought was memorisation.

**What it would buy.** `δ_peg`. Enumerating plies 1-4 -- 3,678 public nodes, every holding, 100%
coverage -- there is no held-out number distinct from the in-sample one, because nothing was
sampled. Measured: **exploitability 0.3590 → 0.0293 in 150 CFR iterations**.

**What would settle the rest of it.** Two things are open. The head was solved against the *frozen*
tail; if serving instead solves the tail live (§14.2) the two are mismatched, and the composite's
true exploitability is not the sum of the two window figures. And 0.0293 is 150 iterations, not
convergence.

**What v3 predicted and v4 did not reproduce.** §6.9.3 measured error relocating to the plies just
past a solved window -- 18% of the gain given back at four plies. Measured here with a fixed
partition, the tail gap was **0.1792 ± 0.0128 before the head solve and 0.1764 ± 0.0141 after**:
no relocation outside noise. The likely reason is coverage -- an enumerated head cannot drift into
lines it never saw -- but it is a difference from v3 that deserves its own check before it is relied
on.

### 14.4 Quantise the served policy, which makes it smaller *and* less exploitable

**What it changes.** §9 serves a policy at full precision. This rounds every probability to four
bits and renormalises.

**What it would buy.** Both `ε_peg` and footprint, which is unusual enough to be worth stating
plainly. Measured on the 4-ply head:

| bits | size | exploitability |
| --- | --- | --- |
| 1 (argmax) | 0.34 MB | 0.0799 |
| 3 | 1.02 MB | 0.0167 |
| **4** | **1.37 MB** | **0.0157** |
| 8 | 2.73 MB | 0.0265 |
| 16 (as solved) | 21.84 MB | 0.0293 |

**Sixteen times smaller and nearly twice as hard to exploit**, with a clear floor at four bits.

**Why, and the caveat that follows from it.** A 150-iteration average still carries small
probabilities left from early exploratory iterations; rounding to a thirtieth zeroes them.
Purification goes too far -- one bit is 2.7x *worse* than the float average -- so the mixing is
doing real work and only its tail is noise. **This is therefore a statement about an
under-converged solve, not about CFR.** A converged policy has less noise to strip and the floor
moves right. Re-measure it if the head is ever solved harder; an entry that survives only because
the input was rough is not a finding.

### 14.5 `δ_peg` decomposed by ply cannot compare two policies

**What it changes.** §4.5's third row, as an instrument rather than as a definition. This is a
caveat, not a proposal, and it is here because acting on the uncaveated version produced a wrong
conclusion that survived several steps.

**The failure.** Per-ply `δ` sums, over the information sets a policy actually *reaches*, the gain
from deviating at that ply alone. The reached set is policy-dependent: a near-deterministic head
reached 175,693 ply-5 sets, and a mixed one reached **1,216,732**. A finer reached partition
mechanically enlarges `Σ(max − played)`, so the same tail measured under two heads read 0.0584 and
0.1598 -- a 2.7x "relocation" that a fixed-partition best response showed was not there at all
(0.1792 against 0.1764).

**What to use instead.** A best response over a partition that does not move with the policy. The
per-ply decomposition is still the right tool for *locating* a gap within one policy, which is what
v3 §6.9.3 used it for; it is only cross-policy comparison it cannot support.

**What would kill this entry.** Nothing -- it is a measured property of the estimator. It is
recorded so the next person does not rediscover it the same expensive way.

## 15. Performance optimizations

The other open list: departures from the plan that produce **the same answers in less time or
memory**. Compiled kernels, packing, parallelism, caching, sharing work across lattice states.

Each entry states what it changes, and its **measured** speedup — never its predicted one. v3's
standing example is in §6.4: freezing decided nodes cut node counts 8.2× and wall-clock 2.04×,
because the nodes it removed were the cheap ones. An entry carrying only a predicted number is a
hypothesis, and belongs in §14 until it has been run.

**Anything that changes an answer belongs in §14, not here.** That separation is the whole reason
there are two sections: it keeps a change in output from ever being mistaken for a change in
speed, which is a mistake that is very hard to see once it is made.

Two things this section should not bother with, both from §8.6: the lattice sweep is already free
at roughly 5 × 10⁷ multiply-adds, and the cost that matters sits in kernel estimation and the
in-boundary expansion. Optimizing the visible loop rather than the expensive one is the default
failure mode here.

## 16. Software layout

The file and directory structure, and the one decision that determines it: v4 shares no code with
v3. §7 gave the contracts; this section gives them addresses, and §16.4 turns them into rules a
linter could check.

### 16.1 A complete reimplementation

**v4 imports nothing from `version_3`**, including the core
card, scoring and pegging modules. v3 becomes a **historical reference**: something to read, to
compare numbers against, and to lift algorithms from — not something to link against. **Code
drift between the two versions is an accepted risk**, taken deliberately in exchange for a
codebase whose shape is chosen for `p(win)` rather than inherited from an EV solver.

What that decision buys, and what it costs, both belong in this section:

* **buys** — no compatibility constraint on any interface, so §7.1's kernel, §7.2's types and
  §9.1's key can each be designed for what v4 needs instead of for what v3 already returns.
  §7.5's "do not recreate the scaffolding" becomes trivially enforceable, because nothing is
  inherited by default;
* **costs** — the rules engine, the scoring tables and the suit-rotation canonicalization all get
  re-derived, and any divergence there makes v3's measured numbers **incomparable** rather than
  merely stale. Every v3 figure quoted elsewhere in this document is a claim about v3's
  implementation of the rules.

### 16.2 Porting the tests, not the implementation

The obvious control is to port v3's test suite rather than its implementation, and it is worth
being precise about how much that actually buys. Some of the suite was written ahead of the code,
but **most of it accumulated during development**, so it is not an independent specification —
large parts of it encode the shape v3's implementation happened to take, and porting them
wholesale would re-impose exactly the design constraints this section exists to escape.

The usable split is per-test rather than wholesale:

* tests that assert **cribbage** — scoring a hand, legal plays, the show order, the 121-point
  terminal condition — are specification, and porting them is close to free drift control;
* tests that assert **v3's structures** — key packing, table layouts, the shape of an
  intermediate — are documentation of a design v4 is not keeping, and porting them imports the
  thing the rewrite was meant to leave behind.

Deciding that split is a task with a real cost, and it belongs to **M0** (§18.2) rather than to
whoever writes the first module. Triaging v3's suite is part of building the rules engine, not a
chore discovered afterwards, and M0's LoE is quoted with it included.

**The triage, run.** v3's suite is **349 test functions**, and the subset that asserts cribbage
rather than v3's structures is about **7%**:

| v3 file | tests | verdict |
| --- | --- | --- |
| `test_show_scoring.py` | 7 | **specification** — breakdowns, heels versus nobs, order independence, impossible totals |
| `test_pegging_scoring.py` | 7 | **specification** — the pone leads, the count never passes 31, 31 replaces the last-card point |
| `test_core_invariants.py` | 14 | **3 of 14** are specification (rotation round trip, canonical and idempotent, relabelling invariance); the rest assert blocker arrays and dtypes |
| `test_game_driver.py` | 23 | **6 of 23** — rules order, the pone counting out first, nothing landing after the target, the crib following the deal. The remainder is v3's log format, and the skunk cases are a v4 non-goal (§1.1) |
| everything else | 298 | **structure** — tables, keys, learners, the GUI, v3's ladder and best-response machinery |

The ratio is the useful output. It confirms §16.2's premise with a number rather than an
impression, and it means porting is not the economical route: the ~23 transferable cases are
cheaper to **rewrite from §3** than to extract, and rewriting them is what makes them independent
of v3 rather than merely detached from it. What v3's suite is genuinely worth is as a
*checklist* — a list of things someone once found worth asserting — and it was read that way.

### 16.3 The tree

Organized around **this document's sections** rather than around v3's package names, so that a
reader who knows the design knows where to look:

```
version_4/
  Design.md
  src/
    rules/            §3    the game itself; imports nothing
      cards.py              rank, suit, and the value/rank split (§3.1)
      canonical.py          suit-rotation canonicalization (§3.6)
      scoring.py            the show (§3.3)
      pegging.py            the play, the go, the reset (§3.2)
      seats.py              Seat, hero/villain — §7.2's three axes as three types
      hand.py               one hand start to finish, terminating at 121 (§3.4)
      build.py              the rules-build identifier every artifact carries (§7.3.2)
      constants.py          build-once cache for rules-derived tables; stale ones raise (§7.3)
      limits.py             per-keep pegging ceilings, exhaustive (§8.2.1)
      showlimits.py         per-key show, crib and heels ceilings (§8.2.1)
      showtable.py          show score of every 4-card holding x starter; means by blockers (§6.3)
    game/             §3.1, §3.4  a whole game, and the record of one
      player.py             the two-decision protocol every bot satisfies (§11.1)
      driver.py             hands until 121, the deal alternating; the one place Seat meets Person
      log.py                the record, and replay without the policies that made it (§7.3.4)
      codec.py              the packed log — nine bytes a hand (§7.3.5)
    jit/                    compiled primitives, owned once and shared (§7.5)
      sorting.py            insertion sort over a small fixed count
      ranking.py            binomials and colexicographic rank
      dealing.py            one-deck Fisher-Yates, and drawing a throw (§10.1.1)
      isotonic.py           weighted pool-adjacent-violators (§8.5.2)
    score_histogram/  §7.1  the interface both solvers are defined by
      histogram.py          the sparse joint histogram over (Δ_pone, Δ_dealer), and its origin
      generate.py           the compiled hand, its decision record and its phases (§7.1.3)
      ordered.py            who reaches their threshold first (§8.1.1)
      by_keep.py            outcomes conditioned on the keep and the throw (§8.1.2)
      estimate.py           self-play → K, with provenance (§7.1.3)
      expand.py             ordered award sequences (§7.1.2)
    lattice/          §8    the endgame solver
      state.py              every live `S`, the zero-sum swap, the sweep order (§4.2, §5.3)
      boundary.py           both boundaries of §8.2, the ceilings, and their distributions
      empirical.py          `W` measured by playing games — the oracle, and μ (§8.5)
      gate.py               where a win-rate objective could pay, and how much (§6.2.1)
      surface.py            the same `W` fitted, shrunk and made monotone everywhere (§8.5.2)
      sweep.py              backward induction and its invariants (§8.1)
      within_hand.py        the expansion inside the histogram boundary (§8.3)
    pegging/          §9    the models, and the key that defines them
      key.py                InfoKey (§9.1) — owned here, destructured nowhere else
      kernel.py             the compiled play, and the only sanctioned copy of the rules (§7.4)
      train.py              self-play Monte Carlo, and the tabular model of §9.2.2
      exploit.py            the belief-tree best response that measures `δ_peg` (§4.6)
      serving.py            the trained table at a temperature; the key both sides share (§9.1)
      approx.py             function approximation (§9.2.2)
      aggression.py         the 1-D parameter (§9.2.2)
      window.py             public states after k lays, the go among them (§18.5 V1)
      tail.py               plies 5-8 valued against the tabular model (§18.5 V2)
      tail_table.py         its compiled builder — 490M cells in 34 s (§18.5 V2)
      head.py               vector-form CFR over plies 1-4 (§18.5 V3)
      head_kernel.py        the same passes compiled, the tree walked as a DAG (§18.5 V4)
      head_serving.py       the solved head as a `Policy`, and its frozen artifact (§18.5 V7)
    mini_pegging/     §7.4  pegging shrunk until it is exactly solvable
      rules.py              the parameterized game, reducing to `rules/pegging` at cribbage size
      exact.py              the exhaustive exploitability oracle
    discard/          §6.3  stage 1
      classes.py            the 169 throw classes, and what a holding blocks
      crib.py               (169, 169) mean crib value by both throws
      nodes.py              the 962,988-node structure
      solve.py              the fixed point, and `δ_discard` split into mixing and stale
      win_values.py         the fifteen throws priced in win probability (§8.1.2)
      serving.py            the canonical round trip, so the solve can be played (§3.7)
    policy/           §7.2  per-action values plus a serving rule (§13.3)
      policy.py             the two decisions; values exposed, choices always served (§11.1)
      serving.py            greedy, uniform, softmax — one family, temperature apart (§11.1)
    sampling/         §10   who gets budget, and how it is corrected
      weights.py            μ·σ, stratification, importance weights (§10.3–§10.4)
    ladder/           §11   the measurement instrument
      bots.py               every bot mixes (§11.1); the rungs and §11.4's reference field
      pairs.py              paired games (§11.2.1)
      elo.py                BayesElo with draws, and the LOS matrix (§11.2.2–3)
      calibrate.py          the null — a bot against itself, where the edge is zero (§11.3)
      schedule.py           which bots play, and how many pairs each gets (§11.3.2)
    trainer/          §13   review, in both units (§13.4)
      review.py
    artifacts/        §7.3  provenance, versioning by iteration, retention
      store.py
    jit/              §16.4 compiled primitives, shared so no caller keeps a private copy
      sorting.py            insertion sort at hand sizes
      ranking.py            one binomial builder and one colexicographic rank
      dealing.py            shuffle, take, and draw a throw from a distribution
    mini_pegging/     §7.4  the play, shrunk until it can be solved exactly
      rules.py              pegging with its size as a parameter; reduces to §3 exactly
      exact.py              exhaustive exploitability — the oracle `exploit.py` is judged against
    score_histogram/  §7.1  the hand-level transition kernel `K`
      histogram.py          the sparse joint over (Δ_h, Δ_v), and its origin
      estimate.py           self-play → K
      generate.py           the compiled hand, 260x the interpreted one
    outer.py          §18.5 the three-stage loop: discard, tabular pegging, opening
    pipeline.py       §6.1  the staging, steps 0–7
  tests/              mirrors src/ — only what is not a mirror is listed
    conftest.py             the `slow` marker (§7.4)
  resources/          artifacts, versioned by iteration (§7.3.3)
```

**Test paths mirror source paths**, so `src/rules/cards.py` is tested by
`tests/rules/test_cards.py` and nowhere else. Worth stating because the alternative — grouping
tests by theme — turns "is this module covered?" into a question someone has to search to answer,
and §7.4's split between specification and structure only works if you can see which module a
test is speaking about.

### 16.4 The rules the tree exists to enforce

Directory structure is only worth specifying if it makes something checkable. These are §7.2's
import boundaries, restated as things a linter could enforce:

* **nothing imports `version_3`.** The whole of §16.1 collapses to this one rule;
* **`rules/` imports nothing** from the rest of `src/`. It knows cards and seats, and no solver,
  policy or model — not even `game/`, which is what lets §8.3 value a hand in isolation;
* **`game/` imports `rules/` and nothing else.** It orchestrates; it does not decide. Players
  arrive as a protocol (§11.1), so the driver never learns what kind of thing is playing and the
  log never records one — which is what makes replay independent of the policies (§7.3.4);
* **`lattice/` never imports `policy/`.** It takes a `Kernel` as an argument, which is what lets
  §8 be run against the EV policy, a re-solved policy, or a stub without knowing which. This is
  the most valuable boundary in the design and the easiest to erode;
* **`pegging/` owns `InfoKey`** and nothing else destructures it, so §9.1's key can change without
  touching the lattice, the ladder or the trainer;
* **`ladder/` builds a rung and its metric from one `Policy` object**, which is what makes v3's
  argmax/serving disagreement unrepresentable rather than merely discouraged (§11.1);
* **`trainer/` reads values through `Policy`**, not through a second accessor (§13.3).

One directory is deliberately absent: there is no `experiments/`. §7.5 says the scaffolding does
not get written, and giving it a home is how it gets written anyway.

## 17. Project risks

Distinct from §12. Those are the model's known distance from truth; these are the things that
could make v4 not worth finishing, or finish it in the wrong shape. Where a risk has a measurement
that would resolve it, that measurement is named; §18 is where each one acquires a position in the
schedule.

Grouped by what each one threatens, because the responses differ: a premise risk re-scopes the
project, a method risk changes its shape, a schedule risk changes only its order.

### 17.1 Risks to the premise

* **The central hypothesis comes back small.** §6.2's gate may say that playing for `p(win)` beats
  playing for EV by less than the ladder can resolve. A *good* epistemic outcome and a bad project
  outcome, and the schedule has to absorb it — which is the whole reason the gate comes before the
  trainer rather than after it. **Resolved by**: §6.2, early.
* **The instrument cannot see the effect.** v3 §11.1.6 is the cautionary case: two models 0.044
  apart in exploitability were indistinguishable on the ladder at 20,000 deals and 4,000 games. A
  win-rate objective is higher-variance than a points objective, so v4 could plausibly build
  something better and be unable to demonstrate it. **Resolved by**: §11.3's self-play
  calibration, which is a *prerequisite* for the gate rather than a follow-up — a gate read
  through an uncalibrated instrument answers nothing.

### 17.2 Risks to the method

* **Kernel error swamps the signal.** `W` inherits the kernel's sampling error, amplified over
  however many hands separate a state from the terminal. Worse, the amplification lands where the
  estimate is weakest: §7.1.3's tail is both the slowest-converging part of the histogram and the
  part that decides games near the target. If the amplification is large, the lattice is exact
  arithmetic on noisy inputs and the exactness is decorative.
* **Either boundary comes back large.** Two separate costs, and §8.2 measures them at different
  times. A wide **histogram boundary** makes §8.3's expansion unaffordable — its cost is the state
  count times a within-hand solve, and v3's belief-tree responder ran ~1.2 s a hand. A wide
  **win-rate solver boundary** re-prices §6.3's discard problem across far more states. §8.6's
  time-box exists for exactly this, and neither number is knowable in advance.
* **The mass is diffuse.** §6.1 spends the win-rate budget where real games go. If `μ` turns out
  to have no small set of states carrying most of it, "a selection of endgame states" is not a
  selection and §5.6's two-model split loses its justification. Note this is *not* the previous
  risk: mass can be concentrated inside a wide boundary, or spread across a narrow one.
* **The handoff is invalid.** The kernel is derived from EV self-play but used to value `p(win)`
  play. If the two policies differ enough, the kernel describes a game nobody is playing, and
  §6.1's iteration has to converge before any result is trustworthy — with no guarantee it does.
* **The seam is visible.** §5.6 partitions the board, so at adjacent states the model plays for
  different objectives. A discontinuity there is not obviously harmless: it can produce play that
  looks incoherent to a reviewer (§13), and an opponent that understands the seam has something to
  aim at. Nothing in the design currently forces the two policies to agree near the boundary, and
  whether they should is an open question rather than a settled one.

### 17.3 Risks to the schedule

* **The reimplementation consumes it before the research starts.** Rules, scoring,
  canonicalization, the game driver and the ladder harness are all re-derived work producing no
  new answer. §18 should sequence §6.2's gate as early as the rebuild allows, rather than after a
  full re-port.
* **Reimplementation drift makes v3's numbers incomparable.** Accepted deliberately (§16), with a
  specific cost: every v3 figure quoted here is a claim about v3's rules implementation, so a
  divergence in scoring or canonicalization silently invalidates the comparisons rather than
  merely dating them. The control is partial — most of v3's suite grew alongside its code, so only
  the subset asserting cribbage rather than v3's structures transfers (§16.2).
* **The rebuild reconstructs what §7.5 said to leave behind.** Familiar code is easy to rewrite
  from memory, and v3's scaffolding is familiar.
* **Compute for the win-rate trainer is unaffordable.** v3's stage 2 needed 2^30 episodes an
  iteration to converge `δ_peg`, and v4's is conditioned on a score state and owes a histogram
  rather than a value (§9.2). If §9's approximations do not cut that by orders of magnitude, the
  win-rate trainer does not get built and §9.2's aggression parameter stops being a fallback and
  becomes the plan.
* **Scope: the endgame is only one of v4's ideas.** The trainer (§13), the ladder rebuild (§11)
  and the software reduction (§7.5) are each independently justified and each independently able
  to consume the whole schedule.

### 17.4 Assumptions accepted rather than mitigated

Recorded here so that they are visible next to the risks, and so that nobody re-derives them as
discoveries later:

* **transitivity of strength** (§11.2.4), on the grounds that v4's bots will sit far enough from
  optimal for raw strength to dominate matchup structure. The LOS matrix is the standing check;
* **`σ` as a stand-in** for the decision-controlled spread in §10.3's training weight — safe
  because `σ` dominates it, at the cost of some budget going to variance no decision can touch;
* **the histogram abstraction outside its boundary** (§12.2), which is the design's largest
  deliberate approximation after playing EV outside the win-rate solver boundary at all.

## 18. Milestones

Deliverables, done-when criteria, and effort in focused developer-days — v3's convention, meaning
someone who knows this design and is following it rather than rediscovering it. **Compute time is
excluded**; §6.4's budgets run alongside development, not instead of it.

### 18.1 The shape of the schedule

Two facts set the order, and they pull against each other.

**§6.2's gate answers the central hypothesis**, so everything expensive should come after it. But
**the gate needs a kernel, and a kernel needs a trained EV model** (§6.1 step 2) — which is the
largest single work item in v4 and produces no new answer (§17.3). Read naively, that puts the
project's most important measurement behind its most expensive rebuild.

The resolution is that **the gate does not need the *finished* EV model, only a usable one.** A
single-pass EV model — both stages trained, but not yet run through §6.1's outer loop — yields a
serviceable kernel, and a gate read through it is a coarse but real answer. So the schedule runs
the gate **twice**: once off the single-pass model (M7), and once off the converged one (M10).
What separates M5 from M9 is the outer loop, not training depth.

If the coarse gate comes back clearly small, the program is re-scoped having spent a fraction of
the budget — which is what §17.1 asks the schedule to be able to absorb. If it comes back large or
ambiguous, nothing is lost, because every input to it was needed anyway.

One ordering constraint is easy to get backwards: **§11.3's calibration comes before the gate, not
after it.** A gate reading is a claim that a difference is or is not resolvable, and that claim is
meaningless until the instrument's resolution is known. The ladder is buildable early because
calibrating it needs *bots*, not *good* bots — heuristics suffice.

### 18.2 The milestones

| # | deliverable                                        | done when | LoE |
| --- |----------------------------------------------------| --- | --- |
| 0 | rules engine (§3)                                  | §7.4's specification tests green from hand-worked cases; a hand plays start to finish; scoring stops mid-count at 121 | **4–5 d** |
| 1 | game driver, log, 121-point games                  | a full game plays and replays from the log bit-identically | **2 d** |
| 2 | sound histogram-boundary bound (§8.2)              | a state count from `s + max_hand < 121`, needing no kernel and no policy | **0.5 d** |
| 3 | ladder: paired games, BayesElo, LOS (§11)          | self-play LOS stays in band at the pair counts §11.3's formula predicts | **3–4 d** |
| 4 | discard solver (§6.3)1                             | reproduces v3's stale `δ_discard ≈ 0.005` | **3–4 d** |
| 5 | pegging trainer and key (§9.1)                     | **Built (§9.3).** Done-when revised: the measurement is validated against §7.4's exactly-solved games rather than by matching v3's `δ_peg` to a decimal place — the populations differ until M9, and an exact match across two implementations would not distinguish correctness from cancelling errors | **5–7 d** |
| 6 | kernel extraction (§7.1)                           | **Built (§7.1.1.1).** Histograms sum to 1 and refuse not to, origin required rather than optional, support measured at 1,981 outcomes. Stratified sampling was scoped and then dropped: a compiled generator made it 260x faster instead (§7.1.3) | **2–3 d** |
| 7 | lattice sweep (§8.1) **+ the gate's shape**         | **Built (§8.1.1, §6.2.1).** `W` over 29,282 states in 0.38 s, every §8.1 invariant asserted, and agreement with §8.5's measured `W` at **RMSE 0.0018** (0.0010 in the endgame corner). §8.1's "both-cross mass is negligible" turned out **false** — it cost RMSE 0.106 near the target — so `ordered.py` resolves the terminal exactly instead. The **two-sweep** gate stayed with M10: a `W`-optimal discard is score-dependent and so has no single kernel, which makes the second sweep the same work as M11's within-hand expansion. §6.2.1 reads the gate forward instead, and that reading is validated against played games where a sweep's could not be | **3–4 d** |
| 8 | `μ` forward pass, tight boundary maps (§8.2, §8.4) | both boundaries measured; `σ` produced and stored. **`μ` is already done** — §8.5's measured-`W` run counts it on the way past, 4M games in 248 s | **1 d** |
| 9 | EV model converged (§6.1 step 1)                   | ten outer iterations; `δ_peg ≈ 0.2828` and stale `δ_discard ≈ 0.005` reproduced end to end (§2.2). **Needs §10.3.1's regularized agent hand first**, or the keeps stage 1 avoids come back empty | **2–3 d** + compute |
| 10 | **the gate** (§6.2), exactly                       | `W(0,0,seat)` under EV play versus re-solved play, read against §11.3's resolution. §6.2.1 already answers it forward at **+0.0112**, resolvable at LOS 1.000, so this milestone now buys *precision and a boundary map* rather than a verdict — and it needs M11's machinery, since re-solved play has a per-state kernel | **1–2 d** after M11 |
| 11 | within-hand expansion (§8.3)                       | in-boundary states solved exactly | **time-boxed** |
| 12 | win-rate policy inside the boundary (§6.1 step 6)  | a policy that beats the EV model on §11's ladder | **open** |
| 13 | aggression parameter and its fit residual (§9.2)   | §5.1's H3 answered either way | **3–4 d** |
| 14 | trainer (§13)                                      | review in both units, evidence-gated | **4–5 d** |

**Milestones 0–10 are roughly 28–37 focused days.** 11 and 12 are deliberately not estimated:
§8.6 time-boxes them because their cost is set by measurements that have not been taken, and an
estimate here would be a guess wearing a number's clothes.

### 18.3 What the order is actually doing

* **M0–M3 are the substrate**, and M3 is on the critical path despite looking peripheral — it is
  what makes every later number readable;
* **M4–M6 are the rebuild.** v3's figures are the acceptance criteria (§6.1), which is the
  cheapest correctness test in the project: a single number covering the rules engine, both
  solvers and the outer loop at once;
* **M7 is the hinge.** It is where the design first learns whether its central claim is true, and
  it lands before the converged EV model rather than after it;
* **M8–M10 turn the coarse answer into a real one**, and produce the boundaries and mass maps that
  size everything after;
* **M11–M13 are the win-rate work proper**, and exist only if M10 says they should;
* **M14 is independent** of M11–M13 and can run in parallel with them — the trainer is worth
  building whether or not the win-rate model is, because §13.4 reports in both units and the EV
  half is finished at M9;
* **and none of it is finished at M14.** §18.4's iteration milestones interleave with everything
  from M6 onward, which is why they are listed separately rather than appended: treating them as a
  tail is how a design that is explicitly a loop gets executed as a line.

**One goal has no milestone, deliberately.** §1's goal 5 — a cleaner design than v3's — is
cross-cutting: §7.5 and §16.4's import rules are conditions on *every* milestone rather than a
deliverable in any one of them. That is the right shape and also the reason goal 5 is the one most
likely to quietly not happen, which §17.3 already carries as a risk. The check is that M0's
triage, §16.4's boundaries and §7.5's must-not-build list are all reviewable at every milestone,
not at the end.

### 18.4 Iteration milestones

§18.2 is a build list, and a build list cannot express most of what this design actually asks for.
§6.1's step 7 is a loop; §9.2's model span is a bake-off; §9.1 says every candidate key should be
re-measured; §14 and §15 are open lists by construction. None of that is "write the module and
move on", and leaving it implicit is how it gets skipped.

**These need stopping rules, not completion criteria** — and v3 supplies the warning. Its outer
loop **stalled** rather than converged, with the contraction factor reaching 1.0 and drift
plateaued (§2.3). A milestone reading "iterate until converged" would therefore never fire. Every
entry below states what makes it stop.

| # | iteration | stops when | cadence |
| --- | --- | --- | --- |
| I1 | the outer loop (§6.1 step 7) — re-derive `K`, re-sweep, re-solve | `W(0,0,seat)` moves by less than §11.3's resolution across an iteration, **or** drift plateaus as v3's did, **or** a fixed iteration budget is spent — whichever comes first | after M10, and again after any change to §9's models |
| I2 | key exploration (§9.1) | at least two candidate keys are measured on §9.1's growth table and in `ε_peg`, and none beats the incumbent by more than §11.3 can resolve | once after M6, revisited if I3 changes the model family |
| I3 | model bake-off (§9.2) | every family has been measured **on the region it serves** (§9.2.1), and the incumbent is either replaced or retained on the LOS matrix | after M8, when the boundaries are known |
| I4 | re-gate (§6.2) | the ceiling stops moving as the model improves | after each I1 pass that changed `W(0,0,seat)` |
| I5 | the §14 / §15 backlogs | time-boxed, not exhausted | continuous |
| I6 | the three-stage loop (§18.5 V6) | `peg_ev` moves by less than the ladder can resolve across a round, **or** the summed gap stops falling, **or** a budget is spent. **Judge the movement mass-weighted.** A maximum over the 1,820 keeps reports whichever single one swings most, and that is a keep the deal almost never produces: measured that way the first run of this loop read as oscillating -- two rounds moving by an identical 1.9907 -- while the mass-weighted figure was falling 1.294, 0.160, 0.030, 0.015, 0.009 underneath it. The max is a property of the noisiest cell in the table, not of the distribution | after V5, and again after any change to §9's models |

**I4 is the one most likely to be forgotten and the most interesting.** §6.2's gate measures the
ceiling *given the current EV model*, and that model moves. Whether the headroom grows or shrinks
as the EV baseline improves is a real question with two very different answers: shrinking means
the win-rate work is chasing a target the EV model is closing on by itself, and growing means the
opposite. Neither is knowable from a single reading.

**Two cautions carried from v3, both about iteration specifically.** More iterations at the same
budget did not help once the loop stalled — so an I1 pass that changes nothing is a signal to
change the budget or the model, not to run more passes. And every comparison in I2 and I3 is
scored on the region the model serves and against the metric named in §4.5, because v3 §11.1.6 is
what happens when a comparison is made in the wrong one.

### 18.5 Solving the opening plies: a third stage in M9's loop

M9's outer loop alternates two things: solve the discard, then train the pegging table against the
keeps it produces. This adds a third — **solve plies 1-4 exactly** against the trained table, and
feed what that is worth back into the discard. The objective stays EV, and the target is the sum of
the two gaps §4.5's third row already names.

    peg_ev  ->  DiscardSolver.solve  ->  keep_dist  ->  pegging/train  ->  tail table
                                                                              |
            <----------  4-ply head solve  <------------------------------------

**This is a smaller change than it reads as, because two of the three stages exist.** The prototype
in `prototype/pegging_head/` is a *reference* for the third and is not to be extended; the work is
to build it in `version_4/src` against the kernels already there.

#### What exists

| stage | where | note |
| --- | --- | --- |
| solve the discard | `discard/solve.py` `DiscardSolver.solve(peg_ev, ...)` | logit fictitious play over the 169 throw classes; already takes `peg_ev`, already returns `keep_dist` as "the stage-2 prior", and reports `Gap` split into mixing and stale |
| the tabular pegging model | `pegging/train.py` | five compiled kernels, `sample_deals` and `run_episodes` |
| `δ_discard` | `discard/solve.Gap` | points a hand |
| `δ_peg` | `pegging/exploit.py` | belief best response |
| the pegging rules, compiled | `pegging/kernel.py` | eight kernels; `pack`, `probe` and `score_lay` are what a tail walk needs, so **the frozen tail policy needs no second implementation** |

**`peg_ev` is the wire, and its socket has never been plugged in.** `by_keep.peg_ev`'s own docstring
records it: "what `discard/solve.py` has always accepted and never been given -- it defaults to
zeros, which is exactly `solved+pegging`'s discard policy". Today the discard is priced believing
every keep pegs alike.

#### What has to be built

| # | deliverable | done when | LoE |
| --- | --- | --- | --- |
| V1 | public states after k lays, with the go | reproduces the prototype's count and admits every position dealt hands actually reach. **A go can happen inside a four-lay window** -- 11.5% of hands, 4.1% finishing 3-1 rather than 2-2 -- so strict alternation is wrong here even though it is right for two plies | **1-2 d** |
| V2 | tail-value table and its compiled builder | 490M reachable cells of 1.17B gross, 1.96 GB, built in **35 s**; agrees with an interpreted walk cell for cell on a sample weighted toward go states | **2-3 d** |
| V3 | the 4-ply head solve | frozen-strategy root value reproduces the served model's own figure exactly -- that one number exercises the go masks, the chance gathers and the leaf reads at once | **3-4 d** |
| V4 | compiled head pass | **Built.** Exact against `head.py` on the value pass and both best responses. **Worth 2.4x, or 3.0x at single precision -- not the 8x predicted here.** That estimate came from the head running at 88M matrix cells a second against numpy's ~1000M ceiling, which averages over a tree whose thousands of small nodes carry the dispatch while its large ones were already at bandwidth *inside numpy*. A scalar loop does not beat SIMD on a three-million-element array. The remaining win is bytes moved, not calls avoided: `float32` halves what a tree holds for an error of 1e-7 | **2-3 d** |
| V5 | `peg_ev` from the solved head | `(1820, 2)`, the shape `by_keep.peg_ev` already returns. The root value matrix is already `[pone keep, dealer keep]` of the differential, so this is a weighted row mean and a negated column mean | **0.5 d** |
| V6 | the three-stage loop and its stopping rule | one round runs end to end and both gaps are reported together (see I6) | **1-2 d** |
| V7 | the solved head as a served `Policy` | **Built.** Plies 1-4 from the head, the rest from the trained table. `said_go` is inferred from who laid last; `laid` is accumulated **in play order, because that is how the tree keys it**, and checked against both seats' public card counts, falling back rather than keying on a record it knows is short. A test asserts it never reads the other seat's cards. In-window coverage **98.4%** | **1 d** |

**About eleven to sixteen focused days.** V1 to V3 are ports of prototype code that is already
validated; V4 is the genuinely new piece.

#### Built, and what it measured

V1, V2, V3, V5 and V6 are in `version_4/src/pegging/{window,tail,tail_table,head}.py` and
`version_4/src/outer.py`, with 48 tests. The validating figure landed: with the served strategy in
place the head's root value is **-1.1732** and its exploitability **0.3590**, reproducing the
prototype to four decimals from an implementation that shares no code with it.

Five rounds of the loop, tabular model held fixed, a hundred regret-matching passes a round:

| round | `δ_discard` | window frozen -> solved | value | `peg_ev` moved | worst keep |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.00121 | 0.3578 -> 0.0376 | -1.2485 | 1.29433 | 4.1535 |
| 1 | 0.00124 | 0.3962 -> 0.0387 | -1.3066 | 0.16042 | 1.8826 |
| 2 | 0.00124 | 0.3829 -> 0.0382 | -1.3167 | 0.03032 | 1.9907 |
| 3 | 0.00125 | 0.3839 -> 0.0385 | -1.3057 | 0.01488 | 1.9907 |
| 4 | 0.00124 | 0.3837 -> 0.0383 | -1.3110 | **0.00931** | 1.9799 |

**The loop converges.** Movement falls monotonically and by about 0.6x a round once past the first,
so the 1e-3 tolerance is eight to ten rounds out at roughly 500 seconds each. `δ_discard` sits at
0.0012 throughout, inside M4's acceptance of 0.005, and the solved window is flat at 0.038.

**`peg_ev` is not a small correction.** It spans about four points across keeps, against a
`δ_discard` of 0.001 -- so the discard has been choosing between throws whose play values differ by
more than the entire gap the discard solver was closing.

**Two things this run does not show.** The tabular model was held fixed, and the frozen window gap
*rose* over the rounds -- 0.3578 to 0.384 -- because the served table was trained against keeps the
discard has since moved away from. That is the mismatch stage two exists to remove, so a converging
two-stage loop is not evidence that the three-stage one converges. And every figure here is §4.5's
third row; none of it has been near a ladder.

#### V4 and V7, and what serving the head cost

All seven are built, across `head_kernel.py` and `head_serving.py`; the suite is 735 passing.

**Serving the head is where the work was, and both defects were silent.** A solved policy has to be
handed a `PlayState`, which carries none of `said_go`, `fresh` or `laid`, and getting the
reconstruction wrong does not raise -- it finds no node, falls back to the served table, and reports
a ladder number for a rung that was mostly not the thing being tested.

* **`laid` is keyed in play order, and was being sorted.** `head.build` extends a seat's record as
  `laid[turn] + (rank,)` because `window.Route` keeps it that way for `blocked` to index into. A
  sorted key therefore matches every node whose cards went down ascending and finds *nothing* for
  the rest. It cost **7.3% of in-window decisions**, all of them at ply four, and every one of them
  looked like a legitimate decline.
* **The window boundary was being read off the reconstruction.** How many cards are down follows
  from one's own hand and the *size* of the opponent's -- both public -- so deciding it from the
  accumulated record files a whole hand's late decisions as reconstruction failures. Three cards
  reach thirty at most, so a thirty-one can only reset the series *after* the window closes: 2,415
  of 2,588 short records were past ply four and had nothing to do with the accumulation.

In-window coverage went **74.2% to 98.4%**, with the unkeyed share falling to exactly zero.

**The residual 1.6% is an interface limit, not a bug.** A `Player` is asked only on its own turns,
so cards laid while it sits on a go are seen only through the next `state.series` it is shown -- and
a double go closing the series before the fourth card erases them first. Those decisions are
genuinely unobservable through the protocol as it stands; the reconstruction detects them against
the public card counts and declines rather than guessing. Closing them would mean widening the
driver contract with a lay-observation hook alongside `Observer`, which is not worth doing for 1.6%.

#### On the ladder

Direct mirrored series against the three rungs that matter, the field anchored on `random` as
always. `solved-opening` tops the fitted field at **777**, but the fit is not the claim -- the top
four sit inside 15 Elo of each other, and these are the head-to-heads:

| opponent | pairs | W-S-L | edge | LOS |
| --- | --- | --- | --- | --- |
| `solved+pegging` | 2,000 | 158-1735-107 | +0.025 | **0.9991** |
| `pegging-aware` | 2,000 | 227-1598-175 | +0.026 | **0.9953** |
| `late-win-rate-12` | 8,000 | 738-6534-728 | +0.001 | 0.6030 |

**Solving the opening beats the model it was built on, and does not beat the best rung there is.**
Against `solved+pegging` -- the same discard and the same tabular tail, differing only in that plies
one to four come from the solve -- the gain is +0.025 at LOS 0.999 (+0.030 at 8,000 pairs). That is
the clean comparison, because it holds everything else fixed. Against `late-win-rate-12` it is a tie.

**Crossing it with the discard experiment is the strongest rung the project has**, at +0.057 over
`solved+pegging` against +0.030 and +0.031 for the two single changes. **§8.1.4 is where that lives**
-- the 2x2, its error bars, the artifact and the one thing it does not control -- because it is a
ladder result about two axes and only one of them is this section's.

**A matchup can resolve downward, and this one did.** At 2,000 pairs `late-win-rate-12` read +0.015
with LOS 0.93 and §11.3 sized it at 2,606 pairs; at 8,000 it reads +0.001 and wants 317,307. The
sizing rule was right that 2,000 was not enough -- but "not enough" is not a direction, and the
first run of this ladder reported an ordering that four of its matchups could not support. Nothing
here should be quoted from a series that has not met its own pair count.

**And this is §4.5's second row finally agreeing with the third.** The window's exploitability falls
0.359 to 0.020, `δ_discard` sits at 0.0012, and the ladder now shows a resolved gain over the model
those numbers were measured against -- which is exactly what v3 §11.1.6 failed to do.

#### Three things to settle before starting

**The tail table is inside the loop, not before it.** It freezes plies 5-8 to the tabular model, and
that model moves every round. At 35 s compiled it is not the bottleneck, but it is a per-round cost
and V2 has to be written as such.

**Both gaps have to be added up the same way every round, and neither is the headline.**
`Gap.stale` and `exploit`'s `δ_peg` are separate instruments in the same unit; M9 already names both
acceptance figures. Fix the aggregation before the first round or the rounds will not be comparable.
And §4.5's warning stands: a fall in `δ` is row three, the ladder is row two, and v3 §11.1.6 is the
case where they disagreed.

**The instrument moves with the model.** `δ_peg` is measured against the keep distribution that
round's own discard produced, so a fall between rounds is not by itself an improvement -- the game
being measured changed too. `peg_ev` movement is the honest convergence signal.

#### What this does *not* do

It stays inside §5's score-free design. Making the opening `W`-aware is §14.1, whose cost is
recorded there and whose feasibility turns on a leaf that carries a distribution over `(Δ_h, Δ_v)`
rather than a per-score scalar -- 226 GB an anti-diagonal otherwise. Nothing here commits to that.

### 18.6 Solving for win probability at every score

§18.5's loop with one thing changed: the objective. Discard, plies 1-4 and plies 5-8 optimise
**`W`** instead of the pegging differential, and the loop runs once per hand-boundary state, walked
in **descending `s_h + s_v`**.

**The order is the design, not a scheduling detail.** Every hand awards at least one point (§5.3),
so `s_h + s_v` strictly increases and `lattice/state.by_total(descending=True)` already walks the
lattice in an order where every successor is solved before it is read. Two things follow, and both
are what make this tractable at all:

* **the leaf values are constants.** Nothing has to *model* `W` at the hand boundary -- it is looked
  up, exactly, from states already done. §14.1's whole difficulty was storing `W`-valued leaves; in
  this order there is nothing to store, because the values are consumed as they are produced;
* **`W` becomes policy-consistent.** `sweep.py` induces `W` through **one unconditioned kernel `K`**
  measured under `solved+pegging`. Here each state's own solved policy produces its own hand-outcome
  kernel, so `W(S) = Σ K_S · W(S')` is computed as the sweep passes through. The current `W` is the
  value of a policy this project has already beaten twice (§8.1.4); this one is the value of the
  policy being built.

#### What the audit found

| | verdict |
| --- | --- |
| `lattice/state.by_total(descending=True)` | ports unchanged -- it is already this sweep order |
| `pegging/window.py` | ports unchanged -- structural, carries no values |
| `pegging/head_kernel.py` | mechanics port; `W` is zero-sum (`W_pone + W_dealer = 1`) so the existing sign handling is correct as written |
| `discard/win_values._walk` | the existing points-to-`W` bridge, phase by phase in rules order |
| **every value in `head.py` and `tail.py`** | **blocks.** `values.append(child + signed)` and `value += chance * (signed + rest)` are a scalar differential composing by addition. `W` is neither additive in points nor a function of the differential |
| **the starter and the show** | **blocks.** `grep` finds neither anywhere in `head.py`, `tail.py` or `window.py`. The play is valued in isolation and bridged to a hand outcome statistically, downstream. Sound under EV because points add; not under `W` |

Three measurements decide the shape, and two of them removed obstacles §14.1 had assumed:

* **carrying the running score is free.** 54,305 path arrivals over 42,545 head nodes, and **zero**
  nodes reachable with two different accumulated `(pone, dealer)` point pairs. The node key already
  determines it, so the tree does not refine;
* **a tail cell is nearly deterministic** -- mean **1.04** distinct outcomes, p99 2, max 4 -- because
  both holdings are known inside the subgame and a frozen greedy policy branches only on ties. So
  the cell can carry the **outcome pair** rather than a differential, and it stays score-free and
  built once. **§14.1's 226 GB objection was to storing `W` at the cell and does not apply to this
  construction.** (An earlier draft of this entry said the pair was *smaller* than today at about
  980 MB. W3 measured it: the pair is the existing differential plus a **490 MB** companion, so
  2.45 GB in total -- a quarter more, not half as much);
* **the prize is real.** `W(W-optimal lay) - W(points-optimal lay)`, over the belief prior, inside
  `rem <= 12`: **+0.00493 ± 0.00134** at the opening lead and **+0.00583 ± 0.00115** mid-hand, both
  occupancy-weighted. Per decision that is about half the discard's 0.0105, but there are 24.77 lay
  decisions a game against 8.98 throws, so the identity predicts **+0.0147 ± 0.0025** -- larger than
  the discard's own +0.0099, which the ladder realised as +0.0074. The points model picks the
  `W`-best lay only 30-56% of the time against a 25-33% chance rate, and the spread of `W` across the
  lays of one hand reaches 0.44 near the target.

**Measured uniformly over the band it reads +0.0013, and that is the trap.** `gate.py` records the
same thing for discards -- a uniform grid under-resolved by five times because the occupancy and the
opportunity concentrate in the same corner. The uniform number was collected first here too, and it
would have killed the entry.

#### What has to be built

| # | deliverable | done when | LoE |
| --- | --- | --- | --- |
| W1 | rounds-to-tolerance along a warm-started chain | **Done** (iterations, not outer rounds -- the term that dominates and the one §14.1 measured). Warm is worth 1.9x at a restart interval of four, not the 5x assumed. See below | **1-2 d** |
| W2 | **the donor rule, and where cold beats warm** | **Done.** `pegging/warm.py`, twelve tests. The crossover is at three to five links and `k`, not `theta`, is the control. See below | **2-3 d** |
| W3 | the tail table valued as an outcome **pair** | **Done.** `tail.spread`/`pair`/`split`, `tail_table.build(totalling=True)`, ten tests. Agrees with the interpreted walk, and the collapse to `pone - dealer` is exact **by construction**. See below | **2 d** |
| W4 | the hand boundary, valued | **Done.** `win_values.walk_joint`, `_award_joint`, `_shows` and `boundary`, thirteen new tests. Checked against an exhaustive enumeration with a **dependent** joint, not only against the marginal form. See below | **2-3 d** |
| W5 | the `W`-valued head solve at one state | **Done.** `pegging/win_head.py`, ten tests. An affine `W` reproduces the EV solve to 1e-9, strategies node for node. See below | **3-4 d** |
| W6 | the discard stage against `W` | **Done.** `win_head.per_keep` and `crib_curve`: a keep's value comes off the solved head rather than off `by_keep`'s sampled play, and the crib basis makes every throw a dot product. Fourteen tests. See below | **2 d** |
| W7 | the per-state loop, and the chain | **Done.** `pegging/win_outer.py`, nine tests. One board converges in **eight rounds** at 165 s a round — but only with fictitious play; simultaneous best response does not converge at all. See below | **2 d** |
| W8 | the sweep driver | **Built, with parallelism.** `pegging/win_sweep.py`, thirteen tests: the order, the recording, the resume, the invariants, and that workers give the serial answers exactly. The corner is unblocked by the ordering table below. **Memory caps it at three workers, not ten** -- see below -- and it has still not been run over a complete band | **2-3 d** |
| W9 | storage, and the served rung | **Done.** `pegging/win_shelf.py` (23 tests), the shelf wired through `win_sweep` (15), and `driver.play_game(start=...)` (17) -- suite at **842 passing**. Stored **flat `uint8`, not delta-encoded** -- §14.1's premise holds and its conclusion does not, see below. At the three corner boards the rung is worth **+0.098** win rate over `solved-opening+late-win-rate-12`, splitting +0.056 opening and +0.040 discard. The corner itself is solved but **not converged at eight rounds**, which raises the band's cost estimate from 2.7 to about 11 days. See below | **3 d** |

**About nineteen to twenty-four focused days**, plus compute. W1 and W2 are three to five days
between them and gate the **extension** past `rem <= 12`, not the first tier -- see W2 below, where
the restart interval turns out to be one inside the band. Tier one starts at W3.

#### W2: which state to warm-start from, and when not to

W1 asks whether warm-starting pays. It does not say **which** solved state to start from, and the
answer is not obvious, because a warm start can end up at a *worse* equilibrium rather than merely
taking longer to reach a good one. §14.1 names the mechanism and does not model it: the warm run
inherits strategy sums accumulated against the **old** leaves, and a CFR average strategy is those
sums. Stale mass in the average is a bias, and bias does not anneal away with more iterations the
way a bad initial iterate does.

So there is a crossover, and finding it is a deliverable rather than a tuning detail.

**Three donors are available for a target `S`, and they are not equally close.**

| donor | move | note |
| --- | --- | --- |
| along the anti-diagonal | `(s_h ± 1, s_v ∓ 1)` | the chain's own predecessor. **Two points of score difference**, not one -- a bigger perturbation than the adjacency suggests |
| from the diagonal above | `(s_h + 1, s_v)` or `(s_h, s_v + 1)` | one point, and already solved, since its total is larger |
| the same score, other seat | `(s_h, s_v, other)` | same total, so independent and available, but the seat swap changes who leads |
| none | cold | the reference, and the fallback |

**The distance that matters is leaf distance, not score distance**, and it is computable *before*
solving because the successor `W` values are already known. A candidate donor's distance is the
kernel-weighted change in the values the solve will see -- `Σ K · |W_target(S') - W_donor(S')|` --
which is the same currency §14.1's warm-start experiment was already denominated in, where "a one
percent leaf shift stood in for a one-point move". The rule is then: among solved candidates take
the minimum-distance donor, and go cold when even that exceeds a threshold `θ`.

**What has to be measured, and the metric is quality rather than speed.**

* **the single-hop crossover.** For a set of target states, a long cold solve gives the reference
  equilibrium; then solve warm from donors at a spread of leaf distances under a *fixed* budget and
  compare **exploitability**, not iteration count. `θ` is where warm-at-budget stops beating
  cold-at-budget;
* **three arms, to separate the two effects.** Warm regrets *and* averages; warm regrets with the
  averages reset; cold. If the middle arm matches the first, the bias is not biting and `θ` can be
  loose. If it matches cold, the whole warm-start lever is worth only its regret half;
* **chain length, which is the real risk.** Each link along a diagonal is adjacent by construction,
  so single-hop distance is small everywhere -- but there are up to 122 links, and the bias
  compounds. Exploitability has to be measured *as a function of position along the chain*. If it
  degrades, the design parameter is a **restart interval `k`**: go cold every `k` links and eat the
  5x on those.

**`k` is graded by state, not constant, and inside `rem <= 12` it is one.** `gate.BANDS` already
does this for the measurement grid -- every tenth point early, every point over the last eleven --
for exactly the reason that applies here: the opportunity is not spread evenly, so neither should
the budget be. The last dozen points are where `epsilon` swings from nothing to 0.10 while being
flat at zero over the other hundred (§6.2.1), where the lay gap measured `+0.005` a decision, and
where 10.5% of the occupancy sits in **5,954 states**. That is a small enough set to solve **cold
throughout** -- and buying certainty there is worth more than the compute, because a stale average
strategy in the band that decides games is precisely the error that would be invisible in `delta`
and fatal on the ladder.

So the warm-start lever is not a tier-one concern at all. It becomes the mechanism for **extending
past the band**, where the per-state prize is small, where approximation is cheap, and where the
23,328 remaining states make 5x the difference between a run and no run.

**That reorders the schedule.** W1 and W2 stop gating the first tier and gate the extension
instead; tier one starts at W3 and needs no warm-start machinery. It also removes the compounding
risk from the band that ships first -- there is no chain there to compound along.

#### W1 and W2, measured

Built in `pegging/warm.py` with twelve tests. The head is score-free, so there is nothing to chain
along until the leaves carry `W`; the module supplies the surrogate those two measurements need,
exact in the head's own accumulated point pair and splitting only the frozen tail's differential by
sign. Two chains of eight links, both inside the band, each link solved cold as its own reference
and warm from the previous **warm** link so the chain compounds the way a sweep would.

**Exploitability at a fixed fifty-iteration budget, as a ratio to solving that link cold:**

| link | anti-diagonal `both` | `regrets` | descending `both` | `regrets` |
| --- | --- | --- | --- | --- |
| 1 | 0.65x | 0.48x | 0.72x | 0.59x |
| 2 | 0.69x | 0.56x | 0.86x | 0.69x |
| 3 | 0.83x | 0.63x | **1.09x** | 0.81x |
| 4 | **1.22x** | 0.87x | 1.39x | 0.93x |
| 5 | 1.77x | **1.23x** | 1.72x | **1.15x** |
| 6 | 2.27x | 1.46x | 1.98x | 1.28x |
| 7 | 2.77x | 1.80x | 2.16x | 1.42x |

**A warm start crosses over, and then keeps getting worse.** It wins clearly for two links and by
the seventh a warm solve is **2.2 to 2.8x more exploitable than simply starting cold**. That is not
slower convergence, it is a worse answer at the same budget, and it is the failure this deliverable
existed to catch.

**Discarding the donor's strategy sums roughly halves the degradation.** The `regrets` arm keeps the
donor's regrets and zeroes its averages; it crosses over at link five rather than three and ends the
chain at 1.4-1.8x instead of 2.2-2.8x. §14.1 named that mechanism -- a CFR average *is* its
accumulated sums, so sums accumulated against the old leaves are a bias -- and this is it measured.
Bias does not anneal away, which is why the metric had to be exploitability and not iteration count.

**`k` is the control, and `theta` is not.** Two results say so. The chain's own single-hop distances
barely move (0.058 to 0.105) while quality degrades monotonically, so what accumulates is history,
not distance. And distance does not order the outcomes: a donor at 0.1047 gives **0.73x** while one
at 0.1115 gives **3.88x**. The score-free weight histogram is cheap enough to rank donors and is
**not** sufficient to decide whether to use one.

**The chain's natural direction is the worst donor available.** From `(110, 110)`, the diagonal
above measures 0.0185 and 0.0862 while the anti-diagonal step -- the chain §14.1 proposed -- measures
0.1047 and 0.1019. A step along the anti-diagonal moves the score difference by two.

**And §14.1's 5x is not reproduced.** Counting iterations for a warm link to reach what cold reaches
in fifty: 25, 5, 25 for the first three links, then never. At a restart interval of four that is
`50 + 25 + 5 + 25 = 105` iterations for four links against 200 cold -- **1.9x, not 5x**. So the
extension past the band costs about `1,070` core-hours a round rather than 407: **4.5 days on ten
cores per round**, and §14.1's "about 1.5 days" for the whole lattice was optimistic by roughly
three.

**What W1 did not measure.** Rounds of the *outer* loop, which needs the discard stage against `W`
(W6). Everything above is iterations within one head solve -- which is the term that dominates the
cost, and the term §14.1's own warm-start table was denominated in.

**And it costs what it costs.** Cold throughout the band, at the measured 500 s a round (§18.5's
loop, including the discard stage) and the 2,977 games §18.7 reduces it to, is **413 core-hours a
round -- 1.7 days on ten cores**, so about 5 days at `R = 3`. That is roughly 4x the warm figure
quoted above, and the levers on it are the band and the iteration budget rather than the warm start:
`rem <= 8` is 2,097 games and 3.6 days at `R = 3`, and §18.5 measured the window gap at 0.0376 after
100 iterations against 0.0199 after 200, so half the budget is defensible if the schedule needs it.

#### W3, measured

A `float32` differential is `E[a] - E[b]`, and the built table **is** that number: measured against
the interpreted walk over 7,500 cells, `|(E[a] - E[b]) - stored| = 0.00e+00`. So the pair does not
need a new table, only a companion holding `E[a] + E[b]`, and `(total ± differential) / 2` recovers
it. Three things follow that a single array of pairs would not have given:

* **the differential artifact is untouched**, so every EV caller is unaffected and nothing had to be
  rebuilt or revalidated;
* **the identity that checks the companion is exact rather than approximate.** `pone - dealer`
  returns the differential array whatever precision the total is held at, because the quantisation
  lands entirely in their *sum*. The check is free and it is not a tolerance;
* **the companion packs to a byte.** Totals run 1 to 29 points a hand, so `uint8` at eighth-point
  resolution is **490 MB** against 1.96 GB at `float32`, for a worst cell error of 0.042 -- against
  a consumer that rounds the pair to index an integer `W` grid and would need 0.5 to change an
  answer.

Built in **62 s**, the same order as the differential's 34 s and still not the bottleneck. The
recovered pair is legal everywhere: the pone takes 0 to 20 points and the dealer 1 to 21, and no
cell has either seat negative. **4.39% of cells are non-integral**, which is the mixing the 1.04
figure predicted, and it is exactly where the stated approximation lives — a `W` leaf wants
`E[W(a, b)]` and the pair gives it `W(E[a], E[b])`.

#### W4, measured

Three pieces, in `discard/win_values.py` so the award order stays in one module.

**`walk_joint` takes the play as a joint.** `_award_play` multiplies two marginals, which asserts
that what the hero pegs and what the villain pegs are independent — they are not, they come out of
the same eight cards, and a solver computes the joint directly. Handing the joint form an outer
product reproduces the marginal walk to 1e-12, which pins the two together; and it is separately
checked against an **exhaustive enumeration with a correlated joint**, which a product-only check
could not have caught, since a form that silently re-factorised its argument would pass that one.

**`_shows` is extracted, so the award order has one copy.** The marginal walk, the joint walk and
the boundary table all run the same pone-show, dealer-show, crib sequence. The existing enumeration
tests pass unchanged across that refactor, which is what says the extraction was faithful.

**`boundary` is §18.7's factorisation, and it is now measured rather than estimated.** `G[a, b]` is
the hero's win probability having banked `(a, b)` when the play ends — exactly what a `W`-valued
leaf reads, since the head and tail carry that pair (W3) and everything after the play is the same
for every leaf of one hand. Built by pulling the value **backwards** through the shows, so it costs
a few grid passes instead of one forward walk per cell:

| score | grid | backward, whole table | forward, per cell x cells | |
| --- | --- | --- | --- | --- |
| (110, 110) | 11 x 11 | 0.010 ms | 0.2 ms | 19x |
| (100, 104) | 21 x 17 | 0.028 ms | 1.1 ms | 39x |
| (60, 60) | 61 x 61 | 0.264 ms | 34.7 ms | 132x |
| (0, 0) | 121 x 121 | 1.016 ms | 406.3 ms | 400x |

**The win is smallest exactly where the band is**, because near the target the grid has collapsed to
a few rows and there is little left to amortise. That is the right direction: 0.01 ms a state inside
`rem <= 12` means the boundary table is not a cost at all there, and a leaf read becomes an index
into an 11 x 11 array. §18.7's "tens of flops a cell against a walk's thousands" was the right shape
and the wrong reason — the saving comes from the grid shrinking, not from the arithmetic per cell.

#### W5, measured

`pegging/win_head.py` assembles W3's pair, W4's boundary and §18.5's tree: a leaf reads
`G[a, b]`, the action points are zeroed because the leaf already accounts for them, and the
existing solver is untouched — `W` is zero-sum, so the pone maximising it and the dealer minimising
it is the sign convention `head_kernel` already had for a differential.

**The validating check is exact, and making it exact was worth more than the check.** Handing the
solve a `G` that is affine in the differential turns the leaf back into the total point
differential, so it must reproduce §18.5's answer. The first attempt missed by 4.5e-4 and the
temptation was to widen the tolerance; the cause was that the pair was being forced through an
integer grid before the comparison. `revalue` now takes a callable as well as a table, so an affine
objective reads the exact fractional pair — and the check passes at **1e-9, with the averaged
strategies matching node for node**. A tolerance would have hidden any error of that size forever.

**Rounding belongs at the index, not in the map.** An earlier draft rounded the pair as it was
built and matched the parity of the two halves so the differential survived. That was polish on an
approximation that is already coarser — the leaf a `W` solve wants is `E[W(a, b)]` and the pair
gives it `W(E[a], E[b])` — so it is gone. `pairs` is exact in floats and `revalue` rounds in one
visible line, because a *table* is what needs whole points.

**A weighting trap, and the invariant that catches it.** `by_keep.seen` runs from 64 to 19,357
across the 1,820 keep classes because the sampler stratifies for coverage (§10.3). Used as a
population weight it over-counts rare keeps by two orders of magnitude, and it fails *quietly*:
`PHASE_OWN_SHOW` is conditioned on holding a keep while `PHASE_FOE_SHOW` is marginal over every
opponent, so a mis-weighted average pulls one down and leaves the other untouched. It read the
pone's show as **4.77 points against the opponent's 8.07**, and `W(110, 110, pone)` as 0.2159 where
the sweep says 0.4548. `head.served_keeps()` is the right weight; with it the two shows read 7.75
and 8.06 and the walk lands at 0.4858. The test is the invariant rather than the number: both are
"a random player's show", so their means must agree.

**The first solve.** At `(110, 110)`, with the marginal `G`:

| | `W` to the pone | exploitability |
| --- | --- | --- |
| frozen (the served model) | 0.4220 | 0.0588 |
| solved, 50 iterations, 76 s | 0.3998 | **0.0049** |

92% of the gap closed, the same shape as §18.5's EV result. The frozen value sits near the sweep's
0.4548, and the difference is the approximations named below rather than an error.

**What is still coarse: `G` does not depend on what is held.** The shows are marginalised over
keeps, where the head knows both keeps exactly through its chance block. Closing that is §18.7's
factorisation, and it is a per-dealer-keep table plus a dot product a cell rather than a new idea —
`_before_one` and `boundary` are already the pieces. It is the next increment, and it belongs with
W6 rather than after it, because the discard stage reads the same tables.

#### W6, measured

The discard needs a keep priced in `W` **and** a throw priced in `W`, and those are different
questions: a keep decides the play, a throw decides the crib. The solve answers the first and the
crib answers the second, so the deliverable is how to get both out of one tree.

**A keep's value comes off the root value matrix.** At depth zero a holding *is* a keep, so the root
block is `[pone keep, dealer keep]` of whatever the leaves are valued in — `W`, here. Marginalising
the opponent with the deal's own weights turns it into a per-keep number, which is §18.5's `peg_ev`
reduction in kernel form and needs no new pass.

**The crib is handled by linearity rather than by re-solving.** `boundary` is linear in the crib's
distribution, so solving against a **point mass at each possible crib score** gives a basis, and any
throw is then a dot product against it:

    W(keep, throw)  =  sum over c of  crib[throw][c] * curve[c, keep, seat]

That is one tree walk per crib score — a few dozen — against 1,820 throw classes, built once per
board and shared by every discard decision there. The test recombines the basis against a mixed crib
and checks it reproduces solving that board directly: **1e-9**. If the basis were not a basis, every
throw priced from it would be wrong in the same invisible way.

#### A reach bug, found on the way and fixed

The first attempt at W6 extracted the play's joint distribution per keep, on the standard reading
that a leaf cell's mass is the deal's chance times each seat's own reach. Summed over the tree that
came to **1.062, not 1** — exactly at depth four, with depths one to three conserving to 1.000000.

**The cause.** A stuck seat says go and the other seat is asked next, so all of the blocked mass
belongs to `pass_to`; if that seat is stuck too, it is `pass_to` that resets. But `head.build` also
gives the first node a direct `reset_to`, and because a reset drops the series that edge lands on
the **same node** `pass_to` would have reset to — 840 depth-three nodes carry two parents for that
reason. `head_kernel`'s forward pass was sending the blocked mass down both, so the same reach
arrived twice. Traced on a hand of eight ten-value cards, where a go inside four plies is forced, it
read exactly **2x** on every post-reset leaf.

**Why it survived.** Two independent reasons, and both are worth knowing.

* **The value pass selects where the reach accumulates.** A value at the first node is *either* the
  pass value or the reset value depending on whether the other seat can act, and the shortcut
  carries the same number, so the split is right there. Summing is only wrong for a mass. Every one
  of §18.5's validating figures was exact throughout — value `-1.173207`, exploitability `0.358959`,
  pone `0.110603`, dealer `0.248356`;
* **it is a uniform factor on one node's reach, and regret matching normalises.** All of a node's
  actions are scaled together, so the strategy it produces is unchanged. A 200-iteration solve reads
  **exploitability 0.0199 and value -1.2563 either way, to four decimals.**

So it was invisible to the model and fatal only to a caller treating reach as a probability. Two
tests now do exactly that: the leaf mass over the whole tree must be 1, and one forced-go deal is
walked by hand and compared against the reach product, sharing no code with the kernel.

**Two hypotheses were wrong before the right one.** That no node is reached by more than one kind of
edge — true, and irrelevant, because the two arrivals are both resets. And that the two reset
parents differ in their closed series, which a discriminator would separate — false: the second
parent *is* the first one's `pass_to`, and they share a series, so keeping them apart changed
nothing. Tracing a single deal is what settled it, after reasoning about the code twice failed to.

W6 itself does not depend on the fix: every number above comes off the value pass. But the fix makes
the cheap route available for W7 — one pass and a scatter, against the crib basis's few dozen tree
walks.

#### W7, measured

`win_outer.solve_board` closes the cycle at one board: keep joint, head solved against `W`, crib
basis, discard re-chosen, round again. At `(110, 110)` with 40 CFR iterations and a 24-point crib
basis:

| round | `W` to the pone | window | values moved | response gap |
| --- | --- | --- | --- | --- |
| 0 | 0.3999 | 0.0588 -> 0.0060 | -- | 0.399 |
| 1 | 0.4083 | 0.0738 -> 0.0065 | 0.08649 | 0.326 |
| 2 | 0.4091 | 0.0791 -> 0.0068 | 0.00813 | 0.243 |
| 4 | 0.4108 | 0.0845 -> 0.0069 | 0.00235 | 0.170 |
| 6 | 0.4118 | 0.0870 -> 0.0070 | 0.00106 | 0.136 |
| 7 | 0.4121 | 0.0878 -> 0.0071 | **0.00079** | 0.124 |

**It converges in eight rounds — and only because of the damping.** The first version answered both
seats' discards with a simultaneous best response, and it did not converge: keep movement went
1.539, 1.360, 1.295, 1.253, 1.271, 1.299 — flattening and then **rising**, at ratios 0.88, 0.95,
0.97, 1.01, 1.02. Averaging each round's response into the running distribution at `1/(t+2)` fixes
it. §6.1's discard solver damps for exactly this reason, and §18.5 records this project making and
undoing the same mistake once before; making it a third time is what the test now prevents.

**The stopping rule had to move from the distribution to the values.** Under damping the step shrinks
every round *on purpose*, so a distribution that stops moving may only mean the step got small —
§18.4's I6 in a new guise. What the next round consumes is what a keep is worth, so that is what is
watched. And it is genuine rather than an artifact of the step: the movement falls at ratios 0.50,
0.58, 0.65, 0.69, 0.74 against the step's own 0.75, 0.80, 0.83, 0.86, 0.88.

**The response gap is a rate check, not a stopping rule.** It decays like `1/t` — 0.399 to 0.124 —
which is fictitious play's expected rate, and it does **not** reach zero, because the equilibrium
discard is mixed and a best response to a mixture is not that mixture.

**`R = 8`, at the top of the range §18.6 sized.** But a round is 165 s rather than the 500 s
inherited from §18.5, so the band costs `2,977 x 8 x 165 s` = **1,092 core-hours, or 4.5 days on ten
cores** — close to §18.6's five-day figure, arrived at as cheaper rounds and more of them.

**`W` settles at 0.4121 where the sweep says 0.4548.** The difference is the approximations already
named — marginal shows and a marginal crib in `G`, independent play marginals inside `_award_play` —
plus the leaf values being bootstrapped from a sweep taken under `solved+pegging`. It is a level
offset to close, not a sign that the loop is wrong.

**And a third float32 underflow, in the same shape as the first two.** `per_keep` guarded a divide
with `np.maximum(rows, 1e-300)`, and `1e-300` underflows to **zero** in float32, so an undealt keep
divided nothing by nothing and returned NaN. `head.matching` had the identical line for the
identical reason (§18.5 V3). The guard has to *select* the divisor, never floor it, and that now has
a test of its own.

#### W8, and the boundary it found

The driver walks `by_total` descending, writes each board's value into both lattice entries §4.4
gives it, checkpoints every board, and resumes. `least` selects **complete diagonals** rather than a
prefix of the band, because the sweep's guarantee is that every successor is already solved and that
only holds if the whole diagonal above was finished.

**Solving the top corner first was the right call, and it stopped the sweep.** A point pair records
how much each seat scored in the play and **not which point landed first**, and near the target that
is the entire question. Two things follow.

*The head's share is fixable and now fixed.* `warm.accumulated` is the running score at every node
and the tree's nodes are the play order, so the first node where either total crosses is where the
hand ended -- and exactly one seat can have crossed there, since a lay awards to one seat. Cutting
the tree there is exact. It moved `(120, 120)` from **0.776 to 0.559**.

*The tail's share is not.* Plies 5-8 arrive as a pair with no order at all (W3), so a board still
undecided after four plies is decided by a guess. Measured against the induced surface:

| board | the pone needs, the dealer needs | solved | `sweep_w.npz` | gap |
| --- | --- | --- | --- | --- |
| (120, 120) | 1, 1 | 0.5594 | 0.3868 | **+0.173** |
| (119, 120) | 2, 1 | 0.3848 | 0.2983 | +0.087 |
| (117, 118) | 4, 3 | 0.4388 | 0.4334 | **+0.005** |

**The construction is sound from about three points out and unusable inside two.** At `(120, 120)`
**71.9% of the leaf mass has both seats crossing**, so the convention decides three-quarters of the
board; by `(117, 118)` the gap is 0.005, which is the same level offset the loop already shows at
`(110, 110)` and not a different problem.

**Built: the ordering companion.** `tail.schedule` walks a cell's awards **in rules order**, and
`crossing` reduces that to `f(1..4)` -- what the dealer held when the pone reached that many points.
The pone crossed first exactly when `f(needed) < what the dealer needed`, so four nibbles in a
`uint16` answer the whole question: **980 MB, built in 43 s**, checked cell for cell against the
interpreted walk. `REACH = 4` because that covers the corner and fits a word; past it the old
convention stands and is named.

Its effect on the corner, against `sweep_w.npz`:

| board | as first built | + head crossings absorbed | + the ordering table |
| --- | --- | --- | --- |
| (120, 120) | 0.7762 | 0.5594 | **0.4110** |
| (119, 120) | -- | 0.3848 | 0.3454 |
| (117, 118) | -- | 0.4388 | 0.3937 |

against 0.3868, 0.2983 and 0.4334. The extreme corner improves by an order of magnitude -- `+0.173`
to `+0.024` -- which is what the table was for.

**But the comparison it is being read against is not ground truth, and that matters more than the
table.** `sweep_w.npz` is `W` under **`solved+pegging`**, induced through one unconditioned kernel.
This solve is a different and better policy, so it is *supposed* to disagree — and at `(110, 110)`,
where both seats need eleven and the ordering barely arises, the loop already sits **-0.043** from
the artifact. So a residual of a few hundredths says nothing about correctness either way, and
`(117, 118)`'s earlier `+0.005` was not accuracy but two errors cancelling: a convention biased
toward the pone against a construction biased the other way.

#### The oracle, and what it caught

`mini_pegging` shrinks the *pegging* until it can be solved outright (§7.4), and the same idea
answers this -- but it parameterises the play only, with no discard, show, crib or lattice, so a
mini `W` would mean parameterising the whole `win_*` stack. There is a sharper check available
without that, and it is exact where it applies.

**At a score where every hand ends the game, a deal's `W` is 0 or 1 and `rules/hand.py` says which.**
No lattice, no artifact, no shared valuation. So the model's value under a **frozen** strategy can be
put beside that same frozen strategy played through the engine:

| | `W` to the pone at `(120, 120)` |
| --- | --- |
| the model, heels folded into the boundary | 0.4109 |
| the model, heels awarded before the play | **0.3795** |
| `rules/hand.py`, 40,000 hands | 0.3871 ± 0.0048 |
| `sweep_w.npz` | 0.3868 |

**Two things fall out, and the second corrects this section.** The model was five standard errors
out, and the cause was his heels: `grid` folds it into the boundary on the argument that it is
independent of the play, which is exact for the *value* and wrong about the *order*. Heels lands
first, so a dealer it carries over has already won -- and at `(120, 120)` the dealer needs one point,
so a jack ends the hand before a card is laid. Folding it afterwards let the pone win those hands in
the play instead. `evaluate` awards it where the rules do, at the cost of one extra value pass,
because the hand *with* heels **is** the hand at `(pone, dealer + 2)`. The error falls to -0.0075,
inside the oracle's own band.

And the artifact agrees with the engine to three decimals here, so the paragraph above claiming it
was not a fair reference **was wrong at this board**: `(117, 118)`'s `+0.005` was not two errors
cancelling, it was a board where the ordering hardly arises. Where the hand does *not* end the game
the caution still stands, but it cannot be assumed -- it has to be checked against the engine, which
is now cheap enough to keep as a test.

**The oracle is the check §7.4 asks for and the only one here that shares no code with the solver.**
It is a regression test, at 8,000 hands, in `test_win_head.py`.

#### Attacking the marginal shows, and what was actually wrong

**A general oracle first.** The corner check only works where a hand ends the game. Playing one hand
through the engine and reading the successor out of the same `win` the model reads generalises it to
any board: the lattice cancels, and what is compared is the model's **within-hand** valuation alone.
At `(110, 110)`, over 60,000 hands, the model read **-0.0367** against the engine -- eighteen
standard errors, and far larger than the corner's -0.0075. The engine agreed with `sweep_w.npz` to
0.002, so that artifact is a fair reference at these boards after all.

**Per-keep shows are worth a third of it.** The head knows both keeps through its chance block, so
the shows need never be marginalised: pull the value back through the crib, then through the
dealer's show *per dealer keep*, and the pone's show becomes a dot product a cell. Measured, that
moves `(110, 110)` from **0.4162 to 0.4283** against the engine's 0.4529 -- `-0.0367` to `-0.0246`.

**The rest is not the marginalising, and the diagnosis that looked obvious was wrong.** The
marginal read the pone's show as 7.81 where the engine plays 8.16, which looked like a weighting
error -- but weighting by the engine's own measured keep frequencies gives 7.805 (total variation
from `served_keeps()` is only 0.05), and `by_keep`'s per-keep shows are **exact to 0.006** against
enumerating every suit assignment and every starter. The table is right and the weight is right.

**What is left is the suit, and the discard selects on it.** A keep *class* is a rank multiset, so it
averages over suit assignments that a real discard does not choose uniformly: `SolvedDiscards` values
a flush, so a hand holding four of a suit is kept far more often than a uniform assignment would.

**Measured, and it is not a small effect.** A uniform assignment makes a flush `4/256 = 1.56%` of
distinct-ranked keeps; the played discard gets **7.00%** for the pone and 6.51% for the dealer,
computed exactly from `Nodes.keep_flush` against the served throw distribution, and 7.14%/6.42%
measured independently off the engine. A flush is worth **4.17 points** (8.384 against 4.212 over the
715 classes that can hold one), so the difference is a quarter of a point a hand.

And `by_keep`'s shows are the **uniform** conditional, confirmed to three decimals: as stored they
read 7.815 for the pone, an exact enumeration over uniform suit assignments reads 7.815, and the
engine plays 8.143. Enumerating the show distribution per `(keep class, flush)` and mixing at the
played rate reads **8.079** -- 80% of the gap, with the residual presumably nobs, which the discard
also selects on.

**The three valuations, against the engine oracle at `(110, 110)`:**

| the shows | `W` to the pone | against the engine |
| --- | --- | --- |
| marginal over keeps | 0.4162 | **-0.0367** (18 standard errors) |
| per keep, uniform suits | 0.4283 | -0.0246 |
| per keep, **conditioned on the flush** | **0.4470** | **-0.0059** (1.5 standard errors) |

against 0.4529 ± 0.0040.

**And the expensive half of that is not needed.** The per-keep conditioning and the flush
conditioning were measured apart: a *marginal* rebuilt from the exact per-flush distributions at the
played rate reads **0.4457**, which is 0.0013 from the per-keep version and a quarter of the
oracle's own band. Almost all of the gain is the flush, none of it needs a per-cell convolution, and
`grid` keeps returning one table -- so what shipped is the marginal, at no cost at all.

**Wiring it exposed a second error in the same function.** `marginal_phases` averaged `OWN_SHOW` and
`FOE_SHOW` **across seats**. `OWN_SHOW` is the hero's and the hero here is always the pone, so that
blended two seats which keep different cards -- the dealer throws to its own crib -- and erased a
real 0.15-point difference. Both are now per seat.

**The four phases, against the engine:**

| | model | engine |
| --- | --- | --- |
| the pone's show | 8.079 | 8.143 |
| the dealer's show | 7.929 | 7.977 |
| the crib | 4.759 | 4.760 |
| his heels | 0.153 | 0.153 |

and the production path now reads `-0.0072` at `(110, 110)`, against `-0.0367` before. Both boards
the oracle covers sit inside two standard errors. `resources/models/shows_by_flush.npz` is 43 KB and
holds both distributions and the played rate; it is built by exact enumeration, which is what
established that `by_keep`'s shows were the uniform conditional in the first place.

**Two of the errors on the way were mine, and both looked like findings.** A "representative hand"
built by giving each distinct rank suit index zero is four cards of one suit -- a flush -- which
made every keep's exact show read 4.11 high and looked briefly like a systematic bias in `by_keep`.
And the claim above that `sweep_w.npz` could not be trusted as a reference was itself untested: the
engine agrees with it. A reference is not disqualified by being derived; it is disqualified by
disagreeing with something that shares none of its assumptions, and that had not been checked.

#### One boundary everywhere

Wiring `evaluate` in left the objective split: the *value* awarded heels before the play, while the
*solve* and the *crib basis* still folded it into the boundary. So the strategy was optimised for one
game and reported against another, and the discard was ranked under a bias worth `+0.024` at
`(120, 120)` that the value no longer carried. Both now price the **no-heels** board, and `evaluate`
is the only place heels enters.

**The exact treatment would be two solves, and it is not worth it.** The starter is cut before any
card is laid, so each of the two boards is public and deserves its own strategy. Measured: solving
both and mixing differs from solving one and evaluating it on both by **0.0002** at `(110, 110)`,
and by **nothing** at `(120, 120)` — where `dealer + 2` is past the target, so the second board is a
certainty and costs no solve at all. Against a doubled solve cost and an oracle band of 0.004, one
solve. What is approximated is named in `win_head`'s note rather than left to be rediscovered.

#### Parallelism, and the ceiling it ran into

A diagonal shares out cleanly: no board on one anti-diagonal is a successor of another, because a
successor has a strictly larger total, so every board on a diagonal can read the same `W` and none
needs another's answer. Diagonals stay ordered. One pool serves the whole sweep rather than one a
diagonal, because a worker spends half a minute loading tables and there are 133 diagonals.
`workers=2` reproduces the serial values **exactly**, which is asserted rather than assumed --
parallelism here is a scheduling change and must not be a numerical one.

**The ceiling is memory, and it is two workers.** A worker peaks at **10.5 GB**: the three tail
arrays are memory-mapped and shared, and nothing else is -- its own tree, its own dense leaf blocks,
its own pair map, its own `Flat`, its own discard nodes. On 38 GB that is two against fourteen cores,
so **the speedup available here is about 2x, not 10x**. §18.6's `4.5 days on ten cores` for the band
is `22 days on two`.

**The dtypes came down and the answers did not move.** Every array is now carried at the width it was
computed at -- leaf blocks as `float32` and `uint16` rather than `float64` and `int64`, the pair map
as `float32`, and the chance blocks as `float32`, which alone is 516 million cells and 4.13 GB at
double precision against 2.07. The two tail tables are dropped once the `Flat` and the pair map have
taken what they need. Live arrays fall from **17.1 GB to 8.2 GB**, and:

| | before | after |
| --- | --- | --- |
| `head.value`, interpreted | -1.173207 | -1.173207 |
| kernel exploitability (pone, dealer) | 0.110603, 0.248356 | 0.110603, 0.248356 |
| solved at 50 iterations | 0.071027 | 0.071027 |
| the engine oracle at `(110, 110)` | -0.0072 | -0.0072 |
| the engine oracle at `(120, 120)` | -0.0095 | -0.0095 |

Six decimals on the EV path and four on the `W` path, which is as far as either is measured.

**What is left is the peak rather than the total**, and it is **deliberately left**. It falls during
setup, while the blocks, the pair map, the chance and the `Flat` are all alive together; freeing each
leaf block as the pair map consumes it is worth about another 1.6 GB and would buy back a third
worker. That is an optimisation for a construction that has proved itself, and this one has not run
a band yet -- the point of `rem <= 12` is to solve a small set of positions *explicitly* and see
whether the answer is worth having. Memory comes after that, if at all.

**And this number was wrong three times, each an undersampled peak.** 3.5 GB came from counting only
the memory-mapped arrays as private. 6.5 GB came from `resource.getrusage`, which does not see the
dense blocks. Then 8.95 and 6.96 came from sampling `ps` every five seconds, which walks past a peak
lasting a few -- so the dtype work appeared to *raise* the peak when it had halved the arrays. Two
sweeps were **OOM-killed with no traceback** on the strength of those figures. Sampling at 0.4 s gave
10.5, and summing `nbytes` gives the part that is not guesswork at all. `afford` now refuses an
overcommitted run before it starts.

#### W9, measured: storage, and the corner served

**§14.1's premise about storage is right and its conclusion is wrong.** The premise is that
neighbouring scores share a policy, and they do -- only **5.75%** of strategy cells differ between
adjacent boards, and **8.61%** from the score-free head. The conclusion drawn from that was to store
a board as a delta against its neighbour. Measured on a real solved board's 17,035,382 cells:

| one board's opening strategy | size |
| --- | --- |
| `float32`, compressed | 4.85 MB |
| `float16` delta against the score-free head | 3.49 MB |
| `int8` delta against the score-free head | 2.01 MB |
| **flat `uint8`, no reference at all** | **1.73 MB** |

The compressor already exploits the repetition the delta was meant to capture, and differencing
destroys it. So a board is stored on its own: no chains, no reference, **random access**, and 5.1 GB
for the 2,977 boards of `rem <= 12`. Measured on the three boards actually solved: **1.72 MB each**.
A probability held to 1/255 is wrong by at most 0.002, four orders below the band the oracle judges
the model to. §14.1's other idea -- four bits a decision, because most nodes are pure -- does not
survive contact either: **only 15% of rows put more than 0.999 on one action.** An averaged CFR
strategy is a mixture by construction.

**The corner solved, and what it is worth.** The complete top corner, every board at `total >= 239`:

| board | pone needs | dealer needs | `W`, 3 rounds | `W`, 8 rounds | wall clock, 8 rounds |
| --- | --- | --- | --- | --- | --- |
| (120, 120) | 1 | 1 | 0.3862 | **0.367348** | 990 s |
| (119, 120) | 2 | 1 | 0.3195 | **0.315369** | 990 s |
| (120, 119) | 1 | 2 | 0.4208 | **0.396038** | 990 s |

Monotone in both arguments as §5.3 requires (`monotone` reports zero violations, antisymmetry
2.07e-14 across the surface). **The corner is not converged, and the two columns are why it is
recorded that way.** All three boards stopped on the round cap rather than on the `1e-3` keep-movement
tolerance, at three rounds and again at eight, and `(120, 120)` moved 0.019 between them. W7 measured
a board settling in eight rounds; the corner does not, and the corner is where the win-rate objective
earns its keep.

That also retires a number this section previously reported. At three rounds `(120, 120)` read 0.3862
against **the rules engine's 0.3871**, an apparent 0.0009 agreement -- but the engine measures the
actual win rate of whatever strategy it is handed, so that figure describes the three-round policy
alone, and further convergence moved the value 0.019 the other way. **The eight-round strategies have
not been put to the oracle.** Until they are, there is no measured agreement between the corner solve
and the engine, and the earlier one should not be quoted as though there were.

**A ladder run cannot see three boards, and that is arithmetic rather than a matter of pair count.**
Propagating the measured kernel forward from nil-nil gives the exact hand-boundary occupancy: a game
passes 8.985 boundaries, and these three boards hold **0.049%** of them. One game in about 230
touches the corner at all. Solving a few boards and putting them on the ladder -- which is what this
section originally proposed as the cheap way to de-risk W9 -- would have measured nothing, at any
number of pairs.

That kernel is score-free and was measured under `solved+pegging@greedy`, so it is not the champion's
own occupancy and is worth checking rather than assuming. 200,000 champion self-play games agree:

| | kernel-derived | champion, 200,000 games |
| --- | --- | --- |
| corner, share of boundaries | 0.04913% | **0.05159%** +- 0.00331 |
| corner, share of games | 0.4413% | **0.4675%** +- 0.0299 |
| `rem <= 12`, share of boundaries | 10.4971% | **10.5565%** +- 0.0447 |
| hand boundaries a game | 8.985 | 9.062 |

The corner figures agree inside the interval. `rem <= 12` sits just outside it -- the champion is
there about 0.06 points more often than the score-free kernel predicts, which is the direction to
expect from a policy that changes its discard inside exactly that band.

| band | boards | occupancy |
| --- | --- | --- |
| `total >= 239` (the corner) | 3 | 0.049% |
| `total >= 231` | 55 | 0.892% |
| `total >= 221` | 210 | 3.249% |
| `rem <= 12` (the band) | 2,977 | 10.497% |

**What makes it measurable is that the corner is one hand deep.** A game *started* at a total of 239
or above is a single hand, so 100% of it is on the band. `play_game` grew a `start` score for this,
and the measurement holds the deck and the seat fixed while swapping only the policy in that seat,
against a fixed champion opponent -- §11.2.1's differencing applied to a board instead of a game.
**That is structural at (120, 120) and only empirical at the other two, which is worth stating rather
than blurring.** At (120, 120) it follows from the rules alone: a hand awards at least one point, and
whichever seat takes it crosses. At (119, 120) and (120, 119) it rests on the measured kernel's
smallest total gain being **two** -- and two is not a rule. Pegging always awards at least one point
(last card or the go) while both hands and the crib can all score zero, so the *structural* minimum
is one. A one-point hand landing on the seat that needs two would produce (120, 120) and leave the
game alive, which also means a game could in principle visit two corner boards and break the identity
above that turns visits into games. The kernel puts that at mass **1.5e-07** -- fifteen occurrences in
100 million sampled hands, under `solved+pegging@greedy` -- and all 240,000 games here came back one
hand long. Nothing in the numbers moves; what was wrong was calling a policy-conditional measurement
a property of the game.

240,000 games a row, 0.88 ms each:

| rung | pooled win rate | difference | discordant pairs |
| --- | --- | --- | --- |
| `solved-opening+late-win-rate-12` (the champion) | 0.4997 | -- | -- |
| **`solved-band`** | **0.5979** | **+0.0982** | 22,997 to 11,212 |
| `solved-band-opening` (board's head, champion's discard) | 0.5553 | +0.0556 | 14,038 to 7,367 |
| `solved-band-discard` (board's discard, score-free head) | 0.5394 | +0.0396 | 16,177 to 11,419 |

**Measured on the three-round policies**, before the corner was re-solved. That does not weaken it:
this is an empirical count of games won against a fixed opponent, so a policy is worth what it wins
whatever value it reports about itself. The eight-round policies now on the shelf are a different
model and have not been put on the ladder; if anything they should do better.

Every cell of all three runs is positive, and every LOS is 1.0000. **The two halves add to +0.0952
against +0.0982 together**, so they are very nearly independent -- 0.0030 of interaction. The
champion pooled to **0.4997** against itself over the six cells, where symmetry demands exactly 0.5;
that was not a planned check but it is the strongest evidence the harness is unbiased.

**What this does and does not license.** Per visit, the solved corner is worth about ten points of
win rate -- which is the thesis, stated by the objective itself: at (120, 120) a single peg point
ends the game and a head solved for point differential is answering a different question. What it
does not license is a claim about a game. Weighted by occupancy the corner alone is worth
0.049% x 0.098, or **0.00005** -- invisible. The gain has to hold across the band to matter, and the
band is where it will shrink: at `rem = 12` the score-free head is far less wrong than it is at
`rem = 1`. So the number to carry forward is that the per-visit gain at the extreme is +0.098, and
the whole-game figure is bounded above by 10.5% x 0.098 = **0.010** and is certainly less.

**What is still not done.** The sweep has never been run over a complete band, and that remains the
gate, and **it costs more than this section first estimated**. The 195 s a board came from the
three-round pilot; the eight-round solve takes **990 s a board** and is still moving, so `rem <= 12`
is 34 days serial and about **11 days on the three workers memory allows** -- and that is a floor,
because eight rounds did not converge. Any figure quoted for the whole lattice inherits the same
uncertainty. `win_sweep`
now takes a `shelf` and each worker writes its own board, so the run produces something playable
rather than a value surface -- but the run itself is ahead, not behind.

#### What building W1 to W8 taught, as distinct from what it produced

The measured results are above. These are the things that would have saved the most time if they had
been known at the start, and they are recorded because the sweep is not finished and the same traps
are still ahead.

**Every reference was itself unvalidated until it was checked against the rules.** Nine tenths of the
debugging in this entry compared one derived number against another: the solve against
`sweep_w.npz`, the compiled walk against the interpreted one, the pair against the differential.
Those catch a *disagreement* and never a shared assumption. The only thing that moved the work
forward was `rules/hand.py` — an oracle that plays whole hands and shares no line of code with any of
it. It found the heels ordering, the flush conditioning and the seat-averaged shows, none of which
any internal check could see, and it cost 20 seconds a measurement. **It should have been the first
thing built, not the twelfth.**

**Three bugs were invisible because they were invisible to the *right* things.** The reach
double-count survived because a value pass *selects* where a reach *accumulates*, and because a
uniform factor on one node's reach is normalised away by regret matching — every validating figure
was exact throughout. The heels ordering survived because folding it into the boundary is exact for
the *value* and wrong only about the *order*. The uniform-suit shows survived because `by_keep` is
correct — it answers a question nobody had noticed was the wrong one. A check that passes tells you
what it covers, and none of these were covered.

**Four of the diagnoses were wrong before the right one, and each looked like a finding.** That no
node has two kinds of incoming edge (true, irrelevant). That the two reset parents differ in their
closed series (false, they share one). That mixed tail cells explained a regression (they did not).
That `sweep_w.npz` was not a fair reference (it is — the engine agrees with it). The last is the
worst kind: it would have justified ignoring a real disagreement. **Reasoning about the code twice
failed where tracing one deal by hand succeeded immediately**, and that is the third time in this
project that a single traced example beat an argument.

**Measure the two halves of a fix apart before building the expensive one.** Per-keep shows and
flush-conditioned shows were expected to be one change. Apart, the flush is worth 0.019 in `W` and
the per-keep conditioning 0.0013 — and the cheap half needs no per-cell convolution, so it goes in a
marginal that costs nothing while the other would have cost 24 tree walks a round. The same split
applies to anything with a "condition on more" shape.

**An approximation is worth what the region makes it worth, not what it looks like.** Resolving both
seats crossing to the pone is harmless at eleven points from the target and decides three-quarters
of the board at one. Solving the endgame *first* is what surfaced that, which is the opposite of the
usual instinct to start where the model is comfortable — and it is the argument for keeping the
corner as the sweep's first band rather than its last.

#### Cost, and why it starts at `rem <= 12`

5,954 of 29,282 lattice states have `rem <= 12` and carry **10.5%** of the occupancy -- but that is
**2,977 games**, not 5,954, for the reason §18.7 sets out: the lattice counts perspectives and a
solve is a game. W2's answer is to solve all of them **cold** -- the band is small, it is where the
prize is, and a chain's compounding bias is the one error that would not show up in `delta`.

One head solve is 318 s measured at 200 iterations in float32; a full round is about 500 s (§18.5,
including the discard stage). So the band is **413 core-hours a round, 1.7 days on ten cores**, and
about **5 days at `R = 3`**. The tail table does **not** rebuild per state in this tier, which is
what keeps it to that.

Warm-started chaining, worth at least 5x (§14.1, measured), is what makes the **other 11,664 games**
thinkable rather than the band -- cold across the whole lattice is 2,033 core-hours a round, or 8.5
days on ten cores per round.

**Two tiers, and the measurement above prices only the first.**

* **Tier 1 freezes plies 5-8 to the EV-trained table** and solves the discard and plies 1-4 against
  `W`. The tail table is the pair-valued one: score-free, built once, shared by every state. The
  `+0.0147` above was measured with exactly this continuation, so it is Tier 1's prize;
* **Tier 2 solves plies 5-8 against `W` too.** The tail is then per-state and cannot be shared -- but
  it does not need storing either, only building, at 34 s compiled. That is 56 core-hours across the
  band, affordable, and it is an extension rather than a prerequisite.

#### What is approximate, stated rather than buried

* **the show and the crib stay sampled.** The head knows both keeps through its chance block, so
  `by_keep`'s per-keep show distributions can be read exactly; the crib is keyed by *throw* and the
  head's chance marginalises over throws, so the crib term is a marginal. This is the accuracy floor
  of the whole construction and it is inherited from `win_values`, not introduced here;
* **plies 5-8 are an EV policy inside a `W` solve** in Tier 1, so the opening is solved against a
  continuation that is not optimising the same thing;
* **`W` is bootstrapped.** The first states solved sit at high `s_h + s_v` where the hand almost
  always ends the game, so the successor values are mostly 0 and 1 and the bootstrap is nearly
  exact. It degrades as the sweep descends, which is the right direction.

#### What would kill it

| finding | consequence |
| --- | --- |
| W1 returns `R >= 10` | the band shrinks to `rem <= 8` (4,194 states, 7.3% of occupancy) or the entry stops |
| W2 finds `θ` below single-hop distance, or the chain degrades within a few links | the extension past `rem <= 12` reverts to cold, at 2,033 core-hours a round for the whole lattice -- 8.5 days on ten cores, per round. The band itself is unaffected, because it was never going to be chained |
| the joint-vs-marginal change in W3 moves the valuation materially | the sampled show and crib become the binding error, and this needs §14.2's serve-time subgame rather than a bigger sweep |
| the served rung does not beat `solved-opening+late-win-rate-12` on the ladder | §4.5's second row disagreeing with the third again, as in v3 §11.1.6 -- and the prize predicted here is +0.0147, which §11.3 sizes at roughly 1,500 pairs to resolve |

### 18.7 Profiling, and the cost of the sweep

Even at its most optimistic §18.6 is days of wall clock across ten cores, so the cost is a
deliverable and not an afterthought. It gets its own section for a second reason: **this project's
record on performance *estimates* is bad, in a repeated and specific way.** V4's compiled head pass
was predicted at 8x and measured **2.4x**; the tail kernel was expected to be comparable and
measured **163-323x**. Both errors came from reasoning about the code rather than profiling it, and
the second one is the same mistake as the first with its sign reversed. So every figure below says
how it was obtained, and the estimates are labelled.

#### The free factor of two, which is not an optimisation

**There are 14,641 games, not 29,282 states.** `LIVE_STATES` counts `(hero, villain, seat)` because
`W` is quoted from a side; a *solve* is a hand between a pone on some score and a dealer on some
other, and it produces **both** seats' strategies and the value at once -- the head's CFR is a
two-player solve and `DiscardSolver` fits both seats. §4.4's antisymmetry is what makes the two
descriptions the same object: `W(h, v, seat) + W(v, h, other) = 1`, which `sweep_w.npz` satisfies to
**2e-14**, machine precision rather than approximately.

So every cost in §18.6 halves, and the band is **2,977 games**. This is a counting correction, not a
speed-up: getting it wrong would have doubled a five-day job and been invisible, because both
numbers are plausible.

#### Where the time is known to go

| measured | figure | what follows |
| --- | --- | --- |
| head arithmetic density | **12,580** matrix cells a node | bandwidth-bound already; compiling wins little |
| tail subgame density | **2.4** cells a node | overhead-bound; compiling won 163-323x |
| compiled head pass | **2.4x**, 3.0x at float32 | the remaining win is bytes moved, not calls avoided |
| float32 against float64 | 5.81 -> **2.90 GB**, error 1.06e-07 | free, and taken |
| chance materialised against gathered | 447M cells from a 3.3M keep joint; the gather **indices** are score-independent and 98x smaller (§14.1) | the largest single memory lever, and the one that makes many states resident at once |
| tail table build | 490M cells in **34 s** on 12 threads | not the bottleneck, and not per state in tier one |
| head tree shape | 42,545 nodes, of which **4,060** act and 38,485 are leaves | 90% of the tree is leaves, which is why the next subsection is the one that matters |

#### The new hot spot, which does not exist in the EV version

In §18.5 a leaf is **one table read**. Under `W` it is a win probability that depends on the
accumulated point pair *and* on both keeps, so the naive form is a phase walk per cell -- **447M
cells a state**. Nothing in the current profile prepares for that, and it is the first thing to
measure.

It should also restructure, because the phase walk is a composition of *independent* one-dimensional
awards and therefore factorises. Working backwards from the boundary:

* `V0(h, v)` = `W` at the hand boundary with crossing resolved -- a grid, not a walk;
* convolve the crib, which is a marginal, giving `V1`;
* convolve the dealer's show **per dealer keep**, giving `V2[kd]` -- 1,820 x grid, a few MB;
* the pone's show is then a **dot product of length ~20 per cell**, not a walk.

Estimated at tens of flops a cell against a walk's thousands. **That is an estimate and W5 profiles
it before the sweep is sized** -- exactly the step the 8x prediction skipped.

**The 0/1 collapse should be measured, not assumed.** Inside `rem <= 12` most leaf outcomes cross
the target, so `W` is exactly 0 or 1 over large parts of the grid and the convolutions truncate.
That is the band's own arithmetic working in its favour and it is worth knowing the share, because
it applies precisely where the sweep spends its first five days.

#### Levers, in the order to try them

| lever | expected | how it is verified |
| --- | --- | --- |
| gather chance from indices rather than materialising | 5.41 -> 0.26 GB a position (§14.1, measured) | resident positions per host, and the value pass unchanged to 1e-6 |
| leaf valuation factorised into 1-D convolutions | estimate: two orders on the leaf term | against the phase walk, cell for cell, on a sample |
| truncate the grid where `W` has collapsed to 0/1 | unmeasured; largest in the band | identical values, fewer flops |
| per-state early stop on window exploitability | §18.5: 0.0376 at 100 iterations, 0.0199 at 200 | the ladder rung, not the iteration count |
| float32 throughout | 2x memory, measured | 1.06e-07 against float64 |

#### Profiling discipline: four traps already fallen into

* **`time.perf_counter()` does not advance while macOS sleeps.** A 48-minute wall gap read as 168 s
  internally and was misdiagnosed as a pathological subgame before the machine turned out to be the
  answer. Wall clock and process clock both get recorded, and a disagreement is reported;
* **an average over a heterogeneous tree is not a profile.** The 8x error came from dividing total
  cells by total nodes across a tree whose thousands of small nodes carry the dispatch while its
  large ones were already at bandwidth *inside numpy*. Profile the **distribution** over node sizes;
* **scratch sized per node instead of per maximum.** `qbuf` summed across the tree into gigabytes
  before it was made scratch;
* **`typed.List` reads in an inner loop** bump atomic refcounts on a shared object and serialise
  every thread onto one cache line.

#### Acceptance

A round of the band inside **500 core-hours** keeps §18.6's five-day figure at `R = 3`. If profiling
puts it beyond a thousand, the band narrows to `rem <= 8` (2,097 games) before the iteration budget
is cut, because §18.6's prize is concentrated by occupancy and a narrower band loses less than a
looser solve does.

### 18.8 What would change this plan

Each of §17's risks has a milestone where it lands, and three of them can reorder the schedule
rather than merely delaying it:

| risk (§17) | lands at | if it fires |
| --- | --- | --- |
| the hypothesis is small | M7, confirmed M10 | M11–M13 do not happen; M14 ships against the EV model alone |
| the instrument cannot see the effect | M3 | M7 is not readable until it is fixed — stop and fix it, do not proceed and hope |
| either boundary comes back large | M8 | M11 becomes the time-box's binding constraint, and M13 stops being a fallback |
| the rebuild consumes the schedule | M4–M6 | the coarse gate at M7 is the hedge; it is why M7 does not wait for M9 |

# 19. Version 5 design

* Take the version_4 code and the winning model (discard -> tabular -> CFR) and redesign the code in such a way that it's optimized specifically for solving that problem.
  * The version_4 code should be used as a reference, but not reused for implementation
  * This is the same philosophy as the transition from version_3 to version_4
  * The code should also not implement anything from the prototypes.
* Acceptance: version_5 reproduces version_4's solutions at the same quality for less resource cost.
  * Not "beats it". The model design is settled and has been measured; what is being replaced is the implementation, so the target is the same answers more cheaply -- less memory, less wall clock, less code.
  * The full sweep over every `(s_h, s_v, seat)` state is assumed rather than treated as an open question. version_4's formulation carries a lot of accumulated complexity, and the expectation is that simplifying it opens up algorithm redesigns -- so the realistic hope is a solver that is much faster than the current one rather than marginally faster.
  * The constants are **reproduced by version_5, not copied from version_4**: the pegging tables, the keep distributions, the `W` surface and the tail tables all get regenerated, using a caching pattern similar to version_4's -- generated once, stored, reused. That keeps version_5 self-contained, and it means the generators are in scope and not just the solvers.
* The order the components get built in. Most of this list has hard dependencies and building it in a different order is how version_4 ended up validating derived numbers against other derived numbers.
  * Rules, and the independent oracle beside them. Nothing further is trustworthy until a slow obviously-correct scorer exists to check against.
  * The shared state representation and the kernels over it -- rules consolidated to one implementation, parameterized for the mini game.
  * The constants layer: tables generated through the caching pattern above, each validated against the oracle before anything consumes it.
  * The EV solver. It shares all of the infrastructure and has the simpler objective, so it is the cheapest way to find out whether the shared design actually holds.
  * The win-rate solver, as the same machinery with a different leaf functional.
  * The sweep.
  * Storage and compression, which cannot start earlier because it needs a solved band to measure against.
  * The ladder and the GUI on top.
* Before implementing code there needs to be mathematical formulas describing the solvers
  * version_4 is built iteratively without a design. This has caused a lot of issues where cases aren't accounted for and they've only been found by failing sanity checks.
  * Instead of relying on sanity checks and iteration, there should be a mathematical formulation to argue over before the kernels are implemented and the solvers are checked.
  * **A formulation is necessary and is not sufficient, and v4 measured exactly how insufficient.** The three worst bugs in the win-rate solver all had correct formulas and wrong inputs: heels folded into the boundary (exact for the value, wrong about the order -- 0.4109 against the engine's 0.3871), shows read off the uniform-suit conditional instead of conditioned on the flush bit, and shows averaged across seats, which erased a real 0.15-point pone/dealer difference. No amount of arguing over the maths would have caught any of them, because the maths was right.
    * So build the **independent oracle first**, not twelfth. A slow, obviously-correct reference -- v4's was `rules/hand.py` scoring real deals at a board where every hand ends the game, about 20 s a measurement -- and validate every table against it before anything is built on top. The recurring failure in v4 was that each reference was itself unvalidated, so nine tenths of the debugging compared one derived number against another and could not tell which was wrong.
  * Think about the flush logic. For the win-rate solver it had to be heavily revisited and re-implemented.
* Main software design changes that I want to make
  * Consolidation of implementations of various rules like pegging. There are currently multiple implementations because the initial implementation of the rules was relatively simple python and the next implementation was using custom kernels for speed. We can copy equivalents of the tests in version_4 to just use the kernel implementation for scoring the rules of cribbage.
  * The solvers should be able to both optimize for EV (point differential) and win rate using as much shared infrastructure as possible. For the compiled kernels it should just be maximizing an objective that is passed through via either cached values for the score or the partial win rate matrix for the win rate.
    * Concretely: the kernel maximizes a supplied leaf functional `f(delta_h, delta_v)`. EV passes `f = delta_h - delta_v` and ignores the board; win rate passes `f = W(s_h + delta_h, s_v + delta_v, seat')`, which is a **constant lookup** rather than a model, because the sweep visits boards in descending `s_h + s_v` and every successor is already solved. "An objective passed through" and "the score passed through" are then the same mechanism described twice: the score parameters are the state the objective closes over.
    * **`f` cannot be a function of `(delta_h, delta_v)` alone near the target, and designing as though it can is the mistake to avoid.** Whoever crosses the target *first* ends the hand, so a point pair carries no order -- and that is precisely the approximation that was fatal in v4. Retrofitting order onto a totals-only leaf cost a 980 MB order table, a `REACH = 4` horizon, a `NEVER` sentinel, and it still falls back beyond four plies. So the leaf representation must carry award **order** natively from the start. This, rather than "the kernel code will be simpler", is the strongest argument for the redesign.
  * Removal of dead code, and the audit has to be run rather than recalled. `score_histogram` is not unused today -- it has nine importers outside its own package and the *winning* model is among them (`win_outer.tables`, `win_head`, `win_shelf.serving_kit`, `discard/win_values`, `ladder/bots`). The intent is to **replace** it, not to delete something already dead, and the replacement has to name a destination for each of the four things `by_keep` currently carries: the per-keep show distributions, the crib distribution, the phase tables (`PHASE_FOE_SHOW`, `PHASE_HEELS`, `PHASE_FOE_PLAY`), and the flush-conditioned shows added for the win-rate solver. Anything without a destination gets rediscovered mid-implementation.
    * The replacement is the score parameters below: a sampled histogram keyed by keep exists because the kernel could not see the board. Once it can, most of what the histogram precomputes is derivable.
  * `lattice` is a harder case than it looks. It is not a parameter of the model -- it is the induction **order**: descending `s_h + s_v`, with §5.3's acyclicity guaranteeing every successor is already solved and therefore constant. That order is the entire licence for the win-rate solver. Consolidating the module is fine; consolidating the order away is not.
  * Look for other opportunities to cut out unused modules and methods, from an import graph rather than from memory.
  * Re-evaluation of the state variables passed through kernels.
    * Throughout the implementation of version_4 code there were lots of changes as to which fields were available to which solvers. Since there was a lot of change here and the goal is consolidation the design should be re-audited to consolidate things where possible.
    * Proposal is that for pegging to have 1) An observer state that knows everything and 2) A solver state that only keeps track of the information that either player needs for the solver and 3) a player state from which you can derive the subset of the solver state that the player is aware of for that particular solver. Note that items 2) and 3) can have multiple subclasses based on which solver it is. So something like `RandomSolverState` and `RandomPlayerSolverState` can be stateless (i.e., just select random moves)
    * The idea of `Policy/Serving` is now a bit different since the current model has on-the-fly solves for plies 5-8. Look into the design implications of having an overarching "bot" class with train/serve methods instead of having a separate Policy/Serving class and bots for each. The tradeoffs will be different since we are only focused on training one type of model for version_5 of the code.
  * Re-evaluation of which kernel functions exist and where it makes sense to consolidate kernel subroutines.
    * There is already some of this in the `jit` folder from `version_4`, there should be a revisit to see whether it makes sense for other functions to be consolidated.
    * In addition to running the same subroutines (like sampling from a deck randomly) also audit the code to see whether subroutines like using the int64 array structures for storing keys instead of key objects can be cleanly separated
  * Scope to see whether the kernel functions can be parameterized to support the mini versions of the game.
    * One of the design issues with version_4's code was that it was difficult to explicitly check correct solutions. To solve this we solved simplified states of the cribbage game.
    * Ideally there would be no `mini_pegging` folder to complement the `pegging` one and instead there would be parameters to the game (such as how many suits/ranks are available) that could be used to combine this logic instead
    * Profiling will have to confirm that having this extra parameter logic won't significantly slow down the compiled code. I suspect the answer is no but profiling will serve as the final check.
  * Figure out what subset of the version_4 tests still apply
    * Sanity checks and general cribbage rules should be copied over
    * Tests that check for certain class behavior may not need to be ported over depending on the redesign of the classes.
    * For the win rate solver and EV solver whether it makes sense to play a hand of sample games and see whether the reported EV/win rates are statistically similar to the actual sample rates under the strategies.
  * Think about whether it makes sense to reformulate/redesign a lot of classes and subroutines to make early win detection easier/simpler. A lot of bugs have arose from trying to account for this when naively trying to port the EV solver code to also handle win rates.
    * Sampling discards might need a revisit, since the flush errors were present maybe it'd make sense to rewrite a custom kernel that is flush-aware and/or can discard according to a strategy. I suspect that just having priors where each 4-card combo has a flush bit and sampling based on (4 ranks, is_flush) is more practical
* Things version_4 measured that version_5 should not have to rediscover. **The first two are properties of the game and survive any redesign; the rest are questions to ask early rather than claims about what version_5 will find, because they are properties of version_4's implementation and that is the thing being replaced.**
  * **Occupancy over the lattice is not uniform, and a plan should be weighted by it.** Measured two independent ways -- forward-propagating the transition kernel from nil-nil, and 200,000 champion self-play games -- which agree: a game passes about 9.0 hand boundaries; `rem <= 12` is 2,977 boards carrying **10.5%** of them; the top three boards carry **0.05%**, so a game reaches the extreme corner about once in 215. Two consequences. Compute spent uniformly over the lattice is spent against a wildly non-uniform payoff. And a measurement aimed at a thin band cannot resolve anything at any sample size -- W9's first attempt at a ladder rung was unmeasurable for this reason, and had to be replaced by games *started* at the board, which works because above a total of 239 every hand ends the game.
  * **Fictitious play, not simultaneous best response** -- for as long as version_5 keeps an alternating discard/pegging structure, which is a property of the algorithm rather than of the code. Both seats answering each other's last move at once does not converge: measured 1.539, 1.360, 1.295, 1.253, then *rising* to 1.271 and 1.299. Damping each round's best response into the running distribution at `1 / (t + 2)` fixes it. §18.5 records this being made and undone once already, and W7 made it again.
  * **Profile which resource binds before optimising for a different one.** In version_4 it was memory and not speed: one sweep worker peaks at 10.5 GB, so a 36 GB machine runs three and not ten, and two sweeps were OOM-killed with no traceback before anyone measured it. Whether that survives a redesign is exactly the open question -- a leaner state representation could move the bind to compute -- but the ordering lesson holds regardless, and so does the measurement discipline: that 10.5 GB figure was wrong three times, each version an undersampled peak.
  * **Budget the outer loop from a spread of boards, not from one.** W7 measured a board converging in eight rounds; the corner does not. `(120, 120)` moved 0.3862 to 0.3673 between a three-round and an eight-round solve, and stopped on the round cap rather than the tolerance both times. Whether a reformulated solver converges faster is unknown, but the boards where the win-rate objective earns its keep were the slow ones in version_4, so the budget should be measured where the prize is.
  * **Every artifact carries what is needed to resume from it, not just to read it.** Two version_4 failures came from artifacts that did not. A strategy keyed on node *index* is silently wrong against a renumbered tree -- it answers every lookup with another position's move -- which needed a tree digest stored beside it. And a shelf of solved policies stored without their values cannot be resumed from at all, because the boards below would read their successors out of the stale surface and nothing downstream would notice. `kernel.npz` already stores its generating policy, sample count and seed; make that the convention rather than the exception.
  * **Every served model reports its own coverage.** The opening head was keyed on `laid` sorted rather than in play order, which silently failed to key 7.3% of in-window decisions; coverage went from 74.2% to 98.4% once fixed, and nothing about the played games looked wrong either way. The counters that made it visible -- decisions answered, decisions outside the window by design, decisions whose record was too short to key -- are nearly free, and belong in the serving interface rather than bolted on after a discrepancy appears. This is part of what the observer / solver-state / player-state split above is for.
* Build a GUI that can be used to review games and serve as a trainer
  * There should still be EV and win percentage error estimation for the possible mistakes
  * Only the best solution needs to be strictly stored, the errors can be estimates using either the EV model or monte carlo sampling with heuristics
  * The games should still be able to be stored in the way that version_4 proposes such that the game logs can be analyzed at a later date.
  * The hope is that the GUI can hold the **entire** model in memory while it runs, rather than paging boards off disk as the user moves around the lattice. That is what sets the residency target for the compression work below, and it is the reason that section optimizes uncompressed size rather than file size.
* Keep the bot ladder, but extend it to allow for a human to play against a bot
  * This should allow for a user to practice against expert and champion-level cribbage bots.
  * The ladder only needs to compare version_5's models against each other. Scoring version_4's models directly is **not** a requirement -- the two codebases do not need to interoperate. What does need to carry over is the tests for model correctness, and the ability to train something equivalent to what version_4 trains, since that is how the acceptance criterion above gets checked.
* Find lossless ways to encode the solved bot strategy.
  * After knowing the bot strategy for all `(s_h, s_v, seat)` states, the goal will be to see how small the compressed strategy can become.
  * The metric to optimize is how small the entire uncompressed strategy can be represented in memory, not the size of the resulting compressed strategy file. **The consumer is what sets this metric**: the model has to be portable enough to ship inside a GUI trainer, and a trainer that jumps between boards cannot page 5 GB off disk to answer one question.
  * **The starting point, and it is a bad one.** One solved board is 17,035,382 strategy cells. Held as `uint8` that is 17.0 MB a board and **50.7 GB** for the 2,977 boards of `rem <= 12` alone; as `float32`, 202.9 GB. The whole lattice is roughly five times the band. Nothing about that is shippable, so this bullet is load-bearing rather than an optimisation.
  * **W9's storage result answers a different question and must not be read as answering this one.** It measured *file* size and found flat `uint8` beat every delta scheme (1.73 MB against 2.01 for an `int8` delta, 3.49 for `float16`, 4.85 for `float32`) -- because the compressor already exploits the cross-board repetition a delta is meant to capture, and differencing destroys it. That is a result about zlib on top of a 17 MB resident array. It says nothing about residency, which is the metric here.
  * In order to do this, the strategy will likely be in a different format stored in binary files, and there will be some analysis to see whether similar strategies across starting cards (either the 6 for the initial stage or pegging), or `(s_h, s_v, seat)` states can be utilized to compress things.
    * The cross-board premise does hold: only **5.75%** of strategy cells differ between neighbouring boards, and 8.61% from the score-free head. But that was measured on two adjacent boards near (118, 118), so treat it as a prior and not a result -- boards deep in the band may be far more alike than boards at the corner, and the number should be re-measured once a full band exists.
  * One thing also worth considering is looking at the density of mixed strategies. The practical answer will likely include a mixture of sparse matrices for mixed strategies and bitmaps with low byte counts for pure strategies.
    * Measured on a solved board: **only 15% of rows put more than 0.999 on one action.** An averaged CFR strategy is a mixture by construction, so the bitmap path reaches 15% of rows and the **mixed representation has to carry the saving**. A sparse format over the other 85% is unlikely to beat dense; the lever is more probably the *width* of a mixed row's entries than its sparsity.
* If the lossless compression strategy fails, then audit what level of accuracy we need each value to be. **These two bullets are a sequence, not alternatives**: lossless first, approximation only if it does not get there.
  * State the bar lossless has to clear before starting, so the branch terminates. `uint8` quantisation costs at most 0.002 on a probability -- four orders below the band the oracle judges the model to -- at 17.0 MB a board resident. A lossless scheme that lands above that has not earned its complexity, however elegant it is.
  * The goal of this solver is that the overall \epsilon value of each (s_h, s_v, seat) position should be <1e-3. Since there are about ~9 hands per cribbage game, this means that the models converge to such a state that you can only have a ~1% edge using the same simplifying assumptions that we are for the whole game.
    * **Fix one definition of `\epsilon` before setting a target against it.** v4 used the name for three different quantities: `gate.objective_gap` (throws only), `head_kernel.exploitability` (`gain_pone + gain_dealer`), and a keep-movement tolerance used as the solver's stopping rule. They are not interchangeable and a target quoted against the wrong one is unfalsifiable. Note also that multiplying a per-hand gap by the hand count is an upper bound that assumes the opponent exploits at every hand.
  * I suspect that there will be opportunities to represent mixed strategies as 16-bit floats or maybe as `1.0 / uint16_value` that might be sufficient for this solver.
  * This audit should also check for the expected cost savings of this schema. If it doesn't significantly save on memory costs then the standard data types (float32) should be used.
