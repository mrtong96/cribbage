# Solving the opening plies for EV, with a real tail

A second **prototype**, outside `version_4/src` like the first. It imports `version_4` — the rules
and the trained table are worth reusing — and extends nothing.

## The question

v3 solved the opening plies for `δ_peg` with the tail **frozen** to the trained model, and §6.9.3
records what happened:

| | #1 | #2 | #3 | #4 | #5 | #6 |
| --- | --- | --- | --- | --- | --- | --- |
| tabular | .019 | .043 | .025 | .046 | .035 | .046 |
| solved plies 1–2 | .004 | .008 | **.028** | **.059** | .038 | .050 |
| solved plies 1–4 | .003 | .009 | .005 | .013 | **.043** | **.057** |

Every ply past the boundary got *worse*. The net was still a large win — δ₂ `.2150 → .1293` for the
1–4 window — but the leak is systematic, and proportionally worse for the narrower window: **46% of
the gross gain given back at plies 1–2, 18% at plies 1–4**.

The mechanism is depth-limited solving against a single frozen continuation. The head drifts toward
lines where the frozen tail *looks* good rather than lines where it *is* good, and the opponent's
best response relocates to the seam.

So this prototype replaces the frozen tail with an **exhaustively solved** one, and asks what the
leak was actually costing. Two things have to be true for that to be worth building:

1. **the tail must be searchable.** Four plies left is clearly small; six is the open question, and
   it is why a 4-ply head was proposed rather than a 2-ply one;
2. **`δ_peg` must remain estimable.** Exploitability is a best-response search over the whole hand,
   and if every node of that search triggers a subgame solve, the measurement costs more than the
   model.

`tail.py` answers the first. Nothing is built on top of it until that number is in.

## What "exhaustive" means here, and what it does not

**Every value in this prototype is an expectation over the belief priors.** No line is ever valued
with the opponent's hand revealed. A clairvoyant tail is fast to compute and bounds nothing a
strategy could reach -- it is an upper bound on a *different game*, the one where you can see the
cards -- so the version of `tail.known` that computed it was deleted rather than reported.

What the tail solver does instead: one holding is the acting seat's own, the other is whatever the
deal could have put opposite it, and both sides read only their own information set. That is a
strategy, and it is what a tail solver would have to run at play time.

## The 2-ply head, and why it was built first

The 4-ply head is the one the leak table argues for. It was not built first, because the thing worth
knowing early is whether the frozen-tail table is buildable and the solver correct, and the 2-ply
window makes both cheap to check:

| head | tail plies | pairs | tabulate | per decision (warm) | 576k ladder decisions |
| --- | --- | --- | --- | --- | --- |
| plies 1-4 | 4 | 8,281 | 4.0 s | 0.4 ms | 4 min |
| plies 1-2 | 6 | 206,700 | 34.3 s | 32.1 ms | 5.1 h |

Those are per-pair costs. The head solve needs the tail as a *table*, not per decision, and after
two plies the tail is not at the start of a series -- the lead and the response are already down and
change both the count and what a run can build on. So `table.py` is indexed by

    [lead, response, pone's three, dealer's three]     13 x 13 x 455 x 455 = 35M cells, 140 MB

and every cell is `solved+pegging` playing itself from ply three onward.

Given that table the head is genuinely small: **1,820 pone information sets and about 23,660 dealer
ones**, enumerable rather than sampled. v3's opening solve covered 445 of a 35,308-set window and the
gain did not survive to held-out hands (Sec 6.9.2); a window this size is solved outright, so
generalisation never enters.

## Files

| file | what it is |
| --- | --- |
| `tail.py` | the pegging rules, transcribed, plus `expected` -- the tail value under a policy |
| `test_tail.py` | `replay` differential-tested against `version_4`'s compiled kernel, 3,000 hands |
| `states.py` | the public state after k lays, with the go, and what can be held behind it |
| `table.py` | the 2-ply frozen-tail table |
| `table4.py` | the 4-ply table, variant F -- layout, reachability, and the interpreted build |
| `test_table4.py` | the flush-mark shortcut against a full walk, reachability against dealt hands |
| `fast.py` | the compiled build of the 4-ply table: 35 seconds against 75 minutes |
| `test_fast.py` | the compiled kernel against `tail.expected`, cell for cell |
| `head.py` | vector-form regret matching over the two head decisions, and exploitability |
| `test_head.py` | the solver against synthetic games whose equilibrium is written out by hand |
| `gap.py` | `delta_pegging` -- the exploitability of `solved+pegging` inside the head window |
| `test_gap.py` | head plus table against one whole-hand walk that uses neither |
| `delta.py` | `delta_pegging` by ply, and the 4-ply head solve measured with it |

Artefacts, both gitignorable and rebuildable: `tail_after_two.npy` (140 MB, `table.py`) and
`tail_after_four.npy` plus `tail_after_four_layout.npz` (1.96 GB and 150 MB, `python -m
prototype.pegging_head.fast`).

## `delta_pegging`, defined

One number, with a precise meaning: **how much either side gains by best responding at plies 1-2
while everything from ply 3 stays `solved+pegging`.** It is the exploitability of the frozen policy
inside the head window.

That shape of measure was chosen because it needs no reference value to read. Zero means the frozen
head is already optimal against this tail; anything above zero is what a head solve could take. It
is also the measure Sec 8.4 recorded going negative once, which meant the reach weights were wrong --
so `test_head.py` asserts non-negativity rather than assuming it.

`gap.py` reports three numbers, answering different questions:

* **frozen gap** -- the exploitability of `solved+pegging`. This is `delta_pegging`.
* **solved gap** -- what the head solve failed to close.
* **head gain** -- the game value moved by swapping the frozen head for the solved one, seat by
  seat. Smaller than the frozen gap, because a best response is not a strategy the opponent will let
  you keep playing, and it is the part that would show up on the ladder.

## One simplification, named

Keeps are rank multisets here, so the flush bit `kernel.pack` carries is always zero -- in `table.py`
and in `gap.py` alike. That costs the frozen policy whatever it does differently when a flush is live
at the lead. It is a small share of hands and the same share for both sides being compared, but it
is a difference from how `solved+pegging` plays on the ladder and is not to be quietly dropped when
these numbers get quoted.

## Results, plies 1-2

The tail table built in 15 minutes: 34,801,000 of 34,987,225 cells filled (99.5% -- the rest are
deals where eight cards do not fit), values spanning -21 to +21, mean -0.540.

`test_gap.py` checks the assembly against the one thing that uses none of it. For a fixed pair of
keeps, two plies of head plus six of frozen tail must equal eight plies of frozen tail played
straight through by `tail.expected`. It does, to 1e-4, which pins the sign convention, the remainder
map and which seat the response scores for.

```
solved+pegging, valued inside the two-ply head

  value to the pone      -1.1732 points/hand
  pone can gain          +0.0330
  dealer can gain        +0.1285
  delta_pegging (1-2)    +0.1616 points/hand

  2000 iterations  130s   value -1.2395   gap +0.0008   (0.5% of delta left)

  pone head gain         +0.0032 points/hand
  dealer head gain       +0.0876 points/hand
```

**The lead is not where the leak is.** `solved+pegging` gives up +0.0330 on its opening lead and
+0.1285 on its response -- four times as much -- and solving the lead buys almost nothing that
survives contact (+0.0032). Nearly the whole head-window gain is the dealer's answer to the lead.
That is worth knowing before building the 4-ply window, because it says where to look.

Note also that a best response is not a strategy: the pone and dealer *can gain* 0.1616 between them,
but replacing the frozen head with the solved one moves only 0.0908 -- 56% of it. The rest is what
the opponent takes back by not being obliged to keep playing into a best response.

## What this number is not

`delta_pegging` above is exploitability **inside the head window, with plies 3-8 frozen for both
sides**. The boundary leak that Sec 6.9.3 records -- the opponent's best response relocating to ply
k+1 -- is invisible here by construction, because the opponent's tail is frozen too. Measuring that
needs a whole-hand best response against the composite policy, which is a different and much more
expensive computation than the one this prototype makes cheap.

So the honest reading is: the head window's own gap is 0.162 points a hand, 0.091 of it realisable,
and how much of that survives an opponent free to re-solve plies 3-8 is not yet measured.

## Answering the two questions

**1. Is the tail searchable?** Yes, for both windows -- and the earlier per-pair estimate framed the
question wrongly. Six plies of tail cost 32.1 ms *per decision*, which is 5.1 hours over a ladder's
576k decisions and looked prohibitive. As a *table* it is 15 minutes once. Those are different
computations, and the head solve needs the table.

The 4-ply window is bigger but not by as much as `13^4 = 28,561` rank quadruples suggests, and the
naive count is wrong in both directions: too many because the count caps at thirty-one, too few
because a go inside the window hands two lays in a row to one seat, so the seats do not have to
alternate. Enumerated properly:

| head | public states | holdings a side | cells | size |
| --- | --- | --- | --- | --- |
| plies 1-2 | 169 | 455 | 35.0M | 0.14 GB |
| plies 1-4 | 21,076 | 91 | 174.5M | 0.70 GB |

Five times the cells, but each is a 4-ply tail instead of a 6-ply one, so the build is comparable.
The table fits in memory. (435 of those 21,511 histories are ones where a go split the lays 3-1
rather than 2-2, so the holdings are not always 91 by 91; the count above is an upper bound.)

**2. Is `delta_pegging` estimable?** For the head window, yes, and without sampling. The window is
enumerable -- 1,820 pone information sets and about 23,660 dealer ones -- so exploitability is an
exact sweep over the same table the solve reads, at 0.1 s an iteration. The proposal to sample
endgame states from the discard and pegging priors turns out not to be needed at this size; the
priors enter as the exact joint over keeps instead, which is 1,820 x 1,820 and carried in full.

What is *not* cheap is the seam measurement above. That one does need sampling, and it is the open
question the 4-ply build should be aimed at rather than the head gap, which is now known.

## Scoping the 4-ply head, with suits

Measured, not extrapolated: the 4-ply tail costs **9.6 us a cell** (`solved+pegging` playing itself
from ply five), and the 2-ply CFR pass runs at **350M leaf cells a second**. Everything below is
those two rates against enumerated state counts.

### Public states are not `13^k`

| lays | public states | with the lay history | naive `13^k` |
| --- | --- | --- | --- |
| 1 | 13 | 13 | 13 |
| 2 | 169 | 169 | 169 |
| 3 | 2,197 | 2,197 | 2,197 |
| 4 | 21,076 | 21,511 | 28,561 |

Two corrections cancel most of the way at four lays. The count caps at thirty-one, which removes
7,485 quadruples; and a go inside the window hands two lays in a row to one seat, which splits 435
of the states into 3-1 rather than 2-2 holdings. The second is why the two columns differ, and it
means the holdings are not always 91 by 91 -- so the cell counts below are upper bounds by about 2%.

### Where suits land

Suits do not change the public rank state; they change what a seat can be holding.

| cards left | rank multisets | + own flush bit | full suits |
| --- | --- | --- | --- |
| 4 | 1,820 | 2,535 | 270,725 |
| 3 | 455 | 741 | 22,100 |
| 2 | 91 | 169 | 1,326 |

The flush bit is a property of the *keep* and never changes during the hand, so it rides along as a
second copy of each holding rather than as a per-ply dimension. A flush is four cards of one suit,
so a flushed keep has four distinct ranks and every remainder of it does too -- which is why the
middle column is `ranks + C(13, left)` and not `2 x ranks`.

### The four variants

| variant | cells | table | build | CFR / iteration | 2,000 iterations |
| --- | --- | --- | --- | --- | --- |
| R -- ranks only | 174,530,356 | 0.70 GB | 28 min | 0.50 s | 0.3 h |
| F -- + own flush bit | 601,951,636 | 2.41 GB | 96 min | 1.72 s | 1.0 h |
| P -- + public suit signal | 601,951,636 | 2.41 GB | 96 min | 8.60 s | 4.8 h |
| S -- full suits | 476,199,750,000 | 1.90 TB | -- | -- | -- |

Information sets, which set the regret arrays rather than the pass cost:

| | ranks | + flush bit |
| --- | --- | --- |
| ply 1, pone leads | 1,820 | 2,535 |
| ply 2, dealer answers | 23,660 | 32,955 |
| ply 3, pone | 76,895 | 125,229 |
| ply 4, dealer | 999,635 | 1,627,977 |
| **total** | **1,102,010** | **1,788,696** |

At 13 actions, regret plus average in float64, that is 229 MB (R) or 372 MB (F). Not a constraint.

### Three findings that matter to the choice

**The table does not grow under P.** The frozen tail reads only the acting seat's own key, and
`kernel.pack` carries the seat's own flush bit -- not a public signal. So a head that conditions on
what the opponent's laid suits reveal costs 5x the *solve* and nothing extra in the *table*. The
table is variant F's either way.

**The flush bit barely moves the frozen policy.** Over 5,720 flushable keys, `solved+pegging` plays
the identical distribution 95.9% of the time; mean total variation 0.037. When it does move it can
move all the way -- the largest is a complete switch of card -- so it cannot simply be dropped, but
most of F's 3.45x is duplicate values and a delta against the R table would recover the bulk of it.

**Full suits are out by three orders of magnitude.** Four lays give 6.5M raw card sequences; suit
rotation shrinks a sample of three-lay sequences to 7.7% of itself, and holdings go from 91 to 1,326
a side. Even crediting the full 24x for joint canonicalisation that is 1.9 TB.

### The objective decides whether P is worth 4.8 hours

There is no flush in the play. A flush scores in the show, so under a pegging-EV objective the
opponent's flush pays nothing, and P buys information that changes no payoff in this game. Suits
enter here only twice: through **policy fidelity**, which is variant F and is the simplification this
prototype names above, and through a second-order narrowing of the rank belief as the deck empties.

P earns its cost when the objective is the whole hand or `W`, where a flush is four or five points.
That is where version_4 is headed, so P is the follow-on rather than the first build.

**Recommendation: build F.** About 2.5 hours end to end -- 96 minutes of table, an hour of solve --
it removes this prototype's one named simplification, and it is exactly what the frozen policy reads.

## The 4-ply table, and the compiled kernel that built it

Two corrections to the scoping above, both found by measuring:

**`states.walk` had assumed strict alternation.** A 2-ply window cannot produce a go -- after one lay
the count is at most ten, so the answer always plays -- and `table.py` was right. Four lays reach
thirty and a seat holding no ace is stuck. Played out under `solved+pegging`, **11.5% of hands see a
go inside the window and 4.1% finish it 3-1 rather than 2-2.** Modelling the go doubles the state
count, 21,076 value keys to 43,763.

**Reachability wins most of that back.** Of 1.17 billion gross cells only **489,940,140 can be dealt
-- 41.8%.** The table is stored ragged, one row per value key.

| | scoped | measured |
| --- | --- | --- |
| value keys | 21,076 | 43,763 |
| cells | 602M | 490M reachable of 1.17B |
| table | 2.41 GB | **1.96 GB** |

### The kernel

The interpreted build ran at 9.2 us/cell -- 75 minutes. A compiled walk replaces it at **0.072
us/cell, 35 seconds**, a 128x end-to-end. It calls `kernel.pack`, `kernel.probe` and
`kernel.score_lay`, so the *policy* is the same machine code either way; what changed is everything
around it.

| | us/cell | full build |
| --- | --- | --- |
| interpreted | 9.2 | 75 min |
| compiled, arrays + `typed.Dict` | 1.647 | 13.5 min |
| + int64-packed hands, flat memo | 0.445 | 3.6 min |
| + compact 67 MB policy table | 0.431 | 3.5 min |
| + hoisted `typed.List` access | 0.339 | 2.8 min |
| 12 threads | **0.072** | **35 s** |

What actually mattered was not what was expected:

* **the 671 MB policy table was a red herring.** It is 16.8M slots of key plus two 16-byte rows of
  values and counts, probed at random addresses, and an M3 Max has 16 MB of L2 per five-core cluster
  and no large shared L3. Collapsing it to one 67 MB int64 array -- the key is 43 bits, so a tie mask
  per legal-action count fits above it, and the walk needs *which* action wins rather than the values
  -- bought 0.445 to 0.431. Nothing.
* **`typed.List` refcounting was the real cost.** Every `masks[k][i, j]` in the inner loop bumps an
  atomic refcount on an object every thread shares: one cache line, atomically written from every
  core. Hoisting the list reads out of the loops took independent-instance scaling from **0.4x
  (anti-scaling) to 8.0x**.

### Parallelism: instances beat `prange`

| instances, one thread each | cells/s | vs 1 |
| --- | --- | --- |
| 1 | 3,305,944 | 1.0x |
| 4 | 11,633,096 | 3.5x |
| 10 | 24,492,034 | 7.4x |
| 14 | 26,482,539 | **8.0x** |

Against 5.2x for `prange` splitting one solve. The reason is load imbalance: value keys hold between
5,836 and 28,561 reachable cells, so static chunking leaves threads idle while independent instances
never wait for each other. The live set at fourteen instances is **89 MB** -- 67 MB of shared
read-only policy table plus about 1.6 MB of private memo apiece -- so cache is not the constraint
and core count is. Returns flatten past ten, which is the P-core count.

### What was checked before switching

A fast wrong table is the failure this whole exercise guards against, and the first compiled attempt
*was* wrong: `kernel.score_lay` deliberately leaves the thirty-one to its caller (`kernel.py:322`),
so a walk that only called it was two points light on every reset -- worst error exactly 2.0000 on
12% of cells. Timing it before checking it would have produced a confident 4.1x on a wrong table.

After that was fixed, and before the interpreted build was killed: **4,328,300 cells across 578 value
keys, 0 disagreements, worst difference 0.00e+00** -- exact, not within tolerance. The sample was
weighted toward the states the go rule produces (uneven splits, an outstanding go, deep series),
because a uniform sample would pass while every one of those was wrong. The saved artefact was then
spot-checked again on 494,571 cells straight out of the file.

## `delta_pegging` by ply, for the frozen model

The measure Sec 6.9.3 reports, computed over the belief priors so it is comparable: **the gain from
best responding at ply k alone, with everything else -- including the seat's own other plies --
left frozen.** Reach-weighted, and exact per ply.

| ply | seat | delta | per decision | forced |
| --- | --- | --- | --- | --- |
| 1 | pone | 0.0330 | 0.0331 | 0.1% |
| 2 | dealer | 0.1285 | 0.1286 | 0.1% |
| 3 | pone | 0.0784 | 0.0789 | 0.6% |
| 4 | dealer | 0.1097 | 0.1353 | 19.0% |
| 5 | pone | 0.0365 | 0.0557 | 34.4% |
| 6 | dealer | 0.0215 | 0.0336 | 36.0% |
| 7 | pone | 0.0003 | 0.0034 | 91.6% |
| 8 | dealer | 0.0000 | -- | 100% |
| | | **0.4079** | | |

**Plies 1 and 2 reproduce the head solve exactly** -- 0.0330 and 0.1285 against `gap.py`'s +0.0330
and +0.1285 -- by a completely different computation: forward enumeration with one-step deviations
here, vector-form regret matching over a precomputed table there. They agree because at those two
plies the acting seat's own reach to its information set is one, so a one-step deviation *is* the
best response. Deeper in the hand the two measures separate, and only the per-ply one is exact.

**The leak is the dealer's, and it is early.** Dealer plies total 0.2597 against the pone's 0.1482,
and plies 2 and 4 alone are 0.2382 -- over half of everything. **Plies 7-8 are already free**
(0.0003): by ply seven the play is 92% forced, so a live 5-8 subgame solve is really a 5-6 solve.

**Every keep pair is enumerated, not sampled.** The gain is a maximum over actions of a belief-
weighted value, and a maximum of noisy estimates is biased upward: a 40,000-pair sample put the
total at **2.33 points a hand** against a true 0.4079. All 2,587,518 pairs that carry mass are
swept, which makes the belief exact rather than estimated. 580 seconds.

### What it implies for the 4-ply head

Solving plies 1-4 removes 0.3496 and would leave 0.0583 in plies 5-8, which would beat v3's 0.1293.
That holds only if nothing relocates to the seam, and Sec 6.9.3's whole finding is that it does. The
question is now directly measurable: build the 4-ply head, re-run this sweep against the solved head,
and read plies 5-8 off it.

The comparison against v3's 0.2150 should be held loosely until Sec 6.9.3's columns are pinned down
-- six columns for eight plies is ambiguous, and per-decision rather than mass-weighted totals would
put the two on different scales.

## The 4-ply solve

`head4.py` is `head.py` two plies deeper, reading `tail_after_four.npy` as leaves. Three things the
2-ply version did not need:

* **the go is a mask, not a public branch.** Whether a seat acts depends on the cards it holds, so
  at one node some holdings lay and some pass -- and which of *those* continuations applies depends
  on the other seat's holding too. A 2-ply window cannot reach a count of twenty-two, which is why
  `head.py` could ignore this and this cannot;
* **nodes are routes, not value keys.** The chance block gathers the deal joint through each seat's
  keep, and a keep is its current holding plus what it has already laid;
* **the `n` to `n-1` bijection at every ply**, not just the lead.

35,557 nodes -- 1, 13, 169, 3,495, 31,879 by depth -- and 516M matrix cells, at 2.8 seconds a pass.

### What was checked before anything was read off it

**The frozen root value is -1.1732, which is what `gap.py` measured on the 2-ply table.** Nothing in
this tree is shared with that computation: it exercises the go masks, the chance gathers, the holder
bijections and the leaf reads out of the 1.96 GB table all at once, and four matching decimals is not
something a broken one of those would produce.

458 leaves had no row in the table, but only **one distinct key**, and it is unreachable rather than
missing: getting there needs a double go closing the series after three cards, and a seat holding an
ace can never be stuck -- that would take a count above thirty, and thirty-one is not reachable with
three cards. It is the one key `plan()` itself dropped, and the go mask gives it zero reach anyway.

### Two bugs the checks caught

**The dealer's regret had the wrong sign.** Every value in the tree is a differential *to the pone*,
and the dealer maximises the negation of it. Fed the un-negated gap, the dealer played to lose and
the iterate ran to +1.63 -- a pone-side value the game cannot produce when its value is near -1.2.
Nothing about the convergence curve looked wrong; only the level did.

**The average strategy was weighted by the full reach.** It has to be the acting seat's own reach:
the opponent's varies from iteration to iteration, and it is own-reach weighting that carries the
convergence guarantee.

### Result

| | value to pone | pone gains | dealer gains | exploitability |
| --- | --- | --- | --- | --- |
| `solved+pegging`, frozen | -1.1732 | +0.1106 | +0.2484 | **0.3590** |
| head4 average, 150 iterations | -1.2529 | +0.0111 | +0.0182 | **0.0293** |

**92% of the gap closed** in 150 iterations (688 s). Two independent agreements:

* frozen exploitability **0.3590** against the per-ply one-step sum **0.3496** -- the right way round,
  since deviating at all four plies at once can beat the sum of deviating at each alone, and within
  3% by two computations that share nothing;
* the solved value **-1.2529** lands near the 2-ply solve's **-1.2395**, both moved the same way from
  frozen, and the dealer is the more exploitable seat in both.

The dealer again carries the leak -- 0.2484 of 0.3590 -- which is what the per-ply table said from
the other direction (dealer plies 0.2597 against the pone's 0.1482).

## What v3's numbers actually say

Sec 6.9.3's columns were ambiguous enough to be worth resolving from the source before any
comparison rested on them. They are **plies of the hand, both seats interleaved** -- v3 gives the
acting seat per play (#1 non-dealer, #2 dealer, #3 non-dealer, #4 dealer) -- so its total is
`delta_2(D) + delta_2(ND)`, the same scope as the totals here. v3 also records that "play #8 is
empty structurally, and play #7 nearly so ... one legal card is not a decision", which is exactly
what plies 7 and 8 measure here: 0.0003 and 0.0000.

The seat split agrees in shape, which is the real evidence the two are commensurable:

| | non-dealer (#1,3,5) | dealer (#2,4,6) | ratio |
| --- | --- | --- | --- |
| v3 tabular | 0.079 | 0.135 | 1.71 |
| v4 `solved+pegging` | 0.148 | 0.260 | 1.75 |

**They are not the same estimator.** v3's `delta_2` is a belief best response -- freeze one seat,
solve the other exactly by dynamic programming over the belief -- while the per-ply number here is a
one-step deviation summed over plies. v3 states the ordering itself: `one-step <= delta_2 <=
clairvoyant`. So 0.4079 is a *lower bound* on v4's equivalent, and it already exceeds v3's 0.2150.

**Two v3 figures that look contradictory are not.** Sec 4.2 quotes `delta_2 ≈ 0.65` a seat while
Sec 6.9.3's baseline is 0.2150 for both. They are different eras: Sec 6.9 fixed a train/serve
mismatch that took the gap from +0.2166 to +0.1137, and the document says plainly that "every
`delta_2` recorded before Sec 6.9 is a train/serve mismatch as well as a mis-sharpening". 0.2150 is
the right comparable baseline.

### The bar is held-out, not in-sample

The number worth beating is not v3's 0.1293. That is in-sample, and the table beside it says the
gain never survived:

| window | keys | of window | in-sample | held-out | held-out gain |
| --- | --- | --- | --- | --- | --- |
| plies 1-2 | 445 | 1.3% | +0.1941 | +0.2086 | -0.0010 |
| plies 1-4 | 17,679 | 2.4% | +0.1483 | +0.2088 | -0.0012 |
| plies 1-4 | 61,767 | 8.5% | +0.1602 | +0.2080 | -0.0004 |

Baseline in-sample +0.2150, held-out +0.2076. **Every held-out gain is negative.** v3's solve
covered between 1.3% and 8.5% of its window's keys, and what it bought was memorisation.

`head4` enumerates the whole window -- 3,678 nodes, every holding, 100% coverage -- so in-sample and
held-out are the same measurement and there is no generalisation step left to fail. That is the one
structural advantage v4 has here, and it is the reason to expect a different outcome from a starting
point that is worse: **v4 begins about 1.9x leakier and solves the window outright, where v3 began
lower and could only sample it.**

## Result: solving plies 1-4, measured by ply

| ply | seat | frozen | solved 1-4 | |
| --- | --- | --- | --- | --- |
| 1 | pone | 0.0330 | 0.0060 | |
| 2 | dealer | 0.1285 | 0.0094 | |
| 3 | pone | 0.0784 | 0.0075 | |
| 4 | dealer | 0.1097 | 0.0091 | |
| 5 | pone | 0.0365 | **0.0890** | leaked |
| 6 | dealer | 0.0215 | **0.0704** | leaked |
| 7 | pone | 0.0003 | 0.0004 | |
| 8 | dealer | 0.0000 | 0.0000 | |
| **plies 1-4** | | **0.3496** | **0.0321** | 91% closed |
| **plies 5-8** | | **0.0584** | **0.1598** | 2.7x worse |
| **total** | | **0.4079** | **0.1918** | |

**The window closes and the seam opens.** Plies 1-4 fall by 0.3175; plies 5-8 rise by 0.1014. That
is **32% of the gross gain handed straight back** -- Sec 6.9.3's central finding, reproduced from a
different model, a different objective and a different solver. v3 measured 46% leakage at a two-ply
window and 18% at four; v4 leaks 32% at four, so the effect is not only real but *worse* here.

The 91% figure agrees with the tree's own exploitability (0.3590 to 0.0293, 92%), which is a second
estimator on the same quantity and shares none of the sweep's machinery.

**The remaining gap is now almost entirely the tail.** Plies 5-8 are 0.1598 of the 0.1918 total --
83% of what is left, against 14% before the solve. Whatever is done next, the opening is no longer
where the points are.

### Against v3

| | delta_2, both seats | coverage | held out? |
| --- | --- | --- | --- |
| v3 baseline | 0.2150 in-sample, 0.2076 held-out | -- | yes |
| v3 best solve, plies 1-4 | 0.1293 in-sample, **0.2080 held-out** | 8.5% of window | **no gain** |
| v4 `solved+pegging` frozen | 0.4079 | -- | n/a |
| v4 after `head4` | **0.1918** | **100% of window** | same number |

v4 starts 1.9x leakier and finishes below v3's held-out baseline of 0.2076 -- which is the first time
a solve in either version has moved that number, since every v3 window solve came back negative held
out. It does **not** beat v3's in-sample 0.1293, and it should not be reported as doing so.

Two caveats that cut in opposite directions and should be quoted together:

* **0.1918 is a lower bound.** It is a one-step-deviation sum, and v3's `delta_2` is a belief best
  response; v3's own ordering is `one-step <= delta_2 <= clairvoyant`. The comparable v4 number is
  higher than 0.1918 by an unmeasured amount.
* **0.1918 needs no held-out check.** The window is enumerated, not sampled, so there is no
  in-sample number distinct from it. v3's 0.1293 does need one, and it did not survive.

### What this says about the design

The prototype's premise was that plies 5-8 would be solved live, given the discard and plies 1-4.
These numbers make that the whole remaining question rather than a refinement: after the head solve
the tail holds 83% of the gap, and 0.1014 of that was *created* by solving the head. A live tail
solve is not an optional extra on top of a solved head -- it is what makes the head solve worth
having.

## Solving plies 5-8, and what it costs

The head fixes the discard and plies 1-4; what arrives at ply five is a distribution over public
positions, each with a belief over the two remaining holdings. Positions are drawn from that
distribution by mass and each is solved on its own subgame.

**200 positions, every pass compiled:**

| CFR iterations | delta, plies 5-8 | closed |
| --- | --- | --- |
| frozen `solved+pegging` | 0.1667 +- 0.0105 | -- |
| 25 | 0.0248 +- 0.0010 | 85% |
| 50 | 0.0127 +- 0.0005 | 92% |
| 100 | 0.0065 +- 0.0003 | 96% |
| **200** | **0.0034 +- 0.0001** | **98%** |

**The tail gap is not intrinsic; it is the stored table's.** Solving removes 98% of it. `kernel.pack`
keeps only the last four cards of the series and carries no `last` -- which decides who a go pays --
and at plies 5-8 the series runs to eight cards, so the key aliases positions a solver separates.
Plies 1-2 never notice, because the series is nought or one card long there. The tail also holds
about 78% of all information sets on the thinnest data. A solver has neither problem: the window is
small enough to enumerate outright.

**Cost, per position:** median 46,067 nodes, max 103,058; **0.60 s to build and flatten the tree in
Python, 0.76 s to solve** (200 iterations at 3.8 ms). Twenty-five iterations already close 85%, so a
cheaper budget is available. Tree construction is now the larger half and is the thing to compile if
this ever needs to be faster.

### Where that leaves the whole hand

| | frozen | solved |
| --- | --- | --- |
| plies 1-4 | 0.3590 | 0.0293 |
| plies 5-8 | 0.1667 | 0.0034 |
| indicative total | 0.53 | **0.033** |

Against v3's best held-out figure of 0.2076, which no window solve of theirs ever moved. The windows
are not strictly additive -- a whole-hand best response re-optimises across both -- so the totals are
indicative, and the head's 0.0293 is 150 CFR iterations rather than a converged number.

### The kernel

`tailjit.py` runs both passes compiled: **163-323x** on the CFR pass, about **110x** on the best
response, against `head4`'s numpy. That is far past the 20-30x guessed from `fast.py`, and the reason
is that the workloads differ. `fast.py` was doing real work per node -- a probe into a 671 MB table.
Here the interpreted version did about **two and a half matrix cells of arithmetic per node** against
roughly 25 us of numpy dispatch, so it was nearly pure overhead and compiling removed nearly all of
it.

Of `fast.py`'s tricks, the two memo ones do not carry: a vector CFR has no memo, so int64 bit keys
and the flat open-addressed table solve a problem that is not there. The two memory ones are the
whole design -- the `typed.List` finding generalises to "never touch a refcounted container in the
inner loop", and the way to obey it is to have none, so the tree is flattened into contiguous arrays
addressed by offset and the pass touches no Python object at all. Every buffer is allocated once.

## Storing the 4-ply model

**What there is to store.** 3,678 public nodes, and inside them **1,054,266 information sets where
there is actually a choice** -- a lone legal card is not a decision and needs no entry. They are not
spread evenly:

| ply | nodes | decision sets | legal cells |
| --- | --- | --- | --- |
| 1 | 1 | 1,807 | 5,915 |
| 2 | 13 | 23,491 | 76,895 |
| 3 | 169 | 74,698 | 199,927 |
| 4 | 3,495 | **954,270** | 2,663,193 |

**90% of the model is ply four**, and 80% of a dense `[holding, action]` array would be padding for
illegal cards -- 2.95M legal cells against 14.78M dense. Storing legal entries only is the first
five-fold saving and costs nothing.

### Quantisation, which turns out to *reduce* exploitability

| bits | size | exploitability | mean live actions |
| --- | --- | --- | --- |
| 1 (argmax) | 0.34 MB | 0.0799 | 1.80 |
| 2 | 0.68 MB | 0.0228 | 1.89 |
| 3 | 1.02 MB | 0.0167 | 1.96 |
| **4** | **1.37 MB** | **0.0157** | 2.01 |
| 5 | 1.71 MB | 0.0172 | 2.05 |
| 8 | 2.73 MB | 0.0265 | 2.14 |
| 16 (as solved) | 21.84 MB | 0.0293 | 2.40 |

**Sixteen times smaller and nearly twice as hard to exploit.** The curve is U-shaped with a floor at
four bits, and the reason is not subtle: a 150-iteration average still carries small probabilities
left over from early exploratory iterations, and rounding to a thirtieth zeroes them. Below four bits
the rounding starts eating real mixing instead, and one bit is purification, which is 2.7x *worse*
than the float average -- so the mixing is doing genuine work and only its tail is noise.

That last row is a statement about *this* average, not about CFR. A converged policy would have less
noise to strip and the floor would move right. Read it as "quantisation is a cheap denoiser for an
under-converged solve", and re-measure it if the head is ever solved harder.

### The bigger saving is structural

**A live tail solve needs no stored tail.** `build_tail` runs to terminal positions and scores them
with the last card; it never reads `tail_after_four.npy`. That artefact is 1.96 GB and it is a
*build-time* input to solving the head -- nothing at serve time touches it.

Nor does anything at serve time touch the trained pegging table, once both windows are solved: plies
1-4 come from the stored head and plies 5-8 from the live solve. That is 671 MB resident which
serving simply does not need.

| what serving needs | size |
| --- | --- |
| head policy, plies 1-4, 4-bit legal-only | 1.37 MB |
| node keys, to find a public state's row | about 0.1 MB |
| the keep joint, for the arrival belief | 13.3 MB float32, or rebuilt in 15 s |
| **total** | **about 15 MB, or 1.5 MB if the joint is rebuilt at start-up** |

Against roughly 700 MB for the frozen model it replaces.

### And the existing trained policy

`fast.py` already carries one such saving: the served table is 16.8M slots of an 8-byte key plus two
16-byte rows of values and counts, **671 MB**, when what a policy needs from it is *which action
wins* -- four bits. Packed above the 43-bit key in the same int64 that is **67 MB**, a tenfold
reduction, and it was measured to change no decision.

There is more available if it is ever wanted: 4.7M of those 16.8M slots are occupied, so a table
sized to the occupancy rather than the original capacity, or a sorted array with a fingerprint,
would reach roughly 30 MB. It was not pursued because the 67 MB version was already not the
bottleneck.
