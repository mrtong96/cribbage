# The 120-120 endgame, solved exactly

A **prototype**, deliberately outside `version_4/src`. It imports from `version_4` — the rules are
the rules, and the trained pegging table and discard solution are artifacts worth reusing — but
nothing here extends `version_4`'s design, and nothing in `version_4` imports from here. When this
answers its question it can be deleted without leaving a hole.

## The question

Every `epsilon` measured so far (DESIGN.md §6.2.1) came from a *sampled* estimator, and it bounds
what a better **discard** could win while holding the pegging model fixed. Neither is what a
decision-maker actually wants to know, which is:

> If the model were as good as it could possibly be, how much more would it win?

This builds that number for one state, chosen because it is the state where a sophisticated model
has the most to gain and the least to compute.

## Why 120-120 is tractable

Both players need one point, so the **first award ends the game**. Measured over 40,000 hands, the
shows are reached *zero* times: 7.6% of hands end on his heels and 92.4% during the play. Three
consequences, all of which shrink the problem:

* **the crib and both shows are irrelevant**, so a discard's only effect is which four cards it
  keeps — no crib value to trade off, no flush to protect;
* **the flush bit is inert**, so keeps collapse from 2,535 `(ranks, flush)` classes to 1,820 rank
  multisets;
* **a go scores one and a 31 scores two**, so either would end the game — meaning no series ever
  resets and the play strictly alternates: pone lays cards 1, 3, 5, 7 and dealer 2, 4, 6, 8.

What is left is a two-player zero-sum game of imperfect information with at most **18.4M**
information sets (upper bound), against a trained table that already carries 4.7M keys.

## What is exact and what is not

**Approximate, taken from `version_4`:** the prior over which four cards each seat holds. Stage 1's
discard solution supplies `P(keep | seat)`, conditioned on the six cards the hero can see.

**Solved exactly here:** the play, and the discard. At every information set — own keep plus the
*full* history, with no pile-tail truncation — which card to lay; and across the fifteen throws,
which four to keep.

## What it reports

Against a fixed opponent playing `solved+pegging`, three values and the gaps between them:

| | |
| --- | --- |
| `V_solved` | `solved+pegging`'s discard and play |
| `V_late` | `late-win-rate-12`'s discard, the same play |
| `V_best` | the exact best response: optimal discard **and** optimal play |

`epsilon = V_best - V_solved` is the whole prize at this state. Splitting the best response into
discard-only and play-only says which half of the model is worth improving — the question
DESIGN.md §6.2.1 could not answer, because it held the pegging fixed by construction.
