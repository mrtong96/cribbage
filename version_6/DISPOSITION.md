# What happened to each version_5 component

The reference check behind the skeleton. Every version_5 module in a package version_6 has started
is listed with one of **carried**, **merged**, **split** or **dropped**, and a dropped or merged
entry says why.

This file exists because the version_4 to version_5 transition lost measured choices that had no
comment on them, silently, while the tests stayed green. A rewrite that cannot say what happened to
each piece of the thing it replaces will do that again.

> Status: every package version_6 has started is listed below -- `jit/`, `rules/`, `state/`,
> `game/`, `oracle/`, `store/`, `model/`, `bot/` and `ladder/`. `trainer/` and `gui/` have not
> started, and the closing section says what is owed when they do.

## jit/ -- 15 modules to 10

| version_5 | version_6 | why |
| --- | --- | --- |
| `cards.py` | `cards.py` | carried |
| `sorting.py` | `cards.py` | **merged.** One function, 33 lines, sorting cards. It is part of what a card is |
| `holding.py` | -- | **dropped.** No production caller; see below |
| `packing.py` | `table.py` | **merged.** The key format's only reader is the table |
| `table.py` | `table.py` | carried, now holding the key format too |
| `ranking.py` | `indexing.py` | **merged** into the ladder, as its primitives |
| `isomorphism.py` | `indexing.py` | **merged** into the ladder, as the `FULL` rung |
| `keeps.py` | `indexing.py` | **merged** into the ladder, as the `FLUSH` and `NOBS` rungs |
| `joint.py` | `indexing.py` | **merged.** Its `binomials` was a second implementation of `ranking.binomials`; its class tally is the ladder's `cardinalities` |
| `dealing.py` | `sampling.py`, `deck.py` | **split.** Two concerns with two consumer sets |
| `play.py` | `play.py`, `awards.py` | **split.** Its tariffs, reasons, sentinels and rules row move down |
| `show.py` | `show.py`, `awards.py` | **split.** Same, and its `rules_of` was a second mechanism |
| `hand.py` | `hand.py`, `awards.py` | **split.** Same |
| `leaf.py` | `leaf.py` | carried |

**The ladder is one module because version_5 says twice that it is one thing.** §6.3 is written
around "One canonicalization, and a ladder of quotients under it", with a table of four rungs by how
much suit information survives; and `jit/isomorphism.py`'s own docstring says the index "is then a
nested ranking, which is why §6.6 says this and `ranking.py` are one piece of work rather than two".
version_5 stated the design and shipped it as four modules.

The rungs are `PLAY` (the rank multiset, 1,820 at four cards), `FLUSH` (2,535), `SHOW` (3,485) and
`FULL` (16,432). `graded_index` is the `PEGGING` rung evaluated at every holding size, which is what a
shrinking pegging key needs, so it is on the ladder rather than beside it.

**The rung selects a kernel, dispatched once in Python, never a branch inside one.** An earlier
draft of this had one kernel reading a rung's tables, on version_5's `isomorphism.index_of`, which
reads `(sizes, offsets, table)` rather than branching. The constructions differ too much for that --
a rank multiset is not a shape rank -- so one kernel would have had to branch on which construction
to run, which is the thing the tables idea existed to avoid. Either way no kernel branches, and this
way the dispatch is where it costs nothing.

**Why the duplicate `binomials` is the argument for this and not just a bug.** `jit/ranking.py:30`
and `jit/joint.py:39` both defined it, and `joint` already imported the chain that reaches `ranking`.
With two modules that could each plausibly own the primitives, a third could not tell which to
import and wrote its own. version_5 §14.3 records an identical defect found at M0 -- "what a rank is
worth to the count existed twice" -- and says §6.5 makes no exception for one-liners. A second one
grew anyway, in the package the rule is strictest in. Merging removes the ambiguity rather than
policing it, and the linter in DESIGN.md §4.5 should still cover intra-package duplication.

**`jit/holding.py` is dropped because nothing calls it.** One reference in `src/` -- a docstring
mention at `table.py:20` -- against 30 in its own tests, so the test file was the only thing keeping
it alive. It is a vestige: the nibble-packed holding was superseded by the graded index, and
`tabular.key_of` packs *that* into the holding field. 153 lines and a test suite, carried by nobody.

Worth stating as a process point rather than a tidy-up. A module with a passing test suite and no
caller reads as live code; the only thing that distinguished it was counting call sites, which is
the check this file exists to perform. version_6 should not reproduce it, and if something later
wants a packed holding it can be written then against a real requirement.

**`packing.py` merges into `table.py` because they are one mechanism with one consumer.** Both were
imported by exactly one module, `model/tabular.py`, which already aliased `table as store`. A key is
a layout of named fields in a word; the table is the map from that word. Split, you have a key
format whose only reader is a table, and a table whose only keys come from that format.

`capacity_of` had no caller and is not reproduced. `get_field` had no caller either and **is** kept,
because it is the inverse of `put_field` and §3.7 lists round trips among the rules that fail
quietly -- an inverse that exists is testable, and an inverse that does not is a gap nobody notices.

**The cost, stated.** The merged ladder module should land near 500 lines against `jit/leaf.py`'s
541 and
`jit/play.py`'s 517, making it the largest in the package. Partly offset because `FLUSH` and `SHOW`
are one construction differing in a jack-suit component rather than two. The primitives stay
exhaustively tested in their own right -- no `Size`, no cribbage -- so the ladder's correctness rests
on something checkable independently, and the round trip is checked exhaustively at reduced sizes
because §3.7 lists it among the rules that fail quietly.

### `awards.py`: five facts that were written twice

`play`, `show`, `hand` and `leaf` are four kinds of thing, not four scorers -- a state machine, a
pure function, an ordering rule, and an expectation operator -- with a clean chain
`cards -> play -> hand -> leaf` and `show` standing alone. They stay four modules. What was shared
was the scaffolding:

| fact | written at | and at |
| --- | --- | --- |
| `PER_FIFTEEN = 2` | `play.py:37` | `show.py:27` |
| `RUN_MINIMUM = 3` | `play.py:42` | `show.py:32` |
| `NOBODY = -1` | `play.py:63` | `hand.py:53` |
| `REASONS` | `play.py:55`, six entries | `hand.py:46`, the same six plus heels, show, crib |
| `rules_of(size)` | `play.py:67`, `RULE_SLOTS = 4` | `show.py:42`, `RULE_SLOTS = 5` |

A fifteen being worth two is **one tariff applied at two phases**, not two rules that agree: the
counting differs between the play and the show, the tariff does not. `REASONS` is the sharpest
case -- the play's six were the first six of the hand's nine, written out twice, so adding a play
reason would not have reached the hand's list and nothing would have reported it. In `awards.py`
`HAND_REASONS = PLAY_REASONS + (...)`, so the relationship is structural.

**What is deliberately not merged.** The counting itself. version_5 §14.3 ruled on it and the
ruling holds: "Two things that *look* like duplicates and are not: `show.runs` against
`play.run_points`, and `show.pairs` against `play.pair_points`. The show counts a whole holding with
multiplicity; the play counts the last cards laid in sequence. Different rules, similar names."

**This adds a module rather than removing one**, taking `jit/` from 8 to 9. The file count is not
the goal; one fact in one place is. These four are the most depended-on modules in the tree -- 11,
7, 6 and 5 consumers -- and a duplicated constant among them is how the `binomials` and
two-orderings defects became possible.

**Noted and not acted on.** The tariffs are module constants rather than `Size` fields, so a variant
paying three for a fifteen is not expressible. That reads as deliberate -- `Size` parameterizes the
dimensions so the same kernels score a five-rank deck, and tariffs are not dimensions -- and
`awards.py` says so, so a later decision to parameterize them is a decision rather than a discovery.

### `dealing.py` held two concerns with two consumer sets

It was a store of sampling rules *and* the logic for dealing a deck. Counting production consumers
by which half they touch:

| | files |
| --- | --- |
| deck only | `game/driver.py`, `gui/drill.py`, `jit/joint.py`, `model/bootstrap.py`, `model/loop.py`, `oracle/score.py`, `rules/hand.py` |
| sample only | `ladder/pegging.py`, `ladder/rung.py` |
| both | `model/tabular.py`, `model/bot.py` |

Nine of eleven use exactly one half; the two that use both are the self-play trainer and the served
bot, which deal hands and sample actions. Two rows settle it. The served bots in `ladder/` use only
the sampling half, which is the case `draw_at`'s own docstring is built for -- "§9.2 gives every bot
its own stochastic stream... a served policy reaching for `np.random` would be sharing the
dealer's". And `oracle/score.py` uses only the deck half, while §14.3's load-bearing rule is that
the oracle shares as little implementation as possible with what it validates. Both dependencies
pointed at one module carrying the other's concern.

**The deck half is `deck.py` and not part of `cards.py`.** `cards.py` is per-card arithmetic with no
dependencies, and it sits under everything else in `jit/` -- `play` imports it and the solver imports
`play`. `shuffle` and `deal` need an entropy source, so folding them in would hand that dependency
to every caller of `rank_of`. There is a plain conceptual line too: `cards` answers what an integer
is, a deck answers what collection exists and how to draw from it. `fresh` alone would have fitted
`cards`, but splitting it from `shuffle` and `deal` to achieve that would be worse than leaving the
three together.

**One coupling that becomes invisible and is therefore written down twice.** `sampling.seed` sets
numba's thread-local generator and `deck.shuffle` draws from the same stream without importing
anything from `sampling`. After the split the connection shows in no import, so both docstrings say
it: a caller that seeds and then deals is depending on it.

### The rules row was defined twice, with different column numbers

The sharpest instance of the same defect, and the one worth stating on its own:

```
play.py:50   SUITS, COURT, FIFTEEN, LIMIT        = 0, 1, 2, 3
show.py:36   SUITS, RANKS, COURT, FIFTEEN, JACK  = 0, 1, 2, 3, 4
```

Both name the columns of a size-dependent rules row, both are built by a `rules_of` in their own
module, and they **disagree**: `COURT` is column 1 to the play and column 2 to the show, `FIFTEEN`
is 2 and 3. This is not one fact written twice -- it is one fact written twice with two different
answers.

Latent rather than live in version_5, because each module builds and reads its own row. But `model/`
imports both, the names are identical, and a row crossing between them returns a legal number from
the wrong column with nothing to report it. That is §3.7's category: a rule that fails quietly.
`awards.py` carries one row and one numbering, covering every column either module used.

### `jit/joint.py` reimplemented three primitives that already existed

Normalized-AST comparison across all 14 modules found two structurally identical function pairs, and
both have `joint.py` on one side:

| | |
| --- | --- |
| `joint.colex` | identical in structure to `ranking.colex_index` |
| `joint.order` | identical in structure to `sorting.insertion_sort` |

With `joint.binomials` against `ranking.binomials` already recorded, that is **three** primitives one
module rewrote rather than imported -- and it already imported `isomorphism`, which imports
`ranking`, so all three were in reach. The module is merged into the ladder and the sort into
`cards`, so none of the three survives.

It is the clearest argument in the audit for why the ladder is one module. `joint.py` needed
combinatorial ranking, found two plausible owners and a sort in a third module, and wrote its own
of each.

### Name collisions that are not duplication

Recorded so a later reader does not mistake them for findings: version_5's `tally` means a
parallel Monte-Carlo
count in `joint` and a rank histogram in `show`; `layout` means three different things in
`isomorphism`, `keeps` and `packing`; `scratch_of` is per-module working space in `keeps` and
`show`. The `count` / `index_of` / `tables` triple shared by `isomorphism` and `keeps` is a parallel
protocol rather than a collision, and unifying it is what the ladder does.

### Renames the linter forced, and one design change it did not

The rungs are `PEGGING, FLUSH, NOBS, FULL`, each named for the suit rule it is the first to resolve.
Not `PLAY` and not `SHOW`, which §5.3's event and award names already own in `jit/awards.py`: either
would be two names for different things **with different values** in one package. The first was
found by hand and the second by M2's linter, in the module written to remove exactly that defect.

For the same reason the ladder's cardinality count is `cardinalities` and not `tally`, which
`jit/show.py` already uses for a rank histogram.

**A design change, recorded because it is a departure rather than a slip.** DESIGN.md §4.4a said the
rung would select *tables* read by one kernel. It selects a **kernel** instead, dispatched once in
Python. The constructions genuinely differ -- a rank multiset is not a shape rank -- so one kernel
reading a rung's tables would have to branch on which construction to run, which is the thing the
tables idea existed to avoid. No branch either way; the dispatch simply moves to where it is free.

### What "exact for the show" turned out to mean

§6.3 says each rung is *exact* for the rules it covers, and quotes 3,485 for
`(ranks, is_flush, jack suits)`. Building it needed that pinned down, so it was measured over every
one of the 270,725 four-card holdings rather than assumed:

| | classes |
| --- | --- |
| minimal, by the score multiset over starters | 2,407 |
| **the construction version_5 quotes** | **3,485** |
| minimal, keyed on `(starter rank, score)` | 4,497 |

So 3,485 is a strict refinement of the coarsest quotient that preserves a keep's score
*distribution*, and it does **not** resolve which starter ranks give which scores. That is the right
scope -- which starters remain depends on the whole dealt hand and not on the keep -- but it is a
limit rather than an absence, and a consumer that conditions on specific remaining starters needs
something finer than this rung can give.

**"Jack suits" means the counts, not their sum.** The first derivation here took the total number of
cards held in jack-bearing suits, which is what the expected-value arithmetic appears to need. It
gives **3,419** classes, so it is coarser than the show can see: nobs fires per suit, and the
starters available in a suit are the ranks not already held *in that suit*, so one card in one jack
suit and three in the other is not two and two. Keeping the sorted counts gives exactly 3,485.

### The linter forced the ply-5/6 models apart from the decision they share

`model/ply5.py` and `model/ply6.py` each had `action_values`, `best_action` and `Policy`, with
bodies differing in a single call -- what evaluates the position below the lay. Not two names for
one fact, which is the collision case, but **one piece of work written twice**, free to drift.

The first fix made it worse in a way worth recording: extracting the machinery into
`model/decision.py` and leaving thin wrappers in both models simply renamed the duplication, and
the linter flagged `values_at` and `choice_at` the same way. The end state has no wrappers at all --
one decision machine, two evaluators, and the call site names which model it wants:

```
belief = ply6.deck_belief(state, state.opponent_cards)
decision.action_values(state, ply6.below, belief)
```

That is the fourth time the linter caught a duplication a hand audit had passed over, and the third
time the fix it forced was better than the one that would have satisfied it.

### What the ply-5 model approximates, and why it is left that way

§4.1 says the ply-6 model's hidden-information case should have both forms available: solving
against a fixed belief, and **iterating the belief** by CFR or monte carlo. Only the first is built.
`ply5.value_under_policy` rolls out under a ply-6 policy computed once from `deck_belief`, so the
model is one pass rather than the fixed point §4.1 names.

**What the belief does and does not condition on:**

| used | ignored |
| --- | --- |
| every card laid by either seat, both keeps, both throws, the starter | the discard model -- that a seat kept four of six by a policy, so a five is likelier than a two |
| §4.4a's floors, which are what a go **proved** | what a seat's *choices* revealed, as against what its gos proved |

The first omission is a gap rather than a flaw: §4.2 makes the belief one pluggable function, and a
keep-weighted prior is the intended thing to put there.

The second is the one that decides how far this method travels, and it is why it stays a **tail**.
version_5's CFR head already performs that update -- `reach_under` carries, per node and per seat,
how much of each holding's mass the current strategy brings there, which is a belief conditioned on
every choice so far. version_5's defect was confined to its *tail*, where a frozen sampled
continuation used a prior that ignored reach. Replacing the head with an explicit model built this
way would discard reach propagation, which is the one thing version_5's head got right.

**So the division is: the explicit model is the tail, and CFR stays the head.** Not because CFR is
more accurate per node, but because its reach pass *is* the belief update. Left as-is deliberately,
against the evidence §2.3 records: a more sophisticated model with the wrong beliefs loses to a
cruder one with the right beliefs, by 5.4 rating points.

### The rest of the dead symbols in `jit/`

Counting call sites across all 144 public symbols of version_5's 14 `jit` modules turned up five
more beyond `holding.py`. None were visible to the tests.

| symbol | state | disposition |
| --- | --- | --- |
| `isomorphism.SHAPE_OFFSET` | no reference anywhere, including its own module | not reproduced |
| `keeps.SPEC_SLOTS` | no reference anywhere, including its own module | not reproduced |
| `leaf.REPORTS_MARGIN` | never read; mentioned only in a test docstring | the reasoning moves to DESIGN.md |
| `holding.pack_cards` | tests only | moot, `holding.py` is dropped |
| `packing.capacity_of` | tests only | not reproduced |

**`SHAPE_OFFSET` and `SPEC_SLOTS` are one defect, twice.** Both are column-layout constants for an
array -- `#: shapes columns: the per-suit sizes, then the shape's first index` and `SPEC_SLOTS = 4`
beside `BASE, PARTS, TUPLES, AT = 0, 1, 2, 3` -- and in both cases the code that builds and reads
that array does not use them. So the layout is stated twice, once as a named constant and once as a
literal in the code, and only one of the two is load-bearing. Adding a column updates whichever the
author happens to look at. That is §6.5's "one fact written twice" at its smallest, which version_5
§14.3 says makes no exception for one-liners.

**`REPORTS_MARGIN = False` gates nothing**, and setting it to `True` would change no behaviour. Its
whole function is to carry ten lines of comment explaining why the leaf reports *who crossed* rather
than by how much -- that §5.6's induction reads `W = 1` or `0` when a seat has crossed, so the
margin is not part of the value, and a caller needing the final score of a decided hand should walk
the sequence with `hand.walk` instead. **The explanation is worth keeping and the constant is not.**
A name that looks like a switch and is not is worse than a comment, because the next reader tries
flipping it. The reasoning belongs in DESIGN.md beside the leaf.

**Milder, and recorded rather than acted on.** Nine symbols are public but used only inside their
own module: `play.any_playable`, `play.can_lay`, `leaf.resolve_rows`, `isomorphism.Shape`,
`packing.KEY_BITS`, `hand.SHOW_SLOTS` and three of `holding.py`'s constants. They are not dead, but
they are public API nothing outside consumes, and a consolidation pass is where that gets decided
rather than inherited.

## rules/ -- 6 modules to 6

| version_5 | version_6 | why |
| --- | --- | --- |
| `size.py` | `size.py` | carried |
| `seats.py` | `seats.py` | carried, trimmed: `Side`, `Player` and `_TwoValued` had no caller in the solver path and are not reproduced until something asks |
| `cards.py` | `cards.py` | carried |
| `show.py` | `show.py` | carried, reduced to `score` and `breakdown`. The per-rule functions were a second name for `jit/show.py`'s and the wrapper does not need to re-export them |
| `play.py` | `play.py` | carried, plus `copy`, which version_5 documented on `Play` and never implemented |
| `hand.py` | `hand.py` | carried, with the discard and the starter as explicit steps rather than inside `deal` |

**A defect found by the reference check.** version_5's `rules/play.Play` docstring says "A solver
wanting to branch snapshots the arrays; `copy` is here so a test can do the same without reaching
into the representation." There is no `copy` method. It was reimplemented ad hoc outside the class
when a solver needed it. The skeleton declares it.

**A question left open.** `rules/` is 898 lines whose stated job is to be the readable face of
`jit/`, and the shared-symbol check shows the overlap is real but documented: `cards` shares three
names, `show` shares eight, `play` and `hand` share none. version_5 §14.3 gives the basis -- a rule
a solver *walks* is compiled, a rule computed once into a table may stay Python. That reasoning
holds. Whether the wrapper earns its line count is a judgment to make when the kernels exist and
the call sites can be counted, not now.

## state/, game/, oracle/, store/ -- 9 modules to 9

| version_5 | version_6 | why |
| --- | --- | --- |
| `state/player.py` | `state/player.py` | carried, **plus `floors`**; see below |
| `state/solver.py` | `state/solver.py` | carried, **plus `floors`**, projected through unchanged |
| `game/driver.py` | `game/driver.py` | carried |
| `game/log.py` | `game/log.py` | carried, `to_dict` and `from_dict` are internal and not re-exported |
| `oracle/exact.py` | `oracle/exact.py` | carried |
| `oracle/score.py` | `oracle/score.py` | carried |
| `store/artifact.py` | `store/artifact.py` | carried |
| `store/checkpoint.py` | `store/checkpoint.py` | carried |
| `store/parallel.py` | `store/parallel.py` | carried |

**Nothing to consolidate here, which is itself the finding.** These four packages audited clean:
no duplicate symbol, no dead constant, no second implementation. They are also the four smallest and
the four furthest from the solver. The defects found in `jit/` -- a second `binomials`, two
numberings of one row, a dead module with a passing test suite -- are concentrated where the code
was optimised hardest and revised most.

**The one behavioural change in these four packages: `floors` on the states.** DESIGN.md §4.4a
adds `FLOOR_PONE` and `FLOOR_DEALER` to the play kernel, and the states carry the same fact up to a
policy -- per seat slot, the largest card value that seat is proven not to hold.

Carried rather than derived. It *is* recoverable from `public`, since two consecutive lays by the
same seat mean the other declined and the count laid onto is recorded. Deriving it in Python would
restate what `jit.play.decline` already says, which is the `binomials` defect in a new place.

Both entries go into `PlayerState`, and that does not weaken §6.1. A go is public in the strictest
sense -- both seats watched it -- so a floor is a proof drawn from what everyone saw rather than a
look at the opponent's cards. It is the one thing a policy may know about the opponent's hand that
is a proof rather than a prior.

**What changes for a served policy.** version_5's `would_award` omitted the go unconditionally,
with the reason stated in its own docstring: "a policy wanting the go has to estimate it from
`opponent_cards`, and calling that an estimate is the honest form". With a floor the opponent
certainly cannot answer when they hold nothing, or when their floor covers the room left, so the go
becomes **provable** in those cases and stays omitted in the rest. Three-valued, where version_5 had
two.

**The invariant to test.** A seat with cards cannot decline while `count <= limit - biggest`, where
`biggest` is the largest card value the deck contains: every card it could hold still fits, so a
decline there means the seat is empty and must raise no floor. At the standard size that is any
count up to 21.

**`biggest`, not the court rank.** version_5 records the difference in `window.py` after getting it
wrong: the two agree at the standard size and "differ wherever the deck has fewer ranks than the
court". A test written against a literal 21 passes at full size and silently fails the reduced-size
solves that §6 makes version_6's exactness reference.

This replaces an earlier draft of the guard -- that a floor at or above the largest card value
implies an empty seat -- which is vacuous: a decline requires no card to fit, so a legitimate floor
is always strictly below `biggest` and the check could never fire.

**This is a computational variant, not a change of algorithm.** The game solved, the objective and
the fixed point are version_5's; what the floors change is how much work it takes to evaluate the
same thing, by letting a holding the play has already ruled out be dropped rather than carried as a
zero. §6's replication criterion therefore still binds at full strength: the brute-forced solutions
must come back **exactly**, not approximately, and a difference there is a defect in version_6
rather than a consequence of the variant.

**Two apparent findings that are not.** `oracle/exact.mean_show`, `flush_rate` and
`score.decides_in_one_hand` are referenced only by tests, which condemned `jit/holding.py` and does
not condemn these: an oracle exists to be the reference a test checks the model against, so
tests-only is the oracle doing its job. And `save`/`load` are defined in both `store/artifact.py`
and `game/log.py` -- a name collision, not a duplication, since one writes digested arrays and the
other writes a JSON game record.

**`state/` has two modules where §6.1 names three levels**, and that is correct rather than missing.
§6.1 says the observer level "is `rules.hand.Hand`, not a type of its own" -- it already holds both
keeps, the crib and the starter. Recorded so version_6 does not add a third type to fill a gap that
is not there.

**`parallel.py` is kept even though it is 49 lines.** Its own docstring is the argument: four
modules each carried a copy of the same two-line guard, all four tested the wrong thing, and the
wrong answer was *serial* rather than wrong -- so a run was slow instead of broken, which no test
asserts against. It is the clearest example in version_5 of why §6.5 makes no exception for short
rules.

## model/ -- 17 modules to 13, and a package

Written 2026-12-09, from reading the seventeen rather than from their names.

| version_5 | version_6 | why |
| --- | --- | --- |
| `window.py` | `model/window.py` | carried. The public tree, and still nothing about values |
| `boundary.py` | `model/boundary.py`, `jit/line.py` | carried, and down a layer. Board-free leaves contracted per board; the ordered award *sequence* §4.3i needs becomes `jit/line.py`, because a pair cannot say who crossed first |
| `discard.py` | `model/discard.py` | carried. Fifteen splits priced off the solved play |
| `head.py` | `model/solver.py`, `head.py`, `support.py`, `jit/cfr.py` | **split, and down a layer.** The CFR into `solver`, the private-axis tables into `head`, the go mask and admissibility into `support` -- which is what lets support propagation be written and tested with no solver attached. `jit/cfr.py` is `solver`'s passes with the interpreter taken out (§4.1c) |
| `bulk.py` | `model/discard.py`, `sweeping.py` | **split.** The matrix pricing joins the discard; the sharded sweep over every class becomes `sweeping` |
| `loop.py` | `model/alternate.py`, `fitted.py` | **split.** §5.8's alternation into `alternate`, the round's persistence into `fitted`. Its board half (`BoardRound`, `at_board`, `board_root`) is pending at M15 |
| `bot.py` | `bot/serving.py`, `bot/solved.py`, `ladder/audit.py` | **split, across two packages.** Serving is `bot/`; `Audit` and `audit` are §7.4's term-by-term check and become `ladder/audit.py`, which is where M14 step 6 ran them |
| `board.py` | `model/boundary.py`, `ladder/lattice.py` | **split.** The affine objective is `affine_utility` and `discard.value_under`; the `Lattice` recursion and `winrate` survive as the ladder's second instrument. The board-aware objective proper is M15's (§4.3j) |
| `prospect.py` | `model/discard.py` | **merged.** The board-free prospect with the opponent marginalised out is the spread machinery -- `opponent_spread`, `show_spread`, `boards_for` |
| `crib.py` | `model/discard.py` | **merged.** The throw-conditioned crib is `crib_spread` and §4.3f's tables |
| `shows.py` | `model/discard.py` | **merged.** Per-class show values are `show_mean`, `show_spread` and `starter_rows` |
| `closing.py` | `model/discard.py`, `boundary.py` | **merged.** Starter enumeration and the crib fold, split by which side of the leaf they sit on |
| `tail.py` | `model/ply5.py`, `ply6.py`, `decision.py`, `jit/tail.py`, `jit/sweep.py` | **superseded.** §4.1 solves the continuation instead of freezing it, and §7.1 is the fallback if that does not pay. The two kernels are the same walk compiled: `tail` for the solve, `sweep` for a whole leaf's value matrix at once |
| `tabular.py` | -- | **dropped.** The trained pegging model *is* the frozen continuation §4.1 replaces. 679 lines, and §7.1 names reinstating it as the fallback |
| `exact.py` | -- | **dropped**, and not the same thing as `ply6`. It evaluates a *fixed* policy by enumeration into a `Tabular`-shaped table; `ply6.exact_value` is the differential "under optimal play by both seats". An evaluation and a solve, and the table it filled is gone with `tabular.py` |
| `surface.py` | `model/alternate.py`, `fitted.py` | **merged, and rescoped.** Its sweep over *every* board is version_5's 6,300 days restated -- 14,641 boards at version_6's own cost is 849 days on ten cores (DESIGN.md §4.3r). What version_6 needs is a walk down the `s_h + s_v` shells under an edge budget, which is the board half of `loop.py` sitting one level up from `alternate`'s round: the same module, not a second one |
| `bootstrap.py` | `ladder/lattice.py` | **merged.** "`W` at a board the sweep has not reached" is what `Lattice` already solves, exactly and for every board at once, from one board-blind sample. `model/` may not import `ladder/` (DESIGN.md §4.5) and does not need to -- `alternate` takes the table as an argument, so the surface crosses as data. A module here would be a second copy of the recursion, which is rule 7 |

**Four of version_6's `jit/` modules have no row of their own, and this is where they came
from.** This file is indexed by version_5 module, so a version_6 module whose ancestor sits in a
different package is invisible to it -- and `jit/cfr.py`, `jit/line.py`, `jit/sweep.py` and
`jit/tail.py` all descend from `model/`, not from version_5's `jit/`. They are the compiled halves
of what the rows above carry: §4.1c measures 9.2 s an iteration against 0.3 s of arithmetic, so
the passes that run over hundreds of millions of cells are stated in `model/` and executed in
`jit/`. The `jit/` heading's "15 modules to 10" counts what version_5's `jit/` became and not what
version_6's `jit/` holds, which is 14.

**The discard absorbed four modules and is the one place that got bigger.** `prospect`, `crib`,
`shows` and `closing` are 2,420 lines of version_5 that become parts of one 856-line module. They
were separate there because each owned a table and a sweep; §4.3j puts one objective through one
path, so the spread is built once and read by every term, and what was four sweeps is one.

**Two drops are a bet and are named as one.** `tabular.py` and `exact.py` go together: both exist
because version_5 froze the continuation rather than solving it, and §4.1 is the claim that
solving it is affordable. §7.1 is where the bet is recorded and what happens if it loses -- the
fallback is version_5's tail *with the defect version_5 actually had*, which is why these two are
described here rather than deleted quietly.

## bot/ -- new, from two version_5 ancestors

version_5 had no `bot/`. What version_6 puts there came from `model/bot.py` and `ladder/rung.py`,
and §4.5 is why it is its own package: `ladder/` and `trainer/` need to field a policy without
depending on `model/`.

| version_5 | version_6 | why |
| --- | --- | --- |
| `model/bot.py` | `bot/serving.py`, `bot/solved.py` | **split.** `Served` and `Bot` become the protocol and the fitted model that answers it |
| `ladder/rung.py` | `bot/simple.py`, `bot/serving.py` | **rebuilt rather than carried** (§5). The pegging bots move here; the serving layer §9.1 asks for is written, because `decision.Policy` is an argmax and version_5's rung is not |
| `ladder/source.py` | `bot/solved.py`, `model/fitted.Mounted` | **merged.** "Where a rung's play comes from" is the artifact it was loaded from |

## ladder/ -- 9 modules to 6

| version_5 | version_6 | why |
| --- | --- | --- |
| `pairs.py` | `ladder/pairs.py` | carried, now carrying `board.py` too |
| `rate.py` | `ladder/rate.py` | carried. A split is one game won each, not a draw (§4.6) |
| `size.py` | `ladder/size.py` | carried. How many pairs a claim needs, computed before the run |
| `board.py` | `ladder/pairs.py` | **merged.** §9.6 already said measuring at a board is §9.2 applied to a board rather than a game, and then shipped two of everything |
| `ledger.py` | `store/artifact`, `pairs.save` | **merged.** A hundred lines of hand-rolled JSONL whose files nobody could tell were stale; an artifact is keyed to the `Size` |
| `rung.py` | `bot/` | **moved**, and rebuilt. Above |
| `source.py` | `bot/` | **moved.** Above |
| `field.py` | -- | **dropped.** §9.8's crossed field, six discard models against three pegging models. Its answer is a finding and is read rather than re-run (§5) |
| `pegging.py` | -- | **dropped.** §9.9's pegging chain, for the same reason |

**Three modules here have no version_5 ancestor in `ladder/`**, and two of them have one
elsewhere: `audit.py` is `model/bot.py`'s `Audit`, `lattice.py` is `model/board.py`'s `Lattice`,
and `fidelity.py` is new at M14 and is the one thing in this file that was built for a measurement
that then could not be made (DESIGN.md §7).

## Recorded ahead of the packages, while they were still unwritten

These were found while checking the ladder and recorded before `model/` existed, one of them a
measured result with no other home. They are kept as they were written: `model/` has since been
built, and the audit at the end of this file is what says where that leaves the accounting.

### The rank-multiset rung existed twice, in two orderings

| version_5 | version_6 | why |
| --- | --- | --- |
| `head.holdings_of` | `indexing.holdings` | **merged.** The `PEGGING` rung enumerated; 30 call sites |
| `head.index_of_keep` | `indexing.index_of` | **merged.** A Python dict on a path that should be arithmetic; 8 call sites |
| `head.keep_counts` | `indexing.histogram` | **merged.** The rank histogram of a class is a property of the quotient |

`head.index_of_keep`'s docstring states the defect: "`holdings_of` enumerates lexicographically
while `ranking.multiset_index` is colexicographic, so an arithmetic index here would be a different
ordering that agrees with this one on nothing." So a four-card keep had two indices depending on
which half of the system asked -- a lexicographic dict for the discard, colexicographic arithmetic
for the pegging key -- and the same warning comment appears at `head.py:75` and at `bulk.py:230`,
which means it was hit at least twice.

This is a larger instance of the duplicate `binomials` and the same cause. The seam the two
orderings meet at is §5.8's discard/play fixed point, which exists precisely to pass keeps between
them.

### The go mask: carried, with its use changed

| version_5 | version_6 | why |
| --- | --- | --- |
| `head.py:118` go mask | the belief's support projection | **carried, used differently.** version_5 multiplies reach by the indicator; version_6 compacts to it, per DESIGN.md §4.4a |

The indicator itself is the same question -- whether a holding has any card that fits under the
limit -- and it keeps coming from `play.fits` rather than from a second implementation: M9's
`model/head.py` calls `play.playable_ranks` under test and `play.fits` in the table build.

**The window is rewritten rather than ported.** version_5's `head.py` carries the public tree, the
go mask, the reach pass and the value pass in one module; version_6 splits the tree into
`model/window.py` and the private-axis tables into `model/head.py`, which is what lets the support
propagation be written and tested without a solver attached. The node counts are the check that the
same window came out: 42,545 at four plies and 752,070 at five, matching version_5 exactly.

**One class of defect the split exposed.** The admissibility mask has to drop holdings *the deck
cannot deal* as well as those a go forbids -- four cards of a rank is a class of the `PEGGING` index
space and not a holding when the deck has fewer than four suits. version_5 never had to separate the
two because it ran the full-size deck in anger and the reduced sizes only in tests that did not
reach a go. `head.dealable` states it, and it is why the ply-4 support at `NARROW` is tighter than at
`STANDARD` while the window is identical.

**What the change is worth, measured against version_5's own enumeration.** A cell is one
`(pone holding, dealer holding)` pair at one public node:

| | cells kept | saved |
| --- | --- | --- |
| ply 4, per window node | 352,616,691 of 516,546,303 | 31.7% |
| ply 4, per `Unit` | 178,402,441 of 199,846,556 | **10.7%** |
| ply 5, per window node | 730,222,432 of 1,588,975,570 | 54.0% |
| ply 5, per `Unit`, over 89.6% of cells | 167,212,003 of 209,626,417 | **20.2%** |

The unit rows are the ones that matter, because version_5 already dedupes leaves into units and the
two optimizations turn out to be **substitutes**: against 306,954,193 raw leaf cells at ply 4,
dedupe alone saves 34.9%, supports alone save 33.6%, and both together save only 41.9%. Merging
leaves that share a continuation unions their supports and washes most of the constraint out.

So this is carried as a real but modest win on top of what version_5 does, worth more deeper in the
hand, and **not** the answer to the memory ceiling on its own. Recorded here because the per-node
figures are the ones a reader would reach for and they overstate it by three times.

### What is a measure rather than a classification, and stays out of the ladder

Three entries here were written as **pending** before `model/` existed. Two are now built and one
is dropped, and the table says which -- a pending row that stopped being pending and never said so
is the same silent drift this file is for.

| version_5 | version_6 | why |
| --- | --- | --- |
| `head.keeps_of` | `model/belief.py`, `discard.keep_belief` | **built** (M11, M14). §4.2's plugged-in distribution, and the reason it is a type rather than a parameter is the identity: a policy caches a decision, and a decision is a function of the position *and* of what the seat believes |
| `jit/joint.py` sampler | `model/sweeping.py`, `discard.sweep_counts` | **built** (M14). The Monte-Carlo estimate of the keep joint under a fixed policy is the alternation's own sweep, sharded across processes, and `PolicyTables.keeps` is what it produces |
| `head.surviving` | -- | **dropped, and its result is why.** The blocking correction it computed is a **constant** over every pair and cancels on normalisation, so there is nothing left to compute; the section below carries the measurement that establishes that. The card-removal half it also did survives as `discard._chance`, vectorised over classes |

The cardinality count stays in the ladder, as `cardinalities`: it is the Jacobian of the quotient
map and belongs to
no policy.

**So §4.3h's factorisation is what replaced all three.** A belief is chance times the policy's
taste -- `_chance` for the deck's own combinatorics and the swept tables for what a policy keeps
-- which costs a table and not a sweep, and needs neither a surviving relation nor a sampler.

### A measured result that must be carried

`head.surviving` derives that conditioning the keep joint on the keeps rather than on the whole
dealt hand costs exactly nothing:

> a seat's `kept` cards survive a uniform pair drawn from the rest with probability
> `C(left - kept, 2) / C(left, 2)` -- 0.8387 at the standard size -- and that depends only on counts,
> never on which ranks. So the extra blocking is a **constant** over every pair, cancels on
> normalisation, and carries no information about the joint at all. Measured and then derived: the
> factor came out identical to twelve digits across all 3.3 million pairs, and held-out
> log-likelihood was unchanged at -14.5708.

Two more from the same function, for the same reason -- a rewrite that drops them will look correct:

* the blocking correction is worth **+0.0450 nats** over the product of marginals on 200,000
  held-out deals, where masking the impossible pairs alone is worth +0.0006. The hard zeros are the
  visible part of the dependence and almost none of its mass;
* `surviving` is normalised **per pone class**, not over the grand total, because it is conditional.
  Normalising over the total moved it **0.0187 in total variation** away from what the sweep
  counted, with the per-class normaliser ranging over 2.01x.

## What the skeleton is not

Stubs raise `NotImplementedError` rather than returning plausible values, so an unfilled one fails
under the test runner instead of passing quietly. Docstrings here state **what** a thing is;
DESIGN.md states **why**, and a measurement belongs in DESIGN.md rather than in a comment.

## What this file accounts for, and what is still owed

**Audited 2026-12-08, filled 2026-12-09.** The audit found `model/`, `bot/` and `ladder/` built
with no entries here, and nine of version_5's seventeen `model/` modules -- 4,384 lines --
mentioned nowhere in version_6's source or design doc. That is the defect this file exists to
catch, and it was caught in this file rather than by a test, which is the point: a module carried
under a new name and a module dropped on purpose look identical from the outside, and only the
second is safe to leave alone.

**All seventeen are now placed**, from reading them. The nine that went uncited divide into three
kinds, and the distinction is the thing that was missing:

* **carried under a name that hides it** -- `loop.py` is `alternate.py`, `bot.py` is `bot/` and
  `ladder/audit.py`, `board.py` is `ladder/lattice.py` and the affine objective, and `crib.py`,
  `shows.py`, `closing.py` are parts of one `discard.py`;
* **dropped on a bet that §7.1 records** -- `tabular.py` and `exact.py`, both of which exist only
  because version_5 froze the continuation instead of solving it;
* **carried, but only once their own entry was read against what M15 actually needs** --
  `surface.py` and `bootstrap.py`. Both were listed as pending modules; neither should be built.
  `bootstrap.py`'s functionality shipped at M14 inside `ladder/lattice.py`, and `surface.py`'s
  is version_5's every-board sweep, which §6 rejected and DESIGN.md §4.3r prices at 849 days.
  **The entry that says "pending" is the one most likely to be wrong**, because nothing forces it
  to be re-read: a carried module gets checked when it is used and a dropped one when the bet is
  called, while a pending one is simply believed until somebody schedules it.

**What is still owed.** `trainer/` and `gui/` have not started, so version_5's `trainer/` (5
modules) and `gui/` (10) have no entries. They are M18 and M19, and the same rule applies: an
entry is written from reading the module, not from its name.

**And one entry here is a measurement that could not be taken.** `ladder/fidelity.py` has no
version_5 ancestor and was built at M14 for §6's fidelity threshold; the grid it was pointed at
could not separate its rungs at any affordable budget (DESIGN.md §7). The module is kept and
correct. It is listed because a reader asking "what is this for" deserves the answer that it is
for a question still open, rather than discovering it by running it.
