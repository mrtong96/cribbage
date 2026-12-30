"""
The discard, priced off the solved play (M11, DESIGN.md §4.2d, §4.3).

Six cards are held and two are thrown, so there are fifteen ways to split them and the stage is a
maximization over those fifteen -- the same shape as the play's, one event earlier (§5.4 of
version_5). What makes it a model rather than a heuristic is where the pegging term comes from:
`model/solver.Compiled.pair_values`, a solved head, and never an assumption that one keep pegs
like another. version_4 defaulted that term to zeros and priced every discard believing exactly
that.

**The pegging term is the pair matrix contracted against a belief, and the belief is conditioned
on the hero's own cards.** Six cards the hero can see are six the opponent cannot hold, and §4.2d
exists because that conditioning cannot be recovered from a value the solve already averaged. The
conditioning here is exact rather than approximated: card removal is a product of binomials over
the ranks still available.

**Four terms, returned apart rather than summed.** Under the expected-points objective they add,
and `value_of` adds them. Under a board-aware `W` they do not -- a hand can end partway, and what
is never earned cannot be added in -- so `Terms` hands back the pieces and `value_under` walks
them in §5.3's order with `W` read once at the end. `value_of` is what that comes to when `W` is
a differential, asserted to 1e-14 and not kept as a second path (§4.3j).

**Every term is a distribution.** The hero's show and the crib are exact over the starters; the
play arrives as the board it left behind, from `solver.Compiled.pair_spread`; the opponent's show
is repaired bin by bin out of the sweep that measures it (§4.3e). None of the four is a mean
standing in for a shape, which is what §4.3 requires of a component that has to work under an
objective that bends.

**The opponent's show is constant across the fifteen splits**, since all six of the hero's cards
are unavailable as the starter whichever two go to the crib, so it cannot change which split wins
under an affine objective -- it is carried for the absolute value, and because under a curved `W`
a constant shifting both totals still decides who crossed first. Without a policy sweep it is
absent, and `value_of` then ranks the fifteen correctly while **not** being an absolute
differential.

**What prices it is a policy, and the policy is priced off this.** `model/alternate.py` is the
loop that closes that circle (§4.3k); `best_show_keeper` is where it starts and is named a
placeholder for exactly that reason.
"""
import functools
import itertools
import math

import numpy as np
from scipy import sparse

from version_6.src.jit import line as packing
from version_6.src.jit import awards as tariff
from version_6.src.jit import fold, indexing, show
from version_6.src.rules.cards import deck_of
from version_6.src.rules.seats import DEALER, PONE
from version_6.src.rules.size import Size

#: how many points a crib can reach, so a distribution over them has somewhere to live
CRIB_SLOTS = 30


def splits(hand, size: Size) -> tuple:
    """Every `(keep, throw)` this hand allows, keeps ascending. Fifteen at the standard size."""
    cards = tuple(sorted(hand))
    if len(cards) != size.dealt:
        raise ValueError(f'{len(cards)} cards dealt, not {size.dealt}')
    out = []
    for keep in itertools.combinations(cards, size.kept):
        out.append((keep, tuple(c for c in cards if c not in keep)))
    return tuple(out)


def suit_canonical(hand, size: Size) -> tuple:
    """
    `(canonical hand, {card: its canonical card})`: the hand relabelled so its suits' rank masks
    run largest first. Two hands that differ only by a suit relabelling have one canonical hand.

    **Why a served discard prices this and not the hand** (DESIGN.md §4.6b). The rules are
    symmetric in the suits, but a model's opponent tables are tallied by card from a sample, so
    the suits come out not quite interchangeable: a hand and a relabelling of it priced apart
    differ by a median 0.012 points at `STANDARD` r16 and pick different throws on about one hand
    in two hundred. Pricing the canonical hand makes the choice a function of the suit class, which
    is what the rules say it is, and is what cribbage_io's per-class table serves.

    Ties between equal masks keep suit order. Either choice reads the same values, since tied
    suits are interchangeable in that hand.
    """
    masks = [0] * size.suits
    for card in hand:
        masks[card % size.suits] |= 1 << (card // size.suits)
    order = sorted(range(size.suits), key=lambda suit: -masks[suit])
    slot = {suit: at for at, suit in enumerate(order)}
    onto = {int(card): (int(card) // size.suits) * size.suits + slot[int(card) % size.suits]
            for card in hand}
    return tuple(sorted(onto.values())), onto


def unseen(size: Size, held) -> tuple:
    """The cards a seat holding `held` cannot account for, which is what it must average over."""
    gone = set(held)
    return tuple(card for card in deck_of(size) if card not in gone)


@functools.lru_cache(maxsize=8)
def _rank_table(size: Size, held: int) -> np.ndarray:
    """Each `PEGGING` class as counts per rank, which is all a card-removal weight reads."""
    out = np.zeros((indexing.count(size, indexing.PEGGING, held), size.ranks), dtype=np.int64)
    for at, holding in enumerate(indexing.holdings(size, indexing.PEGGING, held)):
        if holding is None:
            continue
        for card in holding:
            out[at, card // size.suits] += 1
    return out


def keep_belief(size: Size, seen, held: int = None, tables=None) -> np.ndarray:
    """
    What the opponent can hold, over `PEGGING` classes, given everything `seen` removes.

    **Exact card removal.** The chance weight of a rank multiset is the product over ranks of
    `C(still available, wanted)`, which is the number of ways the deck can still produce it -- so
    a class the hero has exhausted gets zero rather than a small number, and one the hero has
    barely touched is barely moved.

    **With `tables`, the policy's taste multiplies it; without, the opponent keeps at chance.**
    The second is §4.2's placeholder and the first is what replaces it. It has to enter as a
    *lift* rather than as a probability: a probability swept over the whole deck has the wrong
    card removal baked in and cannot have it taken out again, while a ratio against chance leaves
    the removal to the half that knows how to recompute it.

    First order, since the sweep sees the policy over whole deals and not over this hero's pool.
    The same shape as §4.3f's throw reweight and open for the same reason.
    """
    held = size.kept if held is None else held
    if tables is not None and tables.from_six is not None and held == size.kept \
            and tables.from_six.nnz:
        #: **exact at rank level, which is all the pegging matrix reads** (§4.3h). The opponent's
        #: six is a uniform subset of what the hero cannot see, so `P(their six has multiset O)`
        #: is the same product of binomials as below -- and what the policy keeps from `O` does
        #: not depend on the hero at all, so it is one table from one sweep, like `pair_values`
        over = _chance(size, size.dealt, seen)
        mass = over.sum()
        if mass > 0:
            out = np.asarray((over / mass) @ tables.from_six).ravel()
            total = out.sum()
            if total > 0:
                return out / total
    out = _chance(size, held, seen)
    if tables is not None:
        #: no six-card table, so fall back on the policy's taste as a lift over chance
        out = out * tables.lift
    total = out.sum()
    return out / total if total > 0 else out


@functools.lru_cache(maxsize=8)
def _choices(size: Size) -> np.ndarray:
    """`C(available, wanted)` for every pair a deck of this shape can present."""
    wide = size.suits + 1
    return np.array([[math.comb(have, want) if want <= have else 0
                      for want in range(wide)] for have in range(wide)], dtype=np.float64)


def _chance(size: Size, held: int, seen=()) -> np.ndarray:
    """
    How many ways the deck still deals each `PEGGING` class of `held` cards, chance alone.

    Vectorised over classes rather than looped, because the six-card rung has 18,564 of them and
    a belief that contracts through it is computed per hand (§4.3h) -- a Python loop there costs
    more than the contraction it feeds.
    """
    avail = np.full(size.ranks, size.suits, dtype=np.int64)
    for card in seen:
        avail[card // size.suits] -= 1
    table = _rank_table(size, held)
    pick = _choices(size)
    out = np.ones(table.shape[0], dtype=np.float64)
    for rank in range(size.ranks):
        out *= pick[avail[rank], table[:, rank]]
    #: **a class this deck cannot deal at all has an empty row**, and an empty product is one.
    #: `CRAMPED` has three suits, so six of its 126 four-card multisets want four of a rank and
    #: do not exist; weighting them at one rather than zero puts mass on holdings nobody can hold
    out[table.sum(axis=1) != held] = 0.0
    return out


def counting_room(size: Size) -> tuple:
    """
    Scratch the show kernels reuse, allocated once for a whole sweep.

    Named apart from `boundary.room_for` and `jit/tail.scratch_pair` rather than shared:
    those hold the tail walk's workspace and this one holds the show's. §6.5's linter is right
    that two things called the same thing in one package is how they end up merged by mistake.
    """
    counts, ranks = show.scratch_of(size)
    return (tariff.rules_of(size), counts, ranks,
            np.zeros(size.deck, dtype=np.int64),
            np.zeros(size.dealt + 1, dtype=np.int64))


def show_mean(size: Size, keep, seen, room) -> float:
    """What a keep counts, averaged over every starter the hero cannot rule out."""
    rules, counts, ranks, out, _ = room
    cards = np.asarray(keep, dtype=np.int64)
    show.against_every_starter(cards, len(keep), rules, counts, ranks, False, out)
    blocked = set(seen)
    total = n = 0
    for starter in range(size.deck):
        if starter in blocked:
            continue
        total += int(out[starter])
        n += 1
    return total / n if n else 0.0


@functools.lru_cache(maxsize=4)
def _uniform(size: Size) -> tuple:
    """`pair` and `kept` for an opponent nothing is known about: every throw alike, nothing kept."""
    return (np.ones((size.deck, size.deck)), np.zeros((size.deck, size.deck, size.deck)))


def crib_spread(size: Size, throw, seen, room, tables=None) -> np.ndarray:
    """
    How often the crib scores each total, given this throw. A distribution, not its mean.

    **Written out in full even though an affine objective collapses it.** `sum over c of P(c) *
    U(c)` equals `U(E[c])` only where `U` is affine, and §4.3 says no component may be built that
    only works there -- version_5's `bulk.py` is the named example of taking that shortcut and
    the second code path it cost.

    **The opponent's throw is the correction version_5 priced highest.** It did not model one
    until §10.1 measured what two missing corrections were worth -- 0.186 and 0.522 rating
    points, against the 0.008 the show's suit conditional costs. Unlike the show this term is
    *not* constant across the hero's fifteen splits, so it moves which one wins.

    **And a keep is not a cut.** Given the opponent threw `a` and `b`, the starter comes from the
    deck minus the hero's six, minus those two, **and minus the four they kept** -- which a
    uniform pool quietly includes. `tables.kept` says how often each card was kept by a hand that
    threw this pair, which is exactly the weight that excludes it. The same defect as the one
    §4.3e found in the opponent's show, in the other term.

    **The tables are swept globally and reweighted here**, because the opponent's six must avoid
    the hero's six: a throw the sweep saw often is still unlikely if the hands that produced it
    usually kept a card the hero holds. Exactly that needs the joint over `(throw, keep)` and the
    sweep has only the marginals, so

        P(throw | hero) ~ pair[a, b] * prod over h in hero of (1 - kept[a, b, h] / pair[a, b])

    to first order, ignoring correlation between the four kept cards. Measured at `STANDARD` that
    takes the error from 0.0909 to **0.0229**, against 0.0037 for sweeping per hero hand -- which
    is affordable for one hand at fifteen seconds and is four thousand core-hours over M14's
    962,988 hero classes. It works *better* at four suits than at two, 4x against 2.3x, which is
    what a first-order correction should do as the removed share of the deck shrinks.

    `tables` of `None` takes both uniformly, which is the placeholder a policy replaces. It is
    spelled as tables rather than as a second branch: a `pair` of ones and a `kept` of zeros make
    every throw equally likely and every remaining card an equal cut, which is what uniform means
    here, and §4.3 is written against components that grow a second path for the easy case.

    **Compiled, because the loop is the sweep.** It visits every pair the opponent could throw
    against every card that could then be cut, which is one `show.score` for each -- and a
    policy's `pair` is dense, so nothing is skipped. §4.3k records what that cost interpreted.
    """
    rules, counts, ranks, _, five = room
    pool = np.array(unseen(size, tuple(seen)), dtype=np.int64)
    pair, kept = _uniform(size) if tables is None else (tables.pair, tables.kept)
    five[0], five[1] = throw[0], throw[1]
    out = np.zeros(CRIB_SLOTS, dtype=np.float64)
    show.crib_over_throws(pool, np.array(tuple(seen), dtype=np.int64), pair, kept,
                          rules, counts, ranks, five, np.empty(pool.shape[0]), out)
    total = out.sum()
    return out / total if total > 0 else out


class PolicyTables:
    """
    Everything the discard needs to know about an opponent who plays `pick` (§4.2, §4.3e).

    One sweep yields all of it, which is why it is one object. For the **show**, by `NOBS` class:

      * `cond` is `P(NOBS class | PEGGING class)` -- the suit half, which the head's `PEGGING`
        axis cannot carry and which widening it to `NOBS` would cost 3.67x on every cell of the
        window to recover. Measured at 0.0079 points of opponent show at `STANDARD`, where
        flushes are a 0.0729 share of keeps, against 0.0531 at `NARROW` where they are half.
      * `tossed` is how often a keep scores each total against **its own discards**, which is
        what makes the starter pool right. A distribution and not a mean, so the repair can be
        made bin by bin and the opponent's show comes back as a spread (§4.3e, §4.3j).
      * `thrown` is that distribution's mean, derived rather than swept, so the two cannot drift.
      * `rows` is what each class representative scores against every starter, `-1` where the
        card is in the keep. Hero-independent, so it is built once here instead of per hand.

    For the **crib**, by the actual cards, because a crib reads suits across both throws and the
    cut together and no class of one throw alone can express that:

      * `pair[a, b]` is how often the policy throws exactly those two cards;
      * `kept[a, b, c]` is how often `c` was *kept* by a hand that threw them, which is what says
        `c` cannot be the cut.

    `pair` is the correction version_5 measured at 0.186 and 0.522 rating points for want of, and
    unlike the show it is **not** constant across the hero's fifteen splits -- it changes which
    one wins.

    And for the **belief**, over `PEGGING` classes:

      * `keeps` is how often the policy arrives at the play holding each rank multiset, which is
        also what the head takes as its root prior -- the one number the alternation passes back
        the other way (§4.3k).
      * `lift` is how much likelier the policy is to keep a rank multiset than chance would be.
        Not the probability itself: a probability swept over the whole deck has the wrong card
        removal baked in and cannot have it taken out again, while a *ratio* against chance
        leaves the removal to the half that knows how to recompute it (§4.3g). Derived from
        `keeps` rather than swept beside it.
    """

    __slots__ = ('size', 'cond', 'tossed', 'thrown', 'rows', 'reps', 'pair', 'kept', 'keeps',
                 'lift', 'from_six')

    def __init__(self, size: Size, cond, tossed, reps, pair, kept, keeps, from_six=None):
        self.size = size
        self.cond = cond
        self.tossed = tossed
        #: derived and not stored, so a caller cannot be handed a mean that disagrees with the
        #: spread it was taken from -- which is what keeps `value_of` an exact reading of
        #: `value_under` rather than a second estimate of the same term
        self.thrown = tossed @ np.arange(CRIB_SLOTS)
        self.rows = starter_rows(size, reps)
        self.reps = reps
        self.pair = pair
        self.kept = kept
        self.keeps = keeps
        chance = _chance(size, size.kept)
        mass = chance.sum()
        self.lift = np.zeros_like(chance)
        live = chance > 0
        if mass > 0:
            self.lift[live] = keeps[live] / (chance[live] / mass)
        self.from_six = from_six

    def __repr__(self) -> str:
        live = int((self.cond.sum(axis=1) > 0).sum())
        return (f'<PolicyTables {live} keep classes, '
                f'{int((self.pair > 0).sum())} throws the policy makes>')


def best_show_keeper(size: Size, room):
    """
    The placeholder policy: keep the four that count most, starter uniform over the rest.

    **Named a placeholder, as §4.2 requires.** It is a function of the keep alone, which is what
    makes a sweep affordable, and it is what §4.3e's measurements hold fixed. The suit conditional
    is the only part of the opponent's show that reads suits, so a policy valuing a flush through
    the crib as well would inflate it -- that is the one number in §4.3e not to assume transfers.
    """
    rules, counts, ranks, out, _ = room
    seen: dict = {}

    def mean_of(keep):
        if keep not in seen:
            show.against_every_starter(np.asarray(keep, dtype=np.int64), len(keep),
                                       rules, counts, ranks, False, out)
            live = out[out >= 0]
            seen[keep] = float(live.mean()) if live.size else 0.0
        return seen[keep]

    def pick(hand):
        best, mark = None, -1.0
        for keep, _ in splits(hand, size):
            got = mean_of(keep)
            if got > mark:
                best, mark = keep, got
        return best
    return pick


def _earliest(reps, other) -> list:
    """
    Two sweeps' class representatives, taking the one seen first wherever both saw a class.

    **Earlier wins so that a split sweep answers as the whole one did**: any member of a class
    scores what the class scores, so which is held changes nothing the show reads -- but it does
    change `starter_rows`'s identity, and a sharded sweep that agreed with a serial one up to a
    representative would be a thing nobody could check by comparing.
    """
    return [mine if mine is not None else theirs for mine, theirs in zip(reps, other)]


class Counts:
    """
    One sweep's raw tallies, before any of them is normalised (§4.3k).

    **Kept apart from `PolicyTables` so that two policies can be mixed.** Every table a policy
    produces is a *conditional* -- `P(NOBS | PEGGING)`, the cut odds, the thrown spread -- and
    averaging conditionals is not averaging the policies they came from: the right weight on each
    row is the mass that row was conditioned on, which normalising has already thrown away. Held
    as counts the mixture is addition, and the result is the table of a policy that plays one
    round's choice part of the time and another's the rest.

    That is what the alternation needs: an argmax against an argmax cycles, and mixing is what
    makes it settle (§4.3k).
    """

    __slots__ = ('size', 'cond', 'tossed', 'reps', 'pair', 'kept', 'from_six')

    def __init__(self, size: Size, cond, tossed, reps, pair, kept, from_six):
        self.size = size
        self.cond = cond
        self.tossed = tossed
        self.reps = reps
        self.pair = pair
        self.kept = kept
        self.from_six = from_six

    def __add__(self, other) -> 'Counts':
        """
        Two sweeps of different deals, as the one sweep of both. **This is what a shard is.**

        Addition and not a mixture: `blend` averages two *policies* and this concatenates two
        passes of one, so the second takes no share -- a shard of ten thousand deals and a shard
        of one thousand contribute what they saw. That is also why it is exact rather than close:
        every tally is a count, so a split sweep and a whole one agree to the last bit and a
        caller can check that rather than trust it.
        """
        if other.size != self.size:
            raise ValueError(f'{self.size} and {other.size} are not the same deck')
        return Counts(self.size, self.cond + other.cond, self.tossed + other.tossed,
                      _earliest(self.reps, other.reps), self.pair + other.pair,
                      self.kept + other.kept, self.from_six + other.from_six)

    def blend(self, other, share: float) -> 'Counts':
        """
        `self + (other - self) * share`, which at `share = 1 / t` is the running mean.

        §4.2b's schedule, on the other quantity that cycles. It was measured there against a
        damping rate at three settings, a prior seed at five and a geometric bound, and beat all
        of them while being the only one with nothing to tune.
        """
        return Counts(self.size,
                      self.cond + (other.cond - self.cond) * share,
                      self.tossed + (other.tossed - self.tossed) * share,
                      _earliest(self.reps, other.reps),
                      self.pair + (other.pair - self.pair) * share,
                      self.kept + (other.kept - self.kept) * share,
                      self.from_six + (other.from_six - self.from_six) * share)

    @property
    def keeps(self) -> np.ndarray:
        """
        How often the policy arrives at the play holding each rank multiset.

        Read off the counts rather than off `tables()`, because the alternation asks for it once
        a round a seat to measure how far the policy moved, and normalising the rest to answer
        that would rebuild a starter table nobody is going to read (§4.3k).
        """
        rows = self.cond.sum(axis=1)
        total = rows.sum()
        return rows / total if total > 0 else rows

    def tables(self) -> PolicyTables:
        """These counts normalised into everything the discard reads."""
        rows = self.cond.sum(axis=1, keepdims=True)
        mass = self.tossed.sum(axis=1, keepdims=True)
        return PolicyTables(
            self.size, np.divide(self.cond, rows, out=np.zeros_like(self.cond), where=rows > 0),
            np.divide(self.tossed, mass, out=np.zeros_like(self.tossed), where=mass > 0),
            self.reps, self.pair, self.kept, self.keeps, _rowwise(self.from_six))

    def __repr__(self) -> str:
        return f'<Counts over {self.cond.sum():.0f} deals>'


def sweep_tables(size: Size, pick, room, hands=None) -> PolicyTables:
    """`sweep_counts` normalised, which is what a caller that mixes nothing wants."""
    return sweep_counts(size, pick, room, hands).tables()


def sweep_counts(size: Size, pick, room, hands=None) -> Counts:
    """
    Every tally of `Counts`, from one pass over `hands` under the policy `pick`.

    `hands` defaults to every deal, which is exhaustive only at the reduced sizes -- a caller at
    `STANDARD` passes a sample, and §4.3e's figures come from 1.5 million of them.

    The tables are built together because they are one sweep: the thrown spread needs the
    discards the policy produced, which is exactly what the conditional's pass is already
    enumerating, and splitting them would walk the deals twice.
    """
    rules, counts, ranks, row, _ = room
    npeg = indexing.count(size, indexing.PEGGING, size.kept)
    nnob = indexing.count(size, indexing.NOBS, size.kept)
    cond = np.zeros((npeg, nnob), dtype=np.float64)
    #: **per total and not as a running sum**, so §4.3e's repair can be made bin by bin. The
    #: mean falls out of it and the old sum does not fall out of the mean
    tossed = np.zeros((nnob, CRIB_SLOTS), dtype=np.float64)
    reps: list = [None] * nnob
    pair = np.zeros((size.deck, size.deck), dtype=np.float64)
    kept = np.zeros((size.deck, size.deck, size.deck), dtype=np.float64)
    #: accumulated as a dict and handed to `_as_sparse`, which is where it becomes sparse --
    #: building it dense first would allocate the 270 MB the sparsity exists to avoid
    nsix = indexing.count(size, indexing.PEGGING, size.dealt)
    from_six: dict = {}
    hands = itertools.combinations(deck_of(size), size.dealt) if hands is None else hands
    for hand in hands:
        keep = pick(tuple(hand))
        at = indexing.index_of(size, indexing.NOBS, keep)
        mine = indexing.index_of(size, indexing.PEGGING, keep)
        cond[mine, at] += 1.0
        key = (indexing.index_of(size, indexing.PEGGING, tuple(hand)), mine)
        from_six[key] = from_six.get(key, 0.0) + 1.0
        if reps[at] is None:
            reps[at] = tuple(keep)
        show.against_every_starter(np.asarray(keep, dtype=np.int64), size.kept,
                                   rules, counts, ranks, False, row)
        held = set(keep)
        loose = sorted(card for card in hand if card not in held)
        for card in loose:
            tossed[at, min(int(row[card]), CRIB_SLOTS - 1)] += 1.0
        a, b = loose[0], loose[1]
        pair[a, b] += 1.0
        for card in keep:
            kept[a, b, card] += 1.0
    return Counts(size, cond, tossed, reps, pair, kept, _as_sparse(from_six, nsix, npeg))


def _as_sparse(counts: dict, tall: int, wide: int):
    """
    `{(six class, keep class): count}` as a sparse matrix, counts and not shares.

    Sparse because at `STANDARD` the dense form is 18,564 by 1,820 and **0.14% occupied** -- 270
    MB held to carry some fifty thousand numbers, since a six-card hand has only fifteen splits
    and most land in the same few classes. The contraction a belief needs is then a single
    matrix-vector product rather than a loop over rows, which is the lesson §4.1c, §4.3b and
    §4.2d each learned about loops: 1.1 ms against 112.6 ms, and 0.3 core-hours against 30 over
    M14's 962,988 hero classes.
    """
    if not counts:
        return sparse.csr_matrix((tall, wide))
    keys = sorted(counts)
    return sparse.csr_matrix(
        (np.array([counts[k] for k in keys], dtype=np.float64),
         (np.array([a for a, _ in keys]), np.array([b for _, b in keys]))),
        shape=(tall, wide))


def _rowwise(got):
    """A count matrix as one distribution a row, which is what a belief contracts against."""
    mass = np.asarray(got.sum(axis=1)).ravel()
    return sparse.diags(np.divide(1.0, mass, out=np.zeros_like(mass), where=mass > 0)) @ got


def starter_rows(size: Size, reps, room=None) -> np.ndarray:
    """
    What each class representative scores against every starter, `-1` where it holds the card.

    **Hero-independent**, which is the whole reason it is a table. What the hero's six changes is
    only which starters are *available*, and that is a mask over this row -- so the scoring runs
    once per class rather than once per class per hand, which is where `opponent_spread`'s cost
    used to be.
    """
    room = counting_room(size) if room is None else room
    rules, counts, ranks, row, _ = room
    out = np.full((len(reps), size.deck), -1, dtype=np.int64)
    for at, keep in enumerate(reps):
        if keep is None:
            continue
        show.against_every_starter(np.asarray(keep, dtype=np.int64), len(keep),
                                   rules, counts, ranks, False, row)
        out[at] = row[:size.deck]
    return out


def opponent_spread(size: Size, hero, tables: PolicyTables, belief) -> np.ndarray:
    """
    How often the opponent counts each total, from the hero's side of the table (§4.3e).

    **The starter pool is the whole difficulty.** The cut comes from the deck minus the hero's six
    *and the opponent's six*, but a class names only the four kept -- so the two discards would
    stay in as candidate starters. They are not two arbitrary cards: a policy throws what does not
    help the keep, so they are exactly the cuts that would have scored least, and leaving them in
    drags the estimate **down** on every hand. Measured at -0.1441 at `NARROW` and -0.0756 at
    `STANDARD`, both one-sided.

    Taking them back out at what they would have scored is an identity rather than a correction,
    and the error at keep level falls to zero. At class level it leaves 0.0042 at `STANDARD`,
    an 18x reduction and below the sampling floor §4.3e measures against.

    **Repaired bin by bin rather than at the mean**, which is what makes this a distribution and
    not a straddle around one. The pool's own counts minus what the policy threw, over the
    starters that are left:

        (pool - thrown * tossed[class]) / (n - thrown)

    `tossed` is `thrown` before it was contracted, so **before clipping the mean of this is the
    mean-level repair exactly**, term for term. `opponent_show` is this contracted, not a second
    estimate of the same thing.

    **A bin can come out negative and is clipped there**, which is the one thing that does move
    the mean. `tossed` is swept globally while the pool is this hero's, so the sweep can report a
    total the hero's pool has no starter for. Clipping and renormalising is the only repair that
    leaves a distribution, and §4.3e's rung is re-measured against it rather than assumed
    unchanged: it touches 0.2% of the mass at `NARROW` and 0.9% at `CRAMPED`, and the shape
    improves at both.

    **It is accurate in proportion to the deck.** The correction removes `dealt - kept` starters
    from the pool, so what matters is how large a share of the pool that is: two of forty-two at
    `STANDARD`, two of sixteen at `NARROW`, two of **eight** at `CRAMPED`, whose eighteen-card
    deck leaves the hero facing twelve. Measured against an exact enumeration under the same
    policy the gap is 0.004, 0.076 and 0.40 respectively -- so `CRAMPED` is the wrong size to
    judge this term at, and a test there should pin the structure rather than the number.
    """
    blocked = np.zeros(size.deck, dtype=bool)
    blocked[list(hero)] = True
    out = np.zeros(CRIB_SLOTS)
    #: the belief is over `PEGGING` classes and the show reads `NOBS` ones, so the two contract
    #: here once rather than inside the loop -- §6.3's ladder is what makes that a matrix product
    weight = np.asarray(belief) @ tables.cond
    #: the loop below, compiled and bit for bit the same (`jit/fold.py`)
    fold.opponent_bins(weight, tables.rows, tables.tossed, blocked, size.thrown, out)
    total = out.sum()
    return out / total if total > 0 else out


def _opponent_spread_loop(size: Size, hero, tables: PolicyTables, belief) -> np.ndarray:
    """`opponent_spread` as the interpreter ran it, kept as the compiled kernel's reference."""
    thrown = size.thrown
    blocked = np.zeros(size.deck, dtype=bool)
    blocked[list(hero)] = True
    out = np.zeros(CRIB_SLOTS)
    weight = np.asarray(belief) @ tables.cond
    for nob in np.flatnonzero(weight):
        row = tables.rows[nob]
        live = row[(row >= 0) & ~blocked]
        n = live.shape[0]
        if n <= thrown:
            continue
        pool = np.bincount(np.minimum(live, CRIB_SLOTS - 1),
                           minlength=CRIB_SLOTS).astype(np.float64)
        fixed = (pool - thrown * tables.tossed[nob]) / (n - thrown)
        np.clip(fixed, 0.0, None, out=fixed)
        mass = fixed.sum()
        if mass > 0:
            out += float(weight[nob]) * (fixed / mass)
    total = out.sum()
    return out / total if total > 0 else out


def opponent_show(size: Size, hero, tables: PolicyTables, belief) -> float:
    """What the opponent counts at the show, as a mean -- `opponent_spread` contracted."""
    return float(opponent_spread(size, hero, tables, belief) @ np.arange(CRIB_SLOTS))


class Terms:
    """One split's four pieces, kept apart so the objective can be a parameter (§4.3)."""

    __slots__ = ('keep', 'throw', 'pegging', 'boards', 'own_show', 'their_show', 'crib')

    def __init__(self, keep, throw, pegging, own_show, their_show, crib, boards=()):
        self.keep = keep
        self.throw = throw
        #: the hero's pegging differential, from a solved head against the belief
        self.pegging = pegging
        #: and the same play as `(board it left, how often)` -- what a curved `W` needs, since
        #: a differential cannot be walked on from and a mean cannot cross a target (§4.3j)
        self.boards = boards
        #: a distribution over totals, not a mean. Under an affine objective the two are the
        #: same number; under any other the mean is a hand that never gets played
        self.own_show = own_show
        #: what the opponent counts (§4.3e). **The same for all fifteen splits**, since all six
        #: of the hero's cards are unavailable as the cut whichever two go to the crib -- so it
        #: cannot change which split wins and is carried for the absolute value, and for a curved
        #: `W` where a constant shifting both totals still decides who crossed first
        self.their_show = their_show
        #: the crib's distribution over totals, unsigned -- whose it is, is the seat's business
        self.crib = crib

    def mean(self, which) -> float:
        """One of the three distributions as its mean, which is all an affine `W` reads."""
        return float(getattr(self, which) @ np.arange(CRIB_SLOTS))

    def __repr__(self) -> str:
        return (f'<Terms keep {self.keep} peg {self.pegging:+.3f} '
                f"show {self.mean('own_show'):.3f}-{self.mean('their_show'):.3f} "
                f"crib {self.mean('crib'):.3f}>")


def terms_for(size: Size, hand, seat: int, pairs, axes, belief=None, room=None,
              tables: PolicyTables = None, spread=None) -> tuple:
    """
    Every split of `hand`, priced into its three parts.

    `pairs` is `solver.Compiled.pair_values` and `axes` is its `pair_axes` -- which class each row
    and column is. **They are not the same thing as the class index.** §4.4a compacts every axis
    to what is admissible, so a size whose suits cannot deal some multiset has fewer rows than
    classes, and indexing the matrix by class would read a neighbour's value. It costs nothing to
    carry the mapping and it is silent to get wrong.

    The belief is derived from `tables` where they are given and from chance where they are not,
    so that **one opponent is described throughout**: a belief at chance beside a suit conditional
    and a crib table from a policy is two different opponents averaged together, which is the
    incoherence §4.3g records. Passing a belief in overrides both.

    `tables` is the policy sweep. Without it the opponent's show is zero, which ranks the fifteen
    correctly and is not an absolute differential; with it, both.
    """
    room = counting_room(size) if room is None else room
    belief = keep_belief(size, hand, tables=tables) if belief is None else belief
    mine, opposite = (axes[0], axes[1]) if seat == PONE else (axes[1], axes[0])
    where = np.full(indexing.count(size, indexing.PEGGING, size.kept), -1, dtype=np.int64)
    where[mine] = np.arange(mine.shape[0])
    #: the belief is over every class; the matrix knows only the admissible ones, and a class it
    #: does not carry is one the deck cannot deal, which the belief already weights at zero
    folded = belief[opposite]
    #: one distribution for all fifteen, so it is computed once rather than per split. Without
    #: tables the term is not modelled, which is the opponent counting nothing -- a point mass
    #: at zero and not an empty row, since a walk multiplies by it rather than adding it
    theirs = np.zeros(CRIB_SLOTS)
    if tables is None:
        theirs[0] = 1.0
    else:
        theirs = opponent_spread(size, hand, tables, belief)
    out = []
    for keep, throw in splits(hand, size):
        at = int(where[indexing.index_of(size, indexing.PEGGING, keep)])
        if at < 0:
            raise ValueError(f'{keep} is a holding this window never admits')
        #: `pairs` is the pone's differential, so the dealer reads the column and flips the sign
        peg = float(pairs[at] @ folded) if seat == PONE else -float(pairs[:, at] @ folded)
        out.append(Terms(keep, throw, peg, show_spread(size, keep, hand, room),
                         theirs, crib_spread(size, throw, hand, room, tables),
                         boards_for(spread, seat, at, folded)
                         if spread is not None else ()))
    return tuple(out)


def boards_for(spread, seat: int, at: int, folded) -> tuple:
    """
    One keep's play, as `(board it left, how often)`, with the opponent averaged out.

    `spread` is `solver.Compiled.pair_spread`, which is per *pair* of deals; a discard knows its
    own four cards and a belief over the other four, so the opponent's axis contracts here. The
    board is the pone's points and the dealer's, in that order, whichever chair the hero is in --
    §5.3's seats are seats and not sides.
    """
    start, board, mass = spread
    acc = np.zeros(packing.BOARD * packing.BOARD)
    keys = np.zeros(acc.shape[0], dtype=np.int64)
    many = fold.board_fold(start, board, mass, np.ascontiguousarray(folded, dtype=np.float64),
                           at, seat == PONE, folded.shape[0], acc, keys)
    return tuple((int(key), float(acc[key])) for key in keys[:many])


def _boards_for_loop(spread, seat: int, at: int, folded) -> tuple:
    """`boards_for` as the interpreter ran it, kept as the compiled kernel's reference."""
    start, board, mass = spread
    cols = folded.shape[0]
    got: dict = {}
    for other in np.flatnonzero(folded):
        here = at * cols + int(other) if seat == PONE else int(other) * cols + at
        share = float(folded[other])
        for packed, weight in zip(board[start[here]:start[here + 1]],
                                  mass[start[here]:start[here + 1]]):
            got[int(packed)] = got.get(int(packed), 0.0) + share * float(weight)
    return tuple(sorted(got.items()))


def show_spread(size: Size, keep, seen, room) -> np.ndarray:
    """
    How often a keep counts each total, over every starter the hero cannot rule out.

    `show_mean`'s distribution, which is what a curved `W` needs: a hand near the target is
    decided by whether the show *crossed*, and the show that crosses on one starter in six is
    not the show that averages to the same number every time.
    """
    rules, counts, ranks, out, _ = room
    show.against_every_starter(np.asarray(keep, dtype=np.int64), len(keep),
                               rules, counts, ranks, False, out)
    got = np.zeros(CRIB_SLOTS)
    blocked = set(seen)
    for starter in range(size.deck):
        if starter in blocked or out[starter] < 0:
            continue
        got[min(int(out[starter]), CRIB_SLOTS - 1)] += 1.0
    total = got.sum()
    return got / total if total else got


def value_under(size: Size, terms, seat: int, table, board=(0, 0)) -> np.ndarray:
    """
    Each split's value with `W` applied **once, to a whole hand** (§4.3j).

    §4.3g's refusal stated the problem: under a curved `W` the pegging term arrives as a win
    probability and the show and crib as points, and there is nothing to add them to. The fix is
    not to add them at all. The play arrives as the **board it left behind**, §5.3's remaining
    events are walked on from there in order, and `W` reads the total once at the end.

    **Order, not sum, because the hand can end partway.** The pone shows, then the dealer, then
    the crib -- and a seat that reaches the target on its show takes the hand, with everything
    after it never earned. `hand.walk` is the rule; this is the same walk vectorised over the
    four distributions, which is why it is arithmetic here rather than a call per combination.

    `board` is where the hand stands **after the heels**, since the pegging spread was solved
    against that board; `terms[i].boards` is what the play paid on top of it.

    The affine case comes back through `value_of`, which is this with a differential table --
    the EV model as a special case of one path rather than a second path (§4.3).
    """
    target = size.target
    high = table.shape[0] - 1
    points = np.arange(CRIB_SLOTS)
    got = np.zeros(len(terms))
    for at, one in enumerate(terms):
        #: §5.3's order is by seat and not by who the hero is, so the hero's own show is the
        #: first or the second row depending on which chair it is sitting in
        first = one.own_show if seat == PONE else one.their_show
        second = one.their_show if seat == PONE else one.own_show
        live_x = np.flatnonzero(first)
        live_y = np.flatnonzero(second)
        live_z = np.flatnonzero(one.crib)
        px, py, pz = first[live_x], second[live_y], one.crib[live_z]
        total = 0.0
        for packed, weight in one.boards:
            pone = board[0] + int(packed) // packing.BOARD
            dealer = board[1] + int(packed) % packing.BOARD
            if pone >= target or dealer >= target:
                #: the play itself ended the hand, so no show is ever counted
                total += weight * table[min(pone, high), min(dealer, high)]
                continue

            a = pone + points[live_x]
            over_x = a >= target
            total += weight * float(px[over_x] @ table[np.minimum(a[over_x], high), dealer])

            rest = ~over_x
            if not rest.any():
                continue
            b = dealer + points[live_y]
            over_y = b >= target
            here = np.minimum(a[rest], high)
            if over_y.any():
                block = table[np.ix_(here, np.minimum(b[over_y], high))]
                total += weight * float(px[rest] @ block @ py[over_y])

            left = ~over_y
            if not left.any():
                continue
            c = b[left][:, None] + points[live_z][None, :]
            block = table[here[:, None, None], np.minimum(c, high)[None, :, :]]
            total += weight * float(np.einsum('i,ijk,j,k->', px[rest], block, py[left], pz))
        got[at] = total
    return got


def value_of(terms, seat: int) -> np.ndarray:
    """
    The hero's differential for each split, **under the expected-points objective**.

    Affine, so the terms add and each distribution collapses to its mean -- which is a property
    of this objective and not of the terms, which carry the distributions. The dealer takes the
    crib and the pone concedes it.

    **Not a second path.** `value_under` is the general form and this is what it comes to when
    `W` is a differential, which `tests/model/test_discard.py` asserts exactly. It is kept
    because it is the only reading available without a spread, and a caller with one should
    use the walk.
    """
    sign = 1.0 if seat == DEALER else -1.0
    return np.array([one.pegging + one.mean('own_show') - one.mean('their_show')
                     + sign * one.mean('crib') for one in terms])


def split_values(size: Size, hand, seat: int, pairs, axes, belief=None, room=None,
                 tables: PolicyTables = None, spread=None, table=None, board=(0, 0)) -> dict:
    """
    What every split is worth **to `seat`**, as `{(keep, throw): value}`.

    With a `table` and a `spread` this is `value_under` -- `W` read once over a whole hand, which
    is the only form that is right for an objective that bends. Without them it is `value_of`,
    the expected-points reading of the same terms.

    **The values are the product and `choose` is the reading**, which is the shape
    `model/decision.py` already has: `action_values` prices and `best_action` derives. A stage
    that returned only its argmax would force a served bot to recompute the prices to say what
    the alternatives were worth, and that second path is what §4.6 is written against.

    **Oriented to the seat asking**, like `value_of` and unlike `value_under`, whose pone-side
    reading is flipped here. A caller wanting §4.2's one orientation converts once -- which is
    what `bot/serving.pone_side` is -- rather than each stage picking a convention.
    """
    got = terms_for(size, hand, seat, pairs, axes, belief, room, tables, spread)
    if table is None:
        value = value_of(got, seat)
    else:
        #: the walk reports the pone's side of the board, so the dealer reads it the other way
        value = value_under(size, got, seat, table, board)
        value = value if seat == PONE else -value
    return {(one.keep, one.throw): float(worth) for one, worth in zip(got, value)}


def choose(size: Size, hand, seat: int, pairs, axes, belief=None, room=None,
           tables: PolicyTables = None, spread=None, table=None, board=(0, 0)):
    """
    The split this model keeps, as `(keep, throw)`. Ties go to the first, which is arbitrary.

    Derived from `split_values` rather than computed beside it, so what this plays and what the
    model says each split is worth cannot come apart.
    """
    got = split_values(size, hand, seat, pairs, axes, belief, room, tables, spread, table, board)
    return max(got, key=got.get)
