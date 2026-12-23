"""
The frozen continuation past the window (DESIGN.md §5.5, §5.6, §6.4).

§5.5 splits the play at ply 4. Plies 1 to 4 are solved exactly by CFR (M10); plies 5 to 8 are **not
solved** -- their value is defined as what the hand yields when *both seats play the tabular model to
the end*. This module is that definition, executed.

**It is score-free, and that is a constraint rather than a convenience** (§5.5). What comes back is a
point *pair*, never a win probability: the board enters only at §5.6's leaf, where a pair plus a
board becomes a value. That separation is what lets one continuation serve all 14,641 boards (§5.8)
instead of being recomputed per board, and §6's redesign has to preserve it.

**It is an expectation over the belief priors, not a minimax.** Neither seat is shown the other's
cards. The value is computed for a *pair* of holdings because that is what the head integrates over,
but each decision inside it is taken from the acting seat's own information set -- the same key the
trainer used, through the same `tabular.decide`. A tail valued by revealing both hands would bound a
different game, and a window solved against it would inherit the optimism silently.

**Ties are averaged, not broken.** The policy is served greedily, but a greedy argmax returns the
*first* maximum -- so without this the continuation would be decided by the order ranks happen to be
enumerated in at **31.6% of decisions**, biased toward low ranks. Every tied line is followed and
the results averaged, which is why a value here is fractional.

**It reuses the trainer's decision, it does not re-implement it.** `tabular.decide` is one function
with two callers. Two loops that agreed today would be two policies tomorrow, and a continuation that
has drifted from the trained model gives the head leaf values for a game nobody plays.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from version_5.src.jit import leaf as leafkernel
from version_5.src.jit import play as kernel
from version_5.src.model import board as boardmod
from version_5.src.model import tabular

#: `points` slots, matching `jit.hand`'s seat order
PONE, DEALER = 0, 1

#: `float32`: a quarter-point `uint8` fits the EV leaf exactly but not `W`, where 1/255 is coarser
#: than §4.5's 1e-3 budget, and §5.1 makes the objective a parameter.
STORED = np.float32

#: how many tie lines and pending plans one cell is allowed. Measured at **3.27 lines a cell** with
#: a trained model, so these are generous; they are checked and not assumed, because a truncated
#: enumeration is a wrong expectation that looks like a fast one
LINES = 512
STACK = 512


@njit(cache=True)
def resolve(hands, series, state, rules, offsets, binom, keys, stamps, generation, value,
            awards, held, acts, scores, weights, choice, points, plan, sizes, ladder,
            fallback):
    """
    Play one line to the end, taking `plan[i]` at the `i`-th tie, and report what it met.

    The arrays are the caller's and are **written in place** -- `hands`, `series` and `state` come
    out as the finished play, so a caller evaluating many lines snapshots them first.

    `sizes[i]` is filled with how many actions were tied at the `i`-th tie, which is what lets the
    caller weight this line and enumerate the rest. Returns `(unvisited, ties)`: the coverage count
    §6.1 asks a served model to report, and how many tie points this line passed through.

    **`ladder` is filled as the line is played, not afterwards** (§5.6). It records the dealer's
    running total at the moment the pone first reached each score, which is what decides who crossed
    first when both would -- and a point pair cannot say. It is the same representation
    `jit/leaf.compile_leaf` builds from a recorded sequence; built here directly because the tail
    never keeps the sequence, only the running totals.

    **A line, not the answer.** The continuation is an *expectation* (§5.5) and a tie is where the
    model genuinely has no preference, so one line is one outcome of several. `Tail.of` averages
    them; taking the first maximum instead would let the order ranks happen to be enumerated in
    decide a third of the tail.
    """
    points[PONE] = 0
    points[DEALER] = 0
    ladder[0] = 0
    unvisited = 0
    ties = 0

    while not kernel.spent(hands):
        # a resumed line can open with the acting seat unable to play, which a line walked from
        # the start never can -- `jit.play.settle` says why, and awards the go in sequence so the
        # ladder records it before anything the continuation scores afterwards
        pending = kernel.settle(hands, state, rules, awards)
        for k in range(pending):
            seat = awards[k, kernel.SEAT]
            gained = awards[k, kernel.POINTS]
            if seat == PONE:
                for a in range(points[PONE] + 1, points[PONE] + gained + 1):
                    if a < ladder.shape[0]:
                        ladder[a] = points[DEALER]
            points[seat] += gained
        if pending > 0 and kernel.spent(hands):
            break

        unvisited += tabular.decide(hands, series, state, rules, offsets, binom, keys, stamps,
                                    generation, value, held, acts, scores, weights, 0.0, choice,
                                    fallback)
        tied = choice[tabular.TIED]
        at = choice[tabular.CARD]
        if tied > 1:
            if ties < sizes.shape[0]:
                sizes[ties] = tied
            pick = plan[ties] if ties < plan.shape[0] else 0
            ties += 1

            # the `pick`-th action sharing the top value. Scanned over `n_acts` and not over the
            # buffer: `scores` and `acts` are sized for the largest hand, and the entries past the
            # action count are whatever the last decision left there.
            n_acts = choice[tabular.ACTS]
            top = scores[choice[tabular.ACTION]]
            wanted = acts[choice[tabular.ACTION]]
            seen = 0
            for a in range(n_acts):
                if scores[a] == top:
                    if seen == pick:
                        wanted = acts[a]
                        break
                    seen += 1
            seat = state[kernel.TURN]
            found = kernel.slot_of_rank(hands[seat], wanted, rules[kernel.SUITS])
            if found >= 0:
                at = found

        got = kernel.lay(hands, series, state, at, rules, awards)
        for k in range(got):
            seat = awards[k, kernel.SEAT]
            gained = awards[k, kernel.POINTS]
            if seat == PONE:
                # every total the pone passes through was first reached now, with the dealer
                # holding what it holds now -- awards are never simultaneous (§5.6)
                for a in range(points[PONE] + 1, points[PONE] + gained + 1):
                    if a < ladder.shape[0]:
                        ladder[a] = points[DEALER]
            points[seat] += gained

    return unvisited, ties


@njit(cache=True)
def walk(hands0, series0, state0, rules, offsets, binom, keys, stamps, generation, value,
         awards, held, acts, scores, weights, choice, points, plan, sizes, ladder,
         hands, series, state, carried_pone, carried_dealer, before,
         stack_plan, stack_depth, stack_weight,
         out_pone, out_dealer, out_ladder, out_weight, fallback):
    """
    Every tie line of the continuation, composed onto the window's order. Returns how many.

    **The tie walk, moved inside the compiler.** `Tail.of` does this in Python, which costs a numba
    entry per line -- measured at **1.33 us of dispatch against 0.85 us of work**, with a cell
    running 3.27 lines. Fusing the walk takes a boundary cell from 23.6 us to about 2.8, which is
    §6.8's rule about optimizing the resource that binds: here it was the language boundary, not the
    arithmetic.

    The prefix stack is arrays rather than tuples, which is what numba can carry. Both bounds are
    known from the rules: a plan is at most one pick per lay, and the lines are bounded by the tie
    count. Running out of either returns a negative rather than truncating -- a boundary cell short
    of a line is a wrong expectation, not a slow one.

    Returns `-1` if `out_*` is too small for the lines, `-2` if the stack is.
    """
    top = 1
    stack_depth[0] = 0
    stack_weight[0] = 1.0
    n = 0

    while top > 0:
        top -= 1
        depth = stack_depth[top]
        share = stack_weight[top]
        for i in range(plan.shape[0]):
            plan[i] = stack_plan[top, i] if i < depth else 0

        hands[:] = hands0
        series[:] = series0
        state[:] = state0
        for i in range(ladder.shape[0]):
            ladder[i] = 0
        for i in range(sizes.shape[0]):
            sizes[i] = 0

        resolve(hands, series, state, rules, offsets, binom, keys, stamps, generation, value,
                awards, held, acts, scores, weights, choice, points, plan, sizes, ladder,
                fallback)
        ties = 0
        for i in range(sizes.shape[0]):
            if sizes[i] > 0:
                ties = i + 1

        if ties <= depth:
            if n >= out_pone.shape[0]:
                return -1
            # §5.6's join: below the window's total the window's own order, above it the
            # continuation's, offset by what each seat already held
            out_pone[n] = carried_pone + points[PONE]
            out_dealer[n] = carried_dealer + points[DEALER]
            for a in range(out_ladder.shape[1]):
                out_ladder[n, a] = 0
            for a in range(carried_pone + 1):
                if a < out_ladder.shape[1] and a < before.shape[0]:
                    out_ladder[n, a] = before[a]
            for a in range(1, points[PONE] + 1):
                if carried_pone + a < out_ladder.shape[1]:
                    out_ladder[n, carried_pone + a] = carried_dealer + ladder[a]
            out_weight[n] = share
            n += 1
            continue

        spread = sizes[depth]
        for pick in range(spread):
            if top >= stack_depth.shape[0]:
                return -2
            for i in range(depth):
                stack_plan[top, i] = plan[i]
            stack_plan[top, depth] = pick
            stack_depth[top] = depth + 1
            stack_weight[top] = share / spread
            top += 1
    return n


@dataclass(frozen=True, slots=True)
class Pair:
    """
    What a continuation yields: expected points to each seat, and what the model did not know.

    **Fractional, and that is the point** (§5.5). The continuation is an *expectation*, and wherever
    the frozen policy ties the expectation averages the tied lines -- version_4 records the same
    thing, that "a tail expectation is fractional wherever the frozen policy ties". An integral value
    here would mean ties were being resolved by something other than the model, which for a greedy
    argmax is the order the ranks were enumerated in.

    **No board and no win probability.** §5.6 owns the conversion, and keeping it out of here is
    what makes one evaluation reusable across every board in the lattice.
    """

    pone: float
    dealer: float
    unvisited: float
    #: how many distinct lines the expectation averaged. One means the model had a preference
    #: everywhere; more means it tied somewhere and this is a genuine mixture
    lines: int = 1

    @property
    def differential(self) -> float:
        """The pone's expected point differential -- the objective §5.1 calls the EV one."""
        return self.pone - self.dealer

    @property
    def mixed(self) -> bool:
        """Whether the model tied anywhere on the way, so this value averages more than one line."""
        return self.lines > 1

    def __repr__(self) -> str:
        return f'<pone {self.pone:.3f}, dealer {self.dealer:.3f} over {self.lines} line(s)>'


class Tail:
    """
    The continuation, evaluated on demand from a trained model.

    §5.5 calls the continuation *precomputed*, and at the standard size it becomes a table -- but a
    table of what this returns, built by calling it. The evaluation is the definition; the table is
    a cache of it (§6.7), and building one before the thing it caches is agreed with the rules would
    be caching an unverified answer.

    **Ties are averaged, not broken.** A greedy argmax takes the first maximum, so the tail would
    otherwise be decided by rank order at every tie -- measured at **31.6% of decisions**, most of
    them keys the model has never seen, where every action scores zero and so everything ties. That
    is not a policy, and it is not even neutral: it favours low ranks, which in cribbage means low
    cards.
    """

    __slots__ = ('model', '_awards', '_fallback', '_held', '_acts', '_scores', '_weights',
                 '_choice',
                 '_points', '_plan', '_sizes', '_ladder', '_hands', '_series', '_state',
                 '_stack_plan', '_stack_depth', '_stack_weight', '_out', '_start', '_rules')

    def __init__(self, model: tabular.Tabular):
        self.model = model
        size = model.size
        self._awards = np.zeros((kernel.MAX_AWARDS, 3), dtype=np.int64)
        #: scratch for pricing lays never made, kept apart from `_awards`, which holds lays made
        self._fallback = np.zeros((kernel.MAX_AWARDS, 3), dtype=np.int64)
        self._held = np.zeros(size.kept, dtype=np.int64)
        self._acts = np.zeros(size.kept, dtype=np.int64)
        self._scores = np.zeros(size.kept, dtype=np.float64)
        self._weights = np.zeros(size.kept, dtype=np.float64)
        self._choice = np.zeros(6, dtype=np.int64)
        self._points = np.zeros(2, dtype=np.int64)
        self._plan = np.zeros(2 * size.kept, dtype=np.int64)
        self._sizes = np.zeros(2 * size.kept, dtype=np.int64)
        self._ladder = leafkernel.ladder_for(size)
        #: the play `resolve` writes through. Reused rather than allocated per line: a cell runs
        #: three lines on average and each was allocating three arrays to hold eight cards
        self._hands = np.zeros((2, size.kept), dtype=np.int64)
        self._series = np.zeros(2 * size.kept, dtype=np.int64)
        self._state = np.zeros(kernel.STATE_SLOTS, dtype=np.int64)

        #: the fused walk's working space. `LINES` and `STACK` bound what the rules can produce:
        #: a plan holds one pick per lay, and both are checked rather than trusted -- `walk`
        #: returns a negative rather than dropping a line, since a missing line is a wrong
        #: expectation and not a slow one
        depth = 2 * size.kept
        self._stack_plan = np.zeros((STACK, depth), dtype=np.int64)
        self._stack_depth = np.zeros(STACK, dtype=np.int64)
        self._stack_weight = np.zeros(STACK, dtype=np.float64)
        self._rules = kernel.rules_of(size)
        self._start = (np.full((2, size.kept), kernel.EMPTY, dtype=np.int64),
                       np.zeros(2 * size.kept, dtype=np.int64),
                       np.zeros(kernel.STATE_SLOTS, dtype=np.int64))
        self._out = (np.zeros(LINES, dtype=np.int64), np.zeros(LINES, dtype=np.int64),
                     np.zeros((LINES, leafkernel.ladder_for(size).shape[0]), dtype=np.int64),
                     np.zeros(LINES, dtype=np.float64))

    def _line(self, play, prefix) -> tuple:
        """One line, following `prefix` at the ties it reaches. Returns what it met."""
        model = self.model
        # **copied into buffers, not allocated.** `resolve` writes its arrays in place, so a caller
        # evaluating many lines has to snapshot -- but the snapshot can reuse one buffer, and this
        # runs 307 million times when the boundary is built
        hands, series, state = self._hands, self._series, self._state
        hands[:] = play.hands
        series[:] = play.series
        state[:] = play.state
        self._plan[:] = 0
        self._sizes[:] = 0
        self._ladder[:] = 0
        for i, pick in enumerate(prefix):
            self._plan[i] = pick

        unvisited, ties = resolve(
            hands, series, state, play.rules, model._offsets, model._binom,
            model.keys, model.stamps, model.generation, model.value,
            self._awards, self._held, self._acts, self._scores, self._weights,
            self._choice, self._points, self._plan, self._sizes, self._ladder,
            self._fallback)
        # the ladder is copied only as far as the pone actually reached. `ladder_for` sizes a
        # buffer against the rules' loose bound -- 245 entries where a continuation uses about three
        pone = int(self._points[PONE])
        return (pone, int(self._points[DEALER]), int(unvisited), int(ties),
                self._sizes.copy(), self._ladder[:pone + 1].copy())

    def of(self, play, value=None):
        """
        What this `Play` leads to, averaged over every line the frozen model ties on.

        Depth-first over the tie-break plans: run a line, and where it meets a tie the plan does not
        yet cover, branch into each tied action with equal weight. The tail is at most `2 * kept`
        lays with at most `kept` actions apiece, so the enumeration is bounded and exact -- no
        sampling, and the same value every time, which is what the head needs of a boundary.

        `value` is §5.1's leaf functional, taking `(pone points, dealer points, ladder)`. Without one
        this returns a `Pair` and the board never enters, which is what keeps the continuation
        score-free and reusable across all 14,641 boards (§5.5).

        **With one, the objective is applied per line and the *values* are averaged** -- not the
        points. For an affine `f` the two are identical; for `W` they are not, and averaging the
        points first would value a mixture of outcomes as though it were one certain outcome. That is
        §3.5's point about why the linearity shortcuts do not survive the objective, arriving in the
        one place it is easiest to miss.

        The play is **copied** rather than advanced: a caller asking what a position is worth should
        get an answer, not a finished hand.
        """
        pone = dealer = unvisited = got = 0.0
        lines = 0
        stack = [((), 1.0)]

        while stack:
            prefix, weight = stack.pop()
            got_pone, got_dealer, missed, ties, sizes, ladder = self._line(play, prefix)
            if ties <= len(prefix):
                pone += weight * got_pone
                dealer += weight * got_dealer
                unvisited += weight * missed
                if value is not None:
                    got += weight * value(got_pone, got_dealer, ladder)
                lines += 1
                continue
            # the first tie this plan does not cover: branch into each tied action equally
            spread = int(sizes[len(prefix)])
            for pick in range(spread):
                stack.append((prefix + (pick,), weight / spread))

        return Pair(pone, dealer, unvisited, lines) if value is None else got

    def resume(self, pone_keep, dealer_keep, node=None):
        """
        A play resumed at a window node, in this tail's own buffers.

        Built here rather than by the caller because the boundary asks for one per cell and
        `jit.play.opening` allocates three arrays a time -- 20% of a cell once the walk was fused.
        The arrays are only read by `walk`, which copies into its own, so one set serves every cell.
        """
        # sorted, for the reason `jit.play.opening` gives: the action set is built in hand order
        # and the policy's values are indexed by action position, so an unsorted hand plays a
        # different card. This builds the same arrays `opening` does and so carries the same
        # precondition -- it exists only to avoid `opening`'s allocation, not to relax it.
        self._start[0][:] = kernel.EMPTY
        self._start[0][0, :len(pone_keep)] = sorted(pone_keep)
        self._start[0][1, :len(dealer_keep)] = sorted(dealer_keep)
        self._start[1][:] = 0
        self._start[2][:] = 0
        kernel.restart(self._start[1], self._start[2])
        if node is not None:
            for i, rank in enumerate(node.series):
                self._start[1][i] = rank
            self._start[2][kernel.SERIES_N] = len(node.series)
            self._start[2][kernel.TOTAL] = node.count
            self._start[2][kernel.TURN] = node.turn
            self._start[2][kernel.LAST] = node.last
        return self._start

    def outcomes(self, play, carried=(0, 0), order=None):
        """
        Every tie line, through the fused walk. `(pone, dealer, ladder, weight)`, board-free.

        The compiled counterpart of `of`: the same enumeration and the same answer, with the tie walk
        inside the kernel instead of around it. `of` stays for callers that want a `Pair` or an
        objective applied per line; this is what the boundary builds from.

        `play` is anything exposing `hands`, `series` and `state` -- a `Position`, or the triple
        `resume` hands back.
        """
        hands0, series0, state0 = (play if isinstance(play, tuple)
                                   else (play.hands, play.series, play.state))
        width = self._ladder.shape[0]
        before = np.zeros(width, dtype=np.int64) if order is None else np.asarray(order)[:width]
        pone, dealer, ladder, weight = self._out
        model = self.model
        got = walk(hands0, series0, state0, self._rules,
                   model._offsets, model._binom, model.keys, model.stamps, model.generation,
                   model.value, self._awards, self._held, self._acts, self._scores,
                   self._weights, self._choice, self._points, self._plan, self._sizes,
                   self._ladder, self._hands, self._series, self._state,
                   int(carried[0]), int(carried[1]), before,
                   self._stack_plan, self._stack_depth, self._stack_weight,
                   pone, dealer, ladder, weight, self._fallback)
        if got == -1:
            raise ValueError(f'more than {LINES} tie lines at one cell -- raise `tail.LINES`')
        if got == -2:
            raise ValueError(f'more than {STACK} pending plans -- raise `tail.STACK`')
        reach = int(pone[:got].max()) + 1
        return (pone[:got].copy(), dealer[:got].copy(),
                ladder[:got, :reach].copy(), weight[:got].copy())

    def __repr__(self) -> str:
        return f'<Tail over {self.model!r}>'


@dataclass(frozen=True, slots=True)
class Position:
    """
    A play reconstructed at a window leaf: the arrays `resolve` walks, and nothing else.

    `Tail` takes whatever exposes `hands`, `series`, `state` and `rules`, so this is that surface
    rather than a `rules.play.Play` -- a `Play` starts a hand and this starts mid-series, and giving
    `Play` a constructor for a position nobody actually reached would put a state the rules cannot
    produce inside the rules engine.
    """

    hands: np.ndarray
    series: np.ndarray
    state: np.ndarray
    rules: np.ndarray
    size: object


def cards_for(mine, theirs, size) -> tuple[list[int], list[int]]:
    """
    Concrete cards for two rank multisets, with no card in both hands.

    **Any representative will do and that is the point** (§3.2): the play reads no suit, so a
    holding is its rank multiset and the tail's answer cannot depend on which suits were picked.
    Suits are handed out per rank across both seats so that the two hands stay disjoint, which is
    the one thing a representative does have to respect.
    """
    used: dict[int, int] = {}
    out = []
    for ranks in (mine, theirs):
        got = []
        for rank in ranks:
            suit = used.get(rank, 0)
            used[rank] = suit + 1
            got.append(rank * size.suits + suit)
        out.append(got)
    return out[0], out[1]


def boundary(tail: 'Tail', size, objective=None):
    """
    A `leaf_value` for `head.Head`, valued by the frozen continuation (§5.5, §5.6).

    **This is the seam §5.5 describes, and until M12 it was never wired.** The head solves plies 1
    to 4 *against* a fixed tail; solving it against a zero leaf instead is a different game, and one
    whose reported pegging value is the window's four plies rather than the hand's eight. §7.4's
    audit is what made that visible: the model said 1.974 and the rules paid 1.134.

    `objective` is §5.1's `f`, taking `(pone points, dealer points, ladder)`, and defaults to the EV
    one -- the pone's differential, which reads neither the board nor the order. §5.6 owns the other,
    where an *ordered* outcome plus a board becomes a win probability, and the point of passing it
    here is that the solver does not change between them.

    **Memoized on what the answer depends on.** Two leaves reached by different routes with the same
    series, count and turn have the same continuation, and at the standard size the boundary is
    307M cells against a far smaller set of distinct questions -- §6.8's amortisation finding in the
    other direction.
    """
    objective = boardmod.differential if objective is None else objective
    rules = kernel.rules_of(size)
    seen: dict = {}

    def value(node, mine, theirs) -> float:
        key = (node.series, node.count, node.turn, node.last, mine, theirs)
        got = seen.get(key)
        if got is None:
            pone, dealer = cards_for(mine, theirs, size)
            hands, series, state = kernel.opening(pone, dealer, size)
            for i, rank in enumerate(node.series):
                series[i] = rank
            state[kernel.SERIES_N] = len(node.series)
            state[kernel.TOTAL] = node.count
            state[kernel.TURN] = node.turn
            state[kernel.LAST] = node.last
            got = float(tail.of(Position(hands, series, state, rules, size), objective))
            seen[key] = got
        return got

    return value
