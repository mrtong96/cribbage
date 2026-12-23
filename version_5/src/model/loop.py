"""
§5.8's loop for the EV model: the discard and the play, alternating to a fixed point.

The two stages are not a pipeline. A keep's pegging value comes from a head solved against a keep
distribution the *discard* produces, and the discard prices keeps against that head -- so §5.4 calls
them a fixed point and §5.8 alternates over them. The opponent's throw distribution closes a second
loop of the same kind, since `crib.Crib` conditions on it (§10.1) and the discard is what makes it.

**Board-free, and that is what makes this affordable.** The EV objective does not read the board
(§5.2), so there is one loop rather than 14,641 of them, and every table here is built once. §5.8's
per-board round is the board-aware model's problem.

**Damped, because best-responding to each other is not convergence** (§5.9). Each round's answer is
averaged into a running belief at `1 / (t + 1)` -- classical fictitious play. version_4 used
`1 / (t + 2)`, called it the running mean and compared it against nothing; it is not one, and the
round it over-weighted is the one that best-responds to the deal's own prior before any policy
exists. It is a parameter for that reason: §7 should measure the schedule rather than inherit it.

**A stopping rule is not a convergence proof, and version_4 confused the two** (§5.9). What is
reported is therefore both: the *proxy* -- how much the policy and the priors moved -- and the thing
the bar is actually stated against, `epsilon_pegging` from the head. A proxy can go small because the
iteration settled or because the damping shrank the step, and only one of those is convergence.
"""
from __future__ import annotations

import pathlib
import time
from dataclasses import dataclass, field

import numpy as np

from version_5.src.model import board as boardmod
from version_5.src.model import bulk as bulkmod
from version_5.src.model import closing
from version_5.src.model import crib as cribmod
from version_5.src.model import shows as showmod
from version_5.src.model.bulk import Bulk
from version_5.src.jit import isomorphism as isomod
from version_5.src.model import head as headmod
from version_5.src.model import window as windowmod
from version_5.src.model import prospect as prospectmod
from version_5.src.model.discard import Pegging
from version_5.src.model.head import Head
from version_5.src.model.tail import Tail, boundary
from version_5.src.rules.seats import SEAT_SLOTS, Seat
from version_5.src.rules.size import Size
from version_5.src.store import artifact, checkpoint

#: §5.9's schedule: the running mean, which is classical fictitious play
def running(index: int) -> float:
    """
    How much of round `index`'s answer to take. A parameter, because §5.9 asks for the schedule to
    be measured rather than inherited.

    **`1 / (t + 1)`, and the `+ 1` is load-bearing.** version_4 used `1 / (t + 2)` and called it the
    running mean; it is not one. `_blend` takes round zero whole and then steps, so a step of
    `1 / (t + 2)` starts at a third rather than a half and leaves round zero with `2 / (T + 1)` of
    the final belief against `1 / (T + 1)` for every round after it -- double weight, forever.

    Round zero is the one round that provably should not have it. It best-responds to `dealt`, the
    deal's own prior, before any policy exists, and at `(120, 120)` it is **0.065 of win
    probability** away from where the loop settles. Asymptotically the excess decays, but the loop
    is run for a handful of rounds, where it does not.
    """
    return 1.0 / (index + 1)


@dataclass(frozen=True, slots=True)
class Round:
    """What one round of the loop produced, proxy and bar together (§5.9)."""

    index: int
    #: the head's pooled duality gap -- the quantity §4.4 states the bar against
    epsilon: float
    #: the pone's differential at the root under the average strategy
    value: float
    #: the share of hand classes whose thrown cards changed from the round before, by seat
    moved: dict = field(default_factory=dict)
    #: total variation between this round's induced priors and the last round's
    keeps_shift: float = 0.0
    throws_shift: float = 0.0
    seconds: float = 0.0

    @property
    def churn(self) -> float:
        """The worst seat's movement -- the proxy, and the looser of the two numbers."""
        return max(self.moved.values(), default=0.0)

    def __repr__(self) -> str:
        return (f'<round {self.index}: epsilon {self.epsilon:.5f}, value {self.value:+.4f}, '
                f'churn {self.churn:.2%}, priors moved {self.keeps_shift:.4f}/'
                f'{self.throws_shift:.4f}, {self.seconds:.0f}s>')


def converge(size: Size, frozen, rounds: int = 8, iterations: int = 200,
             schedule=running, batch: int = bulkmod.BATCH, report=None,
             keeps=None) -> list[Round]:
    """
    Run §5.8's loop and return what each round produced.

    Args:
        frozen: a trained `tabular.Tabular`. The continuation past ply four is held fixed for the
            whole loop -- §5.8's retraining stage is the outer loop and a separate decision.
        schedule: §5.9's damping. `running` is the running mean; passing `lambda t: 1.0` makes each
            round a pure best response, which is what §5.9 says does *not* converge.
        report: called with each `Round` as it lands, for a caller that wants to watch.
        keeps: the belief round zero solves against, or `None` for `head.dealt` -- what the deal
            makes of the keep joint before any policy. **Not uniform**, which this used to be by
            omission: a uniform prior is 0.388 nats worse than the deal's own on held-out hands,
            and round zero is a real best response that the later rounds are averaged against
            (§5.9), not a throwaway.

    Every table is built once: the crib joint, the show table, the class representatives and their
    cardinalities. Only the head and the sweep are per round.
    """
    crib = cribmod.crib_for(size)
    table = showmod.table_for(size)
    leaf = boundary(Tail(frozen), size)
    hands = bulkmod.representatives(size)
    weights = bulkmod.cardinalities(size, hands)

    # **what round zero solves against, separately from what it produces.** `_blend`'s first-round
    # branch is what makes round zero a pure best response (§5.9), so the learned belief stays
    # `None` until there is one; only the head's prior changes.
    keeps = headmod.dealt(size) if keeps is None else np.asarray(keeps, dtype=np.float64)
    learned = None
    opponent = None
    thrown = None
    out: list[Round] = []

    for index in range(rounds):
        began = time.perf_counter()
        head = Head(size, leaf, keeps=keeps)
        head.solve(iterations)

        fast = Bulk(size, crib, Pegging.of(head), table, opponent=opponent)
        fresh = {seat: bulkmod.sweep(fast, seat, hands, batch=batch) for seat in SEAT_SLOTS}

        moved = {} if thrown is None else {
            seat: float((fresh[seat] != thrown[seat]).any(axis=1).mean()) for seat in SEAT_SLOTS}
        thrown = fresh

        # the two beliefs the next round reads, each damped into its running average (§5.9)
        want_keeps = headmod.keeps_of(size, thrown, hands, weights)
        both = np.concatenate([thrown[seat] for seat in SEAT_SLOTS])
        want_throws = bulkmod.throws_of(fast, both, np.tile(weights, len(SEAT_SLOTS)))
        step = schedule(index)
        learned, keeps_shift = _blend(learned, want_keeps, step)
        keeps = learned
        opponent, throws_shift = _blend(opponent, want_throws, step)

        got = head.exploitability()
        one = Round(index, got.pooled, got.value, moved, keeps_shift, throws_shift,
                    time.perf_counter() - began)
        out.append(one)
        if report is not None:
            report(one)
    return out


def _rounds_from(arrays) -> list[BoardRound]:
    """The trajectory a resumed run did not compute, rebuilt from what the last round stored."""
    out = []
    for row, moved in zip(arrays['scalars'], arrays['moved']):
        seen = {seat: float(v) for seat, v in zip(SEAT_SLOTS, moved) if v >= 0.0}
        # seven columns since `against` was added; six is a checkpoint from before it, and is
        # restored rather than refused because the loop's state does not depend on it (§6.7)
        out.append(BoardRound(int(row[0]), float(row[1]), float(row[2]), float(row[3]),
                              float(row[6]) if len(row) > 6 else float('nan'),
                              int(row[8]) if len(row) > 8 else 0,
                              float(row[7]) if len(row) > 7 else float('nan'),
                              float(row[4]), seen, float(row[5])))
    return out


def _blend(belief, fresh: np.ndarray, step: float):
    """
    One damped update, and how far it moved. Total variation, so the number is comparable per round.

    The first round has nothing to average into, so it takes the answer whole -- which is what makes
    round zero a pure best response and every round after it a step toward one.
    """
    if belief is None:
        return fresh, 1.0
    got = belief + step * (fresh - belief)
    return got, float(np.abs(got - belief).sum() / 2.0)


def crib_value(size: Size, thrown: dict, hands: np.ndarray, deals: int, seed: int = 0) -> float:
    """
    The expected crib, in points to the dealer, under the throws this round produced.

    **The reported value does not contain this and the policy does.** `at_board` is the only caller
    of `board.leaf_for` and passes no `crib`, so `Closing._quickly` takes its `crib is None` branch
    and every hand is valued with the crib worth zero -- while `prospect.grid`, two lines away,
    prices the crib properly when choosing the throw. Measured at `(0, 0)` over two million hands,
    the crib pays the dealer **4.635** points a hand against a reported differential of 1.447: the
    omitted event is three times the size of the number that omits it (§7.4).

    Reported separately rather than folded in, because folding it in is only sound where the
    objective is linear in points. Under an affine lattice it is, and the corrected differential is
    `value - crib`; under a curved `W` the crib can change *who crosses first*, which is not an
    addition at all and belongs in the leaf. That is a §5.1 change with its own fixed point -- the
    crib's distribution depends on both seats' throws -- and is scoped in §10.1 rather than done
    here.

    Sampled through the same dealer the joint uses, with both seats' stored throws applied and the
    crib scored through `rules.show`, so it is the crib this policy actually makes.
    """
    from version_5.src.jit import dealing
    from version_5.src.jit import isomorphism as iso
    from version_5.src.rules import hand as rules_hand
    from version_5.src.rules import show

    sizes, offsets, spans, table = iso.tables(size.dealt, size.suits, size.ranks)
    scratch = np.zeros((6, max(size.suits * size.ranks, size.ranks + size.suits)), dtype=np.int64)
    held = (sizes, offsets, table, scratch)
    dealing.seed(seed)
    deck, into = dealing.fresh(size), np.zeros((2, size.dealt), dtype=np.int64)

    total = 0.0
    for _ in range(deals):
        deal = rules_hand.deal(size, deck, into)
        crib: list = []
        for seat in SEAT_SLOTS:
            crib.extend(bulkmod.thrown_for(size, tuple(int(c) for c in deal.held(seat)),
                                           thrown[seat], hands, held))
        total += show.score(tuple(crib), int(deal.starter), size, True)
    return total / deals


#: What one round of a board must carry to be resumed from rather than merely read (§6.7). The
#: belief and the throws are the loop's whole state; the scalars ride along so a resumed run can
#: report the trajectory it did not compute.
ROUND = ('keeps', 'thrown_pone', 'thrown_dealer', 'scalars', 'moved')
ROUND_GENERATOR = 'model.loop.at_board'


def round_key(index: int) -> str:
    """What one round is filed under. Zero-padded so the keys sort in the order they were made."""
    return f'round{index:04d}'


def board_root(board, root=None) -> pathlib.Path:
    """
    Where one board position's rounds live: `resources/boards/p_{pone}_d_{dealer}`.

    **The position is in the path as well as in the digest.** `board_digest` already makes a
    directory reused across positions refuse to load, so this is not what keeps two boards apart --
    it is what lets a later run *find* a board already solved instead of naming a directory by hand
    and re-solving one that exists. A standard board is around forty minutes a round, so the cost of
    not finding it is hours rather than the seconds §6.7's other artifacts are worth.

    `root` overrides `artifact.RESOURCES` for a caller with its own tree, on the same footing as
    every other writer in `store`.
    """
    p, d = board
    base = artifact.RESOURCES if root is None else pathlib.Path(root)
    return base / 'boards' / f'p_{p}_d_{d}'


#: Deals the belief is sampled from at the standard size (§10.1). `jit.joint` runs at 33.5M a
#: second, so this is **48 seconds against a round that costs 36 minutes** -- 2% -- and buys a prior
#: 0.007 from the truth in total variation where the analytic one is around 0.05. Sampling error
#: falls as `1 / sqrt(deals)`, so a halving costs four times this.
DEALS = 1_600_000_000

def tighten(shift: float, base: int = 400, cap: int = 3200) -> int:
    """
    How hard to solve the play, given how much the belief is still moving (§5.9, §4.4).

    **Solving the head tightly against a belief that is about to be replaced is wasted work.** The
    outer loop's error and the head's are not independent: while the discard is still turning over,
    the belief the head was solved against is wrong by more than the head's own gap, so buying a
    smaller gap buys nothing. CFR's gap falls about as `1 / sqrt(T)`, so each quadrupling halves it
    -- cheap to defer and expensive to pay early, since an iteration at the standard size is 2.09 s
    and a round is 40 minutes.

    Tiers rather than a continuous rule, because the quantity it reads is noisy: `keeps_shift` is a
    total variation over a sampled belief, and a continuous schedule would chase that noise into
    a different iteration count every round, which `board_digest` would then have to carry.

    Reads the **previous** round's shift, because this round's is not known until after the head has
    been solved against it.
    """
    for edge, factor in ((0.1, 1), (0.03, 2), (0.01, 4)):
        if shift >= edge:
            return min(base * factor, cap)
    return min(base * 8, cap)


#: Deals the crib term is sampled from each round at the standard size. Its standard error is about
#: `4.7 / sqrt(n)`, so this is roughly 0.01 points for nine seconds -- two orders under the term
#: itself and well under anything §4.5 budgets for.
CRIB_DEALS = 200_000


def crib_deals_for(size: Size) -> int:
    """
    `CRIB_DEALS`, scaled down for a smaller game.

    **A fixed count costs the same everywhere and a round does not.** The sampler is a Python loop
    over dealt hands, so its cost tracks the deal count and not the deck -- which at the mini size
    made the crib term 46% of an eighteen-second round while being 4% of a forty-minute one. The
    floor keeps it meaningful where the scaling would make it noise: 20,000 deals is 0.03 points of
    standard error, which is still two orders under the term.
    """
    from version_5.src.jit import isomorphism as iso
    from version_5.src.rules.size import STANDARD

    here = iso.count(size.dealt, size.suits, size.ranks)
    whole = iso.count(STANDARD.dealt, STANDARD.suits, STANDARD.ranks)
    return max(20_000, int(CRIB_DEALS * here / whole))


def deals_for(size: Size) -> int:
    """
    `DEALS`, scaled so a smaller game gets comparable sampling error rather than the same count.

    The multinomial error is `E[TV] ~ SUM sqrt(p (1 - p)) / sqrt(2 pi N)`, and the sum grows with
    the number of occupied cells -- so holding the error fixed means deals proportional to cells,
    which is the square of the keep-class count. The mini game has 4,900 cells against 3,312,400, so
    it samples about 2.4 million and a test round stays a second rather than a minute.
    """
    from version_5.src.rules.size import STANDARD

    cells = len(headmod.holdings_of(size, 0)) ** 2
    whole = len(headmod.holdings_of(STANDARD, 0)) ** 2
    return max(1_000_000, int(DEALS * cells / whole))


#: How the belief is built, bumped whenever that changes in a way earlier rounds cannot be mixed
#: with. **This is in `board_digest` and that is the whole point** (§6.7): `head.keeps_of` normalises
#: `surviving` per pone class as of `2` where `1` divided by the grand total, and `3` samples the
#: joint rather than approximating it. A run that resumed across either change would carry a belief
#: built one way into rounds built the other -- a finished board that is silently a mixture of two
#: rules. Stored rounds from before it refuse and are re-solved, which is the only safe answer.
BELIEF_RULE = 3


def board_digest(size: Size, board, spec, iterations, lattice, hands, schedule,
                 deals: int) -> str:
    """
    What a board's rounds are keyed against: everything a later round's belief depends on.

    The lattice is in it because the leaf reads `W` from there, so a surface that has moved makes a
    different loop; `hands` because a subset makes a different -- and noisier -- induced prior; and
    the schedule by name, because two schedules produce different beliefs from the same responses
    and §6.7's failures are the silent ones. `iterations` is in it for the same reason: a belief
    built from a less-converged head is not the same belief.
    """
    return artifact.digest_of(ROUND_GENERATOR, size, tuple(board), spec,
                              lattice.values, hands,
                              # **the window's enumeration, not just its depth** (§6.7). A round
                              # carries the solved play indexed by node position, so a renumbered
                              # tree has to refuse rather than serve another node's move
                              windowmod.identity(size),
                              getattr(schedule, '__name__', repr(schedule)), BELIEF_RULE,
                              deals,
                              # **the base only, and this is a deliberate relaxation of §6.7.**
                              # Strictly, a run that solves later rounds harder is a different loop
                              # and its stored rounds should refuse. The exemption is that the early
                              # rounds are solved identically -- `tighten` returns the base until
                              # the belief has nearly stopped moving -- and a discard settled
                              # against a 400-iteration head is not measurably different from one
                              # settled against a tighter head *while the belief is still turning
                              # over by tenths*. So a converged run may be tightened in place rather
                              # than re-solved from zero. What the digest no longer distinguishes,
                              # the checkpoint records instead: `BoardRound.budget` carries the
                              # iterations each round actually used.
                              iterations if isinstance(iterations, int) else iterations[0])


@dataclass(frozen=True, slots=True)
class BoardRound:
    """
    One round at one board. **The two per-seat gaps separately**, which is what §4.4 states the bar
    against -- the pooled number is the duality gap and the right thing to plot, but the tolerance is
    `epsilon_h <= 1e-3` *and* `epsilon_v <= 1e-3`, and a pooled figure can hide one seat behind the
    other.
    """

    index: int
    pone: float
    dealer: float
    #: the pone's win probability at the root under the average strategy, against the **belief**
    #: this round solved against -- a running average over earlier rounds (§5.9), not the opponent
    #: a served model would meet
    value: float
    #: the same strategies against the keep joint this round's own throws induce: what the policy
    #: scores against itself rather than against its history. The two agree at a fixed point and
    #: `value - against` is how far from one this round is. **This is the number the lattice should
    #: carry** (§5.7), and `nan` on a round restored from a checkpoint written before it existed
    against: float = float('nan')
    #: how many CFR iterations this round's head was solved for. Recorded because `board_digest`
    #: deliberately does not distinguish a tightened run from a flat one (see there), so this is
    #: where a reader finds out what was actually spent
    budget: int = 0
    #: the expected crib, in points to the dealer, under this round's throws. **Reported because
    #: neither value above contains it**: `leaf_for` is called without a crib, so the head values
    #: every hand with the crib worth nothing while the discard prices it. Under an affine lattice
    #: the corrected differential is `points(against) - crib`; under a curved `W` the crib can
    #: change who crosses first and belongs in the leaf instead (§10.1)
    crib: float = float('nan')
    #: total variation between this round's induced keep prior and the last round's
    keeps_shift: float = 1.0
    #: the share of hand classes whose throw changed from the round before, by seat
    moved: dict = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def pooled(self) -> float:
        return self.pone + self.dealer

    def met(self, tolerance: float) -> bool:
        """§5.9's bar: **both** seats, not the pooled figure."""
        return self.pone <= tolerance and self.dealer <= tolerance

    @property
    def churn(self) -> float:
        """The worst seat's share of classes that changed their throw, or zero on a first round."""
        return max(self.moved.values(), default=0.0)

    def __repr__(self) -> str:
        # `moved` is the sharp measure of whether the discard has settled -- how many hand classes
        # actually chose differently -- and it was recorded for that and then not shown, so a run
        # answered "did the discard move" only through the damped prior shift beside it (§8.6)
        churn = '' if not self.moved else f', throws moved {self.churn:.2%}'
        # **six places, not four.** Under an affine lattice a win probability is the differential
        # times the slope -- 0.002 by default -- so four places resolve 0.05 points and a value
        # drifting by 1e-4 points a round prints as unchanged. Eleven rounds of a converging solve
        # read as flat that way, which is a convergence claim made out of rounding (§5.9).
        # both values, because the gap between them is the finding they exist to show: `W` is
        # measured against the belief and `against` against the policy's own opponent
        gap = '' if self.against != self.against else f' (against {self.against:.6f})'
        pot = '' if self.crib != self.crib else f', crib {self.crib:.3f} to the dealer'
        spent = '' if not self.budget else f', {self.budget} iterations'
        return (f'<round {self.index}: pone {self.pone:.5f} dealer {self.dealer:.5f} '
                f'(pooled {self.pooled:.5f}), W {self.value:.6f}{gap}{pot}, '
                f'keeps moved {self.keeps_shift:.4f}{churn}{spent}, {self.seconds:.0f}s>')


#: Where a board's served extras live: **a subdirectory, and that is not cosmetic.**
#: `checkpoint.Checkpoint` globs `*.npz` in its root and treats every name matching `SAFE_KEY` as a
#: unit -- so a `grid.npz` beside the rounds would read as a round, fail `requires`, and then be
#: deleted by `sweep_unusable` as unusable. One directory down is invisible to that scan.
SERVED = 'served'
GRID = 'grid.npz'


def save_grid(root, grid: np.ndarray, keyed_to: str) -> None:
    """
    Keep `G` for the trainer: **one file per board, rewritten each round** (§12.6).

    `prospect.values` prices all fifteen splits of a hand in win probability from `G` alone, exactly,
    in 4.75 ms -- against 3.7 s to sample the same answer and get an estimate back. That is the
    discard half of a review, and it is the difference between a trainer that samples what the
    solver already computed and one that reads it.

    **Per board rather than per round**, because only the last round's `G` is the model a board
    serves and twelve copies would be eleven of something nobody reads. Rewritten in place, so a
    resumed solve leaves the file describing whatever round it actually reached.

    Small enough that this is not a residency decision: 73.8 MB raw deflates **94x to 0.79 MB**,
    which is structure rather than sparsity -- only 3.9% of it is zero. The whole `T >= 200` band,
    a year of compute, is 0.68 GB of these.

    Keyed to the round digest, so a `G` built against a different lattice refuses rather than
    pricing this board's discards off another board's play (§6.7).
    """
    artifact.save(pathlib.Path(root) / SERVED / GRID, {'grid': grid},
                  generator=ROUND_GENERATOR, keyed_to=keyed_to, compress=True)


def load_grid(root, keyed_to: str = None) -> np.ndarray:
    """`save_grid` inverted. Raises if the board was solved before this was written."""
    return artifact.load(pathlib.Path(root) / SERVED / GRID,
                         keyed_to=keyed_to, requires=('grid',))['grid']


def at_fixed_point(values, against, bar: float, patience: int) -> bool:
    """
    Whether a board has settled: **two conditions, and one of them cannot be faked**.

      * the **range** of `against` over the last `patience` rounds is inside `bar` -- the value the
        lattice carries has stopped moving;
      * the **median** of `|W - against|` over those rounds is inside `bar` -- the loop is at its
        fixed point.

    The second is what the first alone could not see. `W` prices the solved play against the damped
    belief and `against` prices it against the joint this round's own throws induce; at a fixed
    point those are the same distribution, so a non-zero difference *proves* the loop is not at one.
    The range is a movement proxy and §5.9's whole complaint is that a proxy can go small for the
    wrong reason -- which it duly did: at `(119, 120)` and `(120, 119)` a three-round range of
    0.00073 and 0.00085 read as settled while `W - against` was 0.0037, nearly four times the bar,
    and both boards stopped at six and eight rounds where the corner had taken fifteen.

    Median rather than mean for the gap, because it oscillates: a mean is dragged by one bad round
    and a single quiet round should not pass a bar the neighbouring four miss.
    """
    got = list(values)[-patience:]
    theirs = list(against)[-patience:]
    if len(got) < patience or len(theirs) < patience:
        return False
    if any(one != one for one in got) or any(one != one for one in theirs):
        return False
    if max(theirs) - min(theirs) > bar:
        return False
    return float(np.median([abs(a - b) for a, b in zip(got, theirs)])) <= bar


def range_of(values, patience: int) -> float:
    """
    The range of the last `patience` values, or `nan` if there are too few or any is `nan`.

    A range and not a step: a value alternating between two numbers has a small step every other
    round and has not settled at all, and §5.9's complaint about stopping rules is precisely that a
    proxy can go small for the wrong reason.
    """
    got = list(values)[-patience:]
    if len(got) < patience or any(one != one for one in got):
        return float('nan')
    return max(got) - min(got)


def at_board(size: Size, frozen, board, lattice, rounds: int = 6, iterations: int = 200,
             tolerance: float = 1e-3, schedule=running, keeps=None, hands=None,
             batch: int = None, report=None, spec: tuple = None, cache=None,
             cells=None, workers: int | None = None, watch=None, root=None,
             settled: float = 0.0, spread: float = 0.0, patience: int = 3, deals: int = None,
             policy: bool = False, trace=None, until: float = 0.0) -> list[BoardRound]:
    """
    §5.8's **board round**: the discard and the play alternating at one board, under `W`.

    The board-free loop in `converge` has one fixed point for the whole game because expected points
    does not read the board (§5.2). This one is per board, which is the board-aware model's price,
    and the two differ in exactly two places: the head's leaf carries a lattice, and the discard is
    `prospect` rather than `bulk` -- because `bulk` collapses four expectations that `W` may not
    (§5.4).

    **Each round couples both directions.** The head is solved against the current keep prior at
    this board; the discard is then priced off *that solved head* through `prospect.Played`, and what
    it keeps becomes the next round's prior. Reading the play off the tail instead would price every
    keep against a policy the solver has already improved on -- measured at 0.0025 mean and 0.0119
    worst in win probability, which is 2.5x and 12x §4.5's budget.

    `hands` is which classes the discard sweeps, defaulting to all of them; a subset makes the loop
    cheaper and the induced prior noisier, and is for measurement rather than for a solve.

    **`spec` and `cache` are what let a round after the first skip the leaf pass.** Only `keeps`
    moves between rounds; the lattice, the board and the tail do not, so every round values an
    identical set of leaves -- 0.71 h of them at the standard size (§6.8). `spec` is the tail's
    training spec, which is what makes those values nameable, and `cache` is where they are kept.
    Giving neither computes them every round, which is what happened before this was here.

    **`cells` is the other half, and the bigger one**: a `boundary.Cells` over the stored shards,
    so the leaf's boundary is read rather than rebuilt. That object is board-free, so unlike
    `cache` it is shared across every board of a sweep -- build it once and hand it to all of
    them (§6.8).

    **`workers` splits the discard stage**, which is the expensive one: the head's leaf pass is
    61 s at the standard size once `cells` is supplied, against hours for the objects and the
    class sweep. Both halves of it are read-only per unit of work, so §6.8's memory argument for
    `boundary.build` applies and the CFR solver's does not.

    Returns every round, so a caller can see the trajectory rather than a verdict. §5.9: a stopping
    rule is not a convergence proof, so the tolerance ends the loop and does not certify it.

    `watch(index, grid, thrown)` is called as each round lands, for an analysis that needs what the
    round decided -- `G` and the chosen throws -- rather than the scalars `BoardRound` carries.

    `settled` stops on the **undamped** belief movement, which is the honest reading of whether the
    outer loop has finished; `tolerance` stops on the head's gaps, which says only that the *play*
    has. Both are off by default because §5.9 says neither certifies anything.

    `until` is a wall-clock epoch after which no *new* round starts, which is a budget rather than a
    convergence rule and is the only one of the four that can stop a board short of anything it was
    asked for. It is checked before a round rather than inside one, because a round is the
    checkpointed unit (§6.7): stopping between rounds leaves a resumable board, and stopping inside
    one throws the round away. A caller sharing a machine therefore sets it to when it must yield
    *minus a round*, and asking for more rounds against the same root later is how the board
    continues -- the same mechanism as a resume.

    `spread` stops on the thing a caller actually wants held still: the range of `against` over the
    last `patience` rounds. That is the number §5.7 writes into the lattice, so it is the one whose
    movement bounds the error in a successor -- where the other two bound the movement of an input
    to it. It is the rule `surface.sweep` runs boards under, and it is off here by default for the
    same reason the others are.

    **`root` checkpoints the rounds, and the unit is the round** (§6.7, §8.3). §8.3 checkpoints the
    sweep a diagonal at a time, which was the right unit when a board was cheap; a board is now 40
    minutes a round and takes more rounds than three, so a board is itself a long-running thing and
    a kill inside one used to cost all of it. The loop's whole state is the damped belief and the
    last round's throws -- 58 MB at the standard size -- so this is cheap to write and the run
    picks up at the first round it has not finished. Extending a solve later is the same mechanism:
    ask for more rounds against the same root.
    """
    crib = cribmod.crib_for(size)
    ranked = closing.Ranked(size)
    tail = Tail(frozen)
    hands = bulkmod.representatives(size) if hands is None else hands
    #: **the belief is dealt for, not derived** (§10.1), and `deals_for` scales with the game so a
    #: smaller one is not over-sampled. **A hand subset turns it off**, because such a run is
    #: explicitly solving against a noisier induced prior over those classes and dealing from the
    #: whole deck would produce keeps its policy was never asked about. `head.keeps_of` refuses that
    #: combination outright; this is where the choice is made rather than where it is caught.
    complete = hands.shape[0] == isomod.count(size.dealt, size.suits, size.ranks)
    deals = (deals_for(size) if complete else 0) if deals is None else int(deals)
    weights = bulkmod.cardinalities(size, hands)

    keeps = headmod.dealt(size) if keeps is None else np.asarray(keeps, dtype=np.float64)
    learned = None
    thrown = None
    out: list[BoardRound] = []

    kept = None if root is None else checkpoint.Checkpoint(
        root, keyed_to=board_digest(size, board, spec, iterations, lattice, hands, schedule,
                                    deals),
        generator=ROUND_GENERATOR, requires=ROUND)
    first = 0
    if kept is not None:
        # the highest *unbroken* run of finished rounds; a gap means the one after it never ran
        while first < rounds and kept.done(round_key(first)):
            first += 1
        if first:
            got = kept.restore(round_key(first - 1)).arrays
            learned = keeps = np.asarray(got['keeps'], dtype=np.float64)
            thrown = {seat: np.asarray(got[f'thrown_{seat.name.lower()}']) for seat in SEAT_SLOTS}
            out = _rounds_from(got)
            if report is not None:
                for one in out:
                    report(one)

    previous = 1.0 if not out else out[-1].keeps_shift
    #: **where a round's time actually goes** (§6.8). A round is forty minutes of several distinct
    #: things -- a leaf pass, a CFR solve, a parallel discard sweep, a sampled belief -- and a
    #: single total cannot say which of them moved when one does. `trace(index, phase, seconds)`
    #: is called as each finishes, so a run that slows down says where.
    def clock(name, since):
        got = time.perf_counter() - since
        if trace is not None:
            trace(index, name, got)
        return time.perf_counter()

    for index in range(first, rounds):
        if until and time.time() >= until:
            break
        began = time.perf_counter()
        at = began
        # **the play is solved as hard as the belief deserves** (§4.4). A constant is still a
        # constant; a tuple `(base, cap)` asks for `tighten`, which spends iterations only once the
        # discard has stopped moving faster than the head's own gap
        budget = (iterations if isinstance(iterations, int)
                  else tighten(previous, iterations[0], iterations[1]))
        head = Head(size, boardmod.leaf_for(lattice, board, tail, size, spec=spec, cells=cells),
                    keeps=keeps, carries=False, cache=cache)
        at = clock('leaves', at)
        head.solve(budget)
        at = clock(f'solve x{budget}', at)
        got = head.exploitability()
        at = clock('epsilon', at)

        # **No pegging vectors are stored here, and the reason is worth keeping.** They were added
        # so a trainer could price the fifteen splits through `Discard.rank` without a solved head
        # (§12.6) -- but `Pegging` is the *play's* contribution, which `Discard.rank` then adds
        # hand, heels and crib on top of, and `board.leaf_for` is not play-only: §6.4 carries the
        # shows and heels through it too. So what `Pegging.of` returns here is `hand + heels + play`
        # in win probability, and feeding it to `Discard` double-counts two of the three.
        #
        # `at_board` never has a play-only head, so no board can produce a correct one this way.
        # What replaces it is better on both counts: `save_grid` below keeps `G`, and
        # `prospect.values` prices every split from it exactly, *including* the crib, in 4.75 ms.
        # The points column a trainer also wants is the EV model's, which is board-free (§5.2) and
        # therefore one artifact for the whole lattice rather than one per round.

        # `G` covers both seats, so it is built once and handed to both sweeps. Built directly
        # rather than through a `Prospect`: the objects are contracted a keep at a time and dropped,
        # which is what keeps the peak off the whole set of them and lets the keeps split (§6.8)
        grid = prospectmod.grid(size, tail, keeps.sum(axis=1) / keeps.sum(), lattice, board,
                                crib.width, ranked=ranked,
                                played=prospectmod.Played(head, tail), workers=workers)
        at = clock('grid', at)
        fresh = {seat: prospectmod.sweep(size, crib, hands,
                                         prospectmod.PONE if seat is Seat.PONE
                                         else prospectmod.DEALER, grid, workers=workers)
                 for seat in SEAT_SLOTS}
        at = clock('discard sweep', at)
        if root is not None:
            save_grid(root, grid, board_digest(size, board, spec, iterations, lattice, hands,
                                               schedule, deals))
            at = clock('grid saved', at)
        moved = {} if thrown is None else {
            seat: float((fresh[seat] != thrown[seat]).any(axis=1).mean()) for seat in SEAT_SLOTS}
        thrown = fresh

        # **against the opponent this round would actually be served against**, before the damping
        # averages it away. `want` is the keep joint these throws induce, so `value_under` says what
        # the solved play scores against a copy of itself rather than against the belief's history
        # the round index seeds the sample, so a re-run reproduces it and two rounds do not share
        # one draw (§6.7)
        want = headmod.keeps_of(size, thrown, hands, weights, deals=deals, seed=index)
        at = clock(f'belief x{deals:,}' if deals else 'belief', at)
        against = head.value_under(want)
        at = clock('value_under', at)
        # the event the reported value omits, measured from the throws that round produced. A hand
        # subset cannot serve it for the same reason it cannot be sampled from: `thrown_for` indexes
        # by isomorphism class and a subset is shorter than the class index it is asked for
        # named apart from `crib`, which is already the basis `prospect.grid` takes
        crib_points = crib_value(size, thrown, hands, crib_deals_for(size),
                                 seed=index) if complete else float('nan')
        at = clock('crib', at)

        step = schedule(index)
        learned, shift = _blend(learned, want, step)
        previous = shift
        keeps = learned
        one = BoardRound(index, float(got.pone), float(got.dealer), float(got.value),
                         float(against), int(budget), float(crib_points), shift, moved,
                         time.perf_counter() - began)
        out.append(one)
        at = clock('blend', at)
        if kept is not None:
            # **the play, beside the belief and the throws it was solved with.** A board's servable
            # model is all three, and the round file is where the other two already live -- so this
            # inherits the checkpoint's digest and its refusal rather than needing its own (§6.7).
            #
            # **It is what makes the round file worth compressing.** The packed average is 17.0M
            # uint16 over 4,060 nodes at the standard size -- 34.1 MB, and 80% of it zero, because
            # regret matching concentrates on a few actions per information set. Stored flat that
            # is a round file of 91.4 MB and 1.1 GB a converged board, which does not scale to a
            # band; deflated the whole file is 17.5 MB for 1.7 s of a forty-minute round, and the
            # play's own share is 2.7 MB. That is what makes keeping *every* round affordable, and
            # every round is what makes the play's convergence observable alongside the discard's.
            #
            play = {} if not policy else dict(
                zip(('policy', 'policy_offsets'), head.packed_average()))
            kept.record(round_key(index), {**play,
                'keeps': learned,
                'thrown_pone': thrown[Seat.PONE],
                'thrown_dealer': thrown[Seat.DEALER],
                'scalars': np.array([[r.index, r.pone, r.dealer, r.value, r.keeps_shift,
                                      r.seconds, r.against, r.crib, r.budget] for r in out],
                                    dtype=np.float64),
                'moved': np.array([[r.moved.get(seat, -1.0) for seat in SEAT_SLOTS]
                                   for r in out], dtype=np.float64)}, compress=True)
        at = clock('checkpoint', at)
        if watch is not None:
            # `G` and the round's throws, for a caller asking what the round *decided* rather than
            # what it scored. Handed over rather than returned, because they are the two largest
            # objects a round makes and a list of them across rounds is not what anyone wants held
            watch(index, grid, thrown)
        if report is not None:
            report(one)
        if one.met(tolerance):
            break
        # **the raw movement, not the reported one.** `_blend` returns `step * TV`, so a damped
        # figure shrinks on the schedule's own account: at `1/(t+1)` a round-20 belief that moved
        # 2.1% reports 0.1%. §5.9 names exactly this -- a proxy can go small because the iteration
        # settled or because the damping did -- so the bar is stated against what the belief would
        # have moved undamped
        if settled and index and shift / step <= settled:
            break
        if spread and at_fixed_point([r.value for r in out], [r.against for r in out],
                                     spread, patience):
            break
    return out
