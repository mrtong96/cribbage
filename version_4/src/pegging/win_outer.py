"""
The per-state loop: discard against `W`, opening against `W`, round and round (DESIGN.md §18.6 W7).

§18.5's `outer.py` closes the same cycle for expected points at one score-free model. This closes it
for win probability at **one board**, which is what the sweep runs 2,977 times inside `rem <= 12`:

    keep joint  ->  head solved against `W`  ->  crib basis  ->  discard re-chosen  ->  keep joint

**The dealer minimises.** Every value in the tree is `W` to the **pone**, so a per-keep number is
what the pone wants large and the dealer wants small. Getting that backwards is the same class of
mistake as §18.5's regret sign, and just as quiet: the loop would still converge, to the fixed point
of a dealer playing to lose.

**The crib is why a keep is not enough to choose by.** A discard picks a keep *and* a throw; the
keep decides the play and the throw decides the crib. W6's basis makes the second one a dot product,
so a candidate's value is a lookup rather than another solve.

**Whether a link starts warm is W2's answer, not this module's.** Inside the band it is *cold* —
`rem <= 12` is where the prize is and where a stale average strategy would be invisible in `delta`
and fatal on the ladder, and 2,977 boards is small enough to pay for. The chain is built for the
extension past the band, where warm-starting is what makes 11,664 more boards thinkable at all.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from version_4.src.pegging import head, head_kernel, head_serving, tail, warm, win_head

#: how many points of crib the basis covers. A crib of more than this is possible and vanishingly
#: rare; the mass beyond it is folded onto the last column rather than dropped.
CRIB_SCORES = 30


def fold(dist: np.ndarray, scores: int) -> np.ndarray:
    """
    A crib distribution cut to the basis's length, with the mass past it folded onto the last column.

    Never truncated. The basis's last vector is "the crib alone carried the dealer over", and every
    larger crib is that same vector — so the mass beyond belongs *on* it, and dropping it would
    quietly renormalise the distribution and price every candidate against a crib that scores less
    than it does. `crib_curve` shortens the basis near the target, so this is the common case there
    rather than a corner: at `(120, 120)` the basis is two vectors and everything above one point
    lands on the second.
    """
    out = dist[..., :scores].copy()
    out[..., scores - 1] += dist[..., scores:].sum(axis=-1)
    return out


def candidate_values(curve: np.ndarray, crib: np.ndarray) -> np.ndarray:
    """
    `(keeps, throw classes, 2)` — `W` to the pone for every keep against every throw class.

    W6's basis in recombined form: the crib enters last and on the dealer, so a keep's value is
    linear in whatever the throw's crib turns out to be, and this is that dot product done once for
    all 169 classes rather than per decision.
    """
    return np.einsum('tsc,cks->kts', fold(crib, curve.shape[0]), curve)


def discard_update(values: np.ndarray, table, temperature: float = 0.0) -> np.ndarray:
    """
    `(keeps, 2)` — the keep distribution the `W`-optimal discard induces, per seat.

    Args:
        temperature: zero picks the best candidate; above zero serves the fifteen softmax, which is
            what a coverage run wants (§9.2's rule that a policy served at zero visits nothing else).

    **The two seats optimise opposite directions of the same number.** `values` is `W` to the pone
    throughout, so the pone takes the largest and the dealer the smallest.
    """
    keeps = table.keep_index.astype(np.intp)
    throws = table.throw_class.astype(np.intp)
    weight = table.weight.astype(np.float64)
    out = np.zeros((values.shape[0], 2))
    for seat in range(2):
        got = values[keeps, throws, seat]
        sign = 1.0 if seat == 0 else -1.0
        if temperature <= 0.0:
            picked = (sign * got).argmax(axis=1)
            np.add.at(out[:, seat], keeps[np.arange(len(keeps)), picked], weight)
        else:
            share = np.exp((sign * got - (sign * got).max(axis=1, keepdims=True)) / temperature)
            share /= share.sum(axis=1, keepdims=True)
            for slot in range(keeps.shape[1]):
                np.add.at(out[:, seat], keeps[:, slot], weight * share[:, slot])
    return out / np.maximum(out.sum(axis=0, keepdims=True), 1e-300)


@dataclass
class Round:
    """What one pass of the loop produced at one board."""

    index: int
    value: float                 # `W` to the pone at the root
    frozen: float                # window exploitability before the opening solve
    solved: float                # and after it
    moved: float                 # mass-weighted movement in what a keep is worth — the stopping rule
    response: float = 0.0        # how far the best response sits from the average it is damped into
    seconds: float = 0.0

    def __str__(self) -> str:
        return (f'  round {self.index}: W {self.value:.4f}  '
                f'window {self.frozen:.4f} -> {self.solved:.4f}  '
                f'values moved {self.moved:.5f}  response {self.response:.3f}  '
                f'({self.seconds:.0f}s)')


@dataclass
class Board:
    """One `(pone, dealer)` solved, and how it got there."""

    score: tuple[int, int]
    rounds: list = field(default_factory=list)
    keep_dist: np.ndarray = None
    average: dict = None
    #: the last round's crib basis. The *discard* is served off this and nothing else (§18.6 W9):
    #: without it a stored board can peg but has to fall back to throw, which is half the model.
    curve: np.ndarray = None
    #: digest of the tree `average` is keyed on. The strategy is a dict of **node indices**, so it
    #: is meaningless without this, and the tree itself is far too big to hand back from a worker.
    signature: str = ''
    #: the CFR state the last round ended on, which is what a warm successor starts from
    state: tuple = None
    stopped: str = ''

    @property
    def value(self) -> float:
        return self.rounds[-1].value if self.rounds else float('nan')

    @property
    def settled(self) -> bool:
        return bool(self.stopped)


@dataclass
class Tables:
    """Everything a board needs that does not depend on the board, loaded once."""

    layout: object
    values: np.ndarray
    totals: np.ndarray
    win: np.ndarray
    phase: np.ndarray
    crib: np.ndarray
    marginal: np.ndarray
    order: np.ndarray
    discards: object
    served: object


def tables(models: str = 'version_4/resources/models/') -> Tables:
    """Load the score-free half of the problem. None of it is rebuilt per board."""
    from version_4.src.discard import nodes as discard_nodes
    from version_4.src.lattice import sweep
    from version_4.src.pegging import serving
    from version_4.src.score_histogram import by_keep

    values, layout = tail.load()
    table = by_keep.load(models + 'by_keep.npz')
    phase, marginal = win_head.marginal_phases(table, head.served_keeps())
    _mine, _theirs, crib = table.distribution()
    return Tables(layout=layout, values=values, totals=tail.totals(),
                  win=np.ascontiguousarray(sweep.load(models + 'sweep_w.npz').win),
                  phase=phase, crib=crib, marginal=marginal, order=tail.order(),
                  discards=discard_nodes.nodes(),
                  served=serving.load(models + 'peg_table.npz'))


def solve_board(score: tuple[int, int], kit: Tables, keep_dist: np.ndarray = None,
                rounds: int = 6, iterations: int = 50, tolerance: float = 1e-3,
                warm_from: tuple = None, scores: int = CRIB_SCORES, damping: bool = True,
                verbose: bool = True) -> Board:
    """
    Alternate the opening and the discard at one board until what a keep is worth stops moving.

    Args:
        keep_dist: where to start. Defaults to the served discard, which is what §18.5's loop
            starts from and the only distribution that exists before the first round.
        warm_from: a donor's CFR state, or `None` for cold. W2 measured cold as the right answer
            inside the band; this is here for the extension.
        damping: average each round's best response into the running distribution rather than
            replacing it. **Leave it on.** Both seats answering at once does not converge — see the
            note beside the step.

    The stopping rule is movement in the **values**, not in the distribution. Two reasons, and they
    point the same way: §18.4's I6 records that the instrument moves with the model, so a distance
    between successive distributions is not a distance from the answer; and under damping the step
    shrinks every round on purpose, so a distribution that stops moving may only mean the step got
    small. What the next round consumes is what a keep is worth, so that is what has to settle.
    """
    board = Board(score=score)
    pone, dealer = score
    if keep_dist is None:
        keep_dist = head.served_keeps()
    keep_dist = keep_dist / np.maximum(keep_dist.sum(axis=0, keepdims=True), 1e-300)
    before = None

    # Built once, not once a round. None of it depends on the discard: the tree's shape, the two tail
    # tables and the point pair a leaf leaves are all score-free and keep-free. Only `chance` moves
    # with the keep joint, and `rechance` is the gather without the walk.
    nodes, root = head.build(head.joint(keep_dist))
    board.signature = head_serving.signature(nodes)
    blocks = head.leaves(nodes, kit.layout, kit.values)
    totals = win_head.total_leaves(nodes, kit.layout, kit.totals)
    accum = warm.accumulated(nodes, root)
    leaf_pairs = win_head.pairs(nodes, accum, blocks, totals)
    orders = win_head.order_leaves(nodes, kit.layout, kit.order)
    flat = head_kernel.Flat(nodes, root, blocks, dtype=np.float32)
    leafy = flat.leafy.copy()          # before anything is absorbed, so it restores
    # The two tail tables have done their work: the `Flat` holds its own copy of the leaf values and
    # `leaf_pairs` holds the pair they encode. Keeping them alive costs a worker 2.4 GB it could
    # have spent being a second worker, and memory is what caps the sweep (§18.6).
    del blocks, totals

    for index in range(rounds):
        started = time.perf_counter()
        if index:
            head.rechance(nodes, head.joint(keep_dist))
            head_kernel.refresh_chance(flat, nodes)

        # One boundary everywhere: the strategy, the crib basis and the reported value all price
        # the **no-heels** board. Heels is a public cut before any card is laid, so the exact
        # treatment is two solves — the hand with heels *is* the hand at `(pone, dealer + 2)` — and
        # `evaluate` already mixes the two values. What is approximated is only that one strategy
        # serves both boards, which `test_the_model_agrees_with_the_rules...` is what bounds.
        win_head.revalue_ordered(flat, nodes, leaf_pairs, orders, accum,
                                 win_head.grid(kit.win, kit.phase, kit.marginal, pone, dealer,
                                               heels=False),
                                 pone, dealer)
        # and cut the tree wherever the *head* already decided it, which no leaf table can say
        win_head.absorb(flat, nodes, accum, pone, dealer)

        # what the served model gives up in this window before anything is solved, which is the
        # figure §18.5 reports beside the solved one — a fall in the second means nothing without it
        frozen = head.trained(nodes, kit.served)
        gain_pone, gain_dealer, _live = head_kernel.exploitability(flat, frozen)
        frozen_gap = gain_pone + gain_dealer

        if warm_from is not None and index == 0:
            flat.regret[:] = warm_from[0]
            flat.total[:] = warm_from[1]
            for _ in range(iterations):
                head_kernel.run(flat, learn=True)
            average = head_kernel.average(flat, nodes)
        else:
            average = head_kernel.solve(flat, nodes, iterations=iterations)

        gain_pone, gain_dealer, _folded = head_kernel.exploitability(flat, average)
        solved_gap = gain_pone + gain_dealer
        board.state = warm.state(flat)

        # the reported value awards his heels **before** the play, where the rules put it. Folding
        # it into the boundary instead reads 0.411 at (120, 120) where the engine plays 0.387.
        value = win_head.evaluate(flat, nodes, leaf_pairs, orders, accum, leafy, kit.win,
                                  kit.phase, kit.marginal, pone, dealer, average)

        curve = win_head.crib_curve(flat, nodes, root, leaf_pairs, kit.win, kit.phase,
                                    pone, dealer, average, scores, orders, accum)
        response = discard_update(candidate_values(curve, kit.crib), kit.discards)

        # Fictitious play, not simultaneous best response. Both seats answering each other's last
        # move at once oscillates: measured on this board it flattened at a keep movement of 1.27
        # and then *rose*, at ratios 0.88, 0.95, 0.97, 1.01, 1.02. §6.1's discard solver damps for
        # the same reason and §18.5 records the same mistake being made and undone once already.
        # how far the best response sits from the belief it answered — measured *before* the update,
        # because after one an undamped round has replaced the belief with the response and the
        # distance is zero by construction rather than because anything settled
        gap = float(np.abs(response - keep_dist).sum(axis=0).max() / 2.0)

        step = 1.0 / (index + 2.0) if damping else 1.0
        keep_dist = (1.0 - step) * keep_dist + step * response

        # What the next round consumes is the *values*, so that is the honest movement — a damped
        # keep distribution moves less every round whether or not anything has settled (§18.4 I6).
        # `curve` may be shorter than `scores` asked for -- `crib_curve` shortens the basis near the
        # target -- so the crib is folded to whatever length came back, never to what was requested
        priced = np.einsum('c,cks->ks', fold(kit.marginal, curve.shape[0]), curve)
        share = keep_dist / np.maximum(keep_dist.sum(axis=0, keepdims=True), 1e-300)
        moved = float('inf') if before is None else float(
            (np.abs(priced - before) * share).sum(axis=0).max())
        before = priced

        board.rounds.append(Round(index=index, value=value, frozen=frozen_gap,
                                  solved=solved_gap, moved=moved, response=gap,
                                  seconds=time.perf_counter() - started))
        board.keep_dist, board.average, board.curve = keep_dist, average, curve
        if verbose:
            print(board.rounds[-1], flush=True)
        if moved < tolerance:
            board.stopped = f'what a keep is worth moved {moved:.5f}, under {tolerance}'
            break
    if not board.stopped:
        board.stopped = f'ran out at {rounds} rounds'
    return board


def chain(scores: list, kit: Tables, restart: int = 1, carry_keeps: bool = True,
          **kwargs) -> list:
    """
    A run of boards in order, each starting from the previous one where W2 says that pays.

    `restart = 1` is cold throughout, which is what the band gets and why the sweep's first tier
    needs none of this. Above one, every `restart`-th link starts cold and the rest inherit their
    predecessor's regrets — W2 measured the crossover at **three to five links**, and past it a warm
    link is a *worse* answer at the same budget rather than a slower one, so the interval is a
    correctness setting and not a speed knob.

    `carry_keeps` passes the previous board's keep distribution on regardless of `restart`. That is
    always worth doing and is not the same lever: a neighbouring board's discard is a far better
    starting distribution than the served one, and unlike a strategy sum it carries no stale
    averaging — the loop re-solves it from scratch either way.
    """
    out, state, keeps = [], None, None
    for step, score in enumerate(scores):
        cold = restart <= 1 or step % restart == 0
        board = solve_board(score, kit, keep_dist=keeps if carry_keeps else None,
                            warm_from=None if cold else state, **kwargs)
        out.append(board)
        state, keeps = board.state, board.keep_dist
    return out
