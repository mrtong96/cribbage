"""
Pricing one decision from stored artifacts (DESIGN.md §12.4, §12.6).

**Two of the three things a review asks have a closed form**, and sampling them would be paying to
estimate what the solver computed exactly:

| what a review asks | how | from |
| --- | --- | --- |
| the discard, in `W` | exact, 4.75 ms | `prospect.grid`, 0.79 MB a board (`loop.save_grid`) |
| the discard, in points | exact, instant | the **EV model's** `Pegging`, one board-free artifact |
| a lay, either unit | sampled (§12.6) | `trainer.rollout` |

So this module reads, and `rollout` samples. The split is not an implementation detail: a sampled
number carries an error bar that §12.5 then has to gate on, and a read one does not, so the advice a
learner sees is sharper wherever the artifact exists.

**The points `Pegging` is the EV model's and is not per board.** `Pegging` is the *play's*
contribution, which `Discard.rank` adds hand, heels and crib on top of -- so it has to come from a
head whose leaf is play-only, and `board.leaf_for` is not one: §6.4 carries the shows and heels
through it too. `at_board` therefore cannot produce a correct one at any board, and does not try.
What it can produce is `G`, which prices every split in `W` directly and includes the crib. Points
are board-free anyway (§5.2), so one EV artifact serves the whole lattice.

**Both units always** (§12.4). Points come from `Discard.rank` -- §5.4's fifteen candidates with
their hand, play, heels and crib terms -- and win probability from `prospect.values`, the same
contraction the discard sweep maximises over. Neither switches on by region: where the board is
outside the band the `W` side is the affine fixture and says so through `Doubt.FALLBACK`, rather
than being silently omitted.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from version_5.src.model import board as boardmod, bootstrap, loop
from version_5.src.model import prospect as prospectmod, surface
from version_5.src.trainer import rollout
from version_5.src.rules.size import Size
from version_5.src.trainer.review import POINTS, WIN, Cost, Doubt, Review


def lattice_for(size: Size, boards=None, root=None, base=None):
    """
    The `W` surface a review should value a hand against: **solved where it is, affine elsewhere**.

    A rollout ends by reading `W` at the board the hand hands on to (§5.1's leaf), so the lattice it
    reads is not a detail -- it is where every number in the win column comes from. `Surface.lattice`
    starts as `Lattice.of`, which is **zeros** apart from the decided edges, and a trainer handed one
    of those prices every non-terminal continuation at zero. The symptom is not an error: it is a
    full column of confident win probabilities that are really "did this hand end the game".

    So unswept boards fall back to `Lattice.affine`, the fixture §5.2 already plays by, and
    `standing` labels those decisions `FALLBACK` -- priced in a unit the model there was not
    optimised for, which is §12.5's third source and is said rather than hidden.

    **The base is the bootstrapped lattice where one has been built** (`model.bootstrap`), which
    solves §5.6's recurrence over the EV model's own hand distribution with the solved boards as
    boundary conditions. Failing that it is the affine fixture, which corresponds to no player at
    all. `standing` labels either as `FALLBACK`, since neither is the board's own solution.

    `boards` defaults to every board with a checkpoint under `root`.
    """
    if base is None:
        base = bootstrap.load(size, root) or boardmod.Lattice.affine(size)
    return surface.restored(size, base, boards, root)


def standing(board, root=None, settled: float = surface.SETTLED,
             patience: int = surface.PATIENCE):
    """
    `(epsilon, Doubt)` for one board, read from what its solve actually recorded (§12.5, §8.6).

    **Three sources of softness, each known per state**, and a review that names which one applies
    is worth more than one that hedges uniformly:

      * no checkpoint -- the board is outside the swept band, so the answer is the EV model's and
        is being priced in a unit it was not optimised for (§5.2);
      * a checkpoint that did not meet §8.6's bar -- the board's own exit `epsilon` bounds what any
        cost there can mean, and `loop.at_fixed_point` is what decides;
      * a checkpoint that did -- nothing softer than the model itself.

    `epsilon` is the pooled duality gap of the last round, which is the quantity §4.4 states the
    bar against and the number §12.5 refuses to report beneath.

    **A board solved for another objective counts as outside the band**, because it is. `(0, 0)` is
    the EV model, solved against the affine fixture (§5.2), so its checkpoint is real and its value
    is not a win probability -- and reporting it as `NONE` would tell a learner that the one board
    the sweep has *not* answered is the one it is surest about. `surface.OTHER_OBJECTIVE` names
    these in one place and `surface.restored` keeps them out of the lattice for the same reason.

    This exists because the enum alone is not the feature. Every board version_5 has solved so far
    would return `UNCONVERGED` under the tightened bar, and a trainer that quietly reported their
    costs as exact would be overstating every one of them.
    """
    if tuple(board) in surface.OTHER_OBJECTIVE:
        return 0.0, Doubt.FALLBACK
    files = sorted(loop.board_root(board, root).glob('round*.npz'))
    if not files:
        return 0.0, Doubt.FALLBACK
    with np.load(files[-1]) as got:
        s = got['scalars']
    epsilon = float(s[-1, 1] + s[-1, 2])
    if loop.at_fixed_point(s[:, 3], s[:, 6], settled, patience):
        return epsilon, Doubt.NONE
    return epsilon, Doubt.UNCONVERGED


class Both:
    """
    One advisor over two, so a session prices every decision it meets.

    **The two halves are genuinely different instruments** -- the discard is read from an artifact
    and the play is sampled -- and keeping them separate is what lets a caller configure §13.3's
    drill with the discard alone, or price a play at a board whose grid was never written. This
    composes them without either having to know about the other.
    """

    __slots__ = ('throwing', 'playing')

    def __init__(self, throwing, playing):
        self.throwing = throwing
        self.playing = playing

    def discard(self, state, chosen):
        return None if self.throwing is None else self.throwing.discard(state, chosen)

    def choose(self, state, chosen):
        return None if self.playing is None else self.playing.choose(state, chosen)

    def __repr__(self) -> str:
        return f'<advice: {self.throwing!r} + {self.playing!r}>'


class Playing:
    """
    The play, priced by rollout, because nothing stored gives it (§12.6).

    Holds the two callables `rollout` needs and the lattice a hand's outcome is valued through. The
    opponent is the **served model**, which is what makes the estimate unbiased rather than merely
    cheap: a rollout is then a sampled draw of the counterfactual value CFR computes exactly.

    `draws` is the whole latency budget. §12.7 makes post-game review the product and lets in-game
    review be slow, so this is set high for a review and low for a hint.
    """

    __slots__ = ('size', 'throw', 'lay', 'weights', 'lattice', 'board', 'draws', 'seed',
                 'epsilon', 'doubt')

    def __init__(self, size: Size, throw, lay, lattice, board=(0, 0), draws: int = 400,
                 seed: int = 0, epsilon: float = 0.0, doubt: Doubt = Doubt.SAMPLED,
                 weights=None):
        self.size = size
        self.throw = throw
        self.lay = lay
        #: `weights(view, legal) -> a weight per legal card, or None past the window`, which is
        #: exactly `Bot._in_window`. **The best action is read from this and not from the sample**:
        #: at equilibrium every action in the average strategy's support has equal counterfactual
        #: value and everything outside it has less, so the support *is* the set of best actions,
        #: and the stored policy answers "what should I have done" without any sampling error at
        #: all (§12.6). Sampling is for the *cost*, which is the part with no closed form.
        self.weights = weights
        self.lattice = lattice
        self.board = tuple(board)
        self.draws = draws
        self.seed = seed
        self.epsilon = float(epsilon)
        self.doubt = doubt

    def discard(self, state, chosen):
        """`None`: pair this with `Discarding`, which prices the throw exactly (§12.6)."""
        return None

    def _best(self, state, actions):
        """
        Which action the **stored strategy** says is best, as an index into `actions`, or `None`.

        `None` in two cases, and they are different. Without a `weights` callable this advisor was
        not given a policy to read, so the sampled argmax is all there is. Past the window the
        served model has no strategy at all -- the continuation is §5.5's frozen tail -- and the
        sample is again the only answer. Both fall back, and the caller says which in the note,
        because "the model prefers this" and "the sample preferred this" are different claims.
        """
        if self.weights is None:
            return None
        got = self.weights(state, list(actions))
        if got is None or not len(got):
            return None
        return int(np.argmax(got))

    def choose(self, state, chosen) -> Review:
        """
        Every legal card against the same sampled continuations, best first.

        **The error is carried, not discarded**, because it is what §12.5 gates on: a cost inside
        its own standard error has not been resolved and saying so is more useful than a decimal
        that implies it was. The best action's error is kept too, since the *difference* of two
        sampled means is what a learner is shown and both arms contribute to it.
        """
        try:
            got = rollout.lay_values(self.size, state, self.throw, self.lay, self.lattice,
                                     self.board, draws=self.draws, seed=self.seed)
        except rollout.Inconsistent:
            # the opponent is not the model this belief came from, so there is no sample to price
            # against. **Declined rather than guessed**: §12.5 would rather say nothing than price
            # a lay against a belief that cannot explain the cards already on the table, and
            # `Reviewing` counts what went unpriced so a report never implies it was reviewed
            return None
        return self._review(state, chosen, got)

    def _review(self, state, chosen, got) -> Review:
        best = self._best(state, [one.action for one in got])
        if best is None:
            best = max(range(len(got)), key=lambda i: got[i].win)
        # **the model's pick leads, then the rest by what the sample measured.** `Review.best` is
        # `costs[0]`, so ordering purely by the sample would report the sampled argmax as the right
        # answer and undo the whole point of reading the support. A sampled value above the model's
        # pick then shows as a *negative* cost, which is honest -- it says the sample disagrees, and
        # §12.5 declines to report it because it is not above the bar.
        order = [best] + sorted((i for i in range(len(got)) if i != best),
                                key=lambda i: -got[i].win)
        costs = tuple(
            Cost(action=int(got[i].action),
                 win=float(got[best].win - got[i].win),
                 points=float(got[best].points - got[i].points),
                 # the difference of two independent sampled means, which is what is displayed
                 error=float((got[best].error ** 2 + got[i].error ** 2) ** 0.5),
                 doubt=self.doubt)
            for i in order)
        read = self._best(state, [one.action for one in got]) is not None
        return Review(kind='play', board=self.board, seat=state.seat,
                      chosen=int(chosen), costs=costs, snapshot=state, doubt=self.doubt,
                      epsilon=self.epsilon, unit=WIN,
                      note=f'{got[0].draws} shared continuations; best action '
                           f'{"read from the stored play" if read else "taken from the sample"}')

    def __repr__(self) -> str:
        return f'<play advice at {self.board}, {self.draws} rollouts a lay>'


class Discarding:
    """
    The discard, priced exactly in both units, with no sampling and no solved head.

    Holds the two artifacts a board's discard advice needs and nothing else: the crib basis and the
    show table, which are board-free and built once; `Discard`, rebuilt from the round's stored
    pegging vectors; and `G`, the board's own grid. A trainer over a band holds one of the first
    pair and one of the second per board (§11).
    """

    __slots__ = ('size', 'discarder', 'grid', 'crib', 'board', 'epsilon', 'doubt')

    def __init__(self, size: Size, discarder, crib, grid=None, board=(0, 0),
                 epsilon: float = 0.0, doubt: Doubt = Doubt.NONE):
        self.size = size
        self.discarder = discarder
        self.crib = crib
        #: `None` where this board was never solved, which makes the `W` column unavailable rather
        #: than wrong -- §12.5's third source, reported rather than papered over
        self.grid = grid
        self.board = tuple(board)
        self.epsilon = float(epsilon)
        self.doubt = doubt

    def values(self, state):
        """
        `(points, win)` per split, in `Discard.rank`'s order, or `(points, None)` with no grid.

        **The two are computed from the same fifteen splits in the same order**, so a caller can zip
        them without matching throws back up -- which is the step that would silently pair a split's
        points with another split's win probability, and produce a plausible table.
        """
        ranked = self.discarder.rank(state.held, state.seat)
        points = np.array([one.value for one in ranked], dtype=np.float64)
        if self.grid is None:
            return ranked, points, None

        # `prospect.values` enumerates `combinations(hand, thrown)`; `Discard.rank` returns its own
        # order. Line them up by the throw itself rather than by position, because the two are not
        # required to agree and a reader cannot see it if they stop agreeing.
        prospectmod._SUITS.clear()
        got = prospectmod.values(self.size, self.grid, self.crib,
                                 tuple(int(card) for card in state.held),
                                 prospectmod.PONE if state.seat.name == 'PONE'
                                 else prospectmod.DEALER, None)
        at = {throw: got[i] for i, throw in
              enumerate(combinations(tuple(int(c) for c in state.held), self.size.thrown))}
        win = np.array([at[tuple(sorted(int(c) for c in one.throw))] for one in ranked])
        return ranked, points, win

    def discard(self, state, chosen) -> Review:
        """
        Every split priced against the best one, best first.

        **The best split is chosen on `W` where there is a grid and on points where there is not**,
        and that is §5.2's seam made concrete rather than a fallback: the two disagree exactly where
        position matters, which §12.2 calls the pedagogically interesting moment. Ordering by the
        unit the model actually optimised is the only defensible choice; ordering by points at a
        board where `W` exists would teach the approximation.
        """
        ranked, points, win = self.values(state)
        #: **the unit this model optimised**, which is what a cost is gated against (§12.5). With a
        #: grid the board was solved for `W`; without one this is the EV model, which maximises the
        #: differential and whose `epsilon` is in points
        unit = WIN if win is not None else POINTS
        lead = win if win is not None else points
        best = int(np.argmax(lead))
        order = np.argsort(-lead)

        # `nan` and not zero where the win column does not exist: zero is a real cost meaning "this
        # was just as good", and a missing price summed as zero makes a session over a partly swept
        # lattice report itself as better than it was
        costs = tuple(
            Cost(action=tuple(sorted(int(c) for c in ranked[i].throw)),
                 win=float(win[best] - win[i]) if win is not None else float('nan'),
                 points=float(points[best] - points[i]),
                 error=0.0,
                 doubt=self.doubt)
            for i in order)
        return Review(kind='discard', board=self.board, seat=state.seat,
                      chosen=tuple(sorted(int(c) for c in chosen)), costs=costs, snapshot=state,
                      doubt=self.doubt, epsilon=self.epsilon, unit=unit,
                      note='' if win is not None else
                           'no grid for this board, so only the points column is real')

    def choose(self, state, chosen):
        """
        `None`: this advisor does not price the play.

        **Declined rather than raised**, because a discard-only advisor is a legitimate
        configuration -- §13.3's EV drill is mostly about the throw, and the discard is the half
        with a closed form (§12.6). `Reviewing` counts what it could not price and says so, so a
        session report never implies the play was reviewed when it was not.
        """
        return None

    def __repr__(self) -> str:
        return (f'<discard advice at {self.board}, '
                f'{"both units" if self.grid is not None else "points only"}, '
                f'{self.doubt.value}>')
