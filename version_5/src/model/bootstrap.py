"""
`W` at a board the sweep has not reached, from the EV model's own hands (DESIGN.md §5.2, §12.8).

The trainer needs a win probability at every board and §8's sweep has solved a handful of 14,641.
What stood in the gap was `Lattice.affine` -- `0.5 + 0.002 * (h - v)` -- which is a fixture built to
make M13's acceptance provable rather than a model of anything, and it is wrong in the way that
matters most: it is linear, and §3.5 records that the curvature is where the linear shortcuts die.

This computes the gap instead, from two histograms of the EV model playing itself. The model is
board-blind (§5.2), so what a hand awards has the **same** distribution at every board and one
sample drives every cell:

  * `joint[gp, gd]` -- how often a hand leaves the pone `gp` points and the dealer `gd`;
  * `first[x, y]` -- how often, when the pone needed `x`, the dealer needed `y`, and both got
    there, the pone got there first. §5.3's award order decides that and nothing else does.

Given those, `W` satisfies §5.6's recurrence over the whole lattice, and the lattice is a DAG:
every hand awards at least one point, so each successor has a strictly greater total and a board
depends only on boards nearer the end. Sweeping totals downwards therefore solves it in one pass,
exactly -- there is no iteration to converge and no tolerance to state.

**Solved boards override rather than compete.** Where the sweep has produced a `W`, that value is
used and the recurrence is not evaluated at all; boards below it then read it through the successor
term. So this is a bootstrap *off* the band, and it improves as the band fills, which is why it is
a script and not a stored constant.

**What it inherits, stated so it is not claimed away.** The joint is the EV model's, so the answer
is "`W` if both seats go on playing the EV model", not "`W` under optimal play". That is the right
question for this fallback -- it is what the trainer's rollouts actually do outside the band
(§12.6) -- and it is a different question from the one the sweep answers, which is why a solved
board replaces it rather than being averaged with it.
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np

from version_5.src.jit import dealing, leaf
from version_5.src.model.board import Lattice
from version_5.src.rules import hand as rules_hand
from version_5.src.rules.seats import SEAT_SLOTS, Seat, slot_of
from version_5.src.rules.size import Size
from version_5.src.store import artifact


def ladder_of(awards, room: int, out=None) -> np.ndarray:
    """
    §5.6's ladder for one played hand: `out[k]` is the **dealer's total when the pone reached `k`**.

    That is the only thing a crossing comparison needs. `leaf.crossed_first` reads it as
    `ladder[need_pone] < need_dealer` -- the pone is first exactly when the dealer had not yet got
    there at the moment the pone did -- so a ladder plus the two gains answers the race from every
    board at once.

    Entry 0 is the dealer's total before anything scored, which is zero and is never lifted.
    """
    out = np.zeros(room + 2, dtype=np.int64) if out is None else out
    out[:] = 0
    pone = dealer = 0
    for one in awards:
        if one.seat is Seat.PONE:
            # an award can jump several rungs at once, and every rung it passes was reached with
            # the dealer on the total it is on now
            out[pone + 1:pone + one.points + 1] = dealer
            pone += one.points
        else:
            dealer += one.points
    # past the pone's total the ladder is never read, but a stale value there would make an
    # out-of-range `need` look reachable, so it is pinned to something no need can be under
    out[pone + 1:] = np.iinfo(np.int64).max
    return out


@dataclass(frozen=True, slots=True)
class Outcomes:
    """
    What a sample of hands says about the two questions the recurrence asks.

    Counts rather than probabilities, so two samples add and a longer run extends a shorter one.
    """

    size: Size
    #: `[pone gain, dealer gain]`
    joint: np.ndarray
    #: `[pone need, dealer need]`, counting only the hands where **both** seats got there
    first: np.ndarray
    hands: int

    @property
    def reach(self) -> int:
        """The most points one seat can take in a hand, which is what sizes both tables."""
        return self.joint.shape[0] - 1

    def tails(self) -> np.ndarray:
        """`[x, y] -> how many hands had the pone at `x` or more and the dealer at `y` or more`."""
        got = np.zeros((self.reach + 2, self.reach + 2), dtype=np.int64)
        got[:self.reach + 1, :self.reach + 1] = (
            self.joint[::-1, ::-1].cumsum(axis=0).cumsum(axis=1)[::-1, ::-1])
        return got

    def __repr__(self) -> str:
        pone = (self.joint.sum(axis=1) * np.arange(self.reach + 1)).sum() / max(self.hands, 1)
        dealer = (self.joint.sum(axis=0) * np.arange(self.reach + 1)).sum() / max(self.hands, 1)
        return (f'<outcomes over {self.hands:,} hands: pone {pone:.3f}, dealer {dealer:.3f}, '
                f'reach {self.reach}>')


def observe(size: Size, pone, dealer, draws: int, seed: int = 0) -> Outcomes:
    """
    Play `draws` hands of the model against itself and histogram what they awarded.

    **Played from nil-nil, so no hand is cut short.** `Hand.awards` stops at a crossing, and a
    truncated hand would understate every gain and leave the ladder short -- so the board the sample
    is taken from has to be one no hand can finish from. Asserted rather than assumed.

    Reproducible through `jit.dealing.seed`, which is where the deal's randomness lives; the two
    players carry their own streams and are seeded by the caller.
    """
    room = leaf.reach(size)
    joint = np.zeros((room + 1, room + 1), dtype=np.int64)
    # a difference array over the dealer's need, summed at the end: one sampled hand answers the
    # race for a whole *rectangle* of boards, not a point, because the ladder is monotone
    edges = np.zeros((room + 2, room + 3), dtype=np.int64)
    ladder = np.zeros(room + 2, dtype=np.int64)

    dealing.seed(seed)
    deck, into = dealing.fresh(size), np.zeros((2, size.dealt), dtype=np.int64)
    fresh = {Seat.PONE: 0, Seat.DEALER: 0}
    players = {Seat.PONE: pone, Seat.DEALER: dealer}

    for _ in range(draws):
        got = rules_hand.play(rules_hand.deal(size, deck, into), fresh, size,
                              lambda state: players[state.seat].discard(state),
                              lambda state: players[state.seat].choose(state))
        if got.winner is not None:
            raise RuntimeError('a hand from nil-nil finished the game, so its awards are cut '
                               'short and every gain it reports is a lower bound')
        gp, gd = got.scores[Seat.PONE], got.scores[Seat.DEALER]
        joint[gp, gd] += 1
        if gp and gd:
            ladder_of(got.awards, room, ladder)
            # the pone crossed `x` before the dealer crossed `y` exactly when `y > ladder[x]`, so
            # each `x` contributes the half-open run of `y` from there up to what the dealer took
            need = np.arange(1, gp + 1)
            lo = ladder[1:gp + 1] + 1
            live = lo <= gd
            edges[need[live], lo[live]] += 1
            edges[need[live], gd + 1] -= 1

    first = edges.cumsum(axis=1)[:, :room + 2]
    return Outcomes(size, joint, first, draws)


def solve(got: Outcomes, known=None) -> Lattice:
    """
    §5.6's recurrence over the whole lattice, in one downward pass over the board total.

    `known` maps `(pone score, dealer score)` to the **pone's** win probability at that board, and
    those cells are taken rather than computed -- a solved board is an answer to a different and
    better question (§8), so it replaces this one instead of being blended with it.

    At a board where the pone needs `x` and the dealer needs `y`, a hand does one of four things,
    and only the last is a lookup: the pone crosses alone, the dealer crosses alone, both cross and
    §5.3's order decides, or nobody crosses and the board moves. The deal alternates, so the
    successor is read from the far side -- the pone of this hand is the dealer of the next.
    """
    size, target = got.size, got.size.target
    if got.joint[0, 0]:
        # the recurrence is well-founded only because a hand always moves the board: §5.3's play
        # awards the last card to somebody, so `(0, 0)` cannot happen. If it did, a board's value
        # would depend on its own transpose at the same total, which this pass has not computed --
        # silently, and reading a zero
        raise ValueError(f'{got.joint[0, 0]} sampled hands awarded nothing to either seat, so the '
                         f'board lattice is not a DAG and cannot be solved in one pass')
    known = {} if known is None else {(int(a), int(b)): float(v) for (a, b), v in known.items()}
    hands = float(got.hands)
    reach = got.reach
    # `[dealer gain, pone gain]`, so that a block of it lines up with a block of `w` directly
    moved = np.ascontiguousarray(got.joint.T).astype(np.float64) / hands
    tail = got.tails().astype(np.float64) / hands
    first = got.first.astype(np.float64) / hands

    #: `w[pone score, dealer score]` -- the probability the seat **dealt to this hand** wins the
    #: game. One plane, because §4.3's antisymmetry gives the other for free
    w = np.zeros((target + 1, target + 1), dtype=np.float64)
    for total in range(2 * target - 2, -1, -1):
        for pone in range(max(0, total - target + 1), min(total, target - 1) + 1):
            dealer = total - pone
            seen = known.get((pone, dealer))
            if seen is not None:
                w[pone, dealer] = seen
                continue
            x, y = target - pone, target - dealer
            xi, yi = min(x, reach + 1), min(y, reach + 1)
            # crossed alone, or crossed together and got there first
            value = first[xi, yi] + (tail[xi, 0] - tail[xi, yi])
            block = moved[:yi, :xi]
            if block.size:
                value += float((block * (1.0 - w[dealer:dealer + yi, pone:pone + xi])).sum())
            w[pone, dealer] = value

    values = np.zeros((target + 1, target + 1, len(SEAT_SLOTS)), dtype=np.float64)
    live = w[:target, :target]
    values[:target, :target, slot_of(Seat.PONE)] = live
    values[:target, :target, slot_of(Seat.DEALER)] = 1.0 - live.T
    return Lattice.of(size, values)


#: One file for the whole lattice, beside the boards it was bootstrapped from.
GENERATOR = 'model.bootstrap'
ARTIFACT = pathlib.Path('lattice') / 'bootstrap.npz'


def path_for(root=None) -> pathlib.Path:
    """Where the bootstrapped lattice lives. `root` overrides `artifact.RESOURCES` as elsewhere."""
    return (artifact.RESOURCES if root is None else pathlib.Path(root)) / ARTIFACT


def keyed_to(size: Size) -> str:
    """
    The digest a stored lattice is keyed against: **the size, and nothing else**.

    Deliberately not the sample or the set of solved boards. This artifact is *expected* to go out
    of date -- refilling it as the band grows is the point -- so keying it to its inputs would make
    every stored copy refuse to load the moment a board finished, which is the opposite of useful.
    What must never happen is reading a lattice built for another game, and that is what the size
    catches (§6.7).
    """
    return artifact.digest_of('bootstrap', size.ranks, size.suits, size.dealt,
                              size.kept, size.target)


def save(lattice: Lattice, got: Outcomes, root=None) -> pathlib.Path:
    """Store the lattice with the histograms it came from, so a reader can audit the inputs."""
    where = path_for(root)
    artifact.save(where, {'values': lattice.values, 'joint': got.joint, 'first': got.first,
                          'hands': np.array([got.hands], dtype=np.int64)},
                  generator=GENERATOR, keyed_to=keyed_to(lattice.size), compress=True)
    return where


def load(size: Size, root=None) -> Lattice | None:
    """
    The stored lattice, or `None` where none has been built for this size.

    `None` rather than raising: a caller that has not run the script yet has a fallback of its own
    (§5.2's affine fixture), and this is the question "is there a better one available".

    **Not built for this size counts as not built**, which is why the key is compared here rather
    than passed to `artifact.load`. One tree holds one of these, so a mini caller meeting a standard
    one is the ordinary case and not a fault -- while a file that is the wrong *format*, or missing
    its values, still raises, because that is a broken artifact rather than an absent one.
    """
    where = path_for(root)
    if not where.exists():
        return None
    got = artifact.load(where, requires=('values',))
    if got.keyed_to != keyed_to(size):
        return None
    return Lattice(size, got['values'])
