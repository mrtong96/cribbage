"""
The rungs of the ladder: named, immutable policies (DESIGN.md §9.1, §9.7).

**A rung is named by the region it solves, not by what it is.** A rung called "the board-aware
model" gets stronger as the sweep advances, so one name covers several different bots and a rating
table accumulated over weeks silently mixes them -- which is the failure §9.4 forbids for the
anchor, arriving through the back door. `band-239` means the same thing forever, whatever the sweep
does next, and the family is nested and free: every threshold the sweep passes yields a new rung
over artifacts already written, so the ladder *gains* a rung rather than moving one.

**Every rung plays a mixed strategy, and a deterministic one is the degenerate case** rather than a
separate kind of thing with its own code path (§9.1). That is what makes version_3's argmax bug
structurally impossible: there is no second route to a move.

The field spans the range the project can reach, weakest first, so a new rung's rating says how far
above uniform play it sits rather than how it compares to whatever was best last week (§9.7):

    uniform      anchors zero
    heuristic    an informed discard and a naive play -- a crossed variant, and the check that a
                 bot is broken rather than merely weak
    ev           §5.2's fallback, and a rung in its own right
    band-T       board-aware for s_h + s_v >= T, the EV model elsewhere
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from version_5.src.jit import dealing
from version_5.src.model import bulk as bulkmod
from version_5.src.model.bot import Bot
from version_5.src.rules.seats import Seat
from version_5.src.rules.size import Size


class Rung:
    """
    A named policy, and a factory for players of it.

    `name` is the identity and is immutable by construction. `player(seed)` returns something
    answering `discard(state)` and `choose(state)` -- a fresh stream, so two players of one rung do
    not share randomness (§9.2).
    """

    name: str = 'rung'

    def player(self, seed: int | None = None, temperature: float = 0.0):
        raise NotImplementedError

    def __repr__(self) -> str:
        return f'<rung {self.name!r}>'


# --- uniform, which anchors zero ----------------------------------------------------------------

class RandomPlayer:
    """Plays at random, legally. The weakest thing that is still a cribbage player."""

    __slots__ = ('size', '_rng')

    def __init__(self, size: Size, seed: int | None = None):
        self.size = size
        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int | None) -> 'RandomPlayer':
        self._rng = np.random.default_rng(seed)
        return self

    def discard(self, state) -> tuple[int, ...]:
        splits = list(combinations(state.held, self.size.thrown))
        return splits[int(self._rng.integers(len(splits)))]

    def choose(self, state) -> int:
        legal = state.legal
        return int(legal[int(self._rng.integers(len(legal)))])


@dataclass(frozen=True, slots=True)
class Uniform(Rung):
    """
    §9.4's anchor. **Zero stays uniform play**, whatever else joins the field.

    Re-pinning zero to whichever rung is currently strongest would make each iteration's numbers
    incomparable with the last, which is the one thing an anchor exists to prevent. This rung is
    also the only one in the field that cannot drift, because it depends on no artifact.
    """

    size: Size
    name: str = 'uniform'

    def player(self, seed: int | None = None, temperature: float = 0.0):
        return RandomPlayer(self.size, seed)


# --- an informed discard and a naive play -------------------------------------------------------

class HeuristicPlayer:
    """
    Keeps the four cards worth the most at the show, and lays the highest legal card.

    **Crossed on purpose** (§9.7). Its discard is genuinely informed -- `E[show | keep]` over every
    starter, exact from §6.3's table -- and its play is the naivest thing that is still legal. So
    the gap between this and `uniform` is almost all discard, and the gap between this and `ev` is
    almost all play and crib, which is what makes a result readable rather than just ordered.

    The play restates no rule, which is the reason it is this naive: scoring a candidate lay means
    asking what it would award, and §6.5 says that question has one implementation. A stronger
    heuristic wants `PlayerState` to answer it through the kernel, the way `legal` already does.
    """

    __slots__ = ('size', 'shows', 'temperature', '_index', '_rng')

    def __init__(self, size: Size, shows, seed: int | None = None, temperature: float = 0.0):
        self.size = size
        self.shows = shows
        self.temperature = float(temperature)
        self._index = shows.indexer()
        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int | None) -> 'HeuristicPlayer':
        self._rng = np.random.default_rng(seed)
        return self

    def discard(self, state) -> tuple[int, ...]:
        """
        The keep worth the most at the show, sampled at this rung's temperature.

        **Through `draw_softmax_at`, which is the same rule `Bot._pick` uses** rather than a second
        copy of it -- §9.1 says how a policy is served is part of the policy, so a serving grid that
        moves one rung's cards and not another's is measuring two different things (§6.6).
        """
        splits = list(combinations(state.held, self.size.thrown))
        values = np.array(
            [self.shows.at(self._index(tuple(c for c in state.held if c not in throw)))
             for throw in splits], dtype=np.float64)
        scratch = np.zeros(values.shape[0], dtype=np.float64)
        return splits[int(dealing.draw_softmax_at(values, values.shape[0], self.temperature,
                                                  scratch, self._rng.random()))]

    def choose(self, state) -> int:
        """
        The highest legal card. **Deterministic whatever the temperature**, and that is structural.

        Temperature mixes over *values*, and this play has none -- it ranks by rank, not by what a
        lay is worth, precisely so that it restates no rule (§6.5). So this rung is stochastic in
        its discard and fixed in its play, which is worth knowing before reading a serving sweep:
        a temperature row that moves nothing here has not failed, it has nothing to move.
        """
        return int(max(state.legal))


@dataclass(frozen=True, slots=True)
class Heuristic(Rung):
    """The crossed rung, which §9.7 wants so a broken bot is distinguishable from a weak one."""

    size: Size
    shows: object
    name: str = 'heuristic'

    def player(self, seed: int | None = None, temperature: float = 0.0):
        return HeuristicPlayer(self.size, self.shows, seed, temperature)


# --- the model rungs ----------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Model(Rung):
    """
    A solved model as a rung: §5.2's EV fallback, which is also a rung in its own right (§9.7).

    Holds the pieces rather than a `Bot`, because §9.2 plays thousands of pairs and each wants its
    own stream -- while the expensive parts, the head and the discard tables, are shared.
    """

    size: Size
    discarder: object
    head: object
    frozen: object
    name: str = 'ev'

    def player(self, seed: int | None = None, temperature: float = 0.0):
        return Bot(self.size, self.discarder, self.head, self.frozen,
                   seed=seed, temperature=temperature)


@dataclass(frozen=True, slots=True)
class Stored(Rung):
    """
    One board's solved model, served **everywhere** -- which is what makes the EV model a rung.

    §5.1 says an affine `W` reproduces the EV solve, because maximising `a + b * (h - v)` with
    `b > 0` is maximising the differential. So the `(0, 0)` solve on `Lattice.affine` *is* the EV
    model, and serving it at every board is not an approximation of one -- it is the board-free
    policy §5.2 describes, which by construction reads no board.

    Built from the round file rather than from a solved `Head`, which is the point: a head is
    fourteen minutes at the standard size, and a ladder that had to solve one before it could rate
    anything would be a ladder nobody runs. The discard comes from the stored throws for the same
    reason -- `Pegging.of` needs a live head and `prospect.grid` needs sixteen minutes a board.

    That makes the discard a pure strategy where the play is mixed, so `temperature` reaches one and
    not the other. §10.1 records the same limitation for the sampled keep joint.
    """

    size: Size
    board: tuple
    source: object
    frozen: object
    hands: object
    discarder: object = None
    name: str = 'ev'

    def player(self, seed: int | None = None, temperature: float = 0.0):
        return Fixed(self.size, self.board, self.source, self.frozen, self.hands,
                     self.discarder, seed, temperature)


class Fixed:
    """One served model, at every board. See `Stored`."""

    __slots__ = ('size', 'board', 'source', 'hands', 'discarder', 'bot', '_tables')

    def __init__(self, size: Size, board, source, frozen, hands, discarder=None,
                 seed: int | None = None, temperature: float = 0.0):
        self.size = size
        self.board = tuple(board)
        self.source = source
        self.hands = hands
        self.discarder = discarder
        #: this player's own working space for serving stored throws (§6.8's measurement: 1.8x,
        #: and per player rather than shared because the scratch is written to)
        self._tables = bulkmod.thrown_tables(size)
        self.bot = Bot(size, discarder, source.served(self.board), frozen,
                       seed=seed, temperature=temperature)

    def reseed(self, seed: int | None) -> 'Fixed':
        self.bot.reseed(seed)
        return self

    def discard(self, state) -> tuple[int, ...]:
        if self.discarder is not None:
            return self.bot.discard(state)
        return bulkmod.thrown_for(self.size, state.held,
                                  self.source.throws(self.board, state.seat), self.hands,
                                  self._tables)

    def choose(self, state) -> int:
        return self.bot.choose(state)


class Blended:
    """
    Board-aware where the sweep reached, and the fallback everywhere else.

    **One bot, not two composed at the call site** (§9.1). The board is read from the state -- which
    is why both decisions take a `PlayerState` -- and it decides which model answers. A ladder
    result for this is a statement about the blend and nothing else.

    The discard is the **stored throw**, not a re-priced one: `prospect.grid` is sixteen minutes a
    board, so a served board-aware discard reads what the solve already chose, by hand class. That
    makes it a pure strategy where the play is mixed -- the same limitation §10.1 records for the
    sampled keep joint -- so temperature reaches the play here and cannot reach the discard.
    """

    __slots__ = ('size', 'threshold', 'source', 'fallback', 'rung', 'hands', 'temperature',
                 '_bots', '_seed', '_tables')

    def __init__(self, size: Size, threshold: int, source, fallback: Rung, hands,
                 seed: int | None = None, temperature: float = 0.0):
        self.size = size
        self.threshold = threshold
        self.source = source
        #: the isomorphism-class representatives the stored throws are indexed by. Held rather than
        #: rebuilt because `bulk.representatives` is seconds and a discard is per hand
        self.hands = hands
        #: **the fallback rung, not just a player of it.** The per-board bots need the same frozen
        #: tail and discard tables the fallback was built with, and reaching into the *player* for
        #: them only works when that player happens to be a `Bot` -- which it is not when the
        #: fallback is itself served from a round file
        self.rung = fallback
        self.temperature = float(temperature)
        self.fallback = fallback.player(seed, temperature)
        self._seed = seed
        #: as in `Fixed`: this player's own scratch for serving stored throws, never shared
        self._tables = bulkmod.thrown_tables(size)
        #: one `Bot` per board, over that board's served play. Built on first use: a game from
        #: nil-nil touches a handful of a band's boards, and §11 owns whether the resident cost of
        #: the rest is affordable at all
        self._bots: dict = {}

    def reseed(self, seed: int | None) -> 'Blended':
        self._seed = seed
        self.fallback.reseed(seed)
        for one in self._bots.values():
            one.reseed(seed)
        return self

    def _board(self, state) -> tuple[int, int]:
        return (state.score(Seat.PONE), state.score(Seat.DEALER))

    def covers(self, board) -> bool:
        """Whether this rung is board-aware at `board`, rather than falling back (§5.2)."""
        return sum(board) >= self.threshold and self.source.has(board)

    def at(self, state):
        """The bot that answers here, or `None` for the fallback."""
        board = self._board(state)
        if not self.covers(board):
            return None
        got = self._bots.get(board)
        if got is None:
            got = Bot(self.size, getattr(self.rung, 'discarder', None),
                      self.source.served(board), self.rung.frozen,
                      seed=self._seed, temperature=self.temperature)
            self._bots[board] = got
        return got

    def discard(self, state) -> tuple[int, ...]:
        """
        The throw this board's solve chose for this hand's class, or the fallback's below the
        threshold.

        Through `bulk.thrown_for`, which carries the dealt hand onto its representative and the
        stored throw back -- `prospect.sweep` writes throws in the *representative's* card labels,
        so serving one to a real hand is a relabelling and not a lookup.
        """
        board = self._board(state)
        if not self.covers(board):
            return self.fallback.discard(state)
        return bulkmod.thrown_for(self.size, state.held,
                                  self.source.throws(board, state.seat), self.hands,
                                  self._tables)

    def choose(self, state) -> int:
        got = self.at(state)
        return (self.fallback if got is None else got).choose(state)


@dataclass(frozen=True, slots=True)
class Band(Rung):
    """
    `band-T`: board-aware for `s_h + s_v >= T`, the fallback elsewhere.

    **Immutable by construction, which is the point of the name.** The threshold identifies the
    rung rather than a coverage percentage, so the family is nested and free -- every diagonal the
    sweep completes yields another rung over artifacts already on disk, and the spacing of those
    rungs on the ladder is the most direct read of what a diagonal is buying (§9.7).
    """

    size: Size
    threshold: int
    source: object
    fallback: Rung
    hands: object

    @property
    def name(self) -> str:
        return f'band-{self.threshold}'

    def player(self, seed: int | None = None, temperature: float = 0.0):
        return Blended(self.size, self.threshold, self.source, self.fallback,
                       self.hands, seed, temperature)


# --- the crossed field --------------------------------------------------------------------------
#
# §9.7 asks for "crossed variants that differ in exactly one component", and §9.8 makes that a
# grid: six discards against three plays. What follows is the crossing itself. The models being
# crossed are not new -- they are `Discard` under different objectives and the three plays that
# already exist -- so nothing here knows anything about cribbage.

#: separates the two halves' random streams. A crossed player draws for its discard and for its
#: play from policies that are usually different objects but need not be, and two halves sharing
#: one stream would correlate decisions that the field is trying to vary independently (§9.2)
STREAM = 7919


class Throwing:
    """
    A seat that only discards, for one half of a crossing.

    `choose` raises rather than returning something: a `Throwing` reaching a lay means the
    crossing is wired backwards, and a policy that quietly played a legal card instead would make
    a rung that is not the rung its name says it is -- which §9.1 is entirely about.
    """

    __slots__ = ('size', 'discarder')

    def __init__(self, size: Size, discarder):
        self.size = size
        self.discarder = discarder

    def reseed(self, seed):
        return self

    def discard(self, state) -> tuple:
        return self.discarder.choose(state.seat, tuple(state.held))

    def choose(self, state) -> int:
        raise NotImplementedError('a discard-only policy was asked to lay a card')

    def __repr__(self) -> str:
        return f'<throwing {self.discarder!r}>'


class CrossedPlayer:
    """
    One seat, discarding by one policy and laying by another.

    Delegation is total in both directions, which is what makes a gap between two crossed rungs
    attributable: if this could adjust either half, the difference between `a+p` and `b+p` would
    no longer be `a` against `b`.
    """

    __slots__ = ('throwing', 'playing')

    def __init__(self, throwing, playing):
        self.throwing = throwing
        self.playing = playing

    def reseed(self, seed):
        self.throwing.reseed(seed)
        self.playing.reseed(None if seed is None else seed + STREAM)
        return self

    def discard(self, state) -> tuple:
        return self.throwing.discard(state)

    def choose(self, state) -> int:
        return self.playing.choose(state)

    def __repr__(self) -> str:
        return f'<crossed {self.throwing!r} + {self.playing!r}>'


@dataclass(frozen=True, slots=True)
class Crossed(Rung):
    """
    A rung that is one discard model and one pegging model, named for both.

    **The name carries both halves**, because §9.1's whole requirement of a rung is that its name
    pins which policy it is -- and in a grid where two rungs share a discard and differ in a play,
    a name that mentioned only one of them would label two different policies identically.
    """

    size: Size
    throwing: Rung
    playing: Rung
    name: str = 'crossed'

    def player(self, seed: int | None = None, temperature: float = 0.0):
        return CrossedPlayer(
            self.throwing.player(seed, temperature),
            self.playing.player(None if seed is None else seed + STREAM, temperature))


@dataclass(frozen=True, slots=True)
class Discarding(Rung):
    """One `Discard` as a rung's discarding half: §9.8's rungs two to six."""

    size: Size
    discarder: object
    name: str = 'discarding'

    def player(self, seed: int | None = None, temperature: float = 0.0):
        return Throwing(self.size, self.discarder)


@dataclass(frozen=True, slots=True)
class Pegging(Rung):
    """
    §9.9's chain as a rung: one `Pegger`, whose `uses` decide which link it is.

    The keeps table is held here rather than inside `Pegger` so that two rungs differing only in
    whether they read it are built from the same object -- `p-safe` and `p-read` differ in one
    argument, which is what makes the gap between them that argument's worth (§9.8).
    """

    size: Size
    uses: tuple
    keeps: object = None
    name: str = 'p-greedy'

    def player(self, seed: int | None = None, temperature: float = 0.0):
        from version_5.src.ladder.pegging import Pegger
        return Pegger(self.size, uses=self.uses, keeps=self.keeps, seed=seed,
                      temperature=temperature, name=self.name)
