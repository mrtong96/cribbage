"""
§9.8's crossed field: six discard models against three pegging models.

**Eighteen rungs so the ladder says which skill is worth what**, rather than only how strong a bot
is. §9.7 asks for "crossed variants that differ in exactly one component"; this makes that a grid,
and the grid is what separates an interaction from a main effect -- a discard that keeps pegging
cards is worth more beside a play that can use them, and a one-at-a-time sweep cannot see it.

**The six discards are a chain, each adding one thing to what the choice sees**, so the gap
between consecutive rungs is that thing's worth:

| rung | what enters | the skill |
| --- | --- | --- |
| `d-uniform` | nothing | -- |
| `d-show` | the keep's own show | keeping a hand that counts |
| `d-owncrib` | plus the crib, when dealing | taking your own crib |
| `d-blindcrib` | plus the crib either way, filled from the deck | not feeding theirs |
| `d-modelcrib` | the crib filled from the model's own throws | knowing what they throw |
| `d-ev` | plus the play | discarding for the peg |

Only three terms can vary across the fifteen splits -- the keep's show, the keep's pegging value,
and the crib -- because `Discard.rank` computes the starters, the heels and the villain's show
before the candidates and hands every one of them the same values. So six is not a round number
chosen for the table: it is those three terms switched on in order, with the crib's *assumption*
split into three of its own, which is where most of the discard's difficulty lives.

**What is expensive is shared.** The crib basis, the show table, the pegging vectors, the frozen
tail and the served head are one object each across all eighteen; what differs between rungs is an
objective function and a belief, both of which `Discard` already takes as parameters.
"""
from __future__ import annotations

import pathlib

import numpy as np

from version_5.src.ladder import pegging as peggingmod, rung as rungmod, \
    source as sourcemod
from version_5.src.model import boundary as bnd, bulk as bulkmod, crib as cribmod
from version_5.src.model import shows as showmod
from version_5.src.model.discard import Discard, Pegging, additive, both_cribs, own_crib, show_only
from version_5.src.model.tabular import Tabular
from version_5.src.rules.seats import Seat
from version_5.src.rules.size import STANDARD, Size
from version_5.src.store import artifact

#: the EV model's play contribution, board-free and the same for the whole lattice (§12.6)
EV_PEGGING = 'model/ev_pegging.npz'

#: the board the EV model is the solve of (§5.2). Its stored throws are the belief `d-modelcrib`
#: and `d-ev` assume the villain is throwing under
EV_BOARD = (0, 0)

#: where a swept variant's throws are kept, one artifact per discard rung
SWEPT = 'ladder/throws-{name}.npz'


class Parts:
    """
    Everything the eighteen rungs share, built once.

    Held as an object rather than rebuilt per rung because the crib basis and the frozen tail are
    seconds each and the field asks for them eighteen times -- and because two rungs differing in
    an objective must not also differ in the tables they read, or the gap between them is not the
    objective's.
    """

    def __init__(self, size: Size = STANDARD, root=None, spec: tuple = None):
        self.size = size
        #: which frozen continuation this model was built against (§5.5). Held rather than read
        #: from the module constant so that two models trained against different tails can be
        #: rated against each other in one process -- which is the only way to measure what the
        #: tail is worth
        self.spec = bnd.TAIL if spec is None else tuple(spec)
        self.crib = cribmod.crib_for(size)
        self.shows = showmod.table_for(size)
        self.hands = bulkmod.representatives(size)
        self.frozen = bnd.tail_for(size, self.spec)
        self.pegging = self._pegging(root)
        self.ev = self._ev(root)
        #: the class distributions, built on demand and kept: the conversion sweeps a million
        #: hand classes and both seats' beliefs are asked for by five of the six discards
        self._beliefs: dict = {}

    def _pegging(self, root) -> Pegging | None:
        """The EV model's play term, or `None` where it has not been built for this size."""
        where = (artifact.RESOURCES if root is None else pathlib.Path(root)) / EV_PEGGING
        if not where.exists():
            return None
        got = artifact.load(where, requires=('pegging_pone', 'pegging_dealer'))
        return Pegging.restored(got.arrays, self.size)

    def _ev(self, root):
        """The served EV model, or `None` where its board was never solved."""
        try:
            got = sourcemod.Eager(self.size, [EV_BOARD], root=root)
        except Exception:
            return None
        if not got.has(EV_BOARD):
            return None
        return rungmod.Stored(self.size, EV_BOARD, got, self.frozen, self.hands)

    def throws(self, seat: Seat):
        """
        What the EV model throws, as the **class distribution** `Discard` wants (§5.8).

        The stored table is one throw per hand class -- an argmax, not a belief -- and `Crib`
        needs mass over the 169 throw classes instead. `bulk.throws_of` is the conversion, and it
        is weighted by `cardinalities` because classes are not equally likely: a class holding
        four of a rank has fewer physical hands than one holding four ranks, and tallying without
        that builds a prior over *classes* where the game deals over *holdings*.

        `None` where the model is absent, which `Discard` reads as the untouched deck -- so a
        field built without it still has four of its six discards and says so through the names
        it returns rather than by failing.
        """
        if self.ev is None:
            return None
        if seat not in self._beliefs:
            bulk = bulkmod.Bulk(self.size, self.crib, self.pegging, self.shows)
            weights = bulkmod.cardinalities(self.size, self.hands)
            thrown = np.asarray(self.ev.source.throws(EV_BOARD, seat))
            self._beliefs[seat] = bulkmod.throws_of(bulk, thrown, weights)
        return self._beliefs[seat]

    def __repr__(self) -> str:
        got = [name for name, on in (('pegging', self.pegging is not None),
                                     ('served head', self.ev is not None)) if on]
        return f'<field parts: {", ".join(got) if got else "tables only"}>'


class Believed:
    """
    A `Discard` whose villain belief depends on which seat is asking.

    §5.8's belief is per seat -- what the pone throws and what the dealer throws are different
    distributions -- and `Discard` takes one at construction. Rather than make the caller hold two
    objects and remember which, this holds both and dispatches. `Discard.choose` is the whole
    interface a rung needs.
    """

    __slots__ = ('by_seat',)

    def __init__(self, by_seat: dict):
        self.by_seat = dict(by_seat)

    def choose(self, seat: Seat, held) -> tuple:
        return self.by_seat[seat].choose(seat, held)

    def rank(self, held, seat: Seat):
        return self.by_seat[seat].rank(held, seat)

    def __repr__(self) -> str:
        return f'<believed {self.by_seat[Seat.PONE]!r}>'


#: §9.8's discard chain after `d-uniform`: the objective and whether it believes a villain
CHAIN = (('d-show', show_only, False),
         ('d-owncrib', own_crib, False),
         ('d-blindcrib', both_cribs, False),
         ('d-modelcrib', both_cribs, True),
         ('d-ev', additive, True))


class Swept:
    """
    A discard served from a table of one throw per hand class, rather than ranked per hand.

    **The same policy, not an approximation of it.** Every rung in this field discards off tables
    that do not depend on the board, so a rung's choice is a function of `(seat, hand class)` and
    nothing else -- which is exactly what a class-indexed table holds. `bulk.sweep` fills it with
    the same objective and the same belief the per-hand `Discard` would use, and checking the two
    agree over a sample is a test rather than an argument.

    It exists because ranking fifteen splits per discard is 58% of what this field spends, and a
    matchup that needs a million pairs to order two rungs cannot afford to pay it.
    """

    __slots__ = ('size', 'thrown', 'reps', 'name', '_tables')

    def __init__(self, size: Size, thrown: dict, reps, name: str = ''):
        self.size = size
        self.thrown = dict(thrown)
        self.reps = reps
        self.name = name
        #: held rather than rebuilt per call: the scratch is working space, and `thrown_for` is
        #: 1.8x with it. One per `Swept`, so two seats in two threads cannot share a buffer
        self._tables = bulkmod.thrown_tables(size)

    def choose(self, seat: Seat, held) -> tuple:
        return bulkmod.thrown_for(self.size, held, self.thrown[seat], self.reps, self._tables)

    def rank(self, held, seat: Seat):
        raise NotImplementedError(f'{self.name or "a swept discard"} stores an argmax, not a '
                                  'ranking; build it as a `Believed` to price the alternatives')

    def __repr__(self) -> str:
        return f'<swept {self.name or "discard"} over {len(self.reps)} classes>'


def belief_for(opponent, seat: Seat):
    """The villain belief a seat's `Discard` is given: the *other* seat's throws (§5.8)."""
    return None if opponent is None else opponent(seat.other)


def sweep_throws(parts: Parts, name: str, worth, opponent, root=None,
                 workers: int | None = None, rebuild: bool = False) -> Swept:
    """
    One discard variant's throws over every hand class, built once and kept (§6.7).

    Keyed to the size, the objective and the *belief itself* rather than to the name of the model
    it came from -- so re-solving the EV model refuses these tables instead of serving throws
    computed against a belief that no longer exists.
    """
    where = (artifact.RESOURCES if root is None else pathlib.Path(root)) / SWEPT.format(name=name)
    seats = (Seat.PONE, Seat.DEALER)

    def made():
        out = {}
        for seat in seats:
            bulk = bulkmod.Bulk(parts.size, parts.crib, parts.pegging, parts.shows,
                                worth=worth, opponent=belief_for(opponent, seat))
            out[seat.name.lower()] = bulkmod.sweep(bulk, seat, parts.hands, workers=workers)
        return out

    keyed_to = artifact.digest_of(parts.size, worth.__name__,
                                  *(belief_for(opponent, seat) for seat in seats))
    got = artifact.cached(where, made, generator='ladder.field.sweep_throws', keyed_to=keyed_to,
                          requires=tuple(seat.name.lower() for seat in seats), rebuild=rebuild)
    return Swept(parts.size, {seat: got[seat.name.lower()] for seat in seats},
                 parts.hands, name=name)


#: where the keep survival rates live, one artifact for the model they were tallied from
KEEPS = 'ladder/keeps-{name}.npz'


def keeps_for(parts: Parts, name: str = 'd-ev', root=None) -> np.ndarray:
    """
    How often each rank survives a discard model into the keep, by seat. `(2, ranks)`.

    **What `p-read` reads, and the reason it is a rung** (§9.9). A ten and a king are identical to
    a deck prior and are not equally safe, because what the opponent holds is what survived their
    discard: the pone keeps a ten at 1.7x the rate it keeps a king, and a jack at 2.1x. Tallied
    over every hand class from the swept throws, weighted by `cardinalities` -- classes are not
    equally likely, and tallying without that builds a prior over *classes* where the game deals
    over holdings.

    Indexed by the seat whose keeps these are, so a policy asks for its **opponent's**.
    """
    where = (artifact.RESOURCES if root is None else pathlib.Path(root)) / KEEPS.format(name=name)
    size = parts.size
    seats = (Seat.PONE, Seat.DEALER)

    def made():
        worth, opponent = next((w, parts.throws if b else None)
                               for n, w, b in CHAIN if n == name)
        swept = sweep_throws(parts, name, worth, opponent, root=root)
        weights = bulkmod.cardinalities(size, parts.hands)
        ranks = parts.hands // size.suits
        out = np.zeros((len(seats), size.ranks), dtype=np.float64)
        for at, seat in enumerate(seats):
            tossed = np.asarray(swept.thrown[seat]) // size.suits
            for rank in range(size.ranks):
                has = (ranks == rank).sum(axis=1)
                dealt = float((weights * has).sum())
                kept = float((weights * (has - (tossed == rank).sum(axis=1))).sum())
                out[at, rank] = kept / dealt if dealt > 0 else 1.0
        return {'keeps': out}

    keyed_to = artifact.digest_of(size, name)
    got = artifact.cached(where, made, generator='ladder.field.keeps_for', keyed_to=keyed_to,
                          requires=('keeps',))
    return np.asarray(got['keeps'])


#: where a discard model's kept-rank table lives, one artifact per model
KEEPS = 'ladder/keepranks-{name}.npz'


def keep_ranks(parts: Parts, name: str = 'd-ev', root=None) -> np.ndarray:
    """
    What a discard model throws, as **ranks**, by hand class and seat. `(2, classes, 2)`.

    **Ranks and not cards, which is what makes it usable inside a kernel.** Two hands in one
    isomorphism class share a rank multiset -- checked over 60,000 hands across 58,088 classes
    with no collision -- so a class fixes which *ranks* go to the crib even though it does not fix
    which cards. A trainer holding six cards can therefore drop one of each thrown rank and keep
    the rest, with none of the suit relabelling `bulk.thrown_for` has to search for.

    This is what §10.1's uniform-keep placeholder wants: the holdings a pegging model must be good
    at are the ones a discard model actually keeps.
    """
    where = (artifact.RESOURCES if root is None else pathlib.Path(root)) / KEEPS.format(name=name)
    size = parts.size
    seats = (Seat.PONE, Seat.DEALER)

    def made():
        worth, opponent = next((w, parts.throws if b else None)
                               for n, w, b in CHAIN if n == name)
        swept = sweep_throws(parts, name, worth, opponent, root=root)
        out = np.zeros((len(seats), parts.hands.shape[0], size.thrown), dtype=np.int64)
        for at, seat in enumerate(seats):
            out[at] = np.sort(np.asarray(swept.thrown[seat]) // size.suits, axis=1)
        return {'keeps': out}

    keyed_to = artifact.digest_of(size, name, 'ranks')
    got = artifact.cached(where, made, generator='ladder.field.keep_ranks', keyed_to=keyed_to,
                          requires=('keeps',))
    return np.ascontiguousarray(got['keeps'])


def discards(parts: Parts, served: bool = False, root=None,
             workers: int | None = None) -> dict:
    """
    §9.8's six discard models, weakest first, as rungs.

    A rung whose artifacts are missing is left out rather than silently replaced by a weaker one:
    a field is a set of named policies (§9.1), and a name that meant one thing on a machine with
    the EV model and another on a machine without it would make two runs incomparable.

    `served` swaps each rung's per-hand ranking for `Swept`'s precomputed table. The policy is
    the same either way; what changes is that a long run pays for the sweep once instead of
    fifteen ranked splits per discard.
    """
    size = parts.size
    out = {'d-uniform': rungmod.Uniform(size, name='d-uniform')}
    if parts.pegging is None:
        return out

    def made(worth, opponent=None):
        return Believed({seat: Discard(size, parts.crib, parts.pegging, parts.shows,
                                       worth=worth, opponent=belief_for(opponent, seat))
                         for seat in (Seat.PONE, Seat.DEALER)})

    for name, worth, belief in CHAIN:
        opponent = parts.throws if belief else None
        if belief and parts.ev is None:
            continue
        got = (sweep_throws(parts, name, worth, opponent, root=root, workers=workers)
               if served else made(worth, opponent))
        out[name] = rungmod.Discarding(size, got, name=name)
    return out


def plays(parts: Parts, chain: bool = False, root=None) -> dict:
    """
    §9.9's pegging chain: nothing, the highest card, four priced links, and the solved head.

    `p-high` is what §9.8 called `p-heuristic`, renamed for what it does -- it lays the
    highest-*ranked* legal card and passes up fifteens to do it, which is not a cribbage heuristic
    and should not have carried the name. A rating under the old name is not comparable to one
    under the new, which is the point of changing it (§9.1).

    Without `chain` this is §9.8's three, so the grid that has already been measured can be
    re-measured. With it, the four priced rungs come in between.
    """
    out = {'p-uniform': rungmod.Uniform(parts.size, name='p-uniform'),
           'p-high': rungmod.Heuristic(parts.size, parts.shows, name='p-high')}
    if chain and parts.pegging is not None:
        keeps = keeps_for(parts, root=root) if parts.ev is not None else None
        for name, uses, reads in peggingmod.CHAIN:
            if reads and keeps is None:
                continue
            out[name] = rungmod.Pegging(parts.size, uses, keeps if reads else None, name=name)
    if parts.ev is not None:
        out['p-head'] = parts.ev
    return out


def crossed(size: Size = STANDARD, root=None, parts: Parts = None, served: bool = False,
            workers: int | None = None, chain: bool = False) -> list:
    """
    The whole field: every discard against every play, weakest first.

    Weakest first so a rating says how far above uniform a rung sits rather than how it compares
    to whatever was best last week (§9.7), and because the order is the chain -- reading down the
    column is reading the skills in the order they are worth learning.
    """
    parts = Parts(size, root) if parts is None else parts
    got = discards(parts, served=served, root=root, workers=workers)
    laid = plays(parts, chain=chain, root=root)
    return [rungmod.Crossed(size, got[d], laid[p], name=f'{d}+{p}')
            for d in got for p in laid]
