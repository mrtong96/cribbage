"""
The fixed point the alternation reaches, as one file (DESIGN.md §4.3k, §6.7).

**A model is both halves or it is nothing.** A discard is priced off a solved play and a play is
solved from the prior a discard produces, so the two define each other and converge together
(§4.3k). A bot holding one seat's discard from one run and a head from another would be a policy
no measurement describes, which is why these are one artifact rather than two files that happen
to sit in a directory.

**Counts and not tables.** `discard.Counts` is the sweep and `discard.PolicyTables` is it
normalised, so storing the tables would store a reading rather than the thing read: counts can be
mixed into a further round and conditionals cannot (`Counts.blend` says why). That is the
difference between a run that can be continued after a kill and one that has to start again, and
it is the same reason `Round` carries them.

**What is stored is what a run produced; what it must be read under is in the key.** The window,
the layout and §4.4a's supports all follow from `(size, plies)`, so they are rebuilt rather than
carried, and `window.digest` refuses a file whose positions index a different enumeration --
§6.7's failure, where a table keyed by position answers every lookup with another position's
answer. The objective and the board go the same way: a file solved under one `W` cannot be loaded
under another, so neither is stored. The cost of that is a file that cannot name its own
objective, and `name` is what answers for it, because naming a policy is the rung's job (§9.7).

**The one derived thing that is stored is `axes`.** The root class axis is `Layout`'s to compute,
and computing it at `STANDARD` means building 752,070 nodes for two arrays of 1,820 numbers -- so
a reader that wants only the discard would pay 2.17 GiB to learn what row 0 of `pairs` means.
Everything else here is derived at the point of use because deriving is free; this one is carried
because it is not, and the digest is what makes carrying it safe.
"""
import pathlib

import numpy as np
from scipy import sparse

from version_6.src.jit import indexing
from version_6.src.jit.cards import rank_of
from version_6.src.model import discard, solver, window
from version_6.src.rules.seats import DEALER, PONE, seat_at, slot_of
from version_6.src.rules.size import Size
from version_6.src.store import artifact

#: the layout of this file. A reader that understands one packing refuses another rather than
#: reading its arrays into the wrong fields, which is what the generator string carries
PACKING = 1
_GENERATOR = f'model.fitted/{PACKING}'

#: every array a complete file holds, so a truncated one is refused at load rather than at use
_SEAT_PARTS = ('axis', 'cond', 'tossed', 'reps', 'pair', 'kept',
               'six_data', 'six_indices', 'six_indptr', 'six_shape')
_SHARED_PARTS = ('name', 'sigma', 'pairs', 'rounds', 'steps', 'swept')

#: the spread, which only a board model carries. Three arrays because that is what
#: `solver._as_spread` already is -- a CSR over pairs of deals, with the board packed into a
#: `uint16` and the mass narrowed to `float32`. A model solved under an objective cannot be
#: served without it (§4.3j), and one solved without an objective has no use for it, so it is
#: required exactly when the caller says it is reading a board model
_SPREAD_PARTS = ('spread_at', 'spread_board', 'spread_mass')


def _keyed_to(size: Size, plies: int = window.PLIES, board=(0, 0), table=None) -> str:
    """
    What a file of this shape must be read under: the enumeration it indexes and the objective.

    Private, and reached through `Fitted.keyed_to` or by loading: `model/boundary.py` already
    answers the same question for the walking boundary and the two keys share nothing but the
    idea, so a second public `keyed_to` in this package would be one name over two meanings
    (§4.5 rule 7). A caller either has a model to save or the structure to read one as.

    The enumeration because every position in `sigma` is an offset into one particular walk of the
    window; the objective and the board because `pairs` is a value under them (§4.3c keys the
    whole object to "the enumeration and the objective"), and a curved `W` read at the wrong board
    prices a crossing that did not happen.
    """
    return artifact.digest_of(size, plies, window.digest(size, plies), tuple(board), table)


class Fitted:
    """A converged pair: each seat's discard counts, and the play they were priced against."""

    __slots__ = ('name', 'size', 'plies', 'board', 'table', 'counts', 'sigma', 'pairs', 'axes',
                 'rounds', 'steps', 'swept', 'spread', '_tables')

    def __init__(self, name: str, size: Size, counts: dict, sigma, pairs, axes,
                 plies: int = window.PLIES, board=(0, 0), table=None,
                 rounds: int = 0, steps: int = 0, swept: int = 0, spread=None):
        #: what this policy is called, and the one thing here that is neither measured nor
        #: derived. A rating table accumulated over weeks cannot tell two runs apart by their
        #: numbers, so the name travels with the file rather than with whoever loaded it (§9.7)
        self.name = name
        self.size = size
        self.plies = plies
        self.board = tuple(board)
        self.table = table
        #: `{seat slot: Counts}`, raw, so a round can still be blended into them
        self.counts = dict(counts)
        #: the head's **average** strategy over the window's actions. Not the last iterate, which
        #: oscillates with no trend while the average settles (§4.3k)
        self.sigma = sigma
        #: `V[pone class][dealer class]` at the root, which is what the discard prices its
        #: fifteen splits against
        self.pairs = pairs
        #: which `PEGGING` class each row and column of `pairs` is, per seat slot
        self.axes = tuple(axes)
        #: `solver.Compiled.pair_spread` -- where the play left the board, per pair of deals.
        #: **What `pairs` cannot say under an objective that bends** (§4.3j): a curved `W` reads
        #: the whole hand once, so the play has to arrive as a distribution over boards and not
        #: as a value. The EV model does not need it and does not carry it
        self.spread = spread
        if table is not None and spread is None:
            raise ValueError(f'{name!r} is read under an objective and carries no spread: '
                             'a board model prices its splits with `discard.value_under`, '
                             'which reads one (§4.3j)')
        #: how the run was made. Provenance, which nothing here reads: two files of different
        #: fidelity are both valid readings of one structure, so the digest cannot separate them
        #: and only this can say which is which afterwards
        self.rounds, self.steps, self.swept = int(rounds), int(steps), int(swept)
        self._tables = None

    @property
    def tables(self) -> dict:
        """The counts normalised, per seat slot. Built once, because it rebuilds a starter table."""
        if self._tables is None:
            self._tables = {slot: self.counts[slot].tables() for slot in (PONE, DEALER)}
        return self._tables

    def keyed_to(self) -> str:
        """The digest this file is written against."""
        return _keyed_to(self.size, self.plies, self.board, self.table)

    def __repr__(self) -> str:
        return (f'<Fitted {self.name!r} over {self.rounds} round(s) of {self.steps} steps, '
                f'{len(self.sigma):,} actions>')


class Mounted:
    """
    A `Fitted` bound to the layout its positions index, which is what can read the strategy.

    `sigma` is one flat array of offsets and means nothing on its own: which node a row belongs
    to, which class the row is, and which rank each column is are all the `Layout`'s to say. So
    mounting is a step rather than a detail, and it is the step that costs -- at `STANDARD` the
    layout is 752,070 nodes and 2.17 GiB, so a caller fielding two bots over one enumeration hands
    the same one to both rather than paying twice.

    **It answers with weights and never with a card.** What to do with a mixture is the serving
    rule's business (§4.6), and a reader that picked would be the second path to a move.
    """

    __slots__ = ('got', 'layout', 'nodes', 'root')

    def __init__(self, got: Fitted, layout=None):
        self.got = got
        self.layout = solver.Layout(got.size, got.plies) if layout is None else layout
        if self.layout.act_total != len(got.sigma):
            raise ValueError(f'{got.name!r} holds {len(got.sigma):,} actions and this layout has '
                             f'{self.layout.act_total:,}: they are not the same enumeration')
        self.nodes, self.root = self.layout.nodes, self.layout.root

    def weights(self, state) -> dict:
        """
        How the head mixes over the cards this seat may lay here, or `{}` where it has no say.

        Empty is a real answer and the common one: the window ends at ply five, so three of a
        hand's eight lays are past it and belong to the tail (§4.1a). It is also what a holding
        the support never admitted gets, rather than a row of some neighbouring class.

        **Ranks out, cards back.** The play reads no suit, so the head mixes over ranks and a seat
        holding two of one rank has two ways to play it that the solve cannot tell apart.
        """
        mixed = self.by_rank(state.public, slot_of(state.seat), state.total, state.held)
        mine = {int(rank_of(card, self.got.size.suits)): card for card in state.legal()}
        return {mine[rank]: weight for rank, weight in mixed.items() if rank in mine}

    def by_rank(self, public, slot: int, total: int, held) -> dict:
        """
        The head's mixture as `{rank: weight}`, for a seat holding `held` after `public`.

        **What `weights` reads, without a seat's state around it.** The head is keyed by the public
        record and the mover's held ranks and by nothing else, so the same lookup answers for a
        holding the asker only supposes -- which is how a seat weighs what the *opponent* might
        hold by how likely the head was to lay what it laid from it (`bot/solved.py`'s tail).
        `held` is any cards of the right ranks. `{}` where the head has no say, as for `weights`.
        """
        at = window.locate(self.nodes, self.root, public, slot, total)
        if at == window.BEYOND or self.nodes[at].leaf or not self.nodes[at].acts:
            return {}
        node = self.nodes[at]
        row = int(self.layout.place[at][node.turn][
            indexing.index_of(self.got.size, indexing.PEGGING, held)])
        if row < 0:
            return {}
        wide = int(self.layout.width[at, node.turn])
        block = self.got.sigma[self.layout.block(at)].reshape(wide, int(self.layout.act_n[at]))
        return {int(rank): float(weight) for rank, weight in zip(node.acts, block[row])
                if weight > 0.0}

    def __repr__(self) -> str:
        return f'<Mounted {self.got.name!r} on {len(self.nodes):,} nodes>'


def of_round(name: str, size: Size, got, solve, plies: int = window.PLIES, board=(0, 0),
             table=None, rounds: int = 0, steps: int = 0, swept: int = 0) -> Fitted:
    """
    What a finished round leaves, from the round and the solve its policies were priced against.

    **The average strategy is taken here rather than accepted from a caller**, because `sigma`
    holds whichever strategy was last written into it and the two readings are not close: §4.3k
    measures the last iterate wandering over a spread of 0.044 that does not shrink with more
    steps, against 0.011 that does. `pair_values` writes the average and then reads it, so asking
    for the values is what makes the strategy beside them the right one -- and it is idempotent,
    since the average is recomputed from sums that neither pass moves.

    `plies`, `board` and `table` are what the loop ran at and cannot be read off the solve: a
    `Compiled` keeps flat arrays rather than the layout and the leaves it was built from, and
    `Flat.release` drops even that to reclaim 2.0 GiB. So they are stated by whoever ran it, and
    what protects a file against being stated wrongly is the digest refusing it on the way back.
    """
    #: the values first and the strategy after, in two statements rather than two arguments:
    #: `pair_values` is what puts the average in `sigma`, and evaluating a copy of `sigma`
    #: beside it would take whatever was there before -- the iterate, for the one caller that
    #: matters
    pairs = solve.pair_values(dtype=np.float64)
    #: **after `pair_values` and from the same solve**, for the reason above: a spread walks the
    #: strategy `sigma` holds, and the average is what is wanted. It reads the tabulate's own
    #: `needs`, which `alternate` set when it restated onto this board -- so what arrives here is
    #: the spread of the board the round actually ran at and not of the board it was labelled
    spread = None if table is None else solve.pair_spread()
    return Fitted(name, size, got.held, np.array(solve.sigma, copy=True), pairs,
                  solve.pair_axes(), plies=plies, board=board, table=table,
                  rounds=rounds, steps=steps, swept=swept, spread=spread)


def _reps_as(reps, size: Size) -> np.ndarray:
    """Class representatives as one array, `-1` where the sweep reached no hand of that class."""
    out = np.full((len(reps), size.kept), -1, dtype=np.int64)
    for at, keep in enumerate(reps):
        if keep is not None:
            out[at] = keep
    return out


def _reps_of(packed) -> list:
    """And back. A class the sweep never reached is `None` and not an empty keep."""
    return [None if row[0] < 0 else tuple(int(one) for one in row) for row in packed]


def _named(slot: int, part: str) -> str:
    """One seat's array, named by the seat and not by the slot, so a file reads as what it is."""
    return f'{seat_at(slot).name.lower()}_{part}'


def _packed(got: Fitted) -> dict:
    """Everything a `Fitted` is, as flat arrays."""
    out = {'name': np.array(got.name, dtype='<U64'), 'sigma': got.sigma, 'pairs': got.pairs,
           'rounds': np.array(got.rounds), 'steps': np.array(got.steps),
           'swept': np.array(got.swept)}
    for slot in (PONE, DEALER):
        counts = got.counts[slot]
        #: the belief's contraction is a sparse matrix-vector product (§4.3h), and a CSR is three
        #: arrays and a shape -- so it stores as what it already is rather than as a dense 270 MB
        six = counts.from_six.tocsr()
        out.update({
            _named(slot, 'axis'): np.asarray(got.axes[slot], dtype=np.int64),
            _named(slot, 'cond'): counts.cond,
            _named(slot, 'tossed'): counts.tossed,
            _named(slot, 'reps'): _reps_as(counts.reps, got.size),
            _named(slot, 'pair'): counts.pair,
            _named(slot, 'kept'): counts.kept,
            _named(slot, 'six_data'): six.data,
            _named(slot, 'six_indices'): six.indices,
            _named(slot, 'six_indptr'): six.indptr,
            _named(slot, 'six_shape'): np.array(six.shape, dtype=np.int64),
        })
    if got.spread is not None:
        at, board, mass = got.spread
        out.update({'spread_at': np.asarray(at), 'spread_board': np.asarray(board),
                    'spread_mass': np.asarray(mass)})
    return out


def _requires(spread: bool = False) -> tuple:
    """
    Every array a complete file holds, and the spread where a board model is what is being read.

    **Asked for by the reader rather than discovered in the file**, like `board` and `table` and
    for the same reason: a board model loaded as though it had no spread would price its splits
    with `value_of` and play a different policy, where this refuses the file instead.
    """
    out = _SHARED_PARTS + tuple(_named(slot, part)
                                for slot in (PONE, DEALER) for part in _SEAT_PARTS)
    return out + _SPREAD_PARTS if spread else out


def save(got: Fitted, path) -> pathlib.Path:
    """Write one model, atomically, keyed to what it has to be read under."""
    return artifact.save(path, _packed(got), generator=_GENERATOR, keyed_to=got.keyed_to(),
                         provides=_requires(got.spread is not None))


def load(path, size: Size, plies: int = window.PLIES, board=(0, 0), table=None) -> Fitted:
    """
    One model back, refusing a file written against another enumeration or another objective.

    The caller says what it means to read the file as, and the digest says whether the file agrees
    -- so `board` and `table` are arguments rather than fields, and a board model loaded as the EV
    model is a `StaleArtifact` instead of a policy quietly pricing the wrong crossings.
    """
    got = artifact.load(path, generator=_GENERATOR, requires=_requires(table is not None),
                        keyed_to=_keyed_to(size, plies, board, table))
    arrays, counts, axes = got.arrays, {}, []
    for slot in (PONE, DEALER):
        axes.append(arrays[_named(slot, 'axis')])
        counts[slot] = discard.Counts(
            size, arrays[_named(slot, 'cond')], arrays[_named(slot, 'tossed')],
            _reps_of(arrays[_named(slot, 'reps')]), arrays[_named(slot, 'pair')],
            arrays[_named(slot, 'kept')],
            sparse.csr_matrix((arrays[_named(slot, 'six_data')],
                               arrays[_named(slot, 'six_indices')],
                               arrays[_named(slot, 'six_indptr')]),
                              shape=tuple(arrays[_named(slot, 'six_shape')])))
    spread = None if table is None else (arrays['spread_at'], arrays['spread_board'],
                                        arrays['spread_mass'])
    return Fitted(str(arrays['name']), size, counts, arrays['sigma'], arrays['pairs'],
                  tuple(axes), plies=plies, board=board, table=table,
                  rounds=int(arrays['rounds']), steps=int(arrays['steps']),
                  swept=int(arrays['swept']), spread=spread)


#: the sidecar a round's `epsilon` is written to. **The generator keeps the name it was first
#: written under**, `tools/board.py`'s, so the sidecars M15's walk has already written still load
_EPSILON = 'tools.board.epsilon/1'
_EPSILON_READ = ('pone', 'dealer', 'value', 'steps')


def epsilon_path(model_path) -> pathlib.Path:
    """Where a round's `epsilon` sits: beside its model, under the model's name."""
    model_path = pathlib.Path(model_path)
    return model_path.with_name(f'{model_path.stem}-epsilon.npz')


def record_epsilon(model: Fitted, model_path, solve) -> tuple:
    """
    Read `(pone, dealer, value)` off a round's solve and write it beside the model it produced.

    **Only after the model is saved**: `exploitability` overwrites the solve's `reach`, `sigma`
    and `value` (§4.1b), and `of_round` reads `sigma`. The solve is discarded once the round
    reports, so nothing downstream sees the perturbation either.
    """
    pone, dealer, value = solve.exploitability()
    artifact.save(epsilon_path(model_path),
                  {'pone': np.float64(pone), 'dealer': np.float64(dealer),
                   'value': np.float64(value), 'steps': np.int64(model.steps)},
                  generator=_EPSILON, keyed_to=model.keyed_to(), provides=_EPSILON_READ)
    return pone, dealer, value


def read_epsilon(model_path, size: Size, board, table, plies: int = window.PLIES) -> tuple:
    """
    A round's `(pone, dealer, value, steps)`, or `None` where it was never recorded.

    Keyed to the model's own digest, so it reads back only against the board and objective it was
    measured at -- an `epsilon` is a fact about one solve and not about a board in general.
    """
    path = epsilon_path(model_path)
    if not path.exists():
        return None
    got = artifact.load(path, generator=_EPSILON, requires=_EPSILON_READ,
                        keyed_to=_keyed_to(size, plies, board, table)).arrays
    return (float(got['pone']), float(got['dealer']), float(got['value']), int(got['steps']))


#: the objective a set of board models was solved against, written once beside them
_OBJECTIVE = 'model.fitted.objective/1'


def save_objective(table, path, size: Size, source: str) -> pathlib.Path:
    """
    Write the absolute `W` a walk's board models were solved against, so they can be read back.

    **A board model's file does not carry its objective**: `load` is told it and the digest checks
    it, which is what refuses a model read under the wrong `W`. A reader that is not the walk --
    a trainer, a GUI -- therefore needs the table from somewhere, and rebuilding it means reaching
    `ladder/lattice.py` from a layer that may not. `source` names the surface it was built from.
    """
    return artifact.save(path, {'table': np.asarray(table, dtype=np.float64),
                                'source': np.array(str(source))},
                         generator=_OBJECTIVE, keyed_to=artifact.digest_of(size),
                         provides=('table', 'source'))


def load_objective(path, size: Size) -> np.ndarray:
    """The absolute `W` written by `save_objective`. Each board model's own load then checks it."""
    return artifact.load(path, generator=_OBJECTIVE, keyed_to=artifact.digest_of(size),
                         requires=('table',)).arrays['table']
