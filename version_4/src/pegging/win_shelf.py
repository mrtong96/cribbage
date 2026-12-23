"""
The solved band on disk, and the rung that plays it (DESIGN.md §18.6 W9).

A sweep produces a policy per board — an opening strategy over 17 million cells and a crib basis for
the discard — and `win_sweep` keeps only the value. This is what keeps the rest, because a `W`
surface is not something the ladder can play.

**Quantised, not delta-encoded, and that is measured rather than assumed.** §14.1 proposed storing
neighbouring scores as differences, on the grounds that a discard barely changes between adjacent
boards. The premise holds — only 5.75% of strategy cells differ between neighbours, and 8.61% from
the score-free head — and it is **the wrong lever anyway**:

| one board's opening strategy | |
| --- | --- |
| `float32`, compressed | 4.85 MB |
| `float16` delta against the score-free head | 3.49 MB |
| `int8` delta against the score-free head | 2.01 MB |
| **`uint8`, no reference at all** | **1.73 MB** |

The compressor already exploits the repetition a delta was meant to capture, and differencing
destroys it. So a board is stored on its own: no chains, no reference, random access, and 5.1 GB for
the 2,977 boards of `rem <= 12`. A probability held to 1/255 is wrong by at most 0.002, which is
four orders below the oracle band that judges the model.

§14.1's other idea — four bits a decision, because most nodes are pure — does not survive contact:
**only 15% of rows put more than 0.999 on one action.** An averaged CFR strategy is a mixture by
construction, so there is no pure-strategy majority to exploit.
"""
from __future__ import annotations

import os
from collections import OrderedDict

import numpy as np

from version_4.src.pegging import head
from version_4.src.rules.seats import Seat

#: probabilities are stored as `round(p * SCALE)`, so a cell is wrong by at most `0.5 / SCALE`
SCALE = 255

#: how many boards a `Shelf` keeps unpacked. A hand asks its board for one discard and up to four
#: lays, so the last few boards are asked for repeatedly and the rest not at all.
CACHED = 8


def name(score: tuple[int, int]) -> str:
    """One board, one file: `pone` then `dealer`, which is the order a game is scored in."""
    return f'board_{score[0]:03d}_{score[1]:03d}.npz'


def stamp(nodes) -> str:
    """The tree digest a board is stored under. A `str`, so a worker can carry it without the tree."""
    from version_4.src.pegging import head_serving

    return head_serving.signature(nodes)


def save(directory: str, score: tuple[int, int], average: dict, curve: np.ndarray,
         signature: str, value: float = float('nan'), keep_dist: np.ndarray = None,
         rounds: int = 0, settled: str = '') -> str:
    """
    Write one solved board: its opening strategy quantised, its crib basis, and its value.

    The crib basis is what the *discard* needs — a keep's value against any throw is that throw's
    crib distribution dotted against it (§18.6 W6) — and at a few hundred kilobytes it is rounding
    error beside the strategy.

    Takes the tree digest rather than the tree. A sweep worker holds a solved `Board` and no node
    list — `solve_board` builds one internally and it is far too big to hand back — so the digest
    travels with the board instead, computed once by `stamp` where the tree does exist.

    **`value` is not optional in practice, whatever the default says.** A board's `W` is what every
    board below it reads as a constant, and a shelf holding policies but no values cannot be resumed
    from: the sweep would skip the board and its successors would silently read the stale artifact.
    `keep_dist` is here for the same reason — it is what a warm restart and an exact re-evaluation
    both need, and it cannot be recovered from the strategy afterwards.
    """
    order = sorted(average)
    blocks = [np.asarray(average[index], dtype=np.float64) for index in order]
    packed = np.rint(np.concatenate([block.ravel() for block in blocks]) * SCALE)
    if packed.min() < 0 or packed.max() > np.iinfo(np.uint8).max:
        raise ValueError('a strategy cell is outside [0, 1]; this is not a distribution')

    path = os.path.join(directory, name(score))
    os.makedirs(directory, exist_ok=True)
    np.savez_compressed(
        path,
        index=np.array(order, dtype=np.int32),
        rows=np.array([block.shape[0] for block in blocks], dtype=np.int32),
        cols=np.array([block.shape[1] for block in blocks], dtype=np.int32),
        packed=packed.astype(np.uint8),
        curve=np.asarray(curve, dtype=np.float32),
        signature=np.array(signature),
        score=np.array(score, dtype=np.int16),
        value=np.array(value, dtype=np.float64),
        rounds=np.array(rounds, dtype=np.int32),
        settled=np.array(settled),
        keep_dist=(np.zeros(0, dtype=np.float32) if keep_dist is None
                   else np.asarray(keep_dist, dtype=np.float32)))
    return path


def read(directory: str, score: tuple[int, int], signature: str) -> tuple[dict, np.ndarray]:
    """
    `(strategy, crib basis)` for one board, refusing a tree it was not solved on.

    The same guard `head_serving.read` carries and for the same reason: a strategy keyed on node
    index does not fail against a renumbered tree, it answers every lookup with another position's
    move.
    """
    with np.load(os.path.join(directory, name(score))) as data:
        index, rows, cols = data['index'], data['rows'], data['cols']
        packed, curve, stored = data['packed'], data['curve'], str(data['signature'])
    if stored != signature:
        raise ValueError(
            f'the board at {score} was solved on a different tree ({stored}), so its node indices '
            f'name other positions; re-solve rather than serving it')

    out, at = {}, 0
    values = packed.astype(np.float32) / SCALE
    for node, height, width in zip(index.tolist(), rows.tolist(), cols.tolist()):
        out[node] = values[at:at + height * width].reshape(height, width)
        at += height * width
    return out, curve


def summary(directory: str, score: tuple[int, int]) -> dict:
    """
    A board's value and provenance, without unpacking its 17 million strategy cells.

    `Progress` is rebuilt from these, so it has to be cheap enough to run over the whole band --
    `np.load` on a zip reads the header only until a member is touched, so this opens 5.1 GB of
    shelf without decompressing any of it.
    """
    with np.load(os.path.join(directory, name(score))) as data:
        keeps = data['keep_dist'] if 'keep_dist' in data else np.zeros(0)
        return {'score': tuple(int(part) for part in data['score']),
                'value': float(data['value']) if 'value' in data else float('nan'),
                'rounds': int(data['rounds']) if 'rounds' in data else 0,
                'settled': str(data['settled']) if 'settled' in data else '',
                'signature': str(data['signature']),
                'keep_dist': keeps if keeps.size else None}


def progress(directory: str, win: np.ndarray):
    """
    Rebuild a sweep `Progress` from a shelf, so a later run skips what is already solved.

    **This is the only safe way to skip a board.** Skipping on the strength of a file existing is
    what loses a sweep: the board is passed over, and every board below it goes on reading its
    successor's value out of the stale artifact -- a wrong number that nothing downstream checks.
    So a shelved board is only skippable if it carries the `W` it settled, and a board written
    without one raises here rather than being quietly dropped from the plan.
    """
    from version_4.src.pegging.win_sweep import Progress

    got = Progress(win=np.array(win, dtype=np.float64))
    for entry in sorted(os.listdir(directory)):
        if not (entry.startswith('board_') and entry.endswith('.npz')):
            continue
        score = tuple(int(part) for part in entry[6:-4].split('_'))
        row = summary(directory, score)
        if not np.isfinite(row['value']):
            raise ValueError(
                f'the board at {score} was stored without its value, so the boards below it would '
                f'read the stale artifact instead; re-solve it rather than resuming from it')
        got.record(score, row['value'], row['rounds'])
    return got


class Shelf:
    """
    Every board the sweep has solved, unpacked on demand.

    A board is 1.73 MB packed and 68 MB unpacked, so the whole band cannot be resident and does not
    need to be: a hand is played at **one** board, and asks it for a discard and a few lays. Only
    the last `CACHED` are kept.
    """

    def __init__(self, directory: str, nodes, cached: int = CACHED):
        self.directory = directory
        self.nodes = nodes
        # once, not once a board: the digest walks every node in the tree, and a ladder run reads
        # boards in and out of the cache continuously
        self.signature = stamp(nodes)
        self.cached = cached
        self.held: OrderedDict = OrderedDict()
        self.have = {tuple(int(part) for part in entry[6:-4].split('_'))
                     for entry in sorted(os.listdir(directory))
                     if entry.startswith('board_') and entry.endswith('.npz')}
        self.asked = 0
        self.missed = 0

    def __contains__(self, score) -> bool:
        return tuple(score) in self.have

    def __len__(self) -> int:
        return len(self.have)

    def at(self, score: tuple[int, int]):
        """`(Solved, crib basis)` for a board, or `None` if the sweep never reached it."""
        from version_4.src.pegging import head_serving

        score = tuple(score)
        self.asked += 1
        if score in self.held:
            self.held.move_to_end(score)
            return self.held[score]
        if score not in self.have:
            self.missed += 1
            return None

        strategy, curve = read(self.directory, score, self.signature)
        got = (head_serving.Solved(self.nodes, strategy), curve)
        self.held[score] = got
        while len(self.held) > self.cached:
            self.held.popitem(last=False)
        return got

    @property
    def coverage(self) -> float:
        """Share of the decisions that landed on a board the sweep had solved."""
        return 1.0 - self.missed / max(self.asked, 1)

    def __repr__(self) -> str:
        held = len(self.held)
        return (f'<shelf: {len(self.have):,} boards at {self.directory}, {held} unpacked, '
                f'coverage {self.coverage:.1%}>')


def candidates(curve: np.ndarray, crib: np.ndarray) -> np.ndarray:
    """
    `(keeps, throw classes, 2)` — `W` to the pone for a keep against a throw, off a stored basis.

    `win_outer.candidate_values` in serving form. The basis is per board and the crib is score-free,
    so this is the one recombination a rung has to do, once per board rather than per decision.
    """
    from version_4.src.pegging import win_outer

    return win_outer.candidate_values(curve, crib)


class BandPegging:
    """
    Plies 1-4 from **the board's own** solved opening, everything else from the rung below it.

    `head_serving.OpeningPegging` does all the hard work already -- reconstructing `laid` in play
    order, inferring `said_go` and `fresh`, refusing to key on a record it knows is short, and never
    reading the opponent's cards. This changes one thing: which solved head answers. Inside the band
    it is the one solved *at this score*; outside it, the score-free head, so the rung differs from
    `solved-opening` only where the sweep has actually been.
    """

    def __init__(self, shelf: 'Shelf', default, served, crib: np.ndarray):
        from version_4.src.pegging import head_serving

        self.shelf = shelf
        self.crib = crib
        self.inner = head_serving.OpeningPegging(default, served)
        self.default = default
        self.priced: dict = {}
        self.on_band = 0
        self.off_band = 0
        #: peg off the score-free head everywhere, ignoring the shelf. What `parts='discard'`
        #: sets, so that the crossed run differs from the champion in the discard alone.
        self.frozen = False

    def board_of(self, seat, memory) -> tuple | None:
        """`(pone score, dealer score)`, or `None` if this bot was never told the board."""
        got = (memory or {}).get('board')
        if got is None:
            return None
        mine, theirs = got
        return (mine, theirs) if seat is Seat.PONE else (theirs, mine)

    def values(self, seat, state, legal, memory) -> np.ndarray:
        board = self.board_of(seat, memory)
        found = None if self.frozen or board is None else self.shelf.at(board)
        if found is None:
            self.off_band += 1
            self.inner.solved = self.default
        else:
            self.on_band += 1
            self.inner.solved = found[0]
        return self.inner.values(seat, state, legal, memory)

    def candidates_at(self, board) -> np.ndarray | None:
        """The board's `(keeps, throw classes, 2)` table, recombined once and remembered."""
        if board in self.priced:
            return self.priced[board]
        found = self.shelf.at(board)
        got = None if found is None else candidates(found[1], self.crib)
        self.priced[board] = got
        return got

    @property
    def coverage(self) -> float:
        asked = self.on_band + self.off_band
        return self.on_band / max(asked, 1)


def throws(band: BandPegging, fallback):
    """
    `Policy.rate_throws` off the band, falling through to `fallback` where the sweep never reached.

    A candidate is a `(keep class, throw class)` pair and the board's basis prices exactly that, so
    serving is a lookup rather than a solve. `canonical_view` is what maps the physical six onto the
    node whose classes the tables are indexed by -- the same round trip `discard/serving.py` makes,
    reused rather than restated.
    """
    from version_4.src.discard.nodes import THROWS, nodes as discard_nodes
    from version_4.src.discard.serving import canonical_view
    from version_4.src.lattice.state import SEAT_SLOTS

    rows = discard_nodes()

    def rate(seat, six, options, memory=None):
        board = band.board_of(seat, memory)
        priced = band.candidates_at(board) if board is not None else None
        if priced is None:
            return fallback(seat, six, options, memory)

        node, ordered = canonical_view(six)
        slot = SEAT_SLOTS.index(seat)
        # the stored table is `W` **to the pone** at every slot, so the dealer's own win
        # probability is its complement. `1 - W` rather than `-W`: both rank the same and both
        # softmax the same, but only one of them is a probability when it is read back.
        flip = seat is not Seat.PONE
        worth = {}
        for index, (first, second) in enumerate(THROWS):
            keep = int(rows.keep_index[node, index])
            klass = int(rows.throw_class[node, index])
            got = float(priced[keep, klass, slot])
            worth[frozenset((ordered[first], ordered[second]))] = 1.0 - got if flip else got
        return np.array([worth[frozenset(option)] for option in options], dtype=float)

    return rate


def serving_kit(models: str = 'version_4/resources/models/'):
    """
    `(nodes, trained table, crib distribution)` -- the score-free part a *rung* needs, and no more.

    Deliberately not `win_outer.tables()`. That loads the two tail tables, 2.4 GB of them, because
    solving walks the leaves; serving never does -- a board's leaves were folded into the strategy
    and the crib basis before it was stored. Reusing the solver's loader would make a ladder run
    cost what a solve does for nothing.
    """
    from version_4.src.pegging import serving
    from version_4.src.score_histogram import by_keep

    nodes, _root = head.build(head.joint(head.served_keeps()))
    _mine, _theirs, crib = by_keep.load(models + 'by_keep.npz').distribution()
    return nodes, serving.load(models + 'peg_table.npz'), crib


#: which half of a stored board a rung actually plays. `both` is the model; the other two are the
#: crossed experiment that says which half the gain came from, in the shape §11.3 asks for -- one
#: difference at a time against a fixed opponent.
PARTS = ('both', 'opening', 'discard')


def policy(directory: str, nodes, table, crib: np.ndarray, temperature: float = 0.0,
           label: str = 'solved-band', parts: str = 'both'):
    """
    The solved band as a ladder rung, `(policy, band)`.

    **Outside the band it is `solved-opening+late-win-rate-12` exactly** -- the same frozen head and
    the same discard -- so a ladder result is a measurement of the band and of nothing else. That is
    what makes the comparison controlled rather than merely favourable.

    Args:
        parts: `both` for the model. `opening` takes the board's solved head over the champion's
            discard, `discard` the reverse. The two of them decompose whatever `both` measures, and
            without that a result says the band is worth something without saying what in it is.
    """
    from version_4.src.ladder.bots import SWITCH, late_win_rate_discards
    from version_4.src.pegging import head_serving
    from version_4.src.pegging.serving import TrainedPegging
    from version_4.src.policy.policy import Policy, Unit
    from version_4.src.policy.serving import Greedy, Softmax

    if parts not in PARTS:
        raise ValueError(f'parts must be one of {PARTS}, not {parts!r}')

    default = head_serving.Solved(
        nodes, head_serving.read('version_4/resources/models/head_opening.npz', nodes))
    served = TrainedPegging(table, max(temperature, 1e-9))
    band = BandPegging(Shelf(directory, nodes), default, served, crib)
    outside = late_win_rate_discards(SWITCH)

    # `opening` and `discard` each keep exactly one of these off the band and take the champion's
    # for the other. `band.frozen` makes the pegging fall back everywhere, which is what turns
    # `BandPegging` back into the plain `solved-opening` head it is measured against.
    band.frozen = parts == 'discard'
    lays = band.values
    throw = throws(band, outside.rate) if parts != 'opening' else outside.rate

    serving = Greedy() if not temperature else Softmax(temperature)
    tail = '' if parts == 'both' else f'-{parts}'
    name = (f'{label}{tail}@T={temperature:g}' if temperature else f'{label}{tail}@greedy')
    return Policy(name, Unit.POINTS, throw, lays, Greedy(), serving), band
