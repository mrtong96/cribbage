"""
One policy sweep, split across processes (DESIGN.md §4.3k, §6.5, M14).

**The sweep is what a round costs**, and at `STANDARD` it is the cost the reduced sizes never
show: a priced discard is 28.5 ms a deal against `CRAMPED`'s 6.69, so 200,000 deals a seat is 3.17
core-hours a round and 25.3 over eight. The solve beside it is 60 compiled iterations at 0.97 s --
about a minute -- so a round is its sweep and nothing else. §4.3f prices the exact alternative --
a sweep per hero hand -- at four thousand core-hours, which is why the global table and its
reweight exist at all; what is left after that choice is this, a sweep large enough to estimate
the tables and too large to run in one process.

**Sharding is addition, which is why it is exact rather than close.** Every tally a sweep makes is
a count, so the shards of a split sweep sum to the sweep (`Counts.__add__`), and the only thing
that needed care is which class representative survives -- earlier wins, so a split pass and a
whole one agree to the last bit and the suite compares them rather than trusting the arithmetic.

**The policy crosses as a `Keeper` and not as a closure**, because a closure cannot be pickled and
the obvious repairs are worse: a module-level function would have to take the tables as an argument
on every deal, and a global set before forking would tie this to a start method. What a worker
needs is what the policy is, and `Keeper` is that written down.

**A script that drives this needs `if __name__ == '__main__':`, and without one the run does not
stop -- it churns.** A worker is spawned and re-imports the main module, which for a script means
running it again: `parent_process()` is still `None` there, so `parallel.nested()` is no help, the
child re-runs the whole build and reaches a pool of its own, and CPython refuses *that* exactly as
`store/parallel.py` says it does. What the docstring does not say is what the parent then makes of
a worker that died: `Pool._repopulate_pool` replaces it, and the replacement dies the same way, so
one traceback is printed and the machine spawns processes until it is killed. Measured by removing
the guard on purpose. The guard is the driver's to carry, and `tools/` carries it.

**The unit of resume is the round and not the shard**, which is a departure from `store/checkpoint`
worth stating. §6.7's unit is a board in a sweep that runs for days, where a kill costs the whole
budget; here a sharded round is about fifteen minutes on this machine, so what a kill costs is
already small, and per-shard files would add a stale-shard failure mode and a digest over the
tables to guard it. The round is what gets written, through `model/fitted.py`.
"""
import functools
import multiprocessing as mp
import operator
import warnings

from version_6.src.model import discard
from version_6.src.rules.size import Size
from version_6.src.store import parallel

#: how many deals a seat a round sweeps, where the sweep is sampled. §4.3e measures the two terms
#: failing differently against exactly this number: the opponent show's error is estimation and is
#: gone by 200,000, and the crib's is a first-order reweight that does not move with more samples
#: at all. So more than this buys one of the two terms nothing and the other nothing it can see
SAMPLE = 200_000


class Keeper:
    """
    The policy a sweep runs, in a form another process can rebuild.

    Two policies, by what is handed in: without `pairs` it is §4.2's `best_show_keeper`, the
    placeholder a loop starts from, and with them it is the priced discard of §4.3k's round. The
    distinction is the loop's own -- round zero has no solved play to price against -- so it is
    made here once rather than at both call sites.

    **It carries `discard.choose`'s arguments and does not reduce them.** `spread`, `table` and
    `board` select §4.3j's curved reading, and a `Keeper` that quietly dropped them would sweep a
    different policy from the one the caller priced -- an argmax over the affine objective, which
    is a legal answer to the wrong question and ranks the fifteen plausibly enough that nothing
    downstream would report it.

    **The room is built where it is used and never travels.** It is scratch for the show kernels,
    so sending it would be sending a worker's workspace across a pipe to be overwritten.
    """

    def __init__(self, size: Size, seat: int, pairs=None, axes=None, tables=None,
                 spread=None, table=None, board=(0, 0)):
        self.size = size
        self.seat = seat
        self.pairs = pairs
        self.axes = axes
        self.tables = tables
        self.spread = spread
        self.table = table
        self.board = board
        self._pick = None

    def __getstate__(self) -> dict:
        """What crosses: everything but the built policy, which the other side builds itself."""
        return {name: value for name, value in self.__dict__.items() if name != '_pick'}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._pick = None

    def __call__(self, hand) -> tuple:
        if self._pick is None:
            self._pick = self._built(discard.counting_room(self.size))
        return self._pick(hand)

    def _built(self, room):
        if self.pairs is None:
            return discard.best_show_keeper(self.size, room)

        def pick(hand):
            return discard.choose(self.size, hand, self.seat, self.pairs, self.axes,
                                  room=room, tables=self.tables, spread=self.spread,
                                  table=self.table, board=self.board)[0]
        return pick

    def __repr__(self) -> str:
        how = 'the placeholder keep' if self.pairs is None else 'priced'
        return f'<Keeper seat {self.seat}, {how}>'


#: the smallest shard worth a process. A worker is spawned and not forked, so it pays for its own
#: import of numpy, scipy and the compiled kernels before it sweeps anything, and a shard below
#: this is work the parent would have finished first. It keeps the reduced sizes serial without
#: any caller having to know to ask: `CRAMPED`'s whole exhaustive sweep is 18,564 deals
SHARD = 1_000

#: the policy this worker was started for, installed once rather than sent with every shard. The
#: tables are tens of megabytes and a shard is a list of deals
_RUNNING = None


def _install(keeper: Keeper) -> None:
    """Give this worker its policy and its own scratch, once."""
    global _RUNNING
    _RUNNING = (keeper, discard.counting_room(keeper.size))


def _shard(hands) -> discard.Counts:
    keeper, room = _RUNNING
    return discard.sweep_counts(keeper.size, keeper, room, hands)


def _cuts(many: int, parts: int) -> list:
    """Where to split `many` deals into `parts`, in order, as evenly as they go."""
    return [(many * at) // parts for at in range(parts + 1)]


def swept(size: Size, keeper: Keeper, hands=None, workers: int = None,
          room=None) -> discard.Counts:
    """
    One sweep of `hands` under `keeper`, over as many processes as the machine allows.

    `hands` of `None` is every deal and runs here: exhaustive is a reduced-size affair, where the
    whole sweep is minutes, and `discard.sweep_counts` already enumerates them. A sample arrives
    as a sequence because a shard is a slice of it.

    **In order, and one shard a worker.** Every deal costs the same -- fifteen splits priced the
    same way -- so equal slices finish together and there is nothing to gain from more shards than
    workers. In order because `Pool.map` returns in the order it was given and the merge keeps the
    earlier representative, which together are what make this answer exactly what one process
    would have answered.

    **A sweep too small for a pool runs here**, at `SHARD` deals a worker, so that a caller which
    asked for the machine and handed over a few hundred deals is not punished for it. Workers are
    then dropped rather than the split refused: a sweep of 3,000 runs on three and not on one.

    **And it says so where it was asked for more**, which is §6.5's rule and the reason that
    module exists: a run that is quietly serial is a slow run and not a broken one, so nothing
    reports it. `workers=None` is not being asked for more -- it is the caller taking whatever
    the machine and the sweep's own size come to -- and does not warn.

    `room` is the caller's scratch for the path that stays here; a worker builds its own, since
    scratch is the one thing that must not be shared.
    """
    room = discard.counting_room(size) if room is None else room
    if hands is None:
        return discard.sweep_counts(size, keeper, room, None)
    hands = tuple(hands)
    count = min(parallel.allowed(workers), len(hands) // SHARD)
    if workers is not None and workers > 1 and count < workers:
        warnings.warn(f'sweeping {len(hands):,} deals on {max(count, 1)} process(es) rather than '
                      f'{workers}: a shard is worth a process at {SHARD:,} deals',
                      RuntimeWarning, stacklevel=2)
    if count < 2:
        return discard.sweep_counts(size, keeper, room, hands)
    cuts = _cuts(len(hands), count)
    parts = [hands[cuts[at]:cuts[at + 1]] for at in range(count)]
    #: **one BLAS thread a worker, or the workers take the machine from each other.** A sweep is
    #: compiled work beside small matvecs, and numpy's own pool is sized per process, so without
    #: this each shard runs at a fraction of the speed it runs at alone (§4.3k)
    with parallel.one_thread_each(), mp.Pool(count, initializer=_install,
                                             initargs=(keeper,)) as pool:
        return functools.reduce(operator.add, pool.map(_shard, parts, chunksize=1))
