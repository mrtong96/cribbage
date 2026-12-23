"""
The sweep: every board in the band, in the order that makes its successors constants (§18.6 W8).

`lattice/state.by_total(descending=True)` is the order, and §5.3 is why it works — every hand awards
at least one point, so `s_h + s_v` strictly increases and a board's successors are all solved before
it is reached. Two things follow, and they are the whole reason for the ordering:

* **the leaf values are constants.** `win_head.grid` reads them out of `W` rather than modelling
  them, so nothing here has to estimate what happens after the hand;
* **`W` is rewritten as the sweep passes.** `sweep.py` induces `W` through one unconditioned kernel
  measured under `solved+pegging`; here each board's own solved policy produces its value, and the
  boards below it read that. The result is the value of the policy being built rather than of a
  policy this project has already beaten twice (§8.1.4).

**A board fills two lattice entries.** §4.4's antisymmetry holds to 2e-14, so solving the game
`(pone score, dealer score)` gives `W` from both sides: the pone's directly, the dealer's as its
complement at the mirrored state. That is §18.7's counting correction, and it is why 5,954 states in
the band are **2,977 solves**.

**Parallel within a diagonal, not across.** §18.6 proposed the opposite, on the reasoning that
chaining is sequential along a diagonal so the cores have to be filled across them. W2 removed the
premise: inside the band every board starts cold, so there is no chain, and every board on one
anti-diagonal is simply independent of every other. Diagonals still have to run in order.

**Memory is the limit, not cores, and it binds hard.** A worker peaks at **10.5 GB**. On a 38 GB
machine that is **two workers against fourteen cores**, so the speedup available here is about 2x and
not 10x -- a correction to §18.6's cost rather than a detail. `afford` refuses more than fits before
starting any of them, and `workers` defaults to **one**.

The arrays a worker holds are down from **17.1 GB to 8.2 GB** by carrying each at the width it was
computed at: the leaf blocks as `float32` and `uint16` rather than `float64` and `int64`, the pair
map as `float32`, the chance blocks as `float32` -- 516 million cells and the largest single thing,
4.13 GB at double precision against 2.07 -- and by dropping the two tail tables once the `Flat` and
the pair map have taken what they need. **None of it moved an answer**: §18.5's figures reproduce to
six decimals and the engine oracle to four.

What is left is the *peak*, which happens during setup while the blocks, the pair map, the chance and
the `Flat` are all alive at once. Freeing each leaf block as the pair map consumes it would take
about 1.6 GB off that, and is the next thing worth doing here.

**A parallel caller should hand this a light `kit`.** The parent needs only `kit.win`; a full
`Tables` in the parent is another 3 GB that could have been a worker. The serial path does need the
whole thing.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from version_4.src.lattice.state import SCORES, SEAT_SLOTS
from version_4.src.pegging import win_outer
from version_4.src.rules.seats import Seat

PONE_SLOT = SEAT_SLOTS.index(Seat.PONE)
DEALER_SLOT = SEAT_SLOTS.index(Seat.DEALER)


def band(rem: int = 12, least: int = 0) -> list:
    """
    `[(total, [(pone, dealer), ...]), ...]` — the boards to solve, by descending `pone + dealer`.

    Args:
        rem: keep boards where either seat is within this of the target, which is where §18.6
            measured the whole prize — `epsilon` swings from nothing to 0.10 over the last dozen
            points and is flat at zero across the other hundred, and 10.5% of the occupancy sits
            there.
        least: keep only diagonals at or above this total. **A complete top corner is worth more
            than a sample of the band**: the sweep's guarantee is that every successor is already
            solved, and that only holds for a board if the whole diagonal above it was done. Taking
            the first `n` boards of the band instead leaves every one of them reading successors
            from the old artifact.

    The two together are how the endgame gets solved in full rather than in part: `least=231` is the
    top ten diagonals, 55 boards, every successor of which is a game already over.
    """
    out = []
    for total in range(2 * (SCORES - 1), max(least, 0) - 1, -1):
        low = max(0, total - (SCORES - 1))
        boards = [(pone, total - pone)
                  for pone in range(low, min(total, SCORES - 1) + 1)
                  if min(SCORES - 1 - pone, SCORES - 1 - (total - pone)) <= rem]
        if boards:
            out.append((total, boards))
    return out


@dataclass
class Progress:
    """`W` as far as the sweep has got, and what it has already done."""

    win: np.ndarray
    done: set = field(default_factory=set)
    rounds: dict = field(default_factory=dict)
    seconds: float = 0.0

    def record(self, score: tuple, value: float, rounds: int) -> None:
        """
        Write one board's value into both lattice entries it settles.

        The pone's side is the number the tree produced; the dealer's is its complement at the
        mirrored state, which §4.4 guarantees and `sweep_w.npz` satisfies to 2e-14.
        """
        pone, dealer = score
        self.win[pone, dealer, PONE_SLOT] = value
        self.win[dealer, pone, DEALER_SLOT] = 1.0 - value
        self.done.add(score)
        self.rounds[score] = rounds

    def save(self, path: str) -> None:
        np.savez_compressed(path, win=self.win, seconds=self.seconds,
                            done=np.array(sorted(self.done), dtype=np.int16).reshape(-1, 2),
                            rounds=np.array([self.rounds[s] for s in sorted(self.done)],
                                            dtype=np.int16))

    @classmethod
    def load(cls, path: str):
        with np.load(path) as data:
            done = [tuple(int(x) for x in row) for row in data['done']]
            return cls(win=data['win'], done=set(done), seconds=float(data['seconds']),
                       rounds=dict(zip(done, data['rounds'].tolist())))


#: what one worker holds at peak, sampled with `ps` at 0.4 s from outside the process.
#:
#: **This number was wrong three times, and each wrong version was an undersampled peak.** 3.5 came
#: from counting only the memory-mapped tail arrays as private; 6.5 from `resource.getrusage`, which
#: does not see the dense blocks; 8.95 and 6.96 from sampling `ps` every five seconds, which walks
#: straight past a peak that lasts a few. Two sweeps were OOM-killed with no traceback on the back of
#: those. Sample often, or measure `nbytes` and stop guessing.
GIGABYTES_A_WORKER = 10.5


def afford(workers: int) -> tuple[bool, str]:
    """
    `(fits, why)` — whether this many workers is survivable, before any of them is started.

    Worth a check rather than a comment: an overcommitted sweep does not run slowly, it is killed,
    and a killed worker takes its board's hours with it. This project has lost two runs that way.
    """
    try:
        import os

        physical = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / 1e9
    except (ValueError, AttributeError, OSError):
        return True, 'cannot read the machine size; taking the caller at their word'
    wanted = workers * GIGABYTES_A_WORKER
    room = physical * 0.8                       # leave a fifth for the page cache and everything else
    if wanted <= room:
        return True, f'{wanted:.1f} GB of {physical:.1f} GB'
    return False, (f'{workers} workers want about {wanted:.1f} GB and the machine has '
                   f'{physical:.1f} GB; {int(room // GIGABYTES_A_WORKER)} would fit')

#: one worker's tables, loaded once by the initializer rather than pickled for every board
_KIT = None


def _prepare(models: str) -> None:
    """Give a worker its own copy of the score-free tables. Called once, not once a board."""
    global _KIT
    _KIT = win_outer.tables(models)


def _solve_there(job):
    """One board inside a worker. `W` arrives with the job, because it moves between diagonals."""
    score, win, shelf, board = job
    _KIT.win = win
    got = win_outer.solve_board(score, _KIT, verbose=False, **board)
    _shelve(shelf, got)
    return score, got.value, len(got.rounds)


def _shelve(shelf: str, got) -> None:
    """
    Write the board's policy out, in the process that solved it.

    Handing an `average` back through the pool instead would pickle 17 million cells per board
    across the pipe and then have the parent write them one at a time; the worker is already holding
    it in the right form.
    """
    if not shelf:
        return
    from version_4.src.pegging import win_shelf

    # the value and the keep distribution go with it, not just the policy: without the value a
    # later run cannot skip this board without corrupting the ones below it (`win_shelf.progress`)
    win_shelf.save(shelf, got.score, got.average, got.curve, got.signature,
                   value=got.value, keep_dist=got.keep_dist, rounds=len(got.rounds),
                   settled=got.stopped)


def run(kit: win_outer.Tables, rem: int = 12, least: int = 0, checkpoint: str = None,
        limit: int = None, resume: Progress = None, workers: int = 1, shelf: str = None,
        models: str = 'version_4/resources/models/', verbose: bool = True, **board) -> Progress:
    """
    Solve the band, writing `W` as it goes.

    Args:
        shelf: a directory to store each board's *policy* in, or `None` to keep only `W`. Without
            it a sweep produces a value surface and nothing playable — the strategy that took eight
            minutes to find is discarded at the end of the board (§18.6 W9).
        least: solve only diagonals at or above this total — a complete top corner rather than a
            prefix of the band. See `band`.
        limit: stop after this many boards. A 4.5-day job is not something to start by accident, so
            a caller has to ask for the whole thing explicitly. **A limit cuts a diagonal in half**,
            which leaves the boards below it reading successors the sweep never wrote; use `least`
            to take less work, and `limit` only as a guard.
        resume: a `Progress` from a previous run; boards already in it are skipped. **Resuming is
            not optional at this size** — a sweep that has to start over because the machine slept
            is a sweep that never finishes.
        workers: processes sharing out one diagonal at a time. **Defaults to one on purpose**: at
            `GIGABYTES_A_WORKER` a process this is bounded by memory rather than by cores, and going
            past what fits does not slow a sweep down, it stops it. Diagonals stay ordered whatever
            this is; only the boards *within* one are shared out, which is what §5.3 licenses.

    The `W` a board reads is the one this sweep has been writing, so a resumed run must carry the
    array forward and not reload the artifact: half-updated is the correct state, not a corrupt one.
    """
    got = resume if resume is not None else Progress(win=np.array(kit.win, dtype=np.float64))
    kit.win = got.win                    # boards read what the sweep has written, not the artifact
    started = time.perf_counter()
    solved = 0

    plan = [(total, [score for score in boards if score not in got.done])
            for total, boards in band(rem, least)]
    plan = [(total, wanted) for total, wanted in plan if wanted]

    pool = None
    if workers > 1:
        import os
        from concurrent.futures import ProcessPoolExecutor

        fits, why = afford(workers)
        if not fits:
            raise MemoryError(
                f'{why}. An overcommitted sweep is killed rather than slowed, and a killed worker '
                f'loses its board; pass fewer workers or narrow the band.')
        if verbose:
            print(f'{workers} workers, {why}', flush=True)
        # the kernel is single-threaded, so let the libraries be too: otherwise every worker fights
        # the others over the same cores. Set before the pool starts, so a spawned child inherits it.
        for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                     'NUMBA_NUM_THREADS'):
            os.environ.setdefault(name, '1')
        # One pool for the whole sweep rather than one a diagonal. A worker spends half a minute
        # loading tables, and there are 133 diagonals in the band -- rebuilding the pool for each
        # would spend hours doing nothing but that.
        pool = ProcessPoolExecutor(max_workers=workers, initializer=_prepare, initargs=(models,))

    try:
        for total, wanted in plan:
            if verbose:
                print(f'total {total}: {len(wanted)} boards', flush=True)
            at = time.perf_counter()
            if pool is None:
                rows = ((score, *_here(score, kit, shelf, board)) for score in wanted)
            else:
                # every board on this diagonal reads the same `W`, because none of them is a
                # successor of another — which is exactly what makes a diagonal parallel at all
                snapshot = got.win.copy()
                rows = pool.map(_solve_there,
                                [(score, snapshot, shelf, board) for score in wanted])
            for score, value, rounds in rows:
                got.record(score, value, rounds)
                solved += 1
                got.seconds = time.perf_counter() - started
                if verbose:
                    print(f'  {score} W {value:.4f} in {rounds} rounds', flush=True)
                if checkpoint:
                    got.save(checkpoint)
                if limit is not None and solved >= limit:
                    return got
            if verbose:
                print(f'  diagonal in {time.perf_counter() - at:.0f}s', flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    return got


def _here(score, kit, shelf, board):
    """One board in this process, for the serial path."""
    got = win_outer.solve_board(score, kit, verbose=False, **board)
    _shelve(shelf, got)
    return got.value, len(got.rounds)


def monotone(win: np.ndarray) -> int:
    """
    States where `W` fails to rise in the hero's score or fall in the villain's.

    `sweep.Sweep.violations` asks this of the induced surface and it is the cheapest thing that
    catches a board written into the wrong cell — a transposed score would break the ordering long
    before it changed any value enough to notice.
    """
    return int((np.diff(win, axis=0) < -1e-9).sum() + (np.diff(win, axis=1) > 1e-9).sum())


def antisymmetry(win: np.ndarray) -> float:
    """Largest violation of §4.4, which every recorded board is supposed to preserve exactly."""
    mirror = np.transpose(win, (1, 0, 2))[:, :, ::-1]
    return float(np.abs(win + mirror - 1.0).max())
