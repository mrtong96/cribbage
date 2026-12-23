"""
Rebuild the fallback `W` lattice (DESIGN.md §5.2, §12.8).

    PYTHONPATH=/path/to/repo python version_5/scripts/bootstrap.py --draws 200000

Samples the EV model playing itself, histograms what its hands award and how §5.3's award order
settles a race, then solves §5.6's recurrence over all 14,641 boards with every board the sweep has
finished pinned to its own answer. The result is what `advise.lattice_for` hands the trainer
wherever the band has not reached.

**A script rather than a constant because the answer moves.** Every board that converges is one
more boundary condition, and the boards under it change when it lands. Re-run it after a band.

`--check` re-solves with the solved boards held out and prints what the recurrence would have said
about each of them, which is §7.1's rule: the only place this estimate can be compared against
something computed outside it.
"""
import argparse
import time

import numpy as np

from version_5.src.ladder import rung, source
from version_5.src.model import boundary as bnd, bulk as bulkmod, bootstrap, surface
from version_5.src.model.board import Lattice
from version_5.src.model.tabular import Tabular
from version_5.src.rules.seats import Seat
from version_5.src.rules import size as sizes

#: Boards worth printing: the start, the diagonal, and the corner the band is being swept from.
REFERENCE = ((0, 0), (30, 30), (60, 60), (90, 90), (110, 110), (120, 120),
             (60, 30), (30, 60), (110, 90), (90, 110), (120, 100), (100, 120))


def model(size, seed):
    """The EV model as two seats of it, which is what the sample is of."""
    frozen = Tabular(size)
    frozen.train(bnd.TAIL[0], temperature=bnd.TAIL[1], seed=bnd.TAIL[2])
    hands = bulkmod.representatives(size)
    got = rung.Stored(size, (0, 0), source.Eager(size, [(0, 0)]), frozen, hands)
    return got.player(seed), got.player(seed + 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument('--draws', type=int, default=100_000,
                        help='hands to sample from the EV model')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--size', default='STANDARD', help='a name in rules.size')
    parser.add_argument('--root', default=None, help='overrides resources/ for both ends')
    parser.add_argument('--check', action='store_true',
                        help='also solve with the solved boards held out, and compare')
    parser.add_argument('--dry-run', action='store_true', help='do not write the artifact')
    args = parser.parse_args()

    size = getattr(sizes, args.size)
    began = time.perf_counter()
    pone, dealer = model(size, args.seed + 101)
    print(f'model ready in {time.perf_counter() - began:.1f}s', flush=True)

    began = time.perf_counter()
    got = bootstrap.observe(size, pone, dealer, args.draws, seed=args.seed)
    sampled = time.perf_counter() - began
    print(f'{got!r} in {sampled:.1f}s ({args.draws / max(sampled, 1e-9):.0f} hands/s)', flush=True)

    solved = surface.restored(size, Lattice.of(size), root=args.root)
    known = surface.values_of(solved)
    print(f'{len(known)} solved boards as boundary conditions: '
          f'{", ".join(str(b) for b in sorted(known))}' if known else
          'no solved boards yet, so this is the EV model alone', flush=True)
    # said out loud rather than filtered quietly: a board solved against the affine fixture has a
    # value in [0, 1] that is not a win probability, and using it here would pin the lattice to it
    for board in sorted(surface.OTHER_OBJECTIVE):
        print(f'  not used as a boundary: {board}, solved under another objective (§5.2)',
              flush=True)

    began = time.perf_counter()
    lattice = bootstrap.solve(got, known)
    print(f'solved 14,641 boards in {time.perf_counter() - began:.2f}s, '
          f'antisymmetry {lattice.antisymmetry():.2e}', flush=True)

    plain = bootstrap.solve(got) if args.check else None
    if args.check and known:
        print('\nheld out -- what the recurrence says about a board the sweep has answered:',
              flush=True)
        print(f'  {"board":>12}{"solved":>10}{"bootstrap":>12}{"difference":>12}', flush=True)
        for board in sorted(known):
            mine = plain.at(board[0], board[1], Seat.PONE)
            print(f'  {str(board):>12}{known[board]:>10.4f}{mine:>12.4f}'
                  f'{mine - known[board]:>+12.4f}', flush=True)

    affine = Lattice.affine(size)
    print(f'\n  {"board":>12}{"bootstrap":>12}{"affine":>10}{"difference":>12}', flush=True)
    for board in REFERENCE:
        if max(board) >= size.target:
            continue
        mine = lattice.at(board[0], board[1], Seat.PONE)
        theirs = affine.at(board[0], board[1], Seat.PONE)
        print(f'  {str(board):>12}{mine:>12.4f}{theirs:>10.4f}{mine - theirs:>+12.4f}', flush=True)

    # the fixture is linear by construction, so what a real `W` costs to ignore is its curvature
    walk = [lattice.at(n, n, Seat.PONE) for n in range(0, size.target, 10)]
    print('\n  on the diagonal: ' + ', '.join(f'{v:.3f}' for v in walk), flush=True)

    if args.dry_run:
        print('\n--dry-run, nothing written', flush=True)
        return 0
    where = bootstrap.save(lattice, got, args.root)
    print(f'\nwrote {where} ({where.stat().st_size / 1e6:.2f} MB)', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
