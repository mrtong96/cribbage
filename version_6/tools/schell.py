"""
The crib term against published discard tables, which are outside this project (M14, §4.3f, §7).

Every strength number version_6 has is measured against version_5 or against itself: the champion
ladder, the fidelity grid, the EV audit. None of them can see a bias the two versions share, and
they share an author and a lineage. **Schell's discard tables can**, because they were computed
elsewhere, by other people, from other code -- Hessel's and Bowman's generated tables blended with
Rasmussen's sampled from human play.

**What is comparable is the crib term and only the crib term.** Schell tabulates the average crib
total for a two-card throw, marginalised over suits and over whatever else the hero held, which is
exactly what `discard.crib_spread` produces once those two axes are averaged out. Nothing here
compares pegging, the show, or play strength; those have no published table.

**Schell's tables are policy-conditioned, which is the thing worth knowing before reading them.**
A crib is four cards and a starter whichever seat owns it, so under an opponent who threw at
random the two tables would be identical. They differ on all 91 rank pairs, by `+0.987` on
average, because the opponent throws to help their own crib and to starve the hero's. That is
§4.3f's correction measured by somebody else, so the right comparison is `crib_spread` **with**
a policy's tables and not the uniform arm.

**The uniform arm is a reference line and not a control.** `crib_spread` takes no seat, so the
tables handed to it are the only thing that can make the two chairs differ -- running it twice and
checking the two agree would confirm the function is deterministic and nothing else. It is here to
show where the reading sits with no policy in it, which is the quantity Schell's tables are
*not*.

**Two conventions have to be matched or the comparison invents a finding.** Schell's number is
marginal over the hero's other four cards; `crib_spread` conditions on all six. Averaging over
hero hands drawn uniformly recovers the marginal exactly -- by exchangeability, marginalising over
which four the hero holds leaves every other card equally available -- so the hands here are drawn
uniformly given the throw, including the throw's own suits, and are **not** filtered to hands a
good player would actually throw from. Schell's table says "if you discard these two", not "if
discarding these two is right".
"""
import os

#: before numpy, and therefore before anything that imports it
os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402 -- the cap above has to precede every one of these
import itertools  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

#: run as a script, this file's own directory is what is importable and the repo root is not
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.model import discard, fitted  # noqa: E402
from version_6.src.rules.cards import deck_of  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import STANDARD as S  # noqa: E402
from version_6.src.store import parallel  # noqa: E402

RANKS = ('A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K')

#: Schell's static discard tables, as published on cribbageforum.com/SchellDiscard.htm and
#: transcribed here so the comparison reproduces without a fetch. `[i][j]` is the average crib
#: total for throwing ranks `i` and `j`, with A as 0 and K as 12; both are symmetric.
#:
#: **Not version_6's numbers under another name.** Schell's are a blend: Hessel's and Bowman's
#: computer-generated tables averaged at par with Rasmussen's, which are sampled from human play
#: and weighted by the square root of each combination's sample count. So the two sources disagree
#: by construction and the comparison's tolerance comes from that rather than from a choice
OWN_CRIB = ((5.38, 4.23, 4.52, 5.43, 5.45, 3.85, 3.85, 3.80, 3.40, 3.42, 3.65, 3.42, 3.41),
     (4.23, 5.72, 7.00, 4.52, 5.45, 3.93, 3.81, 3.66, 3.71, 3.55, 3.84, 3.58, 3.52),
     (4.52, 7.00, 5.94, 4.91, 5.97, 3.81, 3.58, 3.92, 3.78, 3.57, 3.90, 3.59, 3.67),
     (5.43, 4.52, 4.91, 5.63, 6.48, 3.85, 3.72, 3.83, 3.72, 3.59, 3.88, 3.59, 3.60),
     (5.45, 5.45, 5.97, 6.48, 8.79, 6.63, 6.01, 5.48, 5.43, 6.66, 7.00, 6.63, 6.66),
     (3.85, 3.93, 3.81, 3.85, 6.63, 5.76, 4.98, 4.63, 5.13, 3.17, 3.41, 3.23, 3.13),
     (3.85, 3.81, 3.58, 3.72, 6.01, 4.98, 5.92, 6.53, 4.04, 3.23, 3.53, 3.23, 3.26),
     (3.80, 3.66, 3.92, 3.83, 5.48, 4.63, 6.53, 5.45, 4.72, 3.80, 3.52, 3.19, 3.16),
     (3.40, 3.71, 3.78, 3.72, 5.43, 5.13, 4.04, 4.72, 5.16, 4.29, 3.97, 2.99, 3.06),
     (3.42, 3.55, 3.57, 3.59, 6.66, 3.17, 3.23, 3.80, 4.29, 4.76, 4.61, 3.31, 2.84),
     (3.65, 3.84, 3.90, 3.88, 7.00, 3.41, 3.53, 3.52, 3.97, 4.61, 5.33, 4.81, 3.96),
     (3.42, 3.58, 3.59, 3.59, 6.63, 3.23, 3.23, 3.19, 2.99, 3.31, 4.81, 4.79, 3.46),
     (3.41, 3.52, 3.67, 3.60, 6.66, 3.13, 3.26, 3.16, 3.06, 2.84, 3.96, 3.46, 4.58),)

THEIR_CRIB = ((6.02, 5.07, 5.07, 5.72, 6.01, 4.91, 4.89, 4.85, 4.55, 4.48, 4.68, 4.33, 4.30),
     (5.07, 6.38, 7.33, 5.33, 6.11, 4.97, 4.97, 4.94, 4.70, 4.59, 4.81, 4.56, 4.45),
     (5.07, 7.33, 6.68, 5.96, 6.78, 4.87, 5.01, 5.05, 4.87, 4.63, 4.86, 4.59, 4.48),
     (5.72, 5.33, 5.96, 6.53, 7.26, 5.34, 4.88, 4.94, 4.68, 4.53, 4.85, 4.46, 4.36),
     (6.01, 6.11, 6.78, 7.26, 9.37, 7.47, 7.00, 6.30, 6.15, 7.41, 7.76, 7.34, 7.25),
     (4.91, 4.97, 4.87, 5.34, 7.47, 7.08, 6.42, 5.86, 6.26, 4.31, 4.57, 4.22, 4.14),
     (4.89, 4.97, 5.01, 4.88, 7.00, 6.42, 7.14, 7.63, 5.26, 4.31, 4.68, 4.32, 4.27),
     (4.85, 4.94, 5.05, 4.94, 6.30, 5.86, 7.63, 6.82, 5.83, 5.10, 4.59, 4.31, 4.20),
     (4.55, 4.70, 4.87, 4.68, 6.15, 6.26, 5.26, 5.83, 6.39, 5.43, 4.96, 4.11, 4.03),
     (4.48, 4.59, 4.63, 4.53, 7.41, 4.31, 4.31, 5.10, 5.43, 6.08, 5.63, 4.61, 3.88),
     (4.68, 4.81, 4.86, 4.85, 7.76, 4.57, 4.68, 4.59, 4.96, 5.63, 6.42, 5.46, 4.77),
     (4.33, 4.56, 4.59, 4.46, 7.34, 4.22, 4.32, 4.31, 4.11, 4.61, 5.46, 5.79, 4.49),
     (4.30, 4.45, 4.48, 4.36, 7.25, 4.14, 4.27, 4.20, 4.03, 3.88, 4.77, 4.49, 5.65),)

POINTS = np.arange(discard.CRIB_SLOTS, dtype=np.float64)

#: every arm this reports, so the saved artifact and the printing cannot disagree about them
ARMS = ('dealer', 'pone', 'uniform', 'dealer-pool-off', 'pone-pool-off', 'placeholder')

_RUNNING = None


def _no_kept(tables):
    """
    The same policy with the starter pool left uniform: §4.3f's throw reweight without "a keep
    is not a cut".

    **This is the published tables' convention, as far as can be told from them.** Schell's
    sources tabulate a crib against a cut from the rest of the deck, with nothing said about
    excluding the four the opponent kept -- and a policy keeps cards that score, so including them
    lifts every cell. Zeroing `kept` is how much of a gap that accounts for.
    """
    return discard.PolicyTables(S, tables.cond, tables.tossed, tables.reps, tables.pair,
                                np.zeros_like(tables.kept), tables.keeps, tables.from_six)


def _install(path: str, hands: int, crude: int) -> None:
    """
    The converged model's tables, the deck, and §4.2's placeholder swept to the same depth.

    **The placeholder is here to tell a policy difference from an error.** version_6 reads below
    Schell per cell, and a crib value is policy-conditioned by construction, so a converged fixed
    point and a table blended from human play have no reason to agree exactly. If the cruder
    policy lands nearer, the gap is which policy and not whether the arithmetic is right.
    """
    global _RUNNING
    got = fitted.load(path, S)
    room = discard.counting_room(S)
    rng = np.random.default_rng(11)
    deck = np.array(deck_of(S), dtype=np.int64)
    plain = None
    if crude > 0:
        pick = discard.best_show_keeper(S, room)
        plain = discard.sweep_tables(S, pick, room, [
            tuple(sorted(int(c) for c in rng.choice(deck, S.dealt, replace=False)))
            for _ in range(crude)])
    _RUNNING = (room, got.tables, hands, deck, plain)


def _drawn(rng, first: int, second: int, deck):
    """One hero six containing a throw of these two ranks, suits and the rest drawn uniformly."""
    if first == second:
        suits = rng.choice(S.suits, 2, replace=False)
    else:
        suits = rng.integers(0, S.suits, 2)
    throw = (int(first * S.suits + suits[0]), int(second * S.suits + suits[1]))
    rest = np.array([c for c in deck if c not in throw], dtype=np.int64)
    other = rng.choice(rest, S.dealt - 2, replace=False)
    return throw, tuple(sorted(int(c) for c in (*throw, *other)))


def _cell(job) -> tuple:
    """One rank pair, averaged over hero hands, under every arm."""
    first, second = job
    room, tables, hands, deck, plain = _RUNNING
    rng = np.random.default_rng(1_000_003 * (first * 13 + second) + 17)
    #: the hero sits in `seat` and the crib's other two come from the other chair, so the tables
    #: read are the opponent's -- which is the same rule `bot/solved.py` serves under
    #: and the same two with `kept` zeroed, which is a policy's throw distribution over a
    #: **uniform** starter pool -- the convention the published tables use, since none of them
    #: excludes the opponent's four kept cards from the cut
    arms = {'dealer': tables[PONE], 'pone': tables[DEALER], 'uniform': None,
            'dealer-pool-off': _no_kept(tables[PONE]), 'pone-pool-off': _no_kept(tables[DEALER]),
            'placeholder': plain}
    got = {name: [] for name in arms}
    for _ in range(hands):
        throw, hero = _drawn(rng, first, second, deck)
        for name, held in arms.items():
            if name == 'placeholder' and held is None:
                got[name].append(float('nan'))
                continue
            got[name].append(float(discard.crib_spread(S, throw, hero, room, held) @ POINTS))
    return (first, second), {name: (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v))))
                             for name, v in got.items()}


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('model', help='the converged round artifact')
    ask.add_argument('--hands', type=int, default=2_000, help='hero hands a rank pair')
    ask.add_argument('--workers', type=int, default=2)
    ask.add_argument('--into', default=None, help='where the per-cell means are written')
    ask.add_argument('--crude', type=int, default=200_000,
                     help="deals to sweep §4.2's placeholder over, or 0 to skip that arm")
    got = ask.parse_args()

    cells = [(i, j) for i in range(13) for j in range(i, 13)]
    count = max(min(parallel.allowed(got.workers), len(cells)), 1)
    began = time.perf_counter()
    print(f'{len(cells)} rank pairs x {got.hands:,} hero hands, {len(ARMS)} arms, '
          f'on {count} worker(s)', flush=True)

    with parallel.one_thread_each(), mp.Pool(count, initializer=_install,
                                             initargs=(got.model, got.hands, got.crude)) as pool:
        done = dict(pool.map(_cell, cells, chunksize=1))

    mine = {name: np.zeros((13, 13)) for name in ARMS}
    err = {name: np.zeros((13, 13)) for name in mine}
    for (i, j), out in done.items():
        for name, (mean, _) in out.items():
            mine[name][i][j] = mine[name][j][i] = mean
            err[name][i][j] = err[name][j][i] = out[name][1]

    said = {'dealer': np.array(OWN_CRIB), 'pone': np.array(THEIR_CRIB)}
    #: the uniform arm is a **reference line and not a control**: `crib_spread` takes no seat, so
    #: the policy tables are the only thing that can make the two chairs differ, and running it
    #: twice would confirm the function is deterministic and nothing else
    flat = np.array([mine['uniform'][i][j] for i, j in cells])
    print(f'\nuniform opponent, for reference: mean {flat.mean():.3f} over the 91 pairs -- the '
          f'reading with no policy in it')

    print(f'\n{"arm":<22}{"mean error":>12}{"rms":>9}{"max |err|":>11}{"at":>8}{"mean SE":>10}')
    for name in ('dealer', 'dealer-pool-off', 'pone', 'pone-pool-off'):
        gap = mine[name] - said[name.split('-')[0]]
        flat = np.array([gap[i][j] for i, j in cells])
        where = max(cells, key=lambda c: abs(gap[c[0]][c[1]]))
        tag = 'own crib' if name.startswith('dealer') else 'their crib'
        print(f'{f"{name} ({tag})":<22}{flat.mean():>+12.3f}{np.sqrt((flat**2).mean()):>9.3f}'
              f'{abs(flat).max():>11.3f}{f"{RANKS[where[0]]}-{RANKS[where[1]]}":>8}'
              f'{np.mean([err[name][i][j] for i, j in cells]):>10.3f}')

    if not np.isnan(mine['placeholder']).any():
        print(f'\nthe same comparison under §4.2\'s placeholder policy, swept to the same depth:')
        for name, tag in (('dealer', 'own crib'), ('pone', 'their crib')):
            gap = np.array([mine['placeholder'][i][j] - said[name][i][j] for i, j in cells])
            was = np.array([mine[name][i][j] - said[name][i][j] for i, j in cells])
            print(f'  vs Schell {tag:<11} placeholder {gap.mean():+.3f} '
                  f'(rms {np.sqrt((gap ** 2).mean()):.3f})   converged {was.mean():+.3f} '
                  f'(rms {np.sqrt((was ** 2).mean()):.3f})')

    print(f'\nwhat the starter-pool exclusion is worth, by itself:')
    for name in ('dealer', 'pone'):
        step = np.array([mine[name][i][j] - mine[f'{name}-pool-off'][i][j] for i, j in cells])
        print(f'  {name:<8} full minus pool-off  {step.mean():+.3f} +/- {step.std():.3f}')

    schell = np.array([said['pone'][i][j] - said['dealer'][i][j] for i, j in cells])
    ours = np.array([mine['pone'][i][j] - mine['dealer'][i][j] for i, j in cells])
    print(f'\nthe opponent-policy effect, both read the same way (their crib minus own crib):')
    print(f'  Schell    {schell.mean():+.3f} +/- {schell.std() / np.sqrt(len(schell)):.3f}'
          f'   range [{schell.min():+.2f}, {schell.max():+.2f}]')
    print(f'  version_6 {ours.mean():+.3f} +/- {ours.std() / np.sqrt(len(ours)):.3f}'
          f'   range [{ours.min():+.2f}, {ours.max():+.2f}]')
    print(f'  correlation over the 91 pairs {np.corrcoef(schell, ours)[0, 1]:.3f}')

    for name in ('dealer', 'pone'):
        print(f'\n{name} ({"own crib" if name == "dealer" else "their crib"}): '
              f'version_6 minus Schell')
        print('      ' + ''.join(f'{r:>6}' for r in RANKS))
        for i in range(13):
            print(f'{RANKS[i]:>5} ' + ''.join(f'{mine[name][i][j] - said[name][i][j]:+6.2f}'
                                              for j in range(13)))
    if got.into is not None:
        #: saved, because a run that prints a table and keeps nothing cannot be re-read and the
        #: ladder made exactly that mistake at M14 step 7
        np.savez_compressed(got.into, cells=np.array(cells),
                            **{name.replace('-', '_'): mine[name] for name in ARMS},
                            **{f'se_{name.replace("-", "_")}': err[name] for name in ARMS},
                            schell_own=said['dealer'], schell_their=said['pone'])
        print(f'\nper-cell means -> {got.into}', flush=True)
    print(f'\n{(time.perf_counter() - began) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
