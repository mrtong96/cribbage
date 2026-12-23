"""
Rate §9.8's crossed field: six discard models against three pegging models.

    PYTHONPATH=/path/to/repo python version_5/scripts/ladder.py --pairs 200000

Plays every matchup in the grid, fits §9.3's Bradley-Terry ratings, and prints the result as a
grid rather than a list -- because the question the field exists to answer is *which skill is worth
what*, and that is read down a column and across a row.

**Every pair is kept** (`--ledger`). A run is three quarters of an hour and the fit is a second, so
a ledger of the series makes re-fitting, re-reading and extending free, and makes a published
number something a reader can re-derive rather than re-earn. It is also what lets a second run
*add* pairs to a matchup rather than replaying it: each series records the seed it started from, so
an extension continues the sequence instead of repeating games already played.

**Calibrated on decisive pairs, not on pairs** (§9.5). How many pairs a matchup needs depends on
its edge, and near-equal cribbage bots split most of their pairs -- 92% in the first run of this
field -- so sixty calibration pairs can carry ten decisive ones and an edge estimate that is mostly
noise. Sizing off that spent 9,194 pairs on one near-tie and 214 on another. Calibration now runs
until it has seen enough decisive pairs to mean something.

**Then refined where the ordering is still in doubt.** A first pass resolves the big gaps and
leaves neighbours in the ranking separated by less than the run could see. The LOS between
adjacent rungs says exactly which those are (§9.4), so the remaining budget goes to them and
their neighbours rather than being spread evenly over a field that is mostly already decided.
"""
import argparse
import itertools
import time

import numpy as np

from version_5.src.ladder import field as fieldmod, ledger as ledgermod, pairs as pairsmod, \
    rate, size as sizemod
from version_5.src.rules.size import STANDARD

#: zero on the ladder, and it stays uniform play whatever else joins the field (§9.4)
ANCHOR = 'd-uniform+p-uniform'

#: how many *decisive* pairs a calibration wants before its edge estimate is worth sizing from.
#: At a 92% split rate that is a few hundred pairs; at 50% it is sixty
DECISIVE = 40

#: and how many pairs it may spend getting them, so a dead-even matchup cannot run forever
CALIBRATION_CAP = 600

#: how many pairs a fan-out plays between checkpoints. A focused matchup runs for hours, so
#: this is the most work a crash may cost and the granularity its progress is readable at
CHUNK = 50_000

#: an ordering is settled when the loser would win this rarely. Below it, the two rungs are in an
#: order the run has not earned, which is what refinement buys
SETTLED = 0.95


def matchups(rungs):
    """Every unordered pair. The full grid, because that is what separates interaction."""
    return list(itertools.combinations(rungs, 2))


def calibrate(rungs, seed: int, size, ledger: ledgermod.Ledger = None, decisive: int = DECISIVE,
              cap: int = CALIBRATION_CAP, chunk: int = 40, report=None) -> dict:
    """
    Measure each matchup's edge and split rate well enough to size from (§9.5).

    **Runs until it has seen `decisive` decisive pairs**, because those are the only ones carrying
    information about the ordering, and a fixed pair count buys wildly different amounts of it
    across a field whose split rates run from a half to nine tenths.

    The edge is then shrunk by one standard error before being returned. That is deliberately
    conservative in one direction: for *sizing*, understating an edge buys more pairs, and the
    failure this replaces was a matchup whose edge was overstated by noise and which therefore got
    a budget far too small to settle it.

    **The calibration pairs are kept.** Reaching a decisive floor at a nine-tenths split rate takes
    hundreds of pairs a matchup, and those are real games between the same two rungs -- discarding
    them to avoid mixing them with the sized run would throw away a fifth of the field's evidence
    for no reason. They enter the ledger like any other pairs, and the sized run continues past
    their seeds rather than replaying them.
    """
    out = {}
    for at, (hero, villain) in enumerate(matchups(rungs)):
        scores, spent = [], 0
        while spent < cap and sum(1 for one in scores if one != 0.5) < decisive:
            start = seed + 7919 * at + spent
            got = pairsmod.play_series((hero.name, hero.player(seed)),
                                       (villain.name, villain.player(seed + 1)), chunk,
                                       seed=start, size=size)
            if ledger is not None:
                ledger.add(got, start)
            scores.extend(got.scores)
            spent += chunk
        found = sum(1 for one in scores if one != 0.5)
        edge = abs(float(np.mean(scores)) - 0.5)
        # the standard error of that mean, over the pairs that could move it
        error = 0.5 / max(found, 1) ** 0.5
        split = 1.0 - found / max(len(scores), 1)
        out[(hero.name, villain.name)] = (min(max(edge - error, 0.002), 0.49),
                                          min(split, 0.95))
        if report is not None:
            report(at + 1, len(matchups(rungs)), hero.name, villain.name, spent, found, edge)
    return out


def play(rungs, budget: dict, ledger: ledgermod.Ledger, seed: int, size, report=None) -> None:
    """
    Play each matchup for the pairs it was allocated, extending rather than replaying.

    **Checkpointed after every matchup**, because a first pass is an hour and stopping one used to
    discard all of it: the ledger was written once at the end, so a run killed at twenty matchups
    of twenty-eight had banked nothing but its calibration. Saving here costs a millisecond a
    matchup and is the difference between losing a matchup and losing a pass.
    """
    by_name = {one.name: one for one in rungs}
    for at, ((first, second), pairs) in enumerate(sorted(budget.items())):
        if pairs <= 0:
            continue
        began = time.perf_counter()
        start = ledger.next_seed(first, second, seed + 104729 * at)
        got = pairsmod.play_series((first, by_name[first].player(seed)),
                                   (second, by_name[second].player(seed + 1)),
                                   pairs, seed=start, size=size)
        ledger.add(got, start)
        ledger.save()
        if report is not None:
            report(at + 1, len(budget), got, time.perf_counter() - began)


def doubtful(got: rate.Field, names, settled: float = SETTLED) -> dict:
    """
    Adjacent rungs whose ordering the run has not earned, and how far short each falls.

    **Adjacent in the fitted ranking**, because that is where an unresolved ordering actually
    matters: two rungs a hundred points apart are ordered whatever their LOS, and two neighbours
    are the pair a reader will compare.
    """
    ranked = sorted((one for one in names if one in got.names),
                    key=got.rating, reverse=True)
    out = {}
    for first, second in zip(ranked, ranked[1:]):
        los = max(got.los(first, second), got.los(second, first))
        if los < settled:
            out[(first, second)] = los
    return out


def refine(rungs, got: rate.Field, ledger: ledgermod.Ledger, budget: int, seed: int, size,
           settled: float = SETTLED, report=None) -> dict:
    """
    Spend a budget on the orderings still in doubt, and on their neighbours.

    A rung sits between two others, so settling where it belongs means playing it against both --
    pricing it against one neighbour alone moves it without saying which side of the other it
    landed on.
    """
    names = [one.name for one in rungs]
    unsure = doubtful(got, names, settled)
    if not unsure:
        return {}

    ranked = sorted((one for one in names if one in got.names), key=got.rating, reverse=True)
    at = {name: n for n, name in enumerate(ranked)}
    wanted: dict = {}
    for (first, second) in unsure:
        for one in (first, second):
            for step in (-1, 1):
                other = ranked[at[one] + step] if 0 <= at[one] + step < len(ranked) else None
                if other is not None and other != one:
                    key = tuple(sorted((one, other)))
                    wanted[key] = wanted.get(key, 0) + 1

    share = {key: weight / sum(wanted.values()) for key, weight in wanted.items()}
    return {key: max(int(budget * part), sizemod.FLOOR) for key, part in share.items()}


def grid(got: rate.Field, rungs) -> str:
    """
    The ratings as the grid they were measured on.

    A list sorted by rating answers "which is strongest"; the question here is what each skill is
    worth, which is a difference down a column, and how much that depends on the other skill,
    which is how the differences change across the rows.
    """
    # both axes in the order the field was built, which is the chain: reading down a column is
    # reading the skills in the order they are worth learning (§9.8)
    names = [one.name for one in rungs]
    discards, plays = [], []
    for one in names:
        thrown, played = one.split('+')
        if thrown not in discards:
            discards.append(thrown)
        if played not in plays:
            plays.append(played)

    width = max(len(one) for one in discards) + 2
    lines = [' ' * width + ''.join(f'{one:>15}' for one in plays)]
    for thrown in discards:
        row = f'{thrown:<{width}}'
        for played in plays:
            name = f'{thrown}+{played}'
            row += (f'{got.rating(name):>15.1f}' if name in got.names else f'{"--":>15}')
        lines.append(row)

    if len(plays) > 1:
        lines.append('')
        lines.append('what each play link is worth, by discard model (rating points):')
        steps = [f'{a} -> {b}' for a, b in zip(plays, plays[1:])]
        wide = max(len(one) for one in steps) + 2
        lines.append(' ' * wide + ''.join(f'{one:>15}' for one in discards))
        for step, (first, second) in zip(steps, zip(plays, plays[1:])):
            row = f'{step:<{wide}}'
            for thrown in discards:
                a, b = f'{thrown}+{first}', f'{thrown}+{second}'
                row += (f'{got.rating(b) - got.rating(a):>+15.1f}'
                        if a in got.names and b in got.names else f'{"--":>15}')
            lines.append(row)

    if len(discards) < 2:
        return '\n'.join(lines)

    lines.append('')
    lines.append('what each discard link is worth, by pegging model (rating points):')
    steps = [f'{a} -> {b}' for a, b in zip(discards, discards[1:])]
    wide = max(len(one) for one in steps) + 2
    lines.append(' ' * wide + ''.join(f'{one:>15}' for one in plays))
    for step, (first, second) in zip(steps, zip(discards, discards[1:])):
        # named for the pair, not the destination: a row labelled `d-show` beside a number that is
        # the gap *into* it reads as the rung's own rating
        row = f'{step:<{wide}}'
        for played in plays:
            a, b = f'{first}+{played}', f'{second}+{played}'
            row += (f'{got.rating(b) - got.rating(a):>+15.1f}'
                    if a in got.names and b in got.names else f'{"--":>15}')
        lines.append(row)
    return '\n'.join(lines)


def ordering(got: rate.Field, rungs, ledger: ledgermod.Ledger) -> str:
    """The ranking with the confidence in each step, which is what refinement is judged by."""
    ranked = sorted((one.name for one in rungs if one.name in got.names),
                    key=got.rating, reverse=True)
    lines = [f'{"rung":<26}{"rating":>9}{"LOS over next":>15}{"pairs":>9}']
    for at, name in enumerate(ranked):
        if at + 1 < len(ranked):
            other = ranked[at + 1]
            los = max(got.los(name, other), got.los(other, name))
            mark = '' if los >= SETTLED else '   <- unsettled'
            lines.append(f'{name:<26}{got.rating(name):>9.1f}{los:>15.3f}'
                         f'{ledger.pairs(name, other):>9}{mark}')
        else:
            lines.append(f'{name:<26}{got.rating(name):>9.1f}')
    return '\n'.join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument('--pairs', type=int, default=150_000, help='budget for the first pass')
    ap.add_argument('--refine', type=int, default=150_000, help='budget for the doubtful orderings')
    ap.add_argument('--rounds', type=int, default=3, help='refinement passes')
    ap.add_argument('--decisive', type=int, default=DECISIVE, help='calibration floor (§9.5)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--power', type=float, default=0.8, help='0 sizes for the expectation')
    ap.add_argument('--ledger', default=None, help='where to keep every pair played')
    ap.add_argument('--root', default=None)
    ap.add_argument('--focus', default='', help='comma-separated rungs whose pairwise orderings '
                                                'get a dedicated budget, however their LOS sits')
    ap.add_argument('--focus-pairs', type=int, default=0, help='pairs for each focused matchup')
    ap.add_argument('--only', default='', help='two rung names: play just that matchup, for a '
                                               'fan-out whose ledgers are merged afterwards')
    ap.add_argument('--merge', default='', help='comma-separated ledgers to fold in before fitting')
    ap.add_argument('--ranked', action='store_true',
                    help='rank every discard per hand rather than serving a swept table')
    ap.add_argument('--chain', action='store_true',
                    help="build S9.9's pegging chain between p-high and p-head")
    ap.add_argument('--discard', default='', help='restrict the field to one discard model, which '
                                                  'is how the pegging chain is measured (S9.9)')
    args = ap.parse_args(argv)

    size = STANDARD
    began = time.perf_counter()
    parts = fieldmod.Parts(size, args.root)
    rungs = fieldmod.crossed(size, parts=parts, served=not args.ranked, chain=args.chain)
    if args.discard:
        # the chain is a property of the play, so it is rated at one discard rather than crossed
        # with six: forty-eight rungs is 1,128 matchups, and the interaction the grid exists to
        # find is between the *ends* of the two chains, not the middle of this one (S9.9)
        rungs = [one for one in rungs if one.name.startswith(f'{args.discard}+')]
    print(f'{len(rungs)} rungs in {time.perf_counter() - began:.1f}s: {parts!r}', flush=True)
    if len(rungs) < 2:
        print('a field of one rung has nothing to rate', flush=True)
        return 1

    # zero is uniform play wherever uniform play is in the field (S9.4). A restricted field may
    # not hold it, and then zero is that field's own weakest rung -- which `crossed` returns
    # first, because it builds weakest first for exactly this reason
    anchor = ANCHOR if any(one.name == ANCHOR for one in rungs) else rungs[0].name
    if anchor != ANCHOR:
        print(f'anchored at {anchor}, since {ANCHOR} is not in this field', flush=True)

    ledger = ledgermod.Ledger(args.ledger)
    if ledger.total:
        print(f'resuming a ledger of {ledger.total:,} pairs over {len(ledger.rows)} matchups',
              flush=True)

    def note(at, total, series, took):
        print(f'  [{at:>3}/{total}] {series.first} vs {series.second}: '
              f'{series.pairs:>6} pairs, {series.split_rate:.0%} split, '
              f'{np.mean(series.scores):.3f} to first, {took:.0f}s', flush=True)

    if args.only:
        first, second = args.only.split(',')
        known = {one.name for one in rungs}
        missing = {first, second} - known
        if missing:
            print(f'no such rung: {", ".join(sorted(missing))}', flush=True)
            return 1
        # one matchup, and its calibration skipped: a fan-out is sized by the caller, and
        # re-calibrating here would spend the budget measuring what the first pass already knows.
        # Played in chunks so that a run measured in hours checkpoints rather than being all or
        # nothing, and so that its progress is readable while it runs
        began = time.perf_counter()
        done = 0
        while done < args.pairs:
            step = min(CHUNK, args.pairs - done)
            play(rungs, {(first, second): step}, ledger, args.seed, size, report=note)
            ledger.save()
            done += step
        print(f'{args.only}: {ledger.pairs(first, second):,} pairs total in '
              f'{(time.perf_counter() - began) / 60:.1f} min', flush=True)
        return 0

    began = time.perf_counter()
    seen = calibrate(rungs, args.seed, size, ledger=ledger, decisive=args.decisive)
    splits = [s for _, s in seen.values()]
    print(f'calibrated {len(seen)} matchups in {time.perf_counter() - began:.0f}s; '
          f'split rate {np.mean(splits):.2f} to {max(splits):.2f}, '
          f'edges {min(e for e, _ in seen.values()):.3f} to '
          f'{max(e for e, _ in seen.values()):.3f}', flush=True)

    ledger.save()
    print(f'  and kept: {ledger.total:,} pairs already in the ledger', flush=True)
    budget = sizemod.allocate(seen, args.pairs, power=args.power)
    print(f'{sum(budget.values()):,} pairs allocated, '
          f'{min(budget.values())} to {max(budget.values())} a matchup\n', flush=True)

    began = time.perf_counter()
    play(rungs, budget, ledger, args.seed, size, report=note)
    ledger.save()
    got = rate.fit(ledger.series(), anchor=anchor)
    print(f'\nfirst pass: {ledger.total:,} pairs in {(time.perf_counter() - began) / 60:.1f} min',
          flush=True)

    for round_at in range(args.rounds):
        unsure = doubtful(got, [one.name for one in rungs])
        if not unsure:
            print(f'\nevery adjacent ordering is settled at LOS {SETTLED}', flush=True)
            break
        print(f'\nrefinement {round_at + 1}: {len(unsure)} adjacent ordering(s) unsettled',
              flush=True)
        for (first, second), los in sorted(unsure.items(), key=lambda kv: kv[1]):
            print(f'   {first} / {second}: LOS {los:.3f}', flush=True)
        more = refine(rungs, got, ledger, args.refine // args.rounds, args.seed + round_at + 1,
                      size)
        if not more:
            break
        print(f'   spending {sum(more.values()):,} more pairs over {len(more)} matchups',
              flush=True)
        play(rungs, more, ledger, args.seed + round_at + 1, size, report=note)
        ledger.save()
        got = rate.fit(ledger.series(), anchor=anchor)

    if args.focus and args.focus_pairs:
        wanted = sorted(itertools.combinations(sorted(args.focus.split(',')), 2))
        known = {one.name for one in rungs}
        missing = {one for pair in wanted for one in pair} - known
        if missing:
            print(f'no such rung: {", ".join(sorted(missing))}', flush=True)
            return 1
        print(f'\nfocus: {args.focus_pairs:,} pairs on each of {len(wanted)} matchup(s) among '
              f'{args.focus}', flush=True)
        play(rungs, {pair: args.focus_pairs for pair in wanted}, ledger,
             args.seed + args.rounds + 1, size, report=note)
        ledger.save()
        got = rate.fit(ledger.series(), anchor=anchor)

    for path in (one for one in args.merge.split(',') if one):
        other = ledgermod.Ledger(path)
        ledger.merge(other)
        print(f'merged {other.total:,} pairs from {path}', flush=True)
    if args.merge:
        ledger.save()
        got = rate.fit(ledger.series(), anchor=anchor)

    print(f'\n{ledger.total:,} pairs over {len(ledger.rows)} matchups'
          + (f', kept at {ledger.path}' if ledger.path else '') + '\n', flush=True)
    print(grid(got, rungs), flush=True)
    print('', flush=True)
    print(ordering(got, rungs, ledger), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
