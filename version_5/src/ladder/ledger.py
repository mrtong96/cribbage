"""
Every pair a field has played, kept so a rating can be re-derived rather than re-earned (§9.3).
"""
import json
import pathlib

from version_5.src.ladder import rate


class Ledger:
    """
    Every pair this field has played, by matchup.

    **Scores rather than tallies**, because §9.3's weighting needs each series' empirical variance
    and a tally cannot supply it -- and because a stored tally cannot be extended without knowing
    which games produced it.
    """

    def __init__(self, path=None):
        self.path = None if path is None else pathlib.Path(path)
        #: `(first, second) -> {'seed': first seed used, 'scores': [...]}`
        self.rows: dict = {}
        if self.path is not None and self.path.exists():
            self.load()

    def key(self, first: str, second: str) -> tuple:
        """
        Matchups are unordered; the stored orientation is whichever was played first.

        A matchup not yet stored keeps the orientation it was *played* in, so that a first add
        needs no flip. Returning the reverse here instead leaves the row labelled one way round
        and filled with the other seat's scores, which is invisible in a long series and fatal
        in a short one.
        """
        return (second, first) if (second, first) in self.rows else (first, second)

    def add(self, series, seed: int) -> None:
        got = self.key(series.first, series.second)
        scores = list(series.scores)
        if got != (series.first, series.second):
            # stored the other way round, so the scores are the other seat's share
            scores = [1.0 - one for one in scores]
        row = self.rows.setdefault(got, {'seed': seed, 'scores': []})
        row['scores'].extend(scores)

    def next_seed(self, first: str, second: str, fallback: int) -> int:
        """
        Where an extension of this matchup should start.

        `play_series` walks consecutive seeds, so continuing past what has been played is what
        keeps an extension from replaying games the ledger already holds.
        """
        got = self.rows.get(self.key(first, second))
        return fallback if got is None else got['seed'] + len(got['scores'])

    def pairs(self, first: str, second: str) -> int:
        got = self.rows.get(self.key(first, second))
        return 0 if got is None else len(got['scores'])

    def merge(self, other: 'Ledger') -> None:
        """
        Fold another ledger's pairs into this one, matchup by matchup.

        What makes this safe is that a matchup's seeds are disjoint by construction: a fan-out
        gives each process its own matchup, so two ledgers never hold different games under the
        same seed. Merging two runs of the *same* matchup would double-count games, so the seeds
        are checked rather than trusted.
        """
        for (first, second), row in sorted(other.rows.items()):
            mine = self.rows.get(self.key(first, second))
            if mine is not None and mine['seed'] == row['seed']:
                raise ValueError(f'{first} vs {second} appears in both ledgers from seed '
                                 f'{row["seed"]}, so merging would count those games twice')
            self.add(rate.Series(first, second, tuple(row['scores'])), row['seed'])

    def series(self) -> list:
        return [rate.Series(first, second, tuple(row['scores']))
                for (first, second), row in sorted(self.rows.items())]

    @property
    def total(self) -> int:
        return sum(len(row['scores']) for row in self.rows.values())

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('w') as handle:
            for (first, second), row in sorted(self.rows.items()):
                handle.write(json.dumps({'first': first, 'second': second,
                                         'seed': row['seed'], 'scores': row['scores']}) + '\n')

    def load(self) -> None:
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            got = json.loads(line)
            self.rows[(got['first'], got['second'])] = {'seed': got['seed'],
                                                        'scores': list(got['scores'])}
