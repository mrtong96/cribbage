"""
A player's folder of games, and what they say about the player (DESIGN.md §4.6b; version_5 §13.7).

    runs/profiles/<slug>/
        games.jsonl           one line a game: outcome, seed, seat, what was shown at the time
        games/game_0001.json  that game's hands, in `game/log.py`'s format

**What is stored is hands, not mistakes.** A mistake is a statement about a policy, and the field
improves under the player -- a board reviewed today from the EV model may be reviewed next month
from a board model -- so a game is re-priced on demand and every game is judged by one standard.
What was shown at the time is written onto the game's line, as a record of the session, and nothing
reads it to answer a question about the player.

**The record is split on who held the first deal**, because blending the two lets the deal -- worth
real win rate -- read as skill, which a player tracking their own progress must not be shown.

**`estimate` is the early rating §4.6a defers until the lattice can be fed recorded play, and it
is two systems.** It re-prices every recorded decision and sums **every inaccuracy**, not only the
mistakes and blunders: the band decides what is worth telling a learner, and an error inside it is
still, on average, an error. Where the EV model answered, errors are points, summed over hands and
converted to rating points at §4.3k's exchange rate. Where a board model answered, the objective is
winning and an error *is* win probability, so it is summed per game as it was given up and needs no
exchange at all. The implied win rate is the first system's expected score less the second's
per-game loss. It is a proxy and says so: the exchange rate is loose, and the bot is the reference
rather than perfect play.
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import statistics
import time

import argparse

from version_6.src.game import log
from version_6.src.game.view import SIZES, Player
from version_6.src.gui.defaults import BOARDS, MODEL, RUNS
from version_6.src.gui.session import Session
from version_6.src.trainer.advise import Advisor
from version_6.src.trainer.review import POINTS, WIN
from version_6.src.trainer.session import review_game

ROOT = RUNS / 'profiles'

#: §4.3k: 0.0277 points a hand is about 2.8 rating points. Loose by its own account -- a flat-game
#: gap carried through a points exchange -- and the only conversion this project has measured
ELO_A_POINT_A_HAND = 2.8 / 0.0277

#: the bot's verdict on its own play, one entry per field, beside the profiles it calibrates
BASELINE = 'baseline.json'


def slug(name: str) -> str:
    """A name reduced to something safe in a path, refused rather than mangled to nothing."""
    cleaned = re.sub(r'[^a-z0-9_-]+', '_', str(name).strip().lower()).strip('_')
    if not cleaned:
        raise ValueError(f'{name!r} has no characters usable in a folder name')
    return cleaned


def expected(elo: float) -> float:
    """The expected score of a player `elo` rating points above the opponent."""
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def _given_up(reviews, unit: str) -> float:
    """Every inaccuracy in `unit` summed as `tally` counts it: a credit counts as zero."""
    return sum(one.charged() for one in reviews if one.erred and one.unit == unit)


def measure_baseline(field, other, size, games: int, seed: int = 0, worlds: int = 200,
                     on_game=None, board=None) -> dict:
    """
    The reviewer's verdict on the bot's own play: `games` self-play games, both seats reviewed.

    **The zero a player is measured from.** A review prices a lay by sampling, and what the bot
    gives up against itself is what the reviewing machinery charges for play it agrees with --
    sampling error that survives the reference, and the gap between the mixture the bot plays and
    the card it would most often lay. A player's estimate subtracts it, so the gap reported is the
    player's and not the instrument's. `field` and `other` are two fields over the same models, so
    neither seat's draws are the other's; `field` also answers the reviews.
    """
    advisor = Advisor(field, worlds=worlds)
    rates, losses = [], []
    for game in range(games):
        field.reseed(10 * (seed + game) + 1)
        other.reseed(10 * (seed + game) + 2)
        session = Session({Player.FIRST: field, Player.SECOND: other}, size, advisor=advisor,
                          seed=seed + game, board=board)
        session.play()
        hands = len(session.turns)
        for who in (Player.FIRST, Player.SECOND):
            mine = session.mine(who)
            rates.append(_given_up(mine, POINTS) / hands)
            losses.append(_given_up(mine, WIN))
        if on_game is not None:
            on_game(game, hands, rates[-2:], losses[-2:])
    n = len(rates)
    return {'model': field.name, 'points_a_hand': statistics.fmean(rates),
            'error': statistics.stdev(rates) / math.sqrt(n) if n >= 2 else None,
            'win_a_game': statistics.fmean(losses),
            'win_error': statistics.stdev(losses) / math.sqrt(n) if n >= 2 else None,
            'seat_games': n, 'worlds': worlds, 'seed': seed,
            'measured_at': time.strftime('%Y-%m-%d %H:%M:%S')}


def save_baseline(got: dict, root=None) -> pathlib.Path:
    """File `got` under its field's name, replacing that field's previous measurement only."""
    path = (ROOT if root is None else pathlib.Path(root)) / BASELINE
    path.parent.mkdir(parents=True, exist_ok=True)
    every = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    every[got['model']] = got
    path.write_text(json.dumps(every, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    return path


def read_baseline(model: str, root=None):
    """
    The baseline measured for exactly the field named `model`, or `None`.

    **Only an exact name is read.** A field's name carries how many board models it mounted, so
    each board the walk settles renames the field and retires the old measurement: a baseline
    from different models would calibrate against an instrument that is no longer the one used.
    """
    path = (ROOT if root is None else pathlib.Path(root)) / BASELINE
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8')).get(model)


class Profile:
    """One player's folder: the games, and readings of them."""

    def __init__(self, name: str, directory: pathlib.Path):
        self.name, self.directory = name, pathlib.Path(directory)
        self.entries = self._read()

    @classmethod
    def open(cls, name: str, root=None) -> 'Profile':
        directory = (ROOT if root is None else pathlib.Path(root)) / slug(name)
        (directory / 'games').mkdir(parents=True, exist_ok=True)
        return cls(name, directory)

    @property
    def games_file(self) -> pathlib.Path:
        return self.directory / 'games.jsonl'

    def _read(self) -> list:
        """Every game recorded, skipping a malformed line rather than refusing a whole season."""
        if not self.games_file.exists():
            return []
        out = []
        for line in self.games_file.read_text(encoding='utf-8').splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def record(self, session, who=Player.FIRST, opponent: str = '', model: str = '') -> dict:
        """
        Write one finished session's game for `who`, the session's person, and return its line.

        **The seat stored is the record's**, not the session's: a record's `FIRST` is whoever
        dealt first, so without it a replay would attribute the opponent's decisions to the
        profile's owner.
        """
        if session.record is None:
            raise ValueError('the session has not been played')
        index = len(self.entries) + 1
        path = log.save(session.record, self.directory / 'games' / f'game_{index:04d}.json')
        seat = Player.FIRST if session.first is who else Player.SECOND
        last = session.turns[-1].running
        mine = session.mine(who)
        points, win = _given_up(mine, POINTS), _given_up(mine, WIN)
        entry = {'index': index, 'played_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                 'seed': session.seed, 'opponent': opponent, 'model': model,
                 'seat': seat.name, 'dealt_first': session.first is who,
                 'won': session.winner is who, 'scores': [last[who], last[who.other]],
                 'hands': len(session.turns), 'log': str(path.relative_to(self.directory)),
                 'shown': {'points': points, 'win': win,
                           'inaccuracies': sum(1 for one in mine if one.erred),
                           'mistakes': sum(1 for one in mine if one.severity == 'mistake'),
                           'blunders': sum(1 for one in mine if one.severity == 'blunder'),
                           'priced': len(mine)}}
        with self.games_file.open('a', encoding='utf-8') as out:
            out.write(json.dumps(entry) + '\n')
        self.entries.append(entry)
        return entry

    def game(self, entry):
        return log.load(self.directory / entry['log'])

    def describe(self) -> str:
        """The record so far, split by who held the first deal."""
        got = self.entries
        if not got:
            return f'profile {self.name}: no games recorded yet'

        def rate(subset):
            return '--' if not subset else (f'{sum(one["won"] for one in subset)}-'
                                            f'{sum(not one["won"] for one in subset)}')
        dealt = [one for one in got if one['dealt_first']]
        other = [one for one in got if not one['dealt_first']]
        hands = sum(one['hands'] for one in got)
        return (f'profile {self.name}: {len(got)} game(s), {rate(got)} won-lost, {hands} hands\n'
                f'  dealing first {rate(dealt)}; not dealing first {rate(other)}')

    def estimate(self, advisor) -> dict:
        """
        Re-price every recorded game under `advisor` and read the two systems off it.

        Points: the gap a hand where the EV model answered, its standard error across games
        (`None` below two), and the rating gap it converts to. Win rate: the win probability given
        up a game where a board model answered, with its own standard error. Then the win rate the
        two imply together, and the win rate actually observed.
        """
        rates, losses, points, win, hands = [], [], 0.0, 0.0, 0
        priced = unpriced = at_boards = 0
        for entry in self.entries:
            record = self.game(entry)
            got = review_game(record, advisor, players={Player[entry['seat']]})
            reviews = got.reviews()
            here, lost = _given_up(reviews, POINTS), _given_up(reviews, WIN)
            points, win, hands = points + here, win + lost, hands + record.length
            priced += len(reviews)
            at_boards += sum(1 for one in reviews if one.unit == WIN)
            unpriced += sum(1 for one in got.decisions if not one.priced and not one.forced)
            rates.append(here / record.length)
            losses.append(lost)
        n = len(rates)

        def spread(values):
            return statistics.stdev(values) / math.sqrt(n) if n >= 2 else None
        gap = points / hands if hands else math.nan
        elo = -gap * ELO_A_POINT_A_HAND
        per_game = win / n if n else math.nan
        error, lost_error = spread(rates), spread(losses)
        won = sum(one['won'] for one in self.entries)
        base = read_baseline(advisor.field.name, self.directory.parent)
        if base is not None:
            #: the player's gap is measured from the bot's own, and the errors of both carry
            gap -= base['points_a_hand']
            per_game -= base['win_a_game']
            elo = -gap * ELO_A_POINT_A_HAND
            if error is not None and base['error'] is not None:
                error = math.hypot(error, base['error'])
            if lost_error is not None and base['win_error'] is not None:
                lost_error = math.hypot(lost_error, base['win_error'])
        return {'games': n, 'hands': hands, 'priced': priced, 'unpriced': unpriced,
                'at_boards': at_boards, 'points_a_hand': gap, 'error': error, 'elo': elo,
                'elo_error': None if error is None else error * ELO_A_POINT_A_HAND,
                'win_a_game': per_game, 'win_error': lost_error, 'baseline': base,
                'implied': min(1.0, max(0.0, expected(elo) - (per_game if n else 0.0))),
                'observed': won / n if n else math.nan,
                'observed_error': math.sqrt(max(won * (n - won), 1) / n ** 3) if n else math.nan}

    @staticmethod
    def phrase(got: dict) -> str:
        """An estimate as sentences, each number beside what it rests on."""
        if not got['games']:
            return 'no games to estimate from'

        def pm(value, fmt):
            return '' if value is None else f' +/- {value:{fmt}}'
        lost = None if got['win_error'] is None else 100 * got['win_error']
        lines = [
            f'over {got["games"]} game(s), {got["hands"]} hands and {got["priced"]} priced '
            f'decisions:',
            f'  points, where the EV model answers: {got["points_a_hand"]:.2f}'
            f'{pm(got["error"], ".2f")} a hand given up to the bot, about {got["elo"]:+.0f}'
            f'{pm(got["elo_error"], ".0f")} rating points at DESIGN.md §4.3k\'s exchange rate',
            f'  win rate, where a board model answers ({got["at_boards"]} decision(s)): '
            f'{100 * got["win_a_game"]:.2f}%{pm(lost, ".2f")} of a win given up a game',
            f'  together: an expected win rate of {100 * got["implied"]:.0f}% against the bot',
            f'  observed: {100 * got["observed"]:.0f}% +/- {100 * got["observed_error"]:.0f}% '
            f'won, which the cards dominate until there are a hundred games or so']
        base = got.get('baseline')
        if base is None:
            lines.append('  uncalibrated: no baseline is recorded for this field, so the bot\'s own '
                         'verdict on itself is in the numbers -- `python -m '
                         'version_6.src.gui.profile baseline` measures it')
        else:
            lines.append(f'  calibrated: the bot gives up {base["points_a_hand"]:.3f}'
                         f'{pm(base["error"], ".3f")} a hand against itself under the same '
                         f'review ({base["seat_games"]} seat-games), already subtracted above')
        if got['unpriced']:
            lines.append(f'  {got["unpriced"]} decision(s) could not be priced and are not in it')
        if got['error'] is None:
            lines.append('  one game gives no error bar: the rate varies a lot from game to game')
        return '\n'.join(lines)


def main(argv=None) -> int:
    ask = argparse.ArgumentParser(description='measure the bot against itself, to calibrate '
                                  'every profile\'s estimate under one field')
    ask.add_argument('what', choices=['baseline'])
    ask.add_argument('--size', choices=sorted(SIZES), default='standard')
    ask.add_argument('--model', default=str(MODEL))
    ask.add_argument('--boards', default=str(BOARDS))
    ask.add_argument('--games', type=int, default=20)
    ask.add_argument('--seed', type=int, default=900)
    ask.add_argument('--worlds', type=int, default=200)
    got = ask.parse_args(argv)
    from version_6.src.bot import field as fieldmod
    size = SIZES[got.size]
    one, two = (fieldmod.open_field(got.model, size, got.boards) for _ in range(2))

    def said(game, hands, rates, losses):
        print(f'game {game}: {hands} hands, seat rates {rates[0]:+.3f} {rates[1]:+.3f} pts a hand,'
              f' W {losses[0]:+.4f} {losses[1]:+.4f}', flush=True)
    measured = measure_baseline(one, two, size, got.games, got.seed, got.worlds, on_game=said)
    print(json.dumps(measured, indent=1))
    print(f'written to {save_baseline(measured)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
