"""
Per-player game records (DESIGN.md §12.6).

`--profile <name>` gives a player a folder under `resources/game_logs/` that accumulates every
game they finish, so a later analyzer can look for patterns across a season of play rather than
inside one game.

    resources/game_logs/gui_user_profile_<name>/
        profile.json          identity, and the running totals
        games.jsonl           one line per game: outcome, seed, and the regret seen at the time
        games/game_0007.npy   that game's hands in §11.5's format, plus a .json sidecar

**What is stored is hands, not mistakes.** A mistake is a statement about a *policy*: it is the
gap between what was played and what the current model would have played. Freezing that at play
time would leave a catalogue that quietly rots as the model improves, and a "mistake" from six
weeks ago would then mean something different from one recorded today. §11.5's rows store the
decisions instead, and `session.replay` re-prices them against whatever model is loaded — so the
analyzer re-derives mistakes on demand and every game in the profile is judged by one standard.

The regret measured while playing *is* recorded on the game's line, because it is what the
player was actually shown, but it is tagged with the model that produced it and is secondary to
the replay.

One game per part file, which is also §11.5's advice for corpora of this shape: parts compress
and load independently, and a crashed session cannot corrupt the games that came before it.
"""
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from version_3.src.core import tables
from version_3.src.game import log as log_module
from version_3.src.gui import session as session_module
from version_3.src.gui.review import MoveKind, Severity

GAME_LOGS = tables.RESOURCES / 'game_logs'

#: the naming the CLI promises
PREFIX = 'gui_user_profile_'


def slug(name: str) -> str:
    """
    A profile name reduced to something safe to put in a path.

    Rejecting rather than mangling: a name that slugs to nothing would silently share a folder
    with every other such name, which is the one failure that loses somebody else's games.
    """
    cleaned = re.sub(r'[^a-z0-9_-]+', '_', str(name).strip().lower()).strip('_')
    if not cleaned:
        raise ValueError(f'{name!r} has no characters usable in a folder name')
    return cleaned


@dataclass
class GameRecord:
    """One finished game, as it goes onto `games.jsonl`."""
    index: int
    played_at: str
    seed: int
    opponent: str
    human_seat: int
    human_dealt_first: bool
    winner_is_human: bool
    scores: tuple
    hands: int
    skunk: bool
    double_skunk: bool
    #: regret as measured while playing, against `model`; re-derive from the log for anything
    #: that has to be comparable across models
    model: str = ''
    discard_regret: float = 0.0
    pegging_regret: float = 0.0
    mistakes: int = 0
    log: str = ''


@dataclass
class Profile:
    """A player's folder of games."""
    name: str
    directory: Path
    games: list = field(default_factory=list)

    @classmethod
    def open(cls, name: str) -> 'Profile':
        directory = GAME_LOGS / f'{PREFIX}{slug(name)}'
        (directory / 'games').mkdir(parents=True, exist_ok=True)
        profile = cls(name=name, directory=directory)
        profile.games = profile.load_games()
        if not (directory / 'profile.json').exists():
            profile._write_profile(created=True)
        return profile

    # ------------------------------------------------------------------ reading

    @property
    def games_file(self) -> Path:
        return self.directory / 'games.jsonl'

    def load_games(self) -> list:
        """Every game recorded so far. Skips malformed lines rather than refusing to open."""
        if not self.games_file.exists():
            return []
        games = []
        for line in self.games_file.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                games.append(json.loads(line))
            except json.JSONDecodeError:
                continue          # a half-written line from a killed session
        return games

    def summary(self) -> dict:
        """
        The running totals, split by who held the first deal.

        Blending the two halves would let the first deal — worth about eleven points of win rate
        (§11.2.1) — read as skill, which is exactly what a player tracking their own progress
        must not be shown.
        """
        games = self.games
        played = len(games)
        won = sum(1 for game in games if game['winner_is_human'])
        dealt = [game for game in games if game['human_dealt_first']]
        received = [game for game in games if not game['human_dealt_first']]

        def rate(subset):
            if not subset:
                return None
            return sum(1 for game in subset if game['winner_is_human']) / len(subset)

        hands = sum(game['hands'] for game in games) or 1
        return {
            'games': played,
            'won': won,
            'win_rate': (won / played) if played else None,
            'win_rate_with_first_deal': rate(dealt),
            'win_rate_without_first_deal': rate(received),
            'games_with_first_deal': len(dealt),
            'skunks_for': sum(1 for g in games if g['winner_is_human'] and g['skunk']),
            'skunks_against': sum(1 for g in games if not g['winner_is_human'] and g['skunk']),
            'regret_per_hand': sum(g['discard_regret'] + g['pegging_regret']
                                   for g in games) / hands,
            'discard_regret_per_hand': sum(g['discard_regret'] for g in games) / hands,
            'pegging_regret_per_hand': sum(g['pegging_regret'] for g in games) / hands,
            'mistakes_per_hand': sum(g['mistakes'] for g in games) / hands,
        }

    def describe(self) -> str:
        totals = self.summary()
        if not totals['games']:
            return f'profile {self.name}: no games recorded yet'

        def percent(value):
            return '—' if value is None else f'{100 * value:.0f}%'

        return '\n'.join([
            f'profile {self.name}: {totals["games"]} games, '
            f'{percent(totals["win_rate"])} won',
            f'  with the first deal {percent(totals["win_rate_with_first_deal"])}   '
            f'without it {percent(totals["win_rate_without_first_deal"])}',
            f'  gave up {totals["regret_per_hand"]:.2f} points a hand '
            f'({totals["discard_regret_per_hand"]:.2f} discards, '
            f'{totals["pegging_regret_per_hand"]:.2f} pegging)',
        ])

    # ------------------------------------------------------------------ writing

    def new_log(self, opponent: str, seed: int, model: str = '') -> log_module.GameLog:
        """A log for the game about to be played."""
        return log_module.GameLog(log_module.LogHeader(
            players=(f'{self.name} (you)', opponent), seed=int(seed),
            notes=f'gui profile {self.name}; model {model}'))

    def record(self, result, review, game_log, *, seed: int, human_seat: int,
               first_dealer: int, opponent: str, model: str = '') -> GameRecord:
        """
        Store a finished game: its hands as a part file, its outcome as a line.

        Returns the record so a caller can show it; it is on disk before this returns, so a
        session that dies afterwards still leaves the game behind.
        """
        index = len(self.games) + 1
        path = self.directory / 'games' / f'game_{index:04d}.npy'
        game_log.save(path)

        record = GameRecord(
            index=index,
            played_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
            seed=int(seed),
            opponent=opponent,
            human_seat=int(human_seat),
            human_dealt_first=bool(first_dealer == human_seat),
            winner_is_human=bool(result.winner == human_seat),
            scores=[int(v) for v in result.scores],
            hands=len(result.hands),
            skunk=bool(result.skunk),
            double_skunk=bool(result.double_skunk),
            model=model,
            discard_regret=round(review.counted_regret(human_seat, MoveKind.DISCARD), 4),
            pegging_regret=round(review.counted_regret(human_seat, MoveKind.PLAY), 4),
            mistakes=sum(1 for move in review.for_seat(human_seat)
                         if move.severity is not Severity.FINE),
            log=str(path.relative_to(self.directory)),
        )

        with self.games_file.open('a') as handle:
            handle.write(json.dumps(asdict(record), sort_keys=True) + '\n')
        self.games.append(json.loads(json.dumps(asdict(record))))
        self._write_profile()
        return record

    def _write_profile(self, created: bool = False) -> None:
        path = self.directory / 'profile.json'
        existing = {}
        if path.exists():
            try:
                existing = json.loads(path.read_text())
            except json.JSONDecodeError:
                existing = {}
        payload = {
            'name': self.name,
            'slug': slug(self.name),
            'created': existing.get('created', time.strftime('%Y-%m-%dT%H:%M:%S')),
            'updated': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'summary': self.summary(),
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True))


    # ------------------------------------------------------------------ analysis

    def replay(self, advisors, games: int = None):
        """
        Re-price every recorded game against the *current* model (§12.6).

        This is the analyzer's foundation, and the reason the profile stores hands rather than
        regrets: the same games can be judged again whenever the model changes, and the whole
        history stays comparable instead of being a mix of verdicts from different policies.

        Yields `(game record, mistakes by that player)`. The seat matters — a log holds both
        sides — so each game's line carries the seat its owner played, which is what keeps the
        opponent's errors out of somebody's record.
        """
        for record in self.games[:games]:
            path = self.directory / record['log']
            if not path.exists():
                continue
            rows, _ = log_module.load(path)
            found = session_module.worst_moves(rows, advisors, limit=10**6,
                                               seat=record['human_seat'])
            yield record, [move for move, _ in found]

    def weakest_spots(self, advisors, games: int = None) -> dict:
        """
        Where a player loses points, pooled over their games.

        Deliberately coarse: per hand, split by decision type and by how the hand was held. With
        a season of games behind it this is the question the catalogue inside one game cannot
        answer — whether the leak is in discards or in pegging, and whether it is worse with the
        crib or without it.
        """
        totals = {}
        hands = 0
        for record, mistakes in self.replay(advisors, games):
            hands += record['hands']
            for move in mistakes:
                if move.snapshot is None:
                    continue
                # the role comes from the position itself, never from hand parity: deriving a
                # role rather than reading it is the mistake this project has made four times
                key = (move.kind.value,
                       'dealing' if move.snapshot.is_dealer else 'receiving')
                totals[key] = totals.get(key, 0.0) + move.regret
        return {'hands': hands,
                'per_hand': {f'{kind} while {role}': value / max(hands, 1)
                             for (kind, role), value in sorted(totals.items())}}


def list_profiles() -> list:
    """Every profile on disk, newest activity first."""
    if not GAME_LOGS.is_dir():
        return []
    found = []
    for directory in GAME_LOGS.iterdir():
        if directory.is_dir() and directory.name.startswith(PREFIX):
            found.append(directory.name[len(PREFIX):])
    return sorted(found)
