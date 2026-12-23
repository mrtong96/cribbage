"""
A player's folder of games (DESIGN.md §13.7).

    resources/profiles/<slug>/
        profile.json          identity, and the running totals
        games.jsonl           one line a game: outcome, seed, and what was shown at the time
        games/game_0001.json  that game's hands, in `game.log`'s format

**What is stored is hands, not mistakes**, and version_5 needs that rule more than version_3 did.
A mistake is a statement about a *policy* -- the gap between what was played and what the model
would have played -- so freezing one at play time leaves a catalogue that rots as the model
improves. Here the model improves continuously: a board reviewed today from §5.2's fallback may be
reviewed next month from a solved policy, and the same hand will be worth a different number. So
the games are re-priced on demand and every one of them is judged by one standard.

The verdicts *are* written onto the game's line, because they are what the player was actually
shown and a record of a session should say what happened in it. They carry the model that produced
them (§6.7) and are secondary to the replay by construction: nothing reads them to answer a
question about the player's play.

**The running totals split on who held the first deal.** Blending them lets the deal -- worth real
win rate -- read as skill, which is the one thing a player tracking their own progress must not be
shown.
"""
from __future__ import annotations

import json
import pathlib
import re
import time
from dataclasses import asdict, dataclass, field

from version_5.src.game import log as logmod
from version_5.src.rules.seats import Player
from version_5.src.store import artifact
from version_5.src.trainer.review import totals

#: where profiles live, beside the other artifacts
PROFILES = 'profiles'


def root_for(root=None) -> pathlib.Path:
    return (artifact.RESOURCES if root is None else pathlib.Path(root)) / PROFILES


def slug(name: str) -> str:
    """
    A name reduced to something safe in a path.

    **Rejecting rather than mangling.** A name that reduced to nothing would share a folder with
    every other such name, and the failure is somebody else's games appearing in your record.
    """
    cleaned = re.sub(r'[^a-z0-9_-]+', '_', str(name).strip().lower()).strip('_')
    if not cleaned:
        raise ValueError(f'{name!r} has no characters usable in a folder name')
    return cleaned


@dataclass(frozen=True, slots=True)
class Entry:
    """One finished game, as it goes onto `games.jsonl`."""

    index: int
    played_at: str
    seed: int | None
    opponent: str
    #: which `Player` the person held. A log holds both sides, so without this a replay would
    #: attribute the opponent's decisions to the profile's owner (§4.3)
    seat: str
    dealt_first: bool
    won: bool
    scores: dict
    hands: int
    log: str
    #: what was shown at the time, and the model that said it (§6.7). Re-derive from the log for
    #: anything that has to be comparable across models
    model: str = ''
    win_given_up: float = 0.0
    points_given_up: float = 0.0
    #: how many of the priced decisions the win column reached (§12.8)
    reached: int = 0
    priced: int = 0
    mistakes: int = 0


@dataclass
class Profile:
    """One player's folder."""

    name: str
    directory: pathlib.Path
    entries: list = field(default_factory=list)

    @classmethod
    def open(cls, name: str, root=None) -> 'Profile':
        directory = root_for(root) / slug(name)
        (directory / 'games').mkdir(parents=True, exist_ok=True)
        got = cls(name=name, directory=directory)
        got.entries = got._read()
        got._write_profile()
        return got

    # --- reading -----------------------------------------------------------------------------

    @property
    def games_file(self) -> pathlib.Path:
        return self.directory / 'games.jsonl'

    def _read(self) -> list:
        """
        Every game recorded so far, skipping malformed lines rather than refusing to open.

        A session killed mid-write leaves a half line, and losing a season of games to it would be
        a worse failure than losing the one game that was being written.
        """
        if not self.games_file.exists():
            return []
        out = []
        for line in self.games_file.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def game(self, entry) -> logmod.GameRecord:
        """The hands of one recorded game, back off disk."""
        return logmod.load(self.directory / entry['log'])

    def summary(self) -> dict:
        """The running totals, split by who held the first deal."""
        got = self.entries
        played = len(got)
        hands = sum(one['hands'] for one in got)
        dealt = [one for one in got if one['dealt_first']]
        received = [one for one in got if not one['dealt_first']]

        def rate(subset):
            return (sum(1 for one in subset if one['won']) / len(subset)) if subset else None

        return {
            'games': played,
            'won': sum(1 for one in got if one['won']),
            'hands': hands,
            'win_rate': (sum(1 for one in got if one['won']) / played) if played else None,
            'win_rate_with_first_deal': rate(dealt),
            'win_rate_without_first_deal': rate(received),
            'games_with_first_deal': len(dealt),
            'points_given_up_a_hand': (
                sum(one['points_given_up'] for one in got) / hands) if hands else None,
            'mistakes_a_hand': (
                sum(one['mistakes'] for one in got) / hands) if hands else None,
        }

    def describe(self) -> str:
        got = self.summary()
        if not got['games']:
            return f'profile {self.name}: no games recorded yet'

        def percent(value):
            return '--' if value is None else f'{100 * value:.0f}%'

        return '\n'.join([
            f'profile {self.name}: {got["games"]} games, {percent(got["win_rate"])} won',
            f'  with the first deal {percent(got["win_rate_with_first_deal"])}   '
            f'without it {percent(got["win_rate_without_first_deal"])}',
            f'  gave up {got["points_given_up_a_hand"]:.2f} points a hand, '
            f'{got["mistakes_a_hand"]:.2f} reportable decisions a hand',
        ])

    # --- writing -----------------------------------------------------------------------------

    def record(self, session, who: Player = Player.FIRST, model: str = '',
               opponent: str = '') -> Entry:
        """
        Store a finished game: its hands as a file, its outcome as a line.

        **The hands are on disk before the line is**, so a crash between the two leaves a game
        that can be replayed and not counted, rather than a line pointing at nothing.
        """
        record = session.record
        if record is None:
            raise ValueError('this session has not been played, so there is no game to record')

        index = len(self.entries) + 1
        where = self.directory / 'games' / f'game_{index:04d}.json'
        logmod.save(record, where)

        mine = [one for turn in session.turns for one in turn.reviews.get(who, ())]
        win, points, reached = totals(mine)
        entry = Entry(
            index=index,
            played_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
            seed=record.seed,
            opponent=opponent or session.name_of(who.other),
            seat=who.value,
            dealt_first=record.first_dealer is who,
            won=record.winner is who,
            scores={p.value: int(s) for p, s in record.scores.items()},
            hands=record.length,
            log=str(where.relative_to(self.directory)),
            model=model,
            win_given_up=round(float(win), 6),
            points_given_up=round(float(points), 4),
            reached=reached,
            priced=len(mine),
            mistakes=sum(1 for one in mine if one.reportable()),
        )
        with self.games_file.open('a') as handle:
            handle.write(json.dumps(asdict(entry), sort_keys=True) + '\n')
        self.entries.append(json.loads(json.dumps(asdict(entry))))
        self._write_profile()
        return entry

    def _write_profile(self) -> None:
        path = self.directory / 'profile.json'
        existing = {}
        if path.exists():
            try:
                existing = json.loads(path.read_text())
            except json.JSONDecodeError:
                existing = {}
        now = time.strftime('%Y-%m-%dT%H:%M:%S')
        path.write_text(json.dumps({
            'name': self.name,
            'slug': slug(self.name),
            'created': existing.get('created', now),
            'updated': now,
            'summary': self.summary(),
        }, indent=2, sort_keys=True))

    # --- analysis ----------------------------------------------------------------------------

    def review(self, advisor_for, games: int = None):
        """
        Re-price every recorded game against the **current** model, one game at a time.

        This is what the profile stores hands for. Yields `(entry, reviewed session)` using the
        same `trainer.session.review_game` a post-game screen uses, so a game replayed from a
        season ago and one replayed from this afternoon are priced by one code path.

        The seat travels on the entry, so the owner's decisions are reviewed and the opponent's
        are not -- deriving it from hand parity is §4.3's bug and this is where it would bite.
        """
        from version_5.src.trainer.session import review_game

        for entry in self.entries[:games]:
            where = self.directory / entry['log']
            if not where.exists():
                continue
            yield entry, review_game(logmod.load(where), advisor_for,
                                     seat=Player(entry['seat']))

    def leaks(self, advisor_for, games: int = None) -> dict:
        """
        Where this player loses, pooled over their games and split by the role they held.

        Deliberately coarse. Inside one game the catalogue is noise; over a season the question
        that can actually be answered is whether the leak is in the discard or the play, and
        whether it is worse with the crib or without it.
        """
        totals_by, hands = {}, 0
        for entry, session in self.review(advisor_for, games):
            hands += entry['hands']
            for hand in session.hands:
                # the role is read off the hand that was played, never derived from its parity
                role = 'dealing' if hand.dealer is Player(entry['seat']) else 'receiving'
                for one in hand.reviews:
                    if one.reportable():
                        key = f'{one.kind} while {role}'
                        totals_by[key] = totals_by.get(key, 0.0) + one.given_up()
        return {'hands': hands,
                'per_hand': {key: value / max(hands, 1)
                             for key, value in sorted(totals_by.items())}}

    def __repr__(self) -> str:
        return f'<profile {self.name!r}: {len(self.entries)} game(s)>'


def list_profiles(root=None) -> list:
    """Every profile on disk, by name."""
    where = root_for(root)
    if not where.is_dir():
        return []
    return sorted(one.name for one in where.iterdir() if one.is_dir())
