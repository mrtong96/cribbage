"""
The stdlib renderer (DESIGN.md §4.6b; version_5 §13.3, §13.11).

Enough to play and spectate without a window, which makes it the renderer that is always available
and the one a bug report can be reproduced in. It holds no game state: every question comes from
`gui.session.Session`, which gets them from the driver.

**Hints are off by default.** A trainer that prints the answer beside every choice is a copying
exercise; the review after each hand is the part that teaches.

**Facing the model is what keeps the play priceable.** A lay is priced against the model's belief
about its opponent's cards, so the opponent offered by default is the served field itself.

    python -m version_6.src.gui.terminal                # a game against the field, reviewed
    python -m version_6.src.gui.terminal spectate       # the field against the EV model
    python -m version_6.src.gui.terminal drill --hands 20 --role pone   # hands from nil-nil
    python -m version_6.src.gui.terminal --no-advice    # rules only, no model loaded
    python -m version_6.src.gui.terminal --seed 7       # replay a game: same cards, same bot
    python -m version_6.src.gui.terminal --profile me   # record each game under a name
    python -m version_6.src.gui.terminal report --profile me   # re-price them all: a rating
"""
from __future__ import annotations

import argparse
import secrets
import sys

from version_6.src.bot import field
from version_6.src.game.view import SIZES, Player, Seat
from version_6.src.gui.drill import Drill
from version_6.src.gui.human import Human, shown
from version_6.src.gui.phrasing import (NAMES, describe, show_board, show_cards, show_posterior,
                                        show_turn)
from version_6.src.gui.defaults import BOARDS, MODEL
from version_6.src.gui.profile import Profile
from version_6.src.gui.session import Session
from version_6.src.trainer.advise import Advisor
from version_6.src.trainer.session import worst




def asker(size, hints=None, out=None, read=input, score=None):
    """
    An `ask` for `Human`, bound to a terminal. `hints(state)` returns lines, or is `None`.

    `score()` is the live score by person, the session's, so the line a person reads before each
    decision includes what the play has pegged so far. A `PlayerState`'s own `scores` is the board
    the hand *started* from -- what the models read -- and would sit still through the whole play.
    """
    out = sys.stdout if out is None else out

    def ask(kind, state, last):
        if last:
            print(f'  -- {last}', file=out)
        role = 'dealer' if state.seat is Seat.DEALER else 'pone'
        if score is None:
            standing = f'board {show_board(state.scores)}'
        else:
            now = score()
            standing = ', '.join(f'{NAMES[who]} {now[who]}' for who in (Player.FIRST,
                                                                          Player.SECOND))
        print(f'\n  you are the {role}; {standing}', file=out)
        if kind == 'discard':
            print(f'  your six: {show_cards(shown(state), size, numbered=True)}', file=out)
            prompt = f'  throw {size.thrown} to the crib: '
        else:
            print(f'  cut {show_cards((state.starter,), size)}; count {state.total}, '
                  f'laid {show_cards(state.gone, size) or "nothing"}', file=out)
            print(f'  your hand: {show_cards(shown(state), size, numbered=True)}', file=out)
            prompt = '  lay: '
        if hints is not None:
            for line in hints(state):
                print(f'  hint: {line}', file=out)
        print(prompt, end='', file=out, flush=True)
        return read()
    return ask


def mover(size, out, names):
    """`on_move` for a session: the opponent's moves as they happen. A person's own are known."""
    def on_move(who, state, action):
        if who is Player.FIRST and names is NAMES:
            return
        if state.starter is None:
            print(f'  {names.get(who, who.name)} threw two to the crib', file=out)
        else:
            print(f'  {names.get(who, who.name)} lays {show_cards((action,), size)} '
                  f'(count was {state.total})', file=out)
    return on_move


def passer(out, names):
    """`on_pass` for a session: every go, the person's own included, since nobody is asked."""
    def on_pass(who, count):
        print(f'  {names.get(who, who.name)} cannot play: go (count {count})', file=out)
    return on_pass


def play(size, opponent, advisor=None, seed: int = 0, out=None, read=input, you=None,
         first=Player.FIRST, board=None, hints=None) -> Session:
    """One game, the person in `Player.FIRST`, reviewed as it goes."""
    out = sys.stdout if out is None else out
    live = []
    you = Human(asker(size, hints, out, read, lambda: live[0].score())) if you is None else you
    got = Session({Player.FIRST: you, Player.SECOND: opponent}, size, advisor=advisor,
                  seed=seed, first=first, board=board, watching=Player.FIRST, names=NAMES,
                  on_move=mover(size, out, NAMES), on_pass=passer(out, NAMES),
                  on_hand=lambda turn: print('\n' + show_turn(turn, size, NAMES.get), file=out))
    live.append(got)
    got.play()
    print('\n' + got.summary(Player.FIRST), file=out)
    _worst(got.mine(Player.FIRST), size, advisor, out)
    return got


def _worst(reviews, size, advisor, out) -> None:
    """The worst decisions, each lay with what the model believed the bot was holding."""
    for one in worst(reviews):
        print('  ' + describe(one, size), file=out)
        if advisor is not None and one.kind == 'lay':
            words = show_posterior(advisor.posterior(one), size, indent='      ')
            if words:
                print(words, file=out)


def drill(size, opponent, advisor=None, seed: int = 0, out=None, read=input, you=None,
          hands: int = None, role: str = 'alternate') -> Drill:
    """
    Hands from nil-nil that never finish a game, the role said before each deal. The tally is
    what was given up a hand, never a score, which would put the board back.
    """
    out = sys.stdout if out is None else out
    live = []
    you = Human(asker(size, None, out, read, lambda: live[0].score())) if you is None else you

    def done(turn):
        print('\n' + show_turn(turn, size, NAMES.get), file=out)
        print(f'\nnext hand: you are the {got.role_of(len(got.turns), Player.FIRST)}', file=out)
    got = Drill({Player.FIRST: you, Player.SECOND: opponent}, size, advisor=advisor, seed=seed,
                first=Player.SECOND if role == 'pone' else Player.FIRST,
                rotate=role == 'alternate', on_move=mover(size, out, NAMES), on_hand=done,
                on_pass=passer(out, NAMES))
    live.append(got)
    print(f'drill: you are the {got.role_of(0, Player.FIRST)} first', file=out)
    try:
        got.run(hands)
    except (EOFError, KeyboardInterrupt):
        print('\n(stopped)', file=out)
    print('\n' + got.summary(Player.FIRST), file=out)
    _worst(got.mine(Player.FIRST), size, advisor, out)
    return got


def spectate(size, first, second, advisor=None, seed: int = 0, out=None,
             board=None) -> Session:
    """Two bots, reviewed both ways, hand by hand. The same session a person plays."""
    out = sys.stdout if out is None else out
    names = {Player.FIRST: getattr(first, 'name', 'first'),
             Player.SECOND: getattr(second, 'name', 'second')}
    got = Session({Player.FIRST: first, Player.SECOND: second}, size, advisor=advisor,
                  seed=seed, board=board, names=names,
                  on_hand=lambda turn: print('\n' + show_turn(turn, size, names.get), file=out))
    got.play()
    print('\n' + got.summary(), file=out)
    return got


def main(argv=None) -> int:
    ask = argparse.ArgumentParser(description='cribbage, in a terminal')
    ask.add_argument('mode', choices=('play', 'drill', 'spectate', 'report'), nargs='?',
                     default='play',
                     help='report: re-price every game in --profile and estimate a rating')
    ask.add_argument('--size', choices=sorted(SIZES), default='standard')
    ask.add_argument('--model', default=str(MODEL),
                     help='the EV model, which answers wherever no board model does '
                          '(gui/defaults.py says which and why)')
    ask.add_argument('--boards', default=str(BOARDS),
                     help='a walk\'s board models and objective, read from disk as hands need them')
    ask.add_argument('--seed', type=int, default=None,
                     help='replay a game: the same seed deals the same cards. Without it each '
                          'game is dealt fresh, and its seed is printed so it can be replayed')
    ask.add_argument('--board', default=None, help='start from a board, `pone,dealer`')
    ask.add_argument('--worlds', type=int, default=200, help='rollouts a lay when pricing')
    ask.add_argument('--no-advice', action='store_true', help='no review at all')
    ask.add_argument('--pone', action='store_true', help='let the bot deal the first hand')
    ask.add_argument('--hands', type=int, default=None, help='drill: how many hands')
    ask.add_argument('--role', choices=('alternate', 'dealer', 'pone'), default='alternate',
                     help='drill: which role to practise')
    ask.add_argument('--profile', default=None,
                     help='record each finished game under this name, and read it for report')
    got = ask.parse_args(argv)
    size = SIZES[got.size]
    seed = got.seed if got.seed is not None else secrets.randbelow(2 ** 31)
    board = tuple(int(one) for one in got.board.split(',')) if got.board else None
    print('loading the model...', flush=True)
    paged = field.open_field(got.model, size, got.boards)
    print(f'  {paged.name}: board models at {len(paged.covers())} board(s)', flush=True)
    advisor = None if got.no_advice else Advisor(paged, worlds=got.worlds)
    print(f'  seed {seed} (replay this game with --seed {seed})', flush=True)
    #: the bots' own streams too, or a seed would fix the cards and not how a mixture was drawn
    paged.reseed(seed + 1)
    profile = None if got.profile is None else Profile.open(got.profile)
    if profile is not None:
        print(profile.describe(), flush=True)
    if got.mode == 'report':
        if profile is None:
            ask.error('report reads a profile: name one with --profile')
        print(f're-pricing {len(profile.entries)} game(s) under {paged.name}...', flush=True)
        print(Profile.phrase(profile.estimate(Advisor(paged, worlds=got.worlds))))
        return 0
    if got.mode == 'drill':
        drill(size, paged, advisor, seed, hands=got.hands, role=got.role)
        return 0
    if got.mode == 'spectate':
        ev = field.Paged({}, paged.blind, None, paged.plies, name='the EV model',
                         seed=seed + 2)
        spectate(size, paged, ev, advisor, seed, board=board)
    else:
        session = play(size, paged, advisor, seed, board=board,
                       first=Player.SECOND if got.pone else Player.FIRST)
        if profile is not None:
            entry = profile.record(session, Player.FIRST, opponent=NAMES[Player.SECOND],
                                   model=paged.name)
            print(f'\nrecorded as game {entry["index"]} in {profile.directory}')
            print(profile.describe())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
