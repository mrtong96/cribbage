"""
The stdlib renderer (DESIGN.md §13.3).

Enough to play, spectate and review without a window, which is what makes it the renderer that is
always available -- and the one a bug report can be reproduced in. It holds no game state: every
question comes from `gui.session.Session`, which gets them from the driver (§13.1).

**Hints are off by default** (§13.3). A trainer that prints the right answer beside every choice is
a copying exercise; the review *after* the hand is the part that teaches. `--hints` opens the
solver's view for anyone who wants it while deciding.

**Every number says how much it is worth.** §13.4 asks for buckets rather than four decimals of
false precision, for nothing to be reported below the model's own uncertainty at that state, and
for the interface to say which side of the sweep a board is on -- so `describe` prints the doubt
and the bar beside the cost rather than leaving a reader to assume they were checked.
"""
from __future__ import annotations

import argparse
import sys

from version_5.src.game import driver
from version_5.src.gui.human import Human
from version_5.src.gui.phrasing import (NAMES, bucket, describe, show_board, show_hand,
                                         show_turn)
from version_5.src.gui.session import Session, Turn
from version_5.src.ladder import rung as rungmod
from version_5.src.rules import cards as cardmod
from version_5.src.rules.seats import SEAT_SLOTS, Player, Seat, seating
from version_5.src.rules.size import STANDARD, Size
from version_5.src.trainer.review import POINTS, WIN, Doubt

def asker(size: Size = STANDARD, hints: bool = False, out=None, read=input):
    """
    An `ask` for `gui.human.Human`, bound to a terminal.

    The advice half is deliberately separate from the prompt: §13.3 keeps hints off unless asked
    for, and wiring them into the prompt is how that default quietly stops being one.
    """
    out = sys.stdout if out is None else out

    def ask(kind, state, last):
        if last:
            print(f'  -- {last}', file=out)
        # **which role, said before the decision.** A drill starts every hand from nil-nil, so
        # the board cannot tell you and nothing else would (§13.3)
        print(f'\n  you are the {"dealer" if state.seat is Seat.DEALER else "pone"}', file=out)
        print(f'  board: {show_board(dict(zip(SEAT_SLOTS, state.scores)))}', file=out)
        if state.starter is not None:
            print(f'  cut: {cardmod.render(state.starter, size)}', file=out)
        if kind == 'discard':
            print(f'  your six: {show_hand(state.held, size, numbered=True)}', file=out)
            prompt = f'  throw {size.thrown} to the crib: '
        else:
            print(f'  count {state.total}, laid {show_hand(state.laid, size)}', file=out)
            print(f'  your hand: {show_hand(state.held, size, numbered=True)}', file=out)
            print(f'  legal: {show_hand(state.legal, size)}', file=out)
            prompt = '  lay: '
        if hints:
            print('  (hints are on; the review after the hand is the part that teaches)', file=out)
        print(prompt, end='', file=out, flush=True)
        return read()

    return ask


def spectate(size: Size = STANDARD, seed: int = 0, advisor_for=None, out=None) -> Session:
    """Two bots, hand by hand. The same session a person plays, with nobody blocking."""
    out = sys.stdout if out is None else out
    players = {Player.FIRST: rungmod.RandomPlayer(size, seed=seed + 1),
               Player.SECOND: rungmod.RandomPlayer(size, seed=seed + 2)}
    got = Session(players, size=size, advisor_for=advisor_for, seed=seed,
                  on_hand=lambda turn: print(show_turn(turn, size), file=out))
    got.play()
    print('\n' + got.summary(), file=out)
    return got


def play(size: Size = STANDARD, seed: int = 0, advisor_for=None, hints: bool = False,
         human_deals: bool = True, opponent=None, out=None, read=input, you=None,
         profile=None, model: str = '') -> Session:
    """
    One game against a bot, the person in `Player.FIRST`.

    `you` overrides the person, which is what a different renderer supplies -- the windowed one
    blocks on a queue rather than on a line of input, and a test scripts the answers. Defaulted
    here so the common case stays one call.
    """
    out = sys.stdout if out is None else out
    you = Human(asker(size, hints=hints, out=out, read=read)) if you is None else you
    them = opponent if opponent is not None else rungmod.RandomPlayer(size, seed=seed + 2)
    got = Session({Player.FIRST: you, Player.SECOND: them}, size=size,
                  advisor_for=advisor_for, seed=seed, names=NAMES,
                  first_dealer=Player.FIRST if human_deals else Player.SECOND,
                  watching=Player.FIRST,
                  on_hand=lambda turn: print('\n' + show_turn(turn, size), file=out))
    got.play()
    print('\n' + got.summary(), file=out)
    for one in got.worst(5):
        print('  ' + describe(one, size), file=out)
    if profile is not None:
        # the hands, not the verdicts: this game is re-priced by whatever model is current when
        # somebody asks, rather than carrying today's answer forever (§13.7)
        entry = profile.record(got, who=Player.FIRST, model=model, opponent=NAMES[Player.SECOND])
        print(f'\nrecorded as game {entry.index} in {profile.directory}', file=out)
        print(profile.describe(), file=out)
    return got


def drill(size: Size = STANDARD, seed: int = 0, advisor_for=None, hints: bool = False,
          hands: int = None, opponent=None, out=None, read=input, you=None,
          rotate: bool = True, dealer_first: bool = True) -> 'Drill':
    """
    §13.3's drill in a terminal: hands from nil-nil, and no running game.

    The tally it prints is points over independent hands, never a score -- printing a score is how
    a mode built to remove the board puts one back (§13.3).
    """
    from version_5.src.gui.drill import Drill

    out = sys.stdout if out is None else out
    you = Human(asker(size, hints=hints, out=out, read=read)) if you is None else you
    them = opponent if opponent is not None else rungmod.RandomPlayer(size, seed=seed + 2)

    def done(one):
        role = 'you dealt' if one.dealer is Player.FIRST else 'you were pone'
        print(f'\n  hand {one.index} ({role}): pone {one.result.scores[Seat.PONE]}, '
              f'dealer {one.result.scores[Seat.DEALER]}', file=out)
        for got in one.reviews.get(Player.FIRST, ()):
            if got.reportable():
                print(f'    {describe(got, size)}', file=out)

    got = Drill({Player.FIRST: you, Player.SECOND: them}, size=size, advisor_for=advisor_for,
                seed=seed, watching=Player.FIRST, on_round=done, names=NAMES, rotate=rotate,
                first_dealer=Player.FIRST if dealer_first else Player.SECOND)
    try:
        if hands is None:
            while True:
                got.once()
        else:
            got.run(hands)
    except (EOFError, KeyboardInterrupt):
        print('\n(stopped)', file=out)
    print('\n' + got.summary(), file=out)
    for one in got.worst(5):
        print('  ' + describe(one, size), file=out)
    return got


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='cribbage, in a terminal')
    ap.add_argument('mode', choices=('play', 'spectate', 'drill'), nargs='?', default='play')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--hints', action='store_true', help='show the solver while deciding (§13.3)')
    ap.add_argument('--no-advice', action='store_true', help='play with no model loaded at all')
    ap.add_argument('--hands', type=int, default=None, help='drill: how many hands')
    ap.add_argument('--role', choices=('alternate', 'dealer', 'pone'), default='alternate',
                    help='drill: which role to practise (§13.3)')
    ap.add_argument('--draws', type=int, default=120, help='rollouts a lay when pricing (§12.6)')
    ap.add_argument('--profile', default=None, help='record finished games under this name (§13.7)')
    args = ap.parse_args(argv)

    profile = None
    if args.profile:
        from version_5.src.gui.profile import Profile

        profile = Profile.open(args.profile)
        print(profile.describe(), flush=True)

    advisor_for = None
    if not args.no_advice:
        from version_5.src.gui.advisors import Advice

        print('loading the model...', flush=True)
        got = Advice(STANDARD, draws=args.draws)
        advisor_for = got if got.available else None
        print(f'{got!r}', flush=True)

    # facing the model is what keeps the play priceable, since the rollout's belief is its own
    opponent = None if advisor_for is None else advisor_for.opponent(args.seed)
    if args.mode == 'spectate':
        spectate(seed=args.seed, advisor_for=advisor_for)
    elif args.mode == 'drill':
        drill(seed=args.seed, advisor_for=advisor_for, hints=args.hints, hands=args.hands,
              opponent=opponent, rotate=args.role == 'alternate',
              dealer_first=args.role != 'pone')
    else:
        play(seed=args.seed, advisor_for=advisor_for, hints=args.hints, opponent=opponent,
             profile=profile, model='' if advisor_for is None else repr(advisor_for))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
