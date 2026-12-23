"""
The stdlib renderer (DESIGN.md §12.4): spectate, play, and review logged hands.

A thin view over `session.py`. It holds no game state and knows no rules — §12.1's rule — so
everything here is formatting plus, for the human player, blocking on input.

    python -m version_3.src.gui.terminal spectate
    python -m version_3.src.gui.terminal play
    python -m version_3.src.gui.terminal review path/to/log.npy --worst 10
"""
import argparse
import secrets
from pathlib import Path

import numpy as np

from version_3.src.baselines import ladder as ladder_module
from version_3.src.core import cards
from version_3.src.core.seats import DEALER, NON_DEALER, SEAT_NAMES
from version_3.src.game import log as log_module
from version_3.src.game.player import DiscardContext, PlayContext
from version_3.src.gui import profile as profile_module
from version_3.src.gui import session as session_module
from version_3.src.gui.review import HandSummary, MoveKind, Severity, peg_timeline

#: how a regret bucket is announced. §12.3 wants buckets rather than four decimals of false
#: precision, and the wording matters as much as the number — "fine" has to read as approval.
BADGES = {
    Severity.FINE: 'fine',
    Severity.SLIGHT: 'slight',
    Severity.ERROR: 'CLEAR ERROR',
}


def format_hand(hand) -> str:
    return cards.format_cards(sorted(hand))


def format_pile(pile) -> str:
    return ' '.join(cards.RANKS[rank] for rank in pile) if pile else '(empty)'


def render_review(review, limit: int = 4, indent: str = '') -> str:
    """One decision, priced. The shared formatting for advice, spectating and replay."""
    badge = BADGES[review.severity]
    chosen = review.chosen_option
    verdict = 'best' if review.is_best else f'{badge}, gave up {review.regret:.2f}'

    who = f'seat {review.seat}' + (f' as {review.role_name}' if review.role_name else '')
    lines = [f'{indent}{who} {review.kind.value} {chosen.label}  [{verdict}]']
    for option in review.visible_options(limit):
        mark = '->' if option.action == review.chosen else '  '
        extra = ''
        if option.breakdown:
            extra = ('   hand {hand:5.2f}  crib {crib:+5.2f}  '
                     'heels {heels:+5.2f}  peg {peg:+5.2f}').format(**option.breakdown)
        lines.append(f'{indent}  {mark} {option.label:<16s} ev {option.ev:+7.3f}'
                     f'  regret {option.regret:5.3f}{extra}')
    lines += [f'{indent}  note: {note}' for note in review.caveats()]
    return '\n'.join(lines)


def render_peg_history(history, indent: str = '') -> str:
    """
    The whole hand's pegging, across count resets, with a running total.

    The engine clears the pile whenever the count goes back to zero, so a renderer reading
    `hand.pile` sees only the final fragment. This reads the kept history instead.
    """
    rows = peg_timeline(history)
    if not rows:
        return f'{indent}(no pegging history recorded)'

    lines = [f'{indent}{"":<12s}{"card":>5s}{"count":>7s}{"pts":>5s}'
             f'{"":>4s}{"dealer":>8s}{"pone":>6s}']
    for row in rows:
        if row['starts_count'] and row is not rows[0]:
            lines.append(f'{indent}  --- new count ---')
        card = row['card'] if row['card'] is not None else '(go)'
        points = f'+{row["points"]}' if row['points'] else ''
        lines.append(
            f'{indent}  {SEAT_NAMES[row["seat"]]:<10s}{card:>5s}{row["count"]:>7d}'
            f'{points:>5s}  {row["reason"]:<10s}'
            f'{row["running"][DEALER]:>4d}{row["running"][NON_DEALER]:>6d}'
        )
    return '\n'.join(lines)


def render_hand_summary(summary, indent: str = '') -> str:
    """Where the hand's points came from, by phase and by role."""
    return indent + summary.describe().replace('\n', '\n' + indent)


# --------------------------------------------------------------------------------------
# the human player (§12.1: it implements the same protocol as every bot)
# --------------------------------------------------------------------------------------

class HumanPlayer:
    """
    A `Player` that blocks on stdin.

    `advisors` is optional and, when present, offers a hint *before* the choice and the full
    surface after it. Showing the answer up front would make the trainer a copying exercise, so
    the hint is opt-in per decision (`?`) and the review is what arrives unasked.
    """

    def __init__(self, name: str = 'you', advisors: session_module.Advisors = None,
                 stream=None):
        self.name = name
        self.advisors = advisors
        self.stream = stream          # a list of canned answers, for tests

    def _ask(self, prompt: str) -> str:
        if self.stream is not None:
            return self.stream.pop(0)
        return input(prompt).strip()

    def discard(self, context: DiscardContext) -> tuple[int, int]:
        crib = 'your crib' if context.is_dealer else "opponent's crib"
        print(f'\n  your six: {format_hand(context.hand)}   ({crib}, '
              f'{context.scores[DEALER]}–{context.scores[NON_DEALER]})')
        while True:
            answer = self._ask('  discard two (e.g. "5H JC", or "?" for a hint): ')
            if answer == '?':
                self._hint_discard(context)
                continue
            try:
                chosen = self._parse_discard(answer, context.hand)
            except ValueError as error:
                print(f'  {error}')
                continue
            return chosen

    @staticmethod
    def _parse_discard(answer: str, hand) -> tuple[int, int]:
        parts = answer.replace(',', ' ').split()
        if len(parts) != 2:
            raise ValueError('name exactly two cards')
        chosen = tuple(cards.parse_card(part) for part in parts)
        if len(set(chosen)) != 2 or any(card not in hand for card in chosen):
            raise ValueError(f'{format_hand(chosen)} is not two distinct cards of your six')
        return chosen

    def _hint_discard(self, context: DiscardContext) -> None:
        if self.advisors is None or self.advisors.discard is None:
            print('  no discard advisor loaded')
            return
        advice = self.advisors.discard.server.advise(context.hand, context.is_dealer)
        best = advice.best
        print(f'  hint: {cards.format_cards(best.discard)} is best at {best.ev:.2f} '
              f'(hand {best.hand_ev:.2f}, crib {best.crib_ev:+.2f}, peg {best.peg_ev:+.2f})')

    def play(self, context: PlayContext) -> int:
        hand = context.hand
        legal = context.legal_plays()
        cut = ('' if context.starter is None
               else f'   cut {cards.format_cards([context.starter])}')
        print(f'\n  count {hand.count}   pile {format_pile(hand.pile)}{cut}')
        if hand.said_go(1 - hand.to_act):
            # otherwise the player is simply asked twice in a row with no reason given
            print('  they say go — play on while you can')
        print(f'  your cards: {" ".join(cards.RANKS[r] for r in sorted(hand.hands[context.seat]))}'
              f'   playable: {" ".join(cards.RANKS[r] for r in legal)}')
        while True:
            answer = self._ask('  play a rank (e.g. "5", or "?" for a hint): ')
            if answer == '?':
                self._hint_play(context, legal)
                continue
            rank = cards.RANKS.find(answer.upper())
            if rank in legal:
                return rank
            print(f'  {answer!r} is not one of {" ".join(cards.RANKS[r] for r in legal)}')

    def _hint_play(self, context: PlayContext, legal) -> None:
        if self.advisors is None or self.advisors.pegging is None:
            print('  no pegging advisor loaded')
            return
        review = self.advisors.pegging.review(context, legal[0])
        best = review.best
        print(f'  hint: {best.label} at {best.ev:+.2f}  '
              f'(approximate — {review.source} cannot see the play history)')


# --------------------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------------------

def spectate(advisors, seed: int = 0, hands: int = None, model: str = None) -> None:
    """Watch two bots, with every decision priced as it happens (§12.2)."""
    roster = ladder_module.build_roster(model=model) if model else ladder_module.build_roster()
    players = {DEALER: roster.full, NON_DEALER: roster.peg_simple}

    played = []

    def keep(result, board):
        index = len(played)
        played.append(HandSummary.of(result, tuple(board.scores), reviews=[
            move for move in game.review.moves if move.hand_no == index]))

    game = session_module.Session(players, advisors, np.random.default_rng(seed), on_hand=keep)
    game.play()

    for index, summary in enumerate(played):
        if hands is not None and index >= hands:
            break
        print(f'\n{"=" * 78}\nhand {index + 1}')
        for review in summary.reviews:
            print(render_review(review))
        print()
        print(render_peg_history(summary.history))
        print()
        print(render_hand_summary(summary))
    print(f'\n{"=" * 78}')
    print(game.summary())


def play(advisors, seed: int = None, human_is_dealer: bool = True, model: str = None,
         profile=None) -> None:
    """A human against the solver, reviewed at the end (goal 4)."""
    seed = secrets.randbits(32) if seed is None else seed
    print(f'seed {seed} — pass `--seed {seed}` to replay this exact game')
    roster = ladder_module.build_roster(model=model) if model else ladder_module.build_roster()
    human = HumanPlayer('you', advisors)
    human_seat = DEALER if human_is_dealer else NON_DEALER
    players = {human_seat: human, 1 - human_seat: roster.full}

    def between_hands(result, board):
        summary = HandSummary.of(result, tuple(board.scores))
        print('\n' + render_peg_history(summary.history))
        print()
        print(render_hand_summary(summary))

    opponent = getattr(roster.full, 'name', 'solver')
    game_log = None if profile is None else profile.new_log(opponent, seed, model or '')
    game = session_module.Session(players, advisors, np.random.default_rng(seed),
                                  on_hand=between_hands, game_log=game_log)
    game.play()

    if profile is not None:
        profile.record(game.result, game.review, game_log, seed=seed,
                       human_seat=human_seat, first_dealer=game.first_dealer,
                       opponent=opponent, model=model or '')

    print('\n' + '=' * 78)
    print(game.summary())
    print('\nyour worst decisions:')
    for review in game.review.worst(human_seat, limit=5):
        print(render_review(review, indent='  '))


def review_log(path: Path, advisors, worst: int = 10, hand: int = None) -> None:
    """Pull logged hands back up with the EV surface attached (§12.4)."""
    rows, header = log_module.load(path)
    print(f'{len(rows):,} hands from {path.name}   players={header.players}\n')

    if hand is not None:
        replayed = session_module.replay(rows[hand], advisors)
        print(replayed.describe())
        print()
        print(render_peg_history(replayed.summary.history))
        print()
        print(render_hand_summary(replayed.summary))
        return

    print(f'the {worst} biggest giveaways:\n')
    for review, replayed in session_module.worst_moves(rows, advisors, limit=worst):
        print(f'game {int(replayed.record["game_id"])} '
              f'hand {int(replayed.record["hand_no"])}  {review.context}')
        print(render_review(review, indent='  '))
        print()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('spectate', 'play', 'review'))
    parser.add_argument('path', nargs='?', type=Path, help='log file, for review mode')
    parser.add_argument('--seed', type=int, default=None,
                        help='pin the deal; spectate defaults to 0, play to a fresh seed')
    parser.add_argument('--model', default=None, help='which resources/<model> to advise from')
    parser.add_argument('--hands', type=int, default=None, help='spectate: stop after N hands')
    parser.add_argument('--worst', type=int, default=10, help='review: how many to list')
    parser.add_argument('--hand', type=int, default=None, help='review: one hand by index')
    parser.add_argument('--as-pone', action='store_true', help='play: take the non-dealer seat')
    parser.add_argument('--profile', default=None,
                        help='play: record games under '
                             'resources/game_logs/gui_user_profile_<name>')
    args = parser.parse_args(argv)

    advisors = session_module.load_advisors(args.model, verbose=True)
    if not advisors.any:
        print('warning: no solved artefacts found; running without advice')

    if args.mode == 'spectate':
        # spectating is for inspection, so it stays reproducible by default
        spectate(advisors, 0 if args.seed is None else args.seed, args.hands, args.model)
    elif args.mode == 'play':
        profile = None
        if args.profile:
            profile = profile_module.Profile.open(args.profile)
            print(profile.describe())
        play(advisors, args.seed, not args.as_pone, args.model, profile)
    else:
        if args.path is None:
            parser.error('review mode needs a log file')
        review_log(args.path, advisors, args.worst, args.hand)


if __name__ == '__main__':
    main()
