"""
How a review and a hand are worded, for every renderer (version_5 §13.4, §13.10).

Shared because the terminal and the window must say the same thing about the same decision: two
copies would drift, and in the direction that matters -- one renderer keeps gating on the model's
own uncertainty and the other starts printing decimals.

**Every number says how much it is worth.** The kind of error leads -- `blunder`, `mistake` or
`inaccuracy` (`trainer/review.py`) -- and is the number; points come first
because they are the unit a person can carry into the next hand, `W` follows where a board model
priced it, and the bracket says which model answered, which round of it, and the bar or the error
the cost had to clear. A line that appears at all is one that cleared it.
"""
from __future__ import annotations

from version_6.src.game import view
from version_6.src.game.view import Player, Seat, slot_of
from version_6.src.trainer.review import HORIZON, UNTRAINED

#: what the two seats are called on screen when a person plays; a served model's class name is not
#: a thing to show a person
NAMES = {Player.FIRST: 'you', Player.SECOND: 'the bot'}


def show_cards(cards, size, numbered: bool = False) -> str:
    """Cards by name. **A numbered hand is the sorted hand**, the order a position is parsed in."""
    if numbered:
        cards = sorted(int(card) for card in cards)
        return '  '.join(f'[{n}] {view.name_of(card, size)}' for n, card in enumerate(cards, 1))
    return view.names_of(cards, size)


#: a suit letter as the symbol a person reads on a card, and whether it is printed red
SUITS = {'C': ('\u2663', False), 'D': ('\u2666', True), 'H': ('\u2665', True),
         'S': ('\u2660', False)}


def face(card: int, size) -> tuple:
    """A card as `(text, red)` for a window: rank, then the suit's symbol. `T` reads as `10`."""
    name = view.name_of(card, size)
    rank, suit = name[:-1], name[-1]
    symbol, red = SUITS.get(suit, (suit, False))
    return ('10' if rank == 'T' else rank) + symbol, red


def show_board(board) -> str:
    """A seat-oriented board, `(pone, dealer)`, as words."""
    return f'pone {board[0]} - dealer {board[1]}'


def show_action(action, size) -> str:
    """A card, or a split as its cards."""
    return show_cards(action, size) if isinstance(action, (tuple, list)) \
        else view.name_of(action, size)


def where(review) -> str:
    """Which model answered, said so a reader knows how far to trust the number."""
    standing = review.standing
    if standing is not None and standing.solved:
        return f'board model, round {standing.played}'
    return review.doubt.value


def situation(review, size) -> str:
    """
    What the seat could see when it chose, so a reader can replay the decision: the seat and
    board, then the six cards dealt for a discard, or the cut, the hand and the play so far for a
    lay. The play is every card of the hand in order, `|` where the count went back to zero, each
    card marked with who laid it.
    """
    state = review.snapshot
    if state is None:
        return ''
    seat = state.seat
    board = (f'you were {seat.name.lower()}, you {state.scores[slot_of(seat)]} - them '
             f'{state.scores[slot_of(seat.other)]} at the deal')
    if state.starter is None:
        return f'{board}; dealt {show_cards(state.held, size)}'
    mine = slot_of(seat)
    play = []
    for at, (card, (slot, _, count)) in enumerate(zip(state.gone, state.public)):
        if at and count == 0:
            play.append('|')
        play.append(f'{"you" if slot == mine else "them"} {view.name_of(card, size)}')
    so_far = ' '.join(play) if play else 'nothing yet, you lead'
    return (f'{board}; cut {view.name_of(state.starter, size)}; holding '
            f'{show_cards(state.held, size)}; play so far: {so_far} (count {state.total})')


def describe(review, size, indent: str = '      ') -> str:
    """
    One decision, in both units, with what the number had to clear to be shown, and below it
    the position it was made in (`situation`), indented by `indent`.
    """
    cost = review.cost
    if review.confidence == 'unreliable':
        rolled = min(review.costs, key=lambda one: (one.amount(review.unit), str(one.action)))
        verdict = ('the rollouts agree with your card' if review.severity != 'unreliable' else
                   f'the rollouts read {show_action(rolled.action, size)} best, '
                   f'{review.behind_rollouts():+.2f} over your {show_action(review.chosen, size)}')
        head = (f'{review.kind}: unreliable -- {verdict}; not counted: the model\'s own reach for '
                f'your hand here is {review.reach:.0e}, under {UNTRAINED:.0e}, so its '
                f'{show_action(review.best, size)} is untrained')
    elif review.took_best:
        head = f'{review.kind}: took the best line'
    elif review.gap:
        amount = (f'{-cost.points:.2f} pts' if review.unit == 'points'
                  else f'{-100 * cost.win:.1f}% W')
        head = (f'{review.kind}: model gap -- your {show_action(review.chosen, size)} beat the '
                f"model's {show_action(review.best, size)} by {amount}; not counted against you")
    elif review.severity == 'endgame':
        head = (f'{review.kind}: endgame -- the EV model reads {cost.points:+.2f} pts; best was '
                f'{show_action(review.best, size)}, you {show_action(review.chosen, size)}; not '
                f'counted: past {HORIZON} the race decides, and the EV model does not see the board')
    else:
        both = (f'{cost.points:+.2f} pts' if not cost.priced
                else f'{cost.points:+.2f} pts / {cost.win:+.4f} W')
        head = (f'{review.kind}: {review.severity} -- {both}; best was '
                f'{show_action(review.best, size)}, you {show_action(review.chosen, size)}')
    tail = [where(review)]
    if review.confidence == 'low confidence':
        tail.append(f'low confidence: own reach {review.reach:.0e}')
    if review.epsilon:
        tail.append(f'bar {review.epsilon:.5f} {review.unit}')
    if cost.error:
        tail.append(f'+/- {cost.error:.4f}')
    if review.recheck is not None:
        tail.append(f'rechecked over {review.recheck[2]} fresh worlds')
    seen = situation(review, size)
    return f'{head}   [{"; ".join(tail)}]' + (f'\n{indent}{seen}' if seen else '')


def show_posterior(got, size, indent: str = '  ') -> str:
    """
    The bot's likely cards as the model believed them at a reviewed lay (`rollout.Posterior`): the
    chance of at least one of each rank, then the likeliest combinations of what it had left.
    """
    if got is None or not got.holds:
        return ''
    many = 'card' if got.holds == 1 else f'{got.holds} cards'
    if got.declined:
        return (f'{indent}the bot\'s last {many}: the model gives no weight to the bot\'s play '
                'so far, so it has no belief to show')
    names = [view.name_of(rank * size.suits, size)[:-1] for rank in range(size.ranks)]
    chance = '  '.join(f'{name} {100 * p:.0f}%' for name, p in zip(names, got.ranks))
    likely = ', '.join(f'{" ".join(names[rank] for rank in ranks)} {100 * p:.1f}%'
                       for ranks, p in got.likely)
    return (f'{indent}the bot\'s last {many}, as the model believed (what priced this):\n'
            f'{indent}  at least one:  {chance}\n'
            f'{indent}  likeliest:     {likely}')


def show_turn(turn, size, name_of, indent: str = '  ') -> str:
    """One finished hand: the board it began at, what each award was, the shows, what it cost."""
    lines = [f'hand {turn.index + 1} from {show_board(turn.board)}, dealt by '
             f'{name_of(turn.dealer)}']
    hand = turn.hand
    lines.append(f'{indent}cut {view.name_of(hand.starter, size)}; '
                 f'pone kept {show_cards(hand.kept(Seat.PONE), size)}, '
                 f'dealer kept {show_cards(hand.kept(Seat.DEALER), size)}, '
                 f'crib {show_cards(hand.crib, size)}')
    events = turn.events
    counted = [f'{seat.name.lower()} +{points} {reason}'
               for seat, points, reason, done in events if done and points]
    lines.append(f'{indent}scored: ' + (', '.join(counted) or 'nothing'))
    if not events[-1][3]:
        lines.append(f'{indent}the hand ended there: what followed was never counted')
    lines.append(f'{indent}board now ' + ', '.join(f'{name_of(who)} {score}'
                                                   for who, score in turn.running.items()))
    for who in turn.reviews:
        worth = turn.shown(who)
        if worth:
            lines.append(f'{indent}{name_of(who)}:')
            lines.extend(f'{indent}  {describe(one, size, indent + "      ")}' for one in worth)
    return '\n'.join(lines)
