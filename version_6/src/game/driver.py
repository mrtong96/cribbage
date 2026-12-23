"""
A whole game: hands until somebody reaches the target (DESIGN.md §3.1, §3.4, §9.6).

§5.3 and `rules/hand.py` own one hand. This owns the sequence of them, which is three rules and no
more: the deal alternates, the board carries across, and the game stops the moment a hand ends it.

**Not compiled, and that is a decision rather than an omission.** A rule the solver *walks* is
compiled (§6.5), but the solver never walks a game -- the induction solves *boards*, reading each
successor's value as a constant, so a sequence of hands is something only the oracle plays and §7.1
allows that to be slow.

**What a player is: one method, `choose(state)`.** `state` is a `PlayerState`, the seat's own
projection, and the action is a throw before the starter is cut and a card after it -- which the
player tells apart by `state.starter`, the same test `state/solver.asked` makes. The driver hands
over the state and takes back an action; it supplies no list of options, because a player that
cannot work out what it may do is a player that would need the driver to tell it the rules
(§13.1). A bot answers from its policy, a human answers by blocking on input, and the ladder rates
anything that answers at all (§4.6).

**Nothing here reaches the opponent's cards on a player's behalf.** `SolverState.project` is the
only path to a view, and a view holds integers rather than a reference, so the driver's job is to
project and ask rather than to decide what to withhold.

**The board is a parameter and never a flag.** Starting at nil-nil is the degenerate case of
starting at a board, so there is one driver rather than two and §4.6's board-aware measurement is
the same code path as its ordinary one. It is seat-oriented at the opening hand -- `(pone, dealer)`
-- which is what makes §4.6's mirror work: `(p, d)` with the first player dealing and `(d, p)` with
the second leave each *person* on the score they had, with only the seat exchanged.

**One seed fixes the whole sequence of deals.** The stream belongs to the thread (`rules/deck.py`),
so two games seeded alike see identical cards hand for hand however their play diverges, and that
is the variance §9.2 differences away rather than averages down. It also means a game is played to
completion before another starts on the same thread.
"""
from version_6.src.game.log import GameRecord, HandRecord
from version_6.src.rules import cards as card_rules
from version_6.src.rules import deck
from version_6.src.rules.hand import Hand
from version_6.src.rules.seats import SEAT_SLOTS, Player, Seat, seating, slot_of
from version_6.src.rules.size import Size
from version_6.src.state.solver import SolverState

#: a bound on hands per game, so a pathological pair of policies fails rather than hangs
MAX_HANDS = 256


def nil(size: Size) -> tuple:
    """
    A fresh board: nobody has scored.

    Here rather than written `(0, 0)` at each caller, so the board's width and its seat order are
    stated once. It takes the `Size` because a board is a position in a game with a target and not
    a pair of integers, and a caller holding one holds the other.
    """
    return tuple(0 for _ in SEAT_SLOTS)


def play_hand(people: dict, dealing: Player, size: Size, board: tuple, on_award=None,
              on_pass=None,
              seed: int = None) -> tuple:
    """
    One hand from the deal to the award, as `(the record of it, the hand it was played on)`.

    **Both throws are taken against the same state**, before either is known, because a discard is
    simultaneous. Asking the pone first is an implementation order and not an information one --
    the dealer's view is projected from a state nobody has thrown into yet, so there is nothing for
    the order to leak.

    **The hand comes back beside the record**, because the record is what a game keeps and the
    hand is what a measurement reads: `ladder/lattice.py` wants the race §5.3's order implies, and
    the alternative was a second copy of this loop in the package that wanted it (§6.5). A caller
    that only wants the outcome asks the hand to `resolve`, which is what `play_game` does.

    **`on_award(seat, points, reason)` reports each award as the rules make it** -- his heels at
    the cut, then every lay's -- so a renderer can show the score as it stands mid-hand without
    scoring anything itself. Only the play is reported here; the shows arrive with the hand.
    `on_pass(seat, count)` reports each go, which the rules never ask for (`_passes`).

    `seed`, where given, seeds the deal first -- what a caller dealing single hands needs, since
    the deck's stream is `rules/deck.py`'s and the view may not reach it. A game seeds once and
    leaves it `None`, so each hand continues the stream.
    """
    if seed is not None:
        deck.seed(seed)
    roles = seating(dealing)
    cards, starter = deck.deal(size)
    hand = Hand(cards, size, board=board)

    before = SolverState.at_discard(size, cards.pone, cards.dealer, board)
    thrown = tuple(tuple(int(one) for one in people[roles[seat]].choose(before.project(seat)))
                   for seat in SEAT_SLOTS)
    for seat in SEAT_SLOTS:
        hand.discard(seat, thrown[slot_of(seat)])
    hand.turn_starter(starter)
    if on_award is not None:
        for one in hand.heels:
            on_award(*one)

    kept, lays, sent = tuple(hand.kept(seat) for seat in SEAT_SLOTS), [], 0
    #: **the game ends the moment a peg reaches the target** (`Hand.over`), so nobody is asked
    #: for a card after it -- the count already stopped there and the lays were for nothing
    while not hand.play.spent and not hand.over():
        seat = hand.play.turn
        state = SolverState.of(hand.play, kept, thrown, starter, board)
        lays.append(int(people[roles[seat]].choose(state.project(seat))))
        onto = hand.play.total
        hand.lay(lays[-1])
        if on_pass is not None and not hand.over():
            reached = onto + size.value(card_rules.ranks_in((lays[-1],), size)[0])
            _passes(hand.play, seat, reached, size, on_pass)
        sent = _report(hand, sent, on_award)
    #: and a go that ended it is settled by `over` itself, after the last lay was reported
    _report(hand, sent, on_award)

    return HandRecord(dealing=dealing, pone=cards.pone, dealer=cards.dealer, thrown=thrown,
                      starter=starter, lays=tuple(lays), awards=hand.pegs,
                      board=board), hand


def _report(hand, sent: int, on_award) -> int:
    """Send `on_award` every play award past the first `sent`, and return how many there are."""
    if on_award is not None:
        for one in hand.pegs[sent:]:
            on_award(*one)
    return len(hand.pegs)


def _passes(play, laid_by, total: int, size: Size, on_pass) -> None:
    """
    Report each go a lay forced, as `on_pass(seat, count)`: the rules do not ask a seat that
    cannot lay, so a pass is never a move and is read off the holdings instead.

    After a lay onto `total` short of the limit, the other seat passes if it holds cards and none
    fits; if it is blocked -- passing or out of cards -- the seat that laid passes too when it holds
    cards and none fits, and the series closes. At the limit the count resets and nobody passes.
    """
    if total >= size.limit or play.spent:
        return
    other = laid_by.other
    if play.held(other) and play.fits_at(other, total):
        return
    if play.held(other):
        on_pass(other, total)
    if play.held(laid_by) and not play.fits_at(laid_by, total):
        on_pass(laid_by, total)


def play_game(first, second, size: Size, seed: int = 0, board=None, on_hand=None,
              on_award=None, on_pass=None) -> GameRecord:
    """
    Deal, play and score hands until one seat reaches the target.

    `first` deals the opening hand and the deal alternates after it. Returns the record rather than
    a winner, because §9.6 rates on what happened and §12 reviews it.

    **Every action is coerced to a plain `int` as it crosses.** A policy backed by arrays answers
    in numpy integers, which play and score correctly and then fail at the point a record is
    written to a file -- a defect that surfaces a long way from its cause, and one version_5 paid
    for at the seam between two of its own components.

    **`on_hand(record, hand, scores)` is the hand boundary a renderer observes** (version_5
    §13.8), called after each hand is scored with the hand's record, the scored `Hand` itself and
    the board by `Player`. It observes and decides nothing: this loop stays the only thing that
    knows when a game is over, which is why a live session watches it rather than driving
    `play_hand` itself and restating §5.3's end of game in the view layer. `on_award(who,
    points, reason)` is `play_hand`'s, with the seat turned into the person sitting in it, and so is
    `on_pass(who, count)`.
    """
    board = nil(size) if board is None else tuple(board)
    if max(board) >= size.target:
        raise ValueError(f'{board} is a finished game, not a board to start one from')

    deck.seed(seed)
    people = {Player.FIRST: first, Player.SECOND: second}
    scores = {who: board[slot_of(seat)] for seat, who in seating(Player.FIRST).items()}
    dealing, hands, winner = Player.FIRST, [], None

    while winner is None:
        if len(hands) >= MAX_HANDS:
            raise RuntimeError(f'{MAX_HANDS} hands without a winner: the policies are not playing')
        roles = seating(dealing)
        heard = None if on_award is None else (
            lambda seat, points, reason, roles=roles: on_award(roles[seat], points, reason))
        passed = None if on_pass is None else (
            lambda seat, count, roles=roles: on_pass(roles[seat], count))
        one, hand = play_hand(people, dealing, size,
                              tuple(scores[roles[seat]] for seat in SEAT_SLOTS), heard, passed)
        got = hand.resolve()
        hands.append(one)
        scores = {roles[Seat.PONE]: got['pone'], roles[Seat.DEALER]: got['dealer']}
        winner = None if got['winner'] is None else roles[got['winner']]
        dealing = dealing.other
        if on_hand is not None:
            on_hand(one, hand, dict(scores))

    return GameRecord(size=size, hands=tuple(hands), seed=seed, winner=winner)
