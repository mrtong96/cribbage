"""
M12: the EV model, end to end (DESIGN.md §5.2, §7.4, §9.1).

Accepted on two things: **it stands on the ladder**, and **§7.4 says its reported EV matches what it
actually scores**. The second is the check version_4 arrived at late and should have had throughout,
and running it here found three disagreements on the first try -- one a wiring error in this
milestone (the head's leaves were valued at zero, so the model reported four plies and the rules paid
eight) and two the named approximations of §10.1, which this is the first version of the project to
have priced.

So what the audit asserts is not "the numbers agree". It is that each gap is **attributable**: change
the thing an approximation assumes and the gap it owns moves, while the others do not.
"""
import inspect
from itertools import combinations

import numpy as np
import pytest

from version_5.src.game import driver
from version_5.src.jit import dealing
from version_5.src.model import shows, window
from version_5.src.model.bot import Bot, Coverage, audit
from version_5.src.model.crib import crib_for
from version_5.src.model.discard import Discard, Pegging
from version_5.src.model.head import Head
from version_5.src.model.tabular import Tabular
from version_5.src.model.tail import Tail, cards_for, boundary
from version_5.src.rules import hand as rules_hand
from version_5.src.rules.play import Play
from version_5.src.state.solver import SolverState
from version_5.src.rules.seats import SEAT_SLOTS, Player, Seat, slot_of
from version_5.src.rules.size import MINI as SMALL

HANDS = 1200


def at_discard(seat: Seat, held, board=(0, 0)):
    """§5.3's event 0 as the bot now sees it: a `PlayerState` with no starter and a live board."""
    return rules_hand.asked_to_discard(
        rules_hand.Deal(held if seat is Seat.PONE else (), held if seat is Seat.DEALER else (), 0),
        {Seat.PONE: board[0], Seat.DEALER: board[1]}, seat, SMALL)


@pytest.fixture(scope='module')
def frozen():
    got = Tabular(SMALL)
    got.train(40_000, temperature=1.0, seed=1)
    return got


@pytest.fixture(scope='module')
def solved(frozen):
    """A head valued by the **tail**, which is the seam §5.5 describes and M12 wired."""
    got = Head(SMALL, boundary(Tail(frozen), SMALL))
    got.solve(150)
    return got


@pytest.fixture(scope='module')
def policy(solved):
    return Discard(SMALL, crib_for(SMALL), Pegging.of(solved), shows.table_for(SMALL))


def bot(policy, solved, frozen, seed=1, temperature=0.0):
    return Bot(SMALL, policy, solved, frozen, seed=seed, temperature=temperature)


# --- the seam: locating a served decision in the solved window (§6.1) -----------------------------

def test_the_public_record_names_who_laid_each_card_and_onto_what():
    """
    §6.1's field, and the reason it exists: `laid` and `gone` say *what* was played and cannot say
    *who*, which is exactly what a solved head keys on.
    """
    board = Play((0, 4, 8, 12), (1, 5, 9, 13), SMALL)
    onto = []
    while not board.done:
        onto.append(board.total)
        board.lay(board.legal(board.turn)[0])

    assert len(board.public) == len(board.played)
    for (slot, rank, count), card, before in zip(board.public, board.played, onto):
        assert rank == card // SMALL.suits
        assert count == before, 'the count recorded is the one the card was laid onto'
        assert slot in (0, 1)


def test_locate_finds_the_node_the_play_is_actually_at():
    """
    **The check §6.1 was written for.** version_4's served head keyed on the lay record sorted rather
    than in play order and silently failed on 7.3% of in-window decisions, with nothing about the
    games looking wrong. Here the node is found by replaying the record through the edges `build`
    made, and every located node is compared against the live play on all four public facts.
    """
    nodes, root = window.build(SMALL)
    rng = np.random.default_rng(0)
    deck, into = None, np.zeros((2, SMALL.dealt), dtype=np.int64)
    located = beyond = 0

    for _ in range(60):
        deal = rules_hand.deal(SMALL, deck, into)
        kept = {seat: deal.held(seat)[:SMALL.kept] for seat in SEAT_SLOTS}
        board = Play(kept[Seat.PONE], kept[Seat.DEALER], SMALL)
        while not board.done:
            at = window.locate(nodes, root, board.public)
            if at == window.BEYOND:
                beyond += 1
            else:
                node = nodes[at]
                assert node.turn == slot_of(board.turn)
                assert node.count == board.total
                assert node.series == board.laid
                for slot, seat in enumerate(SEAT_SLOTS):
                    assert len(node.laid[slot]) == SMALL.kept - len(board.hand(seat))
                located += 1
            legal = board.legal(board.turn)
            board.lay(int(legal[rng.integers(len(legal))]))

    assert located > 0 and beyond > 0, 'the window must be entered and then left'


def test_a_play_that_has_left_the_window_is_beyond_rather_than_wrong():
    nodes, root = window.build(SMALL, plies=2)
    board = Play((0, 4, 8, 12), (1, 5, 9, 13), SMALL)
    for _ in range(3):
        board.lay(board.legal(board.turn)[0])
    assert window.locate(nodes, root, board.public) == window.BEYOND


# --- the tail at the head's leaves (§5.5) ---------------------------------------------------------

def test_the_boundary_values_leaves_by_the_continuation_not_by_zero(frozen):
    """
    **M10 passed with a zero leaf and this is what that cost.** A head solved against zero is solving
    a different game: its pegging value is the window's four plies where the hand pays eight, which
    is what §7.4's audit surfaced as the model saying 1.974 and the rules paying 1.134.
    """
    zeroed = Head(SMALL, lambda node, mine, theirs: 0.0)
    valued = Head(SMALL, boundary(Tail(frozen), SMALL))

    leaves = [i for i, node in enumerate(valued.nodes) if node.leaf]
    assert leaves
    assert all((zeroed.value[i] == 0).all() for i in leaves)
    assert any((valued.value[i] != 0).any() for i in leaves), 'the tail must value something'


def test_the_boundary_does_not_depend_on_which_suits_represent_a_holding(frozen):
    """
    §3.2: the play reads no suit, so a holding *is* its rank multiset and the representative cards
    chosen for it cannot change the answer. Two hands must also stay disjoint, which is the one
    thing a representative does have to respect.
    """
    mine, theirs = cards_for((0, 0, 1, 2), (0, 0, 1, 3), SMALL)
    assert not set(mine) & set(theirs), 'the two seats cannot hold the same card'
    assert sorted(card // SMALL.suits for card in mine) == [0, 0, 1, 2]
    assert sorted(card // SMALL.suits for card in theirs) == [0, 0, 1, 3]


# --- the bot (§9.1, §6.1) -------------------------------------------------------------------------

def test_the_bot_plays_a_whole_game(policy, solved, frozen):
    players = {Player.FIRST: bot(policy, solved, frozen, seed=1),
               Player.SECOND: bot(policy, solved, frozen, seed=2)}
    record = driver.play_game(players, SMALL, seed=3)
    assert record.winner is not None
    assert max(record.scores.values()) >= SMALL.target
    assert record.length > 1


def test_identical_bots_with_an_alternating_deal_come_out_symmetric(policy, solved, frozen):
    """
    §13.1's cheap check, and the one that catches a seat-for-role confusion -- which is silent
    otherwise: the rules engine is untouched, every card is accounted for, and hands score
    plausibly. version_3 surfaced it only as two *identical* bots finishing 126-65.
    """
    wins = {Player.FIRST: 0, Player.SECOND: 0}
    for i in range(60):
        for first in (Player.FIRST, Player.SECOND):
            players = {Player.FIRST: bot(policy, solved, frozen, seed=2 * i),
                       Player.SECOND: bot(policy, solved, frozen, seed=2 * i + 1)}
            wins[driver.play_game(players, SMALL, first_dealer=first, seed=i).winner] += 1
    rate = wins[Player.FIRST] / sum(wins.values())
    assert rate == pytest.approx(0.5, abs=0.12), f'{wins} is not symmetric'


def test_a_seeded_bot_replays_its_game(policy, solved, frozen):
    """A stochastic bot that cannot replay a game is not debuggable (§9.1)."""
    def once():
        players = {Player.FIRST: bot(policy, solved, frozen, seed=7, temperature=0.5),
                   Player.SECOND: bot(policy, solved, frozen, seed=8, temperature=0.5)}
        return driver.play_game(players, SMALL, seed=11)

    first, second = once(), once()
    assert first.scores == second.scores and first.winner == second.winner
    assert [h.laid for h in first.hands] == [h.laid for h in second.hands]


def test_temperature_zero_is_the_mode_and_higher_actually_mixes(policy, solved, frozen):
    """
    §9.1: serving temperature has to reach the table. version_3's ladder swept a serving grid that
    was inert on every row, because the argmax it took could not be moved by any temperature.
    """
    asked = at_discard(Seat.DEALER, tuple(range(6)))
    greedy = [bot(policy, solved, frozen, seed=s).discard(asked) for s in range(4)]
    assert len(set(greedy)) == 1, 'temperature zero must be deterministic'

    hot = {bot(policy, solved, frozen, seed=s, temperature=3.0).discard(asked)
           for s in range(12)}
    assert len(hot) > 1, 'temperature must be able to move the thrown cards'


def test_both_decisions_are_asked_through_a_view_and_nothing_else(policy, solved, frozen):
    """
    §6.1, at the served level, and **for both decisions rather than one**.

    The play was always asked through a `PlayerState`; the discard was handed `(seat, held)`, so the
    invariant there rested on what the argument list happened to omit rather than on a type with no
    path to the opponent's cards. A single parameter at both is what makes that structural -- and it
    is also what lets a board-aware discard read `scores`, which loose fields could not supply.
    """
    one = bot(policy, solved, frozen)
    assert list(inspect.signature(one.choose).parameters) == ['view']
    assert list(inspect.signature(one.discard).parameters) == ['state']

    seen, threw = [], []
    players = {Player.FIRST: one, Player.SECOND: bot(policy, solved, frozen, seed=2)}
    was_choose, was_discard = Bot.choose, Bot.discard

    def spy(self, view):
        seen.append(view)
        return was_choose(self, view)

    def spy_discard(self, state):
        threw.append(state)
        return was_discard(self, state)

    Bot.choose, Bot.discard = spy, spy_discard
    try:
        driver.play_game(players, SMALL, seed=4)
    finally:
        Bot.choose, Bot.discard = was_choose, was_discard

    assert seen and threw
    for view in seen + threw:
        assert isinstance(view.opponent_cards, int)
        assert not hasattr(view, 'hands')
    for state in threw:
        assert state.starter is None, 'the cut is event 1 and the discard is event 0 (§5.3)'
        assert len(state.held) == SMALL.dealt and state.thrown == ()
        assert state.total == 0 and state.laid == () and state.public == ()
        assert len(state.scores) == len(SEAT_SLOTS), 'the discard can see the board'


def test_coverage_separates_a_forced_lay_from_a_decision(policy, solved, frozen):
    """
    §5.10 asks what fraction of *contested* decisions the head answered. A lay with one legal card
    chose nothing, and counting it would inflate the seam's coverage with lays no policy made.
    """
    one = bot(policy, solved, frozen)
    driver.play_game({Player.FIRST: one, Player.SECOND: bot(policy, solved, frozen, seed=2)},
                     SMALL, seed=6)
    got = one.coverage
    assert got.decisions == got.solved + got.frozen + got.forced
    assert got.solved > 0 and got.frozen > 0, 'both sides of the seam must be exercised'
    assert got.rate == got.solved / (got.solved + got.frozen)

    empty = Coverage(solved=0, frozen=0, forced=5)
    assert empty.rate == 0.0


# --- §7.4: what the model says against what it scores ---------------------------------------------

def test_the_audit_reports_every_term_the_discard_prices(policy, solved, frozen):
    got = audit(bot(policy, solved, frozen, seed=1), bot(policy, solved, frozen, seed=2),
                SMALL, seat=Seat.DEALER, hands=HANDS, seed=7)
    assert set(got.terms) == {'hand', 'crib', 'heels', 'play'}
    assert got.total.hands == HANDS
    for claim in got.terms.values():
        assert claim.error >= 0.0
    # the terms decompose the total exactly, on both sides
    assert sum(c.reported for c in got.terms.values()) == pytest.approx(got.total.reported)
    assert sum(c.scored for c in got.terms.values()) == pytest.approx(got.total.scored)


def test_the_audit_refuses_a_board_where_the_hand_is_cut_short(policy, solved, frozen):
    """
    §5.3's sequence stops at a crossing, so a hand near the target scored fewer points than it was
    worth. That is the endgame's business rather than the discard's, and silently averaging the two
    regimes together would make the gap unattributable.
    """
    board = {seat: SMALL.target - 2 for seat in SEAT_SLOTS}
    with pytest.raises(ValueError, match='cut short'):
        audit(bot(policy, solved, frozen), bot(policy, solved, frozen, seed=2),
              SMALL, board=board, hands=40, seed=1)


def test_the_crib_gap_is_the_opponents_throw_and_moves_when_the_opponent_does(policy, solved,
                                                                             frozen):
    """
    **§10.1's marginalization, priced.** The basis averages over the villain's throw as if it were
    uniform. It is not: the villain keeps its good cards and throws junk into the hero's crib, so the
    hero over-values its own crib and the pone under-values the dealer's.

    The attribution is the experiment, not the number. Change *only the villain's discard* -- the
    hero's model is untouched -- and the crib gap swings by more than a point while the hand gap,
    which owns a different approximation, does not move at all.
    """
    class Chaotic(Bot):
        """Plays the model, but throws uniformly -- which is what the basis assumes."""

        def discard(self, state):
            self.coverage.discards += 1
            options = list(combinations(state.held, SMALL.thrown))
            return options[int(self._rng.integers(len(options)))]

    against = {}
    for label, kind in (('policy', Bot), ('uniform', Chaotic)):
        against[label] = audit(bot(policy, solved, frozen, seed=1),
                               kind(SMALL, policy, solved, frozen, seed=2),
                               SMALL, seat=Seat.DEALER, hands=HANDS, seed=7)

    crib = [against[label].terms['crib'].gap for label in ('policy', 'uniform')]
    assert crib[0] > crib[1], 'a villain that throws junk must make the hero over-value its crib'
    assert crib[0] - crib[1] > 0.5, f'the swing should be substantial, got {crib[0] - crib[1]:.3f}'

    hand = [against[label].terms['hand'].gap for label in ('policy', 'uniform')]
    assert hand[0] == pytest.approx(hand[1], abs=1e-9), (
        'the hand term reads only the hero\'s own keep, so the villain cannot move it')


def test_the_hand_gap_is_the_show_tables_conditioning_and_nothing_else(policy, solved, frozen):
    """
    The other named approximation (§10.1, §6.3): the table's starter is uniform over the deck minus
    the keep, the hand's over the deck minus all six. Asserted as a sign and a bound, because what
    is being claimed is *which* approximation owns the gap, not its value.
    """
    got = audit(bot(policy, solved, frozen, seed=1), bot(policy, solved, frozen, seed=2),
                SMALL, seat=Seat.DEALER, hands=HANDS, seed=7)
    hand = got.terms['hand']
    assert abs(hand.gap) < 1.0, 'a mini deck bounds this loosely; the standard size is 0.05'
    assert hand.gap < 0, 'removing the two thrown cards from the starter pool raises the show'


def test_the_heels_term_is_exact_where_the_deck_has_no_jack(policy, solved, frozen):
    """The rule applying vacuously, and the one term with no approximation in it to disagree over."""
    got = audit(bot(policy, solved, frozen, seed=1), bot(policy, solved, frozen, seed=2),
                SMALL, seat=Seat.DEALER, hands=200, seed=7)
    assert got.terms['heels'].reported == 0.0
    assert got.terms['heels'].scored == 0.0
    assert got.terms['heels'].agrees


def test_blocking_without_the_opponents_policy_is_worse_than_neither(policy, solved, frozen):
    """
    **The two crib corrections must be applied together** (§10.1). They push opposite ways --
    blocking raises a crib estimate, a villain who throws junk lowers it -- so the marginal's two
    errors were partly cancelling, and removing only one exposes the other.

    This exists because the tempting simplification is exactly the wrong configuration: keep the
    exact inclusion/exclusion, skip the policy weight. Measured at the mini size, that is a *larger*
    disagreement with the rules than averaging the opponent away entirely.
    """
    class Marginal(Discard):
        """M11's crib: blocked against the throw alone, which is what the marginal basis did."""

        def rank(self, held, seat):
            keep = self.crib
            self.crib = _ThrowOnly(keep)
            try:
                return super().rank(held, seat)
            finally:
                self.crib = keep

    both = audit(bot(policy, solved, frozen, seed=1), bot(policy, solved, frozen, seed=2),
                 SMALL, seat=Seat.DEALER, hands=HANDS, seed=7)

    flat = Marginal(SMALL, policy.crib, policy.pegging, policy.shows)
    neither = audit(Bot(SMALL, flat, solved, frozen, seed=1),
                    Bot(SMALL, flat, solved, frozen, seed=2),
                    SMALL, seat=Seat.DEALER, hands=HANDS, seed=7)

    assert abs(both.terms['crib'].gap) > abs(neither.terms['crib'].gap), (
        'blocking against a uniform villain should over-shoot past the marginal it replaced')


class _ThrowOnly:
    """A crib table that blocks only what was thrown -- §10.1's approximation, as one argument."""

    def __init__(self, inner):
        self._inner = inner
        self.width = inner.width

    def begin(self, held, opponent=None, conditioned=False):
        """Nothing to condition on: this one deliberately forgets the hand."""

    def row(self, throw):
        return self._inner.of(throw, throw, None)

    def of(self, throw, held, opponent=None, conditioned=False):
        return self.row(throw)


def test_a_go_after_the_last_lay_is_settled_rather_than_raised():
    """
    The public record cannot show a go, so the located node may still have a stuck seat on turn.

    `window.locate` normalises a pass before each lay; the node it *returns* is whatever the final
    lay reached, and by the time a seat is asked to act the rules may have passed the turn. This
    pins the property directly against the rules at the **standard** size, because that is where it
    bites -- the window is deeper there and a stuck seat at a high count is common, while the mini
    game this module otherwise uses almost never produces one.
    """
    from version_5.src.rules.size import STANDARD

    nodes, root = window.build(STANDARD)
    rng = np.random.default_rng(0)
    into = np.zeros((2, STANDARD.dealt), dtype=np.int64)
    unsettled = settled = 0

    for _ in range(200):
        deal = rules_hand.deal(STANDARD, None, into)
        kept = {seat: deal.held(seat)[:STANDARD.kept] for seat in SEAT_SLOTS}
        board = Play(kept[Seat.PONE], kept[Seat.DEALER], STANDARD)
        while not board.done:
            at = window.locate(nodes, root, board.public)
            if at != window.BEYOND and nodes[at].turn != slot_of(board.turn):
                unsettled += 1
                for _ in range(2):
                    if at == window.BEYOND:
                        break
                    node = nodes[at]
                    if node.turn == slot_of(board.turn) and node.count == board.total:
                        break
                    at = (node.reset_to if board.total == 0 and node.count != 0 else node.pass_to)
                if at != window.BEYOND:
                    node = nodes[at]
                    assert node.turn == slot_of(board.turn)
                    assert node.count == board.total
                    assert node.series == board.laid
                    settled += 1
            legal = board.legal(board.turn)
            board.lay(int(legal[rng.integers(len(legal))]))

    assert unsettled > 0, 'the standard window must produce the case this guards'
    assert settled > 0, 'and some of them must settle onto a real node rather than all leaving'


def test_a_stored_play_serves_identically_to_the_head_it_came_from(policy, solved, frozen):
    """
    **The property that makes storing the play worth anything**: a bot built from a round's stored
    strategy plays the same game as one built from the head that produced it.

    A head costs minutes to solve, so a ladder, a trainer or a review wants to play a board it did
    not solve (§9, §12, §13). That is only sound if the two routes are one policy -- §9.1's rule
    that how a policy is served *is* the policy -- so this pins them card for card over whole hands
    rather than comparing the arrays.
    """
    from version_5.src.model.bot import Served

    flat, offsets = solved.packed_average()
    stored = Served(SMALL, solved.nodes, solved.root,
                    solved.unpack_average(flat, offsets), solved.iterations)

    live = Bot(SMALL, policy, solved, frozen, seed=7)
    replay = Bot(SMALL, policy, stored, frozen, seed=7)

    dealing.seed(4)
    deck, into = None, np.zeros((2, SMALL.dealt), dtype=np.int64)
    checked = 0
    for _ in range(40):
        deal = rules_hand.deal(SMALL, deck, into)
        kept = {seat: deal.held(seat)[:SMALL.kept] for seat in SEAT_SLOTS}
        for bot in (live, replay):
            bot._rng = np.random.default_rng(99)
        one = Play(kept[Seat.PONE], kept[Seat.DEALER], SMALL)
        two = Play(kept[Seat.PONE], kept[Seat.DEALER], SMALL)
        while not one.done:
            view = SolverState.at_play(one, {s: 0 for s in SEAT_SLOTS}, 0,
                                       {Seat.PONE: (), Seat.DEALER: ()}).asked()
            other = SolverState.at_play(two, {s: 0 for s in SEAT_SLOTS}, 0,
                                        {Seat.PONE: (), Seat.DEALER: ()}).asked()
            a, b = live.choose(view), replay.choose(other)
            assert a == b, f'the stored play laid {b} where the head laid {a}'
            one.lay(a)
            two.lay(b)
            checked += 1
    assert checked > 100, 'too few lays to be a test'


def test_a_stored_play_refuses_a_window_it_was_not_built_against(solved):
    """§6.7's opening failure: a strategy keyed on node position, served against another tree."""
    from version_5.src.model.head import unpacked

    flat, offsets = solved.packed_average()
    with pytest.raises(ValueError, match='different window'):
        unpacked(solved.nodes, flat[:-1], offsets)
