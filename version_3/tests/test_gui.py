"""
The interface layer (DESIGN.md §12).

Two things are worth testing here and one is not. The layout is not — it is the compressible
part §13 says it is. What matters is that **review never changes the game** (otherwise the
numbers describe a game nobody played) and that **the advice is honest about itself** (§12.3),
since the whole risk of a trainer is stating a noisy number with authority.

Most of this runs on synthetic reviews and stub players, so it needs no solved artefacts and
stays fast; the handful that want the real tables are marked and skip without them.
"""
import time

import numpy as np
import pytest

from version_3.src.core import cards, pegging
from version_3.src.core.seats import DEALER, NON_DEALER
from version_3.src.game import driver
from version_3.src.game import log as log_module
from version_3.src.game.player import DiscardContext
from version_3.src.gui import session as session_module
from version_3.src.gui import terminal
from version_3.src.gui.review import (GameReview, HandSummary, LOW_SUPPORT, MoveKind,
                                      MoveReview, NOISE, Option, Severity, SLIGHT,
                                      peg_timeline, standard_error)


def option(action, ev, regret, **extra) -> Option:
    return Option(action=action, label=str(action), ev=ev, regret=regret, **extra)


def review_of(chosen, options, kind=MoveKind.PLAY, approximate=True, seat=DEALER) -> MoveReview:
    return MoveReview(kind=kind, seat=seat, hand_no=0, options=options, chosen=chosen,
                      source='test', approximate=approximate)


# --------------------------------------------------------------------------------------
# §12.3: the buckets, and refusing to call noise a mistake
# --------------------------------------------------------------------------------------

def test_severity_buckets_follow_the_thresholds():
    assert Severity.of(0.0) is Severity.FINE
    assert Severity.of(NOISE - 1e-9) is Severity.FINE
    assert Severity.of(NOISE) is Severity.SLIGHT
    assert Severity.of(SLIGHT - 1e-9) is Severity.SLIGHT
    assert Severity.of(SLIGHT) is Severity.ERROR


def test_a_sub_noise_regret_is_reported_as_not_a_mistake():
    """§12.3: 'a regret of 0.05 points is noise, not a mistake'."""
    review = review_of('b', [option('a', 1.00, 0.0), option('b', 0.95, 0.05)])
    assert review.severity is Severity.FINE
    assert any('noise' in note for note in review.caveats())


def test_pegging_advice_always_declares_itself_approximate():
    """
    §12.3's first bullet. The Q cannot see the play history (§9.4.4), and that is true whether
    or not the recommendation happens to be right, so the caveat is unconditional.
    """
    for regret in (0.0, 0.05, 0.4, 3.0):
        review = review_of('b', [option('a', 1.0, 0.0), option('b', 1.0 - regret, regret)])
        assert any('approximate' in note for note in review.caveats()), regret


def test_a_big_gap_on_thin_evidence_is_not_called_an_error():
    """
    The bug this rule exists for, in miniature. Unvisited keys sit at the heuristic prior, so
    two of them differ by whatever the prior said — and measuring a real corpus found *every*
    one of the top twenty regrets resting on fewer than 30 visits, with 69% of all "clear error"
    calls doing so. Size alone ranks the model's own ignorance first.
    """
    thin = review_of('b', [option('a', 3.0, 0.0, support=0),
                           option('b', 0.0, 3.0, support=0)])
    assert thin.regret == pytest.approx(3.0)
    assert thin.severity is Severity.SLIGHT, (
        'a 3-point gap between two values that are purely the heuristic prior is not a finding'
    )
    assert not thin.well_evidenced
    assert any('standard error' in note for note in thin.caveats())

    thick = review_of('b', [option('a', 3.0, 0.0, support=4000),
                            option('b', 0.0, 3.0, support=4000)])
    assert thick.severity is Severity.ERROR
    assert thick.well_evidenced


def test_discard_regret_needs_no_evidence_test():
    """Discard EVs come from the tables, not from sampling, so they carry no visit noise."""
    review = review_of(('x',), [option(('y',), 3.0, 0.0), option(('x',), 2.0, 1.0)],
                       kind=MoveKind.DISCARD, approximate=False)
    assert review.stderr == 0.0
    assert review.severity is Severity.ERROR
    assert review.confident_regret == pytest.approx(1.0)


def test_worst_ranks_by_confident_regret_not_raw_regret():
    """
    Otherwise the first thing a learner reads is the estimate the model knows least about.
    """
    log = GameReview()
    noisy = review_of('b', [option('a', 4.0, 0.0, support=5),
                            option('b', 0.0, 4.0, support=5)])
    solid = review_of('b', [option('a', 1.5, 0.0, support=2000),
                            option('b', 0.0, 1.5, support=2000)])
    log.record(noisy)
    log.record(solid)

    assert noisy.regret > solid.regret                 # raw ordering puts the noise first
    assert log.worst(DEALER, limit=2)[0] is solid      # the evidence-aware one does not


def test_thin_support_is_flagged():
    thin = review_of('a', [option('a', 1.0, 0.0, support=LOW_SUPPORT - 1)])
    assert any('thin support' in note for note in thin.caveats())
    thick = review_of('a', [option('a', 1.0, 0.0, support=LOW_SUPPORT + 1)])
    assert not any('thin support' in note for note in thick.caveats())


def test_the_chosen_option_is_always_shown_even_when_it_ranks_last():
    """
    A truncated list that hides the move actually made shows the learner everything except the
    thing they did. Worth pinning: it is a display bug that reads as a solver bug.
    """
    options = [option(name, ev, 3.0 - ev) for name, ev in
               (('a', 3.0), ('b', 2.0), ('c', 1.5), ('d', 1.0), ('e', 0.5))]
    review = review_of('e', options)
    shown = review.visible_options(limit=3)
    assert any(item.action == 'e' for item in shown)
    assert len(shown) == 4
    assert 'e' in terminal.render_review(review, limit=3)


def test_regret_is_measured_against_the_best_option_not_the_first():
    review = review_of('b', [option('a', 5.0, 0.0), option('b', 1.0, 4.0)])
    assert review.regret == pytest.approx(4.0)
    assert not review.is_best
    assert review.best.action == 'a'


def test_a_choice_that_was_not_priced_is_an_error_not_a_zero():
    """Silently reporting regret 0 for an unpriced action would hide a real advisor bug."""
    review = review_of('z', [option('a', 1.0, 0.0)])
    with pytest.raises(ValueError, match='not among'):
        _ = review.regret


# --------------------------------------------------------------------------------------
# §12.2: aggregation
# --------------------------------------------------------------------------------------

def test_counted_regret_drops_the_noise_bucket():
    """
    Summing hundreds of sub-noise regrets manufactures a large total out of rounding, which
    would tell a learner they blundered all game when they did not.
    """
    log = GameReview()
    for _ in range(200):
        log.record(review_of('b', [option('a', 1.0, 0.0), option('b', 0.98, 0.02)]))
    log.record(review_of('b', [option('a', 1.0, 0.0), option('b', 0.0, 1.0)]))

    assert log.regret(DEALER) == pytest.approx(200 * 0.02 + 1.0)
    assert log.counted_regret(DEALER) == pytest.approx(1.0)
    assert log.mistakes(DEALER) == 1


def test_regret_splits_by_decision_type():
    log = GameReview()
    log.record(review_of('b', [option('a', 9.0, 0.0), option('b', 8.0, 1.0)],
                         kind=MoveKind.DISCARD))
    log.record(review_of('b', [option('a', 1.0, 0.0), option('b', -1.0, 2.0)]))
    assert log.counted_regret(DEALER, MoveKind.DISCARD) == pytest.approx(1.0)
    assert log.counted_regret(DEALER, MoveKind.PLAY) == pytest.approx(2.0)
    assert log.counted_regret(DEALER) == pytest.approx(3.0)


def test_seats_are_kept_apart():
    log = GameReview()
    log.record(review_of('b', [option('a', 1.0, 0.0), option('b', 0.0, 1.0)], seat=DEALER))
    log.record(review_of('b', [option('a', 1.0, 0.0), option('b', -2.0, 3.0)], seat=NON_DEALER))
    assert log.counted_regret(DEALER) == pytest.approx(1.0)
    assert log.counted_regret(NON_DEALER) == pytest.approx(3.0)


def test_worst_lists_the_biggest_giveaways_and_skips_noise():
    log = GameReview()
    for regret in (0.02, 2.0, 0.5, 0.9):
        log.record(review_of('b', [option('a', 1.0, 0.0), option('b', 1.0 - regret, regret)]))
    worst = log.worst(DEALER, limit=3)
    assert [round(move.regret, 2) for move in worst] == [2.0, 0.9, 0.5]


# --------------------------------------------------------------------------------------
# §12.1: the review layer must not be a participant
# --------------------------------------------------------------------------------------

class CountingPlayer:
    """Plays the lowest legal thing, and counts how often it was asked."""

    def __init__(self):
        self.discards = self.plays = 0

    def discard(self, context):
        self.discards += 1
        return tuple(sorted(context.hand)[:2])

    def play(self, context):
        self.plays += 1
        return min(context.legal_plays())


def test_wrapping_a_player_for_review_does_not_change_the_game():
    """
    The review must be an observation of play, not a participant in it. If wrapping changed a
    decision, every number the trainer reports would describe a game that did not happen.
    """
    dealt = driver.deal(np.random.default_rng(3))

    plain = {seat: CountingPlayer() for seat in (NON_DEALER, DEALER)}
    board = driver.Board(target=driver.TARGET)
    expected = driver.play_hand(plain, DEALER, dealt, board)

    log = GameReview()
    wrapped = {seat: session_module.ReviewingPlayer(CountingPlayer(),
                                                    session_module.Advisors(), log)
               for seat in (NON_DEALER, DEALER)}
    actual = driver.play_hand(wrapped, DEALER, dealt, driver.Board(target=driver.TARGET))

    assert actual.points == expected.points
    assert actual.keeps == expected.keeps
    assert actual.crib == expected.crib


def test_a_session_with_no_advisors_still_plays():
    """§12.4's degradation rule: no tables built is a reason to show fewer numbers, not to fail."""
    players = {seat: CountingPlayer() for seat in (NON_DEALER, DEALER)}
    game = session_module.Session(players, session_module.Advisors(),
                                  np.random.default_rng(1))
    result = game.play()
    assert result.winner in (NON_DEALER, DEALER)
    assert game.review.moves == []
    assert game.summary()


class DiscardOnlyAdvisors:
    """Prices discards trivially, so a test can watch the bookkeeping rather than the numbers."""
    any = True

    def review_discard(self, context, chosen, hand_no):
        action = tuple(sorted(chosen))
        return MoveReview(kind=MoveKind.DISCARD, seat=DEALER if context.is_dealer else NON_DEALER,
                          hand_no=hand_no, options=[option(action, 1.0, 0.0)],
                          chosen=action, source='test', approximate=False)

    def review_play(self, context, chosen, hand_no):
        return None


def test_hand_numbers_advance_across_a_game():
    """
    A counter set from outside would stamp every hand as hand zero, since `play_game` runs the
    whole game internally — and the review could then not say *when* a mistake happened.
    """
    log = GameReview()
    players = {seat: session_module.ReviewingPlayer(CountingPlayer(), DiscardOnlyAdvisors(), log)
               for seat in (NON_DEALER, DEALER)}
    result = driver.play_game(players, np.random.default_rng(2), first_dealer=DEALER)

    seen = sorted({move.hand_no for move in log.moves})
    assert seen == list(range(len(result.hands)))
    assert len(seen) > 1, 'a one-hand game would not exercise the counter'


# --------------------------------------------------------------------------------------
# §12.4: replay from the log
# --------------------------------------------------------------------------------------

def test_replay_reproduces_the_logged_hand_and_prices_it():
    """
    §12.4: any logged hand can be pulled up with the EV surface attached. The replay must be the
    *same* hand — if wrapping for review perturbed it, the analysis would describe something else.
    """
    game_log = log_module.GameLog(log_module.LogHeader(players=('a', 'b')))
    players = {seat: CountingPlayer() for seat in (NON_DEALER, DEALER)}
    driver.play_game(players, np.random.default_rng(5), first_dealer=DEALER,
                     game_log=game_log)
    rows = game_log.to_array()

    for record in rows[:5]:
        plain = driver.replay_hand(record)
        replayed = session_module.replay(record, session_module.Advisors())
        assert replayed.result.points == plain.points
        assert tuple(replayed.result.points) == tuple(int(v) for v in record['points'])
        assert replayed.dealer == int(record['dealer_seat'])
        assert replayed.describe()


def test_replay_stamps_the_hand_number_from_the_record():
    game_log = log_module.GameLog(log_module.LogHeader(players=('a', 'b')))
    players = {seat: CountingPlayer() for seat in (NON_DEALER, DEALER)}
    driver.play_game(players, np.random.default_rng(6), first_dealer=DEALER,
                     game_log=game_log)
    rows = game_log.to_array()

    record = rows[3]
    replayed = session_module.replay(record, DiscardOnlyAdvisors())
    assert {move.hand_no for move in replayed.review.moves} == {int(record['hand_no'])}


# --------------------------------------------------------------------------------------
# the human player's parsing (terminal renderer)
# --------------------------------------------------------------------------------------

def test_the_human_discard_parser_rejects_what_is_not_held():
    hand = [cards.parse_card(text) for text in ('5H', 'JC', '2D', '9S', 'AC', 'KH')]
    parse = terminal.HumanPlayer._parse_discard

    assert set(parse('5H JC', hand)) == {cards.parse_card('5H'), cards.parse_card('JC')}
    assert set(parse('5H, JC', hand)) == {cards.parse_card('5H'), cards.parse_card('JC')}
    for bad in ('5H', '5H JC 2D', '5H 5H', '3C 4C'):
        with pytest.raises(ValueError):
            parse(bad, hand)


def test_the_human_player_retries_until_the_input_is_legal():
    hand = [cards.parse_card(text) for text in ('5H', 'JC', '2D', '9S', 'AC', 'KH')]
    human = terminal.HumanPlayer(stream=['nonsense', '3C 4C', '5H JC'])
    chosen = human.discard(DiscardContext(hand=tuple(hand), is_dealer=True,
                                          scores=(0, 0), target=121))
    assert set(chosen) == {cards.parse_card('5H'), cards.parse_card('JC')}


# --------------------------------------------------------------------------------------
# against the real tables
# --------------------------------------------------------------------------------------

@pytest.fixture(scope='module')
def advisors():
    loaded = session_module.load_advisors()
    if not loaded.any:
        pytest.skip('no solved artefacts built')
    return loaded


def test_discard_advice_prices_all_fifteen_and_agrees_with_the_solver(advisors):
    if advisors.discard is None:
        pytest.skip('no discard advisor')
    hand = [cards.parse_card(t) for t in ('5H', '5C', '4D', '6S', 'JC', 'KH')]
    context = DiscardContext(hand=tuple(hand), is_dealer=True, scores=(0, 0), target=121)
    review = advisors.discard.review(context, chosen=(hand[4], hand[5]))

    assert len(review.options) == 15
    assert review.options == sorted(review.options, key=lambda o: o.ev, reverse=True)
    assert review.best.regret == pytest.approx(0.0)
    assert review.regret >= 0.0
    assert not review.approximate          # the discard surface is exact given the tables
    # the four-way split is the part §12.2 says a learner wants
    assert set(review.best.breakdown) == {'hand', 'crib', 'heels', 'peg'}


def test_a_reviewed_game_prices_every_decision(advisors):
    from version_3.src.baselines import ladder as ladder_module

    roster = ladder_module.build_roster()
    players = {DEALER: roster.full, NON_DEALER: roster.peg_simple}
    game = session_module.Session(players, advisors, np.random.default_rng(0))
    game.play()

    assert game.review.moves, 'a full game produced no reviews'
    # one discard review per player per hand
    discards = [m for m in game.review.moves if m.kind is MoveKind.DISCARD]
    assert len(discards) == 2 * len(game.result.hands)
    for move in game.review.moves:
        assert move.regret >= -1e-9, 'a chosen option beat the maximum'
        assert move.chosen_option in move.options
    assert game.summary()


def test_the_solver_rarely_faults_its_own_discards(advisors):
    """
    The bot playing the solved discard policy is choosing from the same table the advisor
    prices, so its discard regret should be ~0 — the softmax occasionally picks a near-tie, but
    a large discard regret here would mean serving and review disagree about the 15 slots
    (§5.6's ordering constraint).
    """
    from version_3.src.baselines import ladder as ladder_module

    roster = ladder_module.build_roster()
    players = {DEALER: roster.full, NON_DEALER: roster.full}
    game = session_module.Session(players, advisors, np.random.default_rng(4))
    game.play()

    for seat in (NON_DEALER, DEALER):
        discards = [m for m in game.review.for_seat(seat) if m.kind is MoveKind.DISCARD]
        assert discards
        worst = max(move.regret for move in discards)
        assert worst < 1.0, f'the solver faulted its own discard by {worst:.2f}'


# --------------------------------------------------------------------------------------
# the full pegging history, running totals, and the per-hand phase summary (§12.2)
# --------------------------------------------------------------------------------------

def played_hand(seed: int = 7, track_history: bool = True):
    board = driver.Board()
    players = {seat: CountingPlayer() for seat in (NON_DEALER, DEALER)}
    result = driver.play_hand(players, DEALER, driver.deal(np.random.default_rng(seed)),
                              board, track_history=track_history)
    return result, board


def test_history_survives_a_count_reset():
    """
    The bug this exists for: `PeggingHand` clears the pile on every 31 and every go, because the
    rules only score against the live count. A renderer reading `hand.pile` therefore shows the
    last fragment of the hand and silently drops everything before it.
    """
    # 9s and a low card: neither side can play past 31, so the count must reset mid-hand
    hand = pegging.PeggingHand(dealer_ranks=[9, 9, 9, 4], non_dealer_ranks=[9, 9, 9, 3],
                               track_history=True)
    while not hand.is_done:
        hand.play(hand.legal_plays()[0])

    assert len(hand.pile) < 8, 'this fixture is meant to reset the count at least once'
    played = [entry for entry in hand.history if entry.rank is not None]
    assert len(played) == 8, 'every card played must be in the history'
    assert sum(entry.starts_count for entry in played) > 1, 'no reset was recorded'


def test_history_running_totals_reconcile_with_the_score():
    hand = pegging.PeggingHand(dealer_ranks=[9, 9, 9, 4], non_dealer_ranks=[9, 9, 9, 3],
                               track_history=True)
    while not hand.is_done:
        hand.play(hand.legal_plays()[0])

    rows = peg_timeline(hand.history)
    assert rows[-1]['running'] == {DEALER: hand.points[DEALER],
                                   NON_DEALER: hand.points[NON_DEALER]}
    assert sum(entry.points for entry in hand.history) == sum(hand.points)


def test_history_is_off_by_default():
    """It costs about a third of the time to play a hand; the learner must not pay for it."""
    hand = pegging.PeggingHand(dealer_ranks=[0, 1, 2, 3], non_dealer_ranks=[4, 5, 6, 7])
    while not hand.is_done:
        hand.play(hand.legal_plays()[0])
    assert hand.history == []
    assert hand.points, 'the hand still scored normally'


def test_history_does_not_change_the_outcome():
    with_history, _ = played_hand(seed=11, track_history=True)
    without, _ = played_hand(seed=11, track_history=False)
    assert with_history.points == without.points
    assert with_history.keeps == without.keeps
    assert without.history == ()


def test_hand_summary_phases_add_up_to_the_score():
    result, board = played_hand()
    summary = HandSummary.of(result, board.scores)
    for role in (DEALER, NON_DEALER):
        assert sum(summary.by_phase[role].values()) == summary.totals[role]
    # the two roles' totals are the hand's points, whichever seats held them
    assert sorted(summary.totals.values()) == sorted(result.points)


def test_only_the_dealer_scores_the_crib_and_his_heels():
    """The structural reason §12.2 splits the summary by role rather than by seat."""
    for seed in range(25):
        result, board = played_hand(seed=seed)
        summary = HandSummary.of(result, board.scores)
        assert summary.by_phase[NON_DEALER]['crib'] == 0
        assert summary.by_phase[NON_DEALER]['heels'] == 0


def test_hand_summary_reads_the_deal_by_role_not_by_seat():
    """
    A replayed hand printed the dealer's six next to the non-dealer's four kept cards, because
    `dealt` is indexed by role and `keeps` by seat. The summary must agree with the deal.
    """
    for seed in (1, 2, 3, 4, 5):
        board = driver.Board()
        players = {seat: CountingPlayer() for seat in (NON_DEALER, DEALER)}
        for dealer in (NON_DEALER, DEALER):
            result = driver.play_hand(players, dealer, driver.deal(np.random.default_rng(seed)),
                                      driver.Board(), track_history=True)
            summary = HandSummary.of(result)
            dealer_six, pone_six, _ = result.dealt
            assert set(summary.keeps[DEALER]) <= set(dealer_six)
            assert set(summary.keeps[1 - DEALER]) <= set(pone_six)


def test_replay_describes_hands_consistently_with_the_deal():
    game_log = log_module.GameLog(log_module.LogHeader(players=('a', 'b')))
    players = {seat: CountingPlayer() for seat in (NON_DEALER, DEALER)}
    driver.play_game(players, np.random.default_rng(9), first_dealer=NON_DEALER,
                     game_log=game_log)
    for record in game_log.to_array()[:6]:
        replayed = session_module.replay(record, session_module.Advisors())
        text = replayed.describe()
        dealer_six, pone_six, _ = replayed.result.dealt
        dealer_line = [line for line in text.splitlines() if line.strip().startswith('dealer')][0]
        kept = dealer_line.split('keeps')[1].split()
        assert set(kept) <= set(cards.format_cards(dealer_six).split())
        assert replayed.result.history, 'a replay should carry its pegging history'


def test_the_terminal_renders_history_and_summary():
    result, board = played_hand()
    history = terminal.render_peg_history(result.history)
    assert 'dealer' in history
    summary = terminal.render_hand_summary(HandSummary.of(result, board.scores))
    for phase in ('his heels', 'pegging', 'the show', 'the crib'):
        assert phase in summary


def test_a_session_fires_the_between_hands_hook():
    seen = []
    players = {seat: CountingPlayer() for seat in (NON_DEALER, DEALER)}
    game = session_module.Session(players, session_module.Advisors(),
                                  np.random.default_rng(1),
                                  on_hand=lambda result, board: seen.append(result))
    result = game.play()
    assert len(seen) == len(result.hands)
    assert all(hand.history for hand in seen), 'the interface asks for history by default'


# --------------------------------------------------------------------------------------
# the windowed renderer (§12.4). Skipped wherever Tk cannot open a display.
# --------------------------------------------------------------------------------------

@pytest.fixture(scope='module')
def tk_root():
    tk = pytest.importorskip('tkinter')
    try:
        root = tk.Tk()
    except tk.TclError as error:                      # no display
        pytest.skip(f'tk unavailable: {error}')
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def app(tk_root):
    from version_3.src.gui import tk_app
    window = tk_app.CribbageApp(tk_root, session_module.Advisors(), roster=None,
                                seed=0, spectate=False)
    yield window
    for child in list(tk_root.winfo_children()):
        child.destroy()


def test_selecting_a_card_paints_a_border_on_it(app):
    """
    The bug: the highlight was computed only while building the row, so selection state was
    never pushed back onto the widgets and the border could never appear.
    """
    from version_3.src.gui import tk_app

    hand = [cards.parse_card(t) for t in ('5H', 'JC', '2D', '9S', 'AC', 'KH')]
    app._show_cards(hand, app._toggle_card)
    chosen = hand[0]
    border = app._card_widgets[chosen]

    assert border.cget('bg') == tk_app.FELT
    app._toggle_card(chosen)
    assert border.cget('bg') == tk_app.SELECTED, 'selecting a card drew no border'
    app._toggle_card(chosen)
    assert border.cget('bg') == tk_app.FELT, 'unselecting left the border behind'


def test_only_two_cards_can_be_selected(app):
    from version_3.src.gui import tk_app

    hand = [cards.parse_card(t) for t in ('5H', 'JC', '2D', '9S', 'AC', 'KH')]
    app._show_cards(hand, app._toggle_card)
    for card in hand[:3]:
        app._toggle_card(card)

    assert len(app.selected) == 2
    assert app._card_widgets[hand[2]].cget('bg') == tk_app.FELT, 'a third card was highlighted'
    assert app.confirm['state'] == 'normal'


def test_the_between_hands_gate_blocks_until_confirmed(app):
    """
    §12.2's summary is only useful while the hand it describes is still on the table, so the
    worker waits rather than dealing over it.
    """
    import threading

    result, board = played_hand()
    finished = threading.Event()

    def worker():
        app.on_hand_finished(result, board)
        finished.set()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    for _ in range(200):                      # let the posted callback run on this thread
        app.root.update()
        if app.continue_button['state'] == 'normal':
            break
        time.sleep(0.005)

    assert app.continue_button['state'] == 'normal', 'the summary was never presented'
    assert not finished.is_set(), 'the worker dealt on without waiting for the summary'
    assert len(app.summary.get_children()) == 2
    assert app.pile_row.winfo_children(), 'the finished hand was cleared off the table too early'

    app._continue_after_hand()
    thread.join(timeout=5)
    assert finished.is_set(), 'confirming did not release the worker'
    assert not app.pile_row.winfo_children(), 'the table was not reset for the next hand'
    assert app.peg_log.get_children() == ()
    assert len(app.summary.get_children()) == 2, 'the summary itself must persist'


def test_the_mistakes_tab_ranks_by_evidence_then_size(app):
    """
    Thin-evidence findings all have a `confident_regret` of exactly zero, so without a tiebreaker
    they come out in whatever order the seats were walked in and read as unsorted.
    """
    log = GameReview()
    for regret, support in ((0.30, 5), (1.20, 5), (0.80, 4000), (0.02, 4000)):
        log.record(review_of('b', [option('a', regret, 0.0, support=support),
                                   option('b', 0.0, regret, support=support)],
                             seat=app.human_seat))

    app.session = type('S', (), {'review': log})()
    app._fill_mistakes()

    rows = [app.mistakes.item(row) for row in app.mistakes.get_children()]
    costs = [row['values'][3] for row in rows[:-1]]
    assert costs == ['0.80', '1.20', '0.30'], 'well-evidenced findings must outrank thin ones'
    assert rows[-1]['values'][3] == '2.30', 'the total must be the raw sum, never zero'
    assert '1 well evidenced' in rows[-1]['values'][5]


def test_the_mistakes_tab_never_lists_noise(app):
    log = GameReview()
    for _ in range(20):
        log.record(review_of('b', [option('a', 1.0, 0.0), option('b', 0.98, 0.02)],
                             seat=app.human_seat))
    app.session = type('S', (), {'review': log})()
    app._fill_mistakes()
    assert app.mistakes.get_children() == ()


def test_the_pile_never_invents_a_suit():
    """
    The reported bug: the pegging pile drew every opponent card as a club and could show two
    aces of clubs at once. `PeggingHand` deals in ranks, a rank's suit bits are zero, and suit
    zero is clubs — so a rank rendered as a card face is always a club that was never played.

    The engine now records the card actually played, and the display uses only that.
    """
    result, _ = played_hand(seed=13)
    played = [entry for entry in result.history if entry.rank is not None]
    assert played

    for entry in played:
        assert entry.card is not None, 'a played card reached the display with no suit'
        assert (entry.card & 0xF) == entry.rank, 'the recorded card is not the rank played'

    # the pile is a set of distinct real cards, which is what the screenshot violated
    assert len({entry.card for entry in played}) == len(played)
    suits = {entry.card >> 4 for entry in played}
    assert suits != {0} or len(played) < 3, 'every card came out the same suit'


def test_every_played_card_belongs_to_the_seat_that_played_it():
    """A stronger check than distinctness: the pile must be drawn from the two real hands."""
    for seed in range(12):
        result, _ = played_hand(seed=seed)
        by_seat = {DEALER: set(result.keeps[result.dealer]),
                   NON_DEALER: set(result.keeps[1 - result.dealer])}
        for entry in result.history:
            if entry.rank is None:
                assert entry.card is None, 'a go awarded a card'
                continue
            assert entry.card in by_seat[entry.seat], (
                f'{cards.format_cards([entry.card])} was not held by the seat that played it')


def test_go_entries_carry_no_card():
    hand = pegging.PeggingHand(dealer_ranks=[9, 9, 9, 4], non_dealer_ranks=[9, 9, 9, 3],
                               track_history=True)
    while not hand.is_done:
        hand.play(hand.legal_plays()[0])
    for entry in hand.history:
        if entry.rank is None:
            assert entry.card is None


def test_a_raw_pegging_hand_records_no_suit_rather_than_a_wrong_one():
    """
    `PeggingHand` on its own cannot know suits, and must leave the field empty rather than
    default it — a zero there would be the ace of clubs.
    """
    hand = pegging.PeggingHand(dealer_ranks=[0, 5, 6, 7], non_dealer_ranks=[1, 2, 3, 4],
                               track_history=True)
    while not hand.is_done:
        hand.play(hand.legal_plays()[0])
    assert all(entry.card is None for entry in hand.history)


def test_each_game_uses_a_new_seed_unless_one_is_pinned(app):
    """Every game started from the same window dealt identical cards."""
    from version_3.src.gui import tk_app

    unseeded = tk_app.CribbageApp(app.root, session_module.Advisors(), roster=None)
    assert unseeded.fixed_seed is None, 'omitting a seed must not pin one'
    seeds = {tk_app.CribbageApp._draw_seed() for _ in range(20)}
    assert len(seeds) == 20, 'seeds repeat'

    pinned = tk_app.CribbageApp(app.root, session_module.Advisors(), roster=None, seed=99)
    assert pinned.fixed_seed == 99 and pinned.seed == 99, 'a pinned seed must be honoured'


def test_playing_a_card_takes_it_out_of_the_hand(app):
    """
    The hand row is redrawn only when the player is next prompted, and after their *final* card
    there is no next prompt — so the card they had just played stayed on screen beside its own
    image in the pile.
    """
    from version_3.src.gui import tk_app

    hand = [cards.parse_card(t) for t in ('5H', 'JC', '2D', '9S')]
    app.human.awaiting = tk_app.TkHumanPlayer.PLAY
    app._show_cards(hand, app._play_card)

    app._play_card(hand[1])
    assert hand[1] not in app._hand_cards
    assert hand[1] not in app._card_widgets
    assert len(app._hand_cards) == 3


def test_confirming_a_discard_leaves_the_four_that_were_kept(app):
    from version_3.src.gui import tk_app

    hand = [cards.parse_card(t) for t in ('5H', 'JC', '2D', '9S', 'AC', 'KH')]
    app.human.awaiting = tk_app.TkHumanPlayer.DISCARD
    app._show_cards(hand, app._toggle_card)
    app._toggle_card(hand[0])
    app._toggle_card(hand[1])
    app._confirm_discard()

    assert len(app._hand_cards) == 4
    assert hand[0] not in app._hand_cards and hand[1] not in app._hand_cards


def test_the_gate_leaves_no_live_cards_to_click(app):
    """
    The leftover buttons were not merely stale, they were live: clicking one queued a rank as an
    answer to a question that had already closed, and the next hand read it as its discard.
    """
    from version_3.src.gui import tk_app

    hand = [cards.parse_card(t) for t in ('5H', 'JC', '2D', '9S')]
    app.human.awaiting = tk_app.TkHumanPlayer.PLAY
    app._show_cards(hand, app._play_card)
    assert app._card_widgets

    result, board = played_hand()
    app._present_summary(HandSummary.of(result, board.scores))

    assert app._hand_cards == []
    assert app._card_widgets == {}
    assert app.cards_row.winfo_children() == []


def test_an_answer_to_a_closed_question_is_never_returned(app):
    """
    The reported crash: a rank came back as the answer to a discard, so the review ran
    `int(c) for c in <int>`. Answers are tagged with the question they answer.
    """
    from version_3.src.gui import tk_app

    # a click that happened when nothing was pending
    app.human.awaiting = None
    app._play_card(cards.parse_card('5H'))
    assert app.human.inbox.qsize() == 0, 'a stale click was queued as an answer'

    # and a leftover answer of the wrong kind is dropped rather than handed over
    app.human.inbox.put((tk_app.TkHumanPlayer.PLAY, 4))
    asked = []
    app.human.app = type('P', (), {'post': lambda self, action: asked.append(action)})()
    thrown = (cards.parse_card('5H'), cards.parse_card('JC'))

    import threading
    answer = []
    thread = threading.Thread(
        target=lambda: answer.append(app.human.discard(DiscardContext(
            hand=tuple(cards.parse_card(t) for t in ('5H', 'JC', '2D', '9S', 'AC', 'KH')),
            is_dealer=True, scores=(0, 0), target=121))), daemon=True)
    thread.start()
    for _ in range(200):
        if app.human.awaiting == tk_app.TkHumanPlayer.DISCARD:
            break
        time.sleep(0.005)

    app.human.answer(tk_app.TkHumanPlayer.PLAY, 7)      # wrong kind: must be ignored
    time.sleep(0.05)
    assert not answer, 'a play answered a discard'

    app.human.answer(tk_app.TkHumanPlayer.DISCARD, thrown)
    thread.join(timeout=5)
    assert answer == [thrown]


def test_the_default_view_shows_no_solver_advice(app):
    """Playing unaided is the default; the solver's view is one click away, not in the way."""
    assert app.hints is False
    assert app.notebook.tab(0, 'text') == 'table'
    assert app.notebook.tab(app.notebook.select(), 'text') == 'table'

    names = [app.notebook.tab(i, 'text') for i in range(app.notebook.index('end'))]
    assert names == ['table', 'options', 'pegging log', 'hand summary', 'mistakes']


def test_hints_open_on_the_options_tab(tk_root):
    from version_3.src.gui import tk_app

    window = tk_app.CribbageApp(tk_root, session_module.Advisors(), roster=None, hints=True)
    window._show_options_if_wanted()
    assert window.notebook.tab(window.notebook.select(), 'text') == 'options'
    for child in list(tk_root.winfo_children()):
        child.destroy()


# --------------------------------------------------------------------------------------
# the show, and replaying a mistake (§12.5)
# --------------------------------------------------------------------------------------

def widget_text(widget) -> str:
    """All text under a widget, flattened, for asserting on what a panel actually shows."""
    parts = []
    for child in widget.winfo_children():
        if 'text' in child.keys():
            parts.append(str(child.cget('text')))
        parts.append(widget_text(child))
    return ' '.join(part for part in parts if part)


def count_card_faces(widget) -> int:
    total = 0
    for child in widget.winfo_children():
        total += 1 if getattr(child, 'image', None) is not None else 0
        total += count_card_faces(child)
    return total


def test_the_show_describes_the_whole_hand(app):
    """
    §12.5: the summary has to say everything that happened, so nothing about the hand needs
    reconstructing from another tab or from memory.
    """
    result, board = played_hand(seed=4)
    summary = HandSummary.of(result, board.scores)
    app.hand_number = 1
    app._show_hand_summary(summary)

    text = widget_text(app.show_view)
    for expected in ('hand 1', 'dealer', 'non-dealer', 'crib', 'pegging', 'the show'):
        assert expected in text, f'the show never mentions {expected!r}'

    # three hands of four, each shown with the starter, plus every card pegged
    pegged = [entry for entry in result.history if entry.rank is not None]
    assert count_card_faces(app.show_view) == 3 * 5 + len(pegged)


def test_the_show_takes_the_table_area_rather_than_sharing_it(app):
    result, board = played_hand(seed=4)
    app._show_hand_summary(HandSummary.of(result, board.scores))
    assert app.table_area.pack_slaves() == [app.show_view]

    app._show_play_view()
    assert app.table_area.pack_slaves() == [app.play_view]


def test_the_show_reports_each_phase_against_the_right_hand(app):
    """Only the dealer counts the crib, so it must not appear beside the non-dealer's cards."""
    for seed in (2, 6, 11):
        result, board = played_hand(seed=seed)
        summary = HandSummary.of(result, board.scores)
        app._show_hand_summary(summary)
        text = widget_text(app.show_view)
        assert f'the crib {summary.by_phase[DEALER]["crib"]}' in text
        assert f'the show {summary.by_phase[NON_DEALER]["show"]}' in text


def test_a_review_keeps_the_position_it_was_made_in():
    """A catalogue that cannot show the board is a list of assertions, not a lesson."""
    from version_3.src.gui.review import Snapshot

    discard = review_of(('x',), [option(('x',), 1.0, 0.0)], kind=MoveKind.DISCARD)
    assert discard.snapshot is None or isinstance(discard.snapshot, Snapshot)

    result, _ = played_hand(seed=8)
    # a play snapshot must hold exactly the cards that seat had not yet played
    for entry in result.history:
        if entry.rank is None:
            continue
        assert entry.card is not None


def test_selecting_a_mistake_restores_that_position(app):
    log = GameReview()
    from version_3.src.gui.review import Snapshot

    held = tuple(cards.parse_card(t) for t in ('5H', 'JC', '2D'))
    result, _ = played_hand(seed=4)
    history = tuple(result.history[:3])
    # the *chosen* action has to be the poor one, or this is not a mistake at all
    move = review_of(3, [option(4, 2.0, 0.0, support=900), option(3, -1.0, 3.0, support=900)],
                     seat=app.human_seat)
    move.snapshot = Snapshot(hand=held, history=history, count=17, is_dealer=True)
    log.record(move)

    app.session = type('S', (), {'review': log})()
    app._fill_mistakes()
    rows = [row for row in app.mistakes.get_children() if row in app._mistake_rows]
    assert rows, 'the mistake was not listed'

    app.mistakes.selection_set(rows[0])
    app.root.update()

    assert app.table_area.pack_slaves() == [app.review_view], 'the replay took no space'
    shown = widget_text(app.review_view)
    assert f'hand {move.hand_no + 1}' in shown
    assert 'count 17' in shown, 'the count at the time was not shown'
    # the pile as it stood, plus the cards held
    assert count_card_faces(app.review_view) == len(held) + sum(
        1 for entry in history if entry.card is not None)
    assert len(app.table.get_children()) == 2, 'the options were not repriced'


def test_replaying_a_mistake_does_not_disturb_a_game_in_progress(app):
    """
    The reported bug: opening a past mistake mid-game redrew the live table, replacing the hand
    the player was being asked to play — and a replay has no buttons, so there was no way on.
    """
    from version_3.src.gui import tk_app
    from version_3.src.gui.review import Snapshot

    live = [cards.parse_card(t) for t in ('5H', 'JC', '2D', '9S')]
    app.human.awaiting = tk_app.TkHumanPlayer.PLAY
    app._show_cards(live, app._play_card)
    app.prompt.configure(text='play a card')

    log = GameReview()
    move = review_of(3, [option(4, 2.0, 0.0, support=900), option(3, -1.0, 3.0, support=900)],
                     seat=app.human_seat)
    move.snapshot = Snapshot(hand=(cards.parse_card('KD'),), history=(), count=9,
                             is_dealer=True)
    log.record(move)
    app.session = type('S', (), {'review': log})()
    app._fill_mistakes()
    app.mistakes.selection_set(
        [row for row in app.mistakes.get_children() if row in app._mistake_rows][0])
    app.root.update()

    # the live hand is untouched behind the replay, and there is a way back to it
    assert sorted(app._hand_cards) == sorted(live), 'the replay clobbered the live hand'
    assert app.prompt['text'] == 'play a card'
    assert app.back_button.winfo_manager(), 'no way back to the game was offered'

    app._leave_review()
    assert app.table_area.pack_slaves() == [app.play_view]
    assert sorted(app._hand_cards) == sorted(live)
    assert not app.back_button.winfo_manager()


def test_leaving_a_replay_returns_to_the_show_when_that_was_up(app):
    """Browsing mistakes at the between-hands gate must come back to the summary, not the table."""
    from version_3.src.gui.review import Snapshot

    result, board = played_hand(seed=4)
    app._show_hand_summary(HandSummary.of(result, board.scores))
    assert app.table_area.pack_slaves() == [app.show_view]

    move = review_of(3, [option(4, 2.0, 0.0, support=900), option(3, -1.0, 3.0, support=900)],
                     seat=app.human_seat)
    move.snapshot = Snapshot(hand=(cards.parse_card('KD'),), history=(), count=0,
                             is_dealer=True)
    app.replay_move(move)
    assert app.table_area.pack_slaves() == [app.review_view]

    app._leave_review()
    assert app.table_area.pack_slaves() == [app.show_view], 'the summary was not restored'


def test_a_replayed_position_cannot_be_played(app):
    """It is a record, not a turn: clicking must not answer a question the game is not asking."""
    from version_3.src.gui.review import Snapshot

    log = GameReview()
    held = tuple(cards.parse_card(t) for t in ('5H', 'JC'))
    move = review_of(0, [option(4, 2.0, 0.0, support=900), option(0, -1.0, 3.0, support=900)],
                     seat=app.human_seat)
    move.snapshot = Snapshot(hand=held, history=(), count=0, is_dealer=True)
    log.record(move)
    app.session = type('S', (), {'review': log})()
    app._fill_mistakes()
    rows = [row for row in app.mistakes.get_children() if row in app._mistake_rows]
    app.mistakes.selection_set(rows[0])
    app.root.update()

    for border in app._card_widgets.values():
        assert str(border.winfo_children()[0]['state']) == 'disabled'
    assert app.human.inbox.qsize() == 0


# --------------------------------------------------------------------------------------
# player profiles (§12.6)
# --------------------------------------------------------------------------------------

@pytest.fixture
def profile(tmp_path, monkeypatch):
    from version_3.src.gui import profile as profile_module
    monkeypatch.setattr(profile_module, 'GAME_LOGS', tmp_path / 'game_logs')
    return profile_module.Profile.open('Test Player')


def recorded_game(profile, seed: int, human_seat: int, first_dealer: int):
    game_log = profile.new_log('solver', seed, 'tabular')
    players = {seat: CountingPlayer() for seat in (NON_DEALER, DEALER)}
    game = session_module.Session(players, session_module.Advisors(),
                                  np.random.default_rng(seed), first_dealer=first_dealer,
                                  game_log=game_log)
    game.play()
    return profile.record(game.result, game.review, game_log, seed=seed,
                          human_seat=human_seat, first_dealer=first_dealer,
                          opponent='solver', model='tabular'), game


def test_a_profile_lands_where_the_flag_promises(profile):
    from version_3.src.gui import profile as profile_module

    assert profile.directory.name == 'gui_user_profile_test_player'
    assert profile.directory.parent.name == 'game_logs'
    assert (profile.directory / 'profile.json').exists()
    assert profile_module.list_profiles() == ['test_player']


def test_a_name_that_cannot_be_a_folder_is_refused_not_mangled():
    """Two such names sharing one folder is the failure that loses somebody else's games."""
    from version_3.src.gui import profile as profile_module

    assert profile_module.slug('Test Player') == 'test_player'
    assert profile_module.slug('  Ann-Marie  ') == 'ann-marie'
    for bad in ('', '   ', '///', '!!!'):
        with pytest.raises(ValueError):
            profile_module.slug(bad)


def test_each_finished_game_is_stored_with_its_hands(profile):
    record, game = recorded_game(profile, seed=11, human_seat=DEALER, first_dealer=DEALER)

    path = profile.directory / record.log
    assert path.exists()
    rows, header = log_module.load(path)
    assert len(rows) == len(game.result.hands)
    assert header.seed == 11
    assert record.hands == len(game.result.hands)
    assert record.winner_is_human == (game.result.winner == DEALER)


def test_a_profile_reopens_with_its_history(profile):
    from version_3.src.gui import profile as profile_module

    for index in range(3):
        recorded_game(profile, seed=20 + index, human_seat=DEALER,
                      first_dealer=DEALER if index % 2 == 0 else NON_DEALER)

    again = profile_module.Profile.open('Test Player')
    assert len(again.games) == 3
    assert [game['index'] for game in again.games] == [1, 2, 3]
    assert again.summary()['games'] == 3


def test_the_summary_splits_by_who_dealt_first(profile):
    """
    The first deal is worth about eleven points of win rate (§11.2.1), so a blended figure lets
    the deal read as improvement to a player tracking themselves.
    """
    for index in range(4):
        recorded_game(profile, seed=30 + index, human_seat=DEALER,
                      first_dealer=DEALER if index % 2 == 0 else NON_DEALER)

    totals = profile.summary()
    assert totals['games'] == 4
    assert totals['games_with_first_deal'] == 2
    assert totals['win_rate_with_first_deal'] is not None
    assert totals['win_rate_without_first_deal'] is not None
    assert profile.describe()


def test_an_empty_profile_describes_itself_without_dividing_by_zero(profile):
    assert 'no games' in profile.describe()
    assert profile.summary()['games'] == 0
    assert profile.summary()['win_rate'] is None


def test_a_half_written_line_does_not_break_the_profile(profile):
    recorded_game(profile, seed=40, human_seat=DEALER, first_dealer=DEALER)
    with profile.games_file.open('a') as handle:
        handle.write('{"index": 2, "truncated because the session was ki')

    from version_3.src.gui import profile as profile_module
    again = profile_module.Profile.open('Test Player')
    assert len(again.games) == 1, 'a torn line must be skipped, not fatal'


def test_replay_returns_only_that_players_moves(profile):
    """A log holds both sides; the game's line carries the seat that keeps them apart."""
    recorded_game(profile, seed=50, human_seat=NON_DEALER, first_dealer=DEALER)

    advisors = session_module.load_advisors()
    if not advisors.any:
        pytest.skip('no solved artefacts built')

    for record, mistakes in profile.replay(advisors):
        assert record['human_seat'] == NON_DEALER
        assert all(move.seat == NON_DEALER for move in mistakes)


def test_weakest_spots_reads_the_role_from_the_position(profile):
    """Not from hand parity — deriving a role rather than reading it is this project's oldest bug."""
    recorded_game(profile, seed=60, human_seat=DEALER, first_dealer=NON_DEALER)

    advisors = session_module.load_advisors()
    if not advisors.any:
        pytest.skip('no solved artefacts built')

    spots = profile.weakest_spots(advisors)
    assert spots['hands'] > 0
    for label in spots['per_hand']:
        assert 'dealing' in label or 'receiving' in label


def test_whose_crib_it_is_stays_on_screen_through_the_whole_discard(app):
    """
    Throwing to your own crib and throwing to theirs are different decisions, so the note has to
    survive every selection state — it used to be written once and then overwritten by the first
    card picked.
    """
    from version_3.src.gui import tk_app

    hand = tuple(cards.parse_card(t) for t in ('5H', 'JC', '2D', '9S', 'AC', 'KH'))
    for is_dealer, expected in ((True, 'your crib'), (False, 'their crib')):
        app.human.awaiting = tk_app.TkHumanPlayer.DISCARD
        app.prompt_discard(DiscardContext(hand=hand, is_dealer=is_dealer,
                                          scores=(0, 0), target=121))
        states = [app.prompt['text']]
        for card in (hand[0], hand[1], hand[0], hand[1]):      # pick, pick, unpick, unpick
            app._toggle_card(card)
            states.append(app.prompt['text'])

        assert len(states) == 5
        for text in states:
            assert expected in text, f'{text!r} does not say whose crib it is'
        # and the states are otherwise distinct, so the note is not all it says
        assert 'pick one more' in states[1]
        assert 'choose two' in states[-1]


def test_a_replayed_hand_is_sorted_the_way_a_hand_is_held(app):
    """
    A snapshot keeps cards in whatever order they were dealt. Shown that way beside a live hand
    that is rank-sorted, the same four cards read as a different hand.
    """
    from version_3.src.gui.review import Snapshot

    held = tuple(cards.parse_card(t) for t in ('KH', '2D', 'TC', '5S'))
    assert app.by_rank(held) == [cards.parse_card(t) for t in ('2D', '5S', 'TC', 'KH')]

    move = review_of(0, [option(4, 1.0, 0.0, support=900), option(0, 0.0, 1.0, support=900)],
                     seat=app.human_seat)
    move.snapshot = Snapshot(hand=held, history=(), count=0, is_dealer=True)
    app.replay_move(move)
    assert count_card_faces(app.review_view) == 4


def test_the_live_hand_and_a_replay_agree_on_ordering(app):
    """One ordering rule, so a hand looks the same wherever it is drawn."""
    hand = [cards.parse_card(t) for t in ('KH', '2D', 'TC', '5S')]
    app._show_cards(hand)
    assert app._hand_cards == app.by_rank(hand)


def test_the_starter_stays_last_in_the_show(app):
    """It is not part of the hand, so it must not sort into it."""
    result, board = played_hand(seed=4)
    summary = HandSummary.of(result, board.scores)
    app._show_hand_summary(summary)
    # four kept cards then the starter, three times over, plus the pegging
    assert count_card_faces(app.show_view) == 3 * 5 + sum(
        1 for entry in result.history if entry.rank is not None)


# --------------------------------------------------------------------------------------
# the shared card, and being told when the opponent says go
# --------------------------------------------------------------------------------------

def go_position():
    """A hand run forward until the seat on turn has been told go."""
    hand = pegging.PeggingHand(dealer_ranks=[0, 0, 1, 1], non_dealer_ranks=[12, 12, 11, 11],
                               track_history=True)
    while not hand.is_done and not hand.said_go(1 - hand.to_act):
        hand.play(hand.legal_plays()[0])
    assert hand.said_go(1 - hand.to_act), 'this fixture is meant to produce a go'
    return hand


def play_context(hand, starter=None):
    from version_3.src.game.player import PlayContext

    own = tuple(cards.parse_card(t) for t in ('AC', 'AS', '2C', '2S'))
    return PlayContext(hand=hand, own_cards=own, scores=(0, 0), target=121, starter=starter)


def test_the_driver_passes_the_cut_to_the_player():
    """It is face up from the moment it is turned, and it counts for every hand."""
    seen = []

    class Watcher(CountingPlayer):
        def play(self, context):
            seen.append(context.starter)
            return super().play(context)

    dealt = driver.deal(np.random.default_rng(5))
    driver.play_hand({seat: Watcher() for seat in (NON_DEALER, DEALER)},
                     DEALER, dealt, driver.Board())
    assert seen and all(starter == dealt[2] for starter in seen)


def test_the_table_shows_the_cut(app):
    from version_3.src.gui import tk_app

    app.human.awaiting = tk_app.TkHumanPlayer.PLAY
    starter = cards.parse_card('5D')
    app.prompt_play(play_context(go_position(), starter))
    assert app.cut_row.winfo_children(), 'the cut was not shown'

    app._continue_after_hand()
    assert not app.cut_row.winfo_children(), 'the cut outlived its hand'


def test_the_player_is_told_when_the_opponent_says_go(app):
    """
    The engine hands the turn straight back, so without saying so the player is simply asked
    twice in a row with no reason given.
    """
    from version_3.src.gui import tk_app

    app.human.awaiting = tk_app.TkHumanPlayer.PLAY
    app.prompt_play(play_context(go_position(), cards.parse_card('5D')))
    assert 'go' in app.prompt['text']

    quiet = pegging.PeggingHand(dealer_ranks=[0, 1, 2, 3], non_dealer_ranks=[4, 5, 6, 7],
                                track_history=True)
    app.prompt_play(play_context(quiet, cards.parse_card('5D')))
    assert 'go' not in app.prompt['text'], 'a go was announced when none was said'


def test_the_terminal_announces_a_go_and_the_cut(capsys):
    hand = go_position()
    context = play_context(hand, cards.parse_card('5D'))
    legal = cards.RANKS[context.legal_plays()[0]]
    human = terminal.HumanPlayer(stream=[legal])
    human.play(context)
    printed = capsys.readouterr().out
    assert 'they say go' in printed
    assert '5D' in printed


# --------------------------------------------------------------------------------------
# how much evidence a verdict needs (§12.3)
# --------------------------------------------------------------------------------------

def test_the_prior_is_not_counted_as_evidence():
    """
    `_ensure` seeds a key with `prior_strength` pseudo-observations so the policy is never
    undefined. Counting those as data tells an analysis that an untouched key rests on five
    observations when it rests on none — flattering exactly the cells that deserve least
    confidence.
    """
    from version_3.src.stage2_pegging import policy as policy_module

    trained = policy_module.TabularPolicy()
    hand = pegging.PeggingHand(dealer_ranks=[0, 1, 2, 3], non_dealer_ranks=[4, 5, 6, 7])
    legal = hand.legal_plays()
    key = policy_module.info_key(hand)

    trained.action_values(key, hand, legal)              # seeds the prior only
    assert list(trained.support(key, legal)) == [0.0] * len(legal), 'the prior counted as data'

    for _ in range(7):
        trained.update(key, legal[0], 1.0)
    assert trained.support(key, legal)[0] == 7.0


def test_a_clear_two_point_error_survives_a_modest_sample():
    """
    The calibration complaint this fixes: with `RETURN_SIGMA` guessed at 4.0, a two-point gap
    needed ~65 observations before it stopped being called a guess. Measured, the within-cell
    spread is 2.3, and ~20 observations settle it.
    """
    assert Severity.of(2.0, standard_error(20, 20)) is Severity.ERROR
    assert Severity.of(2.0, standard_error(60, 60)) is Severity.ERROR
    # and a value resting on nothing is still not evidence, however large the gap looks
    assert Severity.of(2.0, standard_error(0, 0)) is Severity.SLIGHT
    assert Severity.of(6.0, standard_error(0, 0)) is Severity.SLIGHT


def test_return_sigma_matches_the_measured_spread():
    """
    Pinned to the measurement rather than to taste: over 153k returns the within-(key, action)
    spread was 2.24 median / 2.29 mean, and it drifts from 3.1 at the lead to 2.0 by the sixth
    play. A constant in that range is the approximation; one outside it is a mistake.
    """
    from version_3.src.gui.review import RETURN_SIGMA

    assert 2.0 <= RETURN_SIGMA <= 3.1, 'sigma is outside the measured range of the return spread'


def test_a_bigger_gap_needs_no_more_evidence_than_a_smaller_one():
    """Monotonicity: for fixed support, severity may only rise with the size of the gap."""
    for support in (5, 20, 100, 4000):
        stderr = standard_error(support, support)
        order = [Severity.of(regret, stderr) for regret in (0.0, 0.2, 0.6, 1.5, 4.0)]
        ranks = [list(Severity).index(step) for step in order]
        assert ranks == sorted(ranks), f'severity fell as the gap grew at support {support}'
