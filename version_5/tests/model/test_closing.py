"""
§5.3's events 2, 4, 5 and 6, applied to a boundary cell (DESIGN.md §5.3, §5.6, §6.3).

The module's job is arithmetic in a fixed order, so the tests that carry it are the ones that check
it against the rules rather than against itself: `jit.hand.resolve` walks the same six events and
stops the instant somebody crosses, and `closing` has to agree with it hand for hand.

**The two objectives share their enumeration on purpose.** `value` and `differential` differ only in
what they do with one outcome, so an affine `W` reproduces the EV answer exactly -- and that is only
evidence of anything because both sides enumerate the same starters, shows and crib. When they did
not, the check passed while the hand's arithmetic was missing entirely.

The approximations are named rather than hidden, and each has a test saying what it is: the starter
is uniform over the unseen, the suit half of the show is off the rank axis, and an undealable keep
pair carries no meaning at all.
"""

import numpy as np
import pytest

from version_5.src.jit import hand as handkernel
from version_5.src.jit import show as showkernel
from version_5.src.model import boundary as bnd
from version_5.src.model import closing
from version_5.src.model.board import Lattice
from version_5.src.rules.cards import deck_of, parse
from version_5.src.rules.seats import Seat
from version_5.src.rules.size import MINI, STANDARD

SLOPE, LEVEL = 0.002, 0.5


def cards(text, size=STANDARD):
    return tuple(parse(word, size) for word in text.split())


def one_line(pone_points: int, dealer_points: int) -> bnd.Boundary:
    """A cell with a single tie line: the dealer took its play points, then the pone took its."""
    ladder = np.zeros((1, pone_points + 1), dtype=np.int64)
    ladder[0, 1:] = dealer_points
    return bnd.Boundary(np.array([pone_points]), np.array([dealer_points]), ladder,
                        np.array([1.0]))


@pytest.fixture(scope='module')
def ranked():
    return closing.Ranked(STANDARD)


@pytest.fixture(scope='module')
def suits():
    return closing.spread_of(MINI)


@pytest.fixture(scope='module')
def lattice():
    return Lattice.affine(STANDARD, slope=SLOPE, level=LEVEL)


# --- against the rules ----------------------------------------------------------------------------

def test_the_closing_pays_what_the_rules_pay(ranked, lattice):
    """
    **The test that carries the module.** `jit.hand.resolve` assembles §5.3's order and walks it,
    stopping where somebody crosses; `Closing` answers the same question through the boundary's
    ladder. They must agree hand for hand, including at boards where the crossing decides it.
    """
    rules = showkernel.rules_of(STANDARD)
    _, ways = showkernel.scratch_of(STANDARD)
    shut = closing.Closing(STANDARD, ranked=ranked)
    rng = np.random.default_rng(7)
    deck = deck_of(STANDARD)

    for _ in range(120):
        order = rng.permutation(deck)
        pone = tuple(int(c) // STANDARD.suits for c in order[:STANDARD.kept])
        dealer = tuple(int(c) // STANDARD.suits for c in order[STANDARD.kept:2 * STANDARD.kept])
        pone_points, dealer_points = int(rng.integers(0, 12)), int(rng.integers(0, 12))
        cell = one_line(pone_points, dealer_points)
        board = (int(rng.integers(0, STANDARD.target - 1)),
                 int(rng.integers(0, STANDARD.target - 1)))

        want, room = 0.0, closing.unseen(STANDARD, pone, dealer)
        for starter in range(STANDARD.ranks):
            if room[starter] == 0:
                continue

            def counted(keep):
                got = np.zeros(STANDARD.ranks, dtype=np.int64)
                for rank in keep:
                    got[rank] += 1
                got[starter] += 1
                return int(showkernel.ranked(got, rules, ways))

            scores = np.array(board, dtype=np.int64)
            laid = np.zeros((2, 3), dtype=np.int64)
            laid[0] = (handkernel.DEALER, dealer_points, handkernel.SHOW)
            laid[1] = (handkernel.PONE, pone_points, handkernel.SHOW)
            shows = np.array([counted(pone), counted(dealer), 0], dtype=np.int64)
            heels = 1 if starter == STANDARD.jack else 0
            _, winner = handkernel.resolve(scores, heels, laid, 2, shows, STANDARD.target,
                                           handkernel.buffer(STANDARD))
            one = (1.0 if winner == handkernel.PONE else 0.0 if winner == handkernel.DEALER
                   else lattice.at(int(scores[0]), int(scores[1]), Seat.DEALER))
            want += room[starter] / room.sum() * one

        assert shut.value(cell, lattice, board, pone, dealer) == pytest.approx(want, abs=1e-12)


def test_heels_decides_who_crossed_first(ranked, lattice):
    """
    §5.3's event 2 lands *before* a card, so it moves where the dealer was at every pone total
    rather than only the final one. Tuned so the difference is the whole answer: the dealer takes
    five in the play and the pone six, and both seats need six. Without heels the pone crosses
    first and wins outright; with it the dealer was already past six when the pone got there.
    """
    cell = one_line(6, 5)
    board = (STANDARD.target - 6, STANDARD.target - 6)
    assert cell.at(lattice, board, mine=0, theirs=0, heels=0) == 1.0
    assert cell.at(lattice, board, mine=0, theirs=0, heels=2) == 0.0


# --- the two objectives share an enumeration ------------------------------------------------------

#: boards far enough from the target that no hand here can cross it -- the affine identity is a
#: statement about the uncrossed case, and §5.6's whole point is that crossing is where it stops
@pytest.mark.parametrize('board', [(0, 0), (40, 60), (60, 40)])
def test_an_affine_lattice_reproduces_the_differential(ranked, lattice, board):
    """
    The check M13 is accepted against, at the level of one cell.

    It means something here *because both sides enumerate the same events*. `value` and
    `differential` run the same starter loop with the same weights and differ only in the last step,
    so a disagreement is the objective leaking rather than a missing term.
    """
    shut = closing.Closing(STANDARD, ranked=ranked)
    rng = np.random.default_rng(3)
    deck = deck_of(STANDARD)
    crib = rng.random(9)
    crib /= crib.sum()

    for _ in range(40):
        order = rng.permutation(deck)
        pone = tuple(int(c) // STANDARD.suits for c in order[:STANDARD.kept])
        dealer = tuple(int(c) // STANDARD.suits for c in order[STANDARD.kept:2 * STANDARD.kept])
        cell = one_line(int(rng.integers(0, 8)), int(rng.integers(0, 8)))
        got = shut.value(cell, lattice, board, pone, dealer, crib)
        want = shut.differential(cell, pone, dealer, crib)
        # `Lattice.affine` reads *absolute* scores, so inverting it recovers the differential plus
        # the board's own offset. Forgetting that term is what this line got wrong first.
        assert (got - LEVEL) / SLOPE - (board[0] - board[1]) == pytest.approx(want, abs=1e-9)


# --- the starter ----------------------------------------------------------------------------------

def test_the_starter_is_uniform_over_what_neither_seat_kept():
    got = closing.starters(STANDARD, (0, 0, 0, 1), (1, 1, 2, 3))
    room = np.full(STANDARD.ranks, STANDARD.suits, dtype=float)
    room[0] -= 3
    room[1] -= 3
    room[2] -= 1
    room[3] -= 1
    assert got == pytest.approx(room / room.sum())


def test_a_rank_both_seats_exhaust_cannot_be_cut():
    got = closing.starters(STANDARD, (0, 0, 1, 2), (0, 0, 3, 4))
    assert got[0] == 0.0
    assert got.sum() == pytest.approx(1.0)


def test_an_undealable_pair_is_reported_and_not_refused():
    """
    §6.8's clamp. A head enumerates keep pairs no deal produces; `unseen` has to answer rather than
    raise, and `dealable` is how a caller asks whether the answer means anything.
    """
    assert not closing.dealable(STANDARD, (0, 0, 0, 0), (0, 0, 0, 0))
    assert closing.dealable(STANDARD, (0, 0, 0, 0), (1, 1, 1, 1))
    got = closing.unseen(STANDARD, (0, 0, 0, 0), (0, 0, 0, 0))
    assert (got >= 0).all() and got[0] == 0.0


# --- the suit half, which is the axis decision ----------------------------------------------------

def test_the_suit_half_is_a_distribution_not_a_mean(suits):
    """
    `W` is not linear, so a keep that is a flush one time in sixty-four is not a keep worth 4/64
    points. The table therefore carries probabilities per value, and the live values are the ones
    the flush and nobs rules can actually produce.
    """
    live = np.nonzero(suits.table.sum(axis=(0, 1)))[0]
    assert 0 in live
    assert len(live) > 1, 'a table with one live value would be a constant, not a distribution'
    assert suits.table.max() <= 1.0


def test_every_suit_row_is_a_distribution_or_an_impossible_starter(suits):
    for at in range(suits.table.shape[0]):
        for starter in range(MINI.ranks):
            total = suits.table[at, starter].sum()
            assert total == pytest.approx(0.0) or total == pytest.approx(1.0)


def test_an_impossible_starter_is_refused_rather_than_served(suits):
    """A keep holding every card of a rank leaves nothing of it to cut, and that row is not a
    distribution over an impossible event -- it is a question that should not have been asked."""
    from version_5.src.model.head import holdings_of

    at = holdings_of(MINI, 0).index((0, 0, 0, 0))
    with pytest.raises(ValueError):
        suits.spread(at, 0)


def test_suits_move_the_answer(ranked, lattice):
    """If the parameter changed nothing there would be no axis decision to make."""
    shut_off = closing.Closing(STANDARD, ranked=ranked)
    shut_on = closing.Closing(STANDARD, ranked=ranked, suits=closing.spread_of(STANDARD))
    cell = one_line(4, 3)
    pone, dealer = (4, 4, 3, 5), (10, 11, 12, 0)
    assert (shut_off.differential(cell, pone, dealer)
            != pytest.approx(shut_on.differential(cell, pone, dealer), abs=1e-6))


# --- the exact path, which is what the rank axis approximates -------------------------------------

def test_exactly_and_the_rank_axis_agree_on_the_rank_half(ranked, lattice):
    """
    With the suit half removed from both, the two paths must agree exactly: the rank half is a
    function of the rank multiset and the starter's *rank*, so enumerating starters by card adds
    nothing. Any gap here would be the starter weights disagreeing.
    """
    cell = bnd.of_cell(cards('5S 5H 4D 6C'), cards('JS QH KD AC'), STANDARD)
    shut = closing.Closing(STANDARD, ranked=ranked)
    pone_ranks = tuple(sorted(c // STANDARD.suits for c in cards('5S 5H 4D 6C')))
    dealer_ranks = tuple(sorted(c // STANDARD.suits for c in cards('JS QH KD AC')))

    # `exactly` with the suit half is the real thing; strip it by comparing against a hand with no
    # flush and no jack, where `suited` is zero for every starter
    flat_pone, flat_dealer = cards('2S 5H 9D KC'), cards('3H 7S TD QC')
    cell2 = bnd.of_cell(flat_pone, flat_dealer, STANDARD)
    assert all(bnd.suited(flat_pone, s, STANDARD) == 0 and bnd.suited(flat_dealer, s, STANDARD) == 0
               for s in range(STANDARD.deck)
               if s not in set(flat_pone) | set(flat_dealer))
    got = closing.exactly(cell2, STANDARD, flat_pone, flat_dealer, ranked=ranked)
    want = shut.differential(cell2, tuple(sorted(c // STANDARD.suits for c in flat_pone)),
                             tuple(sorted(c // STANDARD.suits for c in flat_dealer)))
    assert got == pytest.approx(want, abs=1e-9)
    assert shut.differential(cell, pone_ranks, dealer_ranks) != pytest.approx(
        closing.exactly(cell, STANDARD, cards('5S 5H 4D 6C'), cards('JS QH KD AC'),
                        ranked=ranked), abs=1e-6), 'a hand with nobs must expose the suit half'


def test_drift_reports_the_gap_in_both_directions(ranked, lattice):
    """
    `drift` is the measurement the head-axis decision needs, so what it returns has to be what it
    says: `(rank axis, exact, exact - rank axis)`.
    """
    cell = bnd.of_cell(cards('5S 5H 4D 6C'), cards('JS QH KD AC'), STANDARD)
    approx, want, gap = closing.drift(cell, STANDARD, cards('5S 5H 4D 6C'), cards('JS QH KD AC'),
                                      ranked=ranked)
    assert gap == pytest.approx(want - approx)
    assert want == pytest.approx(closing.exactly(cell, STANDARD, cards('5S 5H 4D 6C'),
                                                 cards('JS QH KD AC'), ranked=ranked))


# --- against the rules playing hands --------------------------------------------------------------

def test_the_exact_closing_matches_the_rules_playing_hands(ranked):
    """
    **The end-to-end claim, and the one that found the sorting bug.** `closing.exactly` says what a
    hand is worth at a board; `rules.hand.play` plays it. They must agree inside Monte-Carlo error.

    Two things have to match or this measures something else. The **policy**: the tail averages over
    every equal-best card, so the rollout plays `Tabular.preferred`, not `act` -- `act` returns the
    first maximum and differs on 31.6% of tail decisions. And the **stock**: the rules cut from the
    40 cards neither seat was dealt, so the model is given that pool rather than its own default of
    everything neither seat kept.

    Kept small deliberately -- this is a statement about agreement, and `scratchpad`'s audit is
    where the precision lives. A regression large enough to matter shows up at this size.
    """
    from version_5.src.model.tabular import Tabular
    from version_5.src.model.tail import Tail
    from version_5.src.rules import hand as hands
    from version_5.src.rules.seats import SEAT_SLOTS, Seat

    frozen = Tabular(STANDARD)
    frozen.train(80_000, temperature=1.0, seed=1)
    tail = Tail(frozen)
    lattice = Lattice.affine(STANDARD, slope=0.004, level=0.5)
    rng = np.random.default_rng(5)
    board = (STANDARD.target - 11, STANDARD.target - 11)
    scores = {Seat.PONE: board[0], Seat.DEALER: board[1]}

    def choose(view):
        best = frozen.preferred(view)
        return int(best[rng.integers(len(best))])

    gaps = []
    for _ in range(12):
        order = rng.permutation(STANDARD.deck)
        held = {Seat.PONE: tuple(int(c) for c in order[:STANDARD.dealt]),
                Seat.DEALER: tuple(int(c) for c in order[STANDARD.dealt:2 * STANDARD.dealt])}
        thrown = {s: held[s][:STANDARD.thrown] for s in SEAT_SLOTS}
        kept = {s: held[s][STANDARD.thrown:] for s in SEAT_SLOTS}
        stock = [c for c in range(STANDARD.deck)
                 if c not in set(held[Seat.PONE]) | set(held[Seat.DEALER])]
        crib = closing.crib_of(thrown[Seat.PONE] + thrown[Seat.DEALER], STANDARD)

        cell = bnd.of_cell(kept[Seat.PONE], kept[Seat.DEALER], STANDARD, tail=tail)
        model = closing.exactly(cell, STANDARD, kept[Seat.PONE], kept[Seat.DEALER], lattice,
                                board, crib=crib, ranked=ranked, pool=stock)

        wins, cuts = 0.0, 60
        for _ in range(cuts):
            starter = int(stock[rng.integers(len(stock))])
            played = hands.play(hands.Deal(held[Seat.PONE], held[Seat.DEALER], starter),
                                scores, STANDARD, lambda state: thrown[state.seat], choose)
            if played.winner is Seat.PONE:
                wins += 1.0
            elif played.winner is None:
                wins += lattice.at(played.scores[Seat.PONE], played.scores[Seat.DEALER],
                                   Seat.DEALER)
        gaps.append(model - wins / cuts)

    # the standard error of a mean of `cuts` Bernoulli-ish draws, pooled over the deals
    assert abs(float(np.mean(gaps))) < 0.04, f'mean gap {np.mean(gaps):+.4f} over {len(gaps)} deals'


# --- the crib, applied where §5.3 puts it ---------------------------------------------------------

def test_crib_of_matches_the_scorer_on_every_starter():
    """The basis is a spike at what the rules say the crib counts, cut by cut."""
    from version_5.src.jit import show as showkernel

    thrown = cards('5S 5H JD 4C')
    basis = closing.crib_of(thrown, STANDARD)
    rules = showkernel.rules_of(STANDARD)
    counts, ways = showkernel.scratch_of(STANDARD)
    got = np.asarray(sorted(thrown), dtype=np.int64)
    for starter in range(STANDARD.deck):
        if starter in thrown:
            continue
        spread = basis.spread(starter, closing.Cribs.CARD, STANDARD)
        assert spread.sum() == pytest.approx(1.0)
        assert int(np.argmax(spread)) == showkernel.score(got, 4, starter, rules, True,
                                                          counts, ways)


def test_the_crib_is_evaluated_inside_the_starter_loop(ranked, lattice):
    """
    **The fix, at a board where the crib decides the game.** The crib's size depends on the cut, so
    a basis collapsed to one distribution and applied across every starter averages that correlation
    away. `marginal` is exactly what the code used to do, so the two run on the same cell.

    The board is chosen so the difference is visible rather than merely present: `0.62` against
    `0.52`, a tenth of a win probability. The direction is the point. The crib here is `5C 5D JH 4S`
    and the pone holds `5S 5H 4D 6C` -- the cuts that make the crib huge are the same cuts that make
    the pone's hand huge, so with the correlation kept the pone crosses first and with it averaged
    away the dealer's crib arrives on cuts where the pone did not get there.
    """
    pone, dealer = cards('5S 5H 4D 6C'), cards('JS QH KD AC')
    thrown = cards('5C 5D JH 4S')
    held = set(pone) | set(dealer) | set(thrown)
    stock = [c for c in range(STANDARD.deck) if c not in held]
    cell = one_line(4, 3)

    per = closing.crib_of(thrown, STANDARD)
    flat = closing.coarsen(per, STANDARD, stock)
    board = (102, 107)

    conditioned = closing.exactly(cell, STANDARD, pone, dealer, lattice, board, crib=per,
                                  ranked=ranked, pool=stock)
    averaged = closing.exactly(cell, STANDARD, pone, dealer, lattice, board, crib=flat,
                               ranked=ranked, pool=stock)
    assert conditioned - averaged > 0.05
    assert 0.0 <= conditioned <= 1.0 and 0.0 <= averaged <= 1.0


def test_a_flat_basis_is_what_it_always_was(ranked, lattice):
    """A raw array still means one distribution for every starter, so old callers are unchanged."""
    pone, dealer = cards('5S 5H 4D 6C'), cards('JS QH KD AC')
    cell = one_line(4, 3)
    weights = np.zeros(9)
    weights[4] = 1.0
    board = (60, 60)
    assert closing.exactly(cell, STANDARD, pone, dealer, lattice, board, crib=weights,
                           ranked=ranked) == pytest.approx(
        closing.exactly(cell, STANDARD, pone, dealer, lattice, board,
                        crib=closing.Cribs.flat(weights), ranked=ranked))


def test_a_card_basis_cannot_answer_for_a_rank():
    """
    A crib flush needs five of a suit, so the crib's score is not a function of the starter's rank.
    A head asking a card-indexed basis for a rank must be refused rather than silently averaged --
    the average is a real answer to a different question, which is the shape §3.7 warns about.
    """
    per = closing.crib_of(cards('5S 5H JD 4C'), STANDARD)
    with pytest.raises(ValueError):
        per.spread(0, closing.Cribs.RANK, STANDARD)


def test_a_rank_basis_serves_a_card_caller_by_being_coarser():
    """The direction that is safe: a card determines its rank, so the coarser table still answers."""
    basis = closing.Cribs.by_rank(lambda rank: np.eye(13)[rank])
    got = basis.spread(7 * STANDARD.suits + 2, closing.Cribs.CARD, STANDARD)
    assert int(np.argmax(got)) == 7


def test_a_bare_callable_is_refused_because_it_does_not_name_its_axis():
    """The footgun this type exists to close: the same `int` means a rank to one path and a card to
    the other, and nothing about a lambda says which."""
    with pytest.raises(TypeError):
        closing.as_cribs(lambda starter: np.array([1.0]))


def test_the_head_may_use_a_rank_basis(ranked, lattice):
    """
    What a head can actually carry. It does not know the throws, so it cannot have `crib_of` -- but
    conditioning on the starter's *rank* is within its axis, and `Closing` has to accept that.
    """
    shut = closing.Closing(STANDARD, ranked=ranked)
    cell = one_line(4, 3)
    hot = np.zeros(13)
    hot[8] = 1.0
    cold = np.zeros(13)
    cold[2] = 1.0
    basis = closing.Cribs.by_rank(lambda rank: hot if rank == STANDARD.jack else cold)
    got = shut.value(cell, lattice, (60, 60), (4, 4, 3, 5), (10, 11, 12, 0), basis)
    flat = shut.value(cell, lattice, (60, 60), (4, 4, 3, 5), (10, 11, 12, 0), cold)
    assert got != pytest.approx(flat, abs=1e-9)


def test_coarsening_to_a_rank_keeps_the_conditioning_a_head_can_use(ranked, lattice):
    """
    The head's best available basis. It cannot have `crib_of` -- it does not know the throws -- but
    conditioning on the starter's *rank* is inside its axis, and that keeps the part that matters:
    a five-cut still makes a big crib. Only the suit is dropped, which a rank multiset could not
    have named anyway.
    """
    pone, dealer = cards('5S 5H 4D 6C'), cards('JS QH KD AC')
    thrown = cards('5C 5D JH 4S')
    held = set(pone) | set(dealer) | set(thrown)
    stock = [c for c in range(STANDARD.deck) if c not in held]
    cell = one_line(4, 3)
    board = (102, 107)

    per = closing.crib_of(thrown, STANDARD)
    by_rank = closing.coarsen(per, STANDARD, stock, to=closing.Cribs.RANK)
    flat = closing.coarsen(per, STANDARD, stock)

    exact = closing.exactly(cell, STANDARD, pone, dealer, lattice, board, crib=per,
                            ranked=ranked, pool=stock)
    coarse = closing.exactly(cell, STANDARD, pone, dealer, lattice, board, crib=by_rank,
                             ranked=ranked, pool=stock)
    averaged = closing.exactly(cell, STANDARD, pone, dealer, lattice, board, crib=flat,
                               ranked=ranked, pool=stock)
    assert abs(coarse - exact) < abs(averaged - exact), (
        'dropping the suit must cost less than dropping the starter entirely')

    # and a rank basis is something `Closing` accepts, which is the point of building it
    shut = closing.Closing(STANDARD, ranked=ranked)
    got = shut.value(cell, lattice, board, tuple(sorted(c // STANDARD.suits for c in pone)),
                     tuple(sorted(c // STANDARD.suits for c in dealer)), by_rank)
    assert 0.0 <= got <= 1.0


def test_coarsening_refuses_an_axis_that_is_not_coarser():
    per = closing.crib_of(cards('5S 5H JD 4C'), STANDARD)
    with pytest.raises(ValueError):
        closing.coarsen(per, STANDARD, range(STANDARD.deck), to=closing.Cribs.CARD)
    with pytest.raises(ValueError):
        closing.coarsen(per, STANDARD, [], to=closing.Cribs.FLAT)


# --- the starter comes from the stock, not from everything unseen ---------------------------------

def test_in_crib_takes_the_thrown_cards_out_of_the_stock():
    """A dealt card cannot be cut. Four of the unseen are in the crib, and this is where they go."""
    plain = closing.starters(STANDARD, (0, 1, 2, 3), (4, 5, 6, 7))
    gone = np.zeros(STANDARD.ranks)
    gone[4] = 4.0
    got = closing.starters(STANDARD, (0, 1, 2, 3), (4, 5, 6, 7), in_crib=gone)
    assert got[4] == 0.0, 'every five is accounted for, so no five can be cut'
    assert plain[4] > 0.0
    assert got.sum() == pytest.approx(1.0)
    # the mass it removes is redistributed, not lost
    assert (got[:4] > plain[:4]).all()


def test_in_crib_cannot_drive_a_rank_below_zero():
    """An expectation can exceed what is left of a rank; a negative pool is not a distribution."""
    gone = np.full(STANDARD.ranks, STANDARD.suits * 2.0)
    with pytest.raises(ValueError):
        closing.starters(STANDARD, (0, 1, 2, 3), (4, 5, 6, 7), in_crib=gone)


def test_the_stock_correction_is_exact_when_the_crib_is_known():
    """
    **What the fix does, stated exactly.** `unseen` counts every card neither seat kept; the stock
    is that minus the crib. Handed the crib's true composition, `starters` must reproduce the stock
    distribution cell for cell -- it is a subtraction, not an estimate.

    Not tested as a *value* improvement, and that is deliberate. Against `exactly` the starter pool
    is worth -0.0031 at (110, 110) while the suit half is worth 0.24 at p99, so a value-level test
    of this correction measures the suit half and reports a coin flip -- it did, at 6 of 12, before
    this test was written the other way round.
    """
    rng = np.random.default_rng(4)
    for _ in range(20):
        order = rng.permutation(STANDARD.deck)
        pone = tuple(int(c) for c in order[:STANDARD.kept])
        dealer = tuple(int(c) for c in order[STANDARD.kept:2 * STANDARD.kept])
        thrown = tuple(int(c) for c in order[2 * STANDARD.kept:2 * STANDARD.kept + 4])
        held = set(pone) | set(dealer) | set(thrown)
        stock = [c for c in range(STANDARD.deck) if c not in held]

        gone = np.zeros(STANDARD.ranks)
        for card in thrown:
            gone[card // STANDARD.suits] += 1.0
        want = np.zeros(STANDARD.ranks)
        for card in stock:
            want[card // STANDARD.suits] += 1.0
        want /= want.sum()

        pr = tuple(sorted(c // STANDARD.suits for c in pone))
        dr = tuple(sorted(c // STANDARD.suits for c in dealer))
        got = closing.starters(STANDARD, pr, dr, in_crib=gone)
        assert got == pytest.approx(want), 'the corrected pool is the stock, exactly'

        plain = closing.starters(STANDARD, pr, dr)
        assert np.abs(got - want).sum() <= np.abs(plain - want).sum()


def test_the_stock_correction_reaches_the_value(ranked, lattice):
    """That the parameter is wired through `Closing` and not merely stored."""
    from version_5.src.model.tabular import Tabular
    from version_5.src.model.tail import Tail

    frozen = Tabular(STANDARD)
    frozen.train(40_000, temperature=1.0, seed=1)
    cell = bnd.of_cell(cards('5S 5H 4D 6C'), cards('JS QH KD AC'), STANDARD, tail=Tail(frozen))
    pr = tuple(sorted(c // STANDARD.suits for c in cards('5S 5H 4D 6C')))
    dr = tuple(sorted(c // STANDARD.suits for c in cards('JS QH KD AC')))
    gone = np.zeros(STANDARD.ranks)
    gone[4] = 2.0
    gone[9] = 2.0

    off = closing.Closing(STANDARD, ranked=ranked)
    on = closing.Closing(STANDARD, ranked=ranked, in_crib=gone)
    assert off.value(cell, lattice, (60, 60), pr, dr) != pytest.approx(
        on.value(cell, lattice, (60, 60), pr, dr), abs=1e-9)
    assert 'unseen' in repr(off) and 'known' in repr(on)


def test_a_throw_belief_becomes_a_crib_composition():
    """`Crib.in_crib` is the one place the class map is read, so `closing` never sees a class."""
    from version_5.src.model import crib as cribmod

    basis = cribmod.crib_for(STANDARD)
    flat = basis.in_crib()
    assert flat.sum() == pytest.approx(2 * STANDARD.thrown), 'both seats throw'
    assert flat.min() == pytest.approx(flat.max()), 'an untouched deck favours no rank'

    only_fives = np.zeros(cribmod.classes(STANDARD))
    for at in range(cribmod.classes(STANDARD)):
        if tuple(basis.ranks[at]) == (4, 4):
            only_fives[at] = 1.0
    got = basis.in_crib(only_fives)
    assert got[4] == pytest.approx(2 * STANDARD.thrown)
    assert got.sum() == pytest.approx(2 * STANDARD.thrown)


def test_a_throw_belief_of_the_wrong_shape_is_refused():
    from version_5.src.model import crib as cribmod

    basis = cribmod.crib_for(STANDARD)
    with pytest.raises(ValueError):
        basis.in_crib(np.ones(7))
    with pytest.raises(ValueError):
        basis.in_crib(np.zeros(cribmod.classes(STANDARD)))


def test_the_closing_kernel_answers_to_the_interpreted_loop(ranked, lattice):
    """
    §7.1 again: the fast path is checked against the one written to be read.

    `_slowly` walks the starters in Python and reaches `Boundary.at`, so this compares the kernel
    with §5.3's order as prose rather than with another copy of itself. Boards span the range where
    the crossing branch changes, and the crib is varied across all three bases -- absent, flat, and
    conditioned on the starter's rank -- because the kernel has to flatten a ragged basis into a
    rectangle and that is where it went wrong first.
    """
    rng = np.random.default_rng(0)
    worst, checked = 0.0, 0
    for _ in range(40):
        n = int(rng.integers(1, 5))
        pone = rng.integers(0, 15, n)
        ladder = np.sort(rng.integers(0, 15, (n, int(pone.max()) + 1)), axis=1)
        weight = rng.random(n)
        weight /= weight.sum()
        cell = bnd.Boundary(pone, rng.integers(0, 15, n), ladder, weight)
        pk = tuple(sorted(rng.integers(0, STANDARD.ranks, STANDARD.kept).tolist()))
        dk = tuple(sorted(rng.integers(0, STANDARD.ranks, STANDARD.kept).tolist()))
        if not closing.dealable(STANDARD, pk, dk):
            continue
        for crib in (None, np.array([0.2, 0.3, 0.5]),
                     closing.Cribs.by_rank(lambda r: np.eye(6)[r % 6])):
            for board in ((0, 0), (60, 60), (100, 100), (112, 112), (119, 119)):
                shut = closing.Closing(STANDARD, ranked=ranked)
                got = shut.value(cell, lattice, board, pk, dk, crib)
                want = shut._slowly(cell, lattice, board, pk, dk, crib)
                worst = max(worst, abs(got - want))
                checked += 1
    assert checked > 300
    assert worst < 1e-12, f'worst disagreement {worst:.3e} over {checked} cases'


def test_the_suit_table_keeps_the_interpreted_path(ranked, lattice):
    """With `suits` on each show is a distribution, which the kernel does not take -- so that path
    must still go through the loop rather than silently dropping the suit half."""
    cell = one_line(4, 3)
    shut = closing.Closing(STANDARD, ranked=ranked, suits=closing.spread_of(STANDARD))
    pk, dk = (4, 4, 3, 5), (10, 11, 12, 0)
    assert shut.value(cell, lattice, (60, 60), pk, dk) == pytest.approx(
        shut._slowly(cell, lattice, (60, 60), pk, dk))
    assert shut.value(cell, lattice, (60, 60), pk, dk) != pytest.approx(
        closing.Closing(STANDARD, ranked=ranked).value(cell, lattice, (60, 60), pk, dk), abs=1e-9)


def test_the_block_kernel_answers_to_the_per_cell_path(ranked, lattice):
    """
    §7.1 once more, one level up: a whole leaf block against the cell-at-a-time path.

    `block` reaches the same `jit.leaf` arithmetic but hoists both shows to a row and a column and
    splits `_room` into two histograms, so the thing at risk is the hoisting rather than §5.3's
    order -- a show read from the wrong axis, or a starter spread built from one keep instead of
    two, both of which give a plausible number. Undealable pairs are deliberately included, because
    the block answers them from a mask where `value`'s caller answers them with an early return.
    """
    rng = np.random.default_rng(1)
    shut = closing.Closing(STANDARD, ranked=ranked)
    idle = 0.375
    worst, checked, skipped = 0.0, 0, 0
    for _ in range(12):
        rows, cols = 3, 4
        cells = []
        for _ in range(rows * cols):
            n = int(rng.integers(1, 4))
            pone = rng.integers(0, 15, n)
            ladder = np.sort(rng.integers(0, 15, (n, int(pone.max()) + 1)), axis=1)
            weight = rng.random(n)
            weight /= weight.sum()
            cells.append(bnd.Boundary(pone, rng.integers(0, 15, n), ladder, weight))
        packed = bnd.packed_block(cells, rows, cols)

        # random keeps almost never over-subscribe a rank, so the undealable pair is put in by
        # hand: eight cards of one rank between the two seats, where the deck holds four
        pone_keeps = [(0,) * STANDARD.kept] + [
            tuple(sorted(rng.integers(0, STANDARD.ranks, STANDARD.kept).tolist()))
            for _ in range(rows - 1)]
        dealer_keeps = [(0,) * STANDARD.kept] + [
            tuple(sorted(rng.integers(0, STANDARD.ranks, STANDARD.kept).tolist()))
            for _ in range(cols - 1)]
        for board in ((0, 0), (60, 60), (110, 110), (119, 119)):
            got = shut.block(packed, lattice, board, pone_keeps, dealer_keeps, idle)
            for p, pk in enumerate(pone_keeps):
                for d, dk in enumerate(dealer_keeps):
                    if not closing.dealable(STANDARD, pk, dk):
                        assert got[p, d] == idle
                        skipped += 1
                        continue
                    want = shut.value(cells[p * cols + d], lattice, board, pk, dk)
                    worst = max(worst, abs(float(got[p, d]) - want))
                    checked += 1
    assert checked > 200, f'only {checked} dealable cells reached'
    assert skipped > 0, 'no undealable pair was exercised, so the mask went unchecked'
    assert worst < 1e-12, f'worst disagreement {worst:.3e} over {checked} cells'


def test_a_block_refuses_the_suit_half_rather_than_dropping_it(ranked, lattice):
    """The suit half is per cell, so `block` must raise rather than answer without it."""
    packed = bnd.packed_block([one_line(4, 3)], 1, 1)
    shut = closing.Closing(STANDARD, ranked=ranked, suits=closing.spread_of(STANDARD))
    with pytest.raises(ValueError):
        shut.block(packed, lattice, (60, 60), [(4, 4, 3, 5)], [(10, 11, 12, 0)], 0.5)
