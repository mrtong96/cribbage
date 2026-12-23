"""
A field over files (DESIGN.md §4.6b, M18): it must serve exactly what a resident field over the
same models serves, read the walk's last round, and degrade to the EV model rather than refuse.
"""
import pytest

from version_6.src.bot import field
from version_6.src.bot.solved import Boarded, Solved
from version_6.src.model import fitted
from version_6.src.rules import deck
from version_6.src.rules.seats import Seat
from version_6.src.rules.size import CRAMPED
from version_6.src.state.solver import SolverState
from version_6.tests.conftest import BOARD


def _at(board, seed=3):
    deck.seed(seed)
    cards, _ = deck.deal(CRAMPED)
    return SolverState.at_discard(CRAMPED, cards.pone, cards.dealer, board)


def test_the_last_round_written_is_the_one_fielded_and_sidecars_are_not_models(walked):
    _, into, _ = walked
    got = field.finals(into)
    assert list(got) == [BOARD]
    assert got[BOARD].name == 'cramped-b118-117-r02.npz'


def test_two_walks_in_one_directory_are_refused_rather_than_mixed(walked, tmp_path):
    _, into, _ = walked
    for one in ('a-b001-002-r01.npz', 'b-b001-002-r01.npz'):
        (tmp_path / one).write_bytes(b'')
    with pytest.raises(ValueError, match='name the walk'):
        field.finals(tmp_path)
    assert list(field.finals(tmp_path, prefix='a')) == [(1, 2)]


def test_a_paged_field_serves_what_a_resident_one_over_the_same_files_serves(walked):
    ev, into, absolute = walked
    paged = field.open_field(ev, CRAMPED, into)
    path = field.finals(into)[BOARD]
    layout = paged.blind.head.layout
    resident = Boarded({BOARD: Solved(fitted.load(str(path), CRAMPED, board=BOARD,
                                                  table=absolute), layout=layout)},
                       paged.blind)
    for board in (BOARD, (40, 52)):
        state = _at(board)
        for seat in (Seat.PONE, Seat.DEALER):
            seen = state.project(seat)
            assert paged.values(seen) == resident.values(seen)
    assert paged.covers() == (BOARD,)
    assert paged.at(_at((40, 52)).project(Seat.PONE)) is paged.blind


def test_the_cache_holds_its_bound_and_a_remounted_model_answers_the_same(walked):
    ev, into, _ = walked
    paged = field.open_field(ev, CRAMPED, into, cache=1)
    seen = _at(BOARD).project(Seat.DEALER)
    first = paged.values(seen)
    paged._mounted.clear()
    assert paged.values(seen) == first
    assert len(paged._mounted) == 1


def test_standing_names_the_round_and_its_epsilon_and_says_fallback_elsewhere(walked):
    ev, into, _ = walked
    paged = field.open_field(ev, CRAMPED, into)
    here = paged.standing(BOARD)
    assert here.solved and here.played == 2 and here.name == 'cramped-b118-117-r02'
    assert here.epsilon == (0.0125, 0.0250)
    away = paged.standing((3, 9))
    assert not away.solved and away.kind == 'fallback' and away.epsilon is None


def test_without_the_walk_s_objective_the_field_is_the_ev_model_alone(walked, tmp_path):
    ev, into, _ = walked
    bare = tmp_path / 'boards'
    bare.mkdir()
    (bare / 'cramped-b118-117-r01.npz').write_bytes((into / 'cramped-b118-117-r01.npz')
                                                    .read_bytes())
    for got in (field.open_field(ev, CRAMPED, bare), field.open_field(ev, CRAMPED)):
        assert got.covers() == ()
        assert not got.standing(BOARD).solved


def test_board_models_without_an_objective_cannot_be_fielded(walked):
    ev, into, _ = walked
    paged = field.open_field(ev, CRAMPED)
    with pytest.raises(ValueError, match='objective'):
        field.Paged(field.finals(into), paged.blind, None, 5)
