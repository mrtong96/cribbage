"""
The packed log (DESIGN.md §7.3), and the size claim it exists to make good on.

The format stores nine bytes a hand — the entropy of a hand to within two bits — by dropping
everything the rules can re-derive. So the tests come in two kinds: that the packing is a genuine
bijection over what actually happened, and that what was dropped really does come back.

The case worth reading first is `test_a_hand_that_ended_early_round_trips`. A game stops the
instant somebody reaches 121 (§3.4), so the final hand of *every* game has cards nobody ever chose
an order for — and encoding partial orderings would cost 7 bits a player instead of 5 and push the
record off nine bytes.
"""
import math
from math import comb

import pytest

from version_4.src.game.codec import (
    GAME_BYTES, HAND_BYTES, HEADER_BYTES, MAGIC, Ordered, _ORDERS, _STARTERS, _THROWS,
    interleave, pack_hand, read_game, read_games, read_header, unpack_hand, write_games,
)
from version_4.src.game.driver import play_game
from version_4.src.rules.build import rules_build
from version_4.src.rules.cards import DEALT
from version_4.src.rules.seats import Player as Person
from version_4.src.rules.seats import Seat


class Simple:
    def discard(self, seat, six):
        return six[-2:]

    def play(self, seat, state):
        return state.legal_plays(seat)[0]


def games(count=12, start=0):
    return [play_game({p: Simple() for p in Person}, seed=s) for s in range(start, start + count)]


# --- the size claim --------------------------------------------------------------------------

def test_a_hand_fits_in_nine_bytes():
    """
    The bit accounting, computed rather than asserted.

    `C(52,6)·C(46,6)·40` deals, `C(6,2)²` discards and `(4!)²` play orders is 69.74 bits, so nine
    bytes holds it with 2.26 to spare. If a field is ever widened, this fails before anything
    silently truncates.
    """
    space = comb(52, DEALT) * comb(46, DEALT) * _STARTERS * len(_THROWS) ** 2 * len(_ORDERS) ** 2
    assert math.log2(space) < HAND_BYTES * 8
    assert space < 256 ** HAND_BYTES


def test_every_hand_packs_to_exactly_nine_bytes():
    for record in games(6):
        for hand_record in record.hands:
            blob = pack_hand(hand_record.deal, hand_record.throws, hand_record.plays)
            assert len(blob) == HAND_BYTES


def test_the_file_is_about_ten_bytes_a_hand(tmp_path):
    """
    The claim §7.3 makes: ~1.2 GB for 10M games.

    Nine bytes a hand plus an eight-byte-per-game index, which at ~12.6 hands a game amortizes to
    a shade under ten. Asserted as a band rather than a number so it fails on a regression rather
    than on noise.
    """
    path = tmp_path / 'games.clog'
    header = write_games(path, games(40))
    per_hand = path.stat().st_size / header.hands
    assert HAND_BYTES <= per_hand < HAND_BYTES + 1.5


# --- the round trip --------------------------------------------------------------------------

def test_pack_and_unpack_recover_the_hand():
    for record in games(10):
        for hand_record in record.hands:
            back = unpack_hand(pack_hand(hand_record.deal, hand_record.throws, hand_record.plays))
            assert set(back.deal.pone) == set(hand_record.deal.pone)
            assert set(back.deal.dealer) == set(hand_record.deal.dealer)
            assert back.deal.starter == hand_record.deal.starter
            for seat in Seat:
                assert set(back.throws[seat]) == set(hand_record.throws[seat])


def test_the_play_sequence_is_recovered_without_being_stored():
    """
    §3.2's turn logic reconstructs the interleaving, which is why only each player's own ordering
    is kept — the field that makes nine bytes reachable.
    """
    for record in games(10):
        for hand_record in record.hands:
            back = unpack_hand(pack_hand(hand_record.deal, hand_record.throws, hand_record.plays))
            assert interleave(back)[:len(hand_record.plays)] == hand_record.plays


def test_a_hand_that_ended_early_round_trips():
    """
    The final hand of every game is truncated by §3.4, so this is not an edge case but a twelfth
    of the corpus.

    The unplayed cards get a canonical filler order that nothing ever reads: replay starts from
    the same scores and stops at the same award, so the tail is unreachable by construction and
    costs no bits.
    """
    truncated = 0
    for record in games(20):
        for hand_record in record.hands:
            if len(hand_record.plays) == 8:
                continue
            truncated += 1
            back = unpack_hand(pack_hand(hand_record.deal, hand_record.throws, hand_record.plays))
            assert interleave(back)[:len(hand_record.plays)] == hand_record.plays
    assert truncated, 'no game ended mid-play, so this test proved nothing'


def test_the_replay_player_prefers_the_recorded_order():
    """
    `Ordered` takes the next card in its order *that is legal*; for cards actually laid, the next
    in order was legal, because that is what happened.
    """
    record = games(1)[0]
    hand_record = record.hands[0]
    packed = unpack_hand(pack_hand(hand_record.deal, hand_record.throws, hand_record.plays))
    player = Ordered(packed)
    assert player.discard(Seat.PONE, hand_record.deal.pone) == packed.throws[Seat.PONE]


# --- the container ---------------------------------------------------------------------------

def test_a_log_round_trips_through_disk(tmp_path):
    """M1's acceptance, through the packed format: award for award, hand for hand."""
    path = tmp_path / 'games.clog'
    written = games(12)
    header = write_games(path, written)
    assert header.games == len(written)

    for index, original in enumerate(written):
        back = read_game(path, index)
        assert back.winner is original.winner
        assert back.scores == original.scores
        assert back.length == original.length
        for before, after in zip(original.hands, back.hands):
            assert after.awards == before.awards
            assert after.scores_after == before.scores_after
            assert after.dealer is before.dealer


def test_games_can_be_read_in_any_order(tmp_path):
    """
    Random access is the point of a fixed-width record plus an index (§13 reviews one hand).

    Reading backwards must give the same answers as reading forwards, which it only does if the
    index is right and nothing depends on decode order.
    """
    path = tmp_path / 'games.clog'
    written = games(10)
    write_games(path, written)
    backwards = [read_game(path, i) for i in reversed(range(len(written)))]
    for original, back in zip(reversed(written), backwards):
        assert back.scores == original.scores


def test_read_games_yields_every_game(tmp_path):
    path = tmp_path / 'games.clog'
    written = games(8)
    write_games(path, written)
    assert [g.scores for g in read_games(path)] == [g.scores for g in written]


def test_an_out_of_range_game_raises(tmp_path):
    path = tmp_path / 'games.clog'
    write_games(path, games(3))
    with pytest.raises(IndexError):
        read_game(path, 3)


# --- the header, and §7.3.2's provenance ------------------------------------------------------

def test_the_header_records_the_rules_build(tmp_path):
    """
    §7.3.2's first row: every artifact carries the build it was made under.

    Because v4 rebuilds the rules (§16.1), a scoring divergence makes the numbers *incomparable*
    rather than merely dated (§3.7) — so this is the field that stops two rules engines being
    compared as though they were one.
    """
    path = tmp_path / 'games.clog'
    write_games(path, games(2))
    assert read_header(path).rules.hex() == rules_build()


def test_a_log_from_another_rules_build_is_refused(tmp_path):
    path = tmp_path / 'games.clog'
    write_games(path, games(2))
    blob = bytearray(path.read_bytes())
    blob[12] ^= 0xFF                                  # corrupt the recorded digest
    path.write_bytes(bytes(blob))
    with pytest.raises(ValueError, match='incomparable'):
        read_header(path)


def test_a_file_that_is_not_a_log_is_refused(tmp_path):
    path = tmp_path / 'nonsense.clog'
    path.write_bytes(b'not a log' + bytes(HEADER_BYTES))
    with pytest.raises(ValueError, match='not a cribbage log'):
        read_header(path)


def test_the_header_is_fixed_width_and_magic_leads(tmp_path):
    path = tmp_path / 'games.clog'
    write_games(path, games(2))
    assert path.read_bytes()[:len(MAGIC)] == MAGIC
    header = read_header(path)
    assert path.stat().st_size == (
        HEADER_BYTES + header.hands * HAND_BYTES + header.games * GAME_BYTES
    )


def test_an_empty_log_is_valid(tmp_path):
    path = tmp_path / 'empty.clog'
    header = write_games(path, [])
    assert (header.games, header.hands) == (0, 0)
    assert read_header(path).games == 0
    assert list(read_games(path)) == []
