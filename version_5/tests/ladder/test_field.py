"""
§9.8's crossed field, and the property that makes it readable.

**The six discards are a chain, and a chain is only worth building if each link is real.** Two of
the links are *defined* to be null in one seat -- counting your own crib is counting no crib at
all when you are the pone -- and a field where the null links were somewhere else, or where a link
that should bite did not, would still produce a ratings table. It would just be measuring
something other than the skill its names claim.
"""
import numpy as np
import pytest

from version_5.src.ladder import field, rung as rungmod
from version_5.src.model.discard import Terms, additive, both_cribs, own_crib, show_only
from version_5.src.rules.seats import Player, Seat
from version_5.src.rules.size import MINI, STANDARD

#: a crib score axis, and terms that make each objective's contribution distinguishable
CRIB = np.array([0.0, 1.0, 2.0, 3.0])
TERMS = Terms(hand=5.0, play=0.25, heels=0.5, villain=1.5)


def held(objective, seat):
    return np.asarray(objective(TERMS, CRIB, seat), dtype=np.float64)


# --- the objectives --------------------------------------------------------------------------

def test_the_show_only_objective_sees_nothing_but_the_keep():
    """The weakest rung that is still trying: it cannot tell one throw from another."""
    for seat in (Seat.PONE, Seat.DEALER):
        got = held(show_only, seat)
        assert got.shape == CRIB.shape, 'every objective answers over the whole crib axis'
        assert np.allclose(got, TERMS.hand), 'the crib changed a value it should not reach'


def test_counting_your_own_crib_is_counting_none_when_you_are_the_pone():
    """
    **A definitional null, and the field depends on it.** `d-owncrib` is `d-show` for the pone and
    something else for the dealer; if it differed for the pone too it would be a third policy
    wearing the name of a second.
    """
    assert np.allclose(held(own_crib, Seat.PONE), held(show_only, Seat.PONE))
    assert not np.allclose(held(own_crib, Seat.DEALER), held(show_only, Seat.DEALER))


def test_counting_both_cribs_is_counting_your_own_when_you_are_the_dealer():
    """The other definitional null: the dealer's crib is the only crib, so the two agree there."""
    assert np.allclose(held(both_cribs, Seat.DEALER), held(own_crib, Seat.DEALER))
    assert not np.allclose(held(both_cribs, Seat.PONE), held(own_crib, Seat.PONE))


def test_the_pone_subtracts_the_crib_and_the_dealer_adds_it():
    """Which is the whole of `not feeding theirs`, and a sign error here would invert the rung."""
    assert np.all(np.diff(held(both_cribs, Seat.DEALER)) > 0)
    assert np.all(np.diff(held(both_cribs, Seat.PONE)) < 0)


def test_the_full_objective_adds_the_play_and_the_reduced_ones_do_not():
    """§9.8's last link: `d-ev` is `d-modelcrib` plus the keep's pegging value."""
    gap = held(additive, Seat.DEALER) - held(both_cribs, Seat.DEALER)
    assert np.allclose(gap, TERMS.play + TERMS.heels - TERMS.villain)
    # the heels and the villain are the same for every candidate, so only `play` can reorder them
    assert np.allclose(np.diff(gap), 0.0)


# --- the crossing ----------------------------------------------------------------------------

class Half:
    """A rung that records which half of a crossing asked it."""

    def __init__(self, tag, seen):
        self.tag, self.seen = tag, seen

    def reseed(self, seed):
        self.seen.append((self.tag, 'reseed', seed))
        return self

    def discard(self, state):
        self.seen.append((self.tag, 'discard'))
        return (0, 1)

    def choose(self, state):
        self.seen.append((self.tag, 'choose'))
        return 2


class Stub(rungmod.Rung):
    def __init__(self, tag, seen, name):
        self.tag, self.seen, self.name = tag, seen, name

    def player(self, seed=None, temperature=0.0):
        return Half(self.tag, self.seen)


def test_a_crossed_rung_takes_each_decision_from_the_half_that_owns_it():
    """
    If either half could answer the other's question, the gap between `a+p` and `b+p` would stop
    being `a` against `b` -- which is the only thing the grid is for.
    """
    seen = []
    got = rungmod.Crossed(MINI, Stub('throw', seen, 'a'), Stub('play', seen, 'b'), name='a+b')
    player = got.player(3)
    player.discard(None)
    player.choose(None)
    assert seen == [('throw', 'discard'), ('play', 'choose')]


def test_the_two_halves_do_not_share_a_stream():
    """§9.2: two policies driven from one seed would correlate decisions the field varies."""
    seen = []
    rungmod.Crossed(MINI, Stub('throw', seen, 'a'), Stub('play', seen, 'b')).player(11)
    got = rungmod.Crossed(MINI, Stub('throw', seen, 'a'), Stub('play', seen, 'b'))
    got.player(11).reseed(11)
    seeds = [one[2] for one in seen if one[1] == 'reseed']
    assert len(set(seeds)) == len(seeds) > 1, 'both halves were given the same stream'


def test_a_discard_only_policy_refuses_to_lay():
    """
    Raising rather than playing something legal. A `Throwing` reaching a lay means the crossing is
    wired backwards, and a quiet legal card would make a rung that is not the one its name says.
    """
    got = rungmod.Throwing(MINI, object())
    with pytest.raises(NotImplementedError, match='asked to lay'):
        got.choose(None)


# --- the field -------------------------------------------------------------------------------

def test_a_field_without_the_model_keeps_the_rungs_it_can_build():
    """
    §9.1: a name means one policy. A rung whose artifacts are missing is dropped rather than
    quietly replaced by a weaker one, or two runs on different machines would not be comparable.
    """
    class Bare:
        size, pegging, ev = MINI, None, None
        crib = shows = hands = None

    got = field.discards(Bare())
    assert set(got) == {'d-uniform'}


def test_every_rung_is_named_for_both_of_its_halves():
    """
    A grid where two rungs share a discard needs the play in the name to tell them apart.

    `p-high` is what §9.8 called `p-heuristic`. The rename is deliberate and the name is the
    identity (§9.1): the rung lays the highest-*ranked* legal card and passes up fifteens to do
    it, so a rating carrying the word "heuristic" claimed something the policy never did. A run
    under the old name is not comparable to one under the new, which is the point of changing it.
    """
    class Bare:
        size, pegging, ev = MINI, None, None
        crib = shows = hands = None

    parts = Bare()
    got = field.crossed(MINI, parts=parts)
    assert [one.name for one in got] == ['d-uniform+p-uniform', 'd-uniform+p-high']
    assert len({one.name for one in got}) == len(got)


# --- the whole field, against real hands -----------------------------------------------------

@pytest.fixture(scope='module')
def real():
    """
    The field as it actually ships. Slow -- the tables are seconds and the beliefs sweep a million
    hand classes -- so one fixture serves every test below it.
    """
    parts = field.Parts(STANDARD)
    if parts.pegging is None or parts.ev is None:
        pytest.skip('this tree has no EV model, so there is no chain to check')
    return parts, field.discards(parts)


def deals(count):
    from version_5.src.jit import dealing
    from version_5.src.rules import hand as rules_hand

    dealing.seed(5)
    deck, into = dealing.fresh(STANDARD), np.zeros((2, STANDARD.dealt), dtype=np.int64)
    return [rules_hand.deal(STANDARD, deck, into).pone for _ in range(count)]


def picks(got, name, seat, hands):
    return [frozenset(got[name].discarder.choose(seat, six)) for six in hands]


def test_the_chain_is_null_exactly_where_it_is_defined_to_be(real):
    """
    **The acceptance test.** Two links are definitionally null in one seat: counting your own crib
    is counting nothing when you are the pone, and counting both cribs is counting your own when
    you are the dealer. A field where a null landed elsewhere would still produce a ratings table
    -- it would just be measuring something other than the skill its names claim.
    """
    _, got = real
    hands = deals(60)

    as_pone = {n: picks(got, n, Seat.PONE, hands) for n in ('d-show', 'd-owncrib')}
    assert as_pone['d-show'] == as_pone['d-owncrib'], 'the pone has no crib of its own to count'

    as_dealer = {n: picks(got, n, Seat.DEALER, hands) for n in ('d-owncrib', 'd-blindcrib')}
    assert as_dealer['d-owncrib'] == as_dealer['d-blindcrib'], "the dealer's crib is the only one"


def test_every_other_link_changes_the_discard(real):
    """A link that changed nothing would be a rung that costs games to rate and says nothing."""
    _, got = real
    hands = deals(60)
    for seat, a, b in ((Seat.DEALER, 'd-show', 'd-owncrib'),
                       (Seat.PONE, 'd-owncrib', 'd-blindcrib'),
                       (Seat.PONE, 'd-blindcrib', 'd-modelcrib'),
                       (Seat.DEALER, 'd-blindcrib', 'd-modelcrib'),
                       (Seat.PONE, 'd-modelcrib', 'd-ev'),
                       (Seat.DEALER, 'd-modelcrib', 'd-ev')):
        first, second = picks(got, a, seat, hands), picks(got, b, seat, hands)
        differ = sum(1 for x, y in zip(first, second) if x != y)
        assert differ, f'{a} and {b} chose identically on every hand as {seat.name.lower()}'


def test_the_play_term_moves_the_discard(real):
    """
    §9.8's last link, and the one this field was built to price: a hand chosen for the show and a
    hand chosen for the show *and* the peg are different hands.
    """
    _, got = real
    hands = deals(60)
    differ = sum(1 for x, y in zip(picks(got, 'd-modelcrib', Seat.PONE, hands),
                                   picks(got, 'd-ev', Seat.PONE, hands)) if x != y)
    assert differ / len(hands) > 0.05, 'the pegging term barely reaches the discard'


def test_the_whole_grid_is_eighteen_named_rungs(real):
    parts, _ = real
    got = field.crossed(STANDARD, parts=parts)
    assert len(got) == 18 and len({one.name for one in got}) == 18
    assert all('+' in one.name for one in got)


def test_a_crossed_rung_plays_a_legal_game(real):
    """The crossing has to reach the driver as an ordinary player, or none of this is rateable."""
    from version_5.src.game import driver

    parts, _ = real
    grid = {one.name: one for one in field.crossed(STANDARD, parts=parts)}
    hero, villain = grid['d-ev+p-head'], grid['d-show+p-uniform']
    record = driver.play_game({Player.FIRST: hero.player(1), Player.SECOND: villain.player(2)},
                              size=STANDARD, seed=7)
    assert record.winner is not None
    assert max(record.scores.values()) >= STANDARD.target


# --- the swept table -------------------------------------------------------------------------

def test_a_swept_discard_refuses_to_rank():
    """
    A table of argmaxes cannot price the alternatives, and saying so beats returning one throw.

    The trainer prices what a player gave up (§12.4), which needs the ranking; a `Swept` that
    answered with its single throw would report every alternative as costing nothing.
    """
    got = field.Swept(MINI, {}, np.zeros((1, MINI.thrown), dtype=np.int64), name='d-test')
    with pytest.raises(NotImplementedError, match='argmax'):
        got.rank((0, 1, 2, 3), Seat.PONE)


def test_the_belief_a_seat_is_given_is_the_other_seats_throws():
    """
    §5.8's belief is what the *villain* throws, so a seat asking is handed its opponent's.

    Crossing these would make every crib-aware rung model itself, which is a different policy
    that would still rate above the ones below it and would not look wrong anywhere.
    """
    seen = {}

    def opponent(seat):
        seen[seat] = True
        return seat

    assert field.belief_for(opponent, Seat.PONE) is Seat.DEALER
    assert field.belief_for(opponent, Seat.DEALER) is Seat.PONE
    assert field.belief_for(None, Seat.PONE) is None, 'no belief reads as the untouched deck'


def test_the_chain_the_sweeper_reads_is_the_chain_the_field_builds():
    """
    One list, because a sweeper and a field that disagreed would serve `d-ev`'s throws under
    `d-modelcrib`'s name -- a rung that is not the rung its name says it is (§9.1).
    """
    assert [name for name, _, _ in field.CHAIN] == \
        ['d-show', 'd-owncrib', 'd-blindcrib', 'd-modelcrib', 'd-ev']
    assert [worth for _, worth, _ in field.CHAIN] == \
        [show_only, own_crib, both_cribs, both_cribs, additive]
    assert [belief for _, _, belief in field.CHAIN] == [False, False, False, True, True], \
        'only the two rungs that model a villain may read the EV model'
