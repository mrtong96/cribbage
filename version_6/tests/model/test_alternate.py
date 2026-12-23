"""
The discard and the play solved against each other, each frozen in turn (DESIGN.md §4.3k).

The loop closes the last open end of the model: a discard is priced off a solved play and a play
is solved from the prior a discard produces, so until there is a loop one of the two is a
placeholder. §4.2's `best_show_keeper` is named one for exactly this reason.

What can be pinned here and what cannot are different things, and the difference is §5.7's. The
**mechanics** are exact and are asserted as such -- which axis a prior is indexed by, that the
play a round solved is the one the previous round's policy implies, that a fixed sample makes
the round a function. The **fixed point** is not an equilibrium and is not asserted to be one:
what is pinned is that the raw loop cycles, that mixing settles it, and that the mixing happens
to counts rather than to the conditionals built from them.
"""
import itertools

import numpy as np
import pytest

from version_6.src.jit import indexing
from version_6.src.model import alternate, boundary, discard
from version_6.src.rules.cards import deck_of
from version_6.src.rules.seats import DEALER, PONE
from version_6.src.rules.size import CRAMPED, MINI

ROUNDS = 3


def sampled(size, many, seed=5):
    """A fixed sample of deals, which is what makes the round-to-round motion the policy's."""
    every = list(itertools.combinations(deck_of(size), size.dealt))
    rng = np.random.default_rng(seed)
    at = rng.choice(len(every), min(many, len(every)), replace=False)
    return [every[int(i)] for i in at]


@pytest.fixture(scope='module')
def hands():
    return sampled(CRAMPED, 150)


@pytest.fixture(scope='module')
def window():
    return alternate.window_of(CRAMPED, 5)


@pytest.fixture(scope='module')
def run(hands, window):
    return alternate.alternate(CRAMPED, rounds=ROUNDS, steps=30, hands=hands, window=window)


def test_a_prior_is_indexed_by_the_axis_and_not_by_the_class(run):
    """
    §4.4a's compaction, at the one place the alternation has to cross it.

    A policy's `keeps` is over every `PEGGING` class and the window's root carries only the ones
    the deck can deal -- at three suits `CRAMPED` drops six of its 126. Handing the first where
    the second is expected would line every holding up against a neighbour's mass, and the solve
    would run, converge, and describe a game nobody plays.
    """
    keeps = {seat: run[0].tables[seat].keeps for seat in (PONE, DEALER)}
    classes = indexing.count(CRAMPED, indexing.PEGGING, CRAMPED.kept)
    assert keeps[PONE].shape[0] == classes

    wide = (np.arange(classes)[::2], np.arange(classes)[1::2])
    got = alternate.priors_of(keeps, wide)
    for seat in (PONE, DEALER):
        want = keeps[seat][wide[alternate.AXIS[seat]]]
        assert got[seat].shape == want.shape, 'as wide as the axis, not as the class count'
        assert np.allclose(got[seat], want / want.sum()), 'and renormalised over what is left'


def test_each_round_solves_the_play_the_round_before_implies(run, window):
    """
    **The join, and the only thing that makes this a loop rather than a run of solves.**

    A round's prior has to be the one the previous round's tables produce -- not the seed's, and
    not its own. Were it its own the loop would never move; were it the seed's the play would be
    solved against a discard nobody is playing, which is the placeholder the loop exists to
    retire. Checked against `priors_of` rather than against a number, since that function is the
    statement of what a prior is.
    """
    axes = window[0].root_class
    for at in range(1, ROUNDS):
        want = alternate.priors_of(
            {seat: run[at - 1].tables[seat].keeps for seat in (PONE, DEALER)}, axes)
        for seat in (PONE, DEALER):
            assert np.array_equal(run[at].prior[seat], want[seat])


def test_the_loop_leaves_the_placeholder_it_started_from(run, hands):
    """
    The seed is `best_show_keeper`, which prices nothing but its own show, and the first round
    prices the play as well. So the first round **must** move: a discard unchanged by being told
    what the pegging is worth would be saying the pegging term is worth nothing, which is the
    belief version_4 shipped (§4.2d).
    """
    room = discard.counting_room(CRAMPED)
    seed = discard.sweep_counts(CRAMPED, discard.best_show_keeper(CRAMPED, room), room, hands)
    assert run[0].moved > 0.0, 'pricing the play changed what gets kept'
    assert run[0].moved == max(alternate.apart(run[0].fresh[seat].keeps, seed.keeps)
                               for seat in (PONE, DEALER))


def test_the_two_seats_stop_discarding_alike(run):
    """
    They are seeded identically and must not stay that way: the dealer takes the crib and the
    pone concedes it, so the same throw is worth its own sign to each. A loop that kept them
    equal would be one where the seat never reached the objective.
    """
    last = run[-1].tables
    assert alternate.apart(last[PONE].keeps, last[DEALER].keeps) > 0.0
    assert not np.array_equal(last[PONE].pair, last[DEALER].pair), \
        'and they throw different cards, which is what the crib reads'


def test_mixing_settles_a_loop_that_otherwise_cycles(run, hands, window):
    """
    **§5.7's caveat, measured rather than quoted** (§4.3k).

    An argmax discard against an argmax discard is best response against best response, and what
    that does is cycle. Measured at `CRAMPED` over ten rounds the raw loop's movement falls from
    0.361 to about 0.15 and then stays between 0.148 and 0.191; solving the play four times as
    long leaves it between 0.143 and 0.243, so the floor belongs to the alternation and not to
    the CFR. Mixed at `1 / t` the same loop reaches 0.017 moved and 0.0036 settled by the tenth.

    Held here as the **ordering** over a short run, because the figures above want ten rounds and
    an hour: whatever the raw loop is doing at round three, mixing has to be doing it less. The
    mixed arm is the module's own run, so only the unmixed one is paid for here.
    """
    mixed = run
    raw = alternate.alternate(CRAMPED, rounds=ROUNDS, steps=30, hands=hands,
                              window=window, average=False)
    assert raw[0].moved == mixed[0].moved, 'the first round is the seed either way'
    assert all(one.settled == one.moved for one in raw), 'unmixed, the play faces the last round'
    assert mixed[-1].moved < raw[-1].moved, 'the policy itself steadies'
    assert mixed[-1].settled < mixed[-1].moved, 'and what the play faces steadies faster'


def test_the_mixture_is_taken_over_counts_and_not_over_the_tables(hands):
    """
    **Why `Counts` exists at all** (§4.3k).

    Every table a policy produces is a conditional -- `P(NOBS | PEGGING)`, the cut odds, the
    thrown spread -- and the mass each row was conditioned on is exactly what normalising threw
    away. Averaging the conditionals weights a row seen once equally with a row seen a thousand
    times, which is not the table of any policy; averaging the counts is the table of a policy
    that plays one round's choice part of the time and the other's the rest.

    Pinned on the sharpest case: two sweeps over disjoint samples, where a row present in only
    one of them gets its whole weight in the counts mixture and half in the table mixture.
    """
    size = CRAMPED
    room = discard.counting_room(size)
    pick = discard.best_show_keeper(size, room)
    first = discard.sweep_counts(size, pick, room, hands[:40])
    second = discard.sweep_counts(size, pick, room, hands[40:120])

    blended = first.blend(second, 0.5)
    assert np.allclose(blended.cond, 0.5 * (first.cond + second.cond))
    assert np.allclose(blended.keeps.sum(), 1.0)

    straight = 0.5 * (first.tables().cond + second.tables().cond)
    assert not np.allclose(blended.tables().cond, straight), \
        'the two mixtures differ, which is the whole reason the counts are kept'
    #: and a row only the heavier sweep saw survives at full weight through the counts
    seen = (first.cond.sum(axis=1) == 0) & (second.cond.sum(axis=1) > 0)
    assert seen.any(), 'the two samples do not cover the same classes'
    assert np.allclose(blended.tables().cond[seen], second.tables().cond[seen])


def test_a_fixed_sample_makes_the_round_a_function(hands, window):
    """
    **Why `hands` is held across rounds** (§4.3k).

    The movement between rounds is the diagnostic, so anything else that moves is noise read as
    signal. Resampling each round would mix the policy's motion with the sample's, and a settled
    loop would be indistinguishable from an unsettled one. Pinned by running the loop twice: the
    same sample has to give the same rounds, to the bit.
    """
    few = hands[:40]
    first = alternate.alternate(CRAMPED, rounds=2, steps=20, hands=few, window=window)
    again = alternate.alternate(CRAMPED, rounds=2, steps=20, hands=few, window=window)
    for a, b in zip(first, again):
        assert a.moved == b.moved and a.value == b.value and a.settled == b.settled
        for seat in (PONE, DEALER):
            assert np.array_equal(a.tables[seat].keeps, b.tables[seat].keeps)


def test_the_loop_runs_under_a_curved_objective_too():
    """
    The same loop with `W` read once over a whole hand (§4.3j), which is the form M15 will ask
    for -- exercised now rather than discovered to need a second path then.

    `MINI` and a handful of hands, because a round here pays for a `pair_spread` as well as a
    solve. What is checked is that the curved reading drives the loop at all and that it lands
    somewhere the affine one does not; which of the two is right is the objective's business and
    not the alternation's.
    """
    size = MINI
    hands = sampled(size, 40, seed=9)
    window = alternate.window_of(size, 5)
    wide = 2 * size.target
    #: a table that is not a differential anywhere: who is out, and nothing else
    done = np.zeros((wide, wide))
    done[size.target:, :] = 1.0
    edge = (size.target - 12, size.target - 12)

    got = np.arange(boundary.board_width(size))
    #: the same table read window-relative, which is what the boundary cuts on
    shifted = done[np.ix_(np.clip(edge[0] + got, 0, wide - 1),
                          np.clip(edge[1] + got, 0, wide - 1))]
    assert 0.0 < shifted.mean() < 1.0, 'a degenerate shift would test nothing'

    curved = alternate.alternate(size, rounds=2, steps=20, hands=hands, window=window,
                                 table=done, shifted=shifted, board=edge)
    flat = alternate.alternate(size, rounds=2, steps=20, hands=hands, window=window)
    assert all(one.moved >= 0.0 for one in curved)
    assert not np.array_equal(curved[-1].tables[PONE].keeps, flat[-1].tables[PONE].keeps), \
        'near the target the walk keeps something the differential does not'


def test_a_board_without_its_shifted_reading_is_refused_rather_than_solved_at_nil_nil(hands,
                                                                                      window):
    """
    **The one mistake nothing downstream can catch** (§4.3b, §4.3r).

    A round handed a board and an absolute table but left on a standing start's boundary sweeps
    its discard at the board and solves its play at nil-nil. Every array comes out the right
    shape, the artifact saves, and the model merely under-performs -- which is indistinguishable
    from a board where the EV model was already close to right. So it is refused at the top,
    before the minutes, rather than detected afterwards.
    """
    size = CRAMPED
    done = np.zeros((2 * size.target,) * 2)
    for missing, pair in (('shifted', {'table': done}), ('table', {'shifted': done})):
        with pytest.raises(ValueError, match='two readings of one surface'):
            alternate.alternate(size, rounds=1, steps=2, hands=hands, window=window,
                                board=(size.target - 4, size.target - 4), **pair)
        assert missing


def test_an_opening_replaces_the_placeholder_and_carries_no_rounds_with_it(hands, window):
    """
    **What a board model opens from** (§4.3r).

    `opening` and `resume` both start somewhere other than `best_show_keeper` and they weight it
    oppositely. A single round from an `opening` blends at `1 / 1`, so the opening supplies the
    prior its play is solved against and then its own sweep replaces it entirely; `resume` at the
    same policy would blend at `1 / (played + 1)` and leave most of the opening in place. This
    pins the first half of that: one round opened from a policy lands exactly where one round
    opened from the placeholder would, had the placeholder been that policy.
    """
    size = CRAMPED
    first = alternate.alternate(size, rounds=1, steps=4, hands=hands, window=window)
    opened = alternate.alternate(size, rounds=1, steps=4, hands=hands, window=window,
                                 opening={seat: first[-1].held[seat] for seat in (PONE, DEALER)})
    kept = alternate.alternate(size, rounds=2, steps=4, hands=hands, window=window)

    for seat in (PONE, DEALER):
        #: the round's own sweep, undiluted -- `fresh` and `held` agree at `1 / 1`
        assert np.allclose(opened[-1].held[seat].keeps, opened[-1].fresh[seat].keeps)
        #: and it is not round two of the plain loop, which blends at one half
        assert not np.allclose(opened[-1].held[seat].keeps, kept[-1].held[seat].keeps)
    #: round one's `moved` is the distance from what it opened from, not `nan`
    assert np.isfinite(opened[-1].moved)


def test_an_opening_and_a_resume_are_refused_together(hands, window):
    """One says the run starts here and the other says it continues; both cannot be true."""
    size = CRAMPED
    first = alternate.alternate(size, rounds=1, steps=2, hands=hands, window=window)
    counts = {seat: first[-1].held[seat] for seat in (PONE, DEALER)}
    with pytest.raises(ValueError, match='starts an alternation'):
        alternate.alternate(size, rounds=2, steps=2, hands=hands, window=window,
                            opening=counts, resume=(counts, 1))


def test_a_resumed_run_continues_the_blend_rather_than_restarting_it(hands, window):
    """
    **What `resume` has to carry** (§4.3k).

    The blend is at `1 / played` and `played` counts from the start of the alternation, so a run
    picked up at round three has to be told it is round three: mixing a fourth sweep at one half
    would weight three rounds of evidence like one. Pinned by splitting a four-round run in two
    and requiring the halves to agree with it to the bit.
    """
    few = hands[:40]
    whole = alternate.alternate(CRAMPED, rounds=4, steps=20, hands=few, window=window)
    first = alternate.alternate(CRAMPED, rounds=2, steps=20, hands=few, window=window)
    after = alternate.alternate(CRAMPED, rounds=4, steps=20, hands=few, window=window,
                                resume=(first[-1].held, 2))

    assert [one.value for one in after] == [one.value for one in whole[2:]]
    assert [one.settled for one in after] == [one.settled for one in whole[2:]]
    for got, want in zip(after, whole[2:]):
        for seat in (PONE, DEALER):
            assert np.array_equal(got.tables[seat].keeps, want.tables[seat].keeps)
            assert np.array_equal(got.held[seat].cond, want.held[seat].cond)


def test_a_resumed_run_reports_no_movement_for_its_first_round(hands, window):
    """
    `moved` is the distance from the previous round's **unblended** sweep, and a round leaves the
    blend behind rather than the sweep. So the one round that cannot have it says so instead of
    reporting the distance from something else, and every round after it is the real quantity.
    """
    few = hands[:40]
    first = alternate.alternate(CRAMPED, rounds=2, steps=20, hands=few, window=window)
    after = alternate.alternate(CRAMPED, rounds=4, steps=20, hands=few, window=window,
                                resume=(first[-1].held, 2))
    whole = alternate.alternate(CRAMPED, rounds=4, steps=20, hands=few, window=window)

    assert np.isnan(after[0].moved)
    assert after[1].moved == whole[3].moved


def test_a_run_that_is_already_finished_is_refused(hands, window):
    """A resume past the round it finishes at is a mistake about which file was handed over."""
    few = hands[:40]
    first = alternate.alternate(CRAMPED, rounds=2, steps=20, hands=few, window=window)
    with pytest.raises(ValueError, match='already played'):
        alternate.alternate(CRAMPED, rounds=2, steps=20, hands=few, window=window,
                            resume=(first[-1].held, 2))
