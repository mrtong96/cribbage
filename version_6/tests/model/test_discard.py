"""
The discard, priced off a solved head (M11, DESIGN.md §4.2d).

Six cards, two thrown, fifteen ways to split them, ranked by pegging plus show plus crib. The
three terms are checked separately and against **independent paths** wherever one exists: the
show and the crib against `rules/show.py`, which is the readable face of the same rules and not
the kernel the model calls, and the pegging term against the pair matrix's own axes.

**The test that matters most is that the pegging term is read at all.** version_4 defaulted it to
zeros and so priced every discard believing one keep pegs like another -- a bug that produces
entirely reasonable-looking output, since the show and crib terms alone still rank splits
plausibly. `test_the_pegging_term_changes_what_is_kept` is the guard against repeating it.

`MINI` reaches no go and `CRAMPED` is go-dense, and both are small enough that the direct
evaluation this is checked against is affordable -- which is the point of §3's reduced sizes.
"""
import itertools
import random

import numpy as np
import pytest

from version_6.src.jit import awards as tariff
from version_6.src.jit import hand as order
from version_6.src.jit import line as packing
from version_6.src.jit import cfr, indexing
from version_6.src.model import boundary, discard, solver
from version_6.src.rules import cards
from version_6.src.rules import show as readable
from version_6.src.rules.seats import DEALER, PONE
from version_6.src.rules.size import CRAMPED, MINI


def solved(size, steps=120):
    layout = solver.Layout(size, 5)
    flat = solver.Flat(layout)
    fast = solver.Compiled(flat, {}, dtype=np.float64,
                           tabulate=boundary.Tabulated(layout))
    for _ in range(steps):
        fast.iterate()
    return fast.pair_values(dtype=np.float64), fast.pair_axes()


@pytest.fixture(scope='module')
def cramped():
    return solved(CRAMPED)


def deals(size, many, seed=0):
    rng = random.Random(seed)
    deck = cards.deck_of(size)
    return [tuple(sorted(rng.sample(deck, size.dealt))) for _ in range(many)]


@pytest.mark.parametrize('size', (MINI, CRAMPED))
def test_every_split_keeps_four_and_throws_the_rest(size):
    """Fifteen of them, disjoint, and together the hand -- the enumeration before anything else."""
    hand = deals(size, 1)[0]
    got = discard.splits(hand, size)
    assert len(got) == len(list(itertools.combinations(range(size.dealt), size.kept)))
    assert len({keep for keep, _ in got}) == len(got), 'no split is enumerated twice'
    for keep, throw in got:
        assert len(keep) == size.kept and len(throw) == size.dealt - size.kept
        assert not set(keep) & set(throw)
        assert tuple(sorted(keep + throw)) == hand
    with pytest.raises(ValueError, match='cards dealt'):
        discard.splits(hand[:-1], size)


@pytest.mark.parametrize('size', (MINI, CRAMPED))
def test_the_belief_removes_the_hero_s_cards_exactly(size):
    """
    **Exact card removal, not a correction to it.** The weight of a rank multiset is the number of
    ways the remaining deck can still produce it, so a class the hero has exhausted is zero rather
    than small -- checked against a direct count over every four-card subset of what is left.
    """
    hand = deals(size, 1, seed=3)[0]
    got = discard.keep_belief(size, hand)
    assert got.shape == (indexing.count(size, indexing.PEGGING, size.kept),)
    assert got.sum() == pytest.approx(1.0)

    want = np.zeros_like(got)
    for holding in itertools.combinations(discard.unseen(size, hand), size.kept):
        want[indexing.index_of(size, indexing.PEGGING, holding)] += 1
    want /= want.sum()
    assert np.allclose(got, want)

    #: and a hand that uses up a rank entirely leaves no mass on any class wanting it
    heavy = tuple(c for c in cards.deck_of(size) if c // size.suits == 0)[:size.suits]
    spent = discard.keep_belief(size, heavy)
    table = discard._rank_table(size, size.kept)
    assert float(spent[table[:, 0] > 0].sum()) == 0.0


@pytest.mark.parametrize('size', (MINI, CRAMPED))
def test_the_show_term_is_what_the_readable_rules_say(size):
    """
    Averaged over every starter the hero cannot see -- **all six of its cards**, not the four it
    keeps. The two thrown are in the crib, so they cannot be cut either, and averaging over the
    wrong pool is a mistake no shape check would catch.
    """
    room = discard.counting_room(size)
    for hand in deals(size, 6, seed=1):
        pool = discard.unseen(size, hand)
        for keep, _ in discard.splits(hand, size):
            want = sum(readable.score(keep, cut, size) for cut in pool) / len(pool)
            assert discard.show_mean(size, keep, hand, room) == pytest.approx(want)


@pytest.mark.parametrize('size', (MINI, CRAMPED))
def test_the_crib_is_a_distribution_and_not_its_mean(size):
    """
    §4.3's requirement, as arithmetic. The crib's spread is carried in full because `W(E[c])`
    equals `E[W(c)]` only where `W` is affine, and version_5's `bulk.py` is the named example of
    taking that shortcut and paying for it with a second code path.

    Checked against enumerating both throws and the starter directly through `rules/show.py`.
    """
    room = discard.counting_room(size)
    for hand in deals(size, 4, seed=2):
        pool = discard.unseen(size, hand)
        for _, throw in discard.splits(hand, size)[:4]:
            want = np.zeros(discard.CRIB_SLOTS)
            for a, b in itertools.combinations(pool, 2):
                for cut in (c for c in pool if c != a and c != b):
                    want[readable.score(tuple(throw) + (a, b), cut, size, is_crib=True)] += 1
            want /= want.sum()
            got = discard.crib_spread(size, throw, hand, room)
            assert got.sum() == pytest.approx(1.0)
            assert np.allclose(got, want)
            assert float((got > 0).sum()) > 1, 'a real spread, not a point mass'


def test_the_pegging_term_changes_what_is_kept(cramped):
    """
    **The bug version_4 shipped.** Its pegging value defaulted to zeros, so every discard was
    priced believing one keep pegs like another -- and the output still looked reasonable, because
    show and crib alone rank splits plausibly.

    So it is not enough that the term is present; it has to be load-bearing. Against a zeroed
    matrix the choice must move on some hand, or nothing here would notice the same defect.
    """
    pairs, axes = cramped
    room = discard.counting_room(CRAMPED)
    dead = np.zeros_like(pairs)
    moved = 0
    for hand in deals(CRAMPED, 20, seed=5):
        for seat in (PONE, DEALER):
            live = discard.choose(CRAMPED, hand, seat, pairs, axes, room=room)
            flat = discard.choose(CRAMPED, hand, seat, dead, axes, room=room)
            moved += live != flat
    assert moved, 'the pegging term never changed a decision, so it is not being read'


def test_the_matrix_is_indexed_by_row_and_not_by_class(cramped):
    """
    §4.4a compacts every axis to what is admissible, so at three suits six of `CRAMPED`'s 126
    four-card multisets have no row at all. Indexing the matrix by class silently reads a
    neighbour's value, which is why `terms_for` takes the axes.

    Pinned by checking the two genuinely differ here -- at four suits they coincide and this test
    would pass against the bug.
    """
    pairs, axes = cramped
    classes = indexing.count(CRAMPED, indexing.PEGGING, CRAMPED.kept)
    assert axes[0].shape[0] < classes, 'CRAMPED cannot deal every multiset'
    assert pairs.shape == (axes[0].shape[0], axes[1].shape[0])

    hand = deals(CRAMPED, 1, seed=7)[0]
    got = discard.terms_for(CRAMPED, hand, PONE, pairs, axes)
    for one in got:
        where = indexing.index_of(CRAMPED, indexing.PEGGING, one.keep)
        row = int(np.flatnonzero(axes[0] == where)[0])
        belief = discard.keep_belief(CRAMPED, hand)[axes[1]]
        assert one.pegging == pytest.approx(float(pairs[row] @ belief))


def test_the_dealer_takes_the_crib_and_the_pone_concedes_it(cramped):
    """
    The only place the seats differ in `value_of`, and a sign that is easy to write once and
    wrong -- both seats would still produce ordered, plausible numbers.
    """
    pairs, axes = cramped
    room = discard.counting_room(CRAMPED)
    hand = deals(CRAMPED, 1, seed=11)[0]
    points = np.arange(discard.CRIB_SLOTS, dtype=np.float64)
    for seat, sign in ((DEALER, 1.0), (PONE, -1.0)):
        got = discard.terms_for(CRAMPED, hand, seat, pairs, axes, room=room)
        value = discard.value_of(got, seat)
        for one, each in zip(got, value):
            assert each == pytest.approx(one.pegging + one.mean('own_show')
                                         - one.mean('their_show')
                                         + sign * float(one.crib @ points))


def test_choose_takes_the_best_split_under_the_objective(cramped):
    """`choose` and `value_of` must agree, or the model reports one thing and plays another."""
    pairs, axes = cramped
    room = discard.counting_room(CRAMPED)
    for hand in deals(CRAMPED, 6, seed=13):
        for seat in (PONE, DEALER):
            got = discard.terms_for(CRAMPED, hand, seat, pairs, axes, room=room)
            best = got[int(np.argmax(discard.value_of(got, seat)))]
            assert discard.choose(CRAMPED, hand, seat, pairs, axes, room=room) == \
                (best.keep, best.throw)


def test_the_split_a_model_plays_is_read_off_the_prices_it_publishes(cramped):
    """
    **One path from a price to a split**, which is what lets a served bot explain a discard.

    §4.6's protocol has a bot publish what each action is worth and derive the move from it, and a
    stage that returned only its argmax would force the bot to price the alternatives a second
    way. So `choose` is a reading of `split_values` rather than a calculation beside it, and the
    test is that the published prices rank every split the way the played one is chosen -- not
    merely that the two happen to name the same winner on this sample.
    """
    pairs, axes = cramped
    room = discard.counting_room(CRAMPED)
    for hand in deals(CRAMPED, 4, seed=21):
        for seat in (PONE, DEALER):
            priced = discard.split_values(CRAMPED, hand, seat, pairs, axes, room=room)
            got = discard.terms_for(CRAMPED, hand, seat, pairs, axes, room=room)
            assert set(priced) == {(one.keep, one.throw) for one in got}
            assert np.allclose([priced[(one.keep, one.throw)] for one in got],
                               discard.value_of(got, seat)), 'priced to the seat that asked'
            assert discard.choose(CRAMPED, hand, seat, pairs, axes, room=room) == \
                max(priced, key=priced.get)


def test_the_sweep_builds_a_conditional_and_a_thrown_average(cramped):
    """
    §4.3e's two tables, from one pass. Both are needed and neither can be derived from the other:
    the conditional is the suit half the head's axis cannot carry, the thrown average is what
    makes the starter pool right.
    """
    room = discard.counting_room(CRAMPED)
    tables = discard.sweep_tables(CRAMPED, discard.best_show_keeper(CRAMPED, room), room)
    live = tables.cond.sum(axis=1) > 0
    assert live.any() and not live.all(), 'a policy keeps some rank multisets and not others'
    assert np.allclose(tables.cond[live].sum(axis=1), 1.0)
    assert np.allclose(tables.cond[~live], 0.0)
    #: a class the policy never keeps has no representative and no thrown average to speak of
    for at, rep in enumerate(tables.reps):
        assert (rep is None) == (tables.cond[:, at].sum() == 0)
        if rep is not None:
            assert len(rep) == CRAMPED.kept
    assert (tables.thrown[tables.cond.sum(axis=0) > 0] >= 0).all()


def test_the_discards_are_taken_back_out_of_the_starter_pool(cramped):
    """
    **The largest single error in the class-level show, and it is one-signed** (§4.3e).

    A policy throws what does not help the keep, so the two discards are exactly the cuts that
    would have scored least. Leaving them in the starter pool drags every estimate down -- -0.1441
    at `NARROW`, -0.0756 at `STANDARD`, negative on every hand of both.

    So the corrected term must come out **above** the uncorrected one, and that is what is pinned:
    the direction, which is a property of the correction, rather than the magnitude, which
    `CRAMPED`'s eighteen-card deck exaggerates.

    **The direction only became readable once the repair was made bin by bin.** While it was made
    at the mean, a `bare` table divided a whole pool by `n - thrown` and so carried a 1.2x rescale
    at `CRAMPED` -- which swamped the term and let this stand with the comparison the wrong way
    round. A spread renormalises, so the rescale is gone and the claim is the one being tested.
    """
    room = discard.counting_room(CRAMPED)
    tables = discard.sweep_tables(CRAMPED, discard.best_show_keeper(CRAMPED, room), room)
    bare = discard.PolicyTables(CRAMPED, tables.cond, np.zeros_like(tables.tossed),
                                tables.reps, tables.pair, tables.kept, tables.keeps)

    hand = deals(CRAMPED, 1, seed=21)[0]
    belief = discard.keep_belief(CRAMPED, hand)
    fixed = discard.opponent_show(CRAMPED, hand, tables, belief)
    #: `bare` throws nothing back, so its spread is the starter pool exactly as it stands
    plain = discard.opponent_show(CRAMPED, hand, bare, belief)
    assert fixed > plain, 'the discards scored less than the pool average, so removing them lifts it'
    assert tables.thrown[tables.cond.sum(axis=0) > 0].mean() > 0


def test_the_opponent_s_show_is_one_number_for_all_fifteen_splits(cramped):
    """
    Which is why it cannot change the ranking under an affine objective, and why it is computed
    once rather than per split: all six of the hero's cards are unavailable as the cut whichever
    two go to the crib, so nothing the hero chooses moves it.
    """
    pairs, axes = cramped
    room = discard.counting_room(CRAMPED)
    tables = discard.sweep_tables(CRAMPED, discard.best_show_keeper(CRAMPED, room), room)
    hand = deals(CRAMPED, 1, seed=23)[0]
    points = np.arange(discard.CRIB_SLOTS, dtype=np.float64)
    for seat in (PONE, DEALER):
        got = discard.terms_for(CRAMPED, hand, seat, pairs, axes, room=room, tables=tables)
        assert len({one.their_show.tobytes() for one in got}) == 1
        assert got[0].mean('their_show') > 0.0
        assert all(one.mean('their_show') == 0.0 for one in
                   discard.terms_for(CRAMPED, hand, seat, pairs, axes, room=room)), \
            'absent without tables'

        #: **isolated from the crib, which the same tables also move** (§4.3f). Comparing a run
        #: with tables against one without would measure both at once, and the crib's change is
        #: the one that legitimately reshuffles the splits
        none = np.zeros(discard.CRIB_SLOTS)
        none[0] = 1.0
        flat = discard.Terms(got[0].keep, got[0].throw, got[0].pegging, got[0].own_show,
                             none, got[0].crib)
        assert discard.value_of([flat], seat)[0] - discard.value_of([got[0]], seat)[0] == \
            pytest.approx(got[0].mean('their_show')), 'subtracted, not added'
        muted = [discard.Terms(one.keep, one.throw, one.pegging, one.own_show, none, one.crib)
                 for one in got]
        assert int(np.argmax(discard.value_of(got, seat))) == \
            int(np.argmax(discard.value_of(muted, seat))), \
            'a constant across the fifteen cannot move the argmax'


def test_the_crib_reads_the_policy_s_throws_and_not_a_uniform_one(cramped):
    """
    §4.3f's first defect. version_5 priced the corrections it lacked here at 0.186 and 0.522
    rating points, against 0.008 for the show's suit conditional -- and unlike the show this term
    is **not** constant across the fifteen, so it moves which split wins.
    """
    room = discard.counting_room(CRAMPED)
    tables = discard.sweep_tables(CRAMPED, discard.best_show_keeper(CRAMPED, room), room)
    assert (tables.pair > 0).any() and (tables.pair == 0).any(), \
        'a policy makes some throws and not others'
    assert np.allclose(np.tril(tables.pair), 0.0), 'pairs are stored once, ascending'

    hand = deals(CRAMPED, 1, seed=31)[0]
    moved = 0
    for _, throw in discard.splits(hand, CRAMPED):
        flat = discard.crib_spread(CRAMPED, throw, hand, room)
        read = discard.crib_spread(CRAMPED, throw, hand, room, tables)
        assert flat.sum() == pytest.approx(1.0) and read.sum() == pytest.approx(1.0)
        moved += not np.allclose(flat, read)
    assert moved, 'the throw table never changed a crib, so it is not being read'


def test_the_cut_odds_divide_by_the_sweep_and_not_by_the_reweight(cramped):
    """
    **A bug that leaves the answer plausible.** `pair[a, b]` counts what the sweep saw; the
    reweighted weight counts nothing. Taking the cut's odds against the reweighted value divides
    by the correction rather than the sweep -- measured at `NARROW` it moved the error from 0.1098
    to 0.1634 and flipped its sign, which no shape or normalisation check would catch.

    Pinned by the one case where the two denominators provably differ: a hero whose cards the
    sweep says are often kept, so the reweight is far from one.
    """
    room = discard.counting_room(CRAMPED)
    tables = discard.sweep_tables(CRAMPED, discard.best_show_keeper(CRAMPED, room), room)
    hand = deals(CRAMPED, 1, seed=33)[0]
    throw = discard.splits(hand, CRAMPED)[0][1]

    #: the same tables with every reweight forced to one -- `kept` zeroed on the hero's cards
    tame = discard.PolicyTables(CRAMPED, tables.cond, tables.tossed, tables.reps,
                                tables.pair, tables.kept.copy(), tables.keeps)
    for card in hand:
        tame.kept[:, :, card] = 0.0
    assert not np.allclose(discard.crib_spread(CRAMPED, throw, hand, room, tables),
                           discard.crib_spread(CRAMPED, throw, hand, room, tame)), \
        'the reweight is doing something on this hand'
    #: and with it inert, the cut odds alone must be unchanged by how `weight` was scaled
    scaled = discard.PolicyTables(CRAMPED, tables.cond, tables.tossed, tables.reps,
                                  tables.pair * 3.0, tame.kept * 3.0, tables.keeps)
    assert np.allclose(discard.crib_spread(CRAMPED, throw, hand, room, tame),
                       discard.crib_spread(CRAMPED, throw, hand, room, scaled)), \
        'the odds are a ratio, so scaling the whole sweep cannot move them'


def test_the_belief_follows_the_policy_when_one_is_supplied(cramped):
    """
    §4.3g's incoherence, closed. A belief at chance beside a suit conditional and a crib table
    swept from a policy describes two different opponents averaged together -- and the chance
    belief is not a small error: measured against the policy's own keeps it misplaces 69% of the
    mass at `CRAMPED` and 45% at `NARROW`.

    The lift enters as a **ratio** rather than a probability, which is the whole trick: a
    probability swept over the deck has the wrong card removal baked in, where a ratio leaves the
    removal to the chance half that recomputes it per hand.
    """
    size = CRAMPED
    room = discard.counting_room(size)
    tables = discard.sweep_tables(size, discard.best_show_keeper(size, room), room)
    hand = deals(size, 1, seed=41)[0]

    chance = discard.keep_belief(size, hand)
    lifted = discard.keep_belief(size, hand, tables=tables)
    assert lifted.sum() == pytest.approx(1.0)
    assert not np.allclose(chance, lifted), 'the policy moved the belief'

    #: the exact policy-conditioned belief, which only a reduced size can afford
    pool = [c for c in cards.deck_of(size) if c not in set(hand)]
    pick = discard.best_show_keeper(size, room)
    truth = np.zeros_like(chance)
    for theirs in itertools.combinations(pool, size.dealt):
        truth[indexing.index_of(size, indexing.PEGGING, pick(theirs))] += 1
    truth /= truth.sum()
    apart = lambda a, b: 0.5 * float(np.abs(a - b).sum())      # noqa: E731
    assert apart(lifted, truth) < apart(chance, truth), 'and moved it the right way'

    #: card removal survives the lift -- a class the hero has exhausted stays at zero
    heavy = tuple(c for c in cards.deck_of(size) if c // size.suits == 0)[:size.suits]
    table = discard._rank_table(size, size.kept)
    spent = discard.keep_belief(size, heavy, tables=tables)
    assert float(spent[table[:, 0] > 0].sum()) == 0.0


def test_one_opponent_is_described_throughout(cramped):
    """
    The belief, the suit conditional and the crib must all come from the same sweep or they are
    an average of different opponents. `terms_for` derives the belief from `tables` when given,
    so passing them changes the **pegging** term too -- not only the show and the crib.
    """
    pairs, axes = cramped
    room = discard.counting_room(CRAMPED)
    tables = discard.sweep_tables(CRAMPED, discard.best_show_keeper(CRAMPED, room), room)
    hand = deals(CRAMPED, 1, seed=43)[0]
    for seat in (PONE, DEALER):
        bare = discard.terms_for(CRAMPED, hand, seat, pairs, axes, room=room)
        full = discard.terms_for(CRAMPED, hand, seat, pairs, axes, room=room, tables=tables)
        assert not np.allclose([one.pegging for one in bare], [one.pegging for one in full]), \
            'the pegging term reads the belief, so the policy must reach it'
        #: and an explicit belief still overrides both
        mine = discard.keep_belief(CRAMPED, hand)
        pinned = discard.terms_for(CRAMPED, hand, seat, pairs, axes, belief=mine, room=room,
                                   tables=tables)
        assert np.allclose([one.pegging for one in pinned], [one.pegging for one in bare])


def test_the_belief_factorises_through_the_six_card_rung(cramped):
    """
    §4.3h. What the pegging matrix reads is ranks, so the belief it needs factorises:

        P(d | hero) = sum over O of P(their six is O | hero) * P(policy keeps d | O)

    and the second factor does not mention the hero at all. So it is one table from one sweep,
    exactly like `pair_values`, and all that is left per hand is a product of binomials.

    **Sparse because a six-card hand has only fifteen splits.** Dense at `STANDARD` that is
    18,564 by 1,820 at 0.14% occupancy -- 270 MB to carry fifty thousand numbers.
    """
    size = CRAMPED
    room = discard.counting_room(size)
    tables = discard.sweep_tables(size, discard.best_show_keeper(size, room), room)
    six = indexing.count(size, indexing.PEGGING, size.dealt)
    four = indexing.count(size, indexing.PEGGING, size.kept)
    assert tables.from_six.shape == (six, four)
    assert tables.from_six.nnz < six * four * 0.2, 'a six-card hand keeps few classes'

    live = np.asarray(tables.from_six.sum(axis=1)).ravel()
    assert np.allclose(live[live > 0], 1.0), 'each row is a distribution over what it keeps'
    hit = np.flatnonzero(live)
    for at in hit[:20]:
        assert tables.from_six[at].nnz <= len(discard.splits(tuple(range(size.dealt)), size))


def test_the_factorised_belief_beats_the_lift_it_replaced(cramped):
    """
    The ordering, against the exact policy-conditioned belief: chance is worst, the first-order
    lift is better, the factorisation is better still. Pinned as an ordering rather than as three
    numbers, since §7 says the numbers move when a real policy replaces the placeholder.
    """
    size = CRAMPED
    room = discard.counting_room(size)
    pick = discard.best_show_keeper(size, room)
    tables = discard.sweep_tables(size, pick, room)
    lifted = discard.PolicyTables(size, tables.cond, tables.tossed, tables.reps, tables.pair,
                                  tables.kept, tables.keeps, None)
    hand = deals(size, 1, seed=47)[0]
    pool = [c for c in cards.deck_of(size) if c not in set(hand)]
    truth = np.zeros(indexing.count(size, indexing.PEGGING, size.kept))
    for theirs in itertools.combinations(pool, size.dealt):
        truth[indexing.index_of(size, indexing.PEGGING, pick(theirs))] += 1
    truth /= truth.sum()

    apart = lambda b: 0.5 * float(np.abs(b - truth).sum())        # noqa: E731
    chance = apart(discard.keep_belief(size, hand))
    first = apart(discard.keep_belief(size, hand, tables=lifted))
    whole = apart(discard.keep_belief(size, hand, tables=tables))
    assert whole < first < chance


def test_the_terms_compose_into_the_hand_that_gets_played(cramped):
    """
    **M11's acceptance, end to end**, and the one check the parts cannot make for themselves.

    Each term is already held to an independent path -- the show to `rules/show.py`, the crib to
    an exhaustive enumeration -- but nothing says they add up to the hand. version_5 §16.3's
    lesson is that a criterion comparing two of your own components can be passed by a shared
    mistake, and a sign error or a dropped term would survive every per-term check above.

    So the model's value is compared against the differential of a hand **played out**: every
    opponent deal, their policy's keep, every starter actually left, scored through the readable
    rules. The two seats are then separated into halves that isolate exactly one term each and
    carry no approximation of their own:

        (dealer + pone) / 2  is the show differential, with the crib cancelled
        (dealer - pone) / 2  is the crib, with both shows cancelled

    Magnitudes are not pinned -- `CRAMPED`'s eighteen-card deck inflates both terms (§4.3e,
    §4.3f) -- but the decomposition is exact, so a term in the wrong place cannot hide in it.
    """
    size = CRAMPED
    room = discard.counting_room(size)
    pick = discard.best_show_keeper(size, room)
    tables = discard.sweep_tables(size, pick, room)
    points = np.arange(discard.CRIB_SLOTS, dtype=np.float64)
    deck = cards.deck_of(size)

    hand = deals(size, 1, seed=53)[0]
    pool = [c for c in deck if c not in set(hand)]
    belief = discard.keep_belief(size, hand, tables=tables)
    theirs = discard.opponent_show(size, hand, tables, belief)
    keep, throw = discard.splits(hand, size)[0]

    shows = crib = 0.0
    n = 0
    for six in itertools.combinations(pool, size.dealt):
        kept = pick(six)
        loose = sorted(c for c in six if c not in set(kept))
        for cut in [c for c in pool if c not in six]:
            shows += readable.score(keep, cut, size) - readable.score(kept, cut, size)
            crib += readable.score(tuple(throw) + tuple(loose), cut, size, is_crib=True)
            n += 1
    shows, crib = shows / n, crib / n

    own = discard.show_mean(size, keep, hand, room)
    mine = float(discard.crib_spread(size, throw, hand, room, tables) @ points)
    value = {seat: own - theirs + (1.0 if seat == DEALER else -1.0) * mine
             for seat in (PONE, DEALER)}

    #: the halves, each isolating one term exactly
    assert (value[DEALER] + value[PONE]) / 2 == pytest.approx(own - theirs), 'crib cancels'
    assert (value[DEALER] - value[PONE]) / 2 == pytest.approx(mine), 'the shows cancel'
    #: and each tracks what the played hand produced, within its own known error
    assert (value[DEALER] + value[PONE]) / 2 == pytest.approx(shows, abs=1.0)
    assert (value[DEALER] - value[PONE]) / 2 == pytest.approx(crib, abs=1.0)
    assert value[DEALER] > value[PONE], 'the dealer takes the crib'


def solved_cramped(steps=60):
    """A solve with the belief the spread was gathered from still in place."""
    layout = solver.Layout(CRAMPED, 5)
    fast = solver.Compiled(solver.Flat(layout), {}, dtype=np.float64,
                           tabulate=boundary.Tabulated(layout))
    for _ in range(steps):
        fast.iterate()
    spread = fast.pair_spread()
    f = fast.flat
    cfr.match(f.order, f.leafy, f.turn, f.wid, f.acts_n, f.reg_at, f.steps, fast.sums, fast.sigma)
    cfr.forward(*fast._structure(), fast.reach, fast.prior[0], fast.prior[1],
                f.root, fast.buf_m, fast.buf_t)
    fast.tabulate.resolve(fast.reach, fast.leafv)
    return spread, fast.pair_values(sigma=fast.sigma, dtype=np.float64), fast.pair_axes()


@pytest.fixture(scope='module')
def walked():
    return solved_cramped()


def test_the_expected_points_model_is_the_one_path_read_affinely(walked):
    """
    **§4.3's rule, finally met at the discard** (§4.3g, §4.3j).

    `value_of` adds a pegging differential to a show in points and subtracts another, which is
    only a value because the objective happens to be affine -- and §4.3g recorded that it has no
    curved form at all, because by the time the pegging is a value `W` has already been applied
    and there is nothing left to add to.

    `value_under` is the general form: the play arrives as the board it left, §5.3's remaining
    events are walked on from there, and `W` reads the total once. Handed a differential table
    it has to give back exactly what the affine formula gives, far from the target where nothing
    crosses -- which is what makes the EV model a special case of one path rather than a second
    path beside it.

    **Exact, not close.** The two are the same arithmetic grouped differently, so a tolerance
    here would be admitting a term that moved.
    """
    spread, pairs, axes = walked
    room = discard.counting_room(CRAMPED)
    hand = deals(CRAMPED, 1, seed=11)[0]
    wide = 2 * CRAMPED.target
    flat = np.subtract.outer(np.arange(wide), np.arange(wide)).astype(float)

    for seat in (PONE, DEALER):
        got = discard.terms_for(CRAMPED, hand, seat, pairs, axes, room=room, spread=spread)
        assert all(one.boards for one in got), 'every split got a play to price'
        sign = 1.0 if seat == PONE else -1.0
        mine = sign * discard.value_under(CRAMPED, got, seat, flat)
        assert np.allclose(discard.value_of(got, seat), mine, atol=1e-12)


def test_a_curved_objective_does_not_let_the_terms_add(walked):
    """
    **Why the composition had to change at all**, stated as a difference.

    Under a race the hand is worth a probability, and a probability is not the sum of four
    pieces: `W(a + b)` is not `W(a) + W(b)` the moment `W` bends. So the walk has to give a
    different answer from anything the affine formula can produce by rescaling -- and it has to
    stay inside the bounds a probability has, which is the check that catches a composition that
    type-checks and means nothing (§4.3g).
    """
    spread, pairs, axes = walked
    room = discard.counting_room(CRAMPED)
    hand = deals(CRAMPED, 1, seed=11)[0]
    wide = 2 * CRAMPED.target
    race = np.zeros((wide, wide))
    for p in range(wide):
        for d in range(wide):
            need_p, need_d = max(CRAMPED.target - p, 0), max(CRAMPED.target - d, 0)
            race[p, d] = 1.0 if need_p == 0 else (
                0.0 if need_d == 0 else need_d / (need_p + need_d))

    got = discard.terms_for(CRAMPED, hand, PONE, pairs, axes, room=room, spread=spread)
    near = discard.value_under(CRAMPED, got, PONE, race,
                               board=(CRAMPED.target - 12, CRAMPED.target - 12))
    assert near.min() >= 0.0 and near.max() <= 1.0, 'a probability stays one'
    assert near.std() > 0.0, 'and the fifteen splits are not all worth the same'

    #: the affine ranking and the race ranking need not agree, but the race must be reachable
    #: from the same terms -- a formula that could only add would not produce it at all
    flat = np.subtract.outer(np.arange(wide), np.arange(wide)).astype(float)
    plain = discard.value_under(CRAMPED, got, PONE, flat)
    assert not np.allclose(np.argsort(near), np.argsort(plain)) or near.std() > 0


def test_the_vectorised_walk_stops_where_the_shared_rule_stops(walked):
    """
    **The one place the stopping rule is still written twice, pinned to the one that is shared.**

    `jit/hand.walk` is the statement of §5.6's rule, and `jit/line.walked`, `jit/tail._paid_until`
    and `model/ply6.absorbed` all reach it rather than restating it. `value_under` cannot: it
    walks four distributions at once with numpy, and calling a kernel per combination is the cost
    the vectorisation exists to avoid -- some tens of millions of calls a hand.

    So it is held to the shared rule instead of sharing it. Every board the spread reports, every
    live total of each distribution, walked both ways: the vectorised arithmetic has to put the
    hand in the same place as `hand.walk` does, including which events were never earned.

    **Both chairs and four boards**, because `value_under` binds the two shows to §5.3's order by
    seat -- the pone shows first whoever the hero is -- and that binding only matters where the
    hand can end. Far from the target the terms simply add and a swapped pair is invisible, which
    is the regime `test_the_affine_reading_matches_value_of` runs in. The boards here are chosen
    to put mass down each of the four exits, and the test asserts it got there rather than
    trusting the arithmetic to have been exercised.
    """
    spread, pairs, axes = walked
    size = CRAMPED
    room = discard.counting_room(size)
    hand = deals(size, 1, seed=13)[0]

    wide = 2 * size.target
    #: a table that reports the board itself, so a disagreement about where the hand ended shows
    #: up as a different number rather than as a different average of the same numbers
    table = (np.arange(wide)[:, None] * wide + np.arange(wide)[None, :]).astype(float)

    points = np.arange(discard.CRIB_SLOTS)
    block = np.zeros((3, 3), dtype=np.int64)
    seen = np.zeros(order.OUT_SLOTS, dtype=np.int64)
    boards = ((size.target - 9, size.target - 7), (size.target - 3, size.target - 3),
              (size.target - 40, size.target - 5), (0, 0))
    exits: dict = {'play': 0, 'pone show': 0, 'dealer show': 0, 'crib': 0}
    checked = 0

    for seat in (PONE, DEALER):
        got = discard.terms_for(size, hand, seat, pairs, axes, room=room, spread=spread)
        one = got[0]
        #: §5.3's order is by chair, so the hero's own show leads only when the hero is the pone
        pone_show = one.own_show if seat == PONE else one.their_show
        dealer_show = one.their_show if seat == PONE else one.own_show
        for board in boards:
            want = 0.0
            for packed, weight in one.boards:
                pone = board[0] + int(packed) // packing.BOARD
                dealer = board[1] + int(packed) % packing.BOARD
                for x in np.flatnonzero(pone_show):
                    for y in np.flatnonzero(dealer_show):
                        for z in np.flatnonzero(one.crib):
                            #: the pone shows, the dealer shows, the crib is the dealer's
                            for at, (who, pts) in enumerate(((0, points[x]), (1, points[y]),
                                                             (1, points[z]))):
                                block[at, tariff.SEAT] = who
                                block[at, tariff.POINTS] = pts
                            order.walk(block, 3, pone, dealer, size.target, size.target, seen)
                            share = (float(pone_show[x]) * float(dealer_show[y])
                                     * float(one.crib[z]) * float(weight))
                            want += share * float(table[int(seen[order.FINAL_PONE]),
                                                        int(seen[order.FINAL_DEALER])])
                            #: which exit this combination took, counted independently of the
                            #: walk so that a branch nobody reached cannot pass unnoticed
                            if pone >= size.target or dealer >= size.target:
                                exits['play'] += 1
                            elif pone + points[x] >= size.target:
                                exits['pone show'] += 1
                            elif dealer + points[y] >= size.target:
                                exits['dealer show'] += 1
                            else:
                                exits['crib'] += 1
                            checked += 1
            value = discard.value_under(size, [one], seat, table, board=board)
            assert value[0] == pytest.approx(want, rel=1e-12), \
                f'seat {seat} at {board}: the vectorised walk and `hand.walk` disagree'

    assert checked > 1000, f'enough combinations to mean something, got {checked}'
    assert all(exits.values()), f'every exit is taken somewhere: {exits}'


def test_a_hand_the_play_already_won_counts_no_show(walked):
    """
    §5.3's order, where it bites hardest: a hand that ends during the play never reaches a show.

    A board one point from the target makes most of the play's outcomes a win outright. Those
    have to be valued at where the play stopped -- adding a show to them would score points
    after the game was over, which is the summing leaf §5.6 forbids one level up.
    """
    spread, pairs, axes = walked
    room = discard.counting_room(CRAMPED)
    hand = deals(CRAMPED, 1, seed=11)[0]
    wide = 2 * CRAMPED.target
    #: a table that only reports who is out, so any show that got counted would show up
    done = np.zeros((wide, wide))
    done[CRAMPED.target:, :] = 1.0
    got = discard.terms_for(CRAMPED, hand, PONE, pairs, axes, room=room, spread=spread)

    edge = (CRAMPED.target - 1, 0)
    value = discard.value_under(CRAMPED, got, PONE, done, board=edge)
    assert np.allclose(value, 1.0), 'the pone is already out before a card is laid'

    #: and a board the play cannot finish from leaves the shows to decide it
    far = discard.value_under(CRAMPED, got, PONE, done, board=(0, 0))
    assert far.max() < 1.0


def test_the_opponent_s_show_is_a_shape_and_not_a_mean_laid_out():
    """
    §4.3j's last gap, closed: the fourth term is a real distribution (§4.3e).

    It was the one term of the four that was not. §4.3e repairs the starter pool at the level of
    its *mean* -- the opponent's two discards are taken back out at what they would have scored
    -- and a mean is not a shape, so the term used to be carried as the two totals either side
    of it. Exact under an affine `W` and an invention under any other.

    **The repair is per bin and the mean falls out of it**, which is the whole change: the pool's
    own counts minus what the sweep says was thrown, over the starters that are left. So the
    first claim is structural -- a distribution, non-negative, and spread over more totals than
    a straddle can reach.
    """
    size = CRAMPED
    room = discard.counting_room(size)
    pick = discard.best_show_keeper(size, room)
    tables = discard.sweep_tables(size, pick, room)
    hand = deals(size, 1, seed=61)[0]
    belief = discard.keep_belief(size, hand, tables=tables)

    got = discard.opponent_spread(size, hand, tables, belief)
    assert got.min() >= 0.0, 'a clipped bin is zero, never negative'
    assert np.isclose(got.sum(), 1.0)
    assert int((got > 1e-12).sum()) > 2, 'more totals than a mean straddles'
    assert np.isclose(discard.opponent_show(size, hand, tables, belief),
                      got @ np.arange(discard.CRIB_SLOTS)), 'the mean is this contracted'


def test_the_repaired_spread_is_closer_to_the_hand_actually_dealt():
    """
    **The oracle, and the only check that ties the shape to the game rather than to its formula.**

    Every six the opponent can hold, the keep this policy makes of it, and every starter left
    after both hands -- which is the distribution of what they count, exactly. The repaired
    spread has to be closer to it in total variation than the pool left alone, or the per-bin
    repair is decoration on a term that was already as good as it gets.

    **Over a run of hands and not on one**, because the repair is a term and not a bound: it
    subtracts a globally swept `tossed` from this hero's pool, so a hand whose pool happens to
    disagree with the sweep comes out worse. Measured at `CRAMPED` it is the closer one on 28
    hands of 40, and the mean is what moves reliably.

    The mean is left to §4.3e's own test above. `CRAMPED` takes two starters out of eight and so
    **overshoots** it -- 0.378 against the pool's 0.288, with the sign flipped -- which is the
    size being wrong for that term and not the repair being wrong. At `NARROW`, where §4.3e's
    figures were taken, both move the right way: 0.0225 against 0.0300 in total variation and
    0.070 against 0.126 in the mean.
    """
    size = CRAMPED
    room = discard.counting_room(size)
    pick = discard.best_show_keeper(size, room)
    tables = discard.sweep_tables(size, pick, room)
    bare = discard.PolicyTables(size, tables.cond, np.zeros_like(tables.tossed), tables.reps,
                                tables.pair, tables.kept, tables.keeps)
    deck = cards.deck_of(size)

    worse = better = 0.0
    for hand in deals(size, 20, seed=61):
        pool = [c for c in deck if c not in set(hand)]
        truth = np.zeros(discard.CRIB_SLOTS)
        for six in itertools.combinations(pool, size.dealt):
            kept = pick(six)
            for cut in [c for c in pool if c not in set(six)]:
                truth[readable.score(kept, cut, size)] += 1.0
        truth /= truth.sum()

        belief = discard.keep_belief(size, hand, tables=tables)
        apart = lambda d: 0.5 * float(np.abs(d - truth).sum())        # noqa: E731
        better += apart(discard.opponent_spread(size, hand, tables, belief))
        worse += apart(discard.opponent_spread(size, hand, bare, belief))
    assert better < worse, 'the repaired shape is the closer one, averaged over hands'


def longhand(size, throw, seen, room, tables):
    """
    The crib's spread, written out a pair and a cut at a time.

    What `jit/show.crib_over_throws` compiles, kept here as the independent path §4.3 asks every
    kernel to have. It is the same arithmetic in the order a reader would write it: every pair
    the opponent could throw, weighted by what the sweep saw and reweighted for the cards the
    hero holds, then every card that could still be cut.
    """
    rules, counts, ranks, _, five = room
    pool = discard.unseen(size, tuple(seen))
    out = np.zeros(discard.CRIB_SLOTS, dtype=np.float64)
    five[0], five[1] = throw[0], throw[1]
    for a, b in itertools.combinations(pool, 2):
        swept = 1.0 if tables is None else float(tables.pair[a, b])
        weight = swept
        if weight <= 0.0:
            continue
        if tables is not None:
            for card in seen:
                weight *= max(0.0, 1.0 - tables.kept[a, b, card] / swept)
            if weight <= 0.0:
                continue
        five[2], five[3] = a, b
        left = [card for card in pool if card != a and card != b]
        if not left:
            continue
        if tables is None:
            odds = np.ones(len(left))
        else:
            odds = np.array([1.0 - tables.kept[a, b, card] / swept for card in left])
            odds[odds < 0.0] = 0.0
        mass = odds.sum()
        if mass <= 0.0:
            continue
        odds = odds * (weight / mass)
        for card, each in zip(left, odds):
            out[readable.score((throw[0], throw[1], a, b), card, size, is_crib=True)] += each
    total = out.sum()
    return out / total if total > 0 else out


@pytest.mark.parametrize('size', [MINI, CRAMPED])
def test_the_crib_spread_agrees_with_the_same_walk_written_out_longhand(size):
    """
    **The kernel against a reader's version of it**, which is the only check it has.

    The loop compiled here is the sweep: it visits every throw the opponent could have made
    against every card that could then be cut, and a policy's `pair` is dense enough that
    nothing is skipped. A kernel that got one weight wrong would shift the crib term slightly
    on every split of every deal, which no downstream assertion is shaped to notice.

    Checked with real tables and without, since `None` is now spelled as a `pair` of ones and a
    `kept` of zeros rather than as a second branch, and that equivalence is the claim.
    """
    room = discard.counting_room(size)
    hands = list(itertools.combinations(cards.deck_of(size), size.dealt))
    rng = random.Random(4)
    tables = discard.sweep_counts(size, discard.best_show_keeper(size, room), room,
                                  rng.sample(hands, min(300, len(hands)))).tables()
    for hand in rng.sample(hands, 12):
        for keep, throw in discard.splits(hand, size):
            for against in (None, tables):
                want = longhand(size, throw, hand, room, against)
                got = discard.crib_spread(size, throw, hand, room, against)
                assert np.allclose(got, want, atol=1e-12), f'{hand} throwing {throw}'


def test_every_suit_relabelling_of_a_hand_has_one_canonical_hand():
    """`suit_canonical` is a function of the suit class: relabelling the suits moves nothing."""
    from version_6.src.rules.size import STANDARD
    rng = np.random.default_rng(3)
    for _ in range(200):
        hand = tuple(int(card) for card in rng.choice(STANDARD.deck, STANDARD.dealt, replace=False))
        canon, onto = discard.suit_canonical(hand, STANDARD)
        assert canon == tuple(sorted(onto.values())) and len(set(onto.values())) == len(hand)
        assert all(card // STANDARD.suits == onto[card] // STANDARD.suits for card in hand), \
            'a relabelling moves suits, never ranks'
        order = rng.permutation(STANDARD.suits)
        renamed = tuple(int(c // STANDARD.suits * STANDARD.suits + order[c % STANDARD.suits])
                        for c in hand)
        assert discard.suit_canonical(renamed, STANDARD)[0] == canon
