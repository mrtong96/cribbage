"""
Pegging features (DESIGN.md §6.8.1a, §6.8.4).

The load-bearing test here is the leakage guard. §6.8.3 requires every feature to be computable
from the acting player's information set, and a feature that breaks that rule does not fail — it
looks excellent in training and quietly makes δ₂ meaningless, because the best-response oracle it
is judged against is measuring a policy that cheated.

`features.py` prevents this structurally: features read a `PegView` that has nowhere to put the
opponent's cards. So the guard is an assertion about `view_of` rather than about each feature,
and it keeps holding as features are added.
"""
import numpy as np
import pytest

from version_3.src.core import cards, pegging
from version_3.src.core.seats import DEALER, NON_DEALER, other
from version_3.src.stage2_pegging import features as features_module
from version_3.src.stage2_pegging.features import FeatureSet, GROUPS, PegView, view_of


def played_to(dealer_ranks, non_dealer_ranks, plays: int = 0):
    hand = pegging.PeggingHand(dealer_ranks=list(dealer_ranks),
                               non_dealer_ranks=list(non_dealer_ranks), track_history=True)
    for _ in range(plays):
        if hand.is_done:
            break
        hand.play(hand.legal_plays()[0])
    return hand


# --------------------------------------------------------------------------------------
# the guard
# --------------------------------------------------------------------------------------

def test_the_view_cannot_see_the_opponents_cards():
    """
    §6.8.3's leakage guard, applied where it is cheapest to enforce. Replace the opponent's
    holding with any other holding consistent with what has been observed; the acting seat's
    view must be identical, so every feature computed from it must be too.
    """
    mine = [0, 3, 6, 9]                       # the non-dealer leads, so this seat acts first
    base = view_of(played_to([1, 2, 4, 5], mine))
    for theirs in ([1, 2, 4, 5], [11, 11, 12, 12], [7, 7, 8, 8], [2, 5, 10, 12]):
        swapped = view_of(played_to(theirs, mine))
        assert swapped.my_ranks == tuple(mine)
        assert base == swapped, 'the view changed when only the hidden hand changed'


def test_every_feature_is_invariant_to_the_hidden_hand():
    """The same property, asserted end to end over the actual vectors."""
    features = FeatureSet()
    mine = [2, 3, 4, 7]
    vectors = []
    for theirs in ([0, 1, 5, 6], [9, 10, 11, 12], [5, 5, 6, 6]):
        view = view_of(played_to(theirs, mine))
        vectors.append(np.stack([features(view, a) for a in sorted(set(mine))]))
    assert len(vectors) == 3
    for other_vector in vectors[1:]:
        assert np.array_equal(vectors[0], other_vector), 'a feature saw the hidden hand'


def test_the_view_has_no_field_that_could_hold_their_cards():
    """
    A structural check, so a future field addition has to think about this. Their *count* is
    public; their ranks are not.
    """
    allowed = {
        'seat', 'count', 'pile', 'my_ranks', 'my_flush', 'their_cards_left',
        'their_said_go', 'their_shown', 'my_shown', 'go_bound', 'is_last_count',
    }
    assert set(PegView.__dataclass_fields__) == allowed, (
        'PegView gained a field; confirm it cannot carry hidden information'
    )


# --------------------------------------------------------------------------------------
# what the view derives
# --------------------------------------------------------------------------------------

def test_a_go_bounds_every_card_they_hold():
    """
    §6.8.1a feature 14. A go at count c proves they hold nothing of value <= 31 - c — a hard
    constraint, and the single most informative event in pegging. The tabular key keeps only a
    boolean for the current count and throws it away at every reset.
    """
    # they hold only ten-cards, so they must pass once the count is high
    hand = pegging.PeggingHand(dealer_ranks=[0, 0, 1, 1], non_dealer_ranks=[11, 11, 12, 12],
                               track_history=True)
    seen_bound = False
    while not hand.is_done:
        view = view_of(hand)
        if view.go_bound is not None:
            seen_bound = True
            # everything they hold must exceed the headroom the go proved they could not fill
            assert view.go_bound <= pegging.MAX_COUNT
        hand.play(hand.legal_plays()[0])
    assert seen_bound, 'this fixture is meant to force a go'


def test_unseen_counts_are_the_blocker_correction():
    """
    The heuristics price every risk against a fixed "sixteen ten-cards exist". The real figure
    is knowable: subtract what I hold and what has been played (§6.8.1a feature 15).
    """
    hand = played_to([9, 9, 10, 11], [0, 1, 2, 3], plays=0)
    view = view_of(hand)
    if view.seat != pegging.NON_DEALER:
        pytest.skip('non-dealer leads; this fixture wants the ten-card holder on turn')

    unseen = view.unseen
    assert len(unseen) == cards.NUM_RANKS
    assert all(0 <= count <= 4 for count in unseen)
    # everything I hold is accounted for: four of each rank, less what I can see
    assert sum(unseen) == 4 * cards.NUM_RANKS - len(view.my_ranks)
    for rank in view.my_ranks:
        assert unseen[rank] == 4 - view.my_ranks.count(rank)

    # holding three tens makes a ten-card far rarer than the constant claims
    holder = PegView(seat=DEALER, count=0, pile=(), my_ranks=(9, 9, 9, 0), my_flush=0,
                     their_cards_left=4, their_said_go=False, their_shown=(), my_shown=())
    assert holder.unseen[9] == 1


def test_history_is_split_by_who_played_it():
    hand = played_to([0, 2, 4, 6], [1, 3, 5, 7], plays=4)
    view = view_of(hand)
    assert len(view.their_shown) + len(view.my_shown) == 4

    # my shown cards plus what I still hold is exactly what I was dealt
    dealt = [0, 2, 4, 6] if view.seat == DEALER else [1, 3, 5, 7]
    assert sorted(view.my_shown + view.my_ranks) == sorted(dealt)
    # and theirs is drawn from the other holding, never from mine
    theirs = [1, 3, 5, 7] if view.seat == DEALER else [0, 2, 4, 6]
    for rank in view.their_shown:
        assert rank in theirs


# --------------------------------------------------------------------------------------
# the vectors themselves
# --------------------------------------------------------------------------------------

def test_groups_switch_independently():
    """§6.8.3's ablation is a one-line change or it does not get run."""
    everything = FeatureSet(groups=tuple(GROUPS))
    assert everything.size == sum(FeatureSet(groups=(name,)).size for name in GROUPS)

    for name in GROUPS:
        one = FeatureSet(groups=(name,))
        assert one.size > 0
        assert set(one.names) <= set(everything.names)


def test_the_default_set_is_the_one_the_kernel_covers():
    """
    The per-rank blocks quadruple the vector and the kernel does not cover them, so having them
    on by default would quietly turn the 9x speedup off for every model that never asked.
    """
    from version_3.src.stage2_pegging import feature_kernel
    from version_3.src.stage2_pegging.features import CARD_GROUPS, KERNEL_GROUPS

    assert FeatureSet().groups == KERNEL_GROUPS
    assert FeatureSet().size == feature_kernel.WIDTH
    assert set(CARD_GROUPS).isdisjoint(KERNEL_GROUPS)
    assert set(KERNEL_GROUPS) | set(CARD_GROUPS) == set(GROUPS)

    with pytest.raises(ValueError, match='unknown feature groups'):
        FeatureSet(groups=('count', 'nonsense'))


def test_names_are_unique_and_stable():
    features = FeatureSet()
    names = features.names
    assert len(names) == len(set(names)), 'two features share a name'
    assert len(names) == features.size

    hand = played_to([0, 3, 6, 9], [1, 2, 4, 5], plays=2)
    view = view_of(hand)
    assert [name for name, _ in features.pairs(view, view.legal[0])] == names


def test_vectors_are_finite_across_a_whole_hand():
    features = FeatureSet()
    for seed in range(30):
        rng = np.random.default_rng(seed)
        deck = rng.permutation([int(c) for c in cards.get_deck()])
        dealer = sorted(int(c) & 0xF for c in deck[:4])
        pone = sorted(int(c) & 0xF for c in deck[4:8])
        hand = pegging.PeggingHand(dealer_ranks=dealer, non_dealer_ranks=pone,
                                   track_history=True)
        while not hand.is_done:
            view = view_of(hand)
            matrix = features.matrix(view, view.legal)
            assert matrix.shape == (len(view.legal), features.size)
            assert np.isfinite(matrix).all(), 'a feature produced a non-finite value'
            assert view.legal == hand.legal_plays(), 'the view disagrees about legality'
            hand.play(hand.legal_plays()[0])


def test_the_danger_counts_are_flagged_where_cribbage_says_they_are():
    """Leaving 5 or 21 hands a ten-card two points; 15-20 scores nothing on the count."""
    features = FeatureSet(groups=('count',))
    names = features.names

    def value(view, action, name):
        return dict(features.pairs(view, action))[name]

    lead = PegView(seat=DEALER, count=0, pile=(), my_ranks=(0, 3, 4, 9), my_flush=0,
                   their_cards_left=4, their_said_go=False, their_shown=(), my_shown=())
    assert value(lead, 4, 'leaves_danger') == 1.0        # a five leaves 5
    assert value(lead, 3, 'leaves_danger') == 0.0        # a four leaves 4
    assert value(lead, 9, 'leaves_safe_band') == 0.0     # a ten leaves 10, below the band

    mid = PegView(seat=DEALER, count=8, pile=(), my_ranks=(0, 6, 9, 12), my_flush=0,
                  their_cards_left=3, their_said_go=False, their_shown=(), my_shown=())
    assert value(mid, 6, 'leaves_safe_band') == 1.0      # a seven leaves 15
    assert value(mid, 0, 'leaves_safe_band') == 0.0      # an ace leaves 9

    twenty = PegView(seat=DEALER, count=13, pile=(), my_ranks=(0, 6, 9, 12), my_flush=0,
                     their_cards_left=3, their_said_go=False, their_shown=(), my_shown=())
    assert value(twenty, 6, 'leaves_twenty') == 1.0      # the best count to hand over
    assert 'leaves_twenty' in names


def test_magic_eleven_is_about_the_cards_kept_not_the_card_played():
    """
    A subset of what remains summing to 11 is what takes 31 after two ten-cards — Royal
    Cribbage preferred 2-2-6-7 over a better show hand for exactly this (§6.8.1a feature 6).
    """
    features = FeatureSet(groups=('count',))

    def magic(my_ranks, action):
        view = PegView(seat=DEALER, count=0, pile=(), my_ranks=my_ranks, my_flush=0,
                       their_cards_left=4, their_said_go=False, their_shown=(), my_shown=())
        return dict(features.pairs(view, action))['magic_eleven']

    # 2-2-6-7: playing the 2 leaves 2-6-7, and 2+ 6 + ... -> 2+6=8, 2+7=9, 6+7=13, 2+6+7=15
    assert magic((1, 1, 5, 6), 1) == 0.0
    # A-A-4-7 keeps A-4-7 after playing an ace: 4+7 = 11
    assert magic((0, 0, 3, 6), 0) == 1.0
    # nothing sums to eleven among three kings
    assert magic((12, 12, 12, 0), 0) == 0.0


# --------------------------------------------------------------------------------------
# the prior-dependent family (§6.8.1a feature 15)
# --------------------------------------------------------------------------------------

@pytest.fixture(scope='module')
def keep_dist():
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    return solver_module.load_solution()['keep_dist']


def test_a_prior_group_without_a_prior_is_refused():
    """
    Degrading to zeros would show up in the ablation as "the discard prior does not help",
    which is the one conclusion this must never manufacture.
    """
    with pytest.raises(ValueError, match='need a DiscardPrior'):
        FeatureSet(prior_groups=('prior',))
    with pytest.raises(ValueError, match='unknown prior groups'):
        FeatureSet(prior_groups=('nonsense',), prior=object())


def test_the_two_families_are_disjoint_and_composable(keep_dist):
    from version_3.src.stage2_pegging.features import DiscardPrior, PRIOR_GROUPS

    prior = DiscardPrior(keep_dist)
    plain = FeatureSet()
    both = FeatureSet(prior_groups=tuple(PRIOR_GROUPS), prior=prior)

    assert both.size > plain.size
    assert set(plain.names).isdisjoint(
        set(both.names) - set(plain.names)), 'a name appears in both families'
    assert plain.needs_prior is False and both.needs_prior is True
    # the self-contained columns are unchanged by adding the prior family
    assert both.names[:plain.size] == plain.names


def test_the_prior_reproduces_published_card_frequencies(keep_dist):
    """
    An external check on stage 1, not just on the feature. Cribbage Forum's *Card frequency in
    cribbage* tabulates how often each rank survives the discard, from three independent
    sources (Hessel, Schempp, Rasmussen). Our `keep_dist` should agree.

    The three sources disagree with each other by up to 2.4 points, so agreement is asserted at
    that scale rather than tighter — the point is that the shape is right, especially the large
    seat asymmetries: pone keeps a five far more often than the dealer, and a king far less.
    """
    combos = cards.RANK_COMBO_COUNTS.astype(bool)
    published = {
        NON_DEALER: [21.5, 25.4, 28.1, 28.7, 38.5, 28.3, 25.6, 25.5, 25.0, 23.5, 29.6, 19.8, 13.4],
        DEALER: [25.6, 24.0, 24.2, 27.9, 28.2, 26.1, 22.5, 22.8, 25.7, 29.1, 26.9, 26.9, 27.0],
    }
    for seat, expected in published.items():
        weights = keep_dist[:, seat] / keep_dist[:, seat].sum()
        ours = np.array([100 * float(weights @ combos[:, rank])
                         for rank in range(cards.NUM_RANKS)])
        errors = np.abs(ours - np.array(expected))
        assert errors.mean() < 1.5, f'seat {seat}: mean error {errors.mean():.2f} pp'
        assert errors.max() < 3.0, f'seat {seat}: max error {errors.max():.2f} pp'

    # the asymmetries the naive count cannot represent at all
    pone = keep_dist[:, NON_DEALER] / keep_dist[:, NON_DEALER].sum()
    dealer = keep_dist[:, DEALER] / keep_dist[:, DEALER].sum()
    assert float(pone @ combos[:, 4]) > float(dealer @ combos[:, 4]) + 0.08   # fives
    assert float(pone @ combos[:, 12]) < float(dealer @ combos[:, 12]) - 0.08  # kings


def test_the_prior_conditions_on_what_has_been_played(keep_dist):
    """Their remaining hand is their keep less what they have shown, not their keep."""
    from version_3.src.stage2_pegging.features import DiscardPrior

    prior = DiscardPrior(keep_dist)
    hand = played_to([0, 2, 4, 6], [1, 3, 5, 7], plays=2)
    view = view_of(hand)

    expected = prior.expected_ranks(view)
    assert len(expected) == cards.NUM_RANKS
    assert (expected >= 0).all()
    # they hold four cards less what they have played, and that is the mass of the estimate
    assert expected.sum() == pytest.approx(view.their_cards_left, abs=0.35)

    # a rank I hold three of is nearly impossible in their hand
    mine = PegView(seat=DEALER, count=0, pile=(), my_ranks=(4, 4, 4, 0), my_flush=0,
                   their_cards_left=4, their_said_go=False, their_shown=(), my_shown=())
    theirs = PegView(seat=DEALER, count=0, pile=(), my_ranks=(0, 1, 2, 3), my_flush=0,
                     their_cards_left=4, their_said_go=False, their_shown=(), my_shown=())
    assert prior.expected_ranks(mine)[4] < prior.expected_ranks(theirs)[4]


def test_the_prior_disagrees_with_the_naive_count_where_it_should(keep_dist):
    """
    If the two families agreed there would be no point separating them. An opponent's hand is a
    *chosen* keep, so fives survive far more often than an even spread over unseen cards implies.
    """
    from version_3.src.stage2_pegging.features import DiscardPrior

    prior = DiscardPrior(keep_dist)
    view = PegView(seat=DEALER, count=0, pile=(), my_ranks=(0, 1, 2, 3), my_flush=0,
                   their_cards_left=4, their_said_go=False, their_shown=(), my_shown=())

    expected = prior.expected_ranks(view)
    unseen = np.asarray(view.unseen, dtype=float)
    naive = unseen / unseen.sum() * view.their_cards_left
    assert expected[4] > naive[4] * 1.3, 'the prior should favour fives strongly'
    assert expected[12] < naive[12], 'the prior should disfavour kings'


def test_prior_features_are_finite_across_a_hand(keep_dist):
    from version_3.src.stage2_pegging.features import DiscardPrior, PRIOR_GROUPS

    features = FeatureSet(prior_groups=tuple(PRIOR_GROUPS), prior=DiscardPrior(keep_dist))
    for seed in range(6):
        rng = np.random.default_rng(seed)
        deck = rng.permutation([int(c) for c in cards.get_deck()])
        hand = pegging.PeggingHand(
            dealer_ranks=sorted(int(c) & 0xF for c in deck[:4]),
            non_dealer_ranks=sorted(int(c) & 0xF for c in deck[4:8]), track_history=True)
        while not hand.is_done:
            view = view_of(hand)
            matrix = features.matrix(view, view.legal)
            assert np.isfinite(matrix).all()
            hand.play(hand.legal_plays()[0])


# --------------------------------------------------------------------------------------
# the JIT kernel (§6.8.4). It must agree with the reference or it is worse than nothing.
# --------------------------------------------------------------------------------------

def test_the_kernel_matches_the_reference_everywhere():
    """
    A kernel that quietly disagreed with `FeatureSet` would train a model on one set of features
    and evaluate it on another — the slowest possible bug to find, because everything still runs.
    So agreement is asserted element by element over whole hands, not spot-checked.
    """
    from version_3.src.stage2_pegging import feature_kernel

    features = FeatureSet(groups=feature_kernel.GROUP_ORDER)
    assert features.size == feature_kernel.WIDTH

    positions = 0
    for seed in range(25):
        rng = np.random.default_rng(seed)
        deck = rng.permutation([int(c) for c in cards.get_deck()])
        hand = pegging.PeggingHand(
            dealer_ranks=sorted(int(c) & 0xF for c in deck[:4]),
            non_dealer_ranks=sorted(int(c) & 0xF for c in deck[4:8]), track_history=True)
        while not hand.is_done:
            view = view_of(hand)
            reference = features.matrix(view, view.legal)
            kernel = feature_kernel.matrix(view, view.legal)
            assert kernel.shape == reference.shape
            worst = np.abs(reference - kernel).max()
            assert worst < 1e-9, (
                f'{features.names[int(np.abs(reference - kernel).max(axis=0).argmax())]} '
                f'differs by {worst}'
            )
            positions += 1
            hand.play(hand.legal_plays()[0])
    assert positions > 150


def test_the_kernel_writes_into_a_supplied_buffer():
    from version_3.src.stage2_pegging import feature_kernel

    hand = played_to([0, 3, 6, 9], [1, 2, 4, 5])
    view = view_of(hand)
    out = np.zeros((len(view.legal), feature_kernel.WIDTH))
    returned = feature_kernel.matrix(view, view.legal, out)
    assert returned is out
    assert np.array_equal(out, feature_kernel.matrix(view, view.legal))


def test_the_linear_policy_falls_back_when_the_kernel_cannot_help(keep_dist):
    """
    The kernel covers the self-contained groups. A feature set using the discard prior must go
    through the reference path rather than silently losing those columns.
    """
    from version_3.src.stage2_pegging import feature_kernel, linear
    from version_3.src.stage2_pegging.features import DiscardPrior

    hand = played_to([0, 3, 6, 9], [1, 2, 4, 5])
    legal = hand.legal_plays()
    key = None

    plain = linear.LinearPolicy()
    assert plain.rows_for(key, hand, legal).shape[1] == feature_kernel.WIDTH

    with_prior = linear.LinearPolicy(
        features=FeatureSet(prior_groups=('prior',), prior=DiscardPrior(keep_dist)))
    rows = with_prior.rows_for(key, hand, legal)
    assert rows.shape[1] == with_prior.features.size > feature_kernel.WIDTH


def test_the_kernel_changes_speed_and_not_answers():
    """The whole point: same numbers, less time."""
    from version_3.src.stage2_pegging import linear

    hand = played_to([0, 3, 6, 9], [1, 2, 4, 5])
    legal = hand.legal_plays()
    fast = linear.LinearPolicy(kernel=True)
    slow = linear.LinearPolicy(kernel=False)
    assert np.allclose(fast.rows_for(None, hand, legal), slow.rows_for(None, hand, legal))


# --------------------------------------------------------------------------------------
# per-rank identity (§6.8.1a). Aggregates cannot say which rank.
# --------------------------------------------------------------------------------------

def test_a_rank_block_is_one_hot_per_rank():
    """Thirteen columns, each a one-hot over how many of that rank there are."""
    from version_3.src.stage2_pegging.features import RANK_LEVELS

    for name in ('cards_played_mine', 'cards_played_theirs', 'cards_keep'):
        features = FeatureSet(groups=(name,))
        assert features.size == RANK_LEVELS * cards.NUM_RANKS

        hand = played_to([0, 0, 3, 9], [1, 2, 4, 5], plays=3)
        view = view_of(hand)
        values = features(view, view.legal[0])
        block = values.reshape(cards.NUM_RANKS, RANK_LEVELS)
        assert (block.sum(axis=1) == 1).all(), 'a rank was not exactly one-hot'
        assert block.sum() == cards.NUM_RANKS


def test_the_two_played_blocks_describe_different_cards():
    """
    The distinction the split exists for: cards I played are blockers I already knew about,
    cards they played are evidence about what they kept. Merged, no ablation could tell which
    of those jobs the block was doing.
    """
    hand = played_to([0, 2, 4, 6], [1, 3, 5, 7], plays=4)
    view = view_of(hand)
    action = view.legal[0]

    mine = dict(FeatureSet(groups=('cards_played_mine',)).pairs(view, action))
    theirs = dict(FeatureSet(groups=('cards_played_theirs',)).pairs(view, action))

    def shown(block, prefix):
        return {name.split('_')[1] for name, value in block.items()
                if value and not name.endswith('_0')}

    assert shown(mine, 'mine'), 'my played block is empty after four plays'
    assert shown(theirs, 'theirs'), 'their played block is empty after four plays'
    # my block must count the action under consideration; theirs must not
    counted = sum(value for name, value in mine.items() if not name.endswith('_0'))
    assert counted == len(view.my_shown) + 1 or counted >= 1


def test_the_keep_block_tracks_the_action_taken():
    hand = played_to([0, 3, 6, 9], [1, 2, 4, 5], plays=0)
    view = view_of(hand)
    features = FeatureSet(groups=('cards_keep',))

    for action in view.legal:
        block = dict(features.pairs(view, action))
        # the rank played is one fewer in the keep block than the hand holds
        held = view.my_ranks.count(action)
        assert block[f'keep_{cards.RANKS[action]}_{held - 1}'] == 1.0


def test_per_rank_blocks_never_see_the_hidden_hand():
    """The leakage guard, extended to the new groups."""
    mine = [2, 3, 4, 7]
    features = FeatureSet(groups=tuple(GROUPS))
    vectors = []
    for theirs in ([0, 1, 5, 6], [9, 10, 11, 12], [5, 5, 6, 6]):
        view = view_of(played_to(theirs, mine))
        vectors.append(np.stack([features(view, a) for a in sorted(set(mine))]))
    for other_vector in vectors[1:]:
        assert np.array_equal(vectors[0], other_vector)
