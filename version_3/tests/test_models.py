"""
The bake-off's model classes (DESIGN.md §6.8.2, §6.8.4).

What matters here is that every model satisfies the same contracts, because §6.8.3's whole
argument is that δ₂ is unbiased between them: the referee reaches a policy through `Policy`
alone, so anything implementing it can be judged on equal terms. A model that quietly failed one
of these would still train and still produce a number — it would just be a number about
something else.
"""
import numpy as np
import pytest

from version_3.src.core import cards, pegging
from version_3.src.core.seats import DEALER, NON_DEALER, SEATS
from version_3.src.stage2_pegging import env, learner, linear, mlp
from version_3.src.stage2_pegging import policy as policy_module
from version_3.src.stage2_pegging.features import FeatureSet


def a_hand():
    return pegging.PeggingHand(dealer_ranks=[0, 3, 6, 9], non_dealer_ranks=[1, 2, 4, 5],
                               track_history=True)


MODELS = [
    ('tabular', policy_module.TabularPolicy),
    ('linear', linear.LinearPolicy),
    ('mlp', mlp.MLPPolicy),
]


@pytest.mark.parametrize('name,make', MODELS)
def test_every_model_can_play_and_price(name, make):
    model = make()
    assert isinstance(model, policy_module.Policy)
    assert isinstance(model, policy_module.ValuedPolicy)

    hand = a_hand()
    legal = hand.legal_plays()
    key = policy_module.serving_key(hand, ())

    values = model.action_values(key, hand, legal)
    assert len(values) == len(legal)
    assert np.isfinite(values).all()

    distribution = model.distribution(key, hand, legal)
    assert distribution.sum() == pytest.approx(1.0)
    assert (distribution >= 0).all()
    assert model.best(key, hand, legal) in legal
    assert model.sample(key, hand, legal, np.random.default_rng(0)) in legal


@pytest.mark.parametrize('name,make', [m for m in MODELS if m[0] != 'tabular'])
def test_feature_models_hand_the_learner_a_row(name, make):
    """
    `env.Decision.row` is how a feature-based model learns, and how `learner.train` decides to
    turn on history tracking. A model without `featurize` silently falls back to the tabular
    update path and learns nothing.
    """
    model = make()
    assert hasattr(model, 'featurize')

    hand = a_hand()
    legal = hand.legal_plays()
    key = policy_module.serving_key(hand, ())
    row = model.featurize(key, hand, legal, legal[0])
    assert row.shape == (model.features.size,)
    assert np.isfinite(row).all()


@pytest.mark.parametrize('name,make', MODELS)
def test_training_moves_a_model_off_its_prior(name, make, tmp_path):
    keep = np.zeros((cards.NUM_RANK_COMBOS, 2))
    for combo in ((0, 1, 2, 3), (4, 5, 6, 7), (9, 10, 11, 12)):
        keep[cards.RANK_COMBO_TO_INDEX[combo]] = 1.0
    keep /= keep.sum(axis=0, keepdims=True)
    sampler = env.DealSampler(keep)

    # a hand the sampler actually deals, so the tabular policy has somewhere to put the data
    hand = pegging.PeggingHand(dealer_ranks=[0, 1, 2, 3], non_dealer_ranks=[4, 5, 6, 7],
                               track_history=True)
    legal = hand.legal_plays()
    key = policy_module.serving_key(hand, ())

    model = make()
    before = np.array(model.action_values(key, hand, legal))
    learner.train(sampler, 1_500, learner_policy=model, rng=np.random.default_rng(0))
    after = np.array(model.action_values(key, hand, legal))
    assert not np.allclose(before, after), 'training changed nothing'


def test_only_a_generalizing_model_learns_about_positions_it_never_saw():
    """
    The property the whole bake-off turns on, made explicit. Train on a narrow set of hands and
    ask about one outside it: the table has nothing to say and answers with its prior, while a
    feature-based model has moved. That is the mechanism §6.8.0 argues should fix the coverage
    problem — 44% of real pegging decisions land on a key the tabular learner never visited.
    """
    keep = np.zeros((cards.NUM_RANK_COMBOS, 2))
    for combo in ((0, 1, 2, 3), (4, 5, 6, 7)):
        keep[cards.RANK_COMBO_TO_INDEX[combo]] = 1.0
    keep /= keep.sum(axis=0, keepdims=True)
    sampler = env.DealSampler(keep)

    # a holding the sampler never deals
    unseen = pegging.PeggingHand(dealer_ranks=[9, 10, 11, 12], non_dealer_ranks=[8, 8, 7, 7],
                                 track_history=True)
    legal = unseen.legal_plays()
    key = policy_module.serving_key(unseen, ())

    moved = {}
    for name, make in MODELS:
        model = make()
        before = np.array(model.action_values(key, unseen, legal))
        learner.train(sampler, 1_500, learner_policy=model, rng=np.random.default_rng(0))
        after = np.array(model.action_values(key, unseen, legal))
        moved[name] = not np.allclose(before, after)

    assert moved['tabular'] is False, 'the table learned about a hand it was never dealt'
    assert moved['linear'] and moved['mlp'], 'a generalizing model should have moved'


def test_the_mlp_has_more_capacity_than_the_linear_model():
    """
    The reason this model exists. §6.8.06 found the linear model flat across a twentyfold data
    increase, which makes its ablation results ambiguous — "does not help a model at its
    ceiling" is not "does not help".
    """
    small = mlp.MLPPolicy(hidden=8)
    large = mlp.MLPPolicy(hidden=64)
    straight = linear.LinearPolicy()
    assert len(straight) < len(small) < len(large)


def test_the_mlp_can_fit_a_nonlinear_target():
    """
    A capacity check that the linear model provably fails, so it is testing the thing it says.
    The target is an interaction between two features, which no weighting of them alone can
    represent.
    """
    rng = np.random.default_rng(0)
    features = FeatureSet(groups=('count',))
    width = features.size
    rows = rng.normal(size=(4000, width))
    targets = 3.0 * rows[:, 0] * rows[:, 1]          # pure interaction, zero linear component

    model = mlp.MLPPolicy(features=features, hidden=32, learning_rate=1e-2)
    for _ in range(400):
        index = rng.integers(0, len(rows), size=256)
        model.update_batch(rows[index], targets[index])

    predictions = model._forward(rows)[0]
    residual = float(((predictions - targets) ** 2).mean())
    baseline = float(((targets - targets.mean()) ** 2).mean())
    assert residual < 0.75 * baseline, (
        f'the mlp explained only {100 * (1 - residual / baseline):.0f}% of a target it should fit'
    )

    straight = linear.LinearPolicy(features=features)
    straight.update_batch(rows, targets)
    linear_residual = float(((rows @ straight.weights - targets) ** 2).mean())
    assert linear_residual > 0.9 * baseline, 'the linear model should be unable to fit this'


def test_support_falls_for_a_position_unlike_the_training_data():
    """
    §6.8.0: a model that generalizes returns a confident number everywhere, so it owes an
    uncertainty estimate or §12.3's evidence test stops working silently.
    """
    rng = np.random.default_rng(0)
    model = mlp.MLPPolicy(hidden=16)
    width = model.features.size

    ordinary = rng.normal(size=(2000, width))
    for _ in range(50):
        index = rng.integers(0, len(ordinary), size=128)
        model.update_batch(ordinary[index], rng.normal(size=128))

    def leverage(rows):
        hidden = model._forward(rows)[1]
        return float(np.einsum('ij,jk,ik->i', hidden, model._inverse, hidden).mean())

    familiar = leverage(ordinary[:32])
    strange = leverage(rng.normal(size=(32, width)) * 12.0)
    assert strange > familiar, 'an unfamiliar position reported no less certainty'
