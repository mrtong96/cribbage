"""
δ₁, the discard oracle gap (DESIGN.md §4.2, §8.4).

δ₁ is the number §4.3 schedules the whole outer loop on, so its properties are asserted rather
than assumed. Most of these are checked on small synthetic EV matrices, because the identities
are exact and do not need 962,988 nodes to exercise; the ones that do need a real solve are
marked and skip when the caches are absent.
"""
import numpy as np
import pytest

from version_3.src.core.seats import DEALER, NON_DEALER, SEATS
from version_3.src.stage1_discard import nodes as nodes_module
from version_3.src.stage1_discard import report
from version_3.src.stage1_discard import solver as solver_module
from version_3.src.stage1_discard.solver import DiscardGap


def softmax(ev: np.ndarray, temperature: float) -> np.ndarray:
    shifted = (ev - ev.max(axis=1, keepdims=True)) * temperature
    weights = np.exp(shifted)
    return weights / weights.sum(axis=1, keepdims=True)


def gap_of(ev: np.ndarray, policy: np.ndarray, node_weight: np.ndarray) -> float:
    """δ₁ = Σ_n w_n [max_d EV − Σ_d π_d EV_d], exactly as §4.2 defines it."""
    return float(node_weight @ (ev.max(axis=1) - np.einsum('nd,nd->n', policy, ev)))


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(0)
    ev = rng.normal(6.0, 2.0, size=(500, 15))
    weight = rng.random(500)
    return ev, weight / weight.sum()


# --------------------------------------------------------------------------------------
# the identities δ₁ rests on
# --------------------------------------------------------------------------------------

def test_gap_is_non_negative_for_any_policy(synthetic):
    """
    §8.4's invariant. `max_d EV` cannot be beaten by a convex combination of the same EVs, so
    δ₁ < 0 can only mean the policy and the EVs were priced against different opponents.
    """
    ev, weight = synthetic
    rng = np.random.default_rng(1)
    for _ in range(50):
        policy = rng.random(ev.shape)
        policy /= policy.sum(axis=1, keepdims=True)
        assert gap_of(ev, policy, weight) >= 0.0


def test_gap_is_zero_only_for_the_argmax(synthetic):
    ev, weight = synthetic
    greedy = np.zeros_like(ev)
    greedy[np.arange(len(ev)), ev.argmax(axis=1)] = 1.0
    assert gap_of(ev, greedy, weight) == pytest.approx(0.0, abs=1e-12)

    uniform = np.full_like(ev, 1.0 / ev.shape[1])
    assert gap_of(ev, uniform, weight) > 0.0


def test_mixing_falls_monotonically_with_temperature(synthetic):
    """
    δ₁_mixing is the price of randomizing at τ. A sharper softmax must cost less, and the cost
    must vanish in the limit — this is what makes §4.3's "raise τ" a valid remedy.
    """
    ev, weight = synthetic
    mixing = [gap_of(ev, softmax(ev, tau), weight) for tau in (0.25, 0.5, 1, 2, 4, 8, 16, 64)]
    assert mixing == sorted(mixing, reverse=True)
    assert mixing[-1] < 1e-3
    # τ -> 0 is the uniform policy
    assert gap_of(ev, softmax(ev, 1e-9), weight) == pytest.approx(
        gap_of(ev, np.full_like(ev, 1.0 / ev.shape[1]), weight), rel=1e-6
    )


def test_decomposition_is_exact(synthetic):
    """total = mixing + stale, with mixing measured on a softmax rebuilt from the same EVs."""
    ev, weight = synthetic
    rng = np.random.default_rng(2)
    played = rng.random(ev.shape)
    played /= played.sum(axis=1, keepdims=True)

    total = gap_of(ev, played, weight)
    mixing = gap_of(ev, softmax(ev, 3.0), weight)
    gap = DiscardGap(total=total, mixing=mixing, stale=total - mixing)

    assert gap.mixing + gap.stale == pytest.approx(gap.total)
    assert gap.mixing >= 0.0


def test_stale_is_zero_when_the_policy_is_the_fresh_softmax(synthetic):
    """
    At a fixed point the played policy *is* the softmax of the current EVs, so the whole gap is
    the mixing term and `stale` — the part §4.3 actually stops on — is zero.
    """
    ev, weight = synthetic
    policy = softmax(ev, 3.0)
    total = gap_of(ev, policy, weight)
    mixing = gap_of(ev, softmax(ev, 3.0), weight)
    assert total - mixing == pytest.approx(0.0, abs=1e-12)


def test_a_constant_per_node_offset_does_not_move_the_gap(synthetic):
    """
    §3.0 claims his heels changes no decision because it is constant across a node's 15
    discards. The same argument says it cannot move δ₁ either — it cancels between the max and
    the weighted mean. Worth pinning, since it is the justification for carrying the term.
    """
    ev, weight = synthetic
    rng = np.random.default_rng(3)
    policy = rng.random(ev.shape)
    policy /= policy.sum(axis=1, keepdims=True)

    offset = rng.normal(size=(len(ev), 1))
    assert gap_of(ev + offset, policy, weight) == pytest.approx(gap_of(ev, policy, weight))


def test_check_invariants_catches_a_negative_gap():
    report.check_invariants({DEALER: DiscardGap(0.5, 0.2, 0.3)})
    with pytest.raises(ValueError, match='negative'):
        report.check_invariants({DEALER: DiscardGap(-0.5, 0.2, -0.7)})
    with pytest.raises(ValueError, match='mixing'):
        report.check_invariants({NON_DEALER: DiscardGap(0.5, -0.2, 0.7)})


# --------------------------------------------------------------------------------------
# against a real solve
# --------------------------------------------------------------------------------------

@pytest.fixture(scope='module')
def solved():
    if not nodes_module.CACHE.exists() or not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('stage-1 node table or solved policy not built')
    return nodes_module.load_nodes(verbose=False), solver_module.load_solution()


def test_solved_gaps_are_small_and_non_negative(solved):
    """
    Convergence is judged on the **stale** part, never the total.

    `total = stale + mixing`, and `mixing` is the price of the softmax deliberately randomizing
    at the current temperature — a function of τ and the EV spread, not of how converged the
    solve is. A solve run at a lower τ has a larger total while being just as converged, so
    asserting on the total makes the test a temperature detector. §4.3 makes the same point
    about the solver's own stopping rule, and the outer loop had this exact bug.
    """
    _, solution = solved
    for seat in SEATS:
        assert solution['gap_total'][seat] >= 0.0
        # non-convergence, which is what we actually care about
        assert solution['gap_stale'][seat] >= -1e-9
        assert solution['gap_stale'][seat] < 0.02
        # the mixing part is bounded but not small, and that is expected
        assert solution['gap_total'][seat] < 1.0


def test_node_regret_reproduces_delta_one(solved):
    """The reported δ₁ must be exactly the weighted mean of the per-node regrets it retained."""
    nodes, solution = solved
    weight = nodes.weight.astype(np.float64) / nodes.weight.sum()
    for seat in SEATS:
        recomputed = float(weight @ solution['node_regret'][seat].astype(np.float64))
        assert recomputed == pytest.approx(solution['gap_total'][seat], rel=1e-4)


def test_node_regret_is_non_negative(solved):
    """
    Per-node regret is `max(ev) − Σ π·ev` in float32. Once a node's policy has collapsed onto
    its argmax the two terms are equal, so the subtraction cancels to within an ulp and a few
    nodes land marginally below zero. At EVs of ~25 points a float32 ulp is ~3e-6, so the
    tolerance is set from that rather than from whatever the current build happens to produce.

    The property that actually matters is the aggregate: δ₁ sums these in float64, and the
    negatives have to be numerically irrelevant there.
    """
    nodes, solution = solved
    regret = solution['node_regret']
    ulp = np.finfo(np.float32).eps * 25.0

    assert regret.min() >= -4 * ulp

    weight = nodes.weight.astype(np.float64) / nodes.weight.sum()
    for seat in SEATS:
        negative = regret[seat] < 0
        contribution = float(weight[negative] @ regret[seat][negative].astype(np.float64))
        # the cancellation noise must be a rounding error on δ₁, not a term in it
        assert abs(contribution) < 1e-4 * solution['gap_total'][seat]


def test_concentration_report(solved):
    nodes, solution = solved
    weight = nodes.weight.astype(np.float64) / nodes.weight.sum()
    for seat in SEATS:
        summary = report.concentration(nodes, solution['node_regret'], weight, seat)
        assert summary.total == pytest.approx(solution['gap_total'][seat], rel=1e-4)
        assert 0.0 <= summary.share_from_worst_1pct <= summary.share_from_worst_10pct <= 1.0
        assert summary.max_node_regret >= summary.total
        assert len(summary.worst_nodes) == 5
        assert summary.describe()
