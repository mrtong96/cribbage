"""
A linear pegging policy, `Q(s, a) = w · φ(s, a)` (DESIGN.md §6.8.2 model 3, §6.8.4).

The first model in the bake-off, and §6.8.2's stated prior is that it wins on a budget: the state
space is small and the payoff highly structured, so a model with the right features should reach
a given δ₂ with far fewer episodes than one learning its own representation.

It also gives something the tabular baseline cannot — **weights that can be read**. §6.8.3 asks
for exactly that check: leaving 21 should be penalized, playing a five should be penalized,
holding low cards should gain value as the count climbs. A wrong sign is a bug upstream in the
rules or the reward, not a modelling subtlety, and this is the only model class where that is
visible at all.

Implements `Policy` and `ValuedPolicy`, so it drops into `learner.train`, `best_response` and the
trainer's advisor without any of them knowing what it is.

**Uncertainty.** §6.8.0 warns that a generalizing model returns a confident number everywhere,
including where it has seen nothing — which would silently disable §12.3's evidence test rather
than satisfy it. `support` here reports the *effective* observations behind a prediction: the
feature-space overlap between this state-action and what training actually visited, so a position
unlike anything seen reports little support and review keeps its scepticism.
"""
from dataclasses import dataclass, field

import numpy as np

from version_3.src.core import cards
from version_3.src.stage2_pegging import feature_kernel
from version_3.src.stage2_pegging.features import FeatureSet, view_of

NUM_RANKS = cards.NUM_RANKS


@dataclass
class LinearPolicy:
    """
    Least-squares Q over `FeatureSet`, fitted online by recursive least squares.

    RLS rather than SGD on purpose. It is exactly the normal equations maintained incrementally,
    so there is no learning rate to tune — and tuning one per model class is how a bake-off stops
    measuring model classes and starts measuring how long someone spent on each. It also carries
    `A = Σ φφᵀ`, which is what makes a *free* uncertainty estimate available: the same matrix that
    solves the regression measures how much of feature space has been seen.

    `ridge` keeps `A` invertible before any data arrives and shrinks unsupported directions
    afterwards — the linear analogue of the tabular policy's prior.
    """
    features: FeatureSet = field(default_factory=FeatureSet)
    temperature: float = 1.0
    ridge: float = 1.0
    #: exponential forgetting. 1.0 keeps every observation; below 1.0 tracks a drifting target,
    #: which is what the outer loop's shifting opponent actually is.
    forgetting: float = 1.0
    #: use the JIT feature kernel where the feature set allows it
    kernel: bool = True

    weights: np.ndarray = None
    precision: np.ndarray = None     # A = ridge*I + sum phi phi^T
    moment: np.ndarray = None        # b = sum phi y
    _inverse: np.ndarray = None      # A^-1, kept by Sherman-Morrison for the online path
    observations: int = 0

    def __post_init__(self):
        size = self.features.size
        if self.precision is None:
            self.precision = np.eye(size, dtype=np.float64) * self.ridge
        if self.moment is None:
            self.moment = np.zeros(size, dtype=np.float64)
        if self._inverse is None:
            self._inverse = np.linalg.inv(self.precision)
        if self.weights is None:
            self.weights = self._inverse @ self.moment

    def __len__(self) -> int:
        """Parameters, so `len` means the same thing as it does for the tabular policy."""
        return int(self.features.size)

    # ------------------------------------------------------------------ serving

    def rows_for(self, key, hand, legal) -> np.ndarray:
        """
        The feature matrix for the legal actions.

        The flush bucket comes off the `InfoKey`, which is where both callers already put it:
        training fills it from `p_flush` and serving from the real suits, through the one
        `serving_key` door. Reading suits here instead would work on only one of those paths.

        Uses the JIT kernel when it can. Profiling put 62% of a best-response search inside
        feature construction, and the kernel does the same arithmetic 9x faster by computing
        every legal action in one pass instead of sixteen Python calls; the tests assert the two
        agree column by column. The kernel covers the self-contained groups only, so a feature
        set using the discard prior falls back to the reference path.
        """
        view = view_of(hand, getattr(key, 'flush_bucket', 0))
        if self.kernel and tuple(self.features.groups) == feature_kernel.GROUP_ORDER \
                and not self.features.needs_prior:
            return feature_kernel.matrix(view, list(legal))
        return self.features.matrix(view, list(legal))

    def action_values(self, key, hand, legal: list) -> np.ndarray:
        """Mean return per legal rank, in points of pegging differential."""
        return self.rows_for(key, hand, legal) @ self.weights

    def support(self, key, legal: list, hand=None) -> np.ndarray:
        """
        Effective observations behind each prediction.

        `phi^T A^-1 phi` is the prediction variance in units of the residual variance, so its
        reciprocal is how many observations an equally precise plain average would have needed.
        A state-action lying in a well-travelled direction of feature space reports many; a
        genuinely novel one reports few — which is the signal §12.3 needs and the thing a raw
        network cannot supply. Ridge alone gives a finite, small number before any data.
        """
        if hand is None:
            return np.zeros(len(legal))
        rows = self.rows_for(key, hand, legal)
        leverage = np.einsum('ij,jk,ik->i', rows, self._inverse, rows)
        return 1.0 / np.maximum(leverage, 1e-12)

    def distribution(self, key, hand, legal: list) -> np.ndarray:
        values = self.action_values(key, hand, legal)
        weights = np.exp((values - values.max()) * self.temperature)
        return weights / weights.sum()

    def sample(self, key, hand, legal: list, rng) -> int:
        cumulative = np.cumsum(self.distribution(key, hand, legal))
        return int(legal[int(np.searchsorted(cumulative, rng.random()))])

    def best(self, key, hand, legal: list) -> int:
        return int(legal[int(np.argmax(self.action_values(key, hand, legal)))])

    def batch_action_values(self, items) -> list:
        """
        Every decision in one forward pass.

        The rows are stacked, evaluated once and split back, so a batch of a thousand hands costs
        one matrix multiply instead of a thousand small ones.

        The feature rows are returned alongside the values, because the learner needs the row
        for whichever action is chosen and rebuilding it would undo the batching — that mistake
        cost the whole speedup the first time this was written.
        """
        if not items:
            return []
        blocks = [self.rows_for(key, hand, legal) for key, hand, legal in items]
        offsets = np.cumsum([0] + [len(block) for block in blocks])
        rows = np.concatenate(blocks)
        values = rows @ self.weights
        return [(values[offsets[i]:offsets[i + 1]], blocks[i]) for i in range(len(blocks))]

    def featurize(self, key, hand, legal: list, action: int) -> np.ndarray:
        """The row for the action actually taken, captured before the hand advances."""
        return self.rows_for(key, hand, legal)[list(legal).index(int(action))]

    # ------------------------------------------------------------------ learning

    def _resolve(self) -> None:
        self.weights = np.linalg.solve(self.precision, self.moment)

    def update_features(self, row: np.ndarray, value: float) -> None:
        """
        One observation, by recursive least squares.

        `A^-1` is carried by Sherman-Morrison so a single sample costs O(d^2) rather than the
        O(d^3) of a refit, and the result is identical to solving the normal equations over
        everything seen so far.
        """
        row = np.asarray(row, dtype=np.float64)
        self.precision = self.precision + np.outer(row, row)
        self.moment = self.moment + row * float(value)

        scratch = self._inverse @ row
        self._inverse = self._inverse - np.outer(scratch, scratch) / (1.0 + float(row @ scratch))
        self.weights = self._inverse @ self.moment
        self.observations += 1

    def update_batch(self, rows, values) -> None:
        """
        A minibatch, accumulated and solved once.

        §10.5 measured batching as the main lever on stage-2 throughput, and the normal
        equations batch exactly — `A += R^T R` and `b += R^T y` is the same arithmetic as
        feeding the rows one at a time, without a per-row inverse update.
        """
        rows = np.atleast_2d(np.asarray(rows, dtype=np.float64))
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if not len(rows):
            return
        self.precision = self.precision + rows.T @ rows
        self.moment = self.moment + rows.T @ values
        self._inverse = np.linalg.inv(self.precision)
        self._resolve()
        self.observations += len(rows)

    # ------------------------------------------------------------------ reading it

    def coefficients(self) -> dict:
        """The learned weight per feature name — §6.8.3's sanity check on the whole pipeline."""
        return dict(zip(self.features.names, self.weights))

    def describe(self, top: int = 12) -> str:
        pairs = sorted(self.coefficients().items(), key=lambda kv: -abs(kv[1]))
        lines = [f'linear policy: {len(self)} features, {self.observations:,} observations',
                 '  strongest weights:']
        lines += [f'    {name:<26s} {weight:+8.3f}' for name, weight in pairs[:top]]
        return '\n'.join(lines)


CACHE_NAME = 'linear_policy.npz'


def save_policy(policy: LinearPolicy, path) -> None:
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        weights=policy.weights, precision=policy.precision, moment=policy.moment,
        groups=np.array(policy.features.groups), temperature=np.array(policy.temperature),
        ridge=np.array(policy.ridge), observations=np.array(policy.observations),
    )


def load_policy(path) -> LinearPolicy:
    with np.load(path, allow_pickle=False) as data:
        features = FeatureSet(groups=tuple(str(name) for name in data['groups']))
        policy = LinearPolicy(features=features, temperature=float(data['temperature']),
                              ridge=float(data['ridge']))
        policy.weights = data['weights']
        policy.precision = data['precision']
        policy.moment = data['moment']
        policy._inverse = np.linalg.inv(policy.precision)
        policy.observations = int(data['observations'])
    return policy
