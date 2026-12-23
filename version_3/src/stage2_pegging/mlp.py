"""
A shallow MLP pegging policy (DESIGN.md §6.8.2 model 4, §6.8.4).

The point of this model in the bake-off is capacity. §6.8.06 found the linear model flat to
three decimal places across a twentyfold increase in data — a ceiling, not a sample-size limit —
and it left the ablation results ambiguous, because "this feature does not help a model that is
already at its ceiling" is not the same statement as "this feature does not help".

**Numpy, not torch, and deliberately.** Torch is the declared dependency for §6.8.2's model 5,
which learns from a raw encoding and wants autograd. This model is a two-layer network on
forty-five engineered features, and the binding constraint is not training but *inference*: the
best-response search issues around 460,000 forward passes per evaluated hand, and torch's
per-call overhead on a 45-wide input is tens of microseconds against roughly two for a numpy
matmul at this size. A torch version would be several times slower to judge than to train, which
is the wrong trade for a referee that has to run at every checkpoint.

Trained by Adam on the same regression target as `LinearPolicy` — the suffix return of each
decision — so the only difference between the two rows of the bake-off is the function class.
"""
from dataclasses import dataclass, field

import numpy as np

from version_3.src.stage2_pegging import feature_kernel
from version_3.src.stage2_pegging.features import FeatureSet, view_of


@dataclass
class MLPPolicy:
    """
    `Q(s, a) = W₂ · relu(W₁ φ(s, a) + b₁) + b₂`, fitted by Adam.

    Three things here exist because of what the linear model taught rather than by default:

    * **Input standardization.** The features are on wildly different scales — a raw count next
      to a 0/1 flag next to a ratio — and a network is far more sensitive to that than least
      squares, which is scale-invariant. Running mean and variance are accumulated from the data
      the model actually sees rather than assumed.
    * **A linear skip connection.** The linear model reaches its ceiling within 5,000 episodes,
      so the network should not have to spend its budget rediscovering it. The skip makes the
      linear fit the starting point and the hidden layer a correction on top.
    * **Last-layer leverage for `support`.** §6.8.0's requirement: a model that generalizes must
      still say how much it knows, or §12.3's evidence test silently stops working. The hidden
      activations are the features of a linear model in the last layer, so the same `φᵀA⁻¹φ`
      that gives `LinearPolicy` its uncertainty gives this one an approximation of it.
    """
    features: FeatureSet = field(default_factory=FeatureSet)
    hidden: int = 64
    temperature: float = 1.0
    learning_rate: float = 3e-3
    seed: int = 0
    kernel: bool = True
    ridge: float = 1.0
    #: clamp outputs to this range, or `None` to leave them unbounded.
    #:
    #: Not cosmetic. Measured against a converged table on information sets it had never seen,
    #: the unbounded network returned values with a mean squared error of **73,920** — running
    #: standardization and a linear skip extrapolate without limit once an input leaves the
    #: range they were fitted on. A softmax hides it, since ranking survives magnitudes being
    #: wrong by thousands, so it never showed up in a δ₂ curve. Anywhere the numbers are *read*
    #: rather than compared — as a prior, or in §12.2's review panel — they have to be bounded.
    #: Pegging differentials over a hand live inside about ±15.
    clip: tuple = (-20.0, 20.0)

    weights_in: np.ndarray = None
    bias_in: np.ndarray = None
    weights_out: np.ndarray = None
    bias_out: float = 0.0
    skip: np.ndarray = None

    observations: int = 0

    def __post_init__(self):
        size = self.features.size
        rng = np.random.default_rng(self.seed)
        if self.weights_in is None:
            # He initialization, which is what ReLU wants
            scale = np.sqrt(2.0 / size)
            self.weights_in = rng.normal(0.0, scale, size=(size, self.hidden))
            self.bias_in = np.zeros(self.hidden)
            self.weights_out = np.zeros(self.hidden)
            self.skip = np.zeros(size)

        self._moments = {name: (np.zeros_like(value), np.zeros_like(value))
                         for name, value in self._parameters().items()}
        self._step = 0
        # running standardization
        self._mean = np.zeros(size)
        self._square = np.ones(size)
        self._seen = 0
        # last-layer precision, for `support`
        self._precision = np.eye(self.hidden) * self.ridge
        self._inverse = np.eye(self.hidden) / self.ridge

    def _parameters(self) -> dict:
        return {'weights_in': self.weights_in, 'bias_in': self.bias_in,
                'weights_out': self.weights_out, 'skip': self.skip}

    def __len__(self) -> int:
        return int(self.features.size * self.hidden + self.hidden * 2 + self.features.size + 1)

    # ------------------------------------------------------------------ serving

    def _standardize(self, rows: np.ndarray) -> np.ndarray:
        if self._seen < 2:
            return rows
        variance = np.maximum(self._square - self._mean ** 2, 1e-6)
        return (rows - self._mean) / np.sqrt(variance)

    def rows_for(self, key, hand, legal) -> np.ndarray:
        view = view_of(hand, getattr(key, 'flush_bucket', 0))
        if self.kernel and tuple(self.features.groups) == feature_kernel.GROUP_ORDER \
                and not self.features.needs_prior:
            return feature_kernel.matrix(view, list(legal))
        return self.features.matrix(view, list(legal))

    def _forward(self, rows: np.ndarray) -> tuple:
        scaled = self._standardize(rows)
        hidden = np.maximum(scaled @ self.weights_in + self.bias_in, 0.0)
        values = hidden @ self.weights_out + self.bias_out + scaled @ self.skip
        if self.clip is not None:
            values = np.clip(values, self.clip[0], self.clip[1])
        return values, hidden, scaled

    def action_values(self, key, hand, legal: list) -> np.ndarray:
        return self._forward(self.rows_for(key, hand, legal))[0]

    def support(self, key, legal: list, hand=None) -> np.ndarray:
        """Effective observations, from the leverage of the hidden activations."""
        if hand is None:
            return np.zeros(len(legal))
        _, hidden, _ = self._forward(self.rows_for(key, hand, legal))
        leverage = np.einsum('ij,jk,ik->i', hidden, self._inverse, hidden)
        return 1.0 / np.maximum(leverage, 1e-12)

    def _softmax(self, values: np.ndarray) -> np.ndarray:
        weights = np.exp((values - values.max()) * self.temperature)
        return weights / weights.sum()

    def distribution(self, key, hand, legal: list) -> np.ndarray:
        return self._softmax(self.action_values(key, hand, legal))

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
        values = self._forward(rows)[0]
        return [(values[offsets[i]:offsets[i + 1]], blocks[i]) for i in range(len(blocks))]

    def featurize(self, key, hand, legal: list, action: int) -> np.ndarray:
        return self.rows_for(key, hand, legal)[list(legal).index(int(action))]

    # ------------------------------------------------------------------ learning

    def update_batch(self, rows, values) -> None:
        """One Adam step on a minibatch of (features, return) pairs."""
        rows = np.atleast_2d(np.asarray(rows, dtype=np.float64))
        targets = np.asarray(values, dtype=np.float64).reshape(-1)
        if not len(rows):
            return

        # running standardization, before the forward pass that uses it
        count = len(rows)
        weight = count / (self._seen + count)
        self._mean = (1 - weight) * self._mean + weight * rows.mean(axis=0)
        self._square = (1 - weight) * self._square + weight * (rows ** 2).mean(axis=0)
        self._seen += count

        predictions, hidden, scaled = self._forward(rows)
        residual = (predictions - targets) / count

        gradients = {
            'weights_out': hidden.T @ residual,
            'skip': scaled.T @ residual,
        }
        back = np.outer(residual, self.weights_out) * (hidden > 0)
        gradients['weights_in'] = scaled.T @ back
        gradients['bias_in'] = back.sum(axis=0)
        self.bias_out -= self.learning_rate * residual.sum()

        self._adam(gradients)

        # last-layer precision, so `support` means something
        self._precision += hidden.T @ hidden
        self._inverse = np.linalg.inv(self._precision)
        self.observations += count

    def _adam(self, gradients: dict, beta1: float = 0.9, beta2: float = 0.999,
              epsilon: float = 1e-8) -> None:
        self._step += 1
        for name, gradient in gradients.items():
            first, second = self._moments[name]
            first = beta1 * first + (1 - beta1) * gradient
            second = beta2 * second + (1 - beta2) * gradient ** 2
            self._moments[name] = (first, second)
            corrected_first = first / (1 - beta1 ** self._step)
            corrected_second = second / (1 - beta2 ** self._step)
            update = self.learning_rate * corrected_first / (np.sqrt(corrected_second) + epsilon)
            setattr(self, name, getattr(self, name) - update)

    def describe(self) -> str:
        return (f'mlp: {self.features.size} features -> {self.hidden} hidden, '
                f'{len(self):,} parameters, {self.observations:,} observations')
