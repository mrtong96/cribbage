"""
Self-play Monte-Carlo learning for the pegging phase (DESIGN.md §6.4).

Every-visit Monte Carlo over the information sets of §6.3: play a hand, then credit every
decision with the point differential from that decision to the end of the hand. The policy is
a softmax over the resulting action values, which mirrors stage 1's update so both stages
anneal the same way.

This is knowingly not an equilibrium solver — §9.4.6. In an imperfect-information game
self-play Monte Carlo converges to a fixed point that need not be an equilibrium and can
cycle, which is what §6.7's best response is for detecting and `RegretMatchingLearner` is the
intended remedy for. The update rule is therefore kept behind a small interface.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from version_3.src.core.seats import DEALER, NON_DEALER
from version_3.src.stage1_discard import solver as stage1
from version_3.src.stage2_pegging import env, policy as policy_module

DEFAULT_TEMPERATURE = 1.0


@dataclass
class TrainingStats:
    """Enough to answer milestone 4's question: are the numbers plausible?"""
    episodes: int = 0
    seconds: float = 0.0
    points: np.ndarray = field(default_factory=lambda: np.zeros(2))
    decisions: int = 0
    plays: int = 0
    keys: int = 0
    thirty_ones: int = 0
    gos: int = 0

    @property
    def mean_points(self) -> np.ndarray:
        """Pegging points per hand, per seat."""
        return self.points / max(self.episodes, 1)

    @property
    def mean_differential(self) -> float:
        return float(self.mean_points[DEALER] - self.mean_points[NON_DEALER])

    def describe(self) -> str:
        dealer, non_dealer = self.mean_points[DEALER], self.mean_points[NON_DEALER]
        rate = self.episodes / self.seconds if self.seconds else float('nan')
        return '\n'.join([
            f'{self.episodes:,} episodes in {self.seconds:.1f}s ({rate:,.0f}/s)',
            f'  pegging points per hand   dealer {dealer:.3f}   '
            f'non-dealer {non_dealer:.3f}   total {dealer + non_dealer:.3f}',
            f'  dealer differential       {self.mean_differential:+.3f}',
            f'  decisions per hand        {self.decisions / max(self.episodes, 1):.2f} '
            f'(of {self.plays / max(self.episodes, 1):.2f} plays)',
            f'  distinct information sets {self.keys:,}',
            f'  31s / gos per hand        {self.thirty_ones / max(self.episodes, 1):.3f} / '
            f'{self.gos / max(self.episodes, 1):.3f}',
        ])


def train(sampler: env.DealSampler, episodes: int, learner_policy=None,
          rng: np.random.Generator = None, temperature=DEFAULT_TEMPERATURE,
          report_every: int = 0, batch: int = 512) -> tuple[object, TrainingStats]:
    """
    Run `episodes` self-play hands, updating the policy from each.

    Args:
        sampler: deals drawn from stage 1's `keep_dist` (§6.5).
        learner_policy: warm start. The outer loop reuses one across iterations (§4).
        temperature: a float, or a callable taking the episode index — annealing upward makes
            the policy greedier as its action values firm up.
        batch: rows per update for a feature-based model. Least squares batches *exactly*, so
            this trades no accuracy for the throughput §10.5 identified; it is ignored by the
            tabular policy, which updates one visit at a time by construction.

    Works for any `Policy`. A decision carries a feature row when the acting policy produced one
    (`env.Decision.row`), and that is the only thing distinguishing the two update paths here.
    """
    rng = np.random.default_rng() if rng is None else rng
    learned = learner_policy if learner_policy is not None else policy_module.TabularPolicy()
    schedule = temperature if callable(temperature) else (lambda _: temperature)

    # a policy that builds features may read the play history; one that does not must not pay
    # for it (§6.8.1a). Asked once here rather than per episode.
    needs_history = hasattr(learned, 'featurize')

    stats = TrainingStats()
    started = time.perf_counter()
    pending_rows, pending_values = [], []

    def flush():
        if pending_rows:
            learned.update_batch(np.stack(pending_rows), np.asarray(pending_values))
            pending_rows.clear()
            pending_values.clear()

    # Played in blocks so a feature-based model sees one forward pass per block rather than one
    # per decision (§10.5). A tabular policy cannot use that — dict lookups do not vectorize —
    # and even the bookkeeping of assembling a block costs it 10%, so it keeps the plain loop.
    if not hasattr(learned, 'batch_action_values'):
        for index in range(episodes):
            learned.temperature = schedule(index)
            episode = env.play_episode(learned, sampler.sample(rng), rng,
                                       track_history=needs_history)
            for decision, value in zip(episode.decisions, episode.returns):
                learned.update(decision.key, decision.action, value)
            _tally(stats, episode)
            if report_every and (index + 1) % report_every == 0:
                stats.seconds = time.perf_counter() - started
                stats.keys = len(learned)
                print(f'  {stats.episodes:>9,}  {stats.describe().splitlines()[1].strip()}')
        stats.seconds = time.perf_counter() - started
        stats.keys = len(learned)
        return learned, stats

    played = 0
    while played < episodes:
        block = min(batch, episodes - played)
        learned.temperature = schedule(played)
        deals = [sampler.sample(rng) for _ in range(block)]
        episodes_played = env.play_episodes(learned, deals, rng,
                                            track_history=needs_history)

        for episode in episodes_played:
            for decision, value in zip(episode.decisions, episode.returns):
                if decision.row is None:
                    learned.update(decision.key, decision.action, value)
                else:
                    pending_rows.append(decision.row)
                    pending_values.append(value)
            _tally(stats, episode)
        flush()

        played += block
        if report_every and played % report_every < block:
            stats.seconds = time.perf_counter() - started
            stats.keys = len(learned)
            print(f'  {stats.episodes:>9,}  {stats.describe().splitlines()[1].strip()}')

    flush()
    stats.seconds = time.perf_counter() - started
    stats.keys = len(learned)
    return learned, stats


def evaluate(sampler: env.DealSampler, learned, episodes: int,
             rng: np.random.Generator = None, greedy: bool = False) -> TrainingStats:
    """Play without updating. Used for the sanity numbers and, later, for `peg_ev` (§6.6)."""
    rng = np.random.default_rng() if rng is None else rng
    frozen = _Greedy(learned) if greedy else learned

    stats = TrainingStats()
    started = time.perf_counter()
    for _ in range(episodes):
        _tally(stats, env.play_episode(frozen, sampler.sample(rng), rng))
    stats.seconds = time.perf_counter() - started
    stats.keys = len(learned) if hasattr(learned, '__len__') else 0
    return stats


class _Greedy:
    """Wraps a policy so `sample` takes its argmax — for evaluating without exploration."""

    def __init__(self, inner):
        self.inner = inner

    def sample(self, key, hand, legal, rng):
        return self.inner.best(key, hand, legal)

    def best(self, key, hand, legal):
        return self.inner.best(key, hand, legal)

    def __len__(self):
        return len(self.inner)


def _tally(stats: TrainingStats, episode: env.Episode) -> None:
    stats.episodes += 1
    stats.points += np.asarray(episode.points, dtype=np.float64)
    stats.decisions += len(episode.decisions)
    stats.plays += sum(len(ranks) for ranks in episode.deal.ranks)
    stats.gos += episode.gos
    stats.thirty_ones += int(episode.closed_on_thirty_one)


def head_to_head(sampler: env.DealSampler, contender, baseline, deals: int,
                 rng: np.random.Generator = None) -> dict:
    """
    Play `contender` against `baseline` on mirrored deals.

    This exists because **self-play differential is not a strength metric**: with one policy in
    both seats the differential only measures the structural dealer advantage, so comparing two
    policies by their self-play numbers is meaningless. Every deal is therefore played twice
    with the seats swapped, which cancels that advantage and the deal quality with it — §11.3's
    variance reduction, in miniature.

    A minimal stand-in for §11's ladder, enough to answer whether the learner learned anything.
    """
    rng = np.random.default_rng() if rng is None else rng
    totals = np.zeros(2, dtype=np.float64)   # [contender, baseline]

    for _ in range(deals):
        deal = sampler.sample(rng)
        # contender as non-dealer, then as dealer, on the same cards
        first = env.play_episode((contender, baseline), deal, rng)
        second = env.play_episode((baseline, contender), deal, rng)
        totals[0] += first.points[NON_DEALER] + second.points[DEALER]
        totals[1] += first.points[DEALER] + second.points[NON_DEALER]

    per_hand = totals / (2 * deals)
    return {
        'contender': float(per_hand[0]),
        'baseline': float(per_hand[1]),
        'margin': float(per_hand[0] - per_hand[1]),
        'deals': deals,
    }


if __name__ == '__main__':
    solution = stage1.load_solution()
    deals = env.DealSampler(solution['keep_dist'], solution['p_flush'])
    generator = np.random.default_rng(0)

    print('training (self-play, Monte Carlo)')
    trained, training = train(deals, episodes=200_000, rng=generator, report_every=50_000)
    print(training.describe())

    print('\nevaluating (greedy, frozen policy)')
    print(evaluate(deals, trained, episodes=50_000, rng=generator, greedy=True).describe())

    print('\nself-play totals for other policies (NOT a strength comparison)')
    for name, baseline in (
        ('heuristic "simple"', policy_module.HeuristicPolicy('simple')),
        ('heuristic "greedy"', policy_module.HeuristicPolicy('greedy')),
        ('random', policy_module.RandomPolicy()),
    ):
        stats = evaluate(deals, baseline, episodes=50_000, rng=generator)
        print(f'  {name:<20s} dealer {stats.mean_points[DEALER]:.3f}  '
              f'non-dealer {stats.mean_points[NON_DEALER]:.3f}  '
              f'diff {stats.mean_differential:+.3f}')

    print('\nhead to head on mirrored deals (this IS the comparison)')
    for name, opponent in (
        ('vs heuristic "simple"', policy_module.HeuristicPolicy('simple')),
        ('vs heuristic "greedy"', policy_module.HeuristicPolicy('greedy')),
        ('vs random', policy_module.RandomPolicy()),
    ):
        result = head_to_head(deals, _Greedy(trained), opponent, 20_000, generator)
        print(f'  learned {name:<24s} {result["contender"]:.3f} vs {result["baseline"]:.3f}'
              f'   margin {result["margin"]:+.3f} pts/hand')
