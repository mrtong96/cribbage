"""
The model bake-off: δ₂ against episodes, on shared deals (DESIGN.md §6.8.3, §6.8.4).

§6.8.3 fixes the protocol; this implements it.

1. **Judge on δ₂, never on training reward.** Training reward is not comparable across model
   classes. The best-response gap is, because the oracle is defined over the information set and
   knows nothing about how a policy is represented.
2. **Compare curves, not points.** The classes are expected to cross — engineered features
   winning early, a richer model late — so "which is better" has no answer that is not a budget.
3. **Same deals for everyone.** One seed for the evaluation hands, so a difference between two
   rows is a difference between two models and not between two samples.

Two things this deliberately does *not* do. It does not prune the belief or sample it: both make
δ₂ cheaper by biasing it upward **by an amount that depends on the policy being judged**, which
is fine for bounding one model and useless for ranking several. And it trains each model
incrementally through the checkpoints rather than restarting, so the x-axis is a budget rather
than a set of unrelated runs.

    python -m version_3.src.stage2_pegging.bakeoff --models tabular,linear --hands 6
    python -m version_3.src.stage2_pegging.bakeoff --ablate --episodes 40000
"""
import argparse
import time
from dataclasses import dataclass

import numpy as np

from version_3.src.core import tables
from version_3.src.core.seats import SEATS
from version_3.src.stage1_discard import solver as solver_module
from version_3.src.stage2_pegging import best_response, env, learner, linear, mlp
from version_3.src.stage2_pegging import policy as policy_module
from version_3.src.stage2_pegging.features import (CARD_GROUPS, DiscardPrior, FeatureSet,
                                                   KERNEL_GROUPS, PRIOR_GROUPS)

#: one seed for every evaluation, so rows differ by model and nothing else
EVAL_SEED = 11


@dataclass
class Point:
    """One model at one budget."""
    model: str
    episodes: int
    delta_two: float
    stderr: float
    train_seconds: float
    eval_seconds: float
    size: int

    def describe(self) -> str:
        return (f'  {self.model:<26s}{self.episodes:>9,} eps   '
                f'δ₂ {self.delta_two:+.3f} ± {self.stderr:.3f}   '
                f'train {self.train_seconds:6.1f}s  eval {self.eval_seconds:6.1f}s  '
                f'size {self.size:>7,}')


def delta_two(policy, solution, hands: int, workers: int = 1) -> tuple:
    """
    Mean δ₂ over both seats, on the shared evaluation deals.

    Averaging the seats is right here: a policy is one object playing both, and exploitability
    is owed equally by each. §11.2's warning about blending seats is about the *first deal*
    advantage, which δ₂ does not contain.
    """
    started = time.perf_counter()
    deltas, variances = [], []
    for seat in SEATS:
        result = best_response.best_response(
            policy, solution['keep_dist'], seat, hands=hands,
            p_flush=solution['p_flush'], seed=EVAL_SEED,
            keep_discard_dist=solution['keep_discard_dist'], workers=workers,
        )
        deltas.append(result.delta)
        variances.append(result.stderr ** 2)
    return (float(np.mean(deltas)), float(np.sqrt(sum(variances)) / len(variances)),
            time.perf_counter() - started)


def build(name: str, solution):
    """A fresh, untrained policy by name."""
    if name == 'tabular':
        return policy_module.TabularPolicy()
    if name == 'linear':
        return linear.LinearPolicy()
    if name == 'mlp':
        return mlp.MLPPolicy()
    if name == 'mlp+prior':
        return mlp.MLPPolicy(features=FeatureSet(
            prior_groups=tuple(PRIOR_GROUPS), prior=DiscardPrior(solution['keep_dist'])))
    if name == 'linear+prior':
        return linear.LinearPolicy(features=FeatureSet(
            prior_groups=tuple(PRIOR_GROUPS), prior=DiscardPrior(solution['keep_dist'])))
    if name.startswith('linear:'):
        return linear.LinearPolicy(
            features=FeatureSet(groups=tuple(name.split(':', 1)[1].split('+'))))
    raise ValueError(f'unknown model {name!r}')


def curve(name: str, solution, checkpoints, hands: int, seed: int = 0,
          verbose: bool = True, workers: int = 1) -> list:
    """Train one model through the checkpoints, measuring δ₂ at each."""
    sampler = env.DealSampler(solution['keep_dist'], solution['p_flush'],
                              keep_discard_dist=solution['keep_discard_dist'])
    policy = build(name, solution)
    rng = np.random.default_rng(seed)

    points, trained, spent = [], 0, 0.0
    for target in checkpoints:
        started = time.perf_counter()
        learner.train(sampler, target - trained, learner_policy=policy, rng=rng)
        spent += time.perf_counter() - started
        trained = target

        delta, stderr, eval_seconds = delta_two(policy, solution, hands, workers)
        point = Point(name, target, delta, stderr, spent, eval_seconds, len(policy))
        points.append(point)
        if verbose:
            print(point.describe(), flush=True)
    return points


def ablate(solution, episodes: int, hands: int, verbose: bool = True,
           workers: int = 1, model: str = 'linear') -> list:
    """
    §6.8.3's ablation: add one group at a time and keep what moves δ₂.

    Run as *leave-one-out* against the full set rather than one-group-at-a-time, because
    features overlap — `leaves_danger` and `naive_punish` encode much the same thing, so each
    looks useless alone and the pair looks essential. Leave-one-out asks the question that
    actually decides whether to delete a group: is anything lost without it?
    """
    baseline = tuple(KERNEL_GROUPS)
    runs = [('base', baseline, ())]
    runs += [(f'base without {name}', tuple(g for g in baseline if g != name), ())
             for name in baseline]
    # the per-rank blocks are additions to the base rather than members of it, so they are
    # asked the other question: does adding this help?
    runs += [(f'base + {name}', baseline + (name,), ()) for name in CARD_GROUPS]
    runs.append(('base + all cards', baseline + tuple(CARD_GROUPS), ()))
    runs.append(('base + prior', baseline, tuple(PRIOR_GROUPS)))

    sampler = env.DealSampler(solution['keep_dist'], solution['p_flush'],
                              keep_discard_dist=solution['keep_discard_dist'])
    points = []
    for label, groups, prior_groups in runs:
        features = FeatureSet(
            groups=groups, prior_groups=prior_groups,
            prior=DiscardPrior(solution['keep_dist']) if prior_groups else None)
        maker = mlp.MLPPolicy if model == 'mlp' else linear.LinearPolicy
        policy = maker(features=features)
        started = time.perf_counter()
        learner.train(sampler, episodes, learner_policy=policy,
                      rng=np.random.default_rng(0))
        spent = time.perf_counter() - started

        delta, stderr, eval_seconds = delta_two(policy, solution, hands, workers)
        point = Point(f'{model}: {label}', episodes, delta, stderr, spent,
                      eval_seconds, len(policy))
        points.append(point)
        if verbose:
            print(point.describe(), flush=True)
    return points


def report(points: list) -> str:
    """A markdown table, so a result can go straight into §6.8."""
    lines = ['| model | episodes | δ₂ | ± | train (s) | size |',
             '| --- | --- | --- | --- | --- | --- |']
    for point in points:
        lines.append(f'| {point.model} | {point.episodes:,} | {point.delta_two:+.3f} | '
                     f'{point.stderr:.3f} | {point.train_seconds:.0f} | {point.size:,} |')
    return '\n'.join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', default='tabular,linear')
    parser.add_argument('--checkpoints', default='5000,20000,80000')
    parser.add_argument('--hands', type=int, default=6,
                        help='evaluation hands per seat; δ₂ costs seconds per hand')
    parser.add_argument('--ablate', action='store_true')
    parser.add_argument('--ablate-model', default='linear', choices=('linear', 'mlp'))
    parser.add_argument('--episodes', type=int, default=40_000, help='ablation budget')
    parser.add_argument('--model-dir', default=None)
    parser.add_argument('--workers', type=int, default=1,
                        help='evaluate hands in parallel; they are independent searches')
    args = parser.parse_args(argv)

    directory = tables.model_dir(args.model_dir or tables.DEFAULT_MODEL)
    solution = solver_module.load_solution(directory / solver_module.SOLUTION_NAME)

    print(f'{args.hands} evaluation hands per seat on seed {EVAL_SEED}, shared by every row\n')
    points = []
    if args.ablate:
        points = ablate(solution, args.episodes, args.hands, workers=args.workers,
                        model=args.ablate_model)
    else:
        for name in args.models.split(','):
            print(f'{name}:')
            points += curve(name.strip(), solution,
                            [int(v) for v in args.checkpoints.split(',')], args.hands,
                            workers=args.workers)
            print()
    print(report(points))


if __name__ == '__main__':
    main()
