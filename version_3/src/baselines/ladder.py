"""
Building and running §11's ladder.

Two ladders, because they answer different questions:

**The 2x2 (§11.1)** varies the discard policy and the pegging policy independently, which is
what isolates goal 1 from goal 2.

**The pegging ladder** holds the discard policy fixed at v3 and walks the pegging strategy from
random through the heuristic family to the learned policy. That is the ladder §6.8 cares about:
how close a hand-written approximation gets to the RL policy is the open question the whole
model bake-off exists to settle, and the heuristics are the hand-designed extreme of it.
"""
import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from version_3.src.core import tables
from version_3.src.stage1_discard import nodes as nodes_module
from version_3.src.stage1_discard import serving
from version_3.src.stage1_discard import solver as stage1_solver
from version_3.src.stage2_pegging import fast as fast_module
from version_3.src.stage2_pegging import policy as policy_module
from version_3.src.baselines import bots
from version_3.src.game import match
from version_3.src.game import log as log_module

#: the variant holding bot (a)'s discard policy — v2's objective, solved with `peg_ev = 0`
NOPEG_MODEL = 'nopeg'

#: serving sharpness for the converged table (§6.9). `temperature` here is an *inverse*
#: temperature, so larger is sharper. The stored 1.0 was never tuned; sweeping it moved δ₂ from
#: 0.648 to 0.252, and the curve is a genuine U with its minimum here rather than at greedy.
TUNED_TEMPERATURE = 7.0

#: model directories holding a *complete* outer-loop result — their own stage 1 solve as well
#: as their own pegging table, rather than the default discard policy with a pegging policy
#: swapped underneath it. Both are §11.1.5's recipe (10 outer iterations, 2^30 episodes each);
#: they differ only in the temperature the pegging table was **trained** at.
TUNED_MODEL = 'tuned'            # trained at the scalar tau = 7
GRID_MODEL = 'gridtuned'         # trained at the swept per-(seat, card) grid

#: the swept serving sharpness, saved beside the table it belongs to
SERVE_GRID_NAME = 'serve_grid.npy'


def outer_loop_bot(name: str, label: str, nodes, index) -> bots.Bot:
    """
    Build a bot from a complete model directory, or `None` if it has not been trained.

    Unlike the pegging ladder's rungs, this varies *both* stages at once: the discard solve in
    `name` was priced against the pegging table in `name`, so pairing either half with the
    default model's other half would measure a combination that was never trained. That makes
    these rungs a package deal, and any margin they show is the pair.

    Serving sharpness comes from `serve_grid.npy` when the directory has one. It changes
    nothing for this bot — `PolicyPeg` takes the argmax, which no temperature can move — and is
    read anyway so that a `SamplingPeg` built from the same directory agrees with δ₂'s view of
    the policy rather than with a default.
    """
    directory = tables.model_dir(name)
    solution_path = directory / stage1_solver.SOLUTION_NAME
    table_path = directory / fast_module.TABLE_NAME
    if not (solution_path.exists() and table_path.exists()):
        return None
    solution = stage1_solver.load_solution(solution_path)
    grid_path = directory / SERVE_GRID_NAME
    temperature = np.load(grid_path) if grid_path.exists() else TUNED_TEMPERATURE
    peg = fast_module.FlatPolicy(fast_module.load_table(table_path), temperature=temperature)
    discard = bots.SolvedDiscard(nodes, solution['discard_weights'], index)
    return bots.Bot(label, discard, bots.PolicyPeg(peg))


@dataclass
class Roster:
    """Every bot the ladder needs, built from the stored artefacts."""
    a: bots.Bot
    b: bots.Bot
    c: bots.Bot
    d: bots.Bot
    full: bots.Bot
    #: v3 discards, pegging varied — the §6.8 question
    peg_random: bots.Bot
    peg_greedy: bots.Bot
    peg_simple: bots.Bot
    peg_learned: bots.Bot
    #: v3 discards + the 2^30-episode table (§6.8.5). `None` when it has not been trained.
    peg_converged: bots.Bot = None
    full_converged: bots.Bot = None
    #: the same table served at the tuned sharpness (§6.9). Identical in play to
    #: `peg_converged`, because both take the argmax — kept as a standing demonstration of it.
    peg_tuned: bots.Bot = None
    #: the first rung that plays a **mixed** strategy: samples the distribution rather than
    #: taking its argmax, so temperature (and any solved strategy) actually reaches the table
    peg_sampled: bots.Bot = None
    #: §11.1.5's outer-loop model — both stages, trained together at the scalar tau = 7
    tuned: bots.Bot = None
    #: the same recipe with the swept grid used as the **training** temperature (§11.1.6)
    grid_tuned: bots.Bot = None


def build_roster(model: str = tables.DEFAULT_MODEL, seed: int = 1) -> Roster:
    nodes = nodes_module.load_nodes(verbose=False)
    full = stage1_solver.load_solution(
        tables.model_dir(model) / stage1_solver.SOLUTION_NAME)
    nopeg = stage1_solver.load_solution(
        tables.model_dir(NOPEG_MODEL) / stage1_solver.SOLUTION_NAME)
    learned = policy_module.load_policy(
        tables.model_dir(model) / policy_module.CACHE_NAME)

    index = serving.NodeIndex(nodes)
    v3 = bots.SolvedDiscard(nodes, full['discard_weights'], index)
    v2 = bots.SolvedDiscard(nodes, nopeg['discard_weights'], index)
    rng = np.random.default_rng(seed)

    learned_peg = bots.PolicyPeg(learned)

    # The converged table is stored as flat arrays and served through `FlatPolicy` rather than
    # expanded into a dict: 5.8M information sets is about 3 GB as `dict[InfoKey -> ndarray]`
    # and 230 MB as arrays, and `PolicyPeg` only ever calls `best`.
    converged_peg = tuned_peg = sampled_peg = None
    table_path = tables.model_dir(model) / fast_module.TABLE_NAME
    if table_path.exists():
        flat = fast_module.load_table(table_path)
        converged_peg = bots.PolicyPeg(fast_module.FlatPolicy(flat))
        # the same table, the same weights, a different serving sharpness — so any margin
        # between these two rungs is the parameterization and nothing else
        tuned_peg = bots.PolicyPeg(fast_module.FlatPolicy(
            flat, temperature=TUNED_TEMPERATURE))
        # the mixed rung. It shares the roster's generator, so a roster built with the same seed
        # plays the same games — a stochastic bot still has to be reproducible to be debuggable.
        sampled_peg = bots.SamplingPeg(
            fast_module.FlatPolicy(flat, temperature=TUNED_TEMPERATURE), rng)

    return Roster(
        tuned=outer_loop_bot(TUNED_MODEL, 'tuned  10x2^30, trained tau=7', nodes, index),
        grid_tuned=outer_loop_bot(
            GRID_MODEL, 'grid-tuned  10x2^30, trained on the swept grid', nodes, index),
        a=bots.Bot('a  v2 discard + simple peg', v2, bots.heuristic_peg('simple')),
        b=bots.Bot('b  v3 discard + simple peg', v3, bots.heuristic_peg('simple')),
        c=bots.Bot('c  random', bots.RandomDiscard(rng), bots.RandomPeg(rng)),
        d=bots.Bot('d  v2 discard + learned peg', v2, learned_peg),
        full=bots.Bot('full  v3 discard + learned peg', v3, learned_peg),
        peg_random=bots.Bot('v3 + random peg', v3, bots.RandomPeg(rng)),
        peg_greedy=bots.Bot('v3 + greedy peg', v3, bots.heuristic_peg('greedy')),
        peg_simple=bots.Bot('v3 + simple peg', v3, bots.heuristic_peg('simple')),
        peg_learned=bots.Bot('v3 + learned peg', v3, learned_peg),
        peg_converged=(None if converged_peg is None
                       else bots.Bot('v3 + converged peg (2^30)', v3, converged_peg)),
        full_converged=(None if converged_peg is None
                        else bots.Bot('full  v3 discard + converged peg', v3, converged_peg)),
        peg_tuned=(None if tuned_peg is None
                   else bots.Bot(f'v3 + tuned peg (tau={TUNED_TEMPERATURE:g})', v3, tuned_peg)),
        peg_sampled=(None if sampled_peg is None else bots.Bot(
            f'v3 + sampled peg (tau={TUNED_TEMPERATURE:g})', v3, sampled_peg)),
    )


def _line(label: str, result) -> str:
    return (f'  {label:<48s} {result.margin:+.4f} +/- {result.stderr:.4f}'
            f'   (dealer seat {result.role_margin(1):+.3f}, '
            f'non-dealer {result.role_margin(0):+.3f})')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', type=int, default=2000,
                        help='121-point games per pairing (§11.3 wants ~100k to resolve ±0.3%%)')
    parser.add_argument('--log-dir', type=Path, default=None,
                        help='write §11.5 hand logs here, one part file per pairing')
    args = parser.parse_args()

    DEALS = 5000
    roster = build_roster()
    print(f'{DEALS:,} mirrored deals per pairing ({2 * DEALS:,} hands)\n')

    print('=== the 2x2: what each goal bought (§11.1) ===')
    for label, contender, baseline in (
        ('goal 1   pricing pegging into the discard   (b) vs (a)', roster.b, roster.a),
        ('goal 1   again, learned pegging held fixed  full vs (d)', roster.full, roster.d),
        ('goal 2   the learned pegging policy        full vs (b)', roster.full, roster.b),
        ('goal 2   again, v2 discard held fixed       (d) vs (a)', roster.d, roster.a),
        ('the floor                                  full vs (c)', roster.full, roster.c),
    ):
        print(_line(label, match.run_ladder(contender, baseline, DEALS,
                                            np.random.default_rng(7))))

    print('\n=== pegging strategies, v3 discards throughout (§6.8) ===')
    rungs = [roster.peg_random, roster.peg_greedy, roster.peg_simple, roster.peg_learned]
    for lower, upper in zip(rungs, rungs[1:]):
        print(_line(f'{upper.name} vs {lower.name}',
                    match.run_ladder(upper, lower, DEALS, np.random.default_rng(7))))
    if roster.peg_tuned is not None:
        print()
        print(_line('tuned (tau=7) vs converged (tau=1), same table',
                    match.run_ladder(roster.peg_tuned, roster.peg_converged, DEALS,
                                     np.random.default_rng(7))))
        print(_line('tuned (tau=7) vs learned (milestone 9)',
                    match.run_ladder(roster.peg_tuned, roster.peg_learned, DEALS,
                                     np.random.default_rng(7))))
        print(_line('tuned (tau=7) vs simple',
                    match.run_ladder(roster.peg_tuned, roster.peg_simple, DEALS,
                                     np.random.default_rng(7))))

    if roster.peg_sampled is not None:
        # A mixed strategy is expected to *lose* here, and that is not a bug: δ₂ buys a
        # worst-case guarantee and these opponents were never going to collect on the
        # predictability an argmax pays with. See §6.9.
        print()
        print(_line('sampled (mixed) vs converged argmax, same table',
                    match.run_ladder(roster.peg_sampled, roster.peg_converged, DEALS,
                                     np.random.default_rng(7))))
        print(_line('sampled (mixed) vs simple',
                    match.run_ladder(roster.peg_sampled, roster.peg_simple, DEALS,
                                     np.random.default_rng(7))))

    if roster.tuned is not None and roster.grid_tuned is not None:
        # The one pairing that isolates the training temperature: same episode budget, same
        # number of outer iterations, same serving rule, and both stages retrained together.
        print('\n=== the outer-loop models: what the training temperature bought (§11.1.6) ===')
        print(_line('grid-trained vs tau=7-trained, both 10x2^30',
                    match.run_ladder(roster.grid_tuned, roster.tuned, DEALS,
                                     np.random.default_rng(7))))
        for label, contender in (('tau=7-trained', roster.tuned),
                                 ('grid-trained', roster.grid_tuned)):
            for name, baseline in (('converged peg (2^30, tau=1)', roster.peg_converged),
                                   ('simple', roster.peg_simple)):
                if baseline is None:
                    continue
                print(_line(f'{label} vs {name}',
                            match.run_ladder(contender, baseline, DEALS,
                                             np.random.default_rng(7))))

    if roster.peg_converged is not None:
        print()
        print(_line('converged (2^30) vs learned (milestone 9)',
                    match.run_ladder(roster.peg_converged, roster.peg_learned, DEALS,
                                     np.random.default_rng(7))))
        print(_line('converged (2^30) vs simple',
                    match.run_ladder(roster.peg_converged, roster.peg_simple, DEALS,
                                     np.random.default_rng(7))))
        print(_line('converged (2^30) vs random',
                    match.run_ladder(roster.peg_converged, roster.peg_random, DEALS,
                                     np.random.default_rng(7))))

    print()
    print(_line('learned vs greedy  (the whole hand-written span)',
                match.run_ladder(roster.peg_learned, roster.peg_greedy, DEALS,
                                 np.random.default_rng(7))))
    print(_line('learned vs random  (everything pegging is worth)',
                match.run_ladder(roster.peg_learned, roster.peg_random, DEALS,
                                 np.random.default_rng(7))))

    print('\n=== 121-point games, first deal alternating ===')
    for baseline in (roster.a, roster.peg_simple, roster.c):
        game_log = None
        if args.log_dir is not None:
            # one part file per pairing, which is also §11.5's sharding advice: parts compress
            # and load independently, so a 100k-game run never rewrites one huge array.
            game_log = log_module.GameLog(log_module.LogHeader(
                players=(roster.full.name, baseline.name)))
        result = match.run_game_ladder(roster.full, baseline, args.games,
                                       np.random.default_rng(3), game_log=game_log)
        print(' ', result.describe())
        if game_log is not None:
            slug = re.sub(r'[^a-z0-9]+', '_', baseline.name.lower()).strip('_')
            path = args.log_dir / f'full_vs_{slug}.npy'
            game_log.save(path)
            print(f'    {len(game_log):,} hands -> {path} '
                  f'({len(game_log) * log_module.BYTES_PER_HAND / 1e6:.1f} MB)')
