"""
The rungs (DESIGN.md §11.1).

§18.1 makes the point that matters here: calibrating the ladder needs **bots, not good bots**. M3
is about whether the instrument can resolve a difference, so what it needs is a set of policies
that are cheap, obviously ordered, and mixed — the solved models arrive later and plug into the
same protocol.

Every one of these is a `Policy` (§7.2): per-action values plus a serving rule. Nothing here
chooses a card by taking an argmax; a deterministic bot is one served at temperature zero, which
is the same family rather than an exception to it (§11.1).
"""
from __future__ import annotations

import numpy as np

from pathlib import Path

from version_4.src.discard.serving import SolvedDiscards
from version_4.src.pegging.serving import TrainedPegging, load
from version_4.src.pegging.train import Table
from version_4.src.policy.policy import Policy, Unit
from version_4.src.policy.serving import Greedy, Softmax, Uniform
from version_4.src.rules.cards import DECK, MAX_PIPS, Card
from version_4.src.rules.pegging import FIFTEEN, MAX_COUNT, PlayState, play
from version_4.src.rules.scoring import score_show
from version_4.src.rules.seats import Seat


def _flat(_seat, _context, options, _memory) -> np.ndarray:
    """No opinion at all — every option scores the same."""
    return np.zeros(len(options))


def _rate_lays(seat: Seat, state: PlayState, legal: list[Card], _memory) -> np.ndarray:
    """
    Points this card scores right now, minus a penalty for the count it leaves behind.

    Deliberately shallow — one ply, no search, no inference. It exists to be *better than random
    and worse than a solver*, which is all a calibration rung has to be. The count penalty
    encodes the one piece of cribbage every beginner learns: leaving the opponent a total of
    twenty-one is an invitation, and leaving five is worse.

    Both penalised counts are the ones a **ten-card** completes, which is why they are worth
    encoding at all: sixteen of the fifty-two cards are ten-cards, so those are the two totals most
    likely to be punished immediately.
    """
    values = np.zeros(len(legal))
    for index, card in enumerate(legal):
        following, awards = play(state, card)
        values[index] = sum(a.points for a in awards if a.seat is seat)
        left = following.total
        if left == MAX_COUNT - MAX_PIPS:         # 21: a ten-card makes 31
            values[index] -= 1.0
        if left == FIFTEEN - MAX_PIPS:           # 5: a ten-card makes fifteen
            values[index] -= 1.5
    return values


def _rate_throws(seat: Seat, six: tuple[Card, ...], options, _memory) -> np.ndarray:
    """
    Keep whatever shows best against an average cut, ignoring the crib entirely.

    Wrong in a way worth having on the ladder: it throws its best cards into its own crib as
    happily as into the opponent's, so it is beatable by anything that notices the crib exists —
    and §8.2.3 measures that lever at around ten points of the opponent's ceiling.
    """
    values = np.zeros(len(options))
    for index, thrown in enumerate(options):
        kept = tuple(c for c in six if c not in thrown)
        unseen = [c for c in DECK if c not in six]
        total = sum(score_show(kept, cut).total for cut in unseen[::7])
        values[index] = total / len(unseen[::7])
    return values


def random_policy() -> Policy:
    """Uniform over legal moves. The floor, and the control every margin is read against."""
    return Policy('random', Unit.HEURISTIC, _flat, _flat, Uniform(), Uniform())


def simple_policy(temperature: float = 0.0) -> Policy:
    """
    One-ply pegging and a crib-blind discard, served at the given temperature.

    `temperature = 0` is greedy; raising it flattens toward random (§11.1's serving convention),
    which is what lets a single value function produce a whole ordered family of rungs.
    """
    serving = Greedy() if not temperature else Softmax(temperature)
    return Policy('simple' if not temperature else f'simple@T={temperature:g}',
                  Unit.HEURISTIC, _rate_throws, _rate_lays, serving, serving)


def solved_policy(pegging: str = 'simple') -> Policy:
    """
    The stage-1 solver's discard (§6.3), with a heuristic or random play.

    The first rung on this ladder with a *solved* component rather than a hand-written one, and the
    pairing is deliberate: holding the discard fixed while swapping the play isolates what stage 1
    is worth on its own. That is the question §6.1's staging turns on — the discard is solved first
    and the play is the expensive half, so knowing what the cheap half buys sets the budget.

    Args:
        pegging: `'simple'` for the one-ply rater above, `'random'` for none at all.

    A caveat §7.2 would rather not have: the two raters are in **different units**. Discards are
    priced in points and lays on an arbitrary heuristic scale, while `Policy` declares one unit for
    both. It costs nothing here because both are served greedily, so no temperature divides either
    — but a temperature on this policy would mean two different things at once.
    """
    lays = _rate_lays if pegging == 'simple' else _flat
    return Policy(f'solved+{pegging}', Unit.POINTS,
                  SolvedDiscards().rate, lays, Greedy(), Greedy())


def trained_policy(table: Table, temperature: float, discards=None,
                   label: str = 'trained') -> Policy:
    """
    The trained pegging table (§9.2) served at `temperature`, over the solved discard (§6.3).

    **The temperature is the argument, because v3 found it to be the binding abstraction.**
    Retuning that one scalar moved `δ_peg` from 0.648 to 0.252 — more than a billion further
    training episodes bought — so a table is not a policy until a temperature is chosen, and the
    choice is measured rather than assumed. Sweeping it on the ladder is what this exists for.

    Temperature is standard (§11.1): zero is greedy, larger flattens toward random.
    """
    pegging = TrainedPegging(table, max(temperature, 1e-9))
    throws = (discards if discards is not None else SolvedDiscards()).rate
    serving = Greedy() if not temperature else Softmax(temperature)
    name = f'{label}@T={temperature:g}' if temperature else f'{label}@greedy'
    return Policy(name, Unit.POINTS, throws, pegging.values, Greedy(), serving)


def ladder_policies() -> list[Policy]:
    """
    A field spanning random to greedy, ordered by construction.

    The temperatures are the rungs: the same values served flatter play worse, so the ordering is
    known in advance and any inversion the ladder reports is the ladder's fault rather than a
    discovery. That is what makes this field usable for calibration (§11.3).
    """
    return [random_policy(), simple_policy(4.0), simple_policy(1.0), simple_policy(0.0)]


def solved_policies() -> list[Policy]:
    """The two stage-1 rungs, which cost a solve to build and so are not in the default field."""
    return [solved_policy('random'), solved_policy('simple')]


#: the trained pegging table a ladder run measures against, in serving form (§7.3.1)
PEG_TABLE = Path(__file__).resolve().parents[2] / 'resources' / 'models' / 'peg_table.npz'


def solved_pegging_policy(path: Path = PEG_TABLE, discards: SolvedDiscards = None) -> Policy:
    """
    The solved discard (§6.3) over the trained pegging table (§9.2), served cold.

    Named for what it *is* rather than for what it was. It held the top of the ladder until §8.1.3
    put two rungs above it, and a name that recorded that standing rather than its construction
    would now be simply false — and would have to be renamed again the next time something wins.

    **Greedy, and the sweep is why.** Serving the 2^30 table at the temperature it was *trained*
    at costs 213 +- 31 Elo against serving it greedily, which is the ladder's version of v3's
    finding that retuning one scalar moved `δ_peg` from 0.648 to 0.252. Within the cold end the
    ladder cannot separate greedy from `T = 1/7` (32 +- 22, LOS 0.93), so greedy is chosen for
    being the *simplest* member of an indistinguishable cluster rather than the measured best.

    A fixed rung on this ladder is a **frozen artifact**, not a live model. It has to keep meaning
    the same thing across runs for §11.2.3's scale to hold, so it is loaded from a file that is
    versioned rather than rebuilt from whatever the trainer last produced.
    """
    return trained_policy(load(path), 0.0,
                          discards=discards if discards is not None else SolvedDiscards(),
                          label='solved+pegging')


#: the artifacts the two discard experiments read (§8.1.2)
MODELS = Path(__file__).resolve().parents[2] / 'resources' / 'models'


#: the frozen pegging values this rung is priced with. **Not** `by_keep.npz`, and the difference
#: is the whole point — see `pegging_aware_policy`.
ANCHOR_PEG_EV = MODELS / 'anchor_peg_ev.npz'


def anchor_peg_ev(path: Path = ANCHOR_PEG_EV) -> np.ndarray:
    """
    The pegging values the anchor rung is pinned to, from a versioned file (§7.3.1).

    Read from disk rather than recomputed on purpose. `by_keep.npz` is a *measurement* that gets
    regenerated — more hands, a new seed, and M9's outer loop rewrites it outright once the pegging
    model moves. Deriving the anchor from it would move the zero of the rating scale every time,
    and ratings from two runs would stop being comparable, which is most of what §11.2.3 wants them
    for.
    """
    with np.load(path, allow_pickle=False) as data:
        return data['peg_ev']


def pegging_aware_policy(path: Path = PEG_TABLE, peg_ev: np.ndarray = None) -> Policy:
    """
    `solved+pegging`'s model, with the discard re-priced to include what a keep **pegs**.

    Stage 1 has always carried `peg_ev` as a parameter and always been given zeros (§6.3), because
    nothing measured it. `by_keep` does, so this is `solved+pegging` with the fourth term filled in
    and nothing else changed. It is one outer iteration of §6.1's fixed point, and the control arm the
    win-rate experiment needs: without it, any gain from `win_rate_policy` would be confounded with
    simply having started to account for pegging (§8.1.3).

    **This is the ladder's anchor** (§11.2.3), so it is a *frozen artifact* and not a live model —
    the same discipline `solved_pegging_policy` is held to, and for the same reason. Its values
    come from a versioned file; pass `peg_ev` explicitly to price a live variant, and accept that
    the result is off the scale rather than on it.
    """
    return trained_policy(load(path), 0.0,
                          discards=SolvedDiscards(peg_ev=anchor_peg_ev() if peg_ev is None
                                                  else peg_ev),
                          label='pegging-aware')


def win_rate_policy(path: Path = PEG_TABLE) -> Policy:
    """
    `solved+pegging`'s model, with the discard priced in **win probability** at the score.

    The experiment §1 exists for, in its smallest form: the pegging table, the rules and the
    opponent are all held fixed, and only the objective the discard optimises changes. Compare it
    against `pegging_aware_policy` rather than `solved+pegging` — that pair differs in the
    objective alone.
    """
    from version_4.src.discard.win_values import Pricer, WinDiscards
    from version_4.src.lattice import sweep
    from version_4.src.score_histogram import by_keep, ordered

    table = by_keep.load(MODELS / 'by_keep.npz')
    pricer = Pricer(table, ordered.load(MODELS / 'ordered_race.npz'),
                    sweep.load(MODELS / 'sweep_w.npz'))
    discards = WinDiscards(pricer, SolvedDiscards(peg_ev=table.peg_ev()))
    return trained_policy(load(path), 0.0, discards=discards, label='win-rate')


def late_win_rate_discards(switch: int = 30):
    """
    The discard `late-win-rate` plays: points everywhere, win probability inside `switch`.

    Factored out because the gate is on the **discard** alone -- the pegging model underneath is
    untouched -- so another rung can take this same discard over a different pegging model and the
    pair differs in one thing. That is what `solved_opening_late_policy` is.
    """
    from version_4.src.discard.win_values import Pricer, WinDiscards
    from version_4.src.lattice import sweep
    from version_4.src.score_histogram import by_keep, ordered

    table = by_keep.load(MODELS / 'by_keep.npz')
    # `close` is aligned to `switch` deliberately: the phase walk is the only pricing that reads a
    # keep's *schedule*, and the unconditioned race it would otherwise fall back to is exactly what
    # lost on the ladder. Leaving them apart would price a band of scores with the discredited one.
    pricer = Pricer(table, ordered.load(MODELS / 'ordered_race.npz'),
                    sweep.load(MODELS / 'sweep_w.npz'), close=switch)
    return WinDiscards(pricer, SolvedDiscards(peg_ev=table.peg_ev()), switch=switch)


def late_win_rate_policy(path: Path = PEG_TABLE, switch: int = 30) -> Policy:
    """
    Points everywhere, win probability only inside `switch` of the target.

    The diagnostic arm. `win_rate_policy` lost to `pegging_aware_policy` on the ladder, and there
    are two candidate reasons: the objective is not worth changing, or the keep-conditioned
    estimate behind it is worse-informed than stage 1's exact enumeration — it marginalises over
    opponent holdings instead of conditioning on the six cards actually held (§6.3's blockers).
    Far from the target `W` is nearly affine in points, so the objective cannot help there and only
    the estimator can hurt. Confining the swap to the endgame separates the two.
    """
    return trained_policy(load(path), 0.0, discards=late_win_rate_discards(switch),
                          label=f'late-win-rate-{switch}')


#: the frozen solve of plies 1-4 (§18.5 V7). Keyed on **node index**, so `head_serving.read`
#: refuses it against a tree whose numbering has moved rather than serving another position.
HEAD_OPENING = MODELS / 'head_opening.npz'


def solved_opening_policy(path: Path = PEG_TABLE, head_path: Path = HEAD_OPENING,
                          discards=None, label: str = 'solved-opening') -> Policy:
    """
    Plies 1-4 from the solved head (§18.5), everything after from the trained table.

    The pegging counterpart of the discard experiments above: same discard as `solved+pegging`,
    same tabular tail, and the opening replaced by a CFR solve of the four-ply window. That pair
    differs in the opening alone, which is what makes it readable.
    """
    from version_4.src.pegging import head, head_serving

    nodes, _ = head.build(head.joint(head.served_keeps()))
    served, _ = head_serving.policy(
        head_serving.Solved(nodes, head_serving.read(head_path, nodes)), load(path),
        discards=discards, label=label)
    return served


def solved_opening_late_policy(path: Path = PEG_TABLE, head_path: Path = HEAD_OPENING,
                               switch: int = 30) -> Policy:
    """
    Both gains at once: the solved opening, and `W` pricing the discard inside `switch`.

    **The additivity test.** The two strongest rungs improve different decisions -- `late-win-rate`
    changes what is thrown once the score is close, `solved-opening` changes what is laid in the
    first four plies -- and each was worth about +0.025 against `solved+pegging` while being level
    with the other. If those gains compose, this beats both by about that much; if they do not, the
    two were reaching the same ceiling by different routes and §14.1's case weakens considerably.
    """
    return solved_opening_policy(path, head_path, discards=late_win_rate_discards(switch),
                                 label=f'solved-opening+late-win-rate-{switch}')


#: what `pegging_aware_policy` and `late_win_rate_policy` read. Their absence costs those two
#: rungs and nothing else, exactly as a missing trained table costs the trained rung.
EXPERIMENTS = ('by_keep.npz', 'ordered_race.npz', 'sweep_w.npz', 'anchor_peg_ev.npz')

#: what the two solved-opening rungs read, on top of `EXPERIMENTS`. Held separately because a
#: run without it still gets the whole discard experiment.
OPENING = ('head_opening.npz',)

#: where the win-rate objective switches on, in points from the target. **Measured, not assumed**:
#: swept at 16,000 pairs a rung against `pegging_aware_policy`, the edge runs +0.0100 at 10,
#: +0.0148 at 12, +0.0089 at 20, +0.0064 at 30 and +0.0046 at 45. Switching on too early costs,
#: because far from the target `W` is nearly affine in points and the keep-conditioned estimate is
#: worse-informed than stage 1's exact enumeration (§8.1.3). Also bounds the phase walk — see
#: `late_win_rate_policy`.
SWITCH = 12


def roster(trained: bool = True, experiments: bool = True) -> list[Policy]:
    """
    The field a ladder run judges strength against, weakest first.

    Spans the whole range the project can currently reach: uniform play at the bottom, the
    heuristic rungs, stage 1 alone, the trained rung, and the two discard experiments at the top.
    Anything new is measured against this — §9.2.3's rule that a claim is made against a named
    opponent, not in the abstract.

    **The top five rungs are two crossed experiments, and their order is the result.**

    Along one axis the pegging model, the opponent and the rules engine are held fixed and only the
    discard's objective moves: `solved+pegging` maximises points and cannot see the pegging term;
    `pegging-aware` maximises points with that term filled in; `late-win-rate` maximises the
    probability of *winning* once the score is close enough for the two to disagree. That last rung
    outranking the other two is §1's hypothesis holding on the ladder rather than on paper (§8.1.3).

    Along the other, the discard is held fixed and plies 1-4 are replaced by a CFR solve of the
    four-ply window: `solved-opening` is `solved+pegging` with that swap, and
    `solved-opening+late-win-rate` is `late-win-rate` with it. The two axes change different
    decisions, so the pair of pairs is what says whether their gains compose (§18.5).

    `solved+pegging` needs the trained table and the experiments need four more artifacts
    (§7.3.1); with any absent the field degrades from the top down and says so, rather than failing
    a run that only wanted a calibration ladder.
    """
    field = [random_policy(), simple_policy(4.0), simple_policy(1.0), simple_policy(0.0),
             solved_policy('simple')]
    if trained:
        if PEG_TABLE.exists():
            field.append(solved_pegging_policy())
        else:
            print(f'no trained table at {PEG_TABLE}; the ladder tops out at the heuristic rungs')
            return field
        if experiments:
            missing = [name for name in EXPERIMENTS if not (MODELS / name).exists()]
            if missing:
                print(f'no {", ".join(missing)}; the ladder tops out at solved+pegging')
            else:
                field.append(pegging_aware_policy())
                field.append(late_win_rate_policy(switch=SWITCH))
                if all((MODELS / name).exists() for name in OPENING):
                    field.append(solved_opening_policy())
                    field.append(solved_opening_late_policy(switch=SWITCH))
                else:
                    print(f'no {", ".join(OPENING)}; the ladder tops out at late-win-rate')
    return field
