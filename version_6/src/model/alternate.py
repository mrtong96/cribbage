"""
The discard and the play, each solved against the other held fixed (DESIGN.md §4.3k, §5.7).

The two stages define each other. A discard is priced off a solved play -- `pair_values` for the
affine reading, `pair_spread` for the curved one -- and the play is solved from a **prior**, which
is the distribution of holdings each seat arrives at the play with, and that is exactly what a
discard policy produces. Neither can be built first.

**So the loop is the model, not a refinement of it.** Freeze a discard, solve the play against the
prior it implies; freeze that play, re-derive the discard from it; repeat. §4.2's
`best_show_keeper` is the seed and is named a placeholder for precisely this reason: it is where
the loop starts, not what it converges to.

**Each seat gets its own policy and its own tables**, because the two chairs do not discard alike
-- the dealer keeps the crib and the pone concedes it -- and a hero prices its opponent, so the
pone reads the dealer's tables and the dealer reads the pone's. Seeding both from one placeholder
is the only point at which they are the same.

**Taken raw the loop does not converge at all**, which is worth stating before the remedy: an
argmax discard against an argmax discard is best response against best response, and what that
does is cycle. The remedy is the one §4.2b already found for the belief -- mix each round into
the ones before it -- and it is on by default, because the alternative is a loop whose answer
depends on which round it was stopped at.

**What it converges to is a pair that is consistent, not an equilibrium** (§5.7). Each stage best
responds to the other frozen, which is fictitious play over a two-stage game and not a solve of
it; the play's own interior is a CFR equilibrium at a fixed prior, but the discard is an argmax
over fifteen and mixes only through the average, so the pair that comes out satisfies both
stages' own criteria and need not satisfy the game's. That is the caveat §5.7 states, and this
is the component it is about.
"""
import numpy as np

from version_6.src.model import boundary, discard, solver, sweeping
from version_6.src.rules.seats import DEALER, PONE
from version_6.src.rules.size import Size

#: which axis of `pair_axes` each seat reads, since the matrix is rows by columns and not by seat
AXIS = {PONE: 0, DEALER: 1}


def priors_of(keeps: dict, axes) -> tuple:
    """
    Each seat's root prior, from the holdings it arrives at the play with.

    **Restricted to the axis and then renormalised**, because §4.4a compacts the root to the
    holdings the deck admits and a policy's `keeps` is over every class. The two differ wherever
    suits cannot deal a multiset, and indexing one by the other reads a neighbour's mass.

    A class the window admits but the policy never keeps gets zero, which is the truth about a
    policy that is an argmax: the play never sees that holding, so nothing about it is learned.
    """
    out = []
    for seat in (PONE, DEALER):
        got = np.asarray(keeps[seat], dtype=np.float64)[axes[AXIS[seat]]]
        total = got.sum()
        out.append(got / total if total > 0 else np.full(got.shape[0], 1.0 / max(got.size, 1)))
    return tuple(out)


def policies_from(size: Size, pairs, axes, tables: dict, room, hands=None,
                  spread=None, table=None, board=(0, 0), workers=None) -> dict:
    """
    Both seats' discard policies against a frozen play, swept back into raw counts.

    `table` and `spread` together select `value_under` -- `W` read once over a whole hand -- and
    their absence selects `value_of`, which is the same reading under an affine objective (§4.3j).
    The loop is the same either way, which is the point of there being one path.

    **Counts and not tables**, so the round can be mixed into the ones before it. `Counts.blend`
    says why the mixture has to happen before the normalising and not after.

    **The two seats are swept one after the other and each is sharded across every worker**,
    rather than a seat to a process. They are independent at a frozen play, so either split is
    correct and the deal is the finer one: two processes would leave twelve cores idle on this
    machine, and a seat is not divisible further.
    """
    out = {}
    for seat in (PONE, DEALER):
        keeper = sweeping.Keeper(size, seat, pairs, axes,
                                 tables[DEALER if seat == PONE else PONE],
                                 spread=spread, table=table, board=board)
        out[seat] = sweeping.swept(size, keeper, hands, workers, room)
    return out


def apart(first, second) -> float:
    """Total variation between two distributions, which is how far a round moved."""
    return 0.5 * float(np.abs(np.asarray(first) - np.asarray(second)).sum())


class Round:
    """One turn of the alternation, and what it left behind."""

    __slots__ = ('held', 'tables', 'fresh', 'prior', 'value', 'moved', 'settled')

    def __init__(self, held: dict, tables: dict, fresh: dict, prior, value: float,
                 moved: float, settled: float):
        #: each seat's sweep mixed into every round before it, as raw `Counts`. **The round's
        #: product**: it is what a further round blends into and what `model/fitted.py` stores,
        #: neither of which a normalised table can do
        self.held = held
        #: the same counts as the next round reads them. Handed in rather than derived here
        #: because the loop has just normalised them, and doing it again would rebuild a starter
        #: table nobody asked for -- the one reason this is not a property over `held`
        self.tables = tables
        #: and this round's sweep alone, as raw `Counts`, which is what moved
        self.fresh = fresh
        #: the prior this round's play was solved against, which the previous round chose
        self.prior = prior
        #: the play's root value under that prior, as the pone's differential, read off the
        #: **average** strategy -- the last iterate's oscillates and is not a diagnostic (§4.3k)
        self.value = value
        #: how far either seat's **policy** moved from the round before, in total variation.
        #: Unmixed this is the number that does not go to zero (§4.3k)
        self.moved = moved
        #: and how far what the play is solved against moved, which is `moved` itself unmixed
        #: and the running mean's own motion otherwise
        self.settled = settled

    def __repr__(self) -> str:
        return (f'<Round moved {self.moved:.4f} settled {self.settled:.4f} '
                f'value {self.value:+.4f}>')


def window_of(size: Size, plies: int = 5, removal: bool = False) -> tuple:
    """
    The flat window and its tabulate, as `(flat, tabulate)`.

    `removal` solves the play as one deck deals it (`model/removal.py`, DESIGN.md §4.6b): every
    solve over this window then conditions each seat's belief on the other's cards.

    Neither depends on the prior, so a loop builds them once and every round reuses them -- which
    is minutes against the seconds a solve takes. Handed back rather than cached, because at
    `STANDARD` a tabulate is 4.7 GiB and a cache that holds one is a cache nobody can drop.
    """
    layout = solver.Layout(size, plies)
    return solver.Flat(layout), boundary.Tabulated(layout, removal=removal)


def alternate(size: Size, plies: int = 5, rounds: int = 8, steps: int = 60, hands=None,
              table=None, shifted=None, board=(0, 0), room=None, dtype=np.float64,
              average=True, window=None, workers=None, report=None, resume=None,
              opening=None, removal=False) -> list:
    """
    Run the loop, returning one `Round` a turn.

    **`average` is what makes it settle, and it is on** (§4.3k). Each round's discard is an
    argmax, so the raw loop is best response against best response -- which **cycles**: measured
    at `CRAMPED` the policy's movement falls from 0.377 to about 0.13 and then stays between 0.093
    and 0.137 for eight more rounds, neither converging nor diverging. Solving the play four times
    as long does not lower that floor -- it wanders between 0.100 and 0.148 instead -- so the
    floor is the alternation's and not the CFR's.

    What settles it is the schedule §4.2b already found for the belief: every round's sweep is
    mixed into the ones before it at `1 / t`, so each seat faces the **average** opponent rather
    than the most recent one. Both numbers then fall -- `moved` to 0.019 by the tenth round and
    `settled` to 0.0031 -- because a best response to something that is settling settles with it.

    **Mixed as counts and not as tables** (`discard.Counts`), since the tables are conditionals
    and averaging those weights every row alike whatever mass it was conditioned on.

    **`hands` is held fixed across rounds** where it is a sample. The movement between rounds is
    the diagnostic, and a fresh sample each round would mix the policy's own motion with the
    sample's -- so a loop that had converged would look like one that had not, and there would be
    no way to tell which. An exhaustive `hands` of `None` has the question not arise.

    The layout, the flat window and the tabulate are built once: they depend on the size and the
    objective and not on the prior, and rebuilding them a round is minutes against the seconds a
    solve takes. The **solve** is fresh each round, because regrets accumulated against one prior
    are a different game's regrets and warm-starting from them is a measured claim nobody has
    made.

    **`workers` reaches the sweep and nothing else**, because at `STANDARD` the sweep is the
    round and the solve beside it is a rounding error (§4.3k). A sharded sweep answers bit for
    bit as a serial one does (`model/sweeping.py`), so this changes the wall clock and nothing
    else.

    **`report` is called with the round just finished and the solve it was priced against**,
    which is what lets a long run be resumable without this function knowing what a file is. The
    solve is handed over because `model/fitted.py` needs the average strategy beside the values
    and a `Round` does not carry it, and it is handed over before the next round replaces it.

    **`resume` is the other half of that, and is `(each seat's blended counts, rounds already
    played)`** -- a pair and not a file, for the same reason. `rounds` stays the number the run
    finishes at rather than becoming a number to add, so one argument means one thing whether or
    not a run was interrupted. The blend weight is `1 / played` and `played` counts from the start
    of the alternation, which is why the count has to be carried and cannot be inferred: a resumed
    round four that mixed at one half would weight three rounds of evidence like one.

    **A resumed run's first `moved` is `nan`, which is the honest answer.** It is the distance
    from the previous round's *unblended* sweep, and that sweep is not what a round leaves behind
    -- the blend is. Seeding it from the blended counts would put a plausible number in a
    convergence diagnostic that is not the quantity the diagnostic names. `settled` is unaffected
    and is reported throughout.

    **A board enters as two readings of one surface and both are required** (§4.3j, §4.3r).
    `table` is the absolute one, indexed by the real scores, and is what the sweep prices a keep
    with; `shifted` is the window-relative one, indexed by what the window awarded, and is what
    the boundary cuts its lines on. **This restates the tabulate onto it**, which is the one step
    that used to be a caller's to remember: a round given a board but left on a standing start's
    boundary sweeps its discard at the board and solves its play at nil-nil, and nothing
    downstream can tell that from a model that merely did not gain much. Passing `table` without
    `shifted` is refused for the same reason -- at nil-nil the two coincide, so the caller that
    wants one hands the same array in twice and says so.

    **The restate is repeated per board rather than the tabulate rebuilt** (§4.3c). Only the
    objective's rows and the two shapes whose tail settles a choice below the leaf are touched,
    so a shell walk hands the same `window` in at every board and pays seconds instead of the
    minutes a `Tabulated` costs.

    **`opening` starts the alternation somewhere other than `best_show_keeper`, carrying no
    rounds with it.** That is what a board model wants and what `resume` cannot express: the EV
    model's policy supplies the prior round one's play is solved against, and then round one's
    own sweep *replaces* it, because the blend at `1 / 1` is the fresh counts entire. `resume`
    continues a run and carries its weight, so resuming a converged eight-round model would give
    the board-aware round one ninth of the say and leave the rest at a policy that never saw the
    board. The two are therefore mutually exclusive rather than two spellings of one thing.

    **With an `opening`, round one's `moved` is the distance from the policy it opened from**,
    which is the cheapest thing a board run produces: it says how far the board moved the
    discard before any game is played against it.

    **`removal` solves each round's play as one deck** (DESIGN.md §4.6b): the window's leaves and
    its two-against-one belief are conditioned on the other seat's cards. It is a property of the
    window, so a `window` handed in must have been built with it -- refused otherwise, since a
    two-deck window under a one-deck flag would train the old game and be labelled the new one.
    """
    if (table is None) != (shifted is None):
        raise ValueError('a board is two readings of one surface and a round needs both: '
                         '`table` is the absolute one the sweep prices with and `shifted` is '
                         'the window-relative one the boundary cuts on (DESIGN.md §4.3b). At '
                         'nil-nil they coincide and the caller hands the same array in twice')
    if opening is not None and resume is not None:
        raise ValueError('`opening` starts an alternation and `resume` continues one: the first '
                         'carries no rounds behind it and the second is every round there was')
    room = discard.counting_room(size) if room is None else room
    #: **materialised, because it is swept twice a round and once more for the seed.** A caller
    #: handing in a generator would sweep the pone over every deal and the dealer over none, and
    #: an empty sweep normalises to zeros rather than raising
    hands = hands if hands is None else tuple(hands)
    if resume is None:
        seeded = (sweeping.swept(size, sweeping.Keeper(size, PONE), hands, workers, room)
                  if opening is None else None)
        held = {seat: seeded if seeded is not None else opening[seat]
                for seat in (PONE, DEALER)}
        done = 0
        tables = {seat: held[seat].tables() for seat in (PONE, DEALER)}
        #: round one's movement is measured against whatever it replaced -- the placeholder,
        #: or the `opening` where there is one, which is what makes a board run's first `moved`
        #: the distance the board moved the EV model's discard. A resumed run has no such
        #: predecessor to hand and says so
        last = dict(held)
    else:
        counts, done = resume
        held = {seat: counts[seat] for seat in (PONE, DEALER)}
        last = None
        tables = {seat: held[seat].tables() for seat in (PONE, DEALER)}
    if done >= rounds:
        raise ValueError(f'{done} round(s) are already played and this run finishes at {rounds}')

    flat, tabulate = window_of(size, plies, removal) if window is None else window
    if window is not None and removal and not getattr(tabulate, 'removal', False):
        raise ValueError('`removal` asks for a one-deck solve and the window handed in is two '
                         'decks: build it with `window_of(..., removal=True)`')
    if shifted is not None:
        tabulate.restate(shifted, boundary.needs_at(size, board))
    axes = flat.root_class

    out = []
    for played in range(done + 1, rounds + 1):
        prior = priors_of({seat: tables[seat].keeps for seat in (PONE, DEALER)}, axes)
        fast = solver.Compiled(flat, {}, prior=prior, dtype=dtype, tabulate=tabulate)
        for _ in range(steps):
            fast.iterate()
        #: `pair_values` leaves `sigma` holding the **average** strategy, which is the one that
        #: converges; what `iterate` returns is a single iterate's and oscillates (§4.3k)
        pairs = fast.pair_values(dtype=np.float64)
        value = fast.value_with(fast.sigma)
        spread = None if table is None else fast.pair_spread()
        fresh = policies_from(size, pairs, axes, tables, room, hands, spread, table, board,
                              workers)

        moved = 0.0 if last is not None else float('nan')
        settled = 0.0
        for seat in (PONE, DEALER):
            was = tables[seat].keeps
            if last is not None:
                moved = max(moved, apart(fresh[seat].keeps, last[seat].keeps))
            held[seat] = held[seat].blend(fresh[seat], 1.0 / played) if average else fresh[seat]
            tables[seat] = held[seat].tables()
            settled = max(settled, apart(tables[seat].keeps, was))
        last = fresh
        out.append(Round(dict(held), dict(tables), fresh, prior, float(value), moved, settled))
        if report is not None:
            report(played, out[-1], fast)
    return out
