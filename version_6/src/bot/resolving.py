"""
Re-solving the window from a rarely visited node (DESIGN.md §4.6b): the served bot's play where
the head is untrained.

The bot meets window nodes its own solve barely visited -- after an opponent's odd play, or its
own rare holding -- where the head's average strategy is untrained. `Resolving` is `Solved` that,
there -- where how often both seats' model play reaches the decision (`Solved.line`) is under
`CUT`, with three or more cards laid (`DEEP`) -- plays a fresh CFR over the node's subtree
(`Subgame`) instead, `ITERATIONS` passes, the leaves valued by the exact tail with the guessing
seat weighing a one-card holding by the blueprint's reach (variant C's leaf belief).

**Safe by default** (`safe=True`): the re-solve may not make the bot more exploitable than the
head it replaces. Burch et al.'s re-solving gadget does it: first each opponent holding's best
response to the head's own strategy here, against the bot's public range; then at the root each
opponent holding may take that value instead of entering, so the solve's equilibrium leaves no
holding better off than against the head. The opponent is weighted by its public range blended
with every holding (`SAFE_MIX`), so a holding the model never reaches -- what a blundering
opponent holds -- is still held to its bound; the solve is CFR+, `SAFE_ITERATIONS` passes.

**And the bound is certified, not hoped for.** `Subgame.excess` measures each opponent holding's
best response to the solved plan against its bound. Where the worst is over `TOLERANCE`, the bot
plays the head's plan with probability `1 - TOLERANCE / worst` and the solved one otherwise: a
best response to a mixture of plans earns at most the mixture of what it earns against each, so
no holding gains more than `TOLERANCE` over the head. **One solve a hand**: the first qualifying
node solves the rest of the window and the bot follows that plan after it, since a second solve
would bound itself by the head from a range the bot did not play.

The unsafe variants stay for measurement: C (`safe=False, posterior=True, tail_deck=False,
leaf_belief=True`) took the opponent's posterior conditioned on the bot's own cards; the first
version took a uniform range and the deck tail and lost 3 rating points (`runs/resolve-lattice.py`).
Shallower nodes keep the head: their subtrees cost seconds to tens of seconds.
"""
import numpy as np

from version_6.src.bot.serving import Mixture
from version_6.src.bot.solved import Solved
from version_6.src.jit import cfr, indexing
from version_6.src.jit.cards import rank_of
from version_6.src.model import belief, boundary, decision, discard, head, removal, solver, window
from version_6.src.rules.seats import DEALER, PONE, slot_of

#: how often the model's own play must reach a decision for the head to answer it unaided: the
#: review's low-confidence cut (`review.CONFIDENT`)
CUT = 1e-6
#: cards laid before a window node is cheap enough to re-solve (about a second, `resolve-proto`)
DEEP = 3
#: CFR passes a re-solve takes: the subgame gap is under 0.03 by here (`resolve-proto`)
ITERATIONS = 100
#: how much of the safe re-solve's opponent weight is spread over every holding, so the gadget
#: binds where the model's own play gives none (at 0.05 a fifth of re-solves left some holding
#: 0.03 over its bound after 400 passes; at 0.5, 200 passes leave a median 0.0005)
SAFE_MIX = 0.5
#: CFR+ passes a safe re-solve takes
SAFE_ITERATIONS = 200
#: the most any opponent holding may gain over its best response to the head, in points; past it
#: the head's plan is mixed in until the bound holds (`Resolving._settle`)
TOLERANCE = 0.01
#: a reach every row averages with, so a holding nothing reaches still has a strategy
FLOOR = 1e-9


class Subgame:
    """CFR over one node's subtree, with per-node arrays rather than the window's flat ones."""

    def __init__(self, layout, root, prior, plus: bool = False):
        self.lay = layout
        #: CFR+ -- regrets floored at zero and averages weighted by the pass -- where set
        self.plus = plus
        self.t = 0
        #: the re-solving gadget, once `guard` sets it: the opponent's seat, its weights, the
        #: value each holding takes instead of entering, and its enter/take regrets and averages
        self.gadget = None
        self.root = root
        below, stack = set(), [root]
        while stack:
            at = stack.pop()
            if at in below:
                continue
            below.add(at)
            stack.extend(window.edges(layout.nodes[at]))
        #: the window's own parents-first order, kept to the subtree
        self.order = [at for at in layout.order if at in below]
        self.nodes = below
        self.prior = prior
        self.steps = {at: self._steps(at) for at in self.order
                      if not layout.nodes[at].leaf and layout.nodes[at].acts}
        self.regret = {at: np.zeros(self.steps[at].shape) for at in self.steps}
        self.sums = {at: np.zeros(self.steps[at].shape) for at in self.steps}
        self.leaves = {}
        self.reach = {}
        self.value = {}

    def _steps(self, index):
        """`solver.steps_of` for one node: where each acting class goes on each action."""
        lay, node = self.lay, self.lay.nodes[index]
        seat = node.turn
        here = np.flatnonzero(lay.keep[index][seat])
        rows = np.full((here.shape[0], len(node.acts)), -1, dtype=np.int64)
        for slot, rank in enumerate(node.acts):
            child = node.kids[slot]
            if child == window.BEYOND:
                continue
            moved = head.descend(lay.size, len(node.laid[seat]), rank)[here]
            below = lay.place[child][seat]
            rows[:, slot] = np.where(moved >= 0, below[np.maximum(moved, 0)], -1)
        return rows

    def width(self, index, seat):
        return int(self.lay.width[index, seat])

    def counts(self) -> dict:
        cells = sum(self.width(at, 0) * self.width(at, 1) for at in self.order)
        leaves = [at for at in self.order if self.lay.nodes[at].leaf]
        return {'nodes': len(self.order), 'cells': cells, 'leaves': len(leaves),
                'leaf_cells': sum(self.width(at, 0) * self.width(at, 1) for at in leaves),
                'regrets': sum(r.size for r in self.regret.values())}

    def value_leaves(self, room, reach=None):
        """Every subtree leaf's matrix; the one-card seat's belief is its reach where given."""
        lay, size = self.lay, self.lay.size
        weights = list(solver.flat_weights_for(size))
        for at in self.order:
            node = lay.nodes[at]
            if not node.leaf:
                continue
            told = solver.one_card_seat(lay, at)
            if told >= 0 and reach is not None:
                spread = np.zeros(indexing.count(size, indexing.PEGGING, 1))
                spread[lay.keep[at][told]] = reach.get((at, told), 0.0)
                if spread.sum() <= 0:
                    spread[lay.keep[at][told]] = 1.0
                weights[1] = spread
            else:
                weights[1] = solver.flat_weights_for(size)[1]
            full = boundary.values_at(size, node, tuple(weights), room)
            self.leaves[at] = np.ascontiguousarray(
                full[np.ix_(lay.keep[at][PONE], lay.keep[at][DEALER])]).astype(float)

    def strategy(self, index, average=False):
        got = self.sums[index] if average else np.maximum(self.regret[index], 0.0)
        legal = self.steps[index] >= 0
        got = np.where(legal, got, 0.0)
        mass = got.sum(axis=1, keepdims=True)
        spread = np.where(legal, 1.0, 0.0)
        spread /= np.maximum(spread.sum(axis=1, keepdims=True), 1.0)
        return np.where(mass > cfr.TINY, got / np.maximum(mass, 1e-300), spread)

    def _stuck(self, index):
        lay, node = self.lay, self.lay.nodes[index]
        if node.pass_to == window.BEYOND and node.reset_to == window.BEYOND:
            return None
        seat = node.turn
        return ~head.can_act(lay.size, len(node.laid[seat]), node.count)[lay.keep[index][seat]]

    def _answers(self, index):
        lay, node = self.lay, self.lay.nodes[index]
        other = 1 - node.turn
        return head.can_act(lay.size, len(node.laid[other]), node.count)[lay.keep[index][other]]

    def _add(self, seat, index, edge, mass):
        where = self.lay.carry(index, edge, seat)
        key = (edge, seat)
        if key not in self.reach:
            self.reach[key] = np.zeros(self.width(edge, seat))
        if where is None:
            self.reach[key] += mass
            return
        rows, to = where
        if rows.size:
            np.add.at(self.reach[key], to, mass[rows])

    def _gather(self, seat, index, edge):
        where = self.lay.carry(index, edge, seat)
        below = self.value.get((edge, seat), np.zeros(self.width(edge, seat)))
        if where is None:
            return below
        rows, to = where
        out = np.zeros(self.width(index, seat))
        if rows.size:
            out[rows] = below[to]
        return out

    def guard(self, seat, alternative):
        """Give each of `seat`'s holdings the choice of `alternative` at the root (the gadget)."""
        width = self.width(self.root, seat)
        self.gadget = {'seat': seat, 'take': np.asarray(alternative, float),
                       'regret': np.zeros((width, 2)), 'sums': np.zeros(width), 'n': 0,
                       'enter': np.ones(width)}

    def _entering(self, average=False):
        got = self.gadget
        if average:
            got['enter'] = got['sums'] / max(got['n'], 1) if got['n'] else np.ones_like(got['sums'])
            return
        plus = np.maximum(got['regret'], 0.0)
        mass = plus.sum(axis=1)
        got['enter'] = np.where(mass > cfr.TINY, plus[:, 0] / np.maximum(mass, 1e-300), 0.5)

    def _learn_gadget(self):
        got = self.gadget
        seat = got['seat']
        sign = 1.0 if seat == PONE else -1.0
        enter = self.value[(self.root, seat)]
        mixed = got['enter'] * enter + (1.0 - got['enter']) * got['take']
        got['regret'][:, 0] += sign * (enter - mixed)
        got['regret'][:, 1] += sign * (got['take'] - mixed)
        step = self.t if self.plus else 1
        if self.plus:
            np.maximum(got['regret'], 0.0, out=got['regret'])
        got['sums'] += step * got['enter']
        got['n'] += step

    def forward(self, strategies):
        lay = self.lay
        self.reach = {(self.root, seat): self.prior[seat].copy() for seat in (PONE, DEALER)}
        if self.gadget is not None:
            self.reach[(self.root, self.gadget['seat'])] *= self.gadget['enter']
        for index in self.order:
            node = lay.nodes[index]
            if node.leaf:
                continue
            mine, theirs = node.turn, 1 - node.turn
            here_mine = self.reach.get((index, mine), np.zeros(self.width(index, mine)))
            here_theirs = self.reach.get((index, theirs), np.zeros(self.width(index, theirs)))
            if index in self.steps:
                moved, sigma = self.steps[index], strategies[index]
                for slot, child in enumerate(node.kids):
                    if child == window.BEYOND:
                        continue
                    goes = moved[:, slot]
                    live = goes >= 0
                    if not live.any():
                        continue
                    key = (child, mine)
                    if key not in self.reach:
                        self.reach[key] = np.zeros(self.width(child, mine))
                    np.add.at(self.reach[key], goes[live], (here_mine * sigma[:, slot])[live])
                    self._add(theirs, index, child, here_theirs)
            stuck = self._stuck(index)
            if stuck is not None and stuck.any():
                answers = self._answers(index)
                for edge, mask in ((node.pass_to, answers), (node.reset_to, ~answers)):
                    if edge == window.BEYOND:
                        continue
                    self._add(mine, index, edge, here_mine * stuck)
                    self._add(theirs, index, edge, here_theirs * mask)

    def backward(self, strategies, learn=True, respond=None):
        """
        Values, leaves to root. `respond` names a seat that best-responds instead of playing its
        strategy, for exploitability; regrets are taken only when `learn`.
        """
        lay = self.lay
        self.value = {}
        for index in reversed(self.order):
            node = lay.nodes[index]
            if node.leaf:
                got = self.leaves[index]
                pone = self.reach.get((index, PONE), np.zeros(self.width(index, PONE)))
                dealer = self.reach.get((index, DEALER), np.zeros(self.width(index, DEALER)))
                self.value[(index, PONE)] = got @ dealer
                self.value[(index, DEALER)] = pone @ got
                continue
            mine, theirs = node.turn, 1 - node.turn
            mine_value = np.zeros(self.width(index, mine))
            theirs_value = np.zeros(self.width(index, theirs))
            if index in self.steps:
                moved, sigma = self.steps[index], strategies[index]
                rows, cols = moved.shape
                each = np.zeros((rows, cols))
                for slot, child in enumerate(node.kids):
                    if child == window.BEYOND:
                        continue
                    goes = moved[:, slot]
                    live = goes >= 0
                    if not live.any():
                        continue
                    below = self.value.get((child, mine), np.zeros(self.width(child, mine)))
                    each[live, slot] = below[goes[live]]
                    theirs_value += self._gather(theirs, index, child)
                legal = moved >= 0
                if respond == mine:
                    sign = 1.0 if mine == PONE else -1.0
                    best = np.where(legal, sign * each, -np.inf).max(axis=1)
                    mine_value += np.where(np.isfinite(best), sign * best, 0.0)
                else:
                    mine_value += (each * sigma).sum(axis=1)
                if learn:
                    sign = 1.0 if mine == PONE else -1.0
                    self.regret[index] += np.where(legal, sign * (each - mine_value[:, None]), 0.0)
                    if self.plus:
                        np.maximum(self.regret[index], 0.0, out=self.regret[index])
                    here = self.reach.get((index, mine), np.zeros(rows))
                    step = self.t if self.plus else 1
                    self.sums[index] += step * (here[:, None] + FLOOR) * sigma
            stuck = self._stuck(index)
            if stuck is not None and stuck.any():
                answers = self._answers(index)
                for edge, mask in ((node.pass_to, answers), (node.reset_to, ~answers)):
                    if edge == window.BEYOND:
                        continue
                    mine_value += self._gather(mine, index, edge) * stuck
                    theirs_value += self._gather(theirs, index, edge) * mask
            self.value[(index, mine)] = mine_value
            self.value[(index, theirs)] = theirs_value

    def iterate(self):
        self.t += 1
        strategies = {at: self.strategy(at) for at in self.steps}
        if self.gadget is not None:
            self._entering()
        self.forward(strategies)
        self.backward(strategies)
        if self.gadget is not None:
            self._learn_gadget()

    def averages(self) -> dict:
        """Every node's average strategy, with the gadget set to its average too."""
        if self.gadget is not None:
            self._entering(average=True)
        return {at: self.strategy(at, average=True) for at in self.steps}

    def excess(self, strategies, alternative, seat) -> np.ndarray:
        """
        The certificate: how much each of `seat`'s holdings gains by best-responding to
        `strategies` over `alternative` (its best response to the head), in its own favour.
        Nowhere positive means the re-solve left no holding better off than the head did.
        """
        _, values = self.best_response(strategies, seat)
        sign = 1.0 if seat == PONE else -1.0
        return sign * (values - np.asarray(alternative, float))

    def root_value(self, seat=PONE):
        return float(self.reach[(self.root, seat)] @ self.value[(self.root, seat)])

    def best_response(self, strategies, seat):
        """The root value, as the pone's differential, with `seat` best-responding."""
        self.forward(strategies)
        self.backward(strategies, learn=False, respond=seat)
        return self.root_value(seat), self.value[(self.root, seat)].copy()

    def exploitability(self, strategies):
        """How much both seats together gain by best-responding: zero at an equilibrium."""
        up, _ = self.best_response(strategies, PONE)
        down, _ = self.best_response(strategies, DEALER)
        return up - down


def blueprint(sub, got):
    """The fitted head's average strategy at every subtree node, as the subgame reads it."""
    lay, out = sub.lay, {}
    for at in sub.steps:
        rows, cols = sub.steps[at].shape
        block = np.asarray(got.sigma[lay.block(at)], dtype=np.float64).reshape(rows, cols)
        legal = sub.steps[at] >= 0
        block = np.where(legal, block, 0.0)
        mass = block.sum(axis=1, keepdims=True)
        spread = np.where(legal, 1.0, 0.0) / np.maximum(legal.sum(axis=1, keepdims=True), 1)
        out[at] = np.where(mass > 0, block / np.maximum(mass, 1e-300), spread)
    return out


def public_mass(bot: Solved, state, seat: int) -> dict:
    """
    What `seat` still holds, as the model's posterior from **public information alone**: its keep
    from its seat's tables with only the starter removed, then Bayes on its lays through the head,
    as `Solved._mass` does for an opponent -- but reading neither seat's private cards, so a bot
    can compute its own range as the table sees it.
    """
    size, suits = state.size, state.size.suits
    prior = discard.keep_belief(size, (state.starter,), size.kept, tables=bot.got.tables[seat])
    lays = [(at, rank, onto) for at, (slot, rank, onto) in enumerate(state.public) if slot == seat]
    floor = state.floors[seat]
    rest = removal.counts(size, size.kept) - np.bincount([rank for _, rank, _ in lays],
                                                          minlength=size.ranks)
    public = set(state.gone) | {state.starter}
    left = np.bincount([int(rank_of(card, suits)) for card in range(size.deck) if card not in public],
                       minlength=size.ranks)
    low = np.array([size.value(rank) <= floor for rank in range(size.ranks)])
    alive = ((prior > 0.0) & (rest >= 0).all(axis=1) & (rest.sum(axis=1) == size.kept - len(lays))
             & (rest[:, low] == 0).all(axis=1) & (rest <= left).all(axis=1))
    ranks = np.arange(size.ranks)
    mass = {}
    for at in np.flatnonzero(alive):
        held = tuple(int(rank) for rank in np.repeat(ranks, rest[at]))
        weight = float(prior[at]) * bot._chance(state.public, lays, held, seat)
        if weight > 0.0:
            mass[held] = mass.get(held, 0.0) + weight
    return mass


def _compact(layout, at: int, seat: int, mass: dict, held=()) -> np.ndarray:
    """A `{ranks: weight}` posterior over the node's compacted classes for `seat`."""
    size = layout.size
    out = np.zeros(layout.width[at, seat])
    for ranks, weight in mass.items():
        cards = belief._standing_for(ranks, held, size)
        if cards is None:
            continue
        row = layout.place[at][seat][indexing.index_of(size, indexing.PEGGING, cards)]
        if row >= 0:
            out[row] += weight
    return out


def safe_ranges(bot: Solved, layout, at: int, state, mix: float = SAFE_MIX):
    """
    Both seats' public ranges over the node's classes, for the safe re-solve: neither reads the
    bot's cards, so the subgame is the public position's. The opponent's is blended with `mix`
    of every class the node admits. None where the bot's range is empty.
    """
    me = slot_of(state.seat)
    them = 1 - me
    out = [None, None]
    out[me] = _compact(layout, at, me, public_mass(bot, state, me))
    theirs = _compact(layout, at, them, public_mass(bot, state, them))
    even = np.full(layout.width[at, them], 1.0 / max(layout.width[at, them], 1))
    out[them] = (1.0 - mix) * theirs / theirs.sum() + mix * even if theirs.sum() > 0 else even
    if out[me].sum() <= 0:
        return None
    out[me] = out[me] / out[me].sum()
    return out


def ranges(bot: Solved, layout, at: int, state, posterior: bool = False):
    """
    Both seats' distributions over the node's compacted classes, or None where one is empty. The
    opponent's is uniform over what the bot can see, or with `posterior` the model's own posterior
    over it (`Solved._mass`), uniform only where that posterior is empty.
    """
    size = layout.size
    me = slot_of(state.seat)
    them = 1 - me
    out = [None, None]
    human = np.zeros(layout.width[at, them])
    mass = bot._mass(state) if posterior else {}
    if mass:
        held = {tuple(belief._standing_for(ranks, state.held, size) or ()): w
                for ranks, w in mass.items()}
    else:
        held = belief.deck(state, state.opponent_cards).folded(size)
    for cards, weight in held.items():
        if len(cards) != state.opponent_cards:
            continue
        row = layout.place[at][them][indexing.index_of(size, indexing.PEGGING, cards)]
        if row >= 0:
            human[row] += weight
    mine = np.zeros(layout.width[at, me])
    for ranks, weight in public_mass(bot, state, me).items():
        cards = belief._standing_for(ranks, (), size)
        if cards is None:
            continue
        row = layout.place[at][me][indexing.index_of(size, indexing.PEGGING, cards)]
        if row >= 0:
            mine[row] += weight
    out[them], out[me] = human, mine
    for seat in (0, 1):
        total = out[seat].sum()
        if total <= 0:
            return None
        out[seat] = out[seat] / total
    return out


class Resolving(Solved):
    """`Solved`, re-solving where its own play seldom reaches (`CUT`) and it is cheap to (`DEEP`)."""

    __slots__ = ('leaf_room', 'resolved', 'tails', 'window', 'posterior', 'tail_deck', 'leaf_belief',
                 'safe', 'audit', 'mix', 'plan')

    def __init__(self, got, layout=None, name: str = None, seed: int = 0, window: bool = True,
                 posterior: bool = True, tail_deck: bool = False, leaf_belief: bool = True,
                 safe: bool = True, audit: bool = False, prior: str = None, mix: float = SAFE_MIX):
        extra = {} if prior is None else {'prior': prior}
        super().__init__(got, layout=layout, name=name or got.name, seed=seed, **extra)
        #: the safe re-solve (the default), or C's unsafe one where False
        self.safe = safe
        self.mix = mix
        #: where set, every safe re-solve's certificate: the head's worst excess, the solved plan's
        #: worst and weighted mean excess, and the chance the head's plan was mixed in
        self.audit = [] if audit else None
        #: the plan this hand follows once a safe re-solve has run: `(hand, nodes, strategies)`
        self.plan = None
        #: which parts act, so each can be measured alone: the window re-solve, the opponent's
        #: range in it (the model's posterior or uniform), and the tail on the deck belief
        self.window, self.posterior, self.tail_deck = window, posterior, tail_deck
        #: whether a ply-5 leaf's one-card guess weighs the held card by the reach the model's own
        #: strategy carries there from the re-solve's ranges (`blueprint`), as the trainer's belief
        #: does, rather than flat
        self.leaf_belief = leaf_belief
        #: the exact tail's scratch, for leaf values; `Solved.room` is the discard's and is kept
        self.leaf_room = boundary.room_for(got.size)
        #: how many decisions were re-solved in the window, and played on the deck belief past it
        self.resolved = 0
        self.tails = 0

    def subgame(self, layout, at: int, state):
        """The subtree at `at`, ranged, its leaves valued, and guarded where the re-solve is safe."""
        prior = (safe_ranges(self, layout, at, state, mix=self.mix) if self.safe
                 else ranges(self, layout, at, state, posterior=self.posterior))
        if prior is None:
            return None
        sub = Subgame(layout, at, prior, plus=self.safe)
        base = blueprint(sub, self.got)
        reach = None
        if self.leaf_belief:
            sub.forward(base)
            reach = sub.reach
        sub.value_leaves(self.leaf_room, reach=reach)
        if self.safe:
            them = 1 - slot_of(state.seat)
            _, bound = sub.best_response(base, them)
            sub.guard(them, bound)
            sub.head_strategy = base
        return sub

    @staticmethod
    def _hand(state) -> tuple:
        return slot_of(state.seat), int(state.starter), tuple(sorted(int(c) for c in state.kept))

    def _settle(self, sub, final, state) -> dict:
        """Certify the solved plan, mix the head's in where it is over `TOLERANCE`, and keep it."""
        seat, bound = sub.gadget['seat'], sub.gadget['take']
        excess = sub.excess(final, bound, seat)
        worst = float(excess.max())
        mixed_in = 0.0 if worst <= TOLERANCE else 1.0 - TOLERANCE / worst
        chosen = sub.head_strategy if float(self._stream.random()) < mixed_in else final
        if self.audit is not None:
            head = float(sub.excess(sub.head_strategy, bound, seat).max())
            weight = sub.prior[seat]
            self.audit.append((head, worst, float(weight @ excess / weight.sum()), mixed_in))
        self.plan = (self._hand(state), set(sub.steps), chosen)
        return chosen

    def _play(self, layout, at: int, state, strategies):
        me = slot_of(state.seat)
        row = int(layout.place[at][me][indexing.index_of(state.size, indexing.PEGGING,
                                                           tuple(state.held))])
        if row < 0 or at not in strategies:
            return None
        node = layout.nodes[at]
        mine = {int(rank_of(card, state.size.suits)): card for card in state.legal()}
        got = {mine[rank]: float(w) for rank, w in zip(node.acts, strategies[at][row])
               if rank in mine and w > 0.0}
        return Mixture(got) if got else None

    def lays(self, state) -> dict:
        layout = self.head.layout
        at = window.locate(layout.nodes, layout.root, state.public, slot_of(state.seat), state.total)
        inside = at != window.BEYOND and not layout.nodes[at].leaf and bool(layout.nodes[at].acts)
        if self.plan is not None:
            hand, nodes, strategies = self.plan
            if hand != self._hand(state):
                self.plan = None
            elif inside and at in nodes:
                got = self._play(layout, at, state, strategies)
                if got:
                    return got
        if self.line(state) >= CUT:
            return super().lays(state)
        if inside and len(state.public) >= DEEP and self.window:
            sub = self.subgame(layout, at, state)
            if sub is not None:
                for _ in range(SAFE_ITERATIONS if self.safe else ITERATIONS):
                    sub.iterate()
                final = sub.averages()
                if self.safe:
                    final = self._settle(sub, final, state)
                got = self._play(layout, at, state, final)
                if got:
                    self.resolved += 1
                    return got
            return super().lays(state)
        if self.tail_deck and not inside and len(state.held) + state.opponent_cards <= 3 \
                and state.opponent_cards:
            self.tails += 1
            return decision.action_values(state, self.tail, belief.deck(state, state.opponent_cards))
        return super().lays(state)
