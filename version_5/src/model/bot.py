"""
The EV model, served (DESIGN.md §5.2, §9.1, §6.1).

§5.2: **the EV model is not scaffolding.** It stands on the ladder in its own right and it is what
the board-aware model falls back to wherever the sweep has not reached, which is what makes a partial
sweep a product rather than a failure. This is that model assembled from the parts M8 to M11 built:
the discard prices fifteen splits off a solved head (§5.4), the play reads that head inside the
window and the tabular model past it (§5.5).

**Every bot plays a mixed strategy** (§9.1). Sampling from a distribution is the interface; a greedy
bot is the degenerate case where the distribution is a point mass, not a separate code path.
version_3's ladder took the argmax while its metric scored the mixed policy, so the rung and its
metric were two different objects -- there is no second path to a move here.

**Seeded and reproducible.** A stochastic bot that cannot replay a game is not debuggable, so the
stream is owned rather than global, and two bots in one game draw independently (§9.2).

**The seam is measured, not assumed** (§5.10). `Coverage` counts how many decisions the head
answered against how many went to the tail, because a bot that is solved in half its decisions and
tabular in the rest is neither model and has to be evaluated as itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from version_5.src.jit import dealing
from version_5.src.model import window
from version_5.src.model.discard import class_of, sign_of
from version_5.src.model.head import index_of_keep
from version_5.src.rules import hand as rules_hand
from version_5.src.rules.play import of_rank
from version_5.src.rules.seats import SEAT_SLOTS, Seat, slot_of
from version_5.src.rules.size import Size


@dataclass(slots=True)
class Coverage:
    """Where a served bot's decisions actually came from (§5.10)."""

    #: decisions the solved head answered
    solved: int = 0
    #: decisions past the window, answered by the frozen tabular model
    frozen: int = 0
    #: decisions with a single legal card, where no policy was consulted at all
    forced: int = 0
    #: discards priced through the crib basis
    discards: int = 0

    @property
    def decisions(self) -> int:
        return self.solved + self.frozen + self.forced

    @property
    def rate(self) -> float:
        """The fraction of *contested* lays the head answered -- §5.10's number."""
        contested = self.solved + self.frozen
        return self.solved / contested if contested else 0.0

    def __repr__(self) -> str:
        return (f'<coverage {self.rate:.1%} of {self.solved + self.frozen:,} contested lays '
                f'({self.forced:,} forced, {self.discards:,} discards)>')


class Served:
    """
    A solved head's **play**, without the head: what a stored policy is served through.

    `Bot` asks a head for four things -- `nodes`, `root`, `average()` and `iterations` -- and
    nothing else, so a round's stored strategy is enough to play from. That matters because a head
    costs about fourteen minutes to solve at the standard size, and a ladder, a trainer or a review
    wants to play a board it did not solve (§9, §12, §13).

    **One serving path, not two.** `Bot` takes this exactly where it takes a `Head`, so §9.1's rule
    -- that how a policy is served is part of the policy -- is not quietly broken by a second route
    into the same decision.
    """

    __slots__ = ('size', 'nodes', 'root', 'iterations', '_average')

    def __init__(self, size: Size, nodes, root: int, average, iterations: int = 0):
        self.size = size
        self.nodes = nodes
        self.root = root
        self.iterations = iterations
        self._average = average

    @classmethod
    def restored(cls, size: Size, arrays, plies: int = window.PLIES, built=None) -> 'Served':
        """
        From a round's stored arrays, as `at_board(policy=True)` wrote them.

        The window is rebuilt rather than stored, which is safe because `board_digest` carries
        `window.identity` -- a renumbered tree makes the round refuse before it is ever read here
        (§6.7), and `head.unpacked` checks the shapes as a second guard.

        `built` supplies `(nodes, root)` for a caller that already has them. **The window depends on
        `(size, plies)` and on nothing else**, so it is identical at every one of §4.3's 14,641
        boards, and `window.build` is not cached -- a ladder holding a band would otherwise enumerate
        42,545 nodes once per board and keep that many copies of a structure that never varies
        (§9.1, §11).
        """
        from version_5.src.model.head import unpacked

        if 'policy' not in arrays:
            raise KeyError('this round carries no play; it was solved without `policy=True`')
        nodes, root = window.build(size, plies) if built is None else built
        return cls(size, nodes, root,
                   unpacked(nodes, arrays['policy'], arrays['policy_offsets']),
                   int(arrays['scalars'][-1][8]) if arrays['scalars'].shape[1] > 8 else 0)

    def average(self) -> list:
        """The stored strategy, in the shape `Head.average` returns."""
        return self._average

    def __repr__(self) -> str:
        return (f'<served play over {len(self.nodes):,} nodes, '
                f'{self.iterations} head iterations>')


class Bot:
    """
    One player: a discard, a play, and one random stream behind both.

    Answers `discard(state)` and `choose(state)`, which is the whole of what `game.driver.play_game`
    and `rules.hand.play` ask of a policy (§6.1). Both take that seat's `PlayerState` and nothing
    else, so there is no path to the opponent's cards -- enforced by the type, not by review, and
    the same type at both decisions rather than one projection and one pair of loose fields.

    **This bot reads no board.** It holds one head, solved at one board or none, so `state.scores`
    is available to it and unused. A rung that blends by region (§9.1's `band-T`) is what reads it,
    and it does so by choosing the head this class then serves -- which is why the state arrives
    here rather than being unpacked at the call site.
    """

    __slots__ = ('size', 'discarder', 'head', 'frozen', 'temperature', 'coverage',
                 '_rng', '_nodes', '_root', '_average', '_rows')

    def __init__(self, size: Size, discarder, head, frozen,
                 seed: int | None = None, temperature: float = 0.0):
        """
        Args:
            discarder: a `discard.Discard` -- §5.4's fifteen candidates, priced.
            head: a solved `head.Head`. Its **average** strategy is served, never the iterate: the
                iterate oscillates and a bot reading it would play the swing rather than the solve.
            frozen: a `tabular.Tabular`, for the plies past the window (§5.5).
            temperature: 0 plays the mode, higher mixes. A parameter because §9.1 says how a policy
                is served is part of the policy, and a swept serving grid that cannot move the
                played card measures nothing.
        """
        self.size = size
        self.discarder = discarder
        self.head = head
        self.frozen = frozen
        self.temperature = float(temperature)
        self.coverage = Coverage()
        self._rng = np.random.default_rng(seed)

        self._nodes, self._root = head.nodes, head.root
        #: taken once. `average()` walks every node, and a bot asking per decision would rebuild the
        #: whole strategy eight times a hand for one row of it
        self._average = head.average()
        self._rows = {laid: index_of_keep(size, laid)
                      for laid in range(size.kept + 1)}

    def reseed(self, seed: int | None) -> 'Bot':
        """
        Restart this bot's stochastic stream, and return it so a caller can chain.

        **A ladder needs this because constructing a bot is expensive and reproducibility is not
        optional** (§9.1): a head is minutes to solve and megabytes to hold, so a run plays
        thousands of pairs with one bot object, and §9.2 asks each pair to be replayable. Resetting
        the stream is the cheap half of what building a fresh bot would buy.

        It does **not** reset `coverage`, which accumulates over a run on purpose -- §5.10's
        question is what fraction of a *run's* decisions the head answered.
        """
        self._rng = np.random.default_rng(seed)
        return self

    # --- event 0: the discard (§5.4) --------------------------------------------------------------

    def discard(self, state) -> tuple[int, ...]:
        """
        The two cards this seat throws, sampled from the values §5.4 prices.

        At temperature zero this is the best split and the enumeration order breaks a tie, which is
        a genuine indifference between two splits of one hand rather than the `tail`'s case of a
        model with no opinion.

        `state.starter` is `None` here by construction -- the cut is event 1 and this is event 0 --
        so nothing in this path can read a starter it has not been shown (§5.3, §5.4).
        """
        self.coverage.discards += 1
        ranked = self.discarder.rank(state.held, state.seat)
        values = np.array([candidate.value for candidate in ranked], dtype=np.float64)
        return ranked[self._pick(values)].throw

    # --- event 3: the play (§5.5) -----------------------------------------------------------------

    def choose(self, view) -> int:
        """
        The card this seat lays. The solved head inside the window, the frozen model past it.

        **One legal card is not a decision**, and counting it as one would inflate the seam's
        coverage with lays no policy chose -- §5.10 asks what fraction of the contested ones the
        head answered, so the forced ones are counted separately and excluded from that rate.

        The seat is `view.seat`; it used to arrive separately and had to agree with the projection,
        which is an invariant nothing checked.
        """
        legal = view.legal
        if not legal:
            raise ValueError('asked to lay with no legal card')
        if len(legal) == 1:
            self.coverage.forced += 1
            return legal[0]

        weights = self._in_window(view, legal)
        if weights is None:
            self.coverage.frozen += 1
            # the draw comes from this bot's stream, not the compiled global one -- which is the
            # same stream `dealing.shuffle` deals from, so a policy reaching for it would advance
            # the dealer and change the next hand (§9.2)
            if self.temperature > 0.0:
                return self.frozen.act(view, self.temperature, self._rng.random())

            # **`preferred`, not `act`, and this is §5.10's question answered wrongly until now.**
            # `act` returns the first maximum, resolving a tie by the order ranks are enumerated in;
            # `tail.Tail` -- which is what values these same plies inside the model -- enumerates
            # every tied card and averages. `preferred`'s own docstring measures the two diverging on
            # **31.6% of tail decisions, biased toward low ranks**, so a bot taking `act` plays a
            # continuation the model never valued.
            #
            # Measured at the corner: `W(120, 120)` read -0.0019 against the rules with `act` and
            # -0.0008 with this, so more than half of that board's entire bias was the served policy
            # disagreeing with the valued one. §6.1 records version_4 losing 7.3% of in-window
            # decisions to the same shape of mistake, one seam over.
            #
            # `temperature` above still goes through `act`: a softened bot is deliberately playing
            # something no model values (§9.1's serving grid), and mixing over ties is not what
            # softening means.
            best = self.frozen.preferred(view)
            return int(best[int(self._rng.integers(len(best)))]) if best else legal[0]

        # **Sampled, not maximised, and `temperature` does not reach here.** The head's average
        # strategy already *is* the distribution the solve produced, and `epsilon` is measured
        # against that mixture -- so a bot taking its argmax plays a policy the exploitability figure
        # does not describe. §9.1 names this as version_3's bug exactly: its ladder took the argmax
        # while its metric scored the mixed policy, and the rung and its metric were two objects.
        self.coverage.solved += 1
        return legal[int(dealing.draw_at(np.cumsum(weights), self._rng.random()))]

    def _in_window(self, view, legal) -> np.ndarray | None:
        """
        This view's weight on each legal card under the head's average strategy, or `None` past it.

        The node comes from `window.locate`, which replays the public record through the edges
        `build` made -- so what the bot serves and what the solver enumerated are the same states,
        found by the same code (§6.1). version_4 keyed its served head on the lay record *sorted*
        rather than in play order and lost 7.3% of in-window decisions to it, with nothing about the
        games looking wrong.

        **A go that follows the last lay is not in the record, so the node has to be settled here.**
        `locate` normalises a pass *before* each lay -- that is what its two-step loop is for -- but
        the node it returns is the one the final lay reached, and a seat that cannot answer the
        count has since passed. The record cannot show that, because a go is not a lay. So the same
        walk `locate` performs internally is performed once more against the seat actually being
        asked: `pass_to` when the series carried on, `reset_to` when a closing go sent the count back
        to zero, which `view.total` distinguishes exactly as the count laid onto does inside
        `locate`. Measured at the standard size, 3.0% of in-window decisions land on an unsettled
        node -- of those, a fifth settle onto a real node and the rest have left the window -- and
        before this they raised rather than falling through to the continuation.
        """
        at = window.locate(self._nodes, self._root, view.public)
        for _ in range(2):
            if at == window.BEYOND:
                return None
            node = self._nodes[at]
            if node.turn == slot_of(view.seat) and node.count == view.total:
                break
            at = node.reset_to if view.total == 0 and node.count != 0 else node.pass_to
        if at == window.BEYOND or self._nodes[at].leaf:
            return None
        node = self._nodes[at]
        if node.turn != slot_of(view.seat):
            raise ValueError(f'node {at} has seat {node.turn} to act, not {view.seat}')

        row = self._rows[len(node.laid[node.turn])].get(class_of(view.held, self.size))
        if row is None:
            return None
        strategy = self._average[at][row]

        # onto the cards actually in hand: the head mixes over *ranks*, and a seat holding two of a
        # rank has two ways to play it that the play cannot tell apart (§3.2 reads no suit)
        weights = np.zeros(len(legal), dtype=np.float64)
        for rank, weight in zip(node.acts, strategy):
            card = of_rank(legal, rank, self.size)
            if card is not None:
                weights[legal.index(card)] = weight
        if weights.sum() <= 0.0:
            return None
        return weights / weights.sum()

    def _pick(self, values: np.ndarray) -> int:
        """
        One index from **values**, at this bot's temperature and from this bot's own stream.

        `jit.dealing.draw_softmax_at` is the rule and this supplies the uniform, because §9.2 gives
        every bot its own stochastic stream and the compiled `draw_softmax` reaches for the dealer's.
        Writing the softmax out here instead would be the third copy of a thing §6.6 already records
        version_4 writing twice.
        """
        got = np.ascontiguousarray(values, dtype=np.float64)
        scratch = np.zeros(got.shape[0], dtype=np.float64)
        return int(dealing.draw_softmax_at(got, got.shape[0], self.temperature, scratch,
                                           self._rng.random()))

    def __repr__(self) -> str:
        return (f'<Bot at temperature {self.temperature:g}, '
                f'{self.head.iterations} head iterations, {self.coverage!r}>')


@dataclass(frozen=True, slots=True)
class Claim:
    """
    What the model says a hand is worth, beside what it scored. §7.4's two numbers.

    Points rather than win probability, which is the EV objective's form of the same check -- and
    §7.4 says it is worth building the instrument once because both objectives use it.
    """

    #: the mean of what the discard reported, over the hands measured
    reported: float
    #: the mean point differential those hands actually produced, through the rules
    scored: float
    hands: int
    #: the standard error of `scored`, so a gap can be read against the noise in it
    error: float
    coverage: Coverage = field(default_factory=Coverage)

    @property
    def gap(self) -> float:
        return self.reported - self.scored

    @property
    def agrees(self) -> bool:
        """Whether the gap is inside two standard errors of the measurement."""
        return abs(self.gap) <= 2.0 * self.error

    def __repr__(self) -> str:
        return (f'<reported {self.reported:+.3f}, scored {self.scored:+.3f} '
                f'+/- {2 * self.error:.3f} over {self.hands:,} hands: '
                f'{"agrees" if self.agrees else "DISAGREES"}>')


#: award reasons that belong to §5.3's event 3, the play. Everything else is a show, the crib or
#: heels, and the discard prices those four separately
PEGGING = ('fifteen', 'pair', 'run', 'limit', 'go', 'last card')


@dataclass(frozen=True, slots=True)
class Audit:
    """
    §7.4 for the EV objective, **term by term**.

    One aggregate number would say a model disagrees with itself without saying where, and §7.4's
    whole argument for the near-target regime is that a check which localises is worth more than one
    that composes. The discard prices four independent terms (§5.4), so the check reports four.

    **The villain's show is in neither side.** It is the one part of §5.4's differential the discard
    carries as a constant, so including it in what was scored but not in what was reported would
    make every term look wrong by the same 4.77. `Terms.villain` is where a caller puts it back.
    """

    terms: dict[str, Claim]
    total: Claim

    @property
    def agrees(self) -> bool:
        return self.total.agrees and all(claim.agrees for claim in self.terms.values())

    def __repr__(self) -> str:
        worst = max(self.terms.items(), key=lambda kv: abs(kv[1].gap))
        return (f'<audit over {self.total.hands:,} hands: total {self.total!r}, '
                f'worst term {worst[0]} {worst[1].gap:+.3f}>')


def _scored(played, seat: Seat) -> dict[str, float]:
    """What one hand actually paid this seat, bucketed the way the discard prices it."""
    got = {'hand': 0.0, 'crib': 0.0, 'heels': 0.0, 'play': 0.0}
    for award in played.awards:
        sign = 1.0 if award.seat is seat else -1.0
        if award.reason in PEGGING:
            got['play'] += sign * award.points        # a differential: both seats' pegs net out
        elif award.reason == 'heels':
            got['heels'] += sign * award.points
        elif award.reason == 'crib':
            got['crib'] += sign * award.points
        elif award.reason == 'show' and award.seat is seat:
            got['hand'] += award.points               # the villain's show is in neither side
    return got


def audit(hero, villain, size: Size, seat: Seat = Seat.DEALER, board=None,
          hands: int = 2000, seed: int = 0) -> Audit:
    """
    Play hands under the model's own strategies and compare what it claimed to what it scored.

    **The check version_4 arrived at late and should have had throughout** (§7.4): a disagreement is
    unambiguous, one of the two is wrong, and the rules decide which. `hero` is asked for its
    reported value at the discard and both bots then play the hand out.

    Defaults to a board far from the target on purpose. §5.3's sequence can be cut short by a
    crossing, and a hand that stopped mid-play scored fewer points than it was worth -- which is a
    real property of the game and not an error, but it is the endgame's business rather than the
    discard's. Measuring where nothing truncates is what makes a gap here attributable.
    """
    board = {s: 0 for s in SEAT_SLOTS} if board is None else dict(board)
    bots = {seat: hero, seat.other: villain}
    names = ('hand', 'crib', 'heels', 'play')
    said = {name: [] for name in names}
    paid = {name: [] for name in names}

    dealing.seed(seed)
    deck, into = dealing.fresh(size), np.zeros((2, size.dealt), dtype=np.int64)
    for _ in range(hands):
        deal = rules_hand.deal(size, deck, into)
        claimed = {}

        def discard(state, _claimed=claimed):
            who = state.seat
            throw = bots[who].discard(state)
            if who is seat:
                best = next(c for c in hero.discarder.rank(state.held, who)
                            if c.throw == tuple(throw))
                _claimed.update(hand=best.terms.hand, play=best.terms.play,
                                heels=best.terms.heels, crib=sign_of(who) * best.crib)
            return throw

        played = rules_hand.play(deal, board, size, discard,
                                lambda view: bots[view.seat].choose(view))
        if played.winner is not None:
            raise ValueError(
                f'a hand from {board} ended the game, so §5.3 was cut short and what it scored is '
                f'not what the discard priced. Audit from a board further out.')
        got = _scored(played, seat)
        for name in names:
            said[name].append(claimed[name])
            paid[name].append(got[name])

    def claim(a, b) -> Claim:
        spread = np.asarray(b, dtype=np.float64)
        return Claim(float(np.mean(a)), float(spread.mean()), len(spread),
                     float(spread.std(ddof=1) / np.sqrt(len(spread))), hero.coverage)

    terms = {name: claim(said[name], paid[name]) for name in names}
    whole = claim([sum(said[name][i] for name in names) for i in range(hands)],
                  [sum(paid[name][i] for name in names) for i in range(hands)])
    return Audit(terms, whole)
