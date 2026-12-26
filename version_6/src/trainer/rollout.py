"""
What a lay cost, sampled (DESIGN.md §4.6b item 4, M18's one new mechanism).

**A lay inside the window has no price** (§4.6): the head publishes a mixture, and a mixture says
what the model would do and not what each alternative was worth. So the cost of a deviation is
estimated: the opponent's hidden cards are drawn from the model's own belief, the hero lays the
card being priced, both seats finish the hand as the model would, and the hand's outcome is read
in both units -- the point differential it ended on, and `W` at the board it left.

**One mechanism for every lay that is a decision, the tail included.** Past the window the model
prices lays exactly, but under `W` that price reads the board the *play* leaves and stops before
the shows, while a rollout plays the hand out. Two readings of one decision in two different
quantities would rank the same cards differently for reasons that are not the cards, so a review
samples throughout and states its error.

**The opponent is drawn from the belief the model's own discard was priced against**:
`discard.keep_belief` over the opponent's keep, from the opponent seat's policy tables, with the
hero's six and the starter removed -- then conditioned on the play: the ranks the opponent has
laid must be in the keep, and what remains must clear the floor its passes proved. Its throw is
drawn uniformly from what is left, which the play cannot see and only the crib reads.

**And weighted by how likely the opponent was to lay what it laid** -- Bayes on the play, with
the opponent playing the model it is (`opponent`, the field the person faces). Without it, a
keep the model's opponent would have led something else from was drawn as often as one it leads
this card from, and the review priced the hero against hands the play had all but ruled out: on
self-play that alone produced most of the "model gaps", lays reading two points better than the
model's own card that fell to noise or flipped sign once the worlds were weighted (DESIGN.md
§4.6b). Inside the window the head's mixture is keyed by the opponent's held ranks and the public
history only, so its factor is one number a rank class and goes into the class's mass; past the
window the tail's price also reads what the opponent threw, so its factor is taken world by world
by acceptance, which draws from the same posterior without weights.

**Paired, because a cost is a difference.** Every alternative is played out against the same
worlds with the same streams, so deal luck cancels inside each difference and the standard error
is the error of the difference -- which is what the reportable rule tests (version_3's
`regret - 2 se`, carried in `Review.reportable`).

**An opponent the belief cannot describe is a typed failure, not a uniform draw** (version_5
§13.9). Against play the model's tables give no weight to, every candidate keep is ruled out;
drawing uniformly instead would price a different game and flatter whatever beats a random
opponent. `Inconsistent` is raised and the advisor declines to price the lay.
"""
from dataclasses import dataclass

import numpy as np

from version_6.src.bot.serving import Mixture, pone_side
from version_6.src.bot.solved import Solved
from version_6.src.jit import indexing
from version_6.src.jit.cards import rank_of
from version_6.src.model import discard
from version_6.src.rules.cards import ranks_in
from version_6.src.rules.hand import Deal, Hand
from version_6.src.rules.play import Play
from version_6.src.rules.seats import SEAT_SLOTS, Seat, slot_of
from version_6.src.state.solver import SolverState

#: worlds a lay is priced over. version_5 used 200 shared continuations a lay
WORLDS = 200
#: worlds a lay is re-priced over when it reads cheaper than the model's own card (`Advisor.lay`)
RECHECK = 3000

#: draws a world may take before the belief is declared unable to produce one
_TRIES = 200


class Inconsistent(ValueError):
    """The belief gives no weight to any keep the opponent's play so far allows."""


class Worlds:
    """
    The opponent's hidden cards, drawn from `rung`'s belief, conditioned on the play and weighted
    by the chance `opponent` (default `rung`) had of making the lays it made.

    `draw` returns `(held, thrown)`: the cards the opponent still holds and the two it threw.
    """

    def __init__(self, state, rung: Solved, opponent=None):
        size = state.size
        self.state, self.size = state, size
        self.opponent = rung if opponent is None else opponent
        mine = slot_of(state.seat)
        theirs_slot = 1 - mine
        self.theirs_slot = theirs_slot
        six = tuple(state.kept) + tuple(state.thrown)
        weights = discard.keep_belief(size, six + (state.starter,), size.kept,
                                      tables=rung.got.tables[theirs_slot])
        laid = [card for (slot, _, _), card in zip(state.public, state.gone)
                if slot == theirs_slot]
        self.laid = tuple(laid)
        floor = state.opponent_floor
        self.pool = tuple(state.unseen())
        by_rank = {}
        for card in self.pool:
            by_rank.setdefault(int(rank_of(card, size.suits)), []).append(card)
        self.by_rank = by_rank
        laid_ranks = sorted(int(rank_of(card, size.suits)) for card in laid)
        classes, mass = [], []
        for at, holding in enumerate(indexing.holdings(size, indexing.PEGGING, size.kept)):
            if holding is None or weights[at] <= 0.0:
                continue
            rest = list(ranks_in(holding, size))
            try:
                for rank in laid_ranks:
                    rest.remove(rank)
            except ValueError:
                continue
            if len(rest) != state.opponent_cards:
                continue
            if any(size.value(rank) <= floor for rank in rest):
                continue
            if any(rest.count(rank) > len(by_rank.get(rank, ())) for rank in set(rest)):
                continue
            classes.append(tuple(rest))
            mass.append(float(weights[at]))
        if not classes:
            raise Inconsistent(f'no keep the belief allows is consistent with the opponent laying '
                               f'{self.laid} and passing below {floor}')
        self.tail = False
        if self.laid:
            mass = [one * self._chance(*self._stand_in(rest), head=True)
                    for one, rest in zip(mass, classes)]
        total = sum(mass)
        if not total > 0.0:
            raise Inconsistent(f'the opponent could not have laid {self.laid} from any keep the '
                               'belief allows, playing the model')
        keep = [at for at, one in enumerate(mass) if one > 0.0]
        self.classes = [classes[at] for at in keep]
        self.mass = np.array([mass[at] for at in keep]) / total

    def _stand_in(self, ranks) -> tuple:
        """Cards for a rank class and a throw beside them, for the factor the suits cannot move."""
        held, taken = [], set()
        for rank in ranks:
            card = next(one for one in self.by_rank[rank] if one not in taken)
            taken.add(card)
            held.append(card)
        left = [card for card in self.pool if card not in taken]
        return tuple(held), tuple(left[:self.size.thrown])

    def _chance(self, held, thrown, head: bool) -> float:
        """
        The chance `opponent` laid each card it laid, holding `held` and having thrown `thrown`:
        over its lays inside the window where `head`, and past it otherwise.

        Its play is replayed from the hand's start with the hero's real keep, which the projection
        hides from it. A holding the model has no answer for is one it never plays from.
        """
        state, me, theirs = self.state, slot_of(self.state.seat), self.theirs_slot
        kept, thrown_by = [None, None], [None, None]
        kept[me], thrown_by[me] = tuple(state.kept), tuple(state.thrown)
        kept[theirs], thrown_by[theirs] = tuple(held) + self.laid, tuple(thrown)
        play = Play(kept[0], kept[1], self.size)
        suits, chance = self.size.suits, 1.0
        for (slot, _, _), card in zip(state.public, state.gone):
            if slot == theirs:
                seen = SolverState.of(play, kept, thrown_by, state.starter,
                                      tuple(state.scores)).project(SEAT_SLOTS[slot])
                try:
                    published = self.opponent.lays(seen)
                except ValueError:
                    return 0.0
                mixed = isinstance(published, Mixture)
                self.tail = self.tail or not mixed
                if mixed == head:
                    rank = rank_of(int(card), suits)
                    served = self.opponent.serve(published, seen)
                    chance *= sum(float(one) for lay, one in served.items()
                                  if rank_of(int(lay), suits) == rank)
                    if chance <= 0.0:
                        return 0.0
            play.lay(int(card))
        return chance

    def draw(self, rng) -> tuple:
        for _ in range(_TRIES):
            ranks = self.classes[int(rng.choice(len(self.classes), p=self.mass))]
            held, taken = [], set()
            for rank in ranks:
                free = [card for card in self.by_rank[rank] if card not in taken]
                card = free[int(rng.integers(len(free)))]
                taken.add(card)
                held.append(card)
            left = [card for card in self.pool if card not in taken]
            if len(left) < self.size.thrown:
                continue
            thrown = tuple(int(left[i]) for i in rng.choice(len(left), self.size.thrown,
                                                              replace=False))
            if self.tail and not rng.random() < self._chance(held, thrown, head=False):
                continue
            return tuple(held), thrown
        raise Inconsistent('the belief could not produce a world in '
                           f'{_TRIES} draws')


#: worlds drawn to read a posterior that a tail factor reweights by acceptance (`posterior`)
DRAWS = 2000


@dataclass(frozen=True, slots=True)
class Posterior:
    """
    What the model believes the opponent still holds, as a person can read it: the chance of at
    least one card of each rank, and the likeliest rank combinations. **The posterior that priced
    the review** -- `Worlds`, the keep the opponent's discard was priced to make with Bayes on its
    lays -- so it explains the prices beside it rather than restating a prior.

    `holds` is how many cards the opponent has left; `ranks[r]` the chance it holds at least one of
    rank `r`; `likely` the `(ranks, chance)` combinations, likeliest first. `declined` says why there
    is no belief, where the opponent's play is one the model gives no weight to.
    """

    holds: int
    ranks: tuple = ()
    likely: tuple = ()
    declined: str = ''


def posterior(state, rung: Solved, opponent=None, top: int = 8, seed: int = 0) -> Posterior:
    """
    `state`'s seat's belief about the opponent's unseen cards (`Posterior`).

    Exact over rank classes where the opponent has laid only inside the window; past it a lay is
    weighed by acceptance (`Worlds.draw`), so the belief is read off `DRAWS` drawn worlds instead.
    """
    holds = state.opponent_cards
    if not holds:
        return Posterior(0)
    try:
        worlds = Worlds(state, rung, opponent)
    except Inconsistent as why:
        return Posterior(holds, declined=str(why))
    mass: dict = {}
    if worlds.tail:
        rng = np.random.default_rng(seed)
        try:
            for _ in range(DRAWS):
                held, _ = worlds.draw(rng)
                key = tuple(sorted(int(rank_of(card, state.size.suits)) for card in held))
                mass[key] = mass.get(key, 0.0) + 1.0 / DRAWS
        except Inconsistent as why:
            return Posterior(holds, declined=str(why))
    else:
        for ranks, weight in zip(worlds.classes, worlds.mass):
            key = tuple(sorted(ranks))
            mass[key] = mass.get(key, 0.0) + float(weight)
    total = sum(mass.values())
    ranks = tuple(sum(weight for key, weight in mass.items() if rank in key) / total
                  for rank in range(state.size.ranks))
    likely = tuple((key, weight / total) for key, weight in
                   sorted(mass.items(), key=lambda kv: (-kv[1], kv[0]))[:top])
    return Posterior(holds, ranks, likely)


def play_out(state, card: int, held, thrown, runner: Solved, table=None) -> tuple:
    """
    One world's hand, from `state` with `card` laid, as `(pone points minus dealer's, pone's W)`.

    The hand is rebuilt from the deal: both seats' six, both throws, the starter and every lay
    already made, replayed through the rules so the play stands exactly where the hero saw it.
    The hero lays `card` and then both seats are `runner` -- the model finishing the hand as it
    would play it, so the cost is of one deviation and not of a different player.

    **In points the hand is played from nil-nil, whatever the board.** Points are the EV model's
    unit, and the EV model reads no board, so its price of a card is the whole hand's differential.
    Played at the real board, a hand that reaches the target stops there, and the opponent's show
    and crib that were never counted land in the differential: a pone on 110 whose run took the show
    past 121 read 5.17 points better than the model's pair, which at 0-0 and at 60-56 is 0.35 worse
    (DESIGN.md §4.6b). With a `table` the board is real, since `W` is about reaching it.
    """
    size, seat = state.size, state.seat
    board = tuple(state.scores) if table is not None else (0, 0)
    mine = tuple(state.kept) + tuple(state.thrown)
    laid = tuple(int(c) for (slot, _, _), c in zip(state.public, state.gone)
                 if slot != slot_of(seat))
    theirs = laid + tuple(held) + tuple(thrown)
    pone, dealer = (mine, theirs) if seat is Seat.PONE else (theirs, mine)
    hand = Hand(Deal(tuple(pone), tuple(dealer)), size, board=board)
    throws = {seat: tuple(state.thrown), seat.other: tuple(thrown)}
    for one in SEAT_SLOTS:
        hand.discard(one, throws[one])
    hand.turn_starter(state.starter)
    for laid in state.gone:
        hand.lay(int(laid))
    if hand.play.turn is not seat:
        raise Inconsistent('the replayed play does not stand where the hero saw it')
    kept = tuple(hand.kept(one) for one in SEAT_SLOTS)
    order = tuple(throws[one] for one in SEAT_SLOTS)
    hand.lay(int(card))
    while not hand.play.spent:
        who = hand.play.turn
        seen = SolverState.of(hand.play, kept, order, state.starter, board).project(who)
        hand.lay(int(runner.choose(seen)))
    got = hand.resolve()
    points = float(got['pone'] - got['dealer'])
    if table is None:
        return points, float('nan')
    if got['winner'] is not None:
        return points, 1.0 if got['winner'] is Seat.PONE else 0.0
    high = table.shape[0] - 1
    return points, float(table[min(got['pone'], high), min(got['dealer'], high)])


def values(state, rung: Solved, worlds: int = WORLDS, seed: int = 0, table=None,
           cards=None, opponent=None) -> dict:
    """
    `{card: array over worlds}` of each legal lay's outcome **to the seat laying it**, in `rung`'s
    unit: points where `table` is `None`, `W` otherwise. Paired across cards by construction.
    `cards` limits it to those lays, for a recheck that needs two of them and not all four.
    `opponent` is who laid the opponent's cards so far (`Worlds`), `rung` where it is not named.
    """
    runner = Solved(rung.got, layout=rung.head.layout, name=rung.name, prior=rung.prior)
    drawn = Worlds(state, rung, opponent)
    rng = np.random.default_rng(seed)
    held = [drawn.draw(rng) for _ in range(worlds)]
    out = {}
    for card in (state.legal() if cards is None else cards):
        got = np.empty(worlds)
        for at, (theirs, thrown) in enumerate(held):
            runner.reseed(seed * 1_000_003 + at)
            points, win = play_out(state, card, theirs, thrown, runner, table)
            got[at] = (pone_side(points, state.seat) if table is None
                       else win if state.seat is Seat.PONE else 1.0 - win)
        out[int(card)] = got
    return out


#: weights this close to the heaviest are a tie: a row the solve left uniform, or a seat the
#: mixture is indifferent over, where no card is the one the model "would most often lay"
TIE = 1e-3


def preferred(rung: Solved, state, samples: dict = None, chosen=None) -> int:
    """
    The card `rung` would most often lay at `state`: its mixture's heaviest rank inside the
    window, its highest price past it.

    **The mode, not the mixture's value, is the reference.** Measured from the mixture's own
    value, the bot's play is free by construction whatever it does; from the mode, a seat that
    mixes in a card worth less -- weight an average strategy keeps on actions regret matching
    tried and dropped -- is charged for it, which is a real disagreement and worth seeing.

    **By rank, because the play reads no suit.** Two fives are one action: the head publishes one
    of them, and laying the other is laying what the model would. So weights are summed by rank,
    and where `chosen` is of the winning rank it is the card returned.

    **A tie is not a preference.** Where the heaviest ranks are within `TIE` -- a 50/50 the solve
    never moved off -- picking the lowest card named an arbitrary reference and charged its
    rival in full (a seven for fifteen, priced 2.73 worse than a five it beats). Among the tied
    ranks only, the one the `samples` favour is taken: a maximum over a set the model itself
    could not separate, which is a small bias confined to where the model has no answer.
    """
    published = rung.lays(state)
    suits = state.size.suits
    read = {}
    mixed = isinstance(published, Mixture)
    for card, value in published.items():
        rank = int(rank_of(int(card), suits))
        if mixed:
            read[rank] = read.get(rank, 0.0) + float(value)
        else:
            read[rank] = max(read.get(rank, -np.inf), pone_side(float(value), state.seat))
    top = max(read.values())
    tied = sorted(rank for rank, weight in read.items() if weight >= top - TIE)
    card_of = {}
    for card in sorted(int(one) for one in state.legal()):
        card_of.setdefault(int(rank_of(card, suits)), card)
    if chosen is not None:
        card_of[int(rank_of(int(chosen), suits))] = int(chosen)
    best = tied[0]
    if len(tied) > 1 and samples is not None:
        best = max(tied, key=lambda rank: (float(np.mean(samples[card_of[rank]])), -rank))
    return card_of[best]


def costs(samples: dict, reference=None) -> tuple:
    """
    `(reference, {card: (cost, standard error)})` from paired samples: each cost is the mean of
    the paired difference against `reference`, **signed**.

    **The reference is the model's own card, not the sample maximum.** Over noisy means the
    maximum is biased upwards -- the card that drew the luckiest worlds wins -- so measuring every
    alternative from it charges near-ties as costs and charges the bot for its own play: 0.247 a
    hand against itself, before this (DESIGN.md §4.6b). From a fixed card each difference is
    unbiased, and a negative one -- the worlds preferring another card to the model's -- is kept,
    because clipping it at zero is the same bias by another route. `None` falls back to the
    highest mean, for samples with no model to name a card.
    """
    if reference is None:
        reference = max(samples, key=lambda card: (float(np.mean(samples[card])), -card))
    out = {}
    for card, got in samples.items():
        diff = samples[reference] - got
        n = len(diff)
        error = float(np.std(diff, ddof=1) / np.sqrt(n)) if n > 1 and card != reference else 0.0
        out[card] = (float(np.mean(diff)), error)
    return reference, out
