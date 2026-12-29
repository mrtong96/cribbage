"""
The fitted model, served (DESIGN.md §4.6, M14).

Three decisions a hand, and the model answers them in two different currencies:

  * the **discard** is fifteen splits priced off the solved play, which is `discard.split_values`
    and is a value per action like any other rung's (§4.3k);
  * a **lay inside the window** is the head's own mixture, published as a `Mixture` because that
    is what the solve produced and no price of it survives the round trip (§4.6);
  * a **lay past the window** is the ply-6 model under this seat's belief, priced by
    `decision.action_values`, because the window ends at ply five and three of a hand's eight lays
    are past it (§4.1a).

**Priced per decision and not cached, which is a property of the belief rather than a shortcut.**
`decision.Policy` keys on the position and the belief's *name*, and a deck belief is named by the
pool it drew from -- so two deals share an entry only where they leave the same cards unseen.
Measured over eight pairs at `CRAMPED`: 0 hits in 144 decisions, and none on the mirror arm
either, because two bots drawing from one mixture diverge on the first lay they disagree about. A
cache that cannot hit is an unbounded dict, so the tail prices directly and `Policy` stays what it
is for -- a solver whose belief is stated over classes and whose name is therefore coarse.

**The belief past the window is the model's own posterior** (`REACH`, `Solved.reach`): the keep
the opponent's discard was priced to make, then Bayes on its lays through the head. It is what the
solve's own tail chooses against -- `jit/sweep.resolve_21` reads the one-card seat's reach -- so
the served bot now plays the tail its discard was priced for. The deck prior it replaced, uniform
over the unseen and narrowed by a go, lost **5.96 Elo** to it head to head over 20,000 pairs
(DESIGN.md §4.6b), the gap §2.3 had measured at 5.4 in version_5. `DECK` keeps it, as `+deck`,
for the measurements that need the old player.

**Both readings, chosen by what the artifact carries.** A model solved under an objective prices
its splits with `discard.value_under` and reads its tail under the same table; one solved without
an objective uses `value_of` and the differential. The spread the first needs travels in the file
(`model/fitted.py`) and the second has none. There is one `throws` and one `lays` either way,
because the objective is an argument to the pricing and not a second path through it (§4.3).

**The table a served model reads is indexed by the absolute board, and only the solver's is not.**
`discard.value_under` walks from `state.scores` and `ply6.below_under` stops at the target, so
both index `W` at the scores themselves -- which means **one table serves every board**, and what
is per-board is the model rather than the objective. The window-relative table §4.3b describes is
the boundary's, and the two coincide only at nil-nil.
"""
import numpy as np

from version_6.src.bot.serving import SHARP, Bot, Mixture, pone_side
from version_6.src.jit import indexing
from version_6.src.jit.cards import rank_of
from version_6.src.model import belief, decision, discard, fitted, ply6, removal, window
from version_6.src.rules.seats import slot_of

#: how many cards may remain for the ply-6 model to answer. Past three the opponent has choices of
#: its own and `below` refuses, which is the window's business and not the tail's
TAIL = 3

#: what the tail believes the opponent holds: `DECK` is §4.2's uniform prior and `REACH` is the
#: posterior the model's own discard and head imply (`reach`, §4.6b)
DECK, REACH = 'deck', 'reach'
#: keep priors a seat holds before starting again: one a hand seen, and a review sees many
_PRIORS = 512


class Solved(Bot):
    """One fitted model, playing: a priced discard and the head's own mixture inside the window."""

    __slots__ = ('got', 'head', 'room', 'tail', 'prior', 'kept')

    def __init__(self, got: fitted.Fitted, layout=None, name: str = None, seed: int = 0,
                 temperature: float = SHARP, prior: str = REACH):
        """
        `layout` is shared rather than built where a caller fields two bots over one enumeration.

        **The name comes from the artifact** unless a caller overrides it, so a rung carries the
        name of the run that made it rather than the name of whoever loaded it (§9.7). A `DECK`
        tail is a different player of the same artifact and says so in its name, `+deck`, so a
        duel cache cannot serve one's games as the shipped player's.
        """
        if prior not in (DECK, REACH):
            raise ValueError(f'{prior!r} is not a tail prior: {DECK!r} or {REACH!r}')
        if name is None:
            name = got.name if prior == REACH else f'{got.name}+{prior}'
        super().__init__(name, seed=seed, temperature=temperature)
        self.got = got
        self.prior = prior
        self.kept = {}
        self.head = fitted.Mounted(got, layout)
        self.room = discard.counting_room(got.size)
        #: **the tail reads the same objective the discard does**, or neither does. A board model
        #: whose three lays past the window were still ranked on points would play to a board it
        #: was not trying to reach, which is §4.3a's complaint one ply lower down
        self.tail = ply6.below if got.table is None else ply6.below_under(got.table)

    def throws(self, state) -> dict:
        """
        What each throw is worth, priced off the solved play against the opponent's own tables.

        **A hero prices its opponent**, so the tables read here are the other seat's: the pone
        reads the dealer's and the dealer reads the pone's, which is what §4.3k means by each seat
        having its own policy. Keyed by the throw alone because six cards and a throw fix the keep.
        """
        seat = slot_of(state.seat)
        canon, onto = discard.suit_canonical(state.kept, self.got.size)
        back = {mine: card for card, mine in onto.items()}
        got = discard.split_values(self.got.size, canon, seat, self.got.pairs, self.got.axes,
                                   room=self.room, tables=self.got.tables[1 - seat],
                                   spread=self.got.spread, table=self.got.table,
                                   board=tuple(state.scores))
        return {tuple(sorted(back[card] for card in throw)): pone_side(value, state.seat)
                for (_, throw), value in got.items()}

    def expected(self, cards, seat, throw) -> dict:
        """
        What this model expected one throw to pay, as the four terms it priced the throw from.

        **Not a serving method, and it takes cards rather than a state for that reason.** A
        measurement asks about a hand that has already been played, by which time the state the
        throw was chosen from is gone. It reads no more than `throws` does -- this seat's own six
        cards -- so what a served policy must never see, this still cannot see.

        The four keep §4.3's orientations: `pegging` is this seat's differential, each show is
        points to whoever counts them, and `crib` is unsigned because whose it is, is the seat's
        business. How they combine is `discard.value_of` and is not restated here;
        `tests/bot/test_solved.py` pins the combination against `throws` instead.

        **Heels is not among them and no fifth term stands in for it.** The model prices from the
        board the hand stands at *after* the cut (§4.3j), so the dealer's two for a jack is
        outside what it claims rather than something it got wrong, and `ladder/audit.py` carries
        it as a row of its own.
        """
        slot = slot_of(seat)
        #: the suit class, as `throws` prices it, so the terms add up to what was served
        canon, onto = discard.suit_canonical(tuple(int(card) for card in cards), self.got.size)
        got = discard.terms_for(self.got.size, canon, slot, self.got.pairs, self.got.axes,
                                room=self.room, tables=self.got.tables[1 - slot])
        if any(int(one) not in onto for one in throw):
            raise ValueError(f'{tuple(throw)} is not a throw from {tuple(cards)}: this model was '
                             'never asked to price it')
        want = tuple(sorted(onto[int(one)] for one in throw))
        for one in got:
            if tuple(sorted(int(card) for card in one.throw)) == want:
                return {'pegging': float(one.pegging), 'own_show': one.mean('own_show'),
                        'their_show': one.mean('their_show'), 'crib': one.mean('crib')}
        raise ValueError(f'{want} is not a throw from {tuple(cards)}: this model was never asked '
                         'to price it')

    def lays(self, state) -> dict:
        """
        The head's mixture where the window reaches, and the ply-6 model's prices where it does not.

        The fall-through is the window ending and nothing else. A holding the support never
        admitted would fall through here too, and past five plies that is the tail's case anyway;
        **inside the window it has no answer at all**, so it raises rather than inventing one,
        which is a claim the suite checks rather than a hope.
        """
        weights = self.head.weights(state)
        if weights:
            return Mixture(weights)
        left = len(state.held) + state.opponent_cards
        if left > TAIL:
            raise ValueError(f'{left} cards remain and the head has no mixture here: this seat is '
                             'inside the window and no model answers for it')
        holds = state.opponent_cards
        return decision.action_values(state, self.tail,
                                      self.reach(state) if self.prior == REACH and holds
                                      else belief.deck(state, holds))

    def reach(self, state) -> belief.Belief:
        """
        What the opponent still holds, as the model's own play implies: §4.2's replacement.

        **The keep the opponent's discard was priced to make, then Bayes on its lays.** The prior
        over its four is `discard.keep_belief` from the opponent seat's tables with this seat's six
        and the starter removed -- the same prior the discard was priced against. A keep survives
        if it contains the ranks laid and its rest clears the floor its passes proved and the pool
        can still deal; it is then weighted by the chance the head, holding what that keep held at
        each lay, would have laid the rank it laid. `trainer/rollout.Worlds` draws its worlds from
        the same posterior; this is it read exactly, as classes, which is all the tail needs.

        **A lay the head had no say over is uninformative rather than impossible**, because past
        the window the opponent's lay was the tail's and a posterior built on it would be circular.
        At the one tail decision the belief matters for -- two cards against one -- every lay the
        opponent made was inside the window, so this changes nothing there.

        **And it falls back to the deck** where nothing survives, which is an opponent playing in
        a way the model gives no weight to. A human can, and the tail should still answer.
        """
        mass = self._mass(state)
        if not mass:
            return belief.deck(state, state.opponent_cards)
        seen = tuple(state.kept) + tuple(state.thrown) + (state.starter,)
        return belief.of_ranks(state, mass, ('reach', tuple(state.public), state.seat,
                                             state.opponent_floor, seen))

    def _mass(self, state, upto: int = None) -> dict:
        """
        `reach`'s posterior before it is normalised: `{rest of a keep: prior x the head's chance
        of every lay the opponent made}`. Its sum is the chance the opponent, playing this model,
        made the lays it made -- which is the opponent's half of `line`.

        `upto` reads the hand as it stood after its first `upto` lays: only those lays, and only
        the gos they showed (`_floor_through`) -- not a go after the last of them, which the state's
        own floors already hold. What the opponent laid later is put back among the cards this
        seat cannot see.
        """
        size, suits = state.size, state.size.suits
        theirs = 1 - slot_of(state.seat)
        seen = tuple(state.kept) + tuple(state.thrown) + (state.starter,)
        prior = self._prior(seen, theirs)
        floor = (state.opponent_floor if upto is None
                 else _floor_through(size, state.public, theirs, upto))
        upto = len(state.public) if upto is None else upto
        lays = [(at, rank, onto) for at, (slot, rank, onto) in enumerate(state.public[:upto])
                if slot == theirs]
        later = [card for (slot, _, _), card in zip(state.public[upto:], state.gone[upto:])
                 if slot == theirs]
        #: every keep at once, as rank counts: what is left once the laid ranks come out must be
        #: whole, the right size, clear of the floor, and dealable from what this seat cannot see
        rest = removal.counts(size, size.kept) - np.bincount(
            [rank for _, rank, _ in lays], minlength=size.ranks)
        left = np.bincount([int(rank_of(card, suits)) for card in state.unseen() + tuple(later)],
                           minlength=size.ranks)
        low = np.array([size.value(rank) <= floor for rank in range(size.ranks)])
        alive = ((prior > 0.0) & (rest >= 0).all(axis=1)
                 & (rest.sum(axis=1) == size.kept - len(lays))
                 & (rest[:, low] == 0).all(axis=1) & (rest <= left).all(axis=1))
        ranks = np.arange(size.ranks)
        mass = {}
        for at in np.flatnonzero(alive):
            held = tuple(int(rank) for rank in np.repeat(ranks, rest[at]))
            weight = float(prior[at]) * self._chance(state.public, lays, held, theirs)
            if weight > 0.0:
                mass[held] = mass.get(held, 0.0) + weight
        return mass

    def line(self, state) -> float:
        """
        **How often the model's own play reaches this decision**: the chance that two seats both
        playing this model arrive here with this seat holding what it holds -- this seat's own
        reach (`own`) times the opponent's (`_mass`, summed over every keep it could hold). It is
        the decision's share of the model's play, so it is how well trained the head is here: the
        head is one CFR solve, and a decision its own play seldom reaches is one the solve seldom
        practised (DESIGN.md §4.6b, `runs/node-gaps.py`).

        **Both seats, because either can leave the trained lines**, and the audit separates by the
        product more cleanly than by own reach: above 1e-6 the mean local gap is 0.014 over 97.4%
        of play, where own reach's best tier (above 1e-4) is 0.022 over 96.1%; below 1e-8 it is
        about half a point.

        It only falls through a hand: every lay inside the window multiplies in the chance the
        head gave it, and past the window it is read as the window left it -- the opponent's later
        lays would still rule keeps out, but that is the deal being revealed, not the model's play,
        and the tail is an exact search that no training sets. So a review carries the window's
        tier to the hand's last lay. The opponent's factor is over what this
        seat can see, so it is the same number whether or not the opponent's cards are known.
        """
        own = self.own(state)
        if not own > 0.0:
            return 0.0
        upto = window.PLIES if len(state.public) >= window.PLIES else None
        return own * sum(self._mass(state, upto).values())

    def own(self, state) -> float:
        """
        This seat's own reach for its holding: the keep's prior -- how often this seat's tables
        arrive at the play holding that rank class -- times the head's probability of each lay
        this seat has made in the hand, from what it held then. `line`'s first factor.
        """
        size = self.got.size
        mine = slot_of(state.seat)
        keeps = np.asarray(self.got.tables[mine].keeps, dtype=np.float64)
        total = keeps.sum()
        if not total > 0.0:
            return 0.0
        reach = float(keeps[indexing.index_of(size, indexing.PEGGING, state.kept)] / total)
        held = [int(card) for card in state.kept]
        for at, ((slot, rank, onto), card) in enumerate(zip(state.public, state.gone)):
            if slot != mine:
                continue
            mixed = self.head.by_rank(state.public[:at], mine, onto, tuple(held))
            if mixed:
                ranks = {int(rank_of(one, size.suits)) for one in held}
                legal = {one: weight for one, weight in mixed.items()
                         if one in ranks and size.value(one) <= size.limit - onto}
                weight = sum(legal.values())
                reach *= legal.get(int(rank), 0.0) / weight if weight > 0.0 else 0.0
            held.remove(int(card))
        return reach

    def _prior(self, seen, theirs):
        """
        `discard.keep_belief` for the opponent seat, cached: it reads only what this seat has
        seen, which is fixed for a hand, while the tail asks at every late decision -- and a review
        replays the hand hundreds of times. Bounded, since a review's worlds see many hands.
        """
        key = (theirs, tuple(sorted(int(card) for card in seen)))
        got = self.kept.get(key)
        if got is None:
            if len(self.kept) >= _PRIORS:
                self.kept.clear()
            got = self.kept[key] = discard.keep_belief(self.got.size, seen, self.got.size.kept,
                                                       tables=self.got.tables[theirs])
        return got

    def _chance(self, public, lays, rest, theirs) -> float:
        """The head's chance of each opponent lay in `lays`, from a keep ending in `rest`."""
        size, suits = self.got.size, self.got.size.suits
        held = list(rest) + [rank for _, rank, _ in lays]
        chance = 1.0
        for at, rank, onto in lays:
            cards = _cards(held, suits)
            mixed = self.head.by_rank(public[:at], theirs, onto, cards)
            if mixed:
                room = size.limit - onto
                legal = {one: weight for one, weight in mixed.items()
                         if one in held and size.value(one) <= room}
                total = sum(legal.values())
                if total <= 0.0:
                    return 0.0
                chance *= legal.get(rank, 0.0) / total
                if chance <= 0.0:
                    return 0.0
            held.remove(rank)
        return chance


def _cards(ranks, suits) -> tuple:
    """Cards of these ranks, suits taken in turn -- the head reads ranks, so any will do."""
    out, used = [], {}
    for rank in ranks:
        suit = used.get(rank, 0)
        used[rank] = suit + 1
        out.append(rank * suits + suit)
    return tuple(out)


class Boarded(Bot):
    """
    One rung made of many models: board-aware where the loop has been, and the EV model elsewhere.

    **A board model answers for one board and a game moves between them** (§4.3r). The walk sweeps
    `s_h + s_v` downwards, so a hand only ever raises the total and every board a game reaches
    from here was trained before this one -- which is what makes a board-aware seat playable at
    all, and is the second thing that ordering buys after the DAG.

    **The fallback is the EV model and is named rather than silent.** A board the loop has not
    reached plays the policy the edge is measured against, so a gap in the field reads as "no gain
    claimed here" instead of as a crash, and `covers` is how a measurement states where the field
    was real.

    **It holds models and not paths**, as `Solved` does. A spread is 310 MiB at `STANDARD`
    (§4.3j), so residency over a long walk is a decision with a budget behind it and belongs to
    the caller that owns the run -- not to a bot deciding mid-hand that it is time to read a file.
    """

    __slots__ = ('held', 'blind')

    def __init__(self, held: dict, blind: Solved, name: str = None, seed: int = 0,
                 temperature: float = SHARP):
        super().__init__(blind.name if name is None else name, seed=seed,
                         temperature=temperature)
        self.held = {tuple(board): one for board, one in held.items()}
        self.blind = blind
        for board, one in self.held.items():
            if tuple(one.got.board) != board:
                raise ValueError(f'{one.name!r} was solved at {tuple(one.got.board)} and is '
                                 f'fielded at {board}: a board model answers for one board')
            if one.got.table is None:
                raise ValueError(f'{one.name!r} carries no objective and is fielded at {board} '
                                 'as a board model: it is the EV model under another name')

    def at(self, state) -> Solved:
        """Which model answers here: the one solved at this board, or the blind one."""
        return self.held.get(tuple(state.scores), self.blind)

    def covers(self) -> tuple:
        """The boards this field is board-aware at, which is what a measurement has to state."""
        return tuple(sorted(self.held))

    def throws(self, state) -> dict:
        """The board's own model, or the blind one where the walk has not been."""
        return self.at(state).throws(state)

    def lays(self, state) -> dict:
        """The same dispatch as `throws`, so one hand cannot be priced by two models."""
        return self.at(state).lays(state)


def _floor_through(size, public, slot: int, upto: int) -> int:
    """
    The largest card value `slot` was proven not to hold by the gos the first `upto` lays showed.

    Read off the record as `jit/play._close_if_over` makes a go: after a lay reaching `c` short of
    the limit, the next lay going onto `c` by the same seat means the other passed, and one going
    onto zero means the series reset because neither could answer -- every seat still holding cards
    declined at `c`. A go after the `upto`-th lay is not shown until a later lay, so it is not read.
    """
    floor, laid = 0, [0, 0]
    for at in range(upto - 1):
        seat, rank, onto = public[at]
        laid[seat] += 1
        reached = onto + size.value(rank)
        if reached >= size.limit:
            continue
        nxt, _, nxt_onto = public[at + 1]
        if nxt_onto == reached and nxt == seat:
            declined = (1 - seat,)
        elif nxt_onto == 0:
            declined = (1 - seat, seat)
        else:
            continue
        room = size.limit - reached
        if slot in declined and laid[slot] < size.kept and room < size.biggest:
            floor = max(floor, room)
    return floor
