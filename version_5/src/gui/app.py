"""
The windowed renderer (DESIGN.md §13.3), on tkinter -- stdlib, so it adds no dependency.

    python -m version_5.src.gui.app
    python -m version_5.src.gui.app --spectate --no-advice

Like `terminal.py` this is a view over `gui.session.Session` and contains no rules (§13.1). Every
question comes from the engine and every answer goes back to it unchanged.

**Threading, which is the reason this file is more than layout.** The driver owns the game loop and
calls back into a player for each decision, so a human player has to *block* -- and blocking
tkinter's main loop freezes the window. The game therefore runs on a worker thread and the human
blocks on a `Queue`. The worker never touches a widget: it posts closures back to the main thread,
which drains them from its own event loop. version_3 paid for this lesson and §13.3 records it.

**Hints stay off by default** (§13.3). The advice panel is one click away and the review after the
hand is always shown, because a trainer that paints the right answer beside every choice is a
copying exercise rather than practice.
"""
from __future__ import annotations

import argparse
import queue
import secrets
import threading
import weakref

from version_5.src.gui import assets as assetmod
from version_5.src.gui import human as humanmod
from version_5.src.gui.human import Human
from version_5.src.gui.phrasing import NAMES, bucket, describe, show_hand
from version_5.src.gui.session import Session
from version_5.src.ladder import rung as rungmod
from version_5.src.rules import cards as cardmod
from version_5.src.rules.seats import SEAT_SLOTS, Player, Seat, slot_of
from version_5.src.rules.size import STANDARD, Size
from version_5.src.gui.phrasing import _action
from version_5.src.trainer.review import WIN, Doubt, Review, totals

#: §13.4's buckets as colour. **Green is the default reading**: most decisions are fine, and an
#: interface that paints every move a warning colour teaches nothing.
COLOURS = {'fine': '#2e7d32', 'slight': '#ef6c00', 'clear error': '#c62828'}
BACKGROUND = '#12321f'
FELT = '#1b4332'
#: the border on a card selected for the crib
SELECTED = '#ffd24a'

#: how far a card on the pegging pile is raised or dropped to say whose it is. A flat row says
#: what was played and not who played it, and who played it is half of reading a peg
LIFT = 16
HIGH, LOW, MIDDLE = (0, LIFT * 2), (LIFT * 2, 0), (LIFT, LIFT)


#: every window that has not been closed. A host that owns the process -- a test, or a launcher
#: opening more than one -- needs to be able to let their workers go without hunting for them,
#: and a worker blocked on a prompt is exactly what a dropped reference does not release.
LIVE: weakref.WeakSet = weakref.WeakSet()


class Stopped(Exception):
    """The window went away while the worker was waiting to be answered."""


#: what `close` puts on the queue to unwedge a worker blocked on a prompt
CLOSED = object()


class Asking:
    """
    The bridge between the worker thread and the widgets.

    Called on the worker as `gui.human.Human`'s `ask`; posts the prompt to the main thread and
    then blocks on the queue until a click answers it. `Human` owns the validation, so a rejected
    answer comes straight back here as `last` and is shown rather than swallowed.

    **A blocked worker has to be able to be let go.** Closing the window mid-hand leaves this
    waiting on an answer that is never coming, holding the `App` and every Tk object in it -- and
    a `PhotoImage` finalised after its interpreter is gone aborts the process rather than raising.
    `CLOSED` unwinds it instead.
    """

    def __init__(self, app):
        self.app = app
        self.answers: queue.Queue = queue.Queue()

    def __call__(self, kind, state, last):
        self.app.post(lambda: self.app.prompt(kind, state, last))
        got = self.answers.get()
        if got is CLOSED:
            raise Stopped()
        return got

    def answer(self, value) -> None:
        self.answers.put(value)


class App:
    """One window: a table, a hand, and what the last hand cost."""

    def __init__(self, root, size: Size = STANDARD, advisor_for=None, seed: int | None = None,
                 spectate: bool = False, hints: bool = False, opponent=None, profile=None,
                 model: str = '', mode: str = None, images: bool = True):
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.root = root
        self.size = size
        self.advisor_for = advisor_for
        self.fixed_seed = seed
        self.opponent = opponent
        self.profile = profile
        self.model = model
        #: `play`, `drill` or `spectate`. A drill deals hands from nil-nil and never finishes a
        #: game (§13.3), so it is a different loop rather than a game with the scoring hidden
        self.mode = tk.StringVar(value=mode or ('spectate' if spectate else 'play'))
        #: the mode the worker is running, as a plain string. **A `StringVar` is a Tk object**, so
        #: reading it off the worker is the same violation as touching a widget there -- and it is
        #: one Tk catches at runtime rather than one that rots. Snapshotted by `start`
        self._mode = self.mode.get()
        #: which role the person drills. `alternate` is the whole game; pinning one drills half of
        #: it deliberately, which is what somebody working on their crib wants (§13.3)
        self.rotate = tk.StringVar(value='alternate')
        #: snapshotted for the same reason `_mode` is: a `StringVar` is a Tk object and the worker
        #: may not read one
        self._rotate = self.rotate.get()
        self.running = False
        self.session: Session | None = None
        self.seed: int | None = None

        self._queue: queue.Queue = queue.Queue()
        #: released by the continue button. A hand's show is the part a person reads, and without
        #: a gate the next deal lands on top of it before it can be
        self.gate: queue.Queue = queue.Queue()
        self.asking = Asking(self)
        #: `(card, count after it)` for the play in progress, so the pile is drawn as it happens
        #: rather than only when this seat is next asked something
        self.laid: list = []
        #: what each lay scored, parallel to `laid`, once the hand is over and it can be worked
        #: out. Empty while the hand is in flight
        self.pegs: list = []
        self.starter: int | None = None
        self.selected: list = []
        self.kind: str | None = None
        self.state = None
        #: whether a prompt is on screen waiting to be answered. **One answer per prompt**: the
        #: worker takes exactly one value off the queue, so a second click would be read as the
        #: answer to the *next* question and every decision after it would be off by one
        self.waiting = False
        self.labels: list = []
        # loaded here rather than by the caller, so an `App` is usable without a launcher knowing
        # that cards have pictures. Absent assets fall back to text (§13.3)
        self.images = self.small = self.tiny = None
        if images and assetmod.available(size):
            self.images = assetmod.CardImages(assetmod.HAND_HEIGHT, size)
            self.small = assetmod.CardImages(assetmod.PILE_HEIGHT, size)
            self.tiny = assetmod.CardImages(assetmod.SHOW_HEIGHT, size)

        self.hints = tk.BooleanVar(value=hints)
        self.role = tk.StringVar(value='')
        self.count = tk.StringVar(value='')
        self.status = tk.StringVar(value='press start')
        self.scoreline = tk.StringVar(value='')
        self.prompted = tk.StringVar(value='')

        LIVE.add(self)
        self._build()
        self.root.after(50, self._pump)

    # --- layout ------------------------------------------------------------------------------

    def _needs(self) -> int:
        """
        The height a hand needs on the table, from the decks that draw it.

        The play is the binding case, not the counting: while a hand is going the table carries
        the opponent's cards, the pile *and* your own hand at once, where the counting has
        replaced two of those with its three rows. Measured here so the pane can be given it
        rather than left to discover it is short.
        """
        pips = self.small.height if self.small else 104
        faces = self.images.height if self.images else 168
        return 28 + (pips + 8) + (pips + LIFT * 2 + 8) + 24 + 26 + (faces + 6) + 46

    def _build(self) -> None:
        tk, ttk = self.tk, self.ttk
        self.root.title('cribbage')
        self.root.configure(bg=BACKGROUND)

        top = tk.Frame(self.root, bg=BACKGROUND)
        top.pack(fill='x', padx=10, pady=(10, 4))
        tk.Label(top, textvariable=self.scoreline, bg=BACKGROUND, fg='white',
                 font=('TkDefaultFont', 16, 'bold')).pack(side='left')
        # named apart from `start`, which is the method it calls: one `self.start` would leave
        # the widget overwriting the handler and the button calling itself
        self.start_button = ttk.Button(top, text='start', command=self.start)
        self.start_button.pack(side='right')
        ttk.Checkbutton(top, text='hints', variable=self.hints).pack(side='right', padx=8)
        self.mode_box = ttk.Combobox(top, textvariable=self.mode, width=9, state='readonly',
                                     values=('play', 'drill', 'spectate'))
        self.mode_box.pack(side='right', padx=8)
        self.role_box = ttk.Combobox(top, textvariable=self.rotate, width=10, state='readonly',
                                     values=('alternate', 'always dealer', 'always pone'))
        self.role_box.pack(side='right', padx=4)

        # **the table and the log share the window on a sash the person can drag.** Packed, the
        # felt grows with the hand and squeezes the log down to a few unusable lines exactly when
        # there is most to read in it
        self.split = tk.PanedWindow(self.root, orient='vertical', sashwidth=8, sashrelief='raised',
                                    bg=BACKGROUND, bd=0)
        self.split.pack(fill='both', expand=True, padx=10, pady=4)
        # **the table gets what a hand needs before the log gets anything.** The panes were
        # sharing the window evenly, which left the table shorter than its own contents -- so the
        # row with weight was crushed to a few pixels and the buttons fell off the bottom. The
        # floor is computed from the decks rather than guessed, and the log is the pane that
        # gives; the sash is still there for anyone who wants to read more of it.
        self.felt = tk.Frame(self.split, bg=FELT)
        self.split.add(self.felt, stretch='always', minsize=self._needs())

        # **laid out on a grid, with a floor under every row.** Three layout bugs arrived through
        # `pack`, and they were all the same shape: what a row *gets* depended on what its children
        # happened to ask for and on what earlier rows had already taken, so a frame could collapse
        # to a few pixels while the row beside it expanded into the space. A grid row with a
        # `minsize` cannot -- the floor is stated here rather than inferred from the contents, and
        # only the row that should absorb slack carries any weight.
        # Only the pile takes slack; every other row is exactly its contents. The frames holding
        # cards are sized explicitly by `_show_backs` and `_draw_pile` rather than by what their
        # children happen to request, which is the part that failed -- and they collapse to
        # nothing when they hold nothing, so an empty row costs no height at all.
        self.felt.grid_rowconfigure(2, weight=1)
        self.felt.grid_columnconfigure(0, weight=1)

        # **which role you hold, said before the hand rather than after it.** In a drill every
        # hand starts from nil-nil, so the board cannot tell you and nothing else would
        tk.Label(self.felt, textvariable=self.role, bg=FELT, fg='#b7e4c7',
                 font=('TkDefaultFont', 12, 'bold')).grid(row=0, column=0, pady=(8, 2))
        self.theirs = tk.Frame(self.felt, bg=FELT)
        self.theirs.grid(row=1, column=0)
        self.pile = tk.Frame(self.felt, bg=FELT)
        self.pile.grid(row=2, column=0)
        tk.Label(self.felt, textvariable=self.count, bg=FELT, fg='white',
                 font=('TkFixedFont', 13)).grid(row=3, column=0)
        self.showing = tk.Frame(self.felt, bg=FELT)
        self.showing.grid(row=4, column=0, pady=2)
        tk.Label(self.felt, textvariable=self.prompted, bg=FELT, fg='#ffd24a',
                 font=('TkDefaultFont', 12)).grid(row=5, column=0, pady=2)
        self.hand = tk.Frame(self.felt, bg=FELT)
        self.hand.grid(row=6, column=0, pady=(2, 4))

        buttons = tk.Frame(self.felt, bg=FELT)
        buttons.grid(row=7, column=0, pady=(4, 8))
        self.confirm = ttk.Button(buttons, text='throw', command=self._confirm, state='disabled')
        self.confirm.pack(side='left', padx=4)
        self.continue_button = ttk.Button(buttons, text='continue', command=self._continue,
                                          state='disabled')
        self.continue_button.pack(side='left', padx=4)

        # a second way to get past a hand, for when the button is off screen anyway
        self.root.bind('<Return>', self._pressed)
        self.root.bind('<space>', self._pressed)

        lower = tk.Frame(self.split, bg=BACKGROUND)
        self.split.add(lower, stretch='never', minsize=90)
        tk.Label(lower, textvariable=self.status, bg=BACKGROUND, fg='#b7e4c7').pack(anchor='w')
        holder = tk.Frame(lower, bg=BACKGROUND)
        holder.pack(fill='both', expand=True)

        # **the mistakes, as a list you can walk back through.** A verdict without the position it
        # was made from leaves a learner with a number; selecting one puts the hand back on the
        # table as it stood (§12.2)
        left = tk.Frame(holder, bg=BACKGROUND)
        left.pack(side='left', fill='y', padx=(0, 6))
        tk.Label(left, text='mistakes', bg=BACKGROUND, fg='#b7e4c7').pack(anchor='w')
        self.mistakes = tk.Listbox(left, width=34, height=8, bg='#0b1f14', fg='#d8f3dc',
                                   selectbackground='#2d6a4f', activestyle='none',
                                   exportselection=False)
        self.mistakes.pack(fill='y', expand=True)
        self.mistakes.bind('<<ListboxSelect>>', self._picked)
        self.found: list = []
        bar = ttk.Scrollbar(holder, orient='vertical')
        bar.pack(side='right', fill='y')
        self.log = tk.Text(holder, height=6, bg='#0b1f14', fg='#d8f3dc',
                           insertbackground='white', wrap='word', yscrollcommand=bar.set)
        self.log.pack(side='left', fill='both', expand=True)
        bar.configure(command=self.log.yview)
        for name, colour in COLOURS.items():
            self.log.tag_configure(name, foreground=colour)

    # --- threading ---------------------------------------------------------------------------

    def post(self, action) -> None:
        """Called from the worker thread; runs `action` on the main thread."""
        self._queue.put(action)

    def _pump(self) -> None:
        """
        Main thread: run whatever the worker has posted, then ask to be called again.

        **Stops when the window does.** `after` keeps a handle to this method, so a callback
        already scheduled when the root is destroyed still fires -- against a dead interpreter,
        which Tk reports as `invalid command name`. Closing a window should not print anything.
        """
        try:
            if not self.root.winfo_exists():
                return
        except Exception:
            return                                    # the interpreter is already gone
        while True:
            try:
                action = self._queue.get_nowait()
            except queue.Empty:
                break
            action()
        self.root.after(50, self._pump)

    def start(self) -> None:
        """
        Start, or stop a running drill.

        A game ends itself (§3.4) and a drill does not, so the one button does both -- and the
        worker watches `running` rather than being killed, so it stops between hands and never
        mid-decision.
        """
        if self.running:
            self.running = False
            self.gate.put(None)          # release a worker waiting to be told to continue
            self.status.set('stopping after this hand...')
            return
        self.running = True
        self._mode = self.mode.get()          # read here, on the main thread, and never again
        self._rotate = self.rotate.get()
        self.start_button.configure(text='stop' if self._mode == 'drill' else 'start',
                                    state='normal' if self._mode == 'drill' else 'disabled')
        self.mode_box.configure(state='disabled')
        self.role_box.configure(state='disabled')
        self._clear_table()
        # shown so a hand worth reporting can be replayed exactly
        self.seed = self.fixed_seed if self.fixed_seed is not None else secrets.randbits(30)
        self.status.set(f'{self._mode}...   seed {self.seed}')
        self.log.delete('1.0', 'end')
        self.found = []
        self.mistakes.delete(0, 'end')
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        """The whole game, off the UI thread. Nothing here touches a widget."""
        watching = self._mode != 'spectate'
        them = (self.opponent if self.opponent is not None
                else rungmod.RandomPlayer(self.size, seed=(self.seed or 0) + 2))
        you = Human(self.asking) if watching else them
        try:
            if self._mode == 'drill':
                self._drill(you, them)
            else:
                self._game(you, them, watching)
        except Stopped:
            return                                    # the window closed; nothing to report to
        except Exception as exc:                      # a worker that dies silently is a hang
            # **bound as a default, not captured.** Python clears `exc` at the end of the except
            # block, so a closure that read it later would raise `NameError` from inside the
            # handler -- losing the original failure at exactly the moment it is needed
            self.post(lambda got=exc: self._failed(got))
            return
        self.post(self._finished)

    def _post_lay(self, who, state, card) -> None:
        self.post(lambda: self._laid(who, state, card))

    def _hand_done(self, turn) -> None:
        """Worker side, at a game's hand boundary: draw it, then wait to be released."""
        self.post(lambda: self._hand(turn))
        if self.running:
            self._pause()

    def _round_done(self, one) -> None:
        """Worker side, at a drill's hand boundary."""
        self.post(lambda: self._round(one))
        if self.running:
            self._pause()

    def _game(self, you, them, watching: bool) -> None:
        got = Session({Player.FIRST: you, Player.SECOND: them}, size=self.size,
                      advisor_for=self.advisor_for, seed=self.seed,
                      watching=Player.FIRST if watching else None,
                      names=NAMES, on_lay=self._post_lay, on_hand=self._hand_done)
        self.session = got
        got.play()

    def _drill(self, you, them) -> None:
        """
        §13.3's drill: hands from nil-nil until the person stops.

        **There is no end condition**, because there is no game -- so the start button becomes a
        stop button and the loop watches it. A drill that ran to a fixed count would be a game
        with the scoring hidden, which is the thing the mode exists to avoid.
        """
        from version_5.src.gui.drill import Drill

        got = Drill({Player.FIRST: you, Player.SECOND: them}, size=self.size,
                    advisor_for=self.advisor_for, seed=self.seed, watching=Player.FIRST,
                    names=NAMES, on_lay=self._post_lay,
                    rotate=self._rotate == 'alternate',
                    first_dealer=Player.FIRST if self._rotate != 'always pone' else Player.SECOND,
                    on_round=self._round_done)
        self.session = got
        while self.running:
            self.post(lambda got=got: self.role.set(
                'you are the dealer -- the crib is yours'
                if got.role_of(Player.FIRST) is Seat.DEALER else
                'you are the pone -- you lead, and you count first'))
            got.once()

    # --- what the worker asks for --------------------------------------------------------------

    def prompt(self, kind, state, last) -> None:
        """Main thread: draw the position and arm the cards. The worker is blocked until a click."""
        self.kind, self.state, self.selected = kind, state, []
        self.waiting = True
        if self._mode != 'drill':
            # a drill is played from nil-nil and has no board to draw; `_round` keeps the tally
            self.scoreline.set(self._scoreline(state))
        self.role.set('you are the dealer -- the crib is yours'
                      if state.seat is Seat.DEALER else
                      'you are the pone -- you lead, and you count first')
        self._show_backs(state.opponent_cards)
        # the cut is public from §5.3's event 1, so it is on the table for every decision after
        # it -- including the pone's lead, which is the first one it bears on
        if state.starter is not None:
            self.starter = state.starter
        self._draw_pile(count=state.total if self.kind == 'play' else None)
        if last:
            self.prompted.set(f'{last}')
        elif kind == 'discard':
            self.prompted.set(f'choose {state.size.thrown} for the crib')
        elif len(state.legal) == 1:
            self.prompted.set(f'count {state.total} -- only one card is legal, lay it')
        else:
            self.prompted.set(f'count {state.total} -- lay a card')
        self._show_hand(state)
        self.confirm.configure(state='disabled')
        if self.hints.get():
            self._hint(state)

    def _scoreline(self, state) -> str:
        board = dict(zip(SEAT_SLOTS, state.scores))
        mine = 'dealer' if state.seat is Seat.DEALER else 'pone'
        return (f'you ({mine}) {board[state.seat]}   '
                f'them {board[state.seat.other]}')

    def _show_hand(self, state) -> None:
        """
        The hand, **sorted** and clickable.

        Sorted through `gui.human.shown`, which is also the order a typed position is read
        against, so the two cannot disagree about which card is which.

        Each card sits inside its own frame, and **the frame is what shows the selection**. A
        border drawn on the label itself -- `highlightbackground` -- is what version_5 tried
        first, and on macOS a Label simply does not paint it: the card was selected, the throw
        armed, and nothing on screen had changed.
        """
        tk = self.tk
        for one in self.hand.winfo_children():
            one.destroy()
        self.labels = []
        legal = set(state.legal) if self.kind == 'play' else set(state.held)
        for card in humanmod.shown(state):
            holder = tk.Frame(self.hand, bg=FELT, padx=4, pady=4)
            holder.pack(side='left', padx=3)
            image = self.images.get(card) if self.images else None
            label = tk.Label(holder, bg=FELT, bd=0)
            if image is not None:
                label.configure(image=image)
            else:
                label.configure(text=cardmod.render(card, self.size), width=4,
                                font=('TkFixedFont', 18), fg='white')
            label.pack()
            if card in legal:
                for one in (holder, label):
                    one.bind('<Button-1>', lambda _e, c=card: self._clicked(c))
            else:
                label.configure(fg='#6c757d')
            self.labels.append((card, holder))

    def _restyle(self) -> None:
        """Repaint the selection. The frame carries it, so there is one thing to change."""
        for card, holder in self.labels:
            chosen = card in self.selected
            holder.configure(bg=SELECTED if chosen else FELT,
                             pady=0 if chosen else 4)

    def _sized(self, frame, height: int) -> None:
        """
        Pin a frame's height instead of inferring it from its children.

        **What was inferred could collapse.** A row holding six card-sized labels came out a few
        pixels tall, with the cards clipped to slivers, while the row beside it expanded into the
        space -- so the height a row of cards needs is stated here, from the deck, and the frame
        is told not to resize itself to whatever its children say.
        """
        frame.configure(height=max(height, 1))
        frame.grid_propagate(False)

    def _show_backs(self, count: int) -> None:
        tk = self.tk
        for one in self.theirs.winfo_children():
            one.destroy()
        self._sized(self.theirs, (self.small.height + 8) if count and self.small else
                    (34 if count else 1))
        for _ in range(count):
            label = tk.Label(self.theirs, bg=FELT)
            # the table's deck, not the hand's: these are cards you cannot see, and drawing them
            # at the size of your own took a hand's worth of height to say nothing
            back = self.small.back() if self.small else None
            if back is not None:
                label.configure(image=back)
            else:
                label.configure(text='##', width=4, font=('TkFixedFont', 18), fg='#adb5bd')
            label.pack(side='left', padx=3)

    def _peg_points(self, keeps, laid) -> list:
        """
        What each lay scored, by replaying the recorded play **through the rules**.

        `Hand.awards` is the whole hand's sequence and does not say which lay produced which award
        -- and working that out from the cards would be a second scorer in the view layer, which
        is what §13.1 forbids. `rules.play.Play.lay` already answers it one card at a time, so the
        sequence is simply replayed. A lay that cannot be replayed stops the attribution rather
        than guessing: the numbers are an explanation, and a wrong one is worse than none.
        """
        from version_5.src.rules.play import Play

        got = Play(tuple(keeps[Seat.PONE]), tuple(keeps[Seat.DEALER]), self.size)
        out = []
        for card in laid:
            try:
                out.append(sum(one.points for one in got.lay(int(card))))
            except (ValueError, IndexError):
                break
        return out

    def _cards(self, parent, cards, deck=None, dim: bool = False, lift: tuple = None,
               side: str = 'left') -> None:
        """
        Draw a run of cards, as pictures where the assets are there and as text where not.

        `deck` picks the size: the table's by default, `self.tiny` for the counting, since three
        rows of it have to sit under the pegging pile and still leave the buttons on screen.

        `lift` is `(above, below)` padding, which is how a card is raised or dropped within the
        row -- what says whose it is on the pegging pile.

        `side` is the packing direction, and it is a parameter because a run of cards is laid out
        along a row while a *single* card stacked with its score is laid out down a column. Left
        was the only option once, and a score frame packed above a card that was packed leftwards
        came out beside it rather than over it.
        """
        tk = self.tk
        deck = deck if deck is not None else self.small
        for card in cards:
            image = deck.get(card) if deck else None
            label = tk.Label(parent, bg=FELT, bd=0)
            if image is not None:
                label.configure(image=image)
            else:
                label.configure(text=cardmod.render(int(card), self.size), width=4,
                                font=('TkFixedFont', 14), fg='#6c757d' if dim else 'white')
            label.pack(side=side, padx=2, pady=lift or 0)

    def _remember(self, reviews) -> None:
        """Add this hand's reportable decisions to the list, as they happen."""
        for one in reviews:
            if not one.reportable():
                continue
            self.found.append(one)
            where = 'discard' if one.kind == 'discard' else 'play'
            # in points, for the same reason `phrasing.describe` leads with them: it is the unit
            # a person acts on. The bar this cleared was still the model's own (§12.5)
            self.mistakes.insert(
                'end', f'{len(self.found):>3}. {where:<8} {one.cost.points:+.2f} pts')

    def _picked(self, _event=None) -> None:
        """Put the position back on the table, as it stood when the decision was made."""
        chosen = self.mistakes.curselection()
        if not chosen:
            return
        self._replay(self.found[int(chosen[0])])

    def _replay(self, one) -> None:
        """
        One mistake, shown rather than stated.

        The hand is drawn dead -- nothing is bound -- because this is a position being looked at
        and not one being played. Every alternative is listed with what it gave up, which is the
        per-action view §12.3 allows *after* the fact and §13.3 keeps off the live prompt.
        """
        state = one.snapshot
        if state is None:
            self._write('\nthat decision kept no position to show\n')
            return
        self.kind, self.state, self.selected = None, state, []
        # Rebuilt from the public record rather than kept: `public` carries the slot and the count
        # each card was laid onto, which is everything the row needs to be drawn as it stood.
        #
        # **`played` is what is iterated, and `public` only decorates it.** The two come from one
        # history and should be the same length; zipping them assumed it, and a zip that is wrong
        # is not wrong by one card -- it silently yields *nothing*, so a position with a play in it
        # replays as an empty table. Every card that was played is drawn either way.
        mine = slot_of(state.seat)
        rows = list(state.public)
        self.laid = []
        for at, card in enumerate(state.played):
            if at < len(rows):
                slot, rank, onto = rows[at]
                self.laid.append((int(card), onto + self.size.value(rank), slot == mine,
                                  at > 0 and onto == 0))
            else:
                self.laid.append((int(card), 0, at % 2 == 0, False))
        self.starter = state.starter
        self._draw_pile(count=state.total)
        for widget in self.showing.winfo_children():
            widget.destroy()
        self._dead_hand(state, one)
        self.role.set(f'looking back: you were the '
                      f'{"dealer" if state.seat is Seat.DEALER else "pone"}')
        self.prompted.set(f'{one.kind}: best was {_action(one.best, self.size)}')

        self._write(f'\n{describe(one, self.size)}\n')
        for cost in one.ranked():
            mark = '  <- you' if Review.same(cost.action, one.chosen) else ''
            self._write(f'     {_action(cost.action, self.size):<10} '
                        f'{cost.amount(one.unit):+.4f}{mark}\n')

    def _dead_hand(self, state, one) -> None:
        """The hand as it was, with what was played marked and nothing clickable."""
        tk = self.tk
        for widget in self.hand.winfo_children():
            widget.destroy()
        self.labels = []
        chosen = one.chosen if isinstance(one.chosen, tuple) else (one.chosen,)
        best = one.best if isinstance(one.best, tuple) else (one.best,)
        for card in humanmod.shown(state):
            colour = SELECTED if card in chosen else ('#40916c' if card in best else FELT)
            holder = tk.Frame(self.hand, bg=colour, padx=4, pady=4)
            holder.pack(side='left', padx=3)
            image = self.images.get(card) if self.images else None
            label = tk.Label(holder, bg=FELT, bd=0)
            if image is not None:
                label.configure(image=image)
            else:
                label.configure(text=cardmod.render(card, self.size), width=4,
                                font=('TkFixedFont', 18), fg='white')
            label.pack()

    def _draw_pile(self, count: int = None) -> None:
        """
        The play so far, card by card, **in the order it was laid**, with the cut to its left.

        Not sorted: the order is the information here, which is the opposite of a hand.

        **The cut is drawn before anything is laid on it.** The pone leads, so at its first lay
        the pile is empty -- and a version that only drew once there was something to draw beside
        showed the pone the starter for the first time *after* it had already played to it. The
        starter is the card the whole hand is counted against (§3.3); it is the one thing that
        must be on the table before the first decision that depends on it.

        Two things the row carries besides the cards, because the alternative is counting pips to
        recover them. **Whose card is which**, by sitting yours low and the opponent's high -- a
        flat row of eight cards says what was played and not who played it, and who played it is
        half of reading a peg. And **where a series ended**: when neither seat can lay, the count
        goes back to zero and what follows is a new run, so a rule is drawn between them. Without
        it the sequence reads as one long run that does not add up.
        """
        for one in self.pile.winfo_children():
            one.destroy()
        if self.starter is None and not self.laid:
            self._sized(self.pile, 1)
            self.count.set('')
            return
        self._sized(self.pile, (self.small.height + LIFT * 2 + 8) if self.small else 44)
        tk = self.tk
        if self.starter is not None:
            self._peg(self.starter, None, 0)
            tk.Label(self.pile, bg=FELT, fg='#b7e4c7', text='cut',
                     font=('TkFixedFont', 10)).pack(side='left', padx=(0, 4))
            self._rule()
        for at, (card, _, mine, fresh) in enumerate(self.laid):
            if fresh:
                self._rule()
            self._peg(card, mine, self.pegs[at] if at < len(self.pegs) else 0)
        if count is None:
            count = self.laid[-1][1] if self.laid else 0
        self.count.set(f'count {count}')

    def _peg(self, card: int, mine, points: int) -> None:
        """
        One card on the pile, at the height that says whose it is, with what it scored.

        **The number sits in the gap the card is lifted by**, so it costs the row no width and no
        extra height: yours are low, so their scores go above them; the opponent's are high, so
        theirs go below. `mine` of `None` is the cut, which is neither and scores nothing here --
        his heels is the dealer's and is awarded at the turn, not at a lay.
        """
        tk = self.tk
        holder = tk.Frame(self.pile, bg=FELT)
        holder.pack(side='left', padx=2)

        def gap(text):
            got = tk.Frame(holder, bg=FELT, height=LIFT if mine is None else LIFT * 2, width=1)
            got.pack_propagate(False)
            tk.Label(got, text=text, bg=FELT, fg='#ffd24a',
                     font=('TkFixedFont', 12, 'bold')).pack(expand=True)
            return got

        scored = str(points) if points else ''
        if mine is None:
            gap('').pack()
        elif mine:
            gap(scored).pack()                        # yours sits low, so the number goes above
        self._cards(holder, [card], side='top')
        if mine is None:
            gap('').pack()
        elif not mine:
            gap(scored).pack()                        # theirs sits high, so the number goes below

    def _rule(self) -> None:
        """The line between one series and the next -- the go, drawn."""
        self.tk.Frame(self.pile, bg='#95d5b2', width=2, height=LIFT * 2 +
                      (self.small.height if self.small else 28)).pack(side='left', padx=6)

    def _laid(self, who, state, card) -> None:
        """
        Main thread: one card has gone down, whoever laid it.

        **This is why the session has a lay observer.** Between the prompts this seat answers and
        the hand boundary, a whole play happens -- and without watching it the opponent's cards
        appear only when it is your turn again, and the last lays of a hand never appear at all.

        A count back at zero with cards already down is a series that ended: neither seat could
        lay, so §5.3's go was awarded and the next card starts a fresh run.
        """
        rank = cardmod.rank_of(int(card), self.size)
        fresh = bool(self.laid) and state.total == 0
        self.laid.append((int(card), state.total + self.size.value(rank),
                          who is Player.FIRST, fresh))
        self.starter = state.starter
        self._draw_pile()
        # `state` belongs to whoever is laying, so its `opponent_cards` is the *other* seat's. The
        # count to draw is the layer's own hand, one lighter for the card just played
        self._show_backs(len(state.held) - 1 if who is not Player.FIRST
                         else state.opponent_cards)
        if who is not Player.FIRST or self._mode == 'spectate':
            self._show_backs(max(state.opponent_cards - 1, 0)
                             if who is not Player.FIRST else state.opponent_cards)

    def _clear_table(self) -> None:
        """
        Take the last hand off the table.

        **Done when the person presses continue, not when the next hand starts.** Clearing on the
        first throw of the next hand means the crib is chosen while the previous hand's pile and
        show are still on screen, which is the one moment they are pure distraction: they belong
        to a hand that is over and they sit above the cards being chosen.
        """
        self.laid, self.pegs, self.starter = [], [], None
        self._draw_pile()
        for one in self.showing.winfo_children():
            one.destroy()
        for one in self.hand.winfo_children():
            one.destroy()
        self.labels, self.selected = [], []
        self.prompted.set('')
        self.confirm.configure(state='disabled')

    def _clicked(self, card: int) -> None:
        if not self.waiting:
            return
        if self.kind == 'play':
            self.waiting = False
            self.prompted.set('')
            self.asking.answer(card)
            return
        if card in self.selected:
            self.selected.remove(card)
        elif len(self.selected) < self.state.size.thrown:
            self.selected.append(card)
        self._restyle()
        self.confirm.configure(
            state='normal' if len(self.selected) == self.state.size.thrown else 'disabled')

    def _confirm(self) -> None:
        if not self.waiting or len(self.selected) != self.state.size.thrown:
            return
        self.waiting = False
        self.confirm.configure(state='disabled')
        self.prompted.set('')
        self.asking.answer(tuple(self.selected))

    def _hint(self, state) -> None:
        """
        §13.3's opt-in: say the position is priced, not what to do.

        The full per-action view belongs on the review after the hand. Showing the ranked actions
        here is the copying exercise the default exists to prevent, so the panel says only that
        the advice is available and which model it would come from.
        """
        self._write('hints are on; the review after the hand is the part that teaches\n', 'fine')

    # --- what the worker reports ---------------------------------------------------------------

    def _hand(self, turn) -> None:
        self._count_the_pegs(self._show_of_record(turn.record)[0], turn.record.laid)
        self._draw_show(*self._show_of_record(turn.record))
        for got in turn.reviews.values():
            self._remember(got)
        self._write(f'\nhand {turn.index}, dealt by {turn.dealer.name.lower()}\n')
        for award in turn.record.awards:
            self._write(f'   {award.seat.name.lower():>6} +{award.points:<3} {award.reason}\n')
        self._write('   board ' + ', '.join(
            f'{NAMES.get(who, who.name.lower())} {score}'
            for who, score in turn.running.items()) + '\n')
        for who, got in turn.reviews.items():
            for one in got:
                if one.reportable():
                    self._write(f'   {describe(one, self.size)}\n',
                                bucket(one.given_up(), one.unit))
        self.scoreline.set('   '.join(
            f'{NAMES.get(who, who.name.lower())} {score}'
            for who, score in turn.running.items()))

    def _show_of_record(self, record) -> tuple:
        """
        A game's hand, as the show needs it. The keep is the six minus the throw.

        A `HandRecord` stores the decisions rather than their consequences (§13.7), so the keeps
        are derived here -- unlike a drill's `rules.hand.Hand`, which carries them already.
        """
        keeps = {seat: sorted(set(record.deal.held(seat)) - set(record.thrown[seat]))
                 for seat in SEAT_SLOTS}
        crib = sorted(record.thrown[Seat.PONE] + record.thrown[Seat.DEALER])
        return keeps, crib, record.deal.starter, record.awards

    def _show_of_round(self, one) -> tuple:
        """A drilled hand, which carries its keeps and its crib directly."""
        got = one.result
        return ({seat: sorted(got.kept[seat]) for seat in SEAT_SLOTS},
                sorted(got.crib), got.starter, got.awards)

    def _draw_show(self, keeps, crib, starter, awards) -> None:
        """
        §5.3's counting, laid out: each keep with the starter beside it, then the crib.

        The part of a hand a person most wants to see and the part that goes by fastest, since
        nobody is asked anything during it.
        """
        tk = self.tk
        for one in self.showing.winfo_children():
            one.destroy()
        # **the hand goes when the show comes up.** The play is over, so what is left in it is one
        # stale card -- and the show lists the whole keep anyway, including what was in it. Left
        # up, it reserves a full card's height that the counting then has to fit around
        for one in self.hand.winfo_children():
            one.destroy()
        self.labels, self.selected = [], []

        shows = {seat: sum(a.points for a in awards
                           if a.seat is seat and a.reason in ('show', 'heels'))
                 for seat in SEAT_SLOTS}
        rows = [(seat.name.lower(), keeps[seat], shows[seat]) for seat in SEAT_SLOTS]
        rows.append(('crib', crib, sum(a.points for a in awards if a.reason == 'crib')))

        for name, cards, points in rows:
            line = tk.Frame(self.showing, bg=FELT)
            line.pack(anchor='w', pady=1)
            tk.Label(line, text=f'{name:>7} ', bg=FELT, fg='#b7e4c7', width=8,
                     font=('TkFixedFont', 11)).pack(side='left')
            self._cards(line, cards, deck=self.tiny)
            tk.Label(line, text='  +', bg=FELT, fg='#6c757d',
                     font=('TkFixedFont', 11)).pack(side='left')
            self._cards(line, [starter], deck=self.tiny, dim=True)
            tk.Label(line, text=f'   {points}', bg=FELT, fg='white',
                     font=('TkFixedFont', 13, 'bold')).pack(side='left')

    def _drill_line(self) -> str:
        """
        A drill's headline: **what you have given up, not what you have scored.**

        Points scored is a fact about the cards -- a good hand scores well however it was played,
        and over a session it measures the deal. What a drill is for is the gap between what was
        played and what the model would have played (§12.1), which is the only number in the mode
        that is about the person. It is reported per hand as well as in total, because a drill's
        length is arbitrary and a running sum would only ever grow.

        In points, because that is the unit the EV model optimises and the one a drill is played
        against (§5.2). The win column is carried too where a solved board supplied it, with the
        decisions it covers, since at nil-nil it usually supplies none (§12.8).
        """
        got = self.session
        hands = max(len(got.rounds), 1)
        # over the decisions that were **shown**, for the same reason `review.given_up` is: a cost
        # under the board's own bar is one the model cannot tell from zero, and a headline that
        # included them would not reconcile with the list beneath it (§12.5)
        worth = [one for one in got.reviews if one.reportable()]
        win, points, reached = totals(worth)
        line = (f'{len(got.rounds)} hands   given up {points:.2f} pts '
                f'({points / hands:.2f} a hand) over {len(worth)} of {len(got.reviews)}')
        if reached:
            # **named, not just counted.** `W over 1` reads as a rate over something; what it is
            # is a sum of win probability across the decisions a solved board could price
            line += f'   {win:.4f} W across {reached} priced against a board'
        if got.unpriced:
            line += f'   {got.unpriced} unpriced'
        return line

    def _laid_of(self, one) -> tuple:
        """A drilled hand's play, in order. Taken from the table, which watched it go down."""
        return tuple(card for card, _, _, _ in self.laid)

    def _count_the_pegs(self, keeps, laid) -> None:
        """
        Put the scores on the pile, now that the hand is over and they can be worked out.

        Only at the counting: during the play the numbers would say what the *last* card scored
        before the person had decided what the next one is, which is the hint §13.3 keeps off.
        """
        self.pegs = self._peg_points(keeps, laid)
        self._draw_pile()

    def _pause(self) -> None:
        """
        Worker side: wait for the person to read the hand.

        Without this the next deal lands on top of the show before it can be read. The gate is
        drained first, so a stop pressed during an earlier hand cannot release this one.
        """
        while not self.gate.empty():
            try:
                self.gate.get_nowait()
            except queue.Empty:
                break
        self.post(lambda: self.continue_button.configure(state='normal'))
        self.gate.get()

    def close(self) -> None:
        """
        Let the worker go and drop what it holds.

        Called when the window closes. A worker still blocked on a prompt keeps the whole `App`
        alive, Tk objects included, and those must not be finalised after the interpreter that
        owns them -- that aborts the process rather than raising. Idempotent, because closing a
        window twice is an ordinary thing for a person to do.
        """
        self.running = False
        self.gate.put(None)
        self.asking.answer(CLOSED)
        self.images = self.small = self.tiny = None
        LIVE.discard(self)

    def _pressed(self, _event=None) -> None:
        """Return or space does whichever button is live, so a hand is never stuck behind one."""
        if str(self.continue_button['state']) == 'normal':
            self._continue()
        elif str(self.confirm['state']) == 'normal':
            self._confirm()

    def _continue(self) -> None:
        self.continue_button.configure(state='disabled')
        self._clear_table()
        self.gate.put(None)

    def _round(self, one) -> None:
        """One drilled hand. The tally is points over independent hands, never a score."""
        self._count_the_pegs(self._show_of_round(one)[0], self._laid_of(one))
        self._draw_show(*self._show_of_round(one))
        self._remember(one.reviews.get(Player.FIRST, ()))
        role = 'you dealt' if one.dealer is Player.FIRST else 'you were pone'
        self._write(f'\nhand {one.index} ({role}): pone {one.result.scores[Seat.PONE]}, '
                    f'dealer {one.result.scores[Seat.DEALER]}\n')
        for got in one.reviews.get(Player.FIRST, ()):
            if got.reportable():
                self._write(f'   {describe(got, self.size)}\n',
                            bucket(got.given_up(), got.unit))
        self.scoreline.set(self._drill_line())

    def _finished(self) -> None:
        got = self.session
        self._write('\n' + got.summary() + '\n')
        for one in got.worst(5):
            self._write(f'   {describe(one, self.size)}\n', bucket(one.given_up(), one.unit))
        # a drill produces no game, so there is nothing for a profile of games to record
        if self.profile is not None and self._mode == 'play':
            entry = self.profile.record(got, who=Player.FIRST, model=self.model,
                                        opponent=NAMES[Player.SECOND])
            self._write(f'\nrecorded as game {entry.index}\n{self.profile.describe()}\n')
        if self.found:
            self._write(f'\n{len(self.found)} decision(s) worth a look -- '
                        f'pick one from the list to see the position\n')
        self.status.set('done')
        self.prompted.set('')
        self.running = False
        self.continue_button.configure(state='disabled')
        self.start_button.configure(text='start', state='normal')
        self.mode_box.configure(state='readonly')
        self.role_box.configure(state='readonly')

    def _failed(self, exc: Exception) -> None:
        self._write(f'\nit stopped: {type(exc).__name__}: {exc}\n', 'clear error')
        self.status.set('stopped')
        self.running = False
        self.continue_button.configure(state='disabled')
        self.start_button.configure(text='start', state='normal')
        self.mode_box.configure(state='readonly')
        self.role_box.configure(state='readonly')

    def _write(self, text: str, tag: str = None) -> None:
        self.log.insert('end', text, tag or '')
        self.log.see('end')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='cribbage, in a window')
    ap.add_argument('mode', choices=('play', 'drill', 'spectate'), nargs='?', default='play',
                    help='also switchable in the window itself')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--spectate', action='store_true', help='the same as the spectate mode')
    ap.add_argument('--hints', action='store_true')
    ap.add_argument('--no-advice', action='store_true')
    ap.add_argument('--draws', type=int, default=80, help='rollouts a lay when pricing (§12.6)')
    ap.add_argument('--profile', default=None, help='record finished games under this name (§13.7)')
    args = ap.parse_args(argv)

    import tkinter as tk

    advisor_for, opponent = None, None
    if not args.no_advice:
        from version_5.src.gui.advisors import Advice

        print('loading the model...', flush=True)
        got = Advice(STANDARD, draws=args.draws)
        if got.available:
            advisor_for = got
            # facing the model is what keeps the play priceable (§13.9)
            opponent = got.opponent(args.seed or 0)
        print(f'{got!r}', flush=True)

    profile = None
    if args.profile:
        from version_5.src.gui.profile import Profile

        profile = Profile.open(args.profile)

    root = tk.Tk()
    root.geometry('1180x960')
    root.minsize(900, 780)

    app = App(root, advisor_for=advisor_for, seed=args.seed,
              mode='spectate' if args.spectate else args.mode,
              hints=args.hints, opponent=opponent, profile=profile,
              model='' if advisor_for is None else repr(advisor_for))

    def shut():
        app.close()
        root.destroy()

    root.protocol('WM_DELETE_WINDOW', shut)
    root.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
