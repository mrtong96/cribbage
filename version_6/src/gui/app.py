"""
The window (DESIGN.md §4.6b; version_5 §13.3, §13.10, §13.11).

    python -m version_6.src.gui.app

A profile, a mode -- `play` a game against the field, `drill` hands from nil-nil, `spectate` the
field against the EV model -- and a start button. Everything the window shows comes from the same
`Session` and `Drill` the terminal drives, worded by the same `phrasing`, so the two renderers
cannot disagree about a hand.

**Thread rules, each one a defect version_5 shipped first:**

  * the game runs on a worker; the worker never touches Tk, and hands closures to `post`, which
    the main thread drains every few milliseconds (`_pump`). Tk *objects* belong to the main
    thread as well as widgets, so the mode, the role and the profile are snapshotted in `start`
    and the worker reads plain values;
  * every question is tagged (`gui/asking.py`) and its buttons are disabled the moment one is
    used, so a second click cannot answer the next question;
  * closing unwinds a worker blocked on a prompt rather than leaving it holding the window.

**What is drawn**, each from version_5's list of what a person asked for: the hand sorted, in the
one order a click and a typed position share; only legal cards live during the play; the cut on the
table before the lead; the pile marked by whose card it was and broken where the count went back to
zero; the score as it stands, the play's pegs included; and every hand ending on `continue`, with
what each seat counted and whether it was counted at all, so the next deal never lands on top of the
count. Hints stay off: the review after the hand is the part that teaches.
"""
from __future__ import annotations

import argparse
import gc
import pathlib
import queue
import secrets
import threading
import tkinter as tk
from tkinter import ttk

from version_6.src.bot import field as fieldmod
from version_6.src.game.view import SIZES, Player, Seat, count_of, slot_of
from version_6.src.gui import assets
from version_6.src.gui.asking import Asking, Stopped
from version_6.src.gui.drill import Drill
from version_6.src.gui.human import Human, shown
from version_6.src.gui.phrasing import (NAMES, describe, face, show_action, show_posterior,
                                        show_turn)
from version_6.src.gui.profile import ROOT as PROFILES
from version_6.src.gui.defaults import BOARDS, MODEL
from version_6.src.gui.profile import Profile
from version_6.src.gui.session import Session
from version_6.src.trainer.advise import Advisor
from version_6.src.trainer.review import key as action_key
from version_6.src.trainer.session import worst

MODES = ('play', 'drill', 'spectate')
ROLES = ('alternate', 'always dealer', 'always pone')

#: how often the main thread drains what the worker posted, in milliseconds
PUMP = 30

CARD_FONT = ('Helvetica', 20, 'bold')
PALE, GOLD, MINE, THEIRS = '#ffffff', '#f2c94c', '#1b1b1b', '#1f5fbf'
GREEN = '#40916c'


class App:
    """
    One window. `load()` returns the field, and is run off the main thread at start-up -- the
    field takes seconds to open -- so the window is up before it is.
    """

    def __init__(self, root, load, size, worlds: int = 200, profiles=PROFILES):
        self.root, self.size, self.worlds, self.profiles = root, size, worlds, pathlib.Path(profiles)
        self.ui = queue.Queue()
        self.field = self.advisor = None
        self.asking = self.worker = self.running = None
        self.scorer = None
        self.state = None
        #: the pile as last drawn, and each go as `(cards laid before it, who)`, main thread only
        self._laid, self._total, self._goes = [], 0, []
        self._names = dict(NAMES)
        self.closed = False
        #: built here, on the main thread: a `PhotoImage` is a Tk object
        self.decks = {name: assets.CardImages(height, size) for name, height in (
            ('hand', assets.HAND_HEIGHT), ('pile', assets.PILE_HEIGHT),
            ('show', assets.SHOW_HEIGHT))}
        self._build()
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.bind('<Return>', lambda _: self._default())
        self._pump()
        threading.Thread(target=self._load, args=(load,), daemon=True).start()

    # --- the main thread's side ------------------------------------------------------------

    def post(self, fn) -> None:
        """
        Hand `fn` to the main thread. The only thing a worker may do to the window, and a no-op
        once it has closed, since a late worker outlives it.
        """
        ui = self.__dict__.get('ui')
        if ui is not None:
            ui.put(fn)

    def drain(self) -> None:
        """Run everything the worker has posted, on this -- the main -- thread."""
        while not self.closed:
            try:
                fn = self.ui.get_nowait()
            except queue.Empty:
                break
            fn()

    def _pump(self) -> None:
        self.drain()
        if not self.closed:
            self.root.after(PUMP, self._pump)

    def _build(self) -> None:
        root = self.root
        root.title('cribbage')
        root.geometry('1180x720')
        root.minsize(900, 560)

        top = ttk.Frame(root, padding=6)
        top.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(top, text='profile').pack(side=tk.LEFT)
        self.profile_var = tk.StringVar()
        self.profile_box = ttk.Combobox(top, textvariable=self.profile_var, width=16,
                                        values=self._profiles())
        self.profile_box.pack(side=tk.LEFT, padx=(4, 12))
        ttk.Label(top, text='mode').pack(side=tk.LEFT)
        self.mode_var = tk.StringVar(value='play')
        for mode in MODES:
            ttk.Radiobutton(top, text=mode, value=mode, variable=self.mode_var).pack(side=tk.LEFT)
        ttk.Label(top, text='  drill role').pack(side=tk.LEFT)
        self.role_var = tk.StringVar(value=ROLES[0])
        ttk.Combobox(top, textvariable=self.role_var, values=ROLES, width=13,
                     state='readonly').pack(side=tk.LEFT, padx=(4, 12))
        self.start_button = ttk.Button(top, text='start', command=self.start, state=tk.DISABLED)
        self.start_button.pack(side=tk.LEFT)
        self.estimate_button = ttk.Button(top, text='estimate my play', command=self.estimate,
                                          state=tk.DISABLED)
        self.estimate_button.pack(side=tk.LEFT, padx=6)
        self.status = ttk.Label(top, text='loading the model...')
        self.status.pack(side=tk.LEFT, padx=12)

        panes = ttk.PanedWindow(root, orient=tk.HORIZONTAL)
        panes.pack(fill=tk.BOTH, expand=True)
        outer = tk.Frame(panes, bg='#2e6b3f')
        log = ttk.Frame(panes)
        panes.add(outer, weight=3)
        panes.add(log, weight=2)
        #: **the buttons are packed first, so they keep their room**: a short window squeezes
        #: whatever was packed last, and the throw button used to vanish below the hand
        self.actions = tk.Frame(outer, bg='#2e6b3f', padx=14)
        self.actions.pack(side=tk.BOTTOM, fill=tk.X, pady=6)
        table = self._scrolling(outer)

        def text(parent, size_=14, bold=False):
            got = tk.Label(parent, bg='#2e6b3f', fg='white', anchor='w', justify=tk.LEFT,
                           font=('Helvetica', size_, 'bold' if bold else 'normal'))
            got.pack(fill=tk.X, pady=2)
            return got
        self.score_label = text(table, 18, True)
        self.role_label = text(table)

        def row():
            got = tk.Frame(table, bg='#2e6b3f')
            got.pack(fill=tk.X, pady=4)
            return got
        self.them = row()
        self.cut = row()
        self.pile = row()
        self.count_label = text(table)
        self.hand = row()
        self.counting = row()

        #: version_5 §13.10's list: every mistake and blunder of yours, each one a click away from
        #: its position put back on the table
        looking = ttk.Frame(log)
        looking.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(looking, text='your mistakes -- pick one to look back at it').pack(anchor='w')
        self.mistakes = tk.Listbox(looking, height=7, font=('Menlo', 11), exportselection=False,
                                   activestyle='none')
        self.mistakes.pack(fill=tk.X)
        self.mistakes.bind('<<ListboxSelect>>', lambda _: self._picked())
        steps = ttk.Frame(looking)
        steps.pack(fill=tk.X, pady=(2, 6))
        ttk.Button(steps, text='< previous', command=lambda: self._step(-1)).pack(side=tk.LEFT)
        ttk.Button(steps, text='next >', command=lambda: self._step(1)).pack(side=tk.LEFT)
        self.found = []

        self.log = tk.Text(log, wrap=tk.WORD, font=('Menlo', 11), state=tk.DISABLED)
        bar = ttk.Scrollbar(log, command=self.log.yview)
        self.log.configure(yscrollcommand=bar.set)
        bar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log.pack(fill=tk.BOTH, expand=True)
        self.log.tag_configure('head', font=('Menlo', 11, 'bold'))
        self.log.tag_configure('bad', foreground='#b3261e')

    def _scrolling(self, parent) -> tk.Frame:
        """The table's rows, in a canvas that scrolls when they outgrow the window."""
        canvas = tk.Canvas(parent, bg='#2e6b3f', highlightthickness=0)
        bar = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set)
        bar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        inner = tk.Frame(canvas, bg='#2e6b3f', padx=14, pady=10)
        item = canvas.create_window((0, 0), window=inner, anchor='nw')
        inner.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', lambda e: canvas.itemconfigure(item, width=e.width))

        def wheel(event):
            #: macOS reports whole notches as small deltas; elsewhere they come in 120s
            step = event.delta if abs(event.delta) < 120 else event.delta // 120
            canvas.yview_scroll(-step, 'units')
        canvas.bind('<Enter>', lambda e: canvas.bind_all('<MouseWheel>', wheel))
        canvas.bind('<Leave>', lambda e: canvas.unbind_all('<MouseWheel>'))
        return inner

    def _profiles(self) -> list:
        if not self.profiles.is_dir():
            return []
        return sorted(one.name for one in self.profiles.iterdir()
                      if (one / 'games.jsonl').exists())

    def say(self, line: str, tag: str = None) -> None:
        self.log.configure(state=tk.NORMAL)
        self.log.insert(tk.END, line + '\n', () if tag is None else (tag,))
        self.log.configure(state=tk.DISABLED)
        self.log.see(tk.END)

    def _load(self, load) -> None:
        try:
            got = load()
        except Exception as why:  # noqa: BLE001 -- shown, never swallowed
            message = f'could not load the model: {why}'
            self.post(lambda: self.status.configure(text=message))
            return

        def ready():
            self.field = got
            self.advisor = Advisor(got, worlds=self.worlds)
            self.status.configure(text=f'{got.name}: board models at {len(got.covers())} '
                                       'board(s)')
            self.start_button.configure(state=tk.NORMAL)
            self.estimate_button.configure(state=tk.NORMAL)
        self.post(ready)

    # --- a run -------------------------------------------------------------------------------

    def start(self) -> None:
        """Start, or stop, a run. **Everything Tk is read here**, on the main thread."""
        if self.running is not None:
            self.stop()
            return
        mode, role, name = self.mode_var.get(), self.role_var.get(), self.profile_var.get().strip()
        seed = secrets.randbelow(2 ** 31)
        self.asking = Asking(self.post)
        self.asking.on_ask = self._ask
        self.running = mode
        self.found = []
        self.mistakes.delete(0, tk.END)
        self.start_button.configure(text='stop')
        self.say(f'--- {mode}, seed {seed} ---', 'head')
        target = {'play': self._play, 'drill': self._drill, 'spectate': self._spectate}[mode]
        self.worker = threading.Thread(target=self._run, args=(target, seed, role, name),
                                       daemon=True)
        self.worker.start()

    def stop(self) -> None:
        if self.asking is not None:
            self.asking.stop()
        if isinstance(self.running, Drill):
            self.running.stopping = True

    def _run(self, target, seed, role, name) -> None:
        """The worker's whole life: run, then say how it ended, all through `post`."""
        try:
            target(seed, role, name)
        except Stopped:
            self.post(lambda: self.say('(stopped)'))
        except Exception as why:  # noqa: BLE001 -- reported in the window, never lost
            #: bound now: the name is cleared when the `except` block ends, and the closure
            #: runs later on the other thread (version_5 §13.10)
            message = f'{type(why).__name__}: {why}'
            self.post(lambda: self.say(message, 'bad'))
        self.post(self._finished)

    def _finished(self) -> None:
        """
        The run is over: the start button resets, and **a button to go again sits where
        `continue` was**, so the next game starts where the eye already is rather than back up in
        the bar. It starts whatever the bar is set to, as `start` does.
        """
        self.running = self.scorer = None
        self.start_button.configure(text='start')
        self._clear(self.actions)
        self.profile_box.configure(values=self._profiles())
        mode = self.mode_var.get()
        self._button({'play': 'new game', 'drill': 'new drill',
                      'spectate': 'watch another'}.get(mode, 'start'), self.start)

    def _gate(self) -> None:
        """Block the worker on `continue`, so the count stays up until the person moves on."""
        self.asking('continue', None)

    def _play(self, seed, role, name) -> None:
        you = Human(self.asking)
        first = Player.FIRST if secrets.randbelow(2) else Player.SECOND
        session = Session({Player.FIRST: you, Player.SECOND: self.field}, self.size,
                          advisor=self.advisor, seed=seed, first=first, watching=Player.FIRST,
                          names=NAMES, on_move=self._moved, on_hand=self._hand,
                          on_pass=self._passed)
        self.scorer = session.score
        session.play()
        lines = session.summary(Player.FIRST).splitlines()
        lines += ['  ' + describe(one, self.size) for one in worst(session.mine(Player.FIRST))]
        if name:
            profile = Profile.open(name, root=self.profiles)
            entry = profile.record(session, Player.FIRST, opponent=NAMES[Player.SECOND],
                                   model=self.field.name)
            lines += [f'recorded as game {entry["index"]} in profile {profile.name}',
                      profile.describe()]
        self.post(lambda: [self.say(line) for line in lines])

    def _drill(self, seed, role, name) -> None:
        you = Human(self.asking)
        first = Player.SECOND if role == 'always pone' else Player.FIRST
        drill = Drill({Player.FIRST: you, Player.SECOND: self.field}, self.size,
                      advisor=self.advisor, seed=seed, first=first,
                      rotate=role == 'alternate', on_move=self._moved, on_hand=self._hand,
                      on_pass=self._passed)
        self.running = drill
        self.scorer = drill.score
        try:
            drill.run()
        finally:
            line = drill.summary(Player.FIRST)
            self.post(lambda: self.say(line, 'head'))

    def _spectate(self, seed, role, name) -> None:
        ev = fieldmod.Paged({}, self.field.blind, None, self.field.plies, name='the EV model',
                            seed=seed + 2)
        names = {Player.FIRST: self.field.name, Player.SECOND: ev.name}
        session = Session({Player.FIRST: self.field, Player.SECOND: ev}, self.size,
                          advisor=self.advisor, seed=seed, names=names, on_hand=self._hand)
        self.scorer = session.score
        self._names = names
        session.play()
        lines = session.summary().splitlines()
        self.post(lambda: [self.say(line) for line in lines])

    # --- what the worker reports -------------------------------------------------------------

    def _moved(self, who, state, action) -> None:
        """
        A move, as it happens: every lay onto the table, whoever made it, and a log line for the
        opponent's.

        **The pile is redrawn from the move, not from the next question.** After a person's last
        real choice the play goes on without asking them -- the bot's lays, their own forced last
        card -- and a table drawn only at a question showed the hand ending part-way through it.
        """
        if state.starter is None:
            self.post(self._goes.clear)
            if who is not Player.FIRST:
                self.post(lambda: self.say(f'{NAMES[who]} threw two to the crib'))
            return
        person = who is Player.FIRST
        mover = slot_of(state.seat)
        laid = [((slot == mover) == person, int(card), count)
                for (slot, _, count), card in zip(state.public, state.gone)]
        laid.append((person, int(action), state.total))
        total = state.total + count_of(action, self.size)
        held = [card for card in state.held if card != action] if person else None
        backs = state.opponent_cards if person else len(state.held) - 1
        self.post(lambda: self._after(laid, total, held, backs))
        if not person:
            line = f'{NAMES[who]} lays {face(action, self.size)[0]} (count was {state.total})'
            self.post(lambda: self.say(line))

    def _after(self, laid, total, held, backs) -> None:
        """The table after a lay: the pile, the count it left, the bot's backs, your hand."""
        self._pile(laid, total)
        self._backs(backs)
        if held is not None:
            self._clear(self.hand)
            for card in sorted(held):
                self._card(self.hand, card)
        if self.scorer is not None:
            self._score_line(None)

    def _passed(self, who, count) -> None:
        """A go, which nobody is asked for: a line in the log and a mark on the pile."""
        name = NAMES[who]
        self.post(lambda: self._went(name, count))

    def _went(self, name, count) -> None:
        self.say(f'{name} cannot play: go (count {count})')
        self._goes.append((len(self._laid), name))
        self._pile(self._laid, self._total)

    def _pile(self, laid, total) -> None:
        """
        `laid` as `(yours, card, count laid onto)`: a bar wherever the count went back to 0, and
        a `go` tag after the card each pass followed, naming who passed.
        """
        self._laid, self._total = list(laid), total
        self._clear(self.pile)
        goes = {}
        for after, name in self._goes:
            goes.setdefault(after, []).append(name)
        for at, (yours, card, count) in enumerate(laid):
            if at and count == 0:
                #: the count went back to zero, and the row says where
                tk.Frame(self.pile, bg='white', width=3, height=assets.PILE_HEIGHT).pack(
                    side=tk.LEFT, padx=8)
            self._card(self.pile, card, owner='mine' if yours else 'theirs', deck='pile')
            for name in goes.get(at + 1, ()):
                tk.Label(self.pile, text=f'{name}:\ngo', bg=GOLD, fg='black', padx=4, pady=2,
                         font=('Helvetica', 12, 'bold')).pack(side=tk.LEFT, padx=2)
        self.count_label.configure(text=f'count {total}   (the bot\'s cards are framed in blue)')

    def _hand(self, turn) -> None:
        """A finished hand: worded into the log, its counting onto the table, then `continue`."""
        names = getattr(self, '_names', None) if self.running == 'spectate' else None
        words = show_turn(turn, self.size, (names or NAMES).get)
        mine = () if names else turn.shown(Player.FIRST)
        self.post(lambda: (self._show(turn, words), self._remember(turn.index, mine)))
        self._gate()

    # --- looking back ------------------------------------------------------------------------

    def _remember(self, hand, reviews) -> None:
        """A hand's mistakes and blunders onto the list, as the hand ends."""
        for one in reviews:
            self.found.append(one)
            amount = (f'{one.given_up():+.2f} pts' if one.unit == 'points'
                      else f'{100 * one.given_up():+.1f}% W')
            self.mistakes.insert(tk.END, f'{len(self.found):>3}. hand {hand + 1:<3} '
                                         f'{one.kind:<8} {one.severity:<8} {amount}')

    def _step(self, by: int) -> None:
        if not self.found:
            return
        now = self.mistakes.curselection()
        at = min(max((now[0] + by) if now else (0 if by > 0 else len(self.found) - 1), 0),
                 len(self.found) - 1)
        self.mistakes.selection_clear(0, tk.END)
        self.mistakes.selection_set(at)
        self.mistakes.see(at)
        self._picked()

    def _picked(self) -> None:
        """
        Put the chosen mistake's position back on the table, unless a move is being asked for:
        the table is then the live position, and drawing over it would hide the question.
        """
        chosen = self.mistakes.curselection()
        if not chosen:
            return
        live = self.asking is not None and self.asking.open is not None \
            and self.asking.open[1] != 'continue'
        if live:
            self.say('(make your move first: the table is showing the live position)')
            return
        self._replay(self.found[int(chosen[0])])

    def _replay(self, one) -> None:
        """
        One mistake, shown rather than stated (version_5 §13.10): the position as it stood, your
        card or split framed gold and the model's framed green, nothing clickable, and every
        alternative listed in the log with what it gave up.
        """
        state = one.snapshot
        self._table(state)
        self.role_label.configure(text=f'looking back: you were the '
                                       f'{"dealer" if state.seat is Seat.DEALER else "pone"}, '
                                       f'{one.kind} -- {one.severity}')
        self._score_line(state)
        self.score_label.configure(text=f'you {state.mine}  -  the bot {state.theirs}  '
                                        '(at the deal)')
        chosen = set(one.chosen if isinstance(one.chosen, tuple) else (one.chosen,))
        best = set(one.best if isinstance(one.best, tuple) else (one.best,))
        self._clear(self.hand)
        for card in shown(state):
            frame, label = self._card(self.hand, card)
            colour = GOLD if card in chosen else (GREEN if card in best else None)
            if colour:
                frame.configure(bg=colour)
                label.configure(bg=colour)
        self.say(describe(one, self.size), 'head')
        self.say('  gold is what you played, green what the model would have')
        for cost in one.costs:
            mark = ('  <- you' if action_key(cost.action) == action_key(one.chosen) else
                    '  <- the model' if action_key(cost.action) == action_key(one.best)
                    else '')
            amount = (f'{cost.amount(one.unit):+.2f} pts' if one.unit == 'points'
                      else f'{100 * cost.amount(one.unit):+.2f}% W')
            self.say(f'    {show_action(cost.action, self.size):<10} {amount}{mark}')
        if self.advisor is not None and one.kind == 'lay':
            words = show_posterior(self.advisor.posterior(one), self.size)
            if words:
                self.say(words)

    def _show(self, turn, words) -> None:
        """The hand's counting on the table, as cards: both keeps and the crib, with the cut."""
        for at, line in enumerate(words.splitlines()):
            self.say(line, 'head' if at == 0 else None)
        hand = turn.hand
        self._clear(self.hand)
        self._clear(self.counting)
        counted = {reason: done for _, _, reason, done in turn.events}
        shows = turn.shows
        for seat, label, key, why in ((Seat.PONE, 'pone', 'pone', "pone's show"),
                                      (Seat.DEALER, 'dealer', 'dealer', "dealer's show"),
                                      (None, 'crib', 'crib', 'crib')):
            line = tk.Frame(self.counting, bg='#2e6b3f')
            line.pack(fill=tk.X, pady=2)
            cards = sorted(hand.crib if seat is None else hand.kept(seat))
            for card in cards:
                self._card(line, card, deck='show')
            mark = '' if counted.get(why) else '  (never counted)'
            tk.Label(line, text=f'  {label} {shows[key]}{mark}', bg='#2e6b3f', fg='white',
                     font=('Helvetica', 14)).pack(side=tk.LEFT)
        if self.scorer is not None:
            self._score_line(None)

    # --- the question being asked ------------------------------------------------------------

    def _clear(self, frame) -> None:
        for child in frame.winfo_children():
            child.destroy()

    def _score_line(self, state) -> None:
        if self.scorer is not None:
            now = self.scorer()
            if self.running == 'spectate':
                text = ' - '.join(f'{self._names[who]} {now[who]}' for who in now)
            else:
                text = f'you {now[Player.FIRST]}  -  the bot {now[Player.SECOND]}'
        elif state is not None:
            text = f'pone {state.scores[0]} - dealer {state.scores[1]}'
        else:
            text = ''
        self.score_label.configure(text=text)

    def _card(self, parent, card, on_click=None, live=True, owner=None, deck='hand'):
        """
        A card: a frame carrying the selection and the owner, an image (or a text face where the
        deck has no pictures) carrying the card. **The frame, not the label, shows state**: macOS
        Tk does not paint a highlight drawn on a label's own border (version_5 §13.10).
        """
        border = {'theirs': THEIRS, 'mine': PALE}.get(owner, PALE)
        frame = tk.Frame(parent, bg=border if live else '#555555', padx=3, pady=3)
        image = self.decks[deck].get(card)
        if image is not None:
            label = tk.Label(frame, image=image, bd=0, bg=border)
        else:
            text, red = face(card, self.size)
            label = tk.Label(frame, text=text, font=CARD_FONT, width=4, bg=PALE, bd=1,
                             relief=tk.RAISED, fg=('#b3261e' if red else MINE) if live
                             else '#9a9a9a')
        label.pack()
        if on_click is not None and live:
            for one in (frame, label):
                one.bind('<Button-1>', lambda _: on_click(card, frame, label))
        frame.pack(side=tk.LEFT, padx=3)
        return frame, label

    def _backs(self, count: int) -> None:
        """The opponent's hand, face down: one back per card it holds."""
        self._clear(self.them)
        tk.Label(self.them, text='the bot ', bg='#2e6b3f', fg='white',
                 font=('Helvetica', 14)).pack(side=tk.LEFT)
        back = self.decks['pile'].back()
        for _ in range(count):
            tk.Label(self.them, image=back, bd=0).pack(side=tk.LEFT, padx=2)

    def _table(self, state) -> None:
        """Everything a seat may see, drawn from its `PlayerState` and the live score."""
        self._score_line(state)
        role = 'dealer' if state.seat is Seat.DEALER else 'pone'
        self.role_label.configure(text=f'you are the {role}')
        self._backs(state.opponent_cards if state.starter is not None
                    else self.size.dealt)
        #: the cut is on the table before the lead, which is the first decision it bears on
        self._clear(self.cut)
        tk.Label(self.cut, text='cut ', bg='#2e6b3f', fg='white',
                 font=('Helvetica', 14)).pack(side=tk.LEFT)
        if state.starter is not None:
            self._card(self.cut, state.starter, deck='pile')
        mine = slot_of(state.seat)
        self._pile([(slot == mine, int(card), count)
                    for (slot, _, count), card in zip(state.public, state.gone)], state.total)
        if state.starter is None:
            self.count_label.configure(text='')
        self._clear(self.counting)

    def _ask(self, serial, kind, state, last) -> None:
        """Draw question `serial` and wire its buttons to answer exactly it."""
        self._clear(self.actions)
        self._clear(self.hand)
        if last:
            self.say(f'-- {last}', 'bad')
        if kind == 'continue':
            self._button('continue', lambda: self._answer(serial, kind, True))
            return
        self.state = state
        self._table(state)
        if kind == 'discard':
            chosen, frames = [], {}

            def pick(card, frame, label):
                if card in chosen:
                    chosen.remove(card)
                    frame.configure(bg=PALE)
                elif len(chosen) < self.size.thrown:
                    chosen.append(card)
                    frame.configure(bg=GOLD)
                throw.configure(state=tk.NORMAL if len(chosen) == self.size.thrown
                                else tk.DISABLED)
            for card in shown(state):
                frames[card] = self._card(self.hand, card, pick)
            throw = self._button(f'throw {self.size.thrown} to the crib',
                                 lambda: self._answer(serial, kind, tuple(sorted(chosen))))
            throw.configure(state=tk.DISABLED)
        else:
            legal = set(state.legal())
            for card in shown(state):
                self._card(self.hand, card,
                           lambda c, *_: self._answer(serial, kind, int(c)),
                           live=card in legal)

    def _button(self, text, command):
        got = ttk.Button(self.actions, text=text, command=command)
        got.pack(side=tk.LEFT, padx=4)
        self._default_command = command
        return got

    def _default(self) -> None:
        """Return presses whichever button is live, as long as there is exactly one."""
        buttons = [one for one in self.actions.winfo_children()
                   if str(one.cget('state')) != tk.DISABLED]
        if len(buttons) == 1:
            buttons[0].invoke()

    def _answer(self, serial, kind, value) -> None:
        """Reply, and kill the question's controls at once so nothing answers it twice."""
        if self.asking is not None and self.asking.answer(serial, kind, value):
            self._clear(self.actions)
            for child in self.hand.winfo_children():
                for one in (child, *child.winfo_children()):
                    one.unbind('<Button-1>')

    # --- the profile -------------------------------------------------------------------------

    def estimate(self) -> None:
        """Re-price the named profile's games off the main thread, and say what they imply."""
        name = self.profile_var.get().strip()
        if not name:
            self.say('name a profile first: type one in the profile box', 'bad')
            return
        profile = Profile.open(name, root=self.profiles)
        self.say(profile.describe(), 'head')
        if not profile.entries:
            return
        self.say(f're-pricing {len(profile.entries)} game(s)...')
        advisor = self.advisor

        def work():
            try:
                words = Profile.phrase(profile.estimate(advisor))
            except Exception as why:  # noqa: BLE001 -- reported in the window
                words = f'{type(why).__name__}: {why}'
            self.post(lambda: [self.say(line) for line in words.splitlines()])
        threading.Thread(target=work, daemon=True).start()

    def close(self) -> None:
        """
        Unwind any worker blocked on a prompt, then go (version_5 §13.10).

        **Tk objects die on the main thread, while their interpreter lives.** A `PhotoImage` or
        a `StringVar` finalised anywhere else raises "main thread is not in main loop", and one
        finalised after `destroy` calls into freed memory -- an abort, not an exception. So the
        worker is joined, everything that holds a Tk object is dropped and collected here, and
        only then is the window destroyed.
        """
        if self.closed:
            return
        self.closed = True
        self.stop()
        if self.worker is not None:
            self.worker.join(timeout=5)
        while not self.ui.empty():
            self.ui.get_nowait()
        self.decks = {}
        self.profile_var = self.mode_var = self.role_var = None
        gc.collect()
        self.root.destroy()
        #: the window, its widgets and this object hold one another, and a cycle is freed by
        #: whichever thread the collector next runs on. **A Tk interpreter freed off the thread
        #: that made it aborts the process**, so the cycle is broken and collected here
        self.__dict__.clear()
        self.closed = True
        gc.collect()


def main(argv=None) -> int:
    ask = argparse.ArgumentParser(description='cribbage, in a window')
    ask.add_argument('--size', choices=sorted(SIZES), default='standard')
    ask.add_argument('--model', default=str(MODEL),
                     help='the EV model, which answers wherever no board model does')
    ask.add_argument('--boards', default=str(BOARDS),
                     help='a walk\'s board models and objective, read from disk as hands need them')
    ask.add_argument('--worlds', type=int, default=200, help='rollouts a lay when pricing')
    got = ask.parse_args(argv)
    size = SIZES[got.size]
    root = tk.Tk()
    app = App(root, lambda: fieldmod.open_field(got.model, size, got.boards), size, got.worlds)
    root.mainloop()
    if not app.closed:
        app.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
