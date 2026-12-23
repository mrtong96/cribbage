"""
The windowed renderer (DESIGN.md §12.4), on tkinter — stdlib, so it adds no dependency.

Like `terminal.py` this is a view over `session.py` and contains no rules (§12.1). What it adds
over the terminal is that the EV surface is *always on screen* rather than printed after the
fact: the regret of every legal action is visible while the decision is being made, which is
what makes the thing a trainer rather than a scoreboard (goal 4).

    python -m version_3.src.gui.tk_app            # play against the solver
    python -m version_3.src.gui.tk_app --spectate

**Threading.** The driver owns the game loop and calls back into the player for each decision,
so a human player has to block — and blocking tkinter's main loop freezes the window. The game
therefore runs on a worker thread and the human player blocks on a `Queue`; the worker never
touches a widget, it posts closures back to the main thread with `after`. That split is the
whole reason this file is more than layout code.
"""
import argparse
import queue
import secrets
import threading
import tkinter as tk
from tkinter import ttk

import numpy as np

from version_3.src.baselines import ladder as ladder_module
from version_3.src.core import cards, tables
from version_3.src.core.seats import DEALER, NON_DEALER, SEAT_NAMES
from version_3.src.game.player import DiscardContext, PlayContext
from version_3.src.gui import session as session_module
from version_3.src.gui import assets as assets_module
from version_3.src.gui import profile as profile_module
from version_3.src.gui.review import (HandSummary, LOW_SUPPORT, MoveKind, Severity,
                                      peg_timeline, standard_error)

#: §12.3's buckets, as colour. Green has to be the default reading — most decisions are fine,
#: and a trainer that paints every move a warning colour teaches nothing.
COLOURS = {
    Severity.FINE: '#2e7d32',
    Severity.SLIGHT: '#ef6c00',
    Severity.ERROR: '#c62828',
}
BACKGROUND = '#12321f'
FELT = '#1b4332'
#: the selection border for a card being thrown to the crib
SELECTED = '#ffd24a'
SELECTED_BORDER = 4


class TkHumanPlayer:
    """
    A `Player` that blocks the worker thread until the window sends a choice.

    Same protocol as every bot (§12.1), so the driver cannot tell the difference and the GUI
    needs no special-cased game loop.

    **Answers are tagged with the question they answer.** A window has buttons on it whether or
    not anything is being asked, so a click can arrive for a question that has already closed —
    a card left on screen after the hand ended, a second press of confirm. An untagged queue
    hands the next `get()` whatever was clicked last, which is how a *rank* once came back as
    the answer to a discard and crashed the review with `int(c) for c in <int>`. So each request
    names its kind, anything queued before it is dropped, and a mismatched answer is ignored
    rather than returned.
    """

    DISCARD, PLAY = 'discard', 'play'

    def __init__(self, app, name: str = 'you'):
        self.app = app
        self.name = name
        self.inbox = queue.Queue()
        #: which question is open, read by the window so a click with nothing pending is a no-op
        self.awaiting = None

    def discard(self, context: DiscardContext) -> tuple[int, int]:
        return self._ask(self.DISCARD, lambda: self.app.prompt_discard(context))

    def play(self, context: PlayContext) -> int:
        return self._ask(self.PLAY, lambda: self.app.prompt_play(context))

    def _ask(self, kind: str, show):
        while True:                       # drop answers to questions that are no longer open
            try:
                self.inbox.get_nowait()
            except queue.Empty:
                break
        self.awaiting = kind
        self.app.post(show)
        while True:
            answered, choice = self.inbox.get()
            if answered == kind:
                self.awaiting = None
                return choice

    def answer(self, kind: str, choice) -> None:
        """Called on the main thread when the human clicks."""
        self.inbox.put((kind, choice))


class CribbageApp:
    """The window. Owns widgets and nothing else."""

    def __init__(self, root, advisors, roster=None, seed: int = None,
                 human_is_dealer: bool = True, spectate: bool = False,
                 hints: bool = False, profile=None, model: str = ''):
        self.root = root
        self.advisors = advisors
        self.roster = roster
        #: a pinned seed replays one exact game, which is what a bug report wants; `None` — the
        #: default — draws a fresh one per game, so "play again" deals a new game rather than
        #: the same one forever
        self.fixed_seed = seed
        self.seed = seed if seed is not None else self._draw_seed()
        self.spectate = spectate
        #: show the EV surface while deciding? Off by default: a trainer that displays the right
        #: answer beside every choice is a copying exercise, and the review after the hand is
        #: what teaches. The panels stay one click away for anyone who wants them.
        self.hints = hints or spectate
        #: when set, every finished game is written to the player's folder (§12.6)
        # a spectated game has no human in it, so recording one into somebody's profile would
        # put games they did not play into their win rate
        self.profile = None if spectate else profile
        self.model = model
        self.human_seat = DEALER if human_is_dealer else NON_DEALER
        self.human = None if spectate else TkHumanPlayer(self)
        self.selected = []
        self.crib_owner = ''
        self.session = None
        self._queue = queue.Queue()
        # built once and cached to disk; see `assets` for why runtime scaling is not used
        self.card_images = assets_module.CardImages(assets_module.HAND_HEIGHT, verbose=True)
        self.pile_images = assets_module.CardImages(assets_module.PILE_HEIGHT)
        self._card_widgets = {}
        self._hand_cards = []
        self.hand_number = 0
        #: set by the main thread when the reader dismisses a hand's breakdown; the worker
        #: waits on it so the next deal is not drawn over a summary still being read
        self._hand_reviewed = threading.Event()

        root.title('cribbage — v3 trainer')
        root.configure(bg=BACKGROUND)
        self._build()
        self._pump()

    # ---------------------------------------------------------------- layout

    def _build(self) -> None:
        root = self.root
        header = tk.Frame(root, bg=BACKGROUND)
        header.pack(fill='x', padx=12, pady=(12, 6))
        self.score = tk.Label(header, text='0 – 0', font=('Helvetica', 20, 'bold'),
                              fg='white', bg=BACKGROUND)
        self.score.pack(side='left')
        self.status = tk.Label(header, text='', font=('Helvetica', 12),
                               fg='#cfe3d4', bg=BACKGROUND)
        self.status.pack(side='right')

        # the top half of the window. Two views share it: the table while a hand is in play, and
        # the show — both hands, the crib and what each counted — while a finished hand is being
        # read. They swap rather than stack, so neither is squeezed into a strip.
        self.table_area = tk.Frame(root, bg=FELT)
        self.table_area.pack(fill='both', expand=True, padx=12, pady=6)

        self.play_view = tk.Frame(self.table_area, bg=FELT)
        self.play_view.pack(fill='both', expand=True)

        top = tk.Frame(self.play_view, bg=FELT)
        top.pack(fill='x', padx=10, pady=(10, 0))
        self.count = tk.Label(top, text='count 0', font=('Helvetica', 14), fg='white', bg=FELT)
        self.count.pack(side='left')
        # the cut is face up from the moment it is turned and counts for every hand, so it
        # belongs on the table rather than only in the summary afterwards
        tk.Label(top, text='   cut', font=('Helvetica', 11), fg='#8fbf9f',
                 bg=FELT).pack(side='left', padx=(18, 4))
        self.cut_row = tk.Frame(top, bg=FELT)
        self.cut_row.pack(side='left')
        # the whole hand's pegging, not just the current count: the engine clears the pile on
        # every 31 and every go, so this is drawn from the kept history instead (§12.2)
        self.pile_row = tk.Frame(self.play_view, bg=FELT)
        self.pile_row.pack(anchor='w', padx=10, pady=(4, 0))
        self.prompt = tk.Label(self.play_view, text='', font=('Helvetica', 12),
                               fg='#ffe9a8', bg=FELT)
        self.prompt.pack(anchor='w', padx=10, pady=(6, 0))
        self.cards_row = tk.Frame(self.play_view, bg=FELT)
        self.cards_row.pack(anchor='w', padx=10, pady=10)

        #: the show, built fresh each hand; packed over `play_view` at the gate
        self.show_view = tk.Frame(self.table_area, bg=FELT)
        #: a replayed mistake. A third view rather than a redraw of `play_view`: a replay is a
        #: record of something already finished, and drawing it over the live table wiped the
        #: hand the game was waiting on, leaving the player with nothing to click.
        self.review_view = tk.Frame(self.table_area, bg=FELT)
        self._active_view = self.play_view

        # three panels: the EV surface during a decision, the pegging log, and the between-hands
        # summary. Tabs rather than one long column so the EV surface stays visible while playing.
        notebook = ttk.Notebook(root)
        notebook.pack(fill='both', expand=True, padx=12, pady=6)
        self.notebook = notebook

        # the default view, deliberately blank: play first, look at the numbers afterwards
        self.blank = tk.Frame(notebook, bg=BACKGROUND)
        notebook.add(self.blank, text='table')
        tk.Label(self.blank,
                 text='no hints.\n\nThe other tabs hold the solver\'s view — what each option '
                      'is worth,\nthe pegging log, the points each hand scored, and every '
                      'decision it faults.\nThey are there when you want them; playing without '
                      'them is the point.',
                 font=('Helvetica', 11), fg='#8d9f93', bg=BACKGROUND,
                 justify='left').pack(anchor='w', padx=16, pady=16)

        panel = tk.Frame(notebook, bg=BACKGROUND)
        notebook.add(panel, text='options')
        self.table = ttk.Treeview(panel, columns=('ev', 'regret', 'detail'),
                                  show='tree headings', height=8)
        self.table.heading('#0', text='option')
        self.table.heading('ev', text='EV')
        self.table.heading('regret', text='gives up')
        self.table.heading('detail', text='breakdown')
        self.table.column('#0', width=140)
        self.table.column('ev', width=80, anchor='e')
        self.table.column('regret', width=80, anchor='e')
        self.table.column('detail', width=380)
        self.table.pack(fill='both', expand=True)
        for severity, colour in COLOURS.items():
            self.table.tag_configure(severity.name, foreground=colour)

        # the pegging log, with a running total per role and the count resets marked
        peg_panel = tk.Frame(notebook, bg=BACKGROUND)
        notebook.add(peg_panel, text='pegging log')
        self.peg_log = ttk.Treeview(
            peg_panel, columns=('card', 'count', 'points', 'why', 'dealer', 'pone'),
            show='tree headings', height=8)
        for column, heading, width in (
                ('#0', 'who', 110), ('card', 'card', 60), ('count', 'count', 60),
                ('points', 'pts', 50), ('why', 'why', 100),
                ('dealer', 'dealer', 70), ('pone', 'non-dealer', 80)):
            self.peg_log.heading(column, text=heading)
            self.peg_log.column(column, width=width,
                                anchor='w' if column == '#0' else 'e')
        self.peg_log.tag_configure('reset', foreground='#8d9f93')
        self.peg_log.tag_configure('scored', foreground='#2e7d32')
        self.peg_log.pack(fill='both', expand=True)

        # where each hand's points came from, by phase and by role
        summary_panel = tk.Frame(notebook, bg=BACKGROUND)
        notebook.add(summary_panel, text='hand summary')
        self.summary = ttk.Treeview(
            summary_panel, columns=('heels', 'peg', 'show', 'crib', 'total', 'board'),
            show='tree headings', height=8)
        for column, heading, width in (
                ('#0', 'hand', 150), ('heels', 'his heels', 80), ('peg', 'pegging', 80),
                ('show', 'the show', 80), ('crib', 'the crib', 80),
                ('total', 'total', 70), ('board', 'board', 70)):
            self.summary.heading(column, text=heading)
            self.summary.column(column, width=width,
                                anchor='w' if column == '#0' else 'e')
        self.summary.tag_configure('dealer_row', foreground='#cfe3d4')
        self.summary.pack(fill='both', expand=True)

        # every faulted decision so far, worst first
        mistakes_panel = tk.Frame(notebook, bg=BACKGROUND)
        notebook.add(mistakes_panel, text='mistakes')
        self.mistakes = ttk.Treeview(
            mistakes_panel, columns=('who', 'played', 'best', 'cost', 'verdict', 'note'),
            show='tree headings', height=8)
        for column, heading, width in (
                ('#0', 'when', 150), ('who', 'who', 90), ('played', 'played', 110),
                ('best', 'best was', 110), ('cost', 'gave up', 70),
                ('verdict', 'verdict', 90), ('note', '', 110)):
            self.mistakes.heading(column, text=heading)
            self.mistakes.column(column, width=width,
                                 anchor='w' if column in ('#0', 'note') else 'e')
        for severity, colour in COLOURS.items():
            self.mistakes.tag_configure(severity.name, foreground=colour)
        self.mistakes.tag_configure('reset', foreground='#8d9f93')
        self.mistakes.bind('<<TreeviewSelect>>', self._on_mistake_selected)
        self.mistakes.pack(fill='both', expand=True)
        #: row id -> the review it lists, so a click can put that position back on the table
        self._mistake_rows = {}

        self.caveat = tk.Label(root, text='', font=('Helvetica', 10), fg='#ffcc80',
                               bg=BACKGROUND, justify='left', wraplength=760)
        self.caveat.pack(anchor='w', padx=12)

        controls = tk.Frame(root, bg=BACKGROUND)
        controls.pack(fill='x', padx=12, pady=10)
        self.start = tk.Button(controls, text='start', command=self.start_game)
        self.start.pack(side='left')
        self.confirm = tk.Button(controls, text='confirm discard', state='disabled',
                                 command=self._confirm_discard)
        if not self.spectate:
            self.confirm.pack(side='left', padx=6)
        # shown only between hands, in place of the discard button
        self.continue_button = tk.Button(controls, text='continue to the next hand',
                                         state='disabled', command=self._continue_after_hand)
        # shown only while a past position is on screen, so there is always a way back
        self.back_button = tk.Button(controls, text='back to the game',
                                     command=self._leave_review)
        tk.Button(controls, text='quit', command=self.root.destroy).pack(side='right')

    @staticmethod
    def _draw_seed() -> int:
        """A fresh seed, from the OS rather than from any seeded generator."""
        return secrets.randbits(32)

    # ---------------------------------------------------------------- threading

    def post(self, action) -> None:
        """Called from the worker thread; runs `action` on the main thread."""
        self._queue.put(action)

    def _pump(self) -> None:
        while True:
            try:
                action = self._queue.get_nowait()
            except queue.Empty:
                break
            action()
        self.root.after(50, self._pump)

    def start_game(self) -> None:
        """Start a game, clearing anything left over from the last one."""
        self.start.configure(state='disabled')
        self.seed = self.fixed_seed if self.fixed_seed is not None else self._draw_seed()
        # shown so a game worth reporting can be replayed exactly: `--seed <n>`
        self.status.configure(text=f'playing…   seed {self.seed}')
        self.hand_number = 0
        for tree in (self.summary, self.mistakes, self.peg_log):
            for row in tree.get_children():
                tree.delete(row)
        self._continue_after_hand()          # clears the table and re-arms the gate
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        roster = self.roster
        if self.spectate:
            players = {DEALER: roster.full, NON_DEALER: roster.peg_simple}
        else:
            players = {self.human_seat: self.human, 1 - self.human_seat: roster.full}

        game_log = None
        if self.profile is not None:
            game_log = self.profile.new_log(
                opponent=getattr(roster.full, 'name', 'solver'), seed=self.seed,
                model=self.model)

        self.session = session_module.Session(
            players, self.advisors, np.random.default_rng(self.seed),
            on_hand=self.on_hand_finished, game_log=game_log)
        self.session.play()

        if self.profile is not None:
            # written before the summary is posted, so a window closed on the result still keeps
            # the game; an *abandoned* game is deliberately not recorded, since a half-played
            # game would skew a win rate the player is tracking
            self.profile.record(
                self.session.result, self.session.review, game_log,
                seed=self.seed, human_seat=self.human_seat,
                first_dealer=self.session.first_dealer,
                opponent=getattr(roster.full, 'name', 'solver'), model=self.model)
        self.post(self._show_summary)

    # ---------------------------------------------------------------- prompts

    def prompt_discard(self, context: DiscardContext) -> None:
        self.selected = []
        # whose crib it is decides the whole discard, so it is part of every prompt below and
        # not just the first one — it was previously overwritten the moment a card was picked
        self.crib_owner = 'your crib' if context.is_dealer else "their crib"
        self.prompt.configure(text=self._discard_prompt())
        self._set_score(context.scores)
        self._show_cards(context.hand, self._toggle_card)
        self.confirm.configure(state='disabled')
        if self.advisors.discard is not None:
            self._fill_options(self.advisors.discard.review(context))
        self._show_options_if_wanted()

    def prompt_play(self, context: PlayContext) -> None:
        hand = context.hand
        legal = set(context.legal_plays())
        self.count.configure(text=f'count {hand.count}')
        self._show_cut(context.starter)
        # a go is the opponent telling you they cannot play; the engine simply hands the turn
        # back, so without saying so the player sees two turns in a row and no reason for it
        said_go = hand.said_go(1 - hand.to_act)
        self.prompt.configure(
            text='they say go — play on while you can' if said_go else 'play a card')
        self._set_score(context.scores)
        self._show_pile(hand.history)
        self._fill_peg_log(hand.history)

        own = sorted(context.own_cards, key=lambda card: card & 15)
        remaining = list(hand.hands[context.seat])
        shown = []
        for card in own:                       # show suits, but only for cards still held
            rank = card & 15
            if rank in remaining:
                remaining.remove(rank)
                shown.append(card)
        self._show_cards(shown, self._play_card, enabled={c for c in shown if (c & 15) in legal})

        if self.advisors.pegging is not None:
            self._fill_options(self.advisors.pegging.review(context))
        self._show_options_if_wanted()

    def _show_cards(self, hand, command=None, enabled=None) -> None:
        """
        The player's hand, as card faces.

        Each card is a button inside a frame, and the *frame* is the selection border: it is
        repainted and its padding grows when the card is picked. Tk's own `highlightthickness`
        is unreliable for this — on macOS a button's highlight ring is drawn by the native
        theme and frequently does not show at all — so the border is a widget we control.

        Each button keeps its own reference to its image. tkinter holds only a weak association
        between a widget and its `PhotoImage`, so an image not referenced from Python is
        collected and the button renders blank, which looks like a missing asset rather than a
        lifetime bug.
        """
        for child in self.cards_row.winfo_children():
            child.destroy()
        self._card_widgets = {}
        self._hand_cards = self.by_rank(hand)

        for card in self._hand_cards:
            playable = command is not None and (enabled is None or card in enabled)
            image = self.card_images.get(card)
            border = tk.Frame(self.cards_row, bg=FELT)
            button = tk.Button(
                border, state='normal' if playable else 'disabled',
                command=(lambda c=card: command(c)) if command is not None else None,
                bg=FELT, activebackground='#fff3c4', bd=0, highlightthickness=0,
                **({'image': image} if image is not None
                   else {'text': cards.format_cards([card]), 'width': 4,
                         'font': ('Helvetica', 14)}),
            )
            button.image = image          # keep it alive; see the docstring
            button.pack()
            border.pack(side='left', padx=4, pady=2)
            self._card_widgets[card] = border
            self._restyle_card(card)

    def _restyle_card(self, card: int) -> None:
        """Paint one card's border according to whether it is currently selected."""
        border = self._card_widgets.get(card)
        if border is None:
            return
        selected = card in self.selected
        border.configure(bg=SELECTED if selected else FELT)
        # the border is the frame's padding, so it has to grow to be visible at all
        for child in border.winfo_children():
            child.pack_configure(padx=SELECTED_BORDER if selected else 0,
                                 pady=SELECTED_BORDER if selected else 0)

    def _toggle_card(self, card: int) -> None:
        """
        Pick or unpick a card for the crib.

        Redrawing the border here is the point: selection state that is not pushed back onto the
        widgets is invisible, and an earlier version computed the highlight only while building
        the row — so it could never change and the border never appeared.
        """
        if card in self.selected:
            self.selected.remove(card)
        elif len(self.selected) < 2:
            self.selected.append(card)
        else:
            return                      # already holding two; unpick one first

        self._restyle_card(card)
        self.confirm.configure(state='normal' if len(self.selected) == 2 else 'disabled')
        self.prompt.configure(text=self._discard_prompt())

    def _discard_prompt(self) -> str:
        """
        What to say while cards are being picked — always naming whose crib they go to.

        The choice is different in kind depending on the answer: cards thrown to your own crib
        are yours to score, and cards thrown to theirs are a gift. A player who loses track of
        which it is has lost the only thing that makes the decision make sense, so the note
        stays on screen for every state rather than only the first one.
        """
        crib = getattr(self, 'crib_owner', '')
        suffix = f'  ({crib})' if crib else ''
        if not self.selected:
            return f'choose two to throw{suffix}'
        thrown = cards.format_cards(self.selected)
        if len(self.selected) == 1:
            return f'throwing {thrown} — pick one more{suffix}'
        return f'throwing {thrown}{suffix}'

    def _confirm_discard(self) -> None:
        if len(self.selected) != 2 or self.human.awaiting != TkHumanPlayer.DISCARD:
            return
        chosen = tuple(self.selected)
        self.selected = []
        self.confirm.configure(state='disabled')
        # show the four that were kept, not the six that were dealt: the thrown pair is in the
        # crib now, and the same staleness that left a played card on the table applies here
        self._show_cards([card for card in self._hand_cards if card not in chosen])
        self.human.answer(TkHumanPlayer.DISCARD, chosen)

    def _play_card(self, card: int) -> None:
        """
        Play a card, and take it off the hand immediately.

        The hand is otherwise only redrawn when the player is next prompted — and after their
        *final* card there is no next prompt, so the card they just played stayed on screen
        beside its own image in the pile for the rest of the hand.
        """
        if self.human.awaiting != TkHumanPlayer.PLAY:
            return                           # nothing is being asked; a stale card was clicked
        remaining = [c for c in self._hand_cards if c != card]
        self._show_cards(remaining)          # no command: nothing is playable until prompted
        self.human.answer(TkHumanPlayer.PLAY, card & 15)

    def _peg_strip(self, parent, history, counts: bool = False) -> None:
        """
        Every card played this hand, in order, with the count resets marked.

        `hand.pile` is cleared on each 31 and each go, because the rules only score against the
        live count — rendering it shows one fragment and drops the rest of the hand, so this
        walks the kept history instead. `counts` adds the running count and the points under
        each card, which the show wants and the live table does not.

        One renderer, because the table and the show drew this the same way from two copies of
        the loop, and a fix to either would have left the other behind.
        """
        for child in parent.winfo_children():
            child.destroy()
        if not history:
            tk.Label(parent, text='—', fg='#d7ffe3', bg=FELT).pack(side='left')
            return

        for entry in history:
            if entry.rank is None:                       # a go or the last card
                text = (f'{entry.reason.name.lower().replace("_", " ")} +{entry.points}'
                        if counts else 'go')
                tk.Label(parent, text=text, font=('Helvetica', 9, 'bold'),
                         fg='#ffe9a8', bg=FELT).pack(side='left', padx=3)
                continue
            if entry.starts_count and entry is not history[0]:
                tk.Frame(parent, bg='#ffe9a8', width=2,
                         height=self.pile_images.height).pack(side='left', padx=5, fill='y')

            holder = tk.Frame(parent, bg=FELT) if counts else parent
            image = self.pile_images.get(entry.card) if entry.card is not None else None
            if image is not None:
                label = tk.Label(holder, image=image, bd=0, bg=FELT)
                label.image = image
            else:
                # the rank as text — never a card face. A rank's suit bits are zero and suit
                # zero is clubs, so drawing one as a card asserts a card nobody played.
                label = tk.Label(holder, text=cards.RANKS[entry.rank],
                                 font=('Courier', 15, 'bold'), fg='#d7ffe3', bg=FELT,
                                 width=2, height=2, relief='groove', bd=1)
            if counts:
                label.pack()
                tk.Label(holder,
                         text=(f'+{entry.points}' if entry.points else str(entry.count_after)),
                         font=('Helvetica', 9, 'bold' if entry.points else 'normal'),
                         fg='#ffe9a8' if entry.points else '#8fbf9f', bg=FELT).pack()
                holder.pack(side='left', padx=1)
            else:
                label.pack(side='left', padx=1)

    def _show_pile(self, history) -> None:
        """The live table's view of the pegging so far."""
        self._peg_strip(self.pile_row, history)

    def _show_cut(self, starter) -> None:
        """The shared card, on the table for the whole hand."""
        for child in self.cut_row.winfo_children():
            child.destroy()
        if starter is None:
            return
        image = self.pile_images.get(starter)
        if image is not None:
            label = tk.Label(self.cut_row, image=image, bd=0, bg=FELT)
            label.image = image
        else:
            label = tk.Label(self.cut_row, text=cards.format_cards([starter]),
                             font=('Courier', 13), fg='#d7ffe3', bg=FELT)
        label.pack()

    # `_card_for` used to guess a suit for cards the viewer did not play, falling back to the
    # bare rank. A rank's suit bits are zero and suit 0 is clubs, so every opponent card drew as
    # a club and the pile could show two aces of clubs at once — a position that cannot exist.
    # The suit is not the display's to invent: `driver.play_hand` records the card that was
    # actually played, and anything without one is drawn as text.

    # ---------------------------------------------------------------- the EV panel

    def _show_options_if_wanted(self) -> None:
        """Bring the EV surface up for this decision, but only if hints were asked for."""
        if self.hints:
            self.notebook.select(self.table.master)

    def _clear(self) -> None:
        for row in self.table.get_children():
            self.table.delete(row)

    def _fill_options(self, review, chosen_marker: bool = False) -> None:
        """
        The EV surface for one decision.

        Every option panel in the window goes through here — the discard prompt, the pegging
        prompt and a replayed mistake — because they differ only in what the detail column says
        and whether a choice has been made yet. Three near-identical loops is how the discard
        panel came to bucket severity without the evidence test the other two applied.
        """
        self._clear()
        for option in review.options:
            if option.breakdown:
                detail = ('hand {hand:5.2f}   crib {crib:+5.2f}   heels {heels:+5.2f}   '
                          'peg {peg:+5.2f}').format(**option.breakdown)
            elif option.support < LOW_SUPPORT:
                detail = f'thin: {option.support:.0f} visits behind this'
            else:
                detail = ''
            mark = ('  <- played' if chosen_marker and option.action == review.chosen else '')
            stderr = standard_error(review.best.support, option.support)
            self.table.insert('', 'end', text=f'{option.label}{mark}',
                              values=(f'{option.ev:+.2f}', f'{option.regret:.2f}', detail),
                              tags=(Severity.of(option.regret, stderr).name,))
        self.caveat.configure(text='  '.join(review.caveats()))

    def _fill_peg_log(self, history) -> None:
        """The pegging log: every play this hand, with a running total per role."""
        for row in self.peg_log.get_children():
            self.peg_log.delete(row)
        for row in peg_timeline(history):
            if row['starts_count'] and self.peg_log.get_children():
                self.peg_log.insert('', 'end', text='— new count —',
                                    values=('', '', '', '', '', ''), tags=('reset',))
            self.peg_log.insert(
                '', 'end', text=SEAT_NAMES[row['seat']],
                values=(row['card'] or '—', row['count'],
                        f'+{row["points"]}' if row['points'] else '',
                        row['reason'], row['running'][DEALER], row['running'][NON_DEALER]),
                tags=('scored',) if row['points'] else ())

    def on_hand_finished(self, result, board) -> None:
        """
        Called on the worker thread after each hand.

        It **blocks** until the summary is dismissed. The hand's cards, pile and pegging log stay
        on screen while the breakdown is being read — clearing them the instant the last card
        falls would take the evidence away exactly when the reader wants it — and the next deal
        is only drawn once the reader says go on.
        """
        # the session is absent only when this is driven directly, as a test does
        priced = [] if self.session is None else [
            move for move in self.session.review.moves if move.hand_no == self.hand_number]
        summary = HandSummary.of(result, board.scores, reviews=priced)
        self._hand_reviewed.clear()
        self.post(lambda: self._present_summary(summary))
        self._hand_reviewed.wait()

    def _present_summary(self, summary: HandSummary) -> None:
        """Show the finished hand's breakdown and wait for the reader to confirm it."""
        self.hand_number += 1
        for role in (DEALER, NON_DEALER):
            phases = summary.by_phase[role]
            self.summary.insert(
                '', 'end', text=f'hand {self.hand_number}  {SEAT_NAMES[role]}',
                values=(phases['heels'] or '', phases['peg'] or '', phases['show'] or '',
                        phases['crib'] or '', summary.totals[role], summary.running[role]),
                tags=('dealer_row',) if role == DEALER else ())
        self.summary.see(self.summary.get_children()[-1])
        self._fill_peg_log(summary.history)
        self._fill_mistakes()
        # spectating never calls `prompt_play`, so this is the only thing that draws the table
        # there; in a human game it redraws the finished hand rather than a half-dealt next one
        self._show_pile(summary.history)
        self._clear_hand()
        self._show_hand_summary(summary)

        dealer, pone = summary.totals[DEALER], summary.totals[NON_DEALER]
        self.prompt.configure(
            text=f'hand {self.hand_number}: dealer {dealer}, non-dealer {pone} — '
                 f'see the summary tab, then continue')
        self.notebook.select(self.summary.master)   # points scored, not solver advice
        self.confirm.pack_forget()
        self.continue_button.pack(side='left', padx=6)
        self.continue_button.configure(state='normal')

    # ---------------------------------------------------------------- the show

    @staticmethod
    def by_rank(deck) -> list:
        """A hand in the order a player holds it. Never used on the pile, which is a sequence."""
        return sorted(deck, key=lambda card: (card & 0xF, card >> 4))

    def _card_strip(self, parent, deck, images, separator_after=()) -> tk.Frame:
        """A row of card faces, with optional dividers after given positions."""
        row = tk.Frame(parent, bg=FELT)
        for index, card in enumerate(deck):
            image = images.get(card) if card is not None else None
            if image is not None:
                label = tk.Label(row, image=image, bd=0, bg=FELT)
                label.image = image
            else:
                label = tk.Label(row, text='?', bg=FELT, fg='#d7ffe3')
            label.pack(side='left', padx=1)
            if index in separator_after:
                tk.Frame(row, bg='#ffe9a8', width=2,
                         height=images.height).pack(side='left', padx=6, fill='y')
        return row

    def _build_show_view(self, summary: HandSummary) -> None:
        """
        Everything that happened in one hand, in the top half of the window.

        The point is that nothing about the hand needs to be reconstructed from memory or from
        another tab: the pegging as it was played, both hands and the crib as they were counted,
        the starter beside each of them, and what every phase was worth to whom.
        """
        for child in self.show_view.winfo_children():
            child.destroy()

        head = tk.Frame(self.show_view, bg=FELT)
        head.pack(fill='x', padx=10, pady=(8, 2))
        tk.Label(head, text=f'hand {self.hand_number}', font=('Helvetica', 15, 'bold'),
                 fg='white', bg=FELT).pack(side='left')
        tk.Label(head, text=f'   dealer {summary.totals[DEALER]}   '
                            f'non-dealer {summary.totals[NON_DEALER]}',
                 font=('Helvetica', 13), fg='#ffe9a8', bg=FELT).pack(side='left')
        tk.Label(head, text=f'board {summary.running[DEALER]} – {summary.running[NON_DEALER]}  ',
                 font=('Helvetica', 11), fg='#8fbf9f', bg=FELT).pack(side='right')

        # --- the pegging, in full, with the count resets marked
        peg = tk.Frame(self.show_view, bg=FELT)
        peg.pack(fill='x', padx=10, pady=(4, 2))
        scored = summary.pegged
        tk.Label(peg, text=f'pegging     dealer {scored[DEALER]}   '
                           f'non-dealer {scored[NON_DEALER]}',
                 font=('Helvetica', 11, 'bold'), fg='#cfe3d4', bg=FELT).pack(anchor='w')

        strip = tk.Frame(peg, bg=FELT)
        strip.pack(anchor='w', pady=2)
        self._peg_strip(strip, summary.history, counts=True)

        # --- what each of the three counted, with the starter beside it
        starter = summary.starter
        for label, deck, points in (
                ('non-dealer', summary.keeps[NON_DEALER],
                 [('the show', summary.by_phase[NON_DEALER]['show'])]),
                ('dealer', summary.keeps[DEALER],
                 [('the show', summary.by_phase[DEALER]['show']),
                  ('his heels', summary.by_phase[DEALER]['heels'])]),
                ('crib', summary.crib,
                 [('the crib', summary.by_phase[DEALER]['crib'])])):
            line = tk.Frame(self.show_view, bg=FELT)
            line.pack(fill='x', padx=10, pady=1)
            tk.Label(line, text=label, font=('Helvetica', 11, 'bold'), fg='#cfe3d4', bg=FELT,
                     width=11, anchor='w').pack(side='left')
            # the starter counts for all three hands, so it is shown with each of them
            # the starter is not part of the hand, so it stays last rather than sorting into it
            self._card_strip(line, self.by_rank(deck) + [starter], self.pile_images,
                             separator_after=(3,)).pack(side='left')
            for name, value in points:
                if name == 'his heels' and not value:
                    continue
                tk.Label(line, text=f'   {name} {value}', font=('Helvetica', 12),
                         fg='white' if value else '#8fbf9f',
                         bg=FELT).pack(side='left', padx=(8, 0))

    def _show_hand_summary(self, summary: HandSummary) -> None:
        """Swap the table out for the show, which needs the room (§12.5)."""
        self._build_show_view(summary)
        self._active_view = self.show_view
        self._swap_to(self.show_view)

    def _on_mistake_selected(self, event=None) -> None:
        """Put the table back the way it was when the selected decision was made (§12.2)."""
        selected = self.mistakes.selection()
        if not selected:
            return
        move = self._mistake_rows.get(selected[0])
        if move is not None:
            self.replay_move(move)

    def replay_move(self, move) -> None:
        """
        Show the position a decision was made in, without disturbing the game (§12.5).

        This draws into its own view. An earlier version redrew the live table instead, so
        opening a past mistake mid-game replaced the hand the player was being asked to play —
        and since a replay has no buttons, that left no way to carry on. A record of something
        already finished must never be able to take the game away from you.
        """
        snapshot = move.snapshot
        for child in self.review_view.winfo_children():
            child.destroy()

        head = tk.Frame(self.review_view, bg=FELT)
        head.pack(fill='x', padx=10, pady=(10, 2))
        verdict = ('best' if move.is_best
                   else f'{move.severity.value} — gave up {move.regret:.2f}')
        tk.Label(head, text=f'hand {move.hand_no + 1}, {move.kind.value} '
                            f'as {move.role_name or "?"}',
                 font=('Helvetica', 15, 'bold'), fg='white', bg=FELT).pack(side='left')
        tk.Label(head, text=f'   played {move.chosen_option.label}   '
                            f'best was {move.best.label}   [{verdict}]',
                 font=('Helvetica', 12), fg='#ffe9a8', bg=FELT).pack(side='left')

        if snapshot is None:
            tk.Label(self.review_view, text='no position was recorded for this decision',
                     font=('Helvetica', 12), fg='#8fbf9f', bg=FELT).pack(anchor='w', padx=10)
        else:
            if snapshot.history:
                tk.Label(self.review_view, text=f'the pile then — count {snapshot.count}',
                         font=('Helvetica', 11, 'bold'), fg='#cfe3d4',
                         bg=FELT).pack(anchor='w', padx=10, pady=(6, 0))
                self._card_strip(
                    self.review_view,
                    [entry.card for entry in snapshot.history if entry.card is not None],
                    self.pile_images).pack(anchor='w', padx=10, pady=2)
            tk.Label(self.review_view,
                     text='held then' if snapshot.history else 'dealt then',
                     font=('Helvetica', 11, 'bold'), fg='#cfe3d4',
                     bg=FELT).pack(anchor='w', padx=10, pady=(8, 0))
            # sorted the way the hand is shown everywhere else; the snapshot keeps them in
            # whatever order they were dealt, which reads as a different hand entirely
            self._card_strip(self.review_view, self.by_rank(snapshot.hand),
                             self.card_images).pack(anchor='w', padx=10, pady=2)

        self._swap_to(self.review_view)
        self.back_button.pack(side='left', padx=6)

        self._fill_options(move, chosen_marker=True)

    def _show_play_view(self) -> None:
        self._active_view = self.play_view
        self._swap_to(self.play_view)

    def _swap_to(self, view) -> None:
        """Exactly one of the three views occupies the table area at a time."""
        for other in (self.play_view, self.show_view, self.review_view):
            if other is not view:
                other.pack_forget()
        view.pack(fill='both', expand=True)

    def _leave_review(self) -> None:
        """Put back whatever was on the table before a past position was opened."""
        self.back_button.pack_forget()
        self._swap_to(self._active_view)
        self.mistakes.selection_remove(*self.mistakes.selection())

    def _clear_hand(self) -> None:
        """
        Empty the hand row.

        Called when pegging ends, and it fixes two things at once. The row is only redrawn when
        the player is next prompted, so after their final card the card they had just played
        stayed on screen beside its own image in the pile. Worse, those leftover buttons were
        still *live*: clicking one queued a rank as an answer to a question that had already
        closed, which the next hand then read as its discard.
        """
        for child in self.cards_row.winfo_children():
            child.destroy()
        self._card_widgets = {}
        self._hand_cards = []

    def _continue_after_hand(self) -> None:
        """Clear the finished hand off the table, then let the worker deal the next one."""
        self.continue_button.configure(state='disabled')
        self.continue_button.pack_forget()
        if not self.spectate:
            self.confirm.pack(side='left', padx=6)

        self._show_play_view()
        for row in (self.cards_row, self.pile_row, self.cut_row):
            for child in row.winfo_children():
                child.destroy()
        self._card_widgets = {}
        self._hand_cards = []
        self.selected = []
        self._clear()
        self._fill_peg_log(())
        self.count.configure(text='count 0')
        self.prompt.configure(text='')
        self.caveat.configure(text='')
        self.notebook.select(0)
        self._hand_reviewed.set()

    def _fill_mistakes(self) -> None:
        """
        Every decision so far that the solver faults, worst first (§12.2, §12.3).

        Ranked by `confident_regret`, not raw regret: an unvisited pegging key is free to differ
        from its neighbour by whatever the heuristic prior said, so ranking by size alone fills
        the top of this catalogue with the estimates the model knows least about. Sub-noise
        regrets never appear at all — they are not mistakes.
        """
        for row in self.mistakes.get_children():
            self.mistakes.delete(row)
        self._mistake_rows = {}
        if self.session is None:
            return

        seats = (self.human_seat,) if not self.spectate else (DEALER, NON_DEALER)
        found = []
        for seat in seats:
            found += [move for move in self.session.review.for_seat(seat)
                      if move.severity is not Severity.FINE]
        # confident_regret first, raw regret as the tiebreaker: thin-evidence findings all have
        # a confident_regret of exactly zero, so without the second key they would come out in
        # whatever order the seats happened to be walked in and read as unsorted
        found.sort(key=lambda move: (move.confident_regret, move.regret), reverse=True)

        for move in found:
            best = move.best
            row = self.mistakes.insert(
                '', 'end', text=f'hand {move.hand_no + 1}  {move.kind.value}',
                values=(move.role_name or f'seat {move.seat}', move.chosen_option.label,
                        best.label,
                        f'{move.regret:.2f}', move.severity.value,
                        '' if move.well_evidenced else 'thin evidence'),
                tags=(move.severity.name,))
            self._mistake_rows[row] = move

        if found:
            # the raw sum, not the confidence-adjusted one: every thin-evidence finding has a
            # confident_regret of zero, so that total reads 0.00 whenever the catalogue is
            # entirely thin — which is exactly when it would be most misread as "no mistakes"
            total = sum(move.regret for move in found)
            solid = sum(1 for move in found if move.well_evidenced)
            self.mistakes.insert(
                '', 'end', text=f'{len(found)} above noise',
                values=('', '', '', f'{total:.2f}', '',
                        f'{solid} well evidenced'), tags=('reset',))

    def _set_score(self, scores) -> None:
        mine, theirs = scores[self.human_seat], scores[1 - self.human_seat]
        self.score.configure(text=f'you {mine} – {theirs} solver' if not self.spectate
                             else f'{scores[DEALER]} – {scores[NON_DEALER]}')

    def _show_summary(self) -> None:
        """The game is over: the headline totals, with the detail left in the mistakes tab."""
        result = self.session.result
        self.prompt.configure(text='')
        self.status.configure(text=f'{SEAT_NAMES[result.winner]} wins '
                                   f'{result.scores[result.winner]}–'
                                   f'{result.scores[1 - result.winner]}   '
                                   f'seed {self.seed}')
        self._clear()
        seat = self.human_seat if not self.spectate else DEALER
        review = self.session.review
        self.table.insert('', 'end', text='total given up', values=(
            '', f'{review.counted_regret(seat):.2f}',
            f'{review.counted_regret(seat, MoveKind.DISCARD):.2f} in discards, '
            f'{review.counted_regret(seat, MoveKind.PLAY):.2f} in pegging'))
        self._fill_mistakes()
        self.notebook.select(self.mistakes.master)
        if self.profile is not None:
            self.caveat.configure(text=self.profile.describe().replace('\n', '   '))
        self.start.configure(state='normal', text='play again')


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=None,
                        help='pin the deal for a reproducible game; omit for a new one each time')
    parser.add_argument('--model', default=None)
    parser.add_argument('--spectate', action='store_true')
    parser.add_argument('--hints', action='store_true',
                        help="open on the solver's view; by default you play unaided")
    parser.add_argument('--profile', default=None,
                        help='record every finished game under '
                             'resources/game_logs/gui_user_profile_<name>')
    parser.add_argument('--as-pone', action='store_true')
    args = parser.parse_args(argv)

    advisors = session_module.load_advisors(args.model, verbose=True)
    roster = (ladder_module.build_roster(model=args.model) if args.model
              else ladder_module.build_roster())

    root = tk.Tk()
    profile = None
    if args.profile:
        profile = profile_module.Profile.open(args.profile)
        print(profile.describe())
        print(f'recording to {profile.directory}')

    CribbageApp(root, advisors, roster, seed=args.seed,
                human_is_dealer=not args.as_pone, spectate=args.spectate, hints=args.hints,
                profile=profile, model=args.model or tables.DEFAULT_MODEL)
    root.mainloop()


if __name__ == '__main__':
    main()
