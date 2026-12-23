"""
Card images for the windowed UI (DESIGN.md §12.4).

`resources/cards/` holds one PNG per card, named exactly as `cards.format_cards` renders it —
`AS.png`, `TC.png`, `5H.png` — so a filename is derived from the card rather than from a lookup
table that could drift out of step with the encoding.

**Still no dependency.** §12.4 chose tkinter because it is stdlib, and that survives here:
`tk.PhotoImage` reads and writes PNG directly, and `subsample` scales down. The catch is that
subsample only divides by whole numbers, so a rendered height is quantised — `divisor_for` picks
the divisor landing nearest the request rather than pretending it hit the target.

**Why the images are downsampled once to disk.** The assets are 691x1056, and decoding one at
that size costs ~9.7 ms against ~0.18 ms for an already-small PNG. Scaling at runtime would pay
0.5 s per deck per size on every launch — twice over, since hand cards and pile cards are
different sizes — for a result that is identical every time. So the scaled deck is written once
to `resources/downsampled_cards/<height>/` and loaded from there afterwards, which turns the
same work into 10 ms. The cache is derived data: deleting it costs one rebuild.
"""
import shutil
import tkinter as tk
from pathlib import Path

from version_3.src.core import cards, tables

SOURCE_DIR = tables.RESOURCES / 'cards'
CACHE_DIR = tables.RESOURCES / 'downsampled_cards'

#: the native size of the assets, which sets what divisors are available
NATIVE_WIDTH, NATIVE_HEIGHT = 691, 1056

#: the two sizes the UI asks for: a card in hand, and a card on the table
HAND_HEIGHT = 132
PILE_HEIGHT = 88


def card_name(card: int) -> str:
    return cards.format_cards([int(card)])


def source_path(card: int) -> Path:
    return SOURCE_DIR / f'{card_name(card)}.png'


def available() -> bool:
    """Are the source images present? The UI falls back to text when they are not."""
    return SOURCE_DIR.is_dir() and any(SOURCE_DIR.glob('*.png'))


def missing() -> list:
    """Any card in the deck without an image — a partial set is worse than none."""
    return [int(c) for c in cards.get_deck() if not source_path(int(c)).exists()]


def divisor_for(height: int) -> int:
    """
    The subsample divisor whose result lands closest to `height`.

    Integer-only scaling is the price of staying on stdlib; choosing the nearest divisor rather
    than the first that fits keeps cards from coming out much smaller than asked for.
    """
    return min(range(1, 17), key=lambda divisor: abs(NATIVE_HEIGHT / divisor - height))


def cache_dir(height: int) -> Path:
    """One directory per rendered height, so two sizes never overwrite each other."""
    divisor = divisor_for(height)
    return CACHE_DIR / str(round(NATIVE_HEIGHT / divisor))


def build_cache(height: int, rebuild: bool = False, verbose: bool = False) -> Path:
    """
    Write the whole deck at one size, once. Returns the directory holding it.

    Needs a live Tk root, since `PhotoImage` is a Tk object — the caller is a GUI, so there
    always is one.
    """
    divisor = divisor_for(height)
    directory = cache_dir(height)
    if rebuild and directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)

    built = 0
    for card in (int(c) for c in cards.get_deck()):
        target = directory / f'{card_name(card)}.png'
        if target.exists():
            continue
        source = source_path(card)
        if not source.exists():
            continue
        full = tk.PhotoImage(file=str(source))
        (full.subsample(divisor, divisor) if divisor > 1 else full).write(
            str(target), format='png')
        built += 1
    if verbose and built:
        print(f'downsampled {built} cards to {directory}')
    return directory


class CardImages:
    """
    The deck at one size, loaded from the downsampled cache.

    Holds its own references: tkinter keeps only a weak association between a widget and its
    image, so an image dropped here would be collected and the card would render blank.
    """

    def __init__(self, height: int = HAND_HEIGHT, verbose: bool = False):
        self.divisor = divisor_for(height)
        self.height = round(NATIVE_HEIGHT / self.divisor)
        self.width = round(NATIVE_WIDTH / self.divisor)
        self.directory = build_cache(height, verbose=verbose) if available() else None
        self._cache = {}
        self._back = None

    def get(self, card: int):
        """The image for one card, or `None` if the assets are absent."""
        if self.directory is None:
            return None
        card = int(card)
        if card not in self._cache:
            path = self.directory / f'{card_name(card)}.png'
            if not path.exists():
                return None
            self._cache[card] = tk.PhotoImage(file=str(path))
        return self._cache[card]

    def back(self):
        """
        A face-down card, for an opponent's hand.

        There is no back in the asset set, so this is drawn rather than loaded — a flat
        rectangle, which is enough to say "a card you cannot see".
        """
        if self._back is None:
            image = tk.PhotoImage(width=self.width, height=self.height)
            image.put('#7f1d1d', to=(0, 0, self.width, self.height))
            image.put('#450a0a', to=(2, 2, self.width - 2, self.height - 2))
            self._back = image
        return self._back
