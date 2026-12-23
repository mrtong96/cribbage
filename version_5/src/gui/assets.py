"""
Card images for the windowed renderer (DESIGN.md §13.3).

`resources/cards/` holds one PNG per card, named as `rules.cards.render` names it -- `AS.png`,
`TC.png`, `5H.png` -- so a filename is derived from the card rather than from a table that could
drift out of step with the encoding. The images came from version_3, whose rank and suit symbols
are the same letters even though its suit *order* differs; the symbol is what the filename uses, so
they carry without renaming.

**Still no dependency, and better where there is one.** §13.3 chose tkinter because it is stdlib,
and the deck must render without anything else installed -- so `tk.PhotoImage.subsample` is the
floor. It is also nearest-neighbour: it throws away seven of every eight rows and columns to reach
a card in hand, which is what makes the pips and the court cards hard to read. Pillow resamples
the same source with a Lanczos filter, which weighs every pixel it discards instead.

So the deck is built from the **full-resolution source** either way and the filter is whichever is
available. `resampler` says which, the cache directory is named for it, and a deck built one way
is never read as though it were the other. Losing Pillow costs sharpness and nothing else.

**The scaled deck is written once to disk.** The assets are 691x1056 and decoding one at that size
costs far more than decoding an already-small PNG, so scaling at runtime would pay that cost per
deck per size on every launch -- twice over, since a card in hand and a card on the table are
different sizes -- for a result identical every time. The cache is derived data: deleting it costs
one rebuild.
"""
from __future__ import annotations

import pathlib
import shutil

from version_5.src.rules import cards as cardmod
from version_5.src.rules.size import STANDARD, Size
from version_5.src.store import artifact

#: the native size of the assets, which is what sets the divisors available
NATIVE_WIDTH, NATIVE_HEIGHT = 691, 1056

#: the three sizes the renderer asks for: a card in hand, a card on the table, and a card in the
#: counting. Large enough that a rank and a suit read at a glance, which is the whole job of the
#: picture -- and no larger, because the whole hand has to be on screen at once
HAND_HEIGHT = 168
PILE_HEIGHT = 104
SHOW_HEIGHT = 78


def source_dir(root=None) -> pathlib.Path:
    return (artifact.RESOURCES if root is None else pathlib.Path(root)) / 'cards'


def cache_root(root=None) -> pathlib.Path:
    return (artifact.RESOURCES if root is None else pathlib.Path(root)) / 'cards_scaled'


def card_name(card: int, size: Size = STANDARD) -> str:
    return cardmod.render(int(card), size)


def source_path(card: int, size: Size = STANDARD, root=None) -> pathlib.Path:
    return source_dir(root) / f'{card_name(card, size)}.png'


def available(size: Size = STANDARD, root=None) -> bool:
    """Whether the images are present. The renderer falls back to text when they are not."""
    return source_dir(root).is_dir() and not missing(size, root)


def missing(size: Size = STANDARD, root=None) -> list:
    """
    Any card of this deck without an image.

    **A partial set is worse than none**, because half a hand would render as pictures and half as
    text and the person would read that as a bug in the deal rather than in the assets.
    """
    return [card for card in cardmod.deck_of(size)
            if not source_path(card, size, root).exists()]


def divisor_for(height: int) -> int:
    """
    The subsample divisor whose result lands closest to `height`.

    Integer-only scaling is the price of the stdlib fallback; choosing the nearest divisor rather
    than the first that fits keeps cards from coming out much smaller than asked for.
    """
    return min(range(1, 17), key=lambda divisor: abs(NATIVE_HEIGHT / divisor - height))


def resampler() -> str:
    """
    Which downscaler this installation has: `'lanczos'` where Pillow is present, else
    `'subsample'`.

    Asked rather than assumed, and answered in one place, because the *quality* of the deck and
    the *name of the directory holding it* have to agree -- a cache built by one filter and read
    as though it came from the other is a deck that silently never improves.
    """
    try:
        import PIL.Image  # noqa: F401
    except ImportError:
        return 'subsample'
    return 'lanczos'


def scaled_size(height: int, how: str = None) -> tuple:
    """`(width, height)` a card comes out at, which subsample can only approximate."""
    if (how or resampler()) == 'subsample':
        divisor = divisor_for(height)
        return round(NATIVE_WIDTH / divisor), round(NATIVE_HEIGHT / divisor)
    return round(NATIVE_WIDTH * height / NATIVE_HEIGHT), height


def cache_dir(height: int, root=None, how: str = None) -> pathlib.Path:
    """
    One directory per rendered size **and filter**.

    The filter is in the name so that gaining or losing Pillow rebuilds rather than reuses: the
    files are indistinguishable by name and very distinguishable to read.
    """
    how = how or resampler()
    return cache_root(root) / f'{scaled_size(height, how)[1]}-{how}'


def build_cache(height: int, size: Size = STANDARD, root=None, rebuild: bool = False,
                how: str = None):
    """
    Write the whole deck at one size, once, from the full-resolution source. Returns its directory.

    Needs a live `Tk` root for the stdlib path, since `PhotoImage` is a Tk object -- the caller is
    a renderer, so there always is one.
    """
    how = how or resampler()
    directory = cache_dir(height, root, how)
    if rebuild and directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)

    want = scaled_size(height, how)
    for card in cardmod.deck_of(size):
        target = directory / f'{card_name(card, size)}.png'
        if target.exists():
            continue
        source = source_path(card, size, root)
        if not source.exists():
            continue
        if how == 'lanczos':
            from PIL import Image

            with Image.open(source) as full:
                full.convert('RGBA').resize(want, Image.LANCZOS).save(target)
            continue
        import tkinter as tk

        divisor = divisor_for(height)
        full = tk.PhotoImage(file=str(source))
        (full.subsample(divisor, divisor) if divisor > 1 else full).write(
            str(target), format='png')
    return directory


class CardImages:
    """
    The deck at one size, loaded from the scaled cache.

    **Holds its own references.** tkinter keeps only a weak association between a widget and its
    image, so an image dropped here would be collected and the card would render blank -- which
    looks like a missing asset rather than a lifetime bug.
    """

    def __init__(self, height: int = HAND_HEIGHT, size: Size = STANDARD, root=None,
                 how: str = None):
        self.size = size
        self.how = how or resampler()
        self.width, self.height = scaled_size(height, self.how)
        self.directory = (build_cache(height, size, root, how=self.how)
                          if source_dir(root).is_dir() else None)
        self._cache: dict = {}
        self._back = None

    def get(self, card: int):
        """The image for one card, or `None` where the assets are absent."""
        if self.directory is None:
            return None
        card = int(card)
        if card not in self._cache:
            path = self.directory / f'{card_name(card, self.size)}.png'
            if not path.exists():
                return None
            import tkinter as tk

            self._cache[card] = tk.PhotoImage(file=str(path))
        return self._cache[card]

    def back(self):
        """
        A face-down card, for the opponent's hand.

        Drawn rather than loaded: the asset set has no back, and a flat rectangle says everything
        a back has to say, which is "a card you cannot see".
        """
        if self._back is None:
            import tkinter as tk

            image = tk.PhotoImage(width=self.width, height=self.height)
            image.put('#7f1d1d', to=(0, 0, self.width, self.height))
            image.put('#450a0a', to=(2, 2, self.width - 2, self.height - 2))
            self._back = image
        return self._back
