"""
Card images for the window (version_5 §13.10, carried with its assets from version_3).

`resources/cards/` holds one PNG per card, named as a card is written -- `AS.png`, `TC.png` -- so a
file name is derived from the card rather than from a table that could drift from the encoding.
The images are version_5's, which were version_3's; the symbol is what the name uses, so they carry
without renaming.

**The deck is resampled from the full-resolution source, once, to disk.** The sources are 691x1056,
and decoding one at that size every launch, at three sizes, buys nothing. Pillow resamples with a
Lanczos filter where it is installed; where it is not, `PhotoImage.subsample` is the stdlib floor,
nearest-neighbour and visibly aliased, which version_5 measured at 23.5 against 4.9 of mean
per-pixel error. The cache directory is named for the filter, so gaining or losing Pillow rebuilds
rather than reuses: the files are indistinguishable by name and very distinguishable to read.

**A partial set is worse than none**, because half a hand in pictures and half in text reads as a
bug in the deal. `available` is all or nothing, and the window falls back to text faces.

**Three sizes, each for what it is for** (version_5 §13.10): a card in hand is read closely, a card
on the table at a glance, a card in the counting beside two other rows.
"""
from __future__ import annotations

import importlib.util
import pathlib
import shutil

from version_6.src.game import view

RESOURCES = pathlib.Path(__file__).resolve().parents[2] / 'resources'

#: the sources' native size, which sets the divisors the stdlib path can reach
NATIVE_WIDTH, NATIVE_HEIGHT = 691, 1056

HAND_HEIGHT, PILE_HEIGHT, SHOW_HEIGHT = 168, 104, 78


def source_dir(root=None) -> pathlib.Path:
    return (RESOURCES if root is None else pathlib.Path(root)) / 'cards'


def source_path(card: int, size, root=None) -> pathlib.Path:
    return source_dir(root) / f'{view.name_of(card, size)}.png'


def available(size, root=None) -> bool:
    """Whether every card of this deck has a picture. All or nothing."""
    return source_dir(root).is_dir() and all(source_path(card, size, root).exists()
                                             for card in view.deck(size))


def resampler() -> str:
    """`lanczos` where Pillow is installed, `subsample` where it is not. Asked in one place."""
    return 'lanczos' if importlib.util.find_spec('PIL') is not None else 'subsample'


def divisor_for(height: int) -> int:
    """The subsample divisor landing nearest `height`: integer-only is the stdlib's price."""
    return min(range(1, 17), key=lambda divisor: abs(NATIVE_HEIGHT / divisor - height))


def scaled_size(height: int, how: str) -> tuple:
    if how == 'subsample':
        divisor = divisor_for(height)
        return round(NATIVE_WIDTH / divisor), round(NATIVE_HEIGHT / divisor)
    return round(NATIVE_WIDTH * height / NATIVE_HEIGHT), height


def build_cache(height: int, size, root=None, how: str = None,
                rebuild: bool = False) -> pathlib.Path:
    """
    Write the whole deck at one height, once, and return the directory. The stdlib path needs a
    live Tk root, since `PhotoImage` is a Tk object; the caller is a window, so there is one.
    """
    how = how or resampler()
    want = scaled_size(height, how)
    directory = ((RESOURCES if root is None else pathlib.Path(root)) / 'cards_scaled'
                 / f'{want[1]}-{how}')
    if rebuild and directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for card in view.deck(size):
        target = directory / f'{view.name_of(card, size)}.png'
        source = source_path(card, size, root)
        if target.exists() or not source.exists():
            continue
        if how == 'lanczos':
            from PIL import Image
            with Image.open(source) as full:
                full.convert('RGBA').resize(want, Image.LANCZOS).save(target)
            continue
        import tkinter as tk
        divisor = divisor_for(height)
        full = tk.PhotoImage(file=str(source))
        (full.subsample(divisor, divisor) if divisor > 1 else full).write(str(target),
                                                                           format='png')
    return directory


class CardImages:
    """
    The deck at one height, loaded from the scaled cache, **holding its own references**: Tk keeps
    only a weak link from a widget to its image, so a dropped image renders the card blank, which
    reads as a missing asset rather than a lifetime bug.
    """

    def __init__(self, height: int, size, root=None, how: str = None):
        self.size, self.how = size, how or resampler()
        self.width, self.height = scaled_size(height, self.how)
        self.directory = build_cache(height, size, root, self.how) if available(size, root) \
            else None
        self._cache, self._back = {}, None

    def get(self, card: int):
        """One card's picture, or `None` where the deck has none."""
        if self.directory is None:
            return None
        card = int(card)
        if card not in self._cache:
            import tkinter as tk
            self._cache[card] = tk.PhotoImage(
                file=str(self.directory / f'{view.name_of(card, self.size)}.png'))
        return self._cache[card]

    def back(self):
        """A face-down card, drawn rather than loaded: the set has no back, and a flat rectangle
        says all a back has to say."""
        if self._back is None:
            import tkinter as tk
            image = tk.PhotoImage(width=self.width, height=self.height)
            image.put('#7f1d1d', to=(0, 0, self.width, self.height))
            image.put('#450a0a', to=(2, 2, self.width - 2, self.height - 2))
            self._back = image
        return self._back
