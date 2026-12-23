"""
The card pictures, and the one thing about them a person notices.

**A deck is only useful if the rank and the suit read at a glance**, so the interesting property
is not that an image was produced but how it was produced: `PhotoImage.subsample` is
nearest-neighbour and throws away seven of every eight rows to reach a card in hand, which is what
makes pips and court cards mushy. Pillow weighs the pixels it discards instead. Both paths have to
work, because §13.3 promises the GUI runs on the stdlib alone.
"""
import pytest

from version_5.src.gui import assets
from version_5.src.rules import cards as cardmod
from version_5.src.rules.size import STANDARD as S

tk = pytest.importorskip('tkinter')


@pytest.fixture
def root():
    import gc

    try:
        got = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f'no display: {exc}')
    got.withdraw()
    yield got
    gc.collect()
    got.destroy()


def test_the_whole_deck_is_present():
    """A partial set is worse than none: half a hand as pictures reads as a bug in the deal."""
    assert assets.available(S) and assets.missing(S) == []


def test_a_filename_is_derived_from_the_card():
    """Not from a table, which could drift out of step with the encoding (§3.1)."""
    for card in cardmod.deck_of(S):
        assert assets.source_path(card, S).stem == cardmod.render(card, S)


def test_the_cache_is_named_for_its_filter():
    """
    Gaining or losing Pillow must rebuild rather than reuse. The files are indistinguishable by
    name and very distinguishable to read, so a deck built one way must never be read as the
    other -- that is a deck which silently never improves.
    """
    assert assets.cache_dir(120, how='lanczos') != assets.cache_dir(120, how='subsample')
    assert 'lanczos' in assets.cache_dir(120, how='lanczos').name
    assert 'subsample' in assets.cache_dir(120, how='subsample').name


def test_lanczos_hits_the_height_it_was_asked_for():
    """Subsample divides by whole numbers, so it can only approximate; Pillow does not."""
    assert assets.scaled_size(168, 'lanczos') == (110, 168)
    got = assets.scaled_size(168, 'subsample')
    assert got[1] != 168, 'the stdlib path is quantised, which is why the other one exists'


def test_the_stdlib_path_still_builds_a_deck(root, tmp_path):
    """
    §13.3's promise: no Pillow, still a deck. Forced here rather than waited for, since the
    machine that runs the tests is not the machine that lacks it.
    """
    import shutil

    shutil.copytree(assets.source_dir(), tmp_path / 'cards')
    got = assets.CardImages(assets.PILE_HEIGHT, S, root=tmp_path, how='subsample')
    assert got.directory is not None and 'subsample' in got.directory.name
    assert got.get(0) is not None
    assert got.height == assets.scaled_size(assets.PILE_HEIGHT, 'subsample')[1]


def test_a_card_comes_back_at_the_size_the_deck_reports(root):
    """The renderer lays out against `width` and `height`, so they have to be the truth."""
    got = assets.CardImages(assets.HAND_HEIGHT, S)
    image = got.get(cardmod.parse('AS', S))
    assert (image.width(), image.height()) == (got.width, got.height)


def test_the_back_is_drawn_rather_than_loaded(root):
    """The asset set has no back, and a flat rectangle says all a back has to say."""
    got = assets.CardImages(assets.PILE_HEIGHT, S)
    back = got.back()
    assert (back.width(), back.height()) == (got.width, got.height)


def test_a_deck_survives_its_source_being_absent(root):
    """Missing assets fall back to text rather than refusing to draw (§13.3)."""
    got = assets.CardImages(assets.HAND_HEIGHT, S, root='/nonexistent')
    assert got.directory is None and got.get(0) is None
