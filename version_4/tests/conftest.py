import pytest


def pytest_configure(config):
    config.addinivalue_line(
        'markers',
        'slow: exhaustive checks that take minutes. Deselected by default; run with -m slow.',
    )


def pytest_collection_modifyitems(config, items):
    """
    Keep the default suite fast enough to run on every change (DESIGN.md §7.4).

    A suite that stops being run is not a suite, so anything exhaustive is marked `slow` and the
    fast case that stands in for it lives beside it.
    """
    if config.getoption('-m'):
        return
    skip_slow = pytest.mark.skip(reason='slow: run with -m slow')
    for item in items:
        if 'slow' in item.keywords:
            item.add_marker(skip_slow)
