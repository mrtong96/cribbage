def pytest_configure(config):
    config.addinivalue_line(
        'markers',
        'slow: exhaustive checks that take minutes. Deselected by default; run with -m slow.',
    )


def pytest_collection_modifyitems(config, items):
    import pytest

    if config.getoption('-m'):
        return
    skip_slow = pytest.mark.skip(reason='slow: run with -m slow')
    for item in items:
        if 'slow' in item.keywords:
            item.add_marker(skip_slow)
