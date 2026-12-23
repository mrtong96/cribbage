"""
The rules build identifier (DESIGN.md §7.3.2).

§7.3.2's first row: every artifact carries the rules build it was computed under, because §3.7's
drift makes figures from another build **incomparable** rather than merely dated. That is the row
v4 needs and v3 did not — v4 rebuilds the rules, so a scoring divergence silently invalidates every
comparison rather than aging it.

The identifier is therefore load-bearing in one specific way: it has to *change* when the rules
change. A digest that stayed constant across an edit would let stale constants load silently, which
is the failure the whole mechanism exists to prevent.
"""
import re

from version_4.src.rules.build import rules_build


def test_it_is_stable_within_a_run():
    """Two artifacts written by one process must agree, or neither can be compared with the other."""
    assert rules_build() == rules_build()


def test_it_looks_like_a_digest():
    assert re.fullmatch(r'[0-9a-f]{8,}', rules_build())


def test_it_is_short_enough_to_read_in_a_filename_or_a_table():
    """It appears in artifact repr lines and design-doc tables, so it has to be quotable."""
    assert len(rules_build()) <= 32
