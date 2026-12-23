"""
An identifier for this rules implementation (DESIGN.md §7.3.1, §7.3.2).

§7.3.2's first row says **every** artifact carries the rules build it was produced under, and the
reason is specific to v4: because the rules are rebuilt from scratch (§16.1), a scoring divergence
makes every number measured under the old build *incomparable* rather than merely dated (§3.7).
v3 never needed this, because it could treat its own rules as a constant of the universe.

The identifier is a content hash of the rules package. That makes it exact — it changes when the
rules change and not when anything else does — and it needs no discipline from whoever edits a
scoring function, which a hand-maintained version number would.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

#: modules whose content defines "the rules". Deliberately explicit rather than a glob: adding a
#: file to this package should be a decision about whether it changes the rules, not an accident.
SOURCES = ('cards.py', 'canonical.py', 'hand.py', 'pegging.py', 'scoring.py', 'seats.py')

#: bytes of digest carried around. 8 bytes is 64 bits — collision-free for any number of builds a
#: project produces, and small enough to sit in a fixed-width header.
DIGEST_BYTES = 8


@lru_cache(maxsize=1)
def rules_digest() -> bytes:
    """A stable hash of the rules implementation. Cached: it reads files and cannot change."""
    digest = hashlib.blake2b(digest_size=DIGEST_BYTES)
    here = Path(__file__).parent
    for name in SOURCES:
        digest.update(name.encode())
        digest.update((here / name).read_bytes())
    return digest.digest()


def rules_build() -> str:
    """The same hash as hex, for headers and log lines."""
    return rules_digest().hex()


def check(recorded: bytes | str) -> None:
    """
    Raise unless `recorded` is the build now running.

    Called when reading an artifact back. The failure it prevents is silent: numbers produced
    under two different rules engines compared as though they were one measurement.
    """
    recorded_hex = recorded.hex() if isinstance(recorded, bytes) else recorded
    current = rules_build()
    if recorded_hex != current:
        raise ValueError(
            f'this artifact was written under rules build {recorded_hex}, and the rules now '
            f'running are {current}. Per §3.7 the two are incomparable rather than merely dated: '
            f're-derive the artifact, or check out the build that wrote it.'
        )
