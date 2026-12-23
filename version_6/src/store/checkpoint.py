"""
Resuming a killed run (DESIGN.md §6.7, §8).

The same convention as `artifact`, applied per unit of work rather than per constant. A sweep solves
boards over days, and a run that cannot resume turns a kill into a restart -- at that scale, the
whole budget.

**One file per unit, not one file for the run.** A single growing file has to be rewritten as it
grows, so a kill during the rewrite risks everything already done; separate files mean a kill costs
at most the unit in flight. They are written through `artifact.save`, so each is atomic and each
carries the digest it was keyed to -- which is what lets a resumed run tell "already done" from
"done against inputs that have since changed".

**A unit whose digest has moved is not done.** It is discarded and redone rather than trusted, and
the alternative -- reading it because the filename matches -- is the failure §6.7 opens on.
"""
import pathlib
import re

from version_6.src.store import artifact

#: what a unit key may contain, so a key is a filename without escaping and cannot escape the root
SAFE_KEY = re.compile(r'^[A-Za-z0-9_.-]+$')

GENERATOR = 'store.checkpoint'


class Checkpoint:
    """A directory of finished units, and what is left to do."""

    __slots__ = ('root', 'generator', 'keyed_to')

    def __init__(self, root, generator: str, keyed_to: str):
        self.root = pathlib.Path(root)
        self.generator = generator
        self.keyed_to = keyed_to

    def _at(self, key: str) -> pathlib.Path:
        if not SAFE_KEY.match(key):
            raise ValueError(f'{key!r} is not a unit key: it must match {SAFE_KEY.pattern}')
        return self.root / f'{key}.npz'

    def done(self, key: str) -> bool:
        """Whether this unit is finished **and current**. A moved digest is not done."""
        where = self._at(key)
        if not where.exists():
            return False
        try:
            artifact.load(where, generator=self.generator, keyed_to=self.keyed_to)
        except (artifact.StaleArtifact, artifact.IncompleteArtifact):
            return False
        return True

    def record(self, key: str, arrays: dict) -> pathlib.Path:
        """Store one finished unit, atomically."""
        return artifact.save(self._at(key), arrays, generator=self.generator,
                             keyed_to=self.keyed_to, provides=tuple(sorted(arrays)))

    def restore(self, key: str) -> artifact.Artifact:
        """Read one finished unit back, refusing one keyed to inputs that have moved."""
        return artifact.load(self._at(key), generator=self.generator, keyed_to=self.keyed_to)

    def completed(self) -> tuple:
        """Every unit finished and current, in a fixed order so two runs agree about progress."""
        if not self.root.exists():
            return ()
        return tuple(sorted(one.stem for one in self.root.glob('*.npz')
                            if self.done(one.stem)))

    def discard(self, key: str) -> bool:
        """Forget one unit, so it is redone. Returns whether there was one."""
        where = self._at(key)
        if not where.exists():
            return False
        where.unlink()
        return True

    def progress(self, keys) -> tuple:
        """`(done, total)` over the units a caller means to do. Reports rather than decides."""
        keys = tuple(keys)
        return sum(self.done(key) for key in keys), len(keys)

    def __repr__(self) -> str:
        return f'<Checkpoint {self.root} keyed to {self.keyed_to[:12]}>'
