"""
Resuming a killed run (DESIGN.md §6.7, §8).

The same convention as `artifact`, applied per unit of work rather than per constant. A sweep solves
14,641 boards (§4.3) over days, and version_4 lost two of those runs to kills with no traceback
(§6.8). A run that cannot resume turns a kill into a restart, and at that scale a restart is the
whole budget.

**One file per unit, not one file for the run.** A single growing file has to be rewritten as it
grows, so a kill during the rewrite risks everything already done; separate files mean a kill costs
at most the unit in flight. They are written through `artifact.save`, so each is atomic and each
carries its own provenance -- which matters because a resumed run is a mixture of sessions, and
§6.7's determinism note is about being able to tell which session produced what.

**The digest is checked per unit, not once at startup.** A run resumed against changed rules must
refuse the units that predate the change rather than silently blending them with new ones. That is
version_4's renumbered-tree failure wearing different clothes.
"""
from __future__ import annotations

import pathlib
import re

import numpy as np

from version_5.src.store import artifact

#: What a unit's key may contain, so it can be a filename without escaping.
#:
#: **The first character must be alphanumeric**, which is not cosmetic. `artifact.save` stages a
#: write under a dot-prefixed name in this same directory, and `pathlib.Path.glob` -- unlike shell
#: globbing -- *does* match leading dots. Allowing a key to begin with one would let a directory scan
#: read another process's in-flight write as a unit, and `sweep_unusable` would then delete a file
#: being written underneath it. §8.6 runs workers in parallel over one of these directories.
SAFE_KEY = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.\-]*$')


class Checkpoint:
    """
    A directory of completed units, keyed by name.

    Usage is the obvious loop, and the point is that it is the *same* loop whether the run is fresh
    or resumed:

        board = Checkpoint(root, keyed_to=digest, generator='sweep')
        for key in units:
            if board.done(key):
                continue
            board.record(key, solve(key))
    """

    __slots__ = ('root', 'keyed_to', 'generator', 'requires')

    def __init__(self, root, *, keyed_to: str, generator: str,
                 requires: tuple[str, ...] = ()):
        self.root = pathlib.Path(root)
        self.keyed_to = keyed_to
        self.generator = generator
        #: what every unit must carry to be usable. §6.7's shelf-without-values, per unit
        self.requires = requires
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> pathlib.Path:
        if not SAFE_KEY.match(key):
            raise ValueError(
                f'{key!r} is not a usable unit key: letters, digits, dot, dash and underscore only')
        return self.root / f'{key}.npz'

    def _keys(self) -> tuple[str, ...]:
        """
        Every unit name in the directory, ignoring anything that is not one.

        Filtered through `SAFE_KEY` rather than taking every `*.npz` stem, so that a file this
        class did not write cannot be mistaken for a unit -- and in particular cannot be deleted by
        `sweep_unusable`. In-flight staging files are hidden and so are skipped by glob anyway;
        this is the second of the two guards.
        """
        return tuple(sorted(path.stem for path in self.root.glob('*.npz')
                            if SAFE_KEY.match(path.stem)))

    def done(self, key: str) -> bool:
        """
        Whether this unit is complete **and usable**.

        A unit that is stale or short reads as *not done*, so a resumed run redoes it rather than
        trusting it. That is deliberately more expensive and the only safe answer: the alternative
        is a run that silently mixes results from before and after a change.
        """
        path = self._path(key)
        if not path.exists():
            return False
        try:
            artifact.load(path, keyed_to=self.keyed_to, requires=self.requires)
        except (artifact.StaleArtifact, artifact.IncompleteArtifact, ValueError, OSError):
            return False
        return True

    def record(self, key: str, arrays: dict[str, np.ndarray], *, seed: int | None = None,
               samples: int | None = None, extra: dict | None = None,
               compress: bool = False) -> artifact.Artifact:
        """Store one finished unit. Atomic, so a kill here leaves the previous state intact."""
        missing = [name for name in self.requires if name not in arrays]
        if missing:
            raise artifact.IncompleteArtifact(
                f'unit {key!r} is missing {missing}, which a resume would need. Refusing to record '
                f'it: a unit stored without what resuming needs reads as done and is not.')
        return artifact.save(self._path(key), arrays, generator=self.generator,
                             keyed_to=self.keyed_to, seed=seed, samples=samples, extra=extra,
                             compress=compress)

    def restore(self, key: str) -> artifact.Artifact:
        """Read one finished unit, refusing a stale or short one."""
        return artifact.load(self._path(key), keyed_to=self.keyed_to, requires=self.requires)

    def completed(self) -> tuple[str, ...]:
        """Every usable unit, sorted. Reads each one, so it is for reporting rather than a loop."""
        return tuple(sorted(key for key in self._keys() if self.done(key)))

    def discard(self, key: str) -> bool:
        """Forget one unit, so it is redone. Returns whether there was anything to forget."""
        path = self._path(key)
        existed = path.exists()
        path.unlink(missing_ok=True)
        return existed

    def sweep_unusable(self) -> tuple[str, ...]:
        """
        Delete every unit that no longer loads, and report what went.

        Worth having as an explicit step rather than as a side effect of `done`: a resumed run that
        quietly deletes half its predecessor's work should say so, and §6.7's whole complaint about
        version_4 is that the significant events were the silent ones.
        """
        gone = []
        for key in self._keys():
            if not self.done(key):
                self._path(key).unlink(missing_ok=True)
                gone.append(key)
        return tuple(gone)

    def progress(self, total: int) -> str:
        """A one-line summary, for a run that has been going for days."""
        done = len(self.completed())
        return f'{done}/{total} units ({done / total:.1%}) in {self.root}' if total else '0 units'
