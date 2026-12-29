#!/bin/zsh
# the safe re-solve's strength run, after the shell re-reading frees the cores: S (SAFE_MIX 0.5)
# and S2 (0.2) against Solved on C's own seeds, so each pairs with resolve-c.log chunk for chunk
cd /Users/mtong/src/cribbage
PY=/Users/mtong/miniconda3/bin/python; R=version_6/runs
while pgrep -f "runs/shell-reach.py" > /dev/null; do sleep 60; done
PYTHONPATH=/Users/mtong/src/cribbage nice -n 10 $PY $R/guarded.py --floor 3 --log $R/resolve-safe.mem.log -- \
  $PY $R/resolve-lattice.py --variants S,S2 --chunks 14 --hands 3000 --workers 10 > $R/resolve-safe.log 2>&1
