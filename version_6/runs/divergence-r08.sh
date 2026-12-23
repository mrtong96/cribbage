#!/bin/zsh
cd /Users/mtong/src/cribbage
until [ -f version_6/runs/duel-removal-r08-r16.npz ]; do sleep 60; done
while pgrep -f "agreement-r08.sh|tools/duel.py" > /dev/null; do sleep 60; done
PY=/Users/mtong/miniconda3/bin/python; R=version_6/runs
exec nice -n 10 $PY $R/guarded.py --floor 5 --log $R/divergence-r08.mem.log -- \
  $PY $R/divergence.py $R/duel-removal-r08-r16.npz $R/standard-removal-r08.npz $R/standard-r16.npz \
  --pairs 300 --workers 3 --show 8
