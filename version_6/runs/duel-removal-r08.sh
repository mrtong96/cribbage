#!/bin/zsh
# waits for the removal run's round 8, then duels it against standard-r16 (one deck vs two)
cd /Users/mtong/src/cribbage
until [ -f version_6/runs/standard-removal-r08.npz ] && grep -q "round 8:" version_6/runs/fit-removal.log; do sleep 120; done
PY=/Users/mtong/miniconda3/bin/python
exec nice -n 10 $PY version_6/runs/guarded.py --floor 5 --log version_6/runs/duel-removal-r08-r16.mem.log -- \
  $PY version_6/tools/duel.py version_6/runs/standard-removal-r08.npz version_6/runs/standard-r16.npz \
  --pairs 20000 --control 200 --workers 4 --into version_6/runs/duel-removal-r08-r16.npz
