#!/bin/zsh
# after runs/cut-heads.sh (solves, then the cross evaluation) exits, compares the cut-mixed play
# values with the blind control's: game value, per pair, and r16's discard (runs/cut-pairs.py)
cd /Users/mtong/src/cribbage
while kill -0 48254 2>/dev/null; do sleep 60; done
PY=/Users/mtong/miniconda3/bin/python
exec nice -n 10 $PY version_6/runs/guarded.py --floor 3 --log version_6/runs/cut-pairs.mem.log -- \
  $PY version_6/runs/cut-pairs.py > version_6/runs/cut-pairs.log 2>&1
