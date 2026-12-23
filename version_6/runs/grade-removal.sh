#!/bin/zsh
# waits for the removal fit to finish (it holds ~9 GiB; the one-deck window needs ~10), then grades
cd /Users/mtong/src/cribbage
until grep -q "^done in" version_6/runs/fit-removal.log; do
  grep -q "Traceback" version_6/runs/fit-removal.log && break; sleep 300; done
while pgrep -f "tools/duel.py" > /dev/null; do sleep 300; done
PY=/Users/mtong/miniconda3/bin/python
R=version_6/runs
args=($R/standard-r16.npz)
for m in $R/standard-removal-r08.npz $R/standard-removal-r16.npz; do [ -f $m ] && args+=($m); done
exec nice -n 10 $PY $R/guarded.py --log $R/grade-removal.mem.log -- $PY $R/grade-removal.py $args
