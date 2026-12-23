#!/bin/zsh
cd /Users/mtong/src/cribbage
while pgrep -f "tools/duel.py" > /dev/null; do sleep 60; done
PY=/Users/mtong/miniconda3/bin/python; R=version_6/runs
for a in standard-removal-r08 standard-r08; do
  nice -n 10 $PY $R/guarded.py --floor 5 --log $R/agreement.mem.log -- \
    $PY $R/agreement.py $R/$a.npz $R/standard-r16.npz --deals 4000 --workers 3
done
