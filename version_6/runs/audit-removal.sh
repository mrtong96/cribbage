#!/bin/zsh
# after training and the one-deck grading: each audit worker mounts ~2.2 GiB, which training's
# ~9 GiB leaves no room for
cd /Users/mtong/src/cribbage
until grep -q "^done in" version_6/runs/fit-removal.log; do sleep 300; done
while pgrep -f "grade-removal|agreement-r08.sh|divergence" > /dev/null; do sleep 120; done
PY=/Users/mtong/miniconda3/bin/python; R=version_6/runs; A=$R/standard-removal-r08.npz; B=$R/standard-r16.npz
run() { nice -n 10 $PY $R/guarded.py --log $R/audit-removal.mem.log -- $PY version_6/tools/audit.py "$@" --workers 3; }
run $A --hands 20000 --seed 0
run $B --hands 20000 --seed 0
run $A --dealer $B --hands 15000 --seed 0
run $B --dealer $A --hands 15000 --seed 0
