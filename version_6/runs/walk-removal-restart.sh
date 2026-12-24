#!/bin/zsh
# After shell 1 settles, restart the removal walk so shell 2 on trains at least three rounds a
# board (tools/board.py --min-rounds, MINIMUM). The running process loaded board.py before the
# floor existed. Shells 0 and 1 replay from their written rounds and duels.
cd /Users/mtong/src/cribbage
R=version_6/runs; LOG=$R/walk-removal.log
until grep -q "shell 1 settled" $LOG; do
  pgrep -f "tools/board.py" > /dev/null || { echo "$(date) walk is gone before shell 1 settled"; exit 1; }
  sleep 30
done
echo "$(date) shell 1 settled; stopping the walk"
kids=$(pgrep -P 4806)
kill -TERM 4801 4805 4806 $kids 2>/dev/null; sleep 30
kill -KILL 4801 4805 4806 $kids 2>/dev/null; sleep 2
pgrep -f "tools/board.py" && { echo "$(date) a walk is still running; not relaunching"; exit 1; }
cp $LOG $R/walk-removal-shell1.log; cp $R/walk-removal.mem.log $R/walk-removal-shell1.mem.log
nohup zsh $R/walk-removal.sh > $R/walk-removal.queue.log 2>&1 &
for i in $(seq 60); do pid=$(pgrep -f "tools/board.py" | head -1); [[ -n $pid ]] && break; sleep 2; done
[[ -z $pid ]] && { echo "$(date) relaunch did not start"; exit 1; }
nohup caffeinate -i -s -w $pid > /dev/null 2>&1 &
echo "$(date) relaunched: board.py pid $pid, caffeinate pid $!"
