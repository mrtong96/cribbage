"""
What the settled board models are worth in a whole game: reach off a lattice times gain a visit.

**Reach is exact given the hand's award distribution.** A surface's `joint[pone, dealer]` is what
the model's self-play put on the board a hand, board-blind, so the probability a hand starts at
`(pone, dealer)` follows by walking hand after hand from nil-nil: the dealer of one hand is the
pone of the next, and a hand that takes either seat to the target ends the game. Every hand
pays something, so no board is entered twice and a board's reach is its visits.

**A duel reading is half the win it measures** (`ladder/pairs.seated`): a seat's `score - 0.5` is
`diff / 2`, so the board-aware seat gains `2 (score - 0.5)` of win probability from that chair.
Against the EV model in a whole game the board-aware player is in either chair of a visit half the
time, which makes a board's whole-game gain `reach * (g_pone + g_dealer)` in the printed units.

Run: PYTHONPATH=/Users/mtong/src/cribbage python version_6/runs/shell-value.py [surface] [log]
"""
import math
import re
import sys

import numpy as np

SURFACE = sys.argv[1] if len(sys.argv) > 1 else 'version_6/runs/wblind-standard-removal-r16.npz'
LOG = sys.argv[2] if len(sys.argv) > 2 else 'version_6/runs/walk-removal.log'
TARGET = 121

#: a point of rating at even, in win probability (DESIGN.md §4.3q)
PER_ELO = math.log(10.0) / 1600.0


def reach(joint) -> np.ndarray:
    """`R[p, d]`: the probability a hand starts with the pone on `p` and the dealer on `d`."""
    share = joint / joint.sum()
    awards = [(x, y, share[x, y]) for x, y in zip(*np.nonzero(share))]
    if share[0, 0] > 0:
        raise ValueError('a hand that pays nothing would let a board be entered twice')
    at = np.zeros((TARGET, TARGET))
    at[0, 0] = 1.0
    total = np.zeros_like(at)
    while at.sum() > 1e-15:
        total += at
        after = np.zeros_like(at)
        for x, y, q in awards:
            if x >= TARGET or y >= TARGET:
                continue
            # pone on p takes x, dealer on d takes y; the next hand's pone is this dealer
            after[y:, x:] += q * at[:TARGET - x, :TARGET - y].T
        at = after
    return total


def readings(log: str) -> dict:
    """`{board: (pone, pone_error, dealer, dealer_error)}` for each settled board's final read."""
    got = {}
    line = re.compile(r'^\s+(\d+),(\d+)\s+r\d+ vs ev\s+pone ([+-][\d.]+) \+/- ([\d.]+)\s+'
                      r'dealer ([+-][\d.]+) \+/- ([\d.]+)')
    for one in open(log):
        hit = line.match(one)
        if hit:
            got[(int(hit[1]), int(hit[2]))] = tuple(float(v) for v in hit.groups()[2:])
    return got


def main() -> None:
    held = np.load(SURFACE)
    joint = held['joint'].astype(float)
    at = reach(joint)
    hands = at.sum()
    print(f'{SURFACE}: {int(held["hands"]):,} hands sampled, {hands:.3f} hands a game')
    for total in (240, 239, 238, 231):
        band = sum(at[p, total - p] for p in range(total - TARGET + 1, TARGET))
        print(f'  reach of a board totalling exactly {total}: {band:.5f} '
              f'(one game in {1 / band:,.0f})')

    #: a board's last 'vs ev' line is its settled round's, and `readings` keeps the last
    settled = {b: v for b, v in readings(LOG).items() if sum(b) >= 239}
    print(f'\n{"board":>10} {"reach":>9} {"1 in":>6} {"pone":>8} {"dealer":>8} '
          f'{"win/game":>10} {"Elo":>7}')
    gain = var = 0.0
    for board in sorted(settled, key=lambda b: (-sum(b), b)):
        p, pe, d, de = settled[board]
        r = at[board]
        win, err = r * (p + d), r * math.hypot(pe, de)
        gain, var = gain + win, var + err ** 2
        print(f'{str(board):>10} {r:9.5f} {1 / r:6.0f} {p:+8.4f} {d:+8.4f} '
              f'{win:+10.6f} {win / PER_ELO:+7.3f}')
    print(f'{"total":>10} {sum(at[b] for b in settled):9.5f} {"":>6} {"":>8} {"":>8} '
          f'{gain:+10.6f} {gain / PER_ELO:+7.3f} +/- {math.sqrt(var) / PER_ELO:.3f}')


if __name__ == '__main__':
    main()
