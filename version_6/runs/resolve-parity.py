"""
The site's re-solve (`cribbage_io/src/model/resolve.ts`) against this package's variant C
(`bot/resolving.py`) on the same positions: self-play hands of `Solved`, and at every lay C would
re-solve, both answers -- the root mixture for the mover's holding and each rank's value to it.

    python version_6/runs/resolve-parity.py --hands 300

The two are not bit-identical by design: the site keeps every class a range gives weight to where
version_6 keeps the head's supports, and its guessing seat at a fifth-lay ending conditions on a go
it has seen. So the check is closeness: the largest mixture and value gaps, and how often the two
put their heaviest weight on the same rank.
"""
import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.bot.resolving import CUT, DEEP, ITERATIONS, Resolving, Subgame, blueprint, ranges  # noqa: E402
from version_6.src.game import driver  # noqa: E402
from version_6.src.rules import deck  # noqa: E402
from version_6.src.jit import indexing  # noqa: E402
from version_6.src.jit.cards import rank_of  # noqa: E402
from version_6.src.model import fitted, solver, window  # noqa: E402
from version_6.src.rules.seats import PONE, Player, slot_of  # noqa: E402
from version_6.src.rules.size import STANDARD as S  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parent
SITE = pathlib.Path.home() / 'src' / 'cribbage_io'


def _view(state) -> dict:
    return {'seat': slot_of(state.seat), 'kept': [int(c) for c in state.kept],
            'held': [int(c) for c in state.held], 'thrown': [int(c) for c in state.thrown],
            'starter': int(state.starter), 'laid': [int(r) for r in state.laid],
            'gone': [int(c) for c in state.gone], 'total': int(state.total),
            'opponentCards': int(state.opponent_cards), 'floors': [int(f) for f in state.floors],
            'scores': [int(s) for s in state.scores],
            'public': [[int(a), int(b), int(c)] for a, b, c in state.public]}


class Probe(Resolving):
    """C, recording its answer and the site's wherever it re-solves."""

    __slots__ = ('site', 'found')

    def __init__(self, got, layout, site):
        super().__init__(got, layout=layout, posterior=True, tail_deck=False, leaf_belief=True,
                         safe=False)
        self.site, self.found = site, []

    def lays(self, state):
        if len(state.public) >= DEEP and self.line(state) < CUT:
            layout = self.head.layout
            me = slot_of(state.seat)
            at = window.locate(layout.nodes, layout.root, state.public, me, state.total)
            if at != window.BEYOND and not layout.nodes[at].leaf and layout.nodes[at].acts:
                self._compare(layout, at, me, state)
        return super().lays(state)

    def _compare(self, layout, at, me, state):
        prior = ranges(self, layout, at, state, posterior=True)
        row = int(layout.place[at][me][indexing.index_of(S, indexing.PEGGING, tuple(state.held))])
        if prior is None or row < 0:
            return
        sub = Subgame(layout, at, prior)
        sub.forward(blueprint(sub, self.got))
        sub.value_leaves(self.leaf_room, reach=sub.reach)
        for _ in range(ITERATIONS):
            sub.iterate()
        average = {node: sub.strategy(node, average=True) for node in sub.steps}
        sub.forward(average)
        sub.backward(average, learn=False)
        node = layout.nodes[at]
        sign = 1.0 if me == PONE else -1.0
        mass = float(sub.reach[(at, 1 - me)].sum())
        mine = {int(rank_of(card, S.suits)) for card in state.legal()}
        ours, worth = {}, {}
        for slot, rank in enumerate(node.acts):
            goes = int(sub.steps[at][row, slot])
            if rank not in mine or goes < 0:
                continue
            ours[rank] = float(average[at][row, slot])
            worth[rank] = sign * float(sub.value[(node.kids[slot], me)][goes]) / mass
        self.site.stdin.write(json.dumps({'op': 'resolve', 'view': _view(state), 'safe': False}) + '\n')
        got = json.loads(self.site.stdout.readline())
        if 'error' in got:
            raise RuntimeError(got['error'])
        theirs = got['resolved']
        if theirs is None:
            self.found.append({'laid': len(state.public), 'site': None})
            return
        site_mix = {int(card) // S.suits: w for card, w in theirs['mixture']}
        site_val = {int(card) // S.suits: v for card, v in theirs['values']}
        self.found.append({'laid': len(state.public), 'view': _view(state), 'v6_mix': ours,
                           'site_mix': site_mix, 'v6_val': worth, 'site_val': site_val, 'line': theirs['line']})


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument('--hands', type=int, default=300)
    ask.add_argument('--seed', type=int, default=5)
    got = ask.parse_args()
    site = subprocess.Popen(['node', str(SITE / 'bench' / 'dist' / 'bridge.js'), str(SITE)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    print(site.stdout.readline().strip())
    model = fitted.load(str(RUNS / 'standard-removal-r16.npz'), S)
    layout = solver.Layout(S, window.PLIES)
    pone, dealer = Probe(model, layout, site), Probe(model, layout, site)
    deck.seed(got.seed)
    board = driver.nil(S)
    for at in range(got.hands):
        pone.reseed(2 * at)
        dealer.reseed(2 * at + 1)
        driver.play_hand({Player.FIRST: pone, Player.SECOND: dealer}, Player.SECOND, S, board)
    found = pone.found + dealer.found
    both = [one for one in found if one.get('site') is not None or 'site_mix' in one]
    both = [one for one in both if 'site_mix' in one]
    print(f'{got.hands} hands, {len(found)} re-solves, {len(both)} answered by both')
    for laid in (3, 4):
        here = [one for one in both if one['laid'] == laid]
        if not here:
            continue
        mix_gap = [max(abs(one['v6_mix'].get(r, 0.0) - one['site_mix'].get(r, 0.0))
                       for r in set(one['v6_mix']) | set(one['site_mix'])) for one in here]
        val_gap = []
        same_top = 0
        best_same = 0
        for one in here:
            common = set(one['v6_val']) & set(one['site_val'])
            v6 = {r: one['v6_val'][r] - max(one['v6_val'][k] for k in common) for r in common}
            st = {r: one['site_val'][r] - max(one['site_val'][k] for k in common) for r in common}
            val_gap.append(max(abs(v6[r] - st[r]) for r in common))
            same_top += max(one['v6_mix'], key=one['v6_mix'].get) == max(one['site_mix'], key=one['site_mix'].get)
            best_same += max(common, key=v6.get) == max(common, key=st.get)
        print(f'{laid} down: {len(here)} positions; mixture gap median {np.median(mix_gap):.3f} '
              f'max {max(mix_gap):.3f}; value gap (from each one\'s best) median {np.median(val_gap):.3f} '
              f'max {max(val_gap):.3f} points; same heaviest rank {same_top}/{len(here)}, '
              f'same best-valued rank {best_same}/{len(here)}')
    (RUNS / 'resolve-parity.json').write_text(json.dumps(found, indent=1, default=float))
    site.stdin.close()


if __name__ == '__main__':
    main()
