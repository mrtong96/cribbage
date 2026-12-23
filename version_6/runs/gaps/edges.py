"""Exact 'what is it worth' check over every collected gap, under three beliefs and a best response."""
import json, pathlib, pickle, sys, time
from multiprocessing import Pool
from version_6.src.bot import field as fieldmod
from version_6.src.bot.serving import Mixture
from version_6.src.game.view import SIZES, Player
from version_6.src.gui.session import Session
from version_6.src.gui import phrasing
from version_6.src.trainer.advise import Advisor
from version_6.src.trainer import rollout
from version_6.src.jit.cards import rank_of
from version_6.src.model import discard
from version_6.src.rules.play import Play
from version_6.src.rules.seats import slot_of
from version_6.src.state.solver import SolverState

RUNS = pathlib.Path('/Users/mtong/src/cribbage/version_6/runs')
PAD = pathlib.Path('/private/tmp/claude-501/s/251695585771/scratchpad')
S = SIZES['standard']
rk = lambda c: int(rank_of(int(c), S.suits))
show = lambda c: phrasing.show_action(int(c), S)


def opened():
    return fieldmod.open_field(str(RUNS / 'standard-r16.npz'), S, str(RUNS / 'boards'))


def snapshots(gaps):
    path = PAD / 'gap-states.pkl'
    if path.exists():
        return pickle.loads(path.read_bytes())
    one, two = opened(), opened()
    out = {}
    for game in sorted({g['game'] for g in gaps}):
        one.reseed(10 * (900 + game) + 1); two.reseed(10 * (900 + game) + 2)
        s = Session({Player.FIRST: one, Player.SECOND: two}, S,
                    advisor=Advisor(one, worlds=4, recheck=0), seed=900 + game)
        s.play()
        rs = [r for w in (Player.FIRST, Player.SECOND) for r in s.mine(w) if r.kind == 'lay']
        for at, g in enumerate(gaps):
            if g['game'] != game:
                continue
            hit = [r.snapshot for r in rs if len(r.snapshot.gone) == g['ply']
                   and r.snapshot.seat.name == g['seat'] and show(r.chosen) == g['chosen']
                   and phrasing.situation(r, S) == g['situation']]
            assert len(hit) == 1, (g, len(hit))
            out[at] = hit[0]
    path.write_bytes(pickle.dumps(out))
    return out


def analyse(args):
    at, g, st = args
    bot = opened()
    me, them = slot_of(st.seat), 1 - slot_of(st.seat)

    def gain(awards):
        return sum(a.points if slot_of(a.seat) == me else -a.points for a in awards)

    def view(play, kept, thr):
        return SolverState.of(play, kept, thr, st.starter, tuple(st.scores)).project(play.turn)

    def solve(worlds, mode):
        worlds = [x for x in worlds if x[0] > 0]
        if not worlds or worlds[0][1].spent:
            return 0.0
        if slot_of(worlds[0][1].turn) == them:
            branches = {}
            for w, play, kept, thr in worlds:
                seen = view(play, kept, thr)
                for c, q in bot.serve(bot.lays(seen), seen).items():
                    if q > 0:
                        p2 = play.copy()
                        branches.setdefault(rk(c), []).append((w * q, p2, kept, thr,
                                                               gain(p2.lay(int(c)))))
            return sum(down(b, mode) for b in branches.values())
        _, p0, k0, t0 = worlds[0]
        seen = view(p0, k0, t0)
        published = bot.lays(seen)
        served = bot.serve(published, seen)
        vals = {c: down([(w, *(lambda p2: (p2, kept, thr, gain(p2.lay(int(c)))))(play.copy()))
                         for w, play, kept, thr in worlds], mode) for c in served}
        if mode == 'bot':
            return sum(served[c] * vals[c] for c in served)
        return max(vals.values())

    def down(branch, mode):
        total = sum(w * gg for w, _, _, _, gg in branch)
        groups = {}
        for w, p2, kept, thr, _ in branch:
            groups.setdefault((p2.turn, tuple(p2.public), p2.total, p2.spent), []).append(
                (w, p2, kept, thr))
        return total + sum(solve(gr, mode) for gr in groups.values())

    def worlds_under(removed):
        real = discard.keep_belief
        if removed is not None:
            discard.keep_belief = lambda size, seen, held=None, tables=None: real(
                size, removed, held, tables)
        try:
            drawn = rollout.Worlds(st, bot.blind, opponent=bot)
        finally:
            discard.keep_belief = real
        out = []
        for rest, m in zip(drawn.classes, drawn.mass):
            held, thrown = drawn._stand_in(rest)
            kept, thr = [None, None], [None, None]
            kept[me], thr[me] = tuple(st.kept), tuple(st.thrown)
            kept[them], thr[them] = tuple(held) + drawn.laid, tuple(thrown)
            play = Play(kept[0], kept[1], S)
            for c in st.gone:
                play.lay(int(c))
            out.append((float(m), play, kept, thr))
        return out

    ref = [c for c in st.legal() if show(c) == g['reference']][0]
    chosen = [c for c in st.legal() if show(c) == g['chosen']][0]

    def gap(worlds, mode):
        v = {}
        for c in (chosen, ref):
            v[c] = down([(w, *(lambda p2: (p2, kept, thr, gain(p2.lay(int(c)))))(play.copy()))
                         for w, play, kept, thr in worlds], mode)
        return v[chosen] - v[ref]          # positive: the chosen card is better

    t = time.time()
    real = worlds_under(None)
    got = {'at': at, 'real': gap(real, 'bot'), 'real_br': gap(real, 'br'),
           'none': gap(worlds_under(()), 'bot'),
           'kept': gap(worlds_under(tuple(st.kept)), 'bot'), 'seconds': time.time() - t}
    print(json.dumps({**got, 'g': f"g{g['game']} {g['seat'][0]} ply{g['ply']} "
                      f"{g['chosen']} vs {g['reference']}"}), flush=True)
    return got


if __name__ == '__main__':
    gaps = json.loads((RUNS / 'gaps' / 'gaps-r16-post.json').read_text())
    states = snapshots(gaps)
    print('states', len(states), flush=True)
    jobs = sorted(((at, gaps[at], states[at]) for at in states), key=lambda j: -j[1]['ply'])
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        out = pool.map(analyse, jobs, chunksize=1)
    (RUNS / 'gaps' / 'edges-r16.json').write_text(json.dumps(out, indent=1))
