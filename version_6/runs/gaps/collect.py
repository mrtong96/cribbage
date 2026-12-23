"""Collect model gaps from reviewed self-play, and test each against a posterior-weighted belief."""
import sys, json, pathlib, math
import numpy as np
from version_6.src.bot import field as fieldmod
from version_6.src.bot.serving import Mixture, pone_side
from version_6.src.game.view import SIZES, Player
from version_6.src.gui.session import Session
from version_6.src.gui import phrasing
from version_6.src.trainer.advise import Advisor
from version_6.src.trainer import rollout
from version_6.src.jit.cards import rank_of
from version_6.src.rules.play import Play
from version_6.src.rules.seats import SEAT_SLOTS, slot_of, Seat
from version_6.src.state.solver import SolverState

RUNS = pathlib.Path('/Users/mtong/src/cribbage/version_6/runs')
S = SIZES['standard']
rk = lambda c: int(rank_of(int(c), S.suits))


def by_rank(pub):
    w = {}
    for c, v in pub.items():
        w[rk(c)] = w.get(rk(c), 0.0) + float(v)
    return w


WANT_MOVES = False


def likelihood(state, rung, held, thrown):
    """P(the opponent, playing `rung`, laid what it laid | it held `held` + its laid cards)."""
    me = slot_of(state.seat)
    theirs = 1 - me
    their_laid = [c for (slot, _, _), c in zip(state.public, state.gone) if slot == theirs]
    kept = [None, None]
    kept[me] = tuple(state.kept)
    kept[theirs] = tuple(held) + tuple(their_laid)
    thr = [None, None]
    thr[me] = tuple(state.thrown)
    thr[theirs] = tuple(thrown)
    play = Play(kept[0], kept[1], S)
    p, own, moves = 1.0, 1.0, []
    for (slot, _, _), card in zip(state.public, state.gone):
        seen = SolverState.of(play, kept, thr, state.starter, tuple(state.scores)).project(
            SEAT_SLOTS[slot])
        served = rung.serve(rung.lays(seen), seen)
        q = sum(v for c, v in served.items() if rk(c) == rk(card))
        if slot == theirs:
            p *= q
        else:
            own *= q
        moves.append(('them' if slot == theirs else 'you', phrasing.show_action(int(card), S), q))
        play.lay(int(card))
    if WANT_MOVES:
        return p, own, moves
    return p


def weighted(state, rung, cards, worlds, seed):
    vals = rollout.values(state, rung, worlds, seed, cards=cards)
    drawn = rollout.Worlds(state, rung)
    rng = np.random.default_rng(seed)
    w = np.array([likelihood(state, rung, *drawn.draw(rng)) for _ in range(worlds)])
    ess = w.sum() ** 2 / (w ** 2).sum() if w.sum() > 0 else 0.0
    w = w / w.sum()
    return vals, w, ess


def main(start, stop, out):
    one, two = (fieldmod.open_field(str(RUNS / 'standard-r16.npz'), S, str(RUNS / 'boards'))
                for _ in range(2))
    advisor = Advisor(one, worlds=200)
    found = []
    for game in range(start, stop):
        one.reseed(10 * (900 + game) + 1); two.reseed(10 * (900 + game) + 2)
        s = Session({Player.FIRST: one, Player.SECOND: two}, S, advisor=advisor, seed=900 + game)
        s.play()
        for who in (Player.FIRST, Player.SECOND):
            for r in s.mine(who):
                if not r.gap:
                    continue
                st = r.snapshot
                pub = one.blind.lays(st)
                weights = by_rank(pub) if isinstance(pub, Mixture) else None
                ref, chosen = int(r.reference), int(r.chosen)
                vals, w, ess = weighted(st, one.blind, (ref, chosen), 3000, 77)
                d = vals[ref] - vals[chosen]
                global WANT_MOVES
                drawn = rollout.Worlds(st, one.blind)
                rng = np.random.default_rng(99)
                WANT_MOVES = True
                tries = [likelihood(st, one.blind, *drawn.draw(rng)) for _ in range(400)]
                WANT_MOVES = False
                their_path = float(np.mean([t[0] for t in tries]))
                own_path = tries[0][1]
                own_moves = [m for m in tries[0][2] if m[0] == 'you']
                their_moves = []
                for at, m in enumerate(tries[0][2]):
                    if m[0] == 'them':
                        their_moves.append((m[1], float(np.mean([t[2][at][2] for t in tries]))))
                mean_post = float((w * d).sum())
                se_post = float(math.sqrt((w ** 2 * (d - mean_post) ** 2).sum()))
                got = {'game': game, 'seat': st.seat.name, 'ply': len(st.gone),
                       'window': isinstance(pub, Mixture),
                       'weights': {str(k + 1): round(v, 3) for k, v in (weights or {}).items()},
                       'reference': phrasing.show_action(ref, S),
                       'chosen': phrasing.show_action(chosen, S),
                       'review_cost': r.recheck[0], 'review_error': r.recheck[1],
                       'uniform_cost': float(d.mean()), 'uniform_error': float(d.std() / math.sqrt(len(d))),
                       'posterior_cost': mean_post, 'posterior_error': se_post, 'ess': float(ess),
                       'situation': phrasing.situation(r, S),
                       'reach_own': own_path, 'reach_theirs': their_path,
                       'reach': own_path * their_path,
                       'own_moves': [(m[1], round(m[2], 4)) for m in own_moves],
                       'their_moves': [(m, round(q, 4)) for m, q in their_moves]}
                found.append(got)
                print(json.dumps(got), flush=True)
    pathlib.Path(out).write_text(json.dumps(found, indent=1))


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
