"""9 个过第一关的配方是不是碰巧：① 两段互不相关时该有几个；② 整数权重网格上这片区域有多大、多平。"""
import itertools
from multiprocessing import Pool
from lab import *
import sig
_L = None
def init():
    global _L; _L = Lab()
GRID = [w for w in itertools.product((0, 1, 2), (1, 2, 3, 4, 5), (0, 1, 2, 3, 4), (1, 2, 3, 4, 5), (0, 1, 2)) if sum(w)]
def job(ws):
    o = []
    for w in ws:
        r = _L.evaluate(_L.temp(dict(zip(OLD, map(float, w))))); o.append([r[s][e][i] for s in 'ER' for e in ('all', 'A', 'B', 'H1', 'H2') for i in (0, 1, 2)])
    return o
if __name__ == '__main__':
    z = np.load(ROB + '/work/r3_search.npz'); X, Y = z['X'], z['Y']; L = Lab(); b = L.base
    c = {(s, e): a * 9 + k * 3 + 2 for a, s in enumerate('ER') for k, e in enumerate(('all', 'A', 'B'))}
    d = lambda s, e: Y[:, c[(s, e)]] - b[s][e][2]
    five = (X[:, 5:] > 0).sum(1) == 0
    for nm, m in (('全部 4000', np.ones(len(X), bool)), ('只用原五项', five)):
        A = ((d('E', 'A') >= 0) & (d('R', 'A') >= 0))[m]; Bb = ((d('E', 'B') >= 0) & (d('R', 'B') >= 0))[m]
        print(f"{nm}: {m.sum()} 个；前段两套都不输 {A.mean():.1%}，后段两套都不输 {Bb.mean():.1%}；同时做到 {int((A & Bb).sum())} 个，若两段互不相关该有 {A.mean() * Bb.mean() * m.sum():.1f} 个")
    uniq = sorted({tuple(np.round(np.array(w) / sum(w), 6)): w for w in GRID}.values()); print('整数网格', len(GRID), '去重', len(uniq))
    blk = [uniq[i:i+12] for i in range(0, len(uniq), 12)]
    with Pool(3, init) as p: G = np.array([r for q in p.imap(job, blk) for r in q])
    np.savez(ROB + '/work/r4_grid.npz', W=np.array(uniq), G=G)
