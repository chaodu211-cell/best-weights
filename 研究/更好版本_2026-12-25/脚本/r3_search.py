"""大范围找配方：4,000 个随机子集（已跑）+ 4,000 个「原五项随机权重 + 0–3 个新因子」。看过第一关的有几个、在一段里胜出的到另一段怎样。"""
import sys
from multiprocessing import Pool
from lab import *
KEYS = OLD + NEW
_L = None
def init():
    global _L; _L = Lab()
def job(seed):
    rng = np.random.default_rng([20261225, 31, seed]); out = []
    for _ in range(25):
        w = np.zeros(len(KEYS)); w[:5] = rng.dirichlet(np.ones(5))
        k = rng.integers(0, 4)
        if k: w[5 + rng.choice(13, k, replace=False)] = rng.uniform(.05, .35, k)
        w /= w.sum(); r = _L.evaluate(_L.temp({KEYS[i]: w[i] for i in np.flatnonzero(w)}))
        out.append((w, [r[s][e][i] for s in 'ER' for e in ('all', 'A', 'B') for i in (0, 1, 2)]))
    return out
def read(nm, Y, base):
    c = {(s, e, i): a * 9 + bb * 3 + i for a, s in enumerate('ER') for bb, e in enumerate(('all', 'A', 'B')) for i in range(3)}
    d = lambda s, e: Y[:, c[(s, e, 2)]] - base[s][e][2]
    ok1 = np.all([d(s, e) >= 0 for s in 'ER' for e in 'AB'], 0)
    m = (d('E', 'all') + d('R', 'all')) / 2
    ok3 = np.all([Y[:, c[(s, 'all', 1)]] >= base[s]['all'][1] - .035 for s in 'ER'], 0)
    n = len(Y); g = ok1 & (m >= .03) & ok3
    print(f"{nm}: {n} 个，过第一关 {g.sum()}（{g.mean():.2%}），只看第 1 条过 {ok1.sum()}，全期平均差最高 {m.max():+.3f}，全期胜过现行的 {(m > 0).mean():.1%}")
    for x, y in (('A', 'B'), ('B', 'A')):
        w = (d('E', x) > .03) & (d('R', x) > .03)
        z = (d('E', y) + d('R', y)) / 2
        print(f"   在{'前' if x == 'A' else '后'}段两套都赢 0.03 以上的 {w.sum()} 个 → 另一段平均差 {z[w].mean() if w.any() else np.nan:+.3f}（全体平均 {z.mean():+.3f}），另一段也两套都赢的 {((d('E', y) > 0) & (d('R', y) > 0))[w].mean() if w.any() else np.nan:.0%}")
    return g
if __name__ == '__main__':
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 3, init) as p: res = [x for z in p.imap(job, range(int(sys.argv[1]) // 25)) for x in z]
    X = np.array([r[0] for r in res]); Y = np.array([r[1] for r in res]); np.savez(ROB + '/work/r3_search.npz', X=X, Y=Y)
    L = Lab(); z = np.load(ROB + '/work/b11.npz')
    read('18 项随机子集', z['Y'], L.base); g = read('原五项随机权重 + 0–3 个新因子', Y, L.base)
    for i in np.flatnonzero(g)[:12]:
        print('   过的：', {CN[KEYS[k]]: round(X[i, k], 2) for k in np.flatnonzero(X[i])}, np.round([Y[i, 2], Y[i, 11]], 3), '回撤', np.round([Y[i, 1], Y[i, 10]], 3))
    k0 = (X[:, 5:] > 0).sum(1); m = (Y[:, 2] + Y[:, 11]) / 2
    print('   新因子个数 → 平均夏普', {int(k): round(m[k0 == k].mean(), 3) for k in range(4)})
