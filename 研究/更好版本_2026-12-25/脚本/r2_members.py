"""第二轮：把 72 + 200 + 1000 个配方各跑一份，存下每个配方的日收益、红点日，以及各委员会的目标之和。"""
import sys, itertools
from multiprocessing import Pool
from lab import *
KEYS = OLD + NEW
CROWD, LEV, NUMB = ['narrow', 'top2', 'share', 'mom', 'com', 'semi'], ['lev', 'pc', 'hiv'], ['vix', 'ts', 'cor', 'crd']
def recipes():
    out = []
    for a, b, c in itertools.product(CROWD, LEV, NUMB): out.append(('G1', {a: 1., b: 1., c: 1.}))
    g = np.random.default_rng(20261225)
    for w in g.dirichlet(np.ones(5), 200): out.append(('G2', dict(zip(OLD, w))))
    for seed in range(40):                                   # 与 b11_subsets.py 同一总体；种子 0–7 是 G3
        rng = np.random.default_rng([20261225, 11, seed])
        for _ in range(25):
            k = rng.integers(3, 16); ks = rng.choice(len(KEYS), k, replace=False)
            out.append(('G3' if seed < 8 else 'X', {KEYS[i]: 1.0 for i in ks}))
    out.append(('现行', dict(W0)))
    return out
_L = None
def init():
    global _L; _L = Lab()
def one(L, w):
    D, E = L.D, L.E
    e, R = L.reds(L.temp(w))
    p = core2.BASE; q = dict(core2.BASE, band=.10, scale=.85)
    ent = lambda src: np.r_[False, (src[1:] >= 0) & (src[1:] != src[:-1])]
    x, win, src, sel, _ = E.member(p, dict(D.S, red=e[0], red_ad=e[1])); eE = ent(src)
    nE, *_ = E.nav(p, x, sel, eE)
    xs, eR = np.zeros(D.n), np.zeros(D.n, bool)
    for m in range(16):
        y, win, src, sel, _ = E.member(q, dict(D.R[m], red=R[m][0], red_ad=R[m][1])); xs += y / 16; eR |= ent(src)
    nR, *_ = E.nav(q, xs * .85, sel, eR)
    return x, eE, xs, eR, nE, nR, e[0] | e[1]
def job(a):
    i0, rs = a; L = _L; n = L.D.n
    acc = {}; ret = np.empty((len(rs), 2, L.b - L.a + 1), np.float32); fl = np.empty((len(rs), n), bool)
    for i, (g, w) in enumerate(rs):
        x, eE, xs, eR, nE, nR, f = one(L, w)
        z = acc.setdefault(g, [np.zeros(n), np.zeros(n, bool), np.zeros(n), np.zeros(n, bool), 0])
        z[0] += x; z[1] |= eE; z[2] += xs; z[3] |= eR; z[4] += 1
        ret[i, 0] = np.r_[0, np.diff(np.log(nE))]; ret[i, 1] = np.r_[0, np.diff(np.log(nR))]; fl[i] = f
    return i0, acc, ret, fl
if __name__ == '__main__':
    rs = recipes(); blk = 24
    with Pool(4, init) as p: res = sorted(p.imap_unordered(job, [(i, rs[i:i+blk]) for i in range(0, len(rs), blk)]), key=lambda z: z[0])
    ret = np.concatenate([r[2] for r in res]); fl = np.concatenate([r[3] for r in res]); acc = {}
    for r in res:
        for g, z in r[1].items():
            a = acc.setdefault(g, [0, False, 0, False, 0])
            for k in range(5): a[k] = (a[k] | z[k]) if k in (1, 3) else a[k] + z[k]
    pickle.dump(dict(acc=acc, ret=ret, fl=np.packbits(fl, axis=1), n=fl.shape[1], g=[r[0] for r in rs], w=[r[1] for r in rs]), open(ROB + '/work/r2_members.pkl', 'wb'))
    print('配方', ret.shape, '日收益缺失', int(np.isnan(ret).sum()))
