"""概念诊断：红点整体循环错开（≥252 天），委员会、单个配方平均、现行版的夏普分布。"""
import sys
from multiprocessing import Pool
from lab import *
import r2_members as RM
_ = None
def init():
    global _L, _F
    _L = Lab(); rs = RM.recipes(); g = [r[0] for r in rs]
    pick = {k: [i for i, x in enumerate(g) if x == k][:m] for k, m in dict(G1=72, G2=48, G3=48, 现行=1).items()}
    _F = {k: [_L.reds(_L.temp(rs[i][1])) for i in v] for k, v in pick.items()}
ent = lambda src: np.r_[False, (src[1:] >= 0) & (src[1:] != src[:-1])]
def job(sh):
    L = _L; D, E = L.D, L.E; a, z = L.a - 1, L.b + 1; q = dict(core2.BASE, band=.10, scale=.85); out = []
    def sf(v):
        if sh == 0: return v
        w = v.copy(); w[a:z] = np.roll(v[a:z], sh); return w
    for k, mem in _F.items():
        X = np.zeros(D.n); Y = np.zeros(D.n); eX = np.zeros(D.n, bool); eY = eX.copy(); one = []
        for e, R in mem:
            x, _, src, sel, _ = E.member(core2.BASE, dict(D.S, red=sf(e[0]), red_ad=sf(e[1]))); n1 = ent(src); X += x; eX |= n1
            y = np.zeros(D.n); n2 = np.zeros(D.n, bool)
            for m in range(16):
                t, _, src, sel, _ = E.member(q, dict(D.R[m], red=sf(R[m][0]), red_ad=sf(R[m][1]))); y += t / 16; n2 |= ent(src)
            Y += y; eY |= n2
            one.append((stats(E.nav(core2.BASE, x, sel, n1)[0], D.dates[L.a:L.b+1])['sharpe'], stats(E.nav(q, y * .85, sel, n2)[0], D.dates[L.a:L.b+1])['sharpe']))
        r = [stats(E.nav(core2.BASE, X / len(mem), sel, eX)[0], D.dates[L.a:L.b+1]), stats(E.nav(q, Y / len(mem) * .85, sel, eY)[0], D.dates[L.a:L.b+1])]
        out.append([r[0]['sharpe'], r[1]['sharpe'], r[0]['mdd'], r[1]['mdd'], *np.mean(one, 0)])
    return sh, out
if __name__ == '__main__':
    N = int(sys.argv[1]); rng = np.random.default_rng([20261225, 21])
    T = 4983; shs = [0] + sorted(rng.choice(np.arange(252, T - 252), N, replace=False).tolist())
    with Pool(3, init) as p: res = dict(p.imap_unordered(job, shs))
    A = np.array([res[s] for s in shs]); np.save(ROB + '/work/r2_shift.npy', A)
    for i, k in enumerate(['G1 三柱', 'G2 原五项', 'G3 全体', '现行']):
        x = A[0, i]; z = A[1:, i]
        for j, nm in [(0, '合成 Exeter 夏普'), (1, '合成 River 夏普'), (4, '单配方平均 Exeter'), (5, '单配方平均 River'), (2, '合成 Exeter 回撤'), (3, '合成 River 回撤')]:
            print(f"{k:8s} {nm:16s} 实际 {x[j]:.3f}  错开 中位 {np.median(z[:, j]):.3f} 95% {np.quantile(z[:, j], .95):.3f}  p = {(1 + (z[:, j] >= x[j]).sum()) / (1 + len(z)):.4f}")
