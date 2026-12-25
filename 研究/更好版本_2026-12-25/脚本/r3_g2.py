"""G2（原五项、权重取平均）和现行的正面比较：同风险年化、分半、换种子、压力。"""
import r2_members as RM
from lab import *
L = Lab(); b = L.base; D, E = L.D, L.E; d = D.dates[L.a:L.b+1]; q0 = dict(core2.BASE, band=.10, scale=.85)
ent = lambda s: np.r_[False, (s[1:] >= 0) & (s[1:] != s[:-1])]
def cache(ws): return [L.reds(L.temp(dict(zip(OLD, w)))) for w in ws]
def com(C, p=None, river=True):
    p1 = dict(core2.BASE, **(p or {})); q = dict(q0, **(p or {})); X = Y = 0; eX = eY = np.zeros(D.n, bool)
    for e, R in C:
        x, _, s, sel, _ = E.member(p1, dict(D.S, red=e[0], red_ad=e[1])); X = X + x; eX = eX | ent(s)
        if river:
            for m in range(16):
                x, _, s, sel, _ = E.member(q, dict(D.R[m], red=R[m][0], red_ad=R[m][1])); Y = Y + x / 16; eY = eY | ent(s)
    a = E.nav(p1, X / len(C), sel, eX)[0]; y = E.nav(q, Y / len(C) * .85, sel, eY)[0] if river else None
    return a, y
def sr(nav, ref, i=0, j=None):          # 把波动放缩到和 ref 一样后的年化
    r = np.diff(np.log(nav[i:j])); s = np.diff(np.log(ref[i:j])); k = s.std() / r.std(); ar = np.expm1(r) * k; return np.exp(np.log1p(ar).mean() * 252) - 1
g = np.random.default_rng(20261225).dirichlet(np.ones(5), 200)
base = L.run(*L.reds(L.T0), full=True); bE, bR = base['x']['nav'], base['y']['nav']
C = cache(g[:64]); a, y = com(C); h = L.half
for nm, v, r in (('Exeter', a, bE), ('River', y, bR)):
    f = lambda i, j: f"{(sr(v, r, i, j) - sr(r, r, i, j)) * 100:+.1f}"
    m = stats(v, d); print(nm, f"{m['cagr']*100:.1f}/{m['mdd']*100:.1f}/{m['sharpe']:.3f}", '同风险年化差（点） 全期', f(0, None), '前半', f(0, h + 1), '后半', f(h, None))
print('换种子（各 32 组权重）Exeter / River 夏普')
o = []
for s in range(6):
    a, y = com(cache(np.random.default_rng(100 + s).dirichlet(np.ones(5), 32))); o.append((stats(a, d)['sharpe'], stats(y, d)['sharpe']))
print('  ', np.round(o, 3).tolist())
print('压力（现行 → G2）')
C2 = C[:32]
for nm, p in [('晚一天', dict(delay=1)), ('成本翻倍', dict(cost_mult=2)), ('晚一天且成本翻倍', dict(delay=1, cost_mult=2)), ('红点空仓 24 天', dict(red_days=24, red_ad_days=24)), ('红点空仓 36 天', dict(red_days=36, red_ad_days=36))]:
    e, R = L.reds(L.T0); r = L.run(e, R, p=p); a, y = com(C2, p); m1, m2 = stats(a, d), stats(y, d)
    print(f"   {nm:10s} Exeter {r['E']['all'][2]:.3f}/{r['E']['all'][1]*100:.1f} → {m1['sharpe']:.3f}/{m1['mdd']*100:.1f} | River {r['R']['all'][2]:.3f}/{r['R']['all'][1]*100:.1f} → {m2['sharpe']:.3f}/{m2['mdd']*100:.1f}")
