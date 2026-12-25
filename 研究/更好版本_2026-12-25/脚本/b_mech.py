"""B7–B10：门槛取平均、冷下来才回来、又热又掉队、逐年重训权重。"""
import json, pickle
from lab import *
import sig
L = Lab(); b = L.base; D = L.D; E = L.E
close = pd.Series(D.PQ, pd.DatetimeIndex(D.dates)); tp = [t for t in sig.tops(close) if t >= pd.Timestamp('2007-01-03')]
SIG = {}
def show(name, r, flag=None):
    c = stage1(r, b); t = ''
    if flag is not None:
        s = SIG[name.split()[0]] = sig.report(flag, close, tp); t = f"| 段{s['段']} 天{s['天']} 抓{s['抓到']}/{s['顶']} 误报{s['误报']} 30日{s['f30']:+.1f}%"
    print(row(name, r, b), '|', '过' if all(c) else '不过' + ''.join('123'[i] for i in range(3) if not c[i]), t)
    return r
out = {}
# —— B7：27 组门槛，目标取平均 ——
import itertools
T = L.T0
grid = list(itertools.product([96., 97., 98.], [756, 1008, 1260], [2, 3, 4]))
t3 = {p: rmin(T, p) for p in (2, 3, 4)}
fl = {}
for p in (2, 3, 4):
    prev = np.r_[np.nan, t3[p][:-1]]
    for w in (756, 1008, 1260):
        q = quants(prev, w, 504, np.array([.96, .97, .98]))
        for a, qq in enumerate((96., 97., 98.)):
            with np.errstate(invalid='ignore'):
                fl[(qq, w, p)] = L.up(t3[p] > q[a])
z = np.zeros(D.n, bool)
def avg_exeter(flags):
    ex, en = [], np.zeros(D.n, bool)
    for f in flags:
        S = dict(D.S, red=f, red_ad=z)
        exp, win, src, sel, gate = E.member(core2.BASE, S)
        ex.append(exp); en |= np.r_[False, (src[1:] >= 0) & (src[1:] != src[:-1])]
    m = np.mean(ex, 0)
    nav, turn, nreb, a, bb = E.nav(core2.BASE, m, sel, en)
    return nav
def avg_river(flags):
    # River 每套本来就用自己的参数；这里每套再在 27 组门槛上平均
    p = dict(core2.BASE, band=0.10, scale=0.85); ex, en = [], np.zeros(D.n, bool)
    for m in range(16):
        for f in flags:
            exp, win, src, sel, gate = E.member(p, dict(D.R[m], red=f, red_ad=z))
            ex.append(exp); en |= np.r_[False, (src[1:] >= 0) & (src[1:] != src[:-1])]
    nav, *_ = E.nav(p, np.mean(ex, 0) * .85, sel, en)
    return nav
F = [fl[g] for g in grid]
r = dict(E=L.metrics(avg_exeter(F)), R=L.metrics(avg_river(F)))
out['B7'] = show('B7 门槛取平均', r, np.mean(F, 0) >= .5)
print('   27 组门槛单独跑 Exeter 夏普：', np.round(sorted(E.exeter(S=dict(red=f, red_ad=z))['sharpe'] for f in F), 3))
# —— B8：冷下来才回来 ——
def cool(T, flag_up, persist=3):
    """亮灯后空仓，直到连 3 日温度最低值跌破滚动 5 年 80% 分位；最短 10、最长 63 天 → 空仓日"""
    t3 = rmin(T, 3); q80 = L_up_f(quants(np.r_[np.nan, t3[:-1]], 1260, 504, np.array([.80]))[0]); tt = L_up_f(t3)
    out = np.zeros(D.n, bool); on = False; k = 0
    for t in range(D.n):
        if flag_up[t]:
            on = True; k = 0
        elif on:
            k += 1
            if (k >= 10 and tt[t] < q80[t]) or k >= 63: on = False
        out[t] = on
    return out
def L_up_f(v):
    x = np.full(D.n, np.nan); x[L.ok] = v[L.j[L.ok]]; return x
e, R = L.reds(T)
ce = cool(T, e[0] | e[1]); cR = [cool(T, a | c) for a, c in R]
p1 = dict(red_days=1, red_ad_days=1)
r = L.run((ce, z), [(c, z) for c in cR], p=p1)
out['B8'] = show('B8 冷下来才回来', r, e[0] | e[1])
# —— B9：红点当天宽度背离分 ≥ 50 ——
live = json.load(open(ROB + '/dl/bw_live.json'))['series']
bs = pd.Series(live['breadth_score'], pd.DatetimeIndex(live['dates']), dtype=float).reindex(pd.DatetimeIndex(D.dates)).values
g2 = bs >= 50                                                # 缺读数的日子算不过
r = L.run((e[0] & g2, e[1] & g2), [(a & g2, c & g2) for a, c in R])
out['B9'] = show('B9 又热又掉队', r, (e[0] | e[1]) & g2)
# —— B10：逐年重训权重（非负逻辑回归，18 项）——
from scipy.optimize import minimize
keys = OLD + NEW
X = np.vstack([L.leg[k] for k in keys]).T; X = np.where(np.isnan(X), 50, X) / 50 - 1
qq = pickle.load(open(ROB + '/work/bw_full.pkl', 'rb'))['qqq']['close'].reindex(L.idx).values
y = np.full(L.n, np.nan)
for t in range(L.n - 30):
    y[t] = qq[t+1:t+31].min() / qq[t] - 1 <= -0.08
print('标签基准率 %.3f' % np.nanmean(y))
years = sorted(set(L.idx.year)); Tw = np.full(L.n, np.nan); W = {}
good = ~np.isnan(L.T0)
for yr in years:
    te = np.flatnonzero(L.idx.year == yr)
    if yr < 2011:
        Tw[te] = X[te].mean(1); continue
    first = te[0]; tr = np.flatnonzero(good & (np.arange(L.n) <= first - 32) & ~np.isnan(y))
    A, yy = X[tr], y[tr]
    def f(w):
        z_ = A @ w[1:] + w[0]; pz = 1 / (1 + np.exp(-z_))
        ll = -np.mean(yy * np.log(pz + 1e-12) + (1 - yy) * np.log(1 - pz + 1e-12)) + 0.05 * np.sum(w[1:] ** 2)
        gd = A.T @ (pz - yy) / len(yy) + 0.10 * w[1:]
        return ll, np.r_[np.mean(pz - yy), gd]
    o = minimize(f, np.r_[-1.5, np.full(len(keys), .05)], jac=True, method='L-BFGS-B', bounds=[(None, None)] + [(0, None)] * len(keys))
    w = o.x[1:]; W[yr] = w
    Tw[te] = X[te] @ w / max(w.sum(), 1e-9)
Tw[~good] = np.nan
r = L.evaluate(Tw); e2, _ = L.reds(Tw)
out['B10'] = show('B10 逐年重训', r, e2[0] | e2[1])
wt = pd.DataFrame(W, index=[CN[k] for k in keys]).T; print((wt.div(wt.sum(1), axis=0) * 100).round(0).astype(int).to_string())
pickle.dump(out, open(ROB + '/work/b_mech.pkl', 'wb')); pickle.dump(SIG, open(ROB + '/work/b_sig.pkl', 'wb'))
