"""C1–C4：vix反转的四种改法。D1–D3：蓝点加一项。"""
import pickle
from lab import *
import sig
L = Lab(); b = L.base; D = L.D; E = L.E; M = L.M; n = L.n
close = pd.Series(D.PQ, pd.DatetimeIndex(D.dates))
s41 = M.s41; dates = L.idx
qq = pickle.load(open(ROB + '/work/bw_full.pkl', 'rb'))['qqq']['close'].reindex(L.idx).values
ma10 = pd.Series(qq).rolling(10).mean().values
pos = {str(d.date()): i for i, d in enumerate(dates)}
gf = np.zeros(n, bool)
for k in list(D.raw['gfsi']['events']) + list(D.raw['gfsi'].get('restarts', {})):
    if k in pos: gf[pos[k]] = True
def tri_events(pre, persist=3, window=126, ma=False, wait=10):
    """前提日 pre；ma：解除日要在 10 日线上方，否则往后等 wait 天，其间再倒挂作废"""
    ev = B.release(pre, s41, persist, window)
    if not ma: return ev
    out = []
    for i in ev:
        for k in range(i, min(i + wait + 1, n)):
            if k > i and s41[k] < 0: break
            if qq[k] > ma10[k]: out.append(k); break
    return out
def flag(ev):
    z = np.zeros(n, bool); z[ev] = True; return L.up(z)
def blue(u): return M.blue(u)[0]
us = [dict(U0, **{k: v for k, v in s.items() if k in U0}) for s in SETS]
e0, R0 = L.reds(L.T0)
def go(name, ex, exR, p=None, note=''):
    r = L.run(e0, R0, p=p, extra=ex, extraR=exR); c = stage1(r, b)
    print(row(name, r, b), '|', '过' if all(c) else '不过' + ''.join('123'[i] for i in range(3) if not c[i]), note)
    return r
def lst(ev): return [str(dates[i].date()) for i in ev]
out = {}
bl0 = blue(U0); base_ev = tri_events(bl0); print('现行', lst(base_ev))
bR = [blue(u) for u in us]
ev = tri_events(bl0 | gf)
out['C1'] = go('C1 蓝点或GFSI底', dict(tri=flag(ev)), [dict(tri=flag(tri_events(x | gf))) for x in bR], note='新增 ' + str(sorted(set(lst(ev)) - set(lst(base_ev)))) + ' 去掉 ' + str(sorted(set(lst(base_ev)) - set(lst(ev)))))
v = M.vix
ev = tri_events(v >= 30)
out['C2'] = go('C2 VIX到过30', dict(tri=flag(ev)), [dict(tri=flag(tri_events(v >= u['blue_vix']))) for u in us], note='新增 ' + str(sorted(set(lst(ev)) - set(lst(base_ev)))) + ' 去掉 ' + str(sorted(set(lst(base_ev)) - set(lst(ev)))))
# C3：持有期内再倒挂就收掉。用逐日状态实现：持有日 = 信号后 34 天内且其间没有再倒挂
def hold_flags(ev, days):
    z = np.zeros(n, bool)
    for i in ev:
        for k in range(i, min(i + days, n)):
            if k > i and s41[k] < 0: break
            z[k] = True
    return z
import core2 as K
cutE = hold_flags(base_ev, 34)
def member_cut(S, st):
    exp, win, src, sel, gate = E.member(dict(K.BASE, tri_days=1), dict(S, tri=st))
    # 段内 src 归一到段首
    s2 = src.copy(); cur = -1
    for t in range(len(src)):
        if win[t] == 7 and src[t] >= 0:
            if not (t > 0 and win[t-1] == 7 and st[t-1]): cur = t
            s2[t] = cur
    return exp, s2, sel
def eval_cut(st, stR):
    exp, s2, sel = member_cut(dict(D.S, red=e0[0], red_ad=e0[1]), st)
    en = np.r_[False, (s2[1:] >= 0) & (s2[1:] != s2[:-1])]
    nE, *_ = E.nav(K.BASE, exp, sel, en)
    ex, en = [], np.zeros(D.n, bool)
    for m in range(16):
        x, s2, sel = member_cut(dict(D.R[m], red=R0[m][0], red_ad=R0[m][1]), stR[m])
        ex.append(x); en |= np.r_[False, (s2[1:] >= 0) & (s2[1:] != s2[:-1])]
    nR, *_ = E.nav(dict(K.BASE, band=.10), np.mean(ex, 0) * .85, sel, en)
    return dict(E=L.metrics(nE), R=L.metrics(nR))
full = lambda ev: L.up(np.isin(np.arange(n), [k for i in ev for k in range(i, min(i + 34, n))]))
r = eval_cut(full(base_ev), [full(tri_events(x)) for x in bR]); print(row('（核对：不收）', r, b))
r = eval_cut(L.up(cutE), [L.up(hold_flags(tri_events(x), 34)) for x in bR]); c = stage1(r, b)
cut = [(lst([i])[0], int(sum(s41[k] < 0 for k in range(i, i + 34)))) for i in base_ev if any(s41[k] < 0 for k in range(i, min(i + 34, n)))]
print(row('C3 再倒挂就收', r, b), '|', '过' if all(c) else '不过' + ''.join('123'[i] for i in range(3) if not c[i]), '涉及', cut); out['C3'] = r
ev = tri_events(bl0, ma=True)
out['C4'] = go('C4 站上10日线', dict(tri=flag(ev)), [dict(tri=flag(tri_events(x, ma=True))) for x in bR], note=str(lst(ev)))
# —— D：蓝点加一项 ——
u = U0; cap = u['blue_erpcap']; er = cap - M.erpw * (cap - np.minimum(M.erp, cap))
base4 = [M.p('top2', 252), M.p('ma20', 252), M.p('ratiod', 252), er]
bt0 = np.mean(base4, 0); days0 = np.arange(n) >= dates.searchsorted(pd.Timestamp('2007-01-03'))
N0 = int(((bt0 < 21.8) & (v >= 30) & days0).sum()); print('现行冷日', N0)
rp = M.rp
for i, k in enumerate(['pc', 'ts', 'cor']):
    X = np.vstack(base4 + [L.leg[k]]); bt = np.where(np.isnan(X[4]), bt0, np.nanmean(X, 0)); bt[np.isnan(bt0)] = np.nan
    cand = np.sort(bt[(v >= 30) & days0 & ~np.isnan(bt)]); th = cand[N0] if len(cand) > N0 else cand[-1]
    def cold(u_):
        with np.errstate(invalid='ignore'): c_ = (bt < th * u_['blue_th'] / 21.8) & (v >= u_['blue_vix'])
        return c_ & ~rp, c_ & rp
    bs, bo = cold(U0); ev = tri_events(bs)
    exR = []
    for u_ in us:
        x, y = cold(u_); exR.append(dict(blue=L.up(x), blue_soft=L.up(y), tri=flag(tri_events(x))))
    out[f'D{i+1}'] = go(f'D{i+1} 蓝点加{CN[k]}', dict(blue=L.up(bs), blue_soft=L.up(bo), tri=flag(ev)), exR,
        note=f'门槛 {th:.1f} 蓝点 {int((bs&days0).sum())} 天 新▲ {sorted(set(lst(ev))-set(lst(base_ev)))} 少▲ {sorted(set(lst(base_ev))-set(lst(ev)))}')
pickle.dump(out, open(ROB + '/work/c_right.pkl', 'wb'))
