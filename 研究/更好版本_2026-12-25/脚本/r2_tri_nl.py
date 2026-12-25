"""G4 vix反转委员会；G5 净流动性。"""
import vx
from lab import *
import sig
L = Lab(); b = L.base; D, E, M, n = L.D, L.E, L.M, L.n
# —— G5 ——
rd = lambda s: pd.to_numeric(pd.read_csv(f'{ROB}/dl/fred/{s}.csv', index_col=0, parse_dates=True).iloc[:, 0], errors='coerce').dropna()
wal, tga, rrp = rd('WALCL'), rd('WTREGEN'), rd('RRPONTSYD')
nl = wal - tga.reindex(wal.index).ffill() - rrp.reindex(wal.index.union(rrp.index)).ffill().reindex(wal.index).fillna(0) * 1000
g13 = nl / nl.shift(13) - 1
avail = g13.copy(); avail.index = avail.index + pd.offsets.BDay(2)          # 周三数，周四盘后公布，周五收盘可用
raw = avail.reindex(L.idx.union(avail.index)).ffill(limit=10).reindex(L.idx).values
leg = L.pct(raw, -1); L.leg['nl'] = leg
print('净流动性 首日', L.idx[np.flatnonzero(~np.isnan(leg))[0]].date(), '缺', int(np.isnan(leg[400:]).sum()), '最新净流动性(万亿)', round(nl.iloc[-1] / 1e6, 2), '13周', f'{g13.iloc[-1]:+.1%}', '分位', round(leg[-1]), '与旧温度相关', round(pd.Series(leg).corr(pd.Series(L.T0)), 2))
close = pd.Series(D.PQ, pd.DatetimeIndex(D.dates)); tp = [t for t in sig.tops(close) if t >= pd.Timestamp('2007-01-03')]
T = L.temp(dict(W0, nl=2.0)); r5 = L.evaluate(T); e, _ = L.reds(T); s5 = s = sig.report(e[0] | e[1], close, tp)
print(row('G5 净流动性', r5, b), stage1(r5, b), f"段{s['段']} 天{s['天']} 抓{s['抓到']}/{s['顶']} 误报{s['误报']} 30日{s['f30']:+.1f}%")
# —— G4 ——
c = vx.curve([str(d.date()) for d in L.idx], k=7); c.index = L.idx
f = lambda k: (c[k].fillna((c[k-1] + c[k+1]) / 2) - c[1])
S = {3: f(3).values, 4: pd.read_pickle(ROB + '/work/s41_full.pkl').values, 5: f(5).values}   # 仓库的 S41 只存倒挂起止，连 4 日要用全序列
print('S41 核对', float(np.nanmax(np.abs(f(4).values - M.s41))), '缺', {k: int(np.isnan(v[L.idx.searchsorted(pd.Timestamp('2007-01-03')):]).sum()) for k, v in S.items()})
us = [dict(U0, **{k: v for k, v in s_.items() if k in U0}) for s_ in SETS]
bl = M.blue(U0)[0]; bR = [M.blue(u)[0] for u in us]
def fl(b_, k, p):
    ev = B.release(b_, S[k], p, 126); z = np.zeros(n, bool); z[ev] = True; return L.up(z), ev
e0, R0 = L.reds(L.T0); q = dict(core2.BASE, band=.10, scale=.85)
ent = lambda src: np.r_[False, (src[1:] >= 0) & (src[1:] != src[:-1])]
xE, eE, xR, eR, single = 0, False, 0, False, {}
for k in (3, 4, 5):
    for p in (2, 3, 4):
        z, ev = fl(bl, k, p)
        x, _, src, sel, _ = E.member(core2.BASE, dict(D.S, red=e0[0], red_ad=e0[1], tri=z)); xE = xE + x / 9; eE = eE | ent(src)
        y = 0; en = False
        for m in range(16):
            x, _, src, sel, _ = E.member(q, dict(D.R[m], red=R0[m][0], red_ad=R0[m][1], tri=fl(bR[m], k, p)[0])); y = y + x / 16; en = en | ent(src)
        xR = xR + y / 9; eR = eR | en
        r = L.run(e0, R0, extra=dict(tri=z), extraR=[dict(tri=fl(bR[m], k, p)[0]) for m in range(16)]); single[(k, p)] = r
        print(row(f'  单个 {k}-1 连{p}日', r, b), len(ev), '次')
nE, *_ = E.nav(core2.BASE, xE, sel, eE); nR, *_ = E.nav(q, xR * .85, sel, eR)
r4 = dict(E=L.metrics(nE), R=L.metrics(nR)); print(row('G4 vix反转委员会', r4, b), stage1(r4, b))
pickle.dump(dict(G4=r4, G5=r5, sigG5=s5, single=single), open(ROB + '/work/r2_tri_nl.pkl', 'wb'))
