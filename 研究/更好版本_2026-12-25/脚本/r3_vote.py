"""一致度：原五项 200 组随机权重里同时亮灯的比例。逐段看真假警报的一致度；多数票当红点（事后，第 37 个）。"""
from lab import *
import sig
L = Lab(); b = L.base; D = L.D; idx = pd.DatetimeIndex(D.dates); c = D.PQ; n = D.n
P = pickle.load(open(ROB + '/work/r2_members.pkl', 'rb')); g = np.array(P['g']); fl = np.unpackbits(P['fl'], axis=1)[:, :n].astype(bool)
v = fl[g == 'G2'].mean(0) * 100; cur = fl[-1].copy(); cur[:L.a] = False
tp = [idx.get_loc(t) for t in sig.tops(pd.Series(c, idx)) if t >= pd.Timestamp('2007-01-03')]
print('现行各段：段首、天数、段内最高一致度、63 日内自高点最深回落、误报')
rows = []
for s in sig.segments(cur):
    z = c[s[0]:min(n, s[-1]+64)]; dd = (z / np.maximum.accumulate(z) - 1).min(); rows.append((v[s].max(), dd > -.08))
    print('  ', idx[s[0]].date(), len(s), f'{v[s].max():.0f}%', f'{dd:.1%}', '误报' if dd > -.08 else '')
r = np.array(rows); print('误报段一致度中位 %.0f%%，真警报 %.0f%%' % (np.median(r[r[:, 1] == 1, 0]), np.median(r[r[:, 1] == 0, 0])))
print('各顶之前 30 日到之后 5 日的最高一致度', [(str(idx[t].date()), f'{v[max(0,t-30):t+6].max():.0f}%') for t in tp])
v0 = v.copy(); v0[:L.a] = 0
for lo, hi in [(1, 20), (20, 50), (50, 80), (80, 101)]:
    seg = [s for s in sig.segments(v0 >= 1) if lo <= v0[s].max() < hi]; bad = 0; f = []
    for s in seg:
        z = c[s[0]:min(n, s[-1]+64)]; bad += (z / np.maximum.accumulate(z) - 1).min() > -.08; f.append(c[min(n-1, s[0]+30)] / c[s[0]] - 1)
    print(f'  一致度最高到 {lo}–{hi}% 的段 {len(seg)}，误报 {bad}，段首后 30 日平均 {np.mean(f)*100 if f else np.nan:+.1f}%')
# 多数票
wR = [w for w, x in zip(P['w'], g) if x == 'G2']
T = [L.temp(w) for w in wR]; reds = [L.reds(t) for t in T]
for th in (30, 50, 70):
    e = tuple(np.mean([r_[0][k] for r_ in reds], 0) * 100 >= th for k in (0, 1))
    R = [tuple(np.mean([r_[1][m][k] for r_ in reds], 0) * 100 >= th for k in (0, 1)) for m in range(16)]
    r = L.run(e, R); s = sig.report(e[0] | e[1], pd.Series(c, idx), [idx[t] for t in tp])
    print(row(f'一致度 ≥ {th}% 算红点', r, b), f"段{s['段']} 天{s['天']} 抓{s['抓到']}/{s['顶']} 误报{s['误报']} 30日{s['f30']:+.1f}%")
