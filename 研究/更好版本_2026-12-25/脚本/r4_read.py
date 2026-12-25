from lab import *
import sig
z = np.load(ROB + '/work/r4_grid.npz'); W, G = z['W'].astype(float), z['G']; L = Lab(); b = L.base
c = {(s, e, i): a * 15 + k * 3 + i for a, s in enumerate('ER') for k, e in enumerate(('all', 'A', 'B', 'H1', 'H2')) for i in range(3)}
d = lambda s, e: G[:, c[(s, e, 2)]] - b[s][e][2]
ok1 = np.all([d(s, e) >= 0 for s in 'ER' for e in 'AB'], 0); m = (d('E', 'all') + d('R', 'all')) / 2
ok3 = np.all([G[:, c[(s, 'all', 1)]] >= b[s]['all'][1] - .035 for s in 'ER'], 0); g = ok1 & (m >= .03) & ok3
A = (d('E', 'A') >= 0) & (d('R', 'A') >= 0); Bb = (d('E', 'B') >= 0) & (d('R', 'B') >= 0)
print(f'网格 {len(W)}：过第一关 {g.sum()}，两段都不输 {(A & Bb).sum()}（互不相关该有 {A.mean() * Bb.mean() * len(W):.1f}）；全期平均差 中位 {np.median(m):+.3f} 最高 {m.max():+.3f}')
P = W / W.sum(1, keepdims=True); o = np.argsort(-m)
print('过第一关的（narrow/top2/lev/vix/share，全期平均差，E 前后，R 前后）')
for i in [j for j in o if g[j]][:20]: print('  ', '/'.join(str(int(x)) for x in W[i]), f"{m[i]:+.3f}  E {d('E','A')[i]:+.3f}/{d('E','B')[i]:+.3f}  R {d('R','A')[i]:+.3f}/{d('R','B')[i]:+.3f}  回撤 {G[i, c[('E','all',1)]]*100:.1f}/{G[i, c[('R','all',1)]]*100:.1f}")
print('每个过关点的邻居（权重占比距离 < 0.08）平均差：')
for i in [j for j in o if g[j]][:8]:
    D_ = np.abs(P - P[i]).sum(1) / 2; k = (D_ < .08) & (D_ > 0); print('  ', '/'.join(str(int(x)) for x in W[i]), f'邻居 {k.sum()} 个，平均 {m[k].mean():+.3f}，过第一关 {g[k].mean():.0%}，最差 {m[k].min():+.3f}')
i0 = np.argmin(np.abs(P - np.array([1, 2, 3, 2, 1]) / 9).sum(1)); D_ = np.abs(P - P[i0]).sum(1) / 2; k = (D_ < .08) & (D_ > 0)
print('现行 1/2/3/2/1 的邻居', k.sum(), f'个，平均 {m[k].mean():+.3f}，好于现行的 {(m[k] > 0).mean():.0%}，最好 {m[k].max():+.3f} 最差 {m[k].min():+.3f}')
close = pd.Series(L.D.PQ, pd.DatetimeIndex(L.D.dates)); tp = [t for t in sig.tops(close) if t >= pd.Timestamp('2007-01-03')]
print('当预警看：')
for i in [i0] + [j for j in o if g[j]][:4]:
    e, _ = L.reds(L.temp(dict(zip(OLD, W[i])))); s = sig.report(e[0] | e[1], close, tp); print('  ', '/'.join(str(int(x)) for x in W[i]), f"段{s['段']} 天{s['天']} 抓{s['抓到']}/{s['顶']} 误报{s['误报']} 30日{s['f30']:+.1f}%")
