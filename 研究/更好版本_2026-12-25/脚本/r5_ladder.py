"""红点的价值分几层：不用红点 → 因子随便抽 → 原五项随便给权重 → 现行 → 事后。分训练窗内外。"""
from lab import *
L = Lab(); b = L.base; D = L.D; z = np.zeros(D.n, bool); import sig
no = L.run((z, z), [(z, z)] * 16)
a = np.load(ROB + '/work/b11.npz')['Y']; q = np.load(ROB + '/work/r3_search.npz'); five = (q['X'][:, 5:] > 0).sum(1) == 0; F = q['Y'][five]
G = np.load(ROB + '/work/r4_grid.npz'); g = G['G']; g = np.hstack([g[:, :9], g[:, 15:24]])                      # 丢掉按 2016-10 分半的两段，列序同前
idx = pd.DatetimeIndex(D.dates); o = z.copy(); o[[idx.get_loc(t) for t in sig.tops(pd.Series(D.PQ, idx)) if t >= pd.Timestamp('2007-01-03')]] = True
rep = L.evaluate(L.temp(dict(zip(OLD, map(float, json.load(open(ROB + '/work/rep.json')))))))
hind = L.run((o, z), [(o, z)] * 16)
one = lambda r: np.array([r[s][e][2] for s in 'ER' for e in ('all', 'A', 'B')]); col = [a_ * 9 + k * 3 + 2 for a_ in (0, 1) for k in (0, 1, 2)]
n0 = one(no); rows = [('不用红点', n0), (f'18 个因子随便抽几个、等权（{len(a):,} 组平均）', a[:, col].mean(0)), (f'原五项，权重随便给（{len(F):,} 组平均）', F[:, col].mean(0)), (f'原五项，整数权重排一遍（{len(g):,} 组平均）', g[:, col].mean(0)),
    ('现行 1/2/3/2/1', one(b)), ('事后挑的 1/4/3/3/0', one(rep)), ('事后知道每个大顶，当天亮', one(hind))]
print('| 红点用什么 | Exeter 全期 | Exeter 前段 | Exeter 训练窗 | River 全期 | River 前段 | River 训练窗 |\n|---|---:|---:|---:|---:|---:|---:|')
for k, (nm, v) in enumerate(rows): print(f'| {nm} | ' + ' | '.join((f'{v[i]:.3f}' if i % 3 == 0 else '—' if k == 0 else f'{v[i] - n0[i]:+.3f}'.replace('-', '−')) for i in range(6)) + ' |')
print('（全期是夏普；前段、训练窗是比「不用红点」多多少；不用红点时前段、训练窗的夏普', np.round(n0[[1, 2, 4, 5]], 3).tolist(), '）')
for nm, Y in (('原五项随机权重', F), ('整数权重网格', g)):
    d = Y[:, col] - one(b); print(nm, '前段两套都不输现行 %.0f%%，训练窗两套都不输 %.1f%%；现行在其中的名次 前段 E %.0f%% R %.0f%%，训练窗 E %.0f%% R %.0f%%' % (((d[:, 1] >= 0) & (d[:, 4] >= 0)).mean() * 100, ((d[:, 2] >= 0) & (d[:, 5] >= 0)).mean() * 100, *[(d[:, i] < 0).mean() * 100 for i in (1, 4, 2, 5)]))
