"""两个顶部信号各自「碰巧盖住一个顶」的机会：任意一天前 30 到后 5 日内亮过灯的比例。"""
from core2 import Data
import numpy as np, pandas as pd, sig
D = Data(); idx = pd.DatetimeIndex(D.dates); a = D.start; n = D.n
def cov(v):
    c = np.cumsum(np.r_[0, v]); t = np.arange(a, n); return ((c[np.minimum(n, t + 6)] - c[np.maximum(0, t - 30)]) > 0).mean()
r = D.S['red'] | D.S['red_ad']; g = D.S['gtop']
print('红点 %.0f%%  GFSI 顶 %.0f%%  任一 %.0f%%' % (cov(r) * 100, cov(g) * 100, cov(r | g) * 100))
print('GFSI 顶段数', len(sig.segments(g & (np.arange(n) >= a))), '天数', int(g[a:].sum()), '起', idx[np.flatnonzero(g)[0]].date())
tp = [idx.get_loc(t) for t in sig.tops(pd.Series(D.PQ, idx)) if t >= pd.Timestamp('2007-01-03')]
rng = np.random.default_rng(5); q = []
for s in rng.integers(252, n - a - 252, 4000):
    z = np.zeros(n, bool); z[a:] = np.roll((r | g)[a:], s); q.append(sum(z[max(0, t-30):t+6].any() for t in tp))
q = np.array(q); print('合并后随机错开平均盖住 %.1f 个，最多 %d 个，盖住 14 个的比例 %.4f' % (q.mean(), q.max(), (q >= 14).mean()))
