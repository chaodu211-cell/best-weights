"""天花板对空仓天数敏感吗：完美红点（顶当天）、空到底部为止；现行红点换天数。"""
from lab import *
import sig
L = Lab(); b = L.base; D = L.D
idx = pd.DatetimeIndex(D.dates); close = pd.Series(D.PQ, idx); c = close.values
ti = [idx.get_loc(t) for t in sig.tops(close) if t >= pd.Timestamp('2007-01-03')]
e, R = L.reds(L.T0); z = np.zeros(D.n, bool); o = z.copy(); o[ti] = True
for d in (10, 20, 30, 45, 63, 90):
    p = dict(red_days=d, red_ad_days=d); r = L.run((o, z), [(o, z)] * 16, p=p); q = L.run(e, R, p=p)
    print(f'空仓 {d:2d} 天', row('完美红点', r, b), '||', row('现行红点', q, b)[17:])
h = z.copy()
for i in ti:
    j = i + 1
    while j < D.n and c[j] < c[i]: j += 1
    lo = i + int(np.argmin(c[i:j])); h[i:lo] = True
r = L.run((h, z), [(h, z)] * 16, p=dict(red_days=1, red_ad_days=1)); print('从顶空到底（神仙操作）', row('', r, b), '空仓天数', int(h.sum()))
