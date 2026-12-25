"""右侧和左侧的天花板：事后知道哪几次好、哪几个底漏了。"""
from lab import *
import sig
L = Lab(); b = L.base; D = L.D
idx = pd.DatetimeIndex(D.dates); close = pd.Series(D.PQ, idx); c = close.values
e, R = L.reds(L.T0); rng = np.arange(D.n) >= L.a
def go(nm, **S):
    r = L.run(e, R, extra=S, extraR=[S] * 16); print(row(nm, r, b)); return r
tri = D.S['tri']; days = np.flatnonzero(tri & rng)
fl = lambda d: np.isin(np.arange(D.n), d)
f34 = {i: c[min(D.n-1, i+34)] / c[i] - 1 for i in days}
print('冻结面板 ▲', [(str(idx[i].date()), f'{f34[i]:+.1%}') for i in days])
go('▲ 现行（16 套同用）', tri=fl(days))
go('去掉 34 日为负的', tri=fl([i for i in days if f34[i] > 0]))
go('去掉最差 3 次', tri=fl(sorted(days, key=lambda i: f34[i])[3:]))
# 各次大跌的底：顶之后到创新高之前的最低点
tops = [t for t in sig.tops(close) if t >= pd.Timestamp('2007-01-03')]
low = []
for k, t in enumerate(tops):
    i = idx.get_loc(t); j = i + 1
    while j < D.n and c[j] < c[i]: j += 1
    lo = i + int(np.argmin(c[i:j])); low.append(lo)
low = sorted(set(low))
print('底', [str(idx[i].date()) for i in low])
for k in (0, 3, 5, 10):
    go(f'▲ 换成每个底后 {k} 天', tri=fl([i + k for i in low if i + k < D.n]))
for k in (3, 5, 10):
    go(f'▲ 现行 + 每个底后 {k} 天', tri=fl(list(days) + [i + k for i in low if i + k < D.n]))
z = np.zeros(D.n, bool)
go('没有 ▲', tri=z)
# 蓝点：换成底当天（零误报）
B0 = D.S['blue']
go('蓝点换成底当天 5 天内', blue=fl([i + k for i in low for k in range(5) if i + k < D.n]))
go('GFSI 底换成每个底后 5 天', gfsi=fl([i + 5 for i in low if i + 5 < D.n]))
go('▲ 和 GFSI 底都换成底后 5 天', gfsi=fl([i + 5 for i in low if i + 5 < D.n]), tri=fl([i + 5 for i in low if i + 5 < D.n]))
