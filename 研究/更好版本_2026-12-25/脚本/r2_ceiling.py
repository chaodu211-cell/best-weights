"""天花板：现行红点去掉误报 / 补上漏掉的顶 / 全抓且零误报；C1 新增的 ▲ 之后怎么走。"""
from lab import *
import sig
L = Lab(); b = L.base; D = L.D
idx = pd.DatetimeIndex(D.dates); close = pd.Series(D.PQ, idx)
tp = [t for t in sig.tops(close) if t >= pd.Timestamp('2007-01-03')]
e, R = L.reds(L.T0); f = e[0] | e[1]
seg = sig.segments(f & (np.arange(D.n) >= L.a))
c = close.values; ti = [idx.get_loc(t) for t in tp]
def false_ep(s):
    z = c[s[0]:min(D.n, s[-1]+64)]; return (z / np.maximum.accumulate(z) - 1).min() > -.08
bad = [s for s in seg if false_ep(s)]; good = [s for s in seg if not false_ep(s)]
print('误报段', [str(idx[s[0]].date()) for s in bad]); print('没误报的段', [str(idx[s[0]].date()) for s in good])
caught = [t for t in ti if f[max(0, t-30):t+6].any()]; miss = [t for t in ti if t not in caught]
print('漏掉的顶', [str(idx[t].date()) for t in miss])
z = np.zeros(D.n, bool)
def without(v, segs):
    w = v.copy()
    for s in segs: w[s[0]:s[-1]+1] = False
    return w
def add(v, days):
    w = v.copy(); w[days] = True; return w
def go(nm, fE, fR):
    r = L.run(fE, fR); print(row(nm, r, b)); return r
go('去掉全部误报', (without(e[0], bad), without(e[1], bad)), [(without(x, bad), without(y, bad)) for x, y in R])
go('补上漏掉的顶', (add(e[0], miss), e[1]), [(add(x, miss), y) for x, y in R])
go('两样都做到', (add(without(e[0], bad), miss), without(e[1], bad)), [(add(without(x, bad), miss), without(y, bad)) for x, y in R])
o = np.zeros(D.n, bool); o[ti] = True
go('顶当天全抓零误报', (o, z), [(o, z)] * 16)
o2 = np.zeros(D.n, bool); o2[[t + 5 for t in ti]] = True
go('  晚 5 天', (o2, z), [(o2, z)] * 16)
go('完全没有红点', (z, z), [(z, z)] * 16)
# 单段的重量：逐段去掉
print('逐段去掉后的夏普变化（Exeter / River）')
for s in seg:
    r = L.run((without(e[0], [s]), without(e[1], [s])), [(without(x, [s]), without(y, [s])) for x, y in R])
    print('  ', str(idx[s[0]].date()), len(s), '误报' if s in bad else '    ', '%+.3f / %+.3f' % (r['E']['all'][2] - b['E']['all'][2], r['R']['all'][2] - b['R']['all'][2]))
# —— ▲ 事件 ——
qq = pickle.load(open(ROB + '/work/bw_full.pkl', 'rb'))['qqq']['close'].reindex(L.idx)
q = qq.values; n = L.n
def ev(days):
    for d in days:
        i = L.idx.get_loc(pd.Timestamp(d)); g = lambda k: (q[i+k] / q[i] - 1) * 100 if i + k < n else np.nan
        w = q[i+1:min(n, i+35)]; print('  ', d, 'QQQ 之后 10/34/63 日 %+.1f %+.1f %+.1f' % (g(10), g(34), g(63)), '34 日内最深 %+.1f' % ((w.min()/q[i]-1)*100 if len(w) else np.nan), '到最新 %+.1f' % ((q[-1]/q[i]-1)*100) if i + 63 >= n else '')
print('现行 12 次'); ev(['2009-04-13','2010-05-28','2010-06-14','2011-11-22','2015-10-09','2019-01-14','2020-05-20','2022-06-24','2022-10-05','2022-10-24','2025-05-13','2026-04-10'])
print('C1 多出来的'); ev(['2010-05-12','2014-10-22','2016-02-19','2020-10-12','2022-02-02','2026-11-11','2026-12-02'])
