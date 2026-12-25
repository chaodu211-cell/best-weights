from core2 import Data, Engine
import numpy as np, pandas as pd, sig
D = Data(); E = Engine(D); idx = pd.DatetimeIndex(D.dates); close = pd.Series(D.PQ, idx)
tp = [t for t in sig.tops(close) if t >= pd.Timestamp('2007-01-03')]
f = D.S['red'] | D.S['red_ad']; gt = D.S['gtop']; y = D.S['yellow']; w = E.exeter(full=True)['win']; ex = E.exeter(full=True)['exp']
hit = lambda v, t: v[max(0, t-30):t+6].any()
a = b = 0
for t in tp:
    i = idx.get_loc(t); r, g = hit(f, i), hit(gt, i); lo = D.PQ[i:min(D.n, i+90)].min() / D.PQ[i] - 1; a += r; b += r or g
    print(t.date(), '红点' if r else '  — ', 'GFSI顶' if g else '  —   ', f'之后 90 日最深 {lo:.0%}', 'Exeter 顶后 5/10/20 日目标仓位', [round(float(ex[min(D.n-1, i+k)]), 1) for k in (0, 5, 10, 20)])
print('红点抓到', a, '两者合计', b, '/', len(tp), ' GFSI 顶次数', int(gt[D.start:].sum()))
