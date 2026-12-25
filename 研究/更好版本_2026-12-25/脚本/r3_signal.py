"""只当预警用：1,272 个配方的抓顶数、误报段数、亮灯后 30 日 QQQ，分两段看能不能延续。"""
from core2 import Data
import pickle, numpy as np, pandas as pd, sig
from paths import ROB
from scipy.stats import spearmanr
D = Data(); P = pickle.load(open(ROB + '/work/r2_members.pkl', 'rb')); g = np.array(P['g'])
fl = np.unpackbits(P['fl'], axis=1)[:, :P['n']].astype(bool); idx = pd.DatetimeIndex(D.dates)
c = D.PQ; close = pd.Series(c, idx); a = D.start; fl[:, :a] = False
tp = [idx.get_loc(t) for t in sig.tops(close) if t >= pd.Timestamp('2007-01-03')]
cut = idx.searchsorted(pd.Timestamp('2017-10-18')); n = D.n
f30 = np.full(n, np.nan); f30[:n-31] = c[31:] / c[1:n-30] - 1
def m(f, lo, hi):
    f = f.copy(); f[:lo] = False; f[hi:] = False
    hit = sum(f[max(0, t-30):t+6].any() for t in tp if lo <= t < hi); s = sig.segments(f); bad = 0; r = []
    for x in s:
        z = c[x[0]:min(n, x[-1]+64)]; bad += (z / np.maximum.accumulate(z) - 1).min() > -.08; r.append(f30[x[0]])
    return hit, len(s), bad, np.nanmean(r) * 100 if len(r) else np.nan, f.sum()
A = np.array([[m(f, lo, hi) for lo, hi in ((a, n), (a, cut), (cut, n))] for f in fl])      # 配方 × 时段 × 量
cur = A[-1]; print('现行 全期/前/后：抓顶、段数、误报、30日、天数', np.round(cur, 1).tolist(), '顶', [sum(a <= t < cut for t in tp), sum(t >= cut for t in tp)])
A = A[:-1]; G = g[:-1]
for nm, k in [('原五项随机权重', G == 'G2'), ('18 项随机子集', (G == 'G3') | (G == 'X')), ('三柱', G == 'G1')]:
    z = A[k]; fr = z[:, :, 2] / np.maximum(z[:, :, 1], 1)
    print(nm, k.sum(), '中位 抓顶 %.0f 段 %.0f 误报 %.0f 30日 %+.1f' % tuple(np.nanmedian(z[:, 0, i]) for i in (0, 1, 2, 3)),
          '| 抓得不少且误报不多、至少一样更好的 %.1f%%' % (((z[:, 0, 0] >= cur[0, 0]) & (z[:, 0, 2] <= cur[0, 2]) & ((z[:, 0, 0] > cur[0, 0]) | (z[:, 0, 2] < cur[0, 2]))).mean() * 100),
          '| 前后两段名次相关：抓顶 %.2f 误报率 %.2f 30日 %.2f' % (spearmanr(z[:, 1, 0], z[:, 2, 0])[0], spearmanr(fr[:, 1], fr[:, 2])[0], spearmanr(z[:, 1, 3], z[:, 2, 3], nan_policy='omit')[0]))
    # 前段明显更好的，到后段如何
    s1 = z[:, 1, 0] - z[:, 1, 2]; s2 = z[:, 2, 0] - z[:, 2, 2]; w = s1 > cur[1, 0] - cur[1, 2]; v = s2 > cur[2, 0] - cur[2, 2]
    print('    （抓顶 − 误报）前段胜过现行的 %d 个，后段平均 %.2f；现行后段 %.0f，全体后段平均 %.2f | 反过来 %d 个，前段平均 %.2f；现行前段 %.0f，全体 %.2f' % (
        w.sum(), s2[w].mean() if w.any() else np.nan, cur[2, 0] - cur[2, 2], s2.mean(), v.sum(), s1[v].mean() if v.any() else np.nan, cur[1, 0] - cur[1, 2], s1.mean()))
