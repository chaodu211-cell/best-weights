"""信号本身：抓顶、误报、段首后收益。口径见方案。"""
import numpy as np, pandas as pd, sys, os
from paths import ROB
B = ROB + '/work/bw'
if B not in sys.path: sys.path.insert(0, B)
_cwd = os.getcwd(); os.chdir(B)
import alt_engine as A
os.chdir(_cwd)

def tops(close):
    return [t for t, _ in A.drawdown_tops(close)]

def segments(flag, gap=30):
    f = np.flatnonzero(flag); out = []
    for i in f:
        if out and i - out[-1][-1] <= gap: out[-1].append(i)
        else: out.append([i])
    return out

def report(flag, close, tp, start=None):
    """flag 与 close 同索引。→ 段数、天数、抓到的顶、误报段、段首后 30 日中位/均值、63 日最深中位"""
    c = close.values; idx = close.index; n = len(c)
    seg = segments(np.asarray(flag))
    caught = []
    for t in tp:
        i = idx.get_loc(t)
        if np.asarray(flag)[max(0, i-30):i+6].any(): caught.append(str(t.date())[:7])
    f30, d63, false = [], [], 0
    for s in seg:
        a = s[0]
        if a + 30 < n: f30.append(c[a+30]/c[a]-1)
        w = c[a+1:a+64]
        if len(w):
            m = w.min()/c[a]-1; d63.append(m)
            # 误报：从段首到段末后 63 日，自最高收盘回落不到 8%
            z = c[a:min(n, s[-1]+64)]; pk = np.maximum.accumulate(z)
            if (z/pk-1).min() > -0.08: false += 1
    return dict(段=len(seg), 天=int(np.asarray(flag).sum()), 抓到=len(caught), 顶=len(tp), 名单=caught, 误报=false,
                f30=np.mean(f30)*100 if f30 else np.nan, f30m=np.median(f30)*100 if f30 else np.nan, d63=np.median(d63)*100 if d63 else np.nan)
