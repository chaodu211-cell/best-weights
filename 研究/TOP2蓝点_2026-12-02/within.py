# -*- coding: utf-8 -*-
"""段内检验（2026-12-03）：每一轮 VIX≥30 的恐慌（相隔 21 个交易日以内算一段，至少 8 天）内部，
TOP2 分位与之后 30 / 63 日收益的秩相关。用户的假设（先集中、后扩散、再见底）预言段内为负：
同一轮里 TOP2 高的日子在前、之后更差；扩散后 TOP2 低、之后更好。逐段算、每段等权，避免长段主导。"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from common import *

p = panel()
g = p[p.gate & p.f63.notna()].copy()
g["ep"] = episodes(p.gate, gap=21).reindex(g.index)
rows = []
for k, d in g.groupby("ep"):
    if len(d) < 8:
        continue
    rows.append(dict(段=f"{d.index[0].date()}~{d.index[-1].date()}", 天=len(d),
                     TOP2中位=d.top2.median(), TOP2范围=f"{d.top2.min():.0f}~{d.top2.max():.0f}",
                     段内_后30=d.top2.corr(d.f30, method="spearman"), 段内_后63=d.top2.corr(d.f63, method="spearman"),
                     TOP2与日序=d.top2.corr(pd.Series(np.arange(len(d)), index=d.index), method="spearman")))
W = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(W.round(2).to_string(index=False))
for c in ("段内_后30", "段内_后63"):
    v = W[c]
    print(f"{c}: 段均 {v.mean():+.2f}，为负 {int((v < 0).sum())}/{len(v)} 段")
print(f"TOP2 与段内日序（负＝越往后越分散）: 段均 {W.TOP2与日序.mean():+.2f}，为负 {int((W.TOP2与日序 < 0).sum())}/{len(W)} 段")
W.to_csv("恐慌段内TOP2与之后收益.csv", index=False, encoding="utf-8")


# 控制段内日序后的偏相关（秩变换后对日序回归取残差再求相关）：排除"越往后买越好、TOP2 又碰巧随时间下降"的混淆
def partial(d, y):
    r = d[["top2", y]].rank()
    tt = pd.Series(np.arange(len(d)), index=d.index).rank()
    res = lambda v: v - np.polyval(np.polyfit(tt, v, 1), tt)
    return np.corrcoef(res(r["top2"]), res(r[y]))[0, 1]


rows = []
for k, d in g.groupby("ep"):
    if len(d) < 8:
        continue
    rows.append(dict(段=f"{d.index[0].date()}~", 偏_后30=partial(d, "f30"), 偏_后63=partial(d, "f63")))
P = pd.DataFrame(rows)
print("\n控制段内日序后的偏相关")
print(P.round(2).to_string(index=False))
for c in ("偏_后30", "偏_后63"):
    print(f"{c}: 段均 {P[c].mean():+.2f}，为负 {int((P[c] < 0).sum())}/{len(P)} 段")
