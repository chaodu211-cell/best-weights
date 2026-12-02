# -*- coding: utf-8 -*-
"""深入几处：① TOP2 在 VIX≥30 里的预示方向是否稳定（分时期、分前瞻）；② TOP2 实际起决定作用的日子
（另外三项已够冷、TOP2 高于 50 把它挡住）逐段看之后表现与中途回撤；③ 几个有机制的替代量在 VIX≥30 里的表现
（只在有个股数据的两段：2007-07~2016、2022~2026）。"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from common import *

p = panel()
B = load_base()
p["three"] = (p.ma20 + p.lev + p.erp_c) / 3
# 之后 30 日内最深回撤（相对当日收盘）
q = p["qqq"]
p["mae30"] = pd.Series([q.iloc[i + 1:i + 31].min() / q.iloc[i] - 1 if i + 30 < len(q) else np.nan for i in range(len(q))], index=q.index)
g = p[p.gate & p.f30.notna()].copy()
g["ep"] = episodes(p.gate, gap=21).reindex(g.index)


def sp(d, a, b):
    return d[a].corr(d[b], method="spearman")


print("① TOP2 与之后收益的秩相关（VIX≥30 的日子；正号＝TOP2 越高之后越好，与蓝点的用法相反）")
for nm, (a, b) in {"2007-07~2012": ("2007-07-01", "2012-12-31"), "2013~2019": ("2013-01-01", "2019-12-31"),
                   "2020~2026-11": ("2020-01-01", "2026-12-31"), "训练窗": TRAIN, "样本外": OOS}.items():
    d = g.loc[a:b]
    print(f"  {nm:13s} {len(d):3d} 天 {d.ep.nunique():2d} 段   后30 {sp(d,'top2','f30'):+.2f}   后63 {sp(d,'top2','f63'):+.2f}"
          f"   | ERP 后30 {sp(d,'erp','f30'):+.2f} 后63 {sp(d,'erp','f63'):+.2f}")

print("\n② TOP2 起决定作用的日子：VIX≥30、另三项均值 < 12.4（TOP2 记中性 50 就会亮）、但 TOP2 > 50 没亮")
veto = g[(g.three < 12.4) & (g.bt >= BLUE_TH)]
blue = g[(g.bt < BLUE_TH)]
rows = []
for k, d in veto.groupby("ep"):
    ep_blue = blue[blue.ep == k]
    nxt = ep_blue[ep_blue.index > d.index[0]]
    rows.append(dict(首日=d.index[0].date(), 末日=d.index[-1].date(), 天=len(d), TOP2=d.top2.median(),
                     另三项=d.three.median(), 后30=d.f30.mean() * 100, 后63=d.f63.mean() * 100,
                     中途最深=d.mae30.mean() * 100,
                     同段之后首个蓝点=(nxt.index[0].date() if len(nxt) else "—"),
                     挡住到蓝点的涨跌=((q.loc[nxt.index[0]] / q.loc[d.index[0]] - 1) * 100 if len(nxt) else np.nan)))
V = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(V.round(1).to_string(index=False))
print(f"  合计 {len(veto)} 天：后30 {veto.f30.mean()*100:+.1f}%、后63 {veto.f63.mean()*100:+.1f}%（为负 {(veto.f63<0).mean()*100:.0f}%）、"
      f"30 日内平均最深 {veto.mae30.mean()*100:.1f}%")
for nm, w in (("训练窗", TRAIN), ("样本外", OOS)):
    b = window(blue[~blue.rp], w)
    print(f"  对照：{nm}实心蓝点 {len(b)} 天 后30 {b.f30.mean()*100:+.1f}% 后63 {b.f63.mean()*100:+.1f}% 30 日内平均最深 {b.mae30.mean()*100:.1f}%")
allg = g
print(f"  对照：全部 VIX≥30 {len(allg)} 天 后30 {allg.f30.mean()*100:+.1f}% 后63 {allg.f63.mean()*100:+.1f}%（为负 {(allg.f63<0).mean()*100:.0f}%） 最深 {allg.mae30.mean()*100:.1f}%")

print("\n③ 替代量（只在有个股数据的两段；VIX≥30 的日子里与之后收益的秩相关，正号＝读数越高之后越好）")
cands = {}
for seg in ("A", "B"):
    st = B[seg]["st"]
    sr, mr = st["sret"], st["mret"]
    # a. 行业收益离散度：11 个行业 20 日收益的截面标准差（高＝跌得集中在少数行业，低＝普跌）
    s20 = (1 + sr.fillna(0)).rolling(20).apply(np.prod, raw=True) - 1
    disp = s20.std(axis=1)
    # b. 头部行业相对表现：当日成交额前两大行业 20 日收益（按占比加权）减全市场
    m20 = (1 + mr.fillna(0)).rolling(20).apply(np.prod, raw=True) - 1
    sh = st["share"]
    top_rel = pd.Series(np.nan, index=sh.index)
    for t in sh.index:
        r = sh.loc[t].dropna()
        if len(r) < 2 or t not in s20.index:
            continue
        a = r.nlargest(2)
        top_rel.loc[t] = (s20.loc[t, a.index] * a / a.sum()).sum() - m20.loc[t]
    # c. 下跌成交额占比（5 日均）：成交额落在当日下跌个股上的比例，抛售是否全面
    down5 = st["down_dv"].rolling(5).mean()
    # d. TOP2 的 20 日变化（原始占比）：集中度是在升还是在降
    d20 = st["top2"] - st["top2"].shift(20)
    for k, v in (("行业离散度", disp), ("头部行业相对20日", top_rel), ("下跌成交额占比5日", down5), ("TOP2的20日变化", d20)):
        cands.setdefault(k, []).append(v)
C = pd.DataFrame({k: pd.concat(v).sort_index() for k, v in cands.items()})
gg = g.join(C, how="inner")
for k in C.columns:
    a = gg.loc[OOS[0]:OOS[1]]; b = gg.loc["2022-01-01":]
    print(f"  {k:12s} 2007-16 {len(a.dropna(subset=[k])):3d} 天 后30 {sp(a,k,'f30'):+.2f} 后63 {sp(a,k,'f63'):+.2f}   "
          f"2022-26 {len(b.dropna(subset=[k])):3d} 天 后30 {sp(b,k,'f30'):+.2f} 后63 {sp(b,k,'f63'):+.2f}")
print(f"  {'TOP2(对照)':12s} 2007-16 后30 {sp(gg.loc[OOS[0]:OOS[1]],'top2','f30'):+.2f} 后63 {sp(gg.loc[OOS[0]:OOS[1]],'top2','f63'):+.2f}   "
      f"2022-26 后30 {sp(gg.loc['2022-01-01':],'top2','f30'):+.2f} 后63 {sp(gg.loc['2022-01-01':],'top2','f63'):+.2f}")
print("\n与 TOP2 分位的相关（VIX≥30 的日子）：", {k: round(sp(gg, k, "top2"), 2) for k in C.columns})
last = C.loc["2026-11-10":].round(3)
print(last.to_string())
V.to_csv("TOP2起决定作用的日子.csv", index=False, encoding="utf-8")
