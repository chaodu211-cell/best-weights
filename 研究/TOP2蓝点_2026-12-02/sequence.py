# -*- coding: utf-8 -*-
"""用户的假设（2026-12-03）：下跌里先是一两个行业集中抛售（TOP2 高），然后抛售扩散、集中度下降，最后亮蓝点。
若如此，集中抛售让蓝点升温就是合理的（还没扩散，不该买）；11-20 没亮是因为外部事件打断了扩散。

两种看法，口径事先定好：
  ① 历次蓝点事件：首个蓝点往前 126 个交易日里纳指收盘最高那天算下跌起点，看起点 → 首个蓝点的 TOP2 路径。
     注意这里有循环：蓝点规则本身要求四项均值低，TOP2 占 25%，亮的那天 TOP2 偏低有一部分是规则造成的。
  ② 历次下跌的实际低点（不看蓝点，避开循环）：纳指收盘是前后各 63 个交易日里最低、且比前 126 日最高低 10% 以上；
     起点同样取前 126 日最高那天。看低点那天的集中度，在这一段下跌里排第几（0＝最分散，1＝最集中）。
     若"扩散之后才见底"成立，低点的排名应系统性偏低（随机应在 0.5 附近）。
TOP2 一律用 5 日均（日频噪声大），分位与原始占比都看。
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from common import *

p = panel()
B = load_base()
q = p["qqq"]
t2p = p["top2"].rolling(5, min_periods=3).mean()          # TOP2 分位 5 日均
t2r = p["top2_raw"].rolling(5, min_periods=3).mean()      # TOP2 原始占比 5 日均
ma20r = B["fac"]["ma20_raw"].reindex(p.index)
if ma20r.isna().iloc[-20:].any():
    import pickle
    eb = pickle.load(open("engine_B.pkl", "rb"))
    ma20r = ma20r.fillna(eb["ma20_raw"].reindex(p.index))
blue = (p.cold | p.cold_soft).fillna(False)


def sector_info(a, b):
    """[a, b] 区间：成交额第一大行业（区间内占比均值最高）、它的占比、它相对大盘的区间收益。没有个股数据返回 None。"""
    for seg in ("A", "B"):
        st = B[seg]["st"]
        sh = st["share"]
        if a < sh.index[0] or b > sh.index[-1]:
            continue
        m = sh.loc[a:b].mean()
        top = m.idxmax()
        sr = (1 + st["sret"][top].loc[a:b].fillna(0)).prod() - 1
        mr = (1 + st["mret"].loc[a:b].fillna(0)).prod() - 1
        return top, m.max(), (sr - mr) * 100
    return None


def leg(t0, t1):
    s = t2p.loc[t0:t1].dropna()
    r = t2r.loc[t0:t1].dropna()
    n = len(s)
    half = n // 2
    tc = s.idxmax()
    return dict(
        起点=t0.date(), 终点=t1.date(), 天=n, 跌幅=(q.loc[t1] / q.loc[t0] - 1) * 100,
        起点TOP2=s.iloc[0], 前半均=s.iloc[:half].mean(), 后半均=s.iloc[half:].mean(),
        最高=s.max(), 最高在=f"{(s.index.get_loc(tc)) / max(n - 1, 1):.0%}", 终点TOP2=s.iloc[-1],
        终点排名=(s < s.iloc[-1]).mean() + 0.5 * (s == s.iloc[-1]).mean() - 0.5 / n,
        原始最高=r.max(), 原始终点=r.iloc[-1],
        宽度最高点时=ma20r.loc[tc], 宽度终点=ma20r.loc[t1])


# ---------- ① 历次蓝点 ----------
ev = []
pos = np.where(blue.values)[0]
for i in pos:
    if not ev or i - ev[-1][1] > 30:
        ev.append([i, i])
    else:
        ev[-1][1] = i
rows = []
for a, _ in ev:
    tb = p.index[a]
    w = q.iloc[max(0, a - 126):a + 1]
    t0 = w.idxmax()
    r = leg(t0, tb)
    si = sector_info(t0, tb)
    r["第一大行业"] = "—" if si is None else f"{si[0]} {si[1]:.0f}%"
    r["它相对大盘"] = np.nan if si is None else si[2]
    r["空心"] = bool(p.rp.loc[tb])
    rows.append(r)
E1 = pd.DataFrame(rows)
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 30)
print("① 历次蓝点（首个蓝点那天为终点）")
print(E1.round(2).to_string(index=False))

# ---------- ② 实际低点 ----------
c = q.dropna()
lo = c.rolling(127, center=True, min_periods=64).min()
cand = c[(c == lo)]
rows = []
last = None
for t in cand.index:
    i = c.index.get_loc(t)
    w = c.iloc[max(0, i - 126):i + 1]
    t0 = w.idxmax()
    if c.loc[t] / c.loc[t0] - 1 > -0.10:
        continue
    if last is not None and (t - last).days < 60:
        continue
    last = t
    r = leg(t0, t)
    si = sector_info(t0, t)
    r["第一大行业"] = "—" if si is None else f"{si[0]} {si[1]:.0f}%"
    r["它相对大盘"] = np.nan if si is None else si[2]
    near = blue.loc[t - pd.Timedelta(days=21):t + pd.Timedelta(days=21)]
    r["低点前后3周有蓝点"] = bool(near.any())
    r["VIX最高"] = p["vix"].loc[t0:t].max()
    rows.append(r)
E2 = pd.DataFrame(rows)
print("\n② 历次下跌的实际低点（纳指前后各 63 日最低、较前 126 日高点跌 10% 以上）")
print(E2.round(2).to_string(index=False))
k = E2["终点排名"]
print(f"\n低点那天 TOP2 在本段下跌里的排名：均值 {k.mean():.2f}、中位 {k.median():.2f}（随机≈0.5），"
      f"低于 0.5 的 {int((k < .5).sum())}/{len(k)} 段；后半段均值低于前半段的 {int((E2.后半均 < E2.前半均).sum())}/{len(E2)} 段")
from math import comb
n, m = len(k), int((k < .5).sum())
pv = sum(comb(n, j) for j in range(m, n + 1)) / 2 ** n
print(f"符号检验（低于 0.5 的段数 ≥ {m}，单侧）p = {pv:.3f}")
for nm, d in (("VIX 最高 ≥ 30 的段", E2[E2.VIX最高 >= 30]), ("VIX 最高 < 30 的段", E2[E2.VIX最高 < 30])):
    print(f"  {nm}：{len(d)} 段，低点排名均值 {d.终点排名.mean():.2f}，低于 0.5 的 {int((d.终点排名 < .5).sum())} 段")
E1.to_csv("历次蓝点的集中度路径.csv", index=False, encoding="utf-8")
E2.to_csv("历次下跌低点的集中度路径.csv", index=False, encoding="utf-8")
