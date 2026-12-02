# -*- coding: utf-8 -*-
"""两个替代思路，事先定好口径、只跑这一次：
  TOP2变化(反向)：TOP2 原始占比的 20 日变化（20 = engine.DIR_WIN），取 252 日分位后反向（100 − 分位）。
      机制：下跌里集中度在升 = 抛售集中在头部行业、抱团在被清算 → 冷；集中度在降 = 抛售在扩散或资金回流头部 → 不算冷。
      用的是线上 TOP2 原始值（data_alt.json），2006 年起全历史可算，不受 2017-21 个股数据缺口影响。
  VIX已过峰：三项（去掉 TOP2）当冷度，另加一道择时闸门——当天 VIX 低于此前 10 个交易日的最高收盘（恐慌峰值已过）。
      机制：TOP2 历史上碰巧起的是"别太早"的作用，这里把"别太早"单独、明说地做出来。
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from common import *
import engine as E
from variants import p, T, gate, cur, calib, stats, events

d20 = p["top2_raw"] - p["top2_raw"].shift(20)
chg = 100 - E.rolling_pct(d20)
p["top2chg"] = chg
three = (p.ma20 + p.lev + p.erp_c) / 3
vpk = p["vix"] < p["vix"].shift(1).rolling(10, min_periods=10).max()

g = p[gate & p.f30.notna()]
for nm, (a, b) in {"2007-07~2012": ("2007-07-01", "2012-12-31"), "2013~2019": ("2013-01-01", "2019-12-31"),
                   "2020~2026-11": ("2020-01-01", "2026-12-31")}.items():
    d = g.loc[a:b]
    print(f"{nm:13s} {len(d):3d} 天  TOP2变化(反向) 与后30 {d.top2chg.corr(d.f30, method='spearman'):+.2f} 后63 {d.top2chg.corr(d.f63, method='spearman'):+.2f}"
          f"（负号＝读数越冷之后越好，蓝点要的方向）")

V = {
    "现行": (T["现行"], None),
    "TOP2变化(反向)": ((p.top2chg + p.ma20 + p.lev + p.erp_c) / 4, None),
    "三项+VIX已过峰": (three, vpk),
    "现行+VIX已过峰": (T["现行"], vpk),
}
n_cur = int(window(cur, TRAIN).sum())
rows, flags = [], {}
for k, (t, extra) in V.items():
    for mode in ("21.8", "同频"):
        if k == "现行" and mode == "同频":
            continue
        base_gate = gate & (extra.fillna(False) if extra is not None else True)
        if mode == "21.8":
            th = BLUE_TH
        else:
            v = np.sort(window(t[base_gate], TRAIN).dropna().values)
            th = (v[n_cur - 1] + v[n_cur]) / 2 if n_cur < len(v) else v[-1] + .05
        fl = ((t < th) & base_gate).fillna(False)
        flags[(k, mode)] = fl
        for wn, w in (("训练窗", TRAIN), ("样本外", OOS)):
            r = stats(fl, w, ~p.rp)
            rows.append(dict(方案=k, 门槛=f"{th:.1f}", 窗口=wn, **r))
R = pd.DataFrame(rows)
pd.set_option("display.width", 250)
for wn, d in R.groupby("窗口", sort=False):
    print(f"\n== {wn} · 实心 ==")
    print(d.drop(columns=["窗口"]).round(1).to_string(index=False))
t1120 = pd.Timestamp("2026-11-20")
print("\n2026-11-20：TOP2变化(反向) 读数 %.1f，四项温度 %.1f；三项 %.1f；VIX 已过峰 %s" % (
    p.top2chg.loc[t1120], V["TOP2变化(反向)"][0].loc[t1120], three.loc[t1120], bool(vpk.loc[t1120])))
for key in [("TOP2变化(反向)", "21.8"), ("TOP2变化(反向)", "同频"), ("三项+VIX已过峰", "同频")]:
    fl = flags[key]
    add, rem = fl & ~cur, cur & ~fl
    print(f"--- {key[0]}（{key[1]}）相对现行 ---")
    for nm, s in (("新增", add), ("消失", rem)):
        d = p.loc[s[s].index]
        if len(d):
            eps = events(s)
            print(f"  {nm} {len(d)} 天 / {len(eps)} 段 后30 {d.f30.mean()*100:+.1f}% 后63 {d.f63.mean()*100:+.1f}%（为负 {(d.f63<0).mean()*100:.0f}%）：" +
                  "; ".join(f"{a.date()}~{b.date()}" if a != b else f"{a.date()}" for a, b in eps))
pd.to_pickle(dict(R=R, flags=flags), "candidates.pkl")
