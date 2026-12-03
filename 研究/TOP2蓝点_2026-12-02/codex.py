# -*- coding: utf-8 -*-
"""检验 Codex 提出的「集中抛售时 TOP2 退出蓝点」规则（2026-12-03，用户转述的版本，原样实现、不调参数）。

每天收盘三个条件同时满足：
  1. 大盘处于跌势：SPY 收盘 < 当日 20 日均线，且 < 20 个交易日前的收盘。
  2. 行业成交集中：当天成交额前两名行业合计占比 ≥ 自身过去 252 日的第 60 分位（即线上 TOP2 分位 ≥ 60）。
  3. 头部成交偏向下跌：这两个行业的合计成交额里，落在当日下跌个股上的 ≥ 2/3（成交额加权，平盘个股按一半计入下跌侧）。
满足时 TOP2 退出蓝点，用其余三项（站上MA20、多空比、ERP 封顶 50）的均值判定；门槛固定 21.8；VIX ≥ 30 的闸门不变。

对照两种写法：
  · Codex 原样：触发时 三项均值 < 21.8；
  · 触发时 TOP2 记中性 50：(50 + 三项和) ÷ 4 < 21.8，即三项均值 < 12.4。两者只差"拿掉一项后门槛要不要跟着换算"。
行业数据：2022-05 之前 hist/，之后本地 raw/；都按在册区间取样本。
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from common import *
from variants import stats, events

p = panel()
B = load_base()
idx = p.index
cut = pd.Timestamp("2022-05-01")
SECT = __import__("json").load(open(os.path.join(REPO, "sectors.json"), encoding="utf-8"))


def seg_cond(seg):
    """每段内单独算：条件 1（SPY 跌势）、条件 3（头部两个行业的下跌侧成交额占比）。"""
    S = B[seg]
    spy = S["etf"]["SPY"][2].dropna()
    c1 = (spy < spy.rolling(20).mean()) & (spy < spy.shift(20))
    dv, ret, sh = S["dv"], S["ret"], S["st"]["share"]
    secs = {s: [t for t in dv.columns if SECT.get(t) == s] for s in sh.columns}
    w_down = (ret < 0).astype(float) + 0.5 * (ret == 0).astype(float)      # 平盘按一半计入下跌侧
    valid = ret.notna() & dv.notna()
    down_dv = (dv.where(valid) * w_down).fillna(0)
    tot_dv = dv.where(valid).fillna(0)
    sec_down = pd.DataFrame({s: down_dv[c].sum(axis=1) for s, c in secs.items()})
    sec_tot = pd.DataFrame({s: tot_dv[c].sum(axis=1) for s, c in secs.items()})
    share3 = pd.Series(np.nan, index=sh.index)
    for t in sh.index:
        r = sh.loc[t].dropna()
        if len(r) < 2:
            continue
        a = r.nlargest(2).index
        den = sec_tot.loc[t, a].sum()
        share3.loc[t] = sec_down.loc[t, a].sum() / den if den > 0 else np.nan
    return c1, share3


c1A, d3A = seg_cond("A")
c1B, d3B = seg_cond("B")
c1 = pd.concat([c1A.loc[:cut - pd.Timedelta(days=1)], c1B.loc[cut:]]).reindex(idx)
down_share = pd.concat([d3A.loc[:cut - pd.Timedelta(days=1)], d3B.loc[cut:]]).reindex(idx)
c2 = p["top2"] >= 60
c3 = down_share >= 2 / 3
trig = (c1.fillna(False) & c2.fillna(False) & c3.fillna(False))

four = (p.top2 + p.ma20 + p.lev + p.erp_c) / 4
three = (p.ma20 + p.lev + p.erp_c) / 3
gate = p.gate.fillna(False)
T = {"现行": four,
     "Codex原样（触发时三项<21.8）": four.where(~trig, three),
     "触发时TOP2记中性50": four.where(~trig, (50 + p.ma20 + p.lev + p.erp_c) / 4)}
cur = ((four < BLUE_TH) & gate).fillna(False)

if __name__ == "__main__":
    g = p[gate]
    print(f"VIX≥30 的 {len(g)} 天里：条件1 成立 {int(c1.reindex(g.index).sum())} 天，条件2 {int(c2.reindex(g.index).sum())} 天，"
          f"条件3 {int(c3.reindex(g.index).sum())} 天，三条同时 {int(trig.reindex(g.index).sum())} 天")
    t = pd.Timestamp("2026-11-20")
    print(f"11-20：条件1 {bool(c1.loc[t])}，TOP2 分位 {p.top2.loc[t]:.1f}，头部下跌侧占比 {down_share.loc[t]:.2f} → 触发 {bool(trig.loc[t])}；"
          f"三项均值 {three.loc[t]:.1f}，原样判定温度 {T['Codex原样（触发时三项<21.8）'].loc[t]:.1f}")
    rows, flags = [], {}
    for k, tt in T.items():
        fl = ((tt < BLUE_TH) & gate).fillna(False)
        flags[k] = fl
        for wn, w in (("训练窗", TRAIN), ("样本外", OOS)):
            rows.append(dict(方案=k, 窗口=wn, **stats(fl, w, ~p.rp)))
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    for wn, d in R.groupby("窗口", sort=False):
        print(f"\n== {wn} · 实心 ==")
        print(d.drop(columns=["窗口"]).round(1).to_string(index=False))
    q = p["qqq"]
    mae = pd.Series([q.iloc[i + 1:i + 31].min() / q.iloc[i] - 1 if i + 30 < len(q) else np.nan for i in range(len(q))], index=idx)
    for k in list(T)[1:]:
        add = flags[k] & ~cur
        d = p.loc[add[add].index]
        ev = events(add)
        print(f"\n--- {k} 相对现行新增 {len(d)} 天 / {len(ev)} 段：之后 30 日 {d.f30.mean()*100:+.1f}%、63 日 {d.f63.mean()*100:+.1f}%"
              f"（63 日为负 {(d.f63<0).mean()*100:.0f}%），30 日内平均最深 {mae.loc[d.index].mean()*100:.1f}%")
        for a, b in ev:
            dd = p.loc[a:b][add.loc[a:b]]
            print(f"   {a.date()}~{b.date()} {len(dd)} 天  后30 {dd.f30.mean()*100:+.1f}%  后63 {dd.f63.mean()*100:+.1f}%  "
                  f"30日内最深 {mae.loc[dd.index].mean()*100:.1f}%  {'空心' if p.rp.loc[a] else ''}")
    out = pd.DataFrame({"条件1_SPY跌势": c1, "TOP2分位": p.top2, "头部下跌侧占比": down_share, "触发": trig,
                        "四项": four, "三项": three, "VIX": p.vix}).loc[gate]
    out.round(3).to_csv("Codex规则_VIX30日逐日.csv", encoding="utf-8")
