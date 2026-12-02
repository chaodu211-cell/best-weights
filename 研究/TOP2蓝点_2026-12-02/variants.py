# -*- coding: utf-8 -*-
"""蓝点 TOP2 的几种处理方式，事先定好、不做扫描：
  现行      四项等权，TOP2 原样（当日口径 252 日分位）
  去掉TOP2  站上MA20 / 多空比 / ERP(封顶50) 三项等权
  TOP2封顶  TOP2 高于 50 记 50（与 ERP 同一思路：只计冷的一侧，不能一票否决）
  TOP2定向  TOP2 按市场方向修正，与换手率同一套（engine.DIRECTIONAL + DIR_HALF）：
            50 + max(分位−50, 0) × d，d 为 20 日收益的 tanh 方向系数；下跌市里高于常态的集中度读成"冷"，低于常态不表态
门槛两种：维持 21.8；或在训练窗里对齐到现行的触发天数（实心+空心）。
评价沿用仓库口径：之后 30 / 63 个交易日 QQQ，63 日为负的比例，事件 = 相隔 30 个交易日以内算同一次。
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from common import *

p = panel()


def temps(p):
    t = {}
    t["现行"] = (p.top2 + p.ma20 + p.lev + p.erp_c) / 4
    t["去掉TOP2"] = (p.ma20 + p.lev + p.erp_c) / 3
    t["TOP2封顶"] = (p.top2.clip(upper=50) + p.ma20 + p.lev + p.erp_c) / 4
    t["TOP2定向"] = ((50 + (p.top2 - 50).clip(lower=0) * p.dir) + p.ma20 + p.lev + p.erp_c) / 4
    return pd.DataFrame(t)


T = temps(p)
gate = p.gate.fillna(False)
cur = (T["现行"] < BLUE_TH) & gate
chk = (p.cold | p.cold_soft)
print("现行重算 vs 线上旗标：不一致天数", int((cur != chk).loc[:"2026-11-16"].sum()))


def calib(t, n_target):
    """训练窗里触发天数对齐到 n_target 的门槛：取最接近的可达值，并列取中点。"""
    v = np.sort(window(t[gate], TRAIN).dropna().values)
    if n_target >= len(v):
        return v[-1] + 0.05
    lo, hi = v[n_target - 1], v[n_target]
    return (lo + hi) / 2


def stats(flag, w, rp=None):
    f = window(flag, w)
    if rp is not None:
        f = f & rp.reindex(f.index)
    d = p.loc[f[f].index]
    ev = events(f)
    first = [a for a, b in ev]
    e30 = p.loc[first, "f30"].mean() * 100 if first else np.nan
    return dict(天=len(d), 事件=len(ev), 后30=d.f30.mean() * 100, 后63=d.f63.mean() * 100,
                为负63=(d.f63 < 0).mean() * 100 if d.f63.notna().any() else np.nan, 事件首日30=e30)


def events(flag, gap=30):
    pos = np.where(flag.fillna(False).values)[0]
    out = []
    for i in pos:
        if out and i - out[-1][1] <= gap:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [(flag.index[a], flag.index[b]) for a, b in out]


if __name__ == "__main__":
    n_cur = int(window(cur, TRAIN).sum())
    print(f"现行训练窗触发 {n_cur} 天（实心+空心）\n")
    rows = []
    flags = {}
    for k in T.columns:
        for mode in ("21.8", "同频"):
            th = BLUE_TH if mode == "21.8" else calib(T[k], n_cur)
            if k == "现行" and mode == "同频":
                continue
            fl = ((T[k] < th) & gate).fillna(False)
            flags[(k, mode)] = fl
            for wn, w in (("训练窗", TRAIN), ("样本外", OOS)):
                for sn, rp in (("实心", ~p.rp), ("实心+空心", None)):
                    r = stats(fl, w, rp)
                    rows.append(dict(方案=k, 门槛=f"{th:.1f}", 窗口=wn, 口径=sn, **r))
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    for (wn, sn), d in R.groupby(["窗口", "口径"], sort=False):
        print(f"== {wn} · {sn} ==")
        print(d.drop(columns=["窗口", "口径"]).round(1).to_string(index=False))
        print()
    # 与现行相比新增 / 消失的日子
    for key, fl in flags.items():
        add = fl & ~cur
        rem = cur & ~fl
        if not add.any() and not rem.any():
            continue
        print(f"--- {key[0]}（门槛 {key[1]}）相对现行 ---")
        for nm, s in (("新增", add), ("消失", rem)):
            d = p.loc[s[s].index]
            if len(d) == 0:
                continue
            eps = events(s)
            seg = "; ".join(f"{a.date()}~{b.date()}" if a != b else f"{a.date()}" for a, b in eps)
            print(f"  {nm} {len(d)} 天 / {len(eps)} 段，之后 30 日 {d.f30.mean()*100:+.1f}%、63 日 {d.f63.mean()*100:+.1f}%（为负 {(d.f63<0).mean()*100:.0f}%）")
            print(f"     {seg}")
    pd.to_pickle(dict(T=T, flags=flags, cur=cur), "variants.pkl")
