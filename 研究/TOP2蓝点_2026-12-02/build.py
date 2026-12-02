# -*- coding: utf-8 -*-
"""整理本研究要用的数据，存成本目录的 base.pkl（其余脚本都读它）。不改仓库里其他文件。

两类数据：
1. 线上读数：仓库里的 data_alt.json（生产流水线算的，2006-01-03 ~ 2026-11-16），含蓝点四个分项的当日口径分位、
   判定温度、VIX、QQQ、方向系数、实心/空心蓝点旗标。蓝点用的杠杆多空比（当日口径）页面没单独下发，
   按 判定温度×4 − TOP2 − 站上MA20 − min(ERP, 50) 反推。
2. 个股层面：成分股成交额与日收益，按在册区间（members.json）取样本，按 sectors.json 归行业。
   两段：A = hist/ 存档 2004-01 ~ 2017-04；B = 本地 raw/（stockanalysis 现只给 5 年）2021-12 ~ 2026-12-01。
   2017-05 ~ 2021-11 没有个股数据（数据源窗口缩到 5 年、Yahoo 在云端回 429），这一段只有线上读数。
"""
import csv, glob, gzip, json, os, pickle, re, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)
import members as MB

SECT = json.load(open(os.path.join(REPO, "sectors.json"), encoding="utf-8"))
LED = MB.load()
ETF = ["SPY", "QQQ", "RSP"]


def load_alt():
    d = json.load(open(os.path.join(REPO, "data_alt.json"), encoding="utf-8"))
    s = d["series"]
    idx = pd.to_datetime(s["dates"])
    f = pd.DataFrame(index=idx)
    for k in ("temperature_fast", "temperature", "temperature_sell", "direction", "ndx", "vix", "tdc", "repricing"):
        f[k] = pd.to_numeric(pd.Series(s[k], index=idx), errors="coerce")
    for p in d["panel"]:
        k = p["key"]
        if p["series"]:
            f[k + "_p"] = pd.to_numeric(pd.Series(p["series"], index=idx), errors="coerce")
        for j, ln in enumerate(p.get("raw_lines") or []):
            f[k + ("_raw" if j == 0 else f"_raw{j}")] = pd.to_numeric(pd.Series(ln["v"], index=idx), errors="coerce")
    for k, v in d["alerts"]["flags"].items():
        f["flag_" + k] = pd.Series(v, index=idx).astype(bool)
    f = f.rename(columns={"temperature_fast": "bt", "temperature": "bt_show", "temperature_sell": "red_temp",
                          "ndx": "qqq", "vix_gate_raw": "vix_close"})
    # 蓝点的杠杆多空比（当日口径分位）：由判定温度反推
    f["lev_blue_p"] = 4 * f["bt"] - f["top2_p"] - f["ma20_p"] - f["erp_p"].clip(upper=50)
    return f, d


def _active_mask(cols, idx):
    return pd.DataFrame({t: MB.active(LED, t, idx) for t in cols}, index=idx)


def load_seg_a():
    """hist/ 存档：sym,date,next,fwd,rawclose,volume。fwd 是 date→next 的复权收益，记到 next 那天。"""
    parts = []
    for fp in sorted(glob.glob(os.path.join(REPO, "hist", "????-??.csv.gz"))):
        parts.append(pd.read_csv(fp, dtype={"sym": str, "date": str, "next": str}))
    h = pd.concat(parts, ignore_index=True)
    h = h[h["sym"].isin(set(SECT) | set(ETF))]
    h["dv"] = h["rawclose"].astype(float) * h["volume"].astype(float)
    dv = h.pivot_table(index="date", columns="sym", values="dv", aggfunc="last")
    px = h.pivot_table(index="date", columns="sym", values="rawclose", aggfunc="last")
    r = h.dropna(subset=["next"]).pivot_table(index="next", columns="sym", values="fwd", aggfunc="last")
    dv.index = pd.to_datetime(dv.index); px.index = pd.to_datetime(px.index); r.index = pd.to_datetime(r.index)
    idx = dv.index.union(r.index)
    idx = idx[idx <= dv.index.max()]
    return dv.reindex(idx), r.reindex(idx), px.reindex(idx)


def load_seg_b():
    dvs, rets, pxs = {}, {}, {}
    for t in list(SECT) + ETF:
        p = os.path.join(REPO, "raw", f"{t}.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p, header=None, names=["date", "adj", "close", "volume"])
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).drop_duplicates("date").sort_values("date").set_index("date")
        dvs[t] = df["close"].astype(float) * df["volume"].astype(float)
        rets[t] = df["adj"].astype(float).pct_change()
        pxs[t] = df["adj"].astype(float)
    return pd.DataFrame(dvs), pd.DataFrame(rets), pd.DataFrame(pxs)


def sector_stats(dv, ret, px):
    """按在册区间取样本后，逐日按行业汇总。返回 (dict of DataFrames, 在册后的 dv/ret)。"""
    stocks = [t for t in dv.columns if t in SECT]
    idx = dv.index
    act = _active_mask(stocks, idx)
    dv = dv[stocks].where(act & (dv[stocks] > 0))
    ret = ret[stocks].where(act)
    px = px[stocks].where(act)
    secs = sorted(set(SECT[t] for t in stocks))
    sdv = pd.DataFrame({s: dv[[t for t in stocks if SECT[t] == s]].sum(axis=1, min_count=1) for s in secs})
    share = sdv.div(sdv.sum(axis=1, min_count=1), axis=0)
    top2 = share.apply(lambda r: r.nlargest(2).sum() * 100 if r.notna().sum() >= 2 else np.nan, axis=1)
    # 行业收益：权重用前 20 日平均成交额（滞后一天，近似"分量"），避免当天放量本身影响权重
    w = dv.rolling(20, min_periods=5).mean().shift(1)
    wr = (ret * w)
    sret = pd.DataFrame({s: wr[[t for t in stocks if SECT[t] == s]].sum(axis=1, min_count=1)
                         / w[[t for t in stocks if SECT[t] == s]].where(ret.notna()).sum(axis=1, min_count=1) for s in secs})
    mret = wr.sum(axis=1, min_count=1) / w.where(ret.notna()).sum(axis=1, min_count=1)
    ew = ret.mean(axis=1)
    down_dv = dv.where(ret < 0).sum(axis=1, min_count=1) / dv.where(ret.notna()).sum(axis=1, min_count=1) * 100
    return dict(share=share * 100, top2=top2, sret=sret, mret=mret, ew=ew, down_dv=down_dv, sdv=sdv), dv, ret, px


if __name__ == "__main__":
    t0 = time.time()
    fac, d = load_alt()
    print("线上读数", fac.index[0].date(), "~", fac.index[-1].date(), len(fac))
    out = {"fac": fac}
    for name, loader in (("A", load_seg_a), ("B", load_seg_b)):
        dv, ret, px = loader()
        etf = {t: (dv[t] if t in dv else None, ret[t] if t in ret else None, px[t] if t in px else None) for t in ETF}
        st, dvs, rets, pxs = sector_stats(dv, ret, px)
        out[name] = dict(st=st, dv=dvs, ret=rets, px=pxs, etf=etf)
        both = pd.concat([st["top2"].rename("mine"), fac["top2_raw"].rename("prod")], axis=1).dropna()
        dif = (both["mine"] - both["prod"]).abs()
        print(f"段{name}: {dvs.index[0].date()} ~ {dvs.index[-1].date()}，{dvs.shape[1]} 只；"
              f"TOP2 原始值与线上重叠 {len(both)} 天，差的中位 {dif.median():.3f}、95% 分位 {dif.quantile(.95):.3f}、最大 {dif.max():.3f}")
    pickle.dump(out, open(os.path.join(HERE, "base.pkl"), "wb"))
    print("done %.1fs" % (time.time() - t0))
