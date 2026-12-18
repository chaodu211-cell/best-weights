# -*- coding: utf-8 -*-
"""宽度背离研究的公共部分：成分股宽度序列（按在册区间计数），只读 raw/，不写任何正式文件。

宽度量（分母 = 当天在册且有收盘价的成分股）：
  ma200 / ma50   站上各自 200 / 50 日均线的占比（均线用每只股票自己的完整历史，同 tdc_signal）
  nh / nl        收盘创 252 日新高 / 新低的占比
  near10         收盘距自己 252 日最高不到 10% 的占比
  ad             当日上涨家数 − 下跌家数（占比），adl = 累计
  ew             RSP / SPY（等权相对市值加权）
"""
import os, sys, json
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import engine as E          # noqa: E402
import members as MB        # noqa: E402

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_breadth_cache.pkl")


def load_panel():
    """→ (closes DataFrame 全历史, member 掩码 DataFrame)，列 = sectors.json 的全部成分股（含已剔除）"""
    syms = sorted(json.load(open(os.path.join(ROOT, "sectors.json"), encoding="utf-8")).keys())
    led = MB.load()
    spy = E.load("SPY")
    idx = spy.index
    cl = {}
    for s in syms:
        d = E.load(s)
        if d is not None:
            cl[s] = d["close"]
    px = pd.DataFrame(cl).reindex(idx)
    mem = pd.DataFrame({s: MB.active(led, s, idx) for s in px.columns}, index=idx)
    return px, mem


def breadth(px, mem):
    ok = px.notna() & mem
    n = ok.sum(axis=1).replace(0, np.nan)
    out = pd.DataFrame(index=px.index)
    out["n"] = n
    ma200 = px.rolling(200, min_periods=200).mean()
    ma50 = px.rolling(50, min_periods=50).mean()
    hi = px.rolling(252, min_periods=252).max()
    lo = px.rolling(252, min_periods=252).min()
    v200 = ok & ma200.notna()
    v50 = ok & ma50.notna()
    vhl = ok & hi.notna()
    out["ma200"] = ((px > ma200) & v200).sum(axis=1) / v200.sum(axis=1).replace(0, np.nan) * 100
    out["ma50"] = ((px > ma50) & v50).sum(axis=1) / v50.sum(axis=1).replace(0, np.nan) * 100
    out["nh"] = ((px >= hi) & vhl).sum(axis=1) / vhl.sum(axis=1).replace(0, np.nan) * 100
    out["nl"] = ((px <= lo) & vhl).sum(axis=1) / vhl.sum(axis=1).replace(0, np.nan) * 100
    out["near10"] = ((px >= hi * 0.90) & vhl).sum(axis=1) / vhl.sum(axis=1).replace(0, np.nan) * 100
    ch = px.diff()
    vch = ok & ch.notna() & ok.shift(1, fill_value=False)
    adv = ((ch > 0) & vch).sum(axis=1)
    dec = ((ch < 0) & vch).sum(axis=1)
    out["ad"] = (adv - dec) / vch.sum(axis=1).replace(0, np.nan) * 100
    out["adl"] = out["ad"].fillna(0).cumsum()
    # 等权篮子（在册成分股日收益的截面均值，幸存者偏差：只含活到 2026-11 的公司）
    r = px.pct_change().where(vch)
    out["eqb_ret"] = r.mean(axis=1)
    return out


def indices():
    q = E.load("QQQ")["close"]
    s = E.load("SPY")["close"]
    rsp = E.load("RSP")["close"]
    df = pd.DataFrame({"qqq": q, "spy": s, "rsp": rsp}).reindex(s.index)
    df["ew"] = df["rsp"] / df["spy"]
    return df


def get(force=False):
    if os.path.exists(CACHE) and not force:
        return pd.read_pickle(CACHE)
    px, mem = load_panel()
    b = breadth(px, mem)
    ix = indices()
    df = ix.join(b)
    df.to_pickle(CACHE)
    return df


if __name__ == "__main__":
    df = get(force=True)
    print(df.tail(3).T)
    print(df.index[0], df.index[-1], len(df))
