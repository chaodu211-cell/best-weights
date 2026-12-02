# -*- coding: utf-8 -*-
"""各脚本共用：读 base.pkl，拼出逐日蓝点面板（线上读数到 2026-11-16，之后用快照与引擎重算补到 12-01）。"""
import os, pickle, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)

BLUE_TH, VIX_COLD, ERP_CAP = 21.8, 30.0, 50.0
TRAIN = ("2017-10-18", "2026-09-30")      # 仓库的标定窗
OOS = ("2007-07-01", "2016-12-31")        # 仓库的样本外口径（长面板 2007-07 起）


def load_base():
    return pickle.load(open(os.path.join(HERE, "base.pkl"), "rb"))


def panel():
    """逐日：top2/ma20/lev/erp（蓝点判定口径分位）、判定温度 bt、VIX、QQQ、方向、重估期、线上蓝点旗标。"""
    B = load_base()
    f = B["fac"].copy()
    p = pd.DataFrame(index=f.index)
    p["top2"], p["ma20"], p["lev"], p["erp"] = f["top2_p"], f["ma20_p"], f["lev_blue_p"], f["erp_p"]
    p["bt"], p["vix"], p["qqq"], p["dir"] = f["bt"], f["vix_close"], f["qqq"], f["direction"]
    p["rp"] = f["repricing"].fillna(0).astype(bool)
    p["cold"], p["cold_soft"] = f["flag_cold"], f["flag_cold_soft"]
    p["top2_raw"] = f["top2_raw"]
    # 2026-11-17 起：快照（现行代码 1ad8251 起记的判定温度）+ 本地引擎重算的 TOP2 / 站上MA20 / 多空比
    eb = pickle.load(open(os.path.join(HERE, "engine_B.pkl"), "rb"))
    snap = pd.read_csv(os.path.join(REPO, "_信号快照.csv"), parse_dates=["日期"]).set_index("日期")
    new = eb.index[eb.index > p.index[-1]]
    q = B["B"]["etf"]["QQQ"][2]
    ext = pd.DataFrame(index=new)
    ext["top2"], ext["ma20"], ext["lev"] = eb.loc[new, "top2_p"], eb.loc[new, "ma20_p"], eb.loc[new, "lev_f"]
    ext["bt"] = snap["蓝点温度"].reindex(new)
    ext["vix"] = snap["VIX"].reindex(new)
    # ERP 只拿得到封顶后的值：判定温度×4 − 其余三项（< 50 时就是 ERP 分位本身）
    ext["erp"] = 4 * ext["bt"] - ext["top2"] - ext["ma20"] - ext["lev"]
    last = p["qqq"].iloc[-1]
    ext["qqq"] = last * (q.reindex(new) / q.loc[p.index[-1]])
    ext["dir"] = eb.loc[new, "dir"]
    ext["rp"] = False
    ext["cold"] = (snap["实心蓝点"].reindex(new) == 1)
    ext["cold_soft"] = (snap["空心蓝点"].reindex(new) == 1)
    ext["top2_raw"] = eb.loc[new, "top2_raw"]
    p = pd.concat([p, ext])
    p["erp_c"] = p["erp"].clip(upper=ERP_CAP)
    for h in (30, 63):
        p[f"f{h}"] = p["qqq"].shift(-h) / p["qqq"] - 1
    p["gate"] = p["vix"] >= VIX_COLD
    return p


def episodes(flag, gap=30):
    """相隔不超过 gap 个交易日的算同一段，返回每天所属段号（无旗标为 -1）。"""
    pos = np.where(flag.fillna(False).values)[0]
    lab = np.full(len(flag), -1)
    k, last = -1, None
    for i in pos:
        if last is None or i - last > gap:
            k += 1
        lab[i] = k
        last = i
    return pd.Series(lab, index=flag.index)


def window(s, w):
    return s.loc[w[0]:w[1]]
