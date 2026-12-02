# -*- coding: utf-8 -*-
"""用仓库引擎在本地 raw/（stockanalysis 现只给 5 年：2021-12 起）上重算蓝点的 TOP2 / 站上MA20 / 多空比（当日口径与平滑口径），
存 engine_B.pkl，供 common.panel() 补 2026-11-17 以后的读数。252 日分位要满窗，2022-12 以后的值才可用。
本地取不到 EPS（multpl 拒连），引擎算不出 ERP，这里只取另外三项；ERP 由快照的判定温度反推（见 common.py）。
在仓库根目录先跑一次 python3 fetch_sp500.py。"""
import os, pickle, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)
os.chdir(REPO)
import pandas as pd
import engine as E, alt_engine as A

rawdf, meta, spy, _ = E.build_indicators()
dirs = E.direction(spy, rawdf.index)
_, adj, _, _ = E.compose(rawdf, dirs)
lev_pct, _ = E.leverage_monitor(rawdf)
_, _, lev_raw = A.lev_single(rawdf.index, lev_pct)
rf = rawdf.copy()
for k, v in {"turnover": "_turnover_daily", "advancing": "_advancing_daily", "leverage": "_leverage_daily"}.items():
    if v in rawdf:
        rf[k] = rawdf[v]
_, adjf, _, _ = E.compose(rf, dirs, fast=True)
adjf = A.blue_lev_splice(adjf, dirs, lev_raw["ratio_daily"], fast=True)
adjb = A.blue_lev_splice(adj, dirs, lev_raw["ratio"], fast=False)
out = pd.DataFrame({"top2_p": adjf["top2"], "ma20_p": adjf["ma20"], "lev_f": adjf["leverage"], "lev_s": adjb["leverage"],
                    "top2_raw": rawdf["top2"], "ma20_raw": rawdf["ma20"], "dir": dirs})
pickle.dump(out, open(os.path.join(HERE, "engine_B.pkl"), "wb"))
print(out.index[0].date(), out.index[-1].date(), len(out))
