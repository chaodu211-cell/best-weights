# -*- coding: utf-8 -*-
"""这一轮（2026-10-20 起）的逐日读数：蓝点四项、判定温度、第一大行业及当日涨跌、等权 RSP。"""
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
from common import *

p = panel()
B = load_base()
st = B["B"]["st"]
rsp = B["B"]["etf"]["RSP"][2]
d = p.loc["2026-10-20":, ["vix", "top2_raw", "top2", "ma20", "lev", "erp", "bt"]].copy()
sh = st["share"].reindex(d.index)
d["第一大"] = sh.idxmax(axis=1) + sh.max(axis=1).round(1).astype(str) + "%"
d["信息技术当日%"] = (st["sret"]["信息技术"] * 100).reindex(d.index).round(1)
d["RSP当日%"] = (rsp.pct_change() * 100).reindex(d.index).round(1)
d["去掉TOP2"] = ((d.ma20 + d.lev + d.erp.clip(upper=ERP_CAP)) / 3).round(1)
d["TOP2记50"] = ((50 + d.ma20 + d.lev + d.erp.clip(upper=ERP_CAP)) / 4).round(1)
pd.set_option("display.width", 250)
print(d.round(1).to_string())
d.to_csv("这一轮逐日读数.csv", encoding="utf-8")
