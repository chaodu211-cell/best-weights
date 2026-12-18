# -*- coding: utf-8 -*-
"""逐个下跌顶：红点（线上页面 2026-12-17）与宽度背离各抓没抓到，以及顶日的六项宽度读数。只读。
宽度背离用正式模块 breadth_signal（与研究版逐日一致，见 结果.md）。"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import numpy as np, pandas as pd
import alt_engine as A, engine as E, breadth_signal as BS

q = E.load("QQQ")["close"]
cal = q.index
b = BS.compute()
flag = b["flag"].reindex(cal).fillna(False)
score = b["score"].reindex(cal)
gate = b["gate"].reindex(cal).fillna(False)
live = pd.read_csv(os.path.join(HERE, "红点_线上页面_2026-12-17.csv"), index_col=0, parse_dates=True)
solid = (live["实心红点"] > 0).reindex(cal).fillna(False)
hollow = (live["空心红点"] > 0).reindex(cal).fillna(False)
rows = []
for p, c in A.drawdown_tops(q):
    i = cal.get_loc(p)
    lo, hi = max(0, i - A.RECALL_PRE), i + A.RECALL_POST + 1
    w = flag.iloc[lo:hi]
    lead = (int(np.flatnonzero(w.values)[0]) + lo - i) if w.any() else None
    sw = score.iloc[lo:hi].where(gate.iloc[lo:hi])
    after = q.iloc[i + 1: i + 64]
    r = b["raw"].reindex(cal).iloc[i]
    rows.append({"下跌顶": f"{p:%Y-%m-%d}", "之后63日最深%": round((after.min() / q.iloc[i] - 1) * 100, 1),
                 "实心红点": "✓" if solid.iloc[lo:hi].any() else "—", "空心红点": "✓" if hollow.iloc[lo:hi].any() else "—",
                 "宽度背离": "✓" if lead is not None else "—", "首次亮灯（相对顶，交易日）": "" if lead is None else lead,
                 "窗口内高位日最高分": None if sw.dropna().empty else round(sw.max(), 1),
                 "站上50日线%": round(r["ma50"], 0), "站上200日线%": round(r["ma200"], 0), "距高点10%内%": round(r["near10"], 0),
                 "新高减新低": round(r["hl20"], 1), "涨跌线距高点": round(r["adl"], 0), "等权相对63日%": round(r["ew63"], 1)})
T = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(T.to_string(index=False))
print("\n红点（实心或空心）抓到", int(((T["实心红点"] == "✓") | (T["空心红点"] == "✓")).sum()), "/", len(T),
      "；宽度背离抓到", int((T["宽度背离"] == "✓").sum()),
      "；两者合起来", int(((T["实心红点"] == "✓") | (T["空心红点"] == "✓") | (T["宽度背离"] == "✓")).sum()))
