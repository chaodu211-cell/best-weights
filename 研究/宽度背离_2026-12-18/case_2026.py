# -*- coding: utf-8 -*-
"""2026 年两个顶前后的宽度读数，以及 10-06 的读数在 2007 年以来全部「纳指在高位」日子里有多极端。只读。"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import numpy as np, pandas as pd
import breadth as B, breadth_signal as BS

df = B.get()
b = BS.compute()
q, rsp = df["qqq"], df["rsp"]
qdd = (q / q.rolling(252, min_periods=252).max() - 1) * 100
rdd = (rsp / rsp.rolling(252, min_periods=252).max() - 1) * 100
days = ["2026-06-02", "2026-08-14", "2026-09-22", "2026-09-30", "2026-10-06", "2026-10-16", "2026-11-20"]
rows = []
for d in days:
    t = pd.Timestamp(d); r = b["raw"].loc[t]
    rows.append({"日期": d, "QQQ": round(q[t], 2), "QQQ距一年高点%": round(qdd[t], 1), "RSP距一年高点%": round(rdd[t], 1),
                 "站上50日线%": round(r["ma50"], 1), "站上200日线%": round(r["ma200"], 1), "距高点10%内%": round(r["near10"], 1),
                 "新高%": round(df.loc[t, "nh"], 1), "新低%": round(df.loc[t, "nl"], 1), "新高减新低20日均": round(r["hl20"], 2),
                 "涨跌线距一年高点": round(r["adl"], 0), "等权相对63日%": round(r["ew63"], 1),
                 "宽度背离分": round(b["score"][t], 1), "亮": bool(b["flag"][t])})
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
g = b["gate"] & b["raw"].notna().all(axis=1)
print(f"\n2007-07 以来纳指在高位的日子 {int(g.sum())} 天，10-06 的读数比其中多少比例的日子更弱：")
t = pd.Timestamp("2026-10-06")
for k, nm in BS.COMPS:
    x = b["raw"][k][g]
    print(f"  {nm}：{b['raw'][k][t]:.2f}，更弱的比例 {(x > b['raw'][k][t]).mean() * 100:.1f}%（更弱的日子 {int((x < b['raw'][k][t]).sum())} 天）")
d63 = (df["adl"] - df["adl"].shift(63))[g]
print(f"  涨跌线 63 日变化：{(df['adl'] - df['adl'].shift(63))[t]:.0f}，纳指高位日里更低的 {int((d63 < (df['adl'] - df['adl'].shift(63))[t]).sum())} 天")
win = pd.Series(False, index=b["flag"].index)
import alt_engine as A, engine as E
qq = E.load("QQQ")["close"]
for p, _ in A.drawdown_tops(qq):
    i = win.index.get_loc(p); win.iloc[max(0, i - 30): i + 6] = True
sc_ok = b["score"].notna()
print(f"\n落在某个下跌顶前 30 日至顶后 5 日的比例：亮灯日 {win[b['flag']].mean():.2f}，"
      f"纳指高位日 {win[b['gate'] & sc_ok].mean():.2f}，全部有分数的日子 {win[sc_ok].mean():.2f}")
