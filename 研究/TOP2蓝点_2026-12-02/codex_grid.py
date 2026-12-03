# -*- coding: utf-8 -*-
"""Codex 规则两个参数在附近换几档（不是为了挑参数，只看结论是否依赖具体取值）：
TOP2 分位门槛 50 / 60 / 70 × 头部下跌侧占比 0.60 / 2/3 / 0.75。看触发时 TOP2 退出（三项 < 21.8）新增的蓝点日质量。"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from codex import p, c1, down_share, four, three, gate, cur, idx
q = p["qqq"]
mae = pd.Series([q.iloc[i + 1:i + 31].min() / q.iloc[i] - 1 if i + 30 < len(q) else np.nan for i in range(len(q))], index=idx)
g = p[gate & p.f63.notna()]
print(f"对照：全部 VIX≥30 {len(g)} 天 后30 {g.f30.mean()*100:+.1f}% 后63 {g.f63.mean()*100:+.1f}% 30日内最深 {mae.loc[g.index].mean()*100:.1f}%")
rows = []
for a in (50, 60, 70):
    for b in (0.60, 2 / 3, 0.75):
        trig = c1.fillna(False) & (p.top2 >= a).fillna(False) & (down_share >= b).fillna(False)
        fl = ((four.where(~trig, three) < 21.8) & gate).fillna(False)
        add = fl & ~cur
        d = p.loc[add[add].index]
        d = d[d.f63.notna()]
        rows.append(dict(TOP2门槛=a, 下跌侧门槛=round(b, 2), 新增天=len(d), 后30=d.f30.mean() * 100, 后63=d.f63.mean() * 100,
                         为负63=(d.f63 < 0).mean() * 100, 最深30=mae.loc[d.index].mean() * 100))
print(pd.DataFrame(rows).round(1).to_string(index=False))
