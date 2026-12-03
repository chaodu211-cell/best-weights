# -*- coding: utf-8 -*-
"""「下跌中头部行业被集中抛售」之后发生了什么（口径事先定好、只跑这一次）：
  集中抛售日 = 纳指距前 126 日最高跌 8% 以上、VIX ≥ 25、TOP2 分位 ≥ 70、成交额前两大行业近 10 日（按占比加权）跑输大盘。
  相隔 21 个交易日以内算同一段，取每段第一天 t。之后 63 个交易日里：
    · 纳指还跌了多深（最低收盘相对 t）、在第几天见低；
    · 见低那天集中度比 t 低了多少（扩散了没有）、宽度（站上MA20原始占比）；
    · 有没有亮蓝点、第一个蓝点比 t 的价格低多少（等扩散再买省了多少）；
    · 之后 30 / 63 日收益。
  对照：同样"跌 8% 以上、VIX ≥ 25"、但不是集中抛售的日子（同样分段取第一天）。
行业数据：hist/（2004-01 ~ 2022-04，2026-12-03 起补到 2022-04）接本地 raw/（2022-05 起）。
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from common import *

p = panel()
B = load_base()
A_, B_ = B["A"]["st"], B["B"]["st"]
cut = pd.Timestamp("2022-05-01")
share = pd.concat([A_["share"].loc[:cut - pd.Timedelta(days=1)], B_["share"].loc[cut:]])
sret = pd.concat([A_["sret"].loc[:cut - pd.Timedelta(days=1)], B_["sret"].loc[cut:]])
mret = pd.concat([A_["mret"].loc[:cut - pd.Timedelta(days=1)], B_["mret"].loc[cut:]])
idx = p.index
share, sret, mret = share.reindex(idx), sret.reindex(idx), mret.reindex(idx)

# 前两大行业（当日占比）近 10 日的相对表现
s10 = (1 + sret.fillna(0)).rolling(10).apply(np.prod, raw=True) - 1
m10 = (1 + mret.fillna(0)).rolling(10).apply(np.prod, raw=True) - 1
rel10 = pd.Series(np.nan, index=idx)
top1 = pd.Series("", index=idx)
for t in idx:
    r = share.loc[t].dropna()
    if len(r) < 2:
        continue
    a = r.nlargest(2)
    rel10.loc[t] = (s10.loc[t, a.index] * a / a.sum()).sum() - m10.loc[t]
    top1.loc[t] = a.index[0]

q = p["qqq"]
dd = q / q.rolling(126, min_periods=60).max() - 1
t2 = p["top2"].rolling(5, min_periods=3).mean()
ma20r = B["fac"]["ma20_raw"].reindex(idx)
import pickle
eb = pickle.load(open("engine_B.pkl", "rb"))
ma20r = ma20r.fillna(eb["ma20_raw"].reindex(idx))
blue = (p.cold | p.cold_soft).fillna(False)
stress = (dd <= -0.08) & (p.vix >= 25)
conc = stress & (p.top2 >= 70) & (rel10 < 0)
other = stress & ~conc


def firsts(flag, gap=21):
    pos = np.where(flag.fillna(False).values)[0]
    out, last = [], None
    for i in pos:
        if last is None or i - last > gap:
            out.append(i)
        last = i
    return out


def follow(i):
    t = idx[i]
    w = q.iloc[i:i + 64]
    full = len(w) == 64
    tl = w.idxmin()
    b = blue.iloc[i:i + 64]
    tb = b[b].index[0] if b.any() else None
    return dict(日期=t.date(), 第一大=top1.iloc[i], TOP2=p["top2"].iloc[i], 头部相对10日=rel10.iloc[i] * 100,
                VIX=p["vix"].iloc[i], 已跌=dd.iloc[i] * 100,
                之后最深=(w.min() / q.iloc[i] - 1) * 100, 见低在第几天=idx.get_loc(tl) - i,
                见低时TOP2=t2.loc[tl], TOP2变化=t2.loc[tl] - t2.iloc[i], 见低时宽度=ma20r.loc[tl],
                首个蓝点=(tb.date() if tb is not None else "—"),
                蓝点比此日=((q.loc[tb] / q.iloc[i] - 1) * 100 if tb is not None else np.nan),
                后30=p["f30"].iloc[i] * 100, 后63=p["f63"].iloc[i] * 100, 满63日=full)


C = pd.DataFrame([follow(i) for i in firsts(conc)])
O = pd.DataFrame([follow(i) for i in firsts(other)])
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 30)
print("集中抛售段（每段第一天）")
print(C.round(1).to_string(index=False))


def summ(d, nm):
    d = d[d.满63日]
    print(f"{nm}：{len(d)} 段；之后 63 日内平均再跌 {d.之后最深.mean():.1f}%（中位 {d.之后最深.median():.1f}%），"
          f"再跌超过 5% 的 {int((d.之后最深 <= -5).sum())} 段；见低时集中度下降的 {int((d.TOP2变化 < 0).sum())} 段；"
          f"之后亮蓝点 {int((d.首个蓝点 != '—').sum())} 段；后30 {d.后30.mean():+.1f}% 后63 {d.后63.mean():+.1f}%（为负 {(d.后63 < 0).mean()*100:.0f}%）")


print()
summ(C, "集中抛售段")
summ(O, "对照：其余下跌+恐慌段")
C.to_csv("集中抛售段之后.csv", index=False, encoding="utf-8")
O.to_csv("对照_其余下跌恐慌段之后.csv", index=False, encoding="utf-8")
print("\n对照段明细")
print(O.round(1).to_string(index=False))
