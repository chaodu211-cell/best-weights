# -*- coding: utf-8 -*-
"""零假设（同频）：宽度分数整体循环平移后，门槛重定到与实际相同的闸门内天数，再比抓顶数、顶窗命中率、之后 30 日收益。"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import pandas as pd, numpy as np
import evalx as X, alt_engine as A, engine as E

df = pd.read_pickle(os.path.join(HERE, '_explore2.pkl'))
q = df['qqq']; cal = q.index
tops = [p for p, _ in A.drawdown_tops(E.load("QQQ")["close"])]
f30 = q.shift(-30) / q - 1
inwin = pd.Series(False, index=cal)
for t in tops:
    i = cal.get_loc(t); inwin.iloc[max(0, i - 30): i + 6] = True


def stats(score, gate, th=None, n_target=None, persist=3):
    g = gate & score.notna()
    if th is None:
        vals = np.sort(score[g].values)[::-1]
        th = vals[min(n_target, len(vals)) - 1]
    hot = (score >= th) & g
    f = hot.rolling(persist).sum() == persist
    c = sum(x is not None for x in X.caught(f, tops, cal))
    return dict(n_hot=int(hot.sum()), days=int(f.sum()), caught=c, inwin=float(inwin[f].mean()) if f.sum() else np.nan,
                f30=float(f30[f].dropna().mean()) if f.sum() else np.nan)


def run(score, gate, th=80, step=5, label=''):
    real = stats(score, gate, th=th)
    s = score.values
    fin = np.flatnonzero(np.isfinite(s))
    a, z = fin[0], fin[-1] + 1             # 只在有分数的那一段里平移（分时代时不把空白平移进来）
    seg = s[a:z]
    sims = []
    for k in range(step, len(seg) - step, step):
        sh = np.full(len(s), np.nan); sh[a:z] = np.roll(seg, k)
        sims.append(stats(pd.Series(sh, index=score.index), gate, n_target=real['n_hot']))
    S = pd.DataFrame(sims)
    print(f"{label} 实际：闸门内 {real['n_hot']} 天，连3日 {real['days']} 天，抓顶 {real['caught']}，顶窗命中 {real['inwin']:.2f}，后30日 {real['f30']*100:.2f}%")
    print(f"   平移同频（{len(S)} 种）：连3日均 {S.days.mean():.0f} 天，抓顶均 {S.caught.mean():.2f}（p={(S.caught >= real['caught']).mean():.3f}），"
          f"顶窗命中均 {S.inwin.mean():.2f}（p={(S.inwin >= real['inwin']).mean():.3f}），后30日均 {S.f30.mean()*100:.2f}%（p={(S.f30 <= real['f30']).mean():.3f}）")
    return real, S


if __name__ == '__main__':
    near = (df.q_dd >= -2) & df.q_hi.notna()
    for th in [75, 80, 85]:
        run(df.cscore, near, th, label=f'门槛 {th}')
    # 分时代
    for a, b in [('2007-01-01', '2016-12-31'), ('2017-01-01', '2026-12-31')]:
        m = (cal >= a) & (cal <= b)
        run(df.cscore.where(m), near & m, 80, label=f'{a[:4]}~{b[:4]} 门槛 80')
