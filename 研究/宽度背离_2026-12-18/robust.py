# -*- coding: utf-8 -*-
"""稳健性：① 零假设（宽度分数与价格错开时间，闸门照用真实价格）；② 敏感度；③ 分时代。只读。"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import pandas as pd, numpy as np
import evalx as X, alt_engine as A, engine as E
from explore2 import cond_pct

df = pd.read_pickle(os.path.join(HERE, '_explore2.pkl'))
q = df['qqq']; cal = q.index
tops = [p for p, _ in A.drawdown_tops(E.load("QQQ")["close"])]
COMP = ['ma50', 'ma200', 'near10', 'hl20', 'adl', 'ew']


def flag_of(score, gate, th=80, persist=3):
    hot = (score >= th) & gate
    return hot.rolling(persist).sum() == persist


def n_caught(flag):
    return sum(x is not None for x in X.caught(flag, tops, cal))


def null_shift(score, gate, th=80, persist=3, step=5):
    """把宽度分数整体循环平移（保留自相关），闸门与顶仍用真实价格。"""
    s = score.values
    valid = np.flatnonzero(np.isfinite(s))
    a = valid[0]
    seg = s[a:]
    real = n_caught(flag_of(score, gate, th, persist))
    sims = []
    for k in range(step, len(seg), step):
        sh = np.full(len(s), np.nan)
        sh[a:] = np.roll(seg, k)
        sims.append(n_caught(flag_of(pd.Series(sh, index=score.index), gate, th, persist)))
    sims = np.array(sims)
    return real, sims.mean(), (sims >= real).mean()


if __name__ == '__main__':
    near = (df.q_dd >= -2) & df.q_hi.notna()
    print('零假设（分数循环平移，每 5 日一档）：')
    for th in [75, 80, 85]:
        r, m, p = null_shift(df.cscore, near, th)
        print(f'  th {th}: 实际抓顶 {r}，平移平均 {m:.2f}，p={p:.3f}')
    print('\n敏感度（每次只改一项；基准 = 闸门 2%、5 年条件分位、门槛 80、连 3 日、六项等权）：')
    rows = []
    def add(name, score, gate, th=80, persist=3):
        f = flag_of(score, gate, th, persist)
        res, ev = X.report(f, q, tops, name, verbose=False)
        lead = res['lead']
        c = [t.date().isoformat()[:7] for t, l in zip(tops, lead) if l is not None]
        fl = (q.shift(-30) / q - 1)[f].dropna()
        rows.append(dict(变化=name, 天数=res['days'], 段数=res['eps'], 抓顶=res['caught'], 后30日=res['f30_flag'],
                         为负=res['neg'], 段后见顶=res['ep_hit'], 抓到=' '.join(c)))
    add('基准', df.cscore, near)
    for th in [70, 75, 85, 90]:
        add(f'门槛 {th}', df.cscore, near, th)
    for p in [1, 5]:
        add(f'连 {p} 日', df.cscore, near, 80, p)
    for g in [1, 3, 5]:
        add(f'闸门 {g}%', df.cscore, (df.q_dd >= -g) & df.q_hi.notna())
    spy_dd = (df.spy / df.spy.rolling(252).max() - 1) * 100
    add('闸门改 SPY 2%', df.cscore, (spy_dd >= -2) & df.q_hi.notna())
    for c in COMP:
        others = [k for k in COMP if k != c]
        add(f'去掉 {c}', df[['c_' + k for k in others]].mean(axis=1), near)
    # 4/6 项投票
    votes = (df[['c_' + k for k in COMP]] >= 80).sum(axis=1)
    f = ((votes >= 4) & near & df.cscore.notna())
    add('投票：≥4/6 项 ≥80', (f * 100.0).where(df.cscore.notna()), near, 80)
    pd.set_option('display.width', 250)
    print(pd.DataFrame(rows).to_string(index=False))
