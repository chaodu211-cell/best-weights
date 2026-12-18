# -*- coding: utf-8 -*-
"""探索 2：宽度读数只和「过去 5 年里纳指也在高位的日子」比（条件分位），衡量「指数在高位时宽度有多差」。"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import pandas as pd, numpy as np
import evalx as X, alt_engine as A, engine as E

df = pd.read_pickle(os.path.join(HERE, '_explore.pkl'))
q = df['qqq']
tops = [p for p, _ in A.drawdown_tops(E.load("QQQ")["close"])]
WIN = 1260


def cond_pct(x, gate, win=WIN, minn=120):
    """x 在过去 win 个交易日（不含当天）里 gate 为真的那些日子中的分位（0~100，大=更弱）。当天 gate 与否都给读数。"""
    v, g = x.values, gate.values
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        if not np.isfinite(v[i]):
            continue
        a = max(0, i - win)
        ref = v[a:i][g[a:i] & np.isfinite(v[a:i])]
        if len(ref) < minn:
            continue
        out[i] = ((ref < v[i]).sum() + 0.5 * (ref == v[i]).sum()) / len(ref) * 100
    return pd.Series(out, index=x.index)


if __name__ == '__main__':
    near = (df.q_dd >= -2) & df.q_hi.notna()
    comp = pd.DataFrame({'ma50': -df['ma50'], 'ma200': -df['ma200'], 'near10': -df['near10'],
                         'hl20': -df['hl20'], 'adl': -df['adl_dd'], 'ew': -df['ew63']})
    C = pd.DataFrame({k: cond_pct(v, near) for k, v in comp.items()})
    df2 = df.join(C.add_prefix('c_'))
    df2['cscore'] = C.mean(axis=1)
    df2.to_pickle(os.path.join(HERE, '_explore2.pkl'))
    pd.set_option('display.width', 250)
    cols = ['c_' + c for c in comp.columns] + ['cscore', 'score']
    print(pd.DataFrame({p.date(): df2.loc[p, cols] for p in tops}).T.round(1).to_string())
    print()
    for p in tops:
        i = df2.index.get_loc(p)
        w = df2.iloc[max(0, i - 30): i + 6]
        w = w[w.q_dd >= -2]
        print(p.date(), 'max cscore near-high in window', round(w.cscore.max(), 1), 'at', w.cscore.idxmax().date() if w.cscore.notna().any() else None)
    nn = df2[near & df2.cscore.notna()]
    print('\nnear-high days with cscore:', len(nn), nn.index[0].date())
    g = nn.groupby(pd.cut(nn.cscore, [0, 40, 50, 60, 70, 75, 80, 85, 90, 100]))
    print(g.agg(n=('fmin63', 'size'), fmin=('fmin63', 'mean'), p11=('fmin63', lambda x: (x <= -11).mean()),
                p8=('fmin63', lambda x: (x <= -8).mean()), f30=('f30', 'mean')).round(2).to_string())
    for th in [70, 75, 80, 85]:
        hot = (df2.cscore >= th) & near
        X.report((hot.rolling(3).sum() == 3), q, tops, f'cscore>={th} 连3日')
