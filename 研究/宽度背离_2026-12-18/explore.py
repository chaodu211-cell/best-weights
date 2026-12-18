# -*- coding: utf-8 -*-
"""探索：宽度弱势综合分（5 年滚动分位）在纳指高位时的表现。只读，不写正式文件。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import breadth as B, pandas as pd, numpy as np
import alt_engine as A, engine as E

WIN, MINP = 1260, 504
df = B.get()
q = df['qqq']
df['q_hi'] = q.rolling(252, min_periods=252).max()
df['q_dd'] = (q/df['q_hi']-1)*100
df['adl_dd'] = df['adl'] - df['adl'].rolling(252, min_periods=252).max()
df['hl20'] = (df['nh']-df['nl']).rolling(20, min_periods=20).mean()
df['ew63'] = (df['ew']/df['ew'].shift(63)-1)*100
comp = pd.DataFrame({
    'ma50': -df['ma50'], 'ma200': -df['ma200'], 'near10': -df['near10'],
    'hl20': -df['hl20'], 'adl': -df['adl_dd'], 'ew': -df['ew63']}, index=df.index)
P = comp.rolling(WIN, min_periods=MINP).rank(pct=True) * 100
df = df.join(P.add_prefix('p_'))
df['score'] = P.mean(axis=1)
fwdmin = pd.concat([q.shift(-k) for k in range(1,64)], axis=1).min(axis=1)
df['fmin63'] = (fwdmin/q-1)*100
df['f30'] = (q.shift(-30)/q-1)*100
df.to_pickle(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_explore.pkl'))
tops = A.drawdown_tops(E.load("QQQ")["close"])
pd.set_option('display.width', 250)
cols = ['q_dd'] + ['p_'+c for c in comp.columns] + ['score']
print(pd.DataFrame({p.date(): df.loc[p, cols] for p, _ in tops}).T.round(1).to_string())
# max score in [top-30, top+5] while q_dd>=-2
print()
for p, _ in tops:
    i = df.index.get_loc(p)
    w = df.iloc[max(0, i-30): i+6]
    w = w[w.q_dd >= -2]
    print(p.date(), 'max score near-high in window', round(w.score.max(), 1), 'at', w.score.idxmax().date() if w.score.notna().any() else None)
near = df[(df.q_dd >= -2) & df.score.notna()]
print('\nnear-high days with score:', len(near), near.index[0].date())
g = near.groupby(pd.cut(near.score, [0, 40, 50, 60, 70, 75, 80, 85, 100]))
print(g.agg(n=('fmin63','size'), fmin=('fmin63','mean'), p11=('fmin63', lambda x: (x<=-11).mean()), p8=('fmin63', lambda x: (x<=-8).mean()), f30=('f30','mean')).round(2).to_string())
