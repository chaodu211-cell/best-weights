# -*- coding: utf-8 -*-
"""背离段逐段结果 + 「背离后首次跌破 50 日线」作为确认的效果（只读）。"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import pandas as pd, numpy as np
import evalx as X, alt_engine as A, engine as E

df = pd.read_pickle(os.path.join(HERE, '_explore2.pkl'))
q = df['qqq']; cal = q.index
tops = [p for p, _ in A.drawdown_tops(E.load("QQQ")["close"])]
near = (df.q_dd >= -2) & df.q_hi.notna()
flag = ((((df.cscore >= 80) & near).rolling(3).sum()) == 3)
ma50 = q.rolling(50).mean()
live = pd.read_csv(os.path.join(HERE, '红点_线上页面_2026-12-17.csv'), index_col=0, parse_dates=True)
red = ((live['实心红点'] + live['空心红点']) > 0).reindex(cal).fillna(False)
eps = X.episodes(flag)
rows = []
for a, b in eps:
    t0, t1 = cal[a], cal[b]
    hi_i = a + int(np.argmax(q.values[a:b + 1]))
    after = q.values[a: min(len(q), b + 64)]
    dd = after.min() / q.values[hi_i] - 1 if len(after) else np.nan
    f30 = q.values[a + 30] / q.values[a] - 1 if a + 30 < len(q) else np.nan
    # 确认：首日起至末日后 63 日内，第一次收盘 < MA50
    conf = None
    for j in range(a, min(len(q), b + 64)):
        if q.values[j] < ma50.values[j]:
            conf = j; break
    c63 = (q.values[conf + 63] / q.values[conf] - 1) if conf is not None and conf + 63 < len(q) else np.nan
    cmin = (q.values[conf: conf + 64].min() / q.values[conf] - 1) if conf is not None else np.nan
    hit = [t for t in tops if a - 5 <= cal.get_loc(t) <= b + 63]
    rows.append(dict(首日=t0.date(), 末日=t1.date(), 天数=int(flag.iloc[a:b + 1].sum()),
                     段内最高到之后最低=round(dd * 100, 1), 首日后30日=round(f30 * 100, 1) if np.isfinite(f30) else None,
                     下跌顶=hit[0].date() if hit else '', 红点同段=bool(red.iloc[max(0, a - 30): b + 6].any()),
                     确认日=cal[conf].date() if conf is not None else '', 确认后63日=round(c63 * 100, 1) if np.isfinite(c63) else None,
                     确认后63日最低=round(cmin * 100, 1) if np.isfinite(cmin) else None))
R = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(R.to_string(index=False))
print('\n段内最高到之后最低 ≤ −8%:', (R['段内最高到之后最低'] <= -8).sum(), '/', len(R), '  ≤ −11%:', (R['段内最高到之后最低'] <= -11).sum())
c = R.dropna(subset=['确认后63日'])
print('确认事件', len(c), '确认后63日均值', round(c['确认后63日'].mean(), 2), '最低均值', round(c['确认后63日最低'].mean(), 2), '再跌>8%:', (c['确认后63日最低'] <= -8).sum())
R.to_csv(os.path.join(HERE, '_episodes_tmp.csv'), index=False)
