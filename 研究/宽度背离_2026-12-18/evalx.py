# -*- coding: utf-8 -*-
"""逐事件评估工具：事件合并、抓顶、误报、前瞻收益、循环平移检验。只读。"""
import numpy as np, pandas as pd

PRE, POST, GAP, FWD = 30, 5, 30, 30


def episodes(flag, gap=GAP):
    f = flag.fillna(False).astype(bool).values
    idx = np.flatnonzero(f)
    eps = []
    for p in idx:
        if eps and p - eps[-1][1] <= gap:
            eps[-1][1] = p
        else:
            eps.append([p, p])
    return eps


def caught(flag, tops, cal):
    f = flag.reindex(cal).fillna(False).astype(bool).values
    out = []
    for t in tops:
        i = cal.get_loc(t)
        w = f[max(0, i - PRE): i + POST + 1]
        first = np.flatnonzero(w)
        out.append(None if not len(first) else (max(0, i - PRE) + first[0]) - i)   # 首次亮灯相对顶的交易日（负=提前）
    return out


def shift_p(flag, tops, cal, start=None):
    f = flag.reindex(cal).fillna(False).astype(bool)
    if start is not None:
        f = f.loc[start:]
    span = f.index
    fv = f.values
    wins = []
    for t in tops:
        if t < span[0]:
            continue
        i = span.get_loc(t)
        wins.append((max(0, i - PRE), i + POST + 1))
    c = lambda x: sum(bool(x[a:b].any()) for a, b in wins)
    real = c(fv)
    sims = np.array([c(np.roll(fv, k)) for k in range(1, len(span))])
    return real, float(sims.mean()), float((sims >= real).mean()), len(wins)


def report(flag, q, tops, name, start=None, verbose=True):
    cal = q.index
    flag = flag.reindex(cal).fillna(False).astype(bool)
    if start is not None:
        flag = flag & (cal >= pd.Timestamp(start))
    fwdmin = pd.concat([q.shift(-k) for k in range(1, 64)], axis=1).min(axis=1) / q - 1
    f30 = q.shift(-FWD) / q - 1
    eps = episodes(flag)
    tops_in = [t for t in tops if start is None or t >= pd.Timestamp(start)]
    lead = caught(flag, tops_in, cal)
    rows = []
    top_set = {cal.get_loc(t): t for t in tops}
    for a, b in eps:
        # 事件之后 63 日内是否出现了下跌顶（顶在 [a-30, b+5] 之内或之后 63 日内）
        hit = [t for i, t in top_set.items() if a - POST <= i <= b + PRE + 33]
        rows.append(dict(start=cal[a].date(), end=cal[b].date(), days=int(flag.iloc[a:b + 1].sum()),
                         fmin63=round(fwdmin.iloc[a] * 100, 1), f30=round(f30.iloc[a] * 100, 1) if pd.notna(f30.iloc[a]) else None,
                         top=hit[0].date() if hit else None))
    ev = pd.DataFrame(rows)
    base = f30.loc[flag.index[flag.index >= (pd.Timestamp(start) if start else flag.index[0])]].dropna()
    fl = f30[flag].dropna()
    res = dict(name=name, days=int(flag.sum()), eps=len(eps), caught=sum(x is not None for x in lead), ntops=len(tops_in),
               lead=[x for x in lead], f30_flag=round(fl.mean() * 100, 2) if len(fl) else None, f30_base=round(base.mean() * 100, 2),
               neg=round((fl < 0).mean() * 100, 0) if len(fl) else None,
               ep_hit=int(sum(1 for r in rows if r['top'])), ep_dd8=int(sum(1 for r in rows if r['fmin63'] <= -8)))
    if verbose:
        print(f"\n=== {name}: {res['days']} 天 / {res['eps']} 段；抓顶 {res['caught']}/{res['ntops']}；之后30日 {res['f30_flag']}%（基准 {res['f30_base']}%，{res['neg']}% 为负）；"
              f"段后63日内见下跌顶 {res['ep_hit']}/{res['eps']}，63日最深≤−8% {res['ep_dd8']}/{res['eps']}")
        print('  顶的首次亮灯（相对顶的交易日）：', {t.date().isoformat(): l for t, l in zip(tops_in, lead)})
        if len(ev):
            print(ev.to_string(index=False))
    return res, ev
