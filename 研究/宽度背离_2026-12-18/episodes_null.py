# -*- coding: utf-8 -*-
"""逐段结果的随机对照（只读）。
① 段的结果 = 段内最高收盘 → 段首日至段末后 63 个交易日内最低收盘的跌幅。
   对照：每一段换成「纳指在高位」的随机一天起、同样跨度的一段（结果须已完整），算同样的结果；20 段一组，抽 10000 组。
② 段首日之后 63 日内最低收盘、30 日与 63 日收益。对照：从结果完整的纳指高位日里无放回随机抽同样个数，10000 次。
   另按 2007~2016、2017~2026 分开（对照只从同一时代抽）。
p = 随机不比实际差的比例（段数：随机 ≥ 实际；跌幅与收益：随机 ≤ 实际）。种子 20261218。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import numpy as np, pandas as pd
import evalx as X

df = pd.read_pickle(os.path.join(HERE, '_explore2.pkl'))
q = df['qqq'].to_numpy(); cal = df.index; n = len(q)
near = ((df.q_dd >= -2) & df.q_hi.notna()).to_numpy()
flag = ((pd.Series((df.cscore >= 80).to_numpy() & near, index=cal)).rolling(3).sum() == 3)
eps = X.episodes(flag)
DRAWS, SEED = 10000, 20261218


def seg_out(a, b):
    return q[a:min(n, b + 64)].min() / q[a:b + 1].max() - 1


real = np.array([seg_out(a, b) for a, b in eps])
spans = np.array([b - a for a, b in eps])
rng = np.random.default_rng(SEED)
starts = {s: np.flatnonzero(near & (np.arange(n) + s + 63 < n)) for s in set(spans)}
sims = np.array([[seg_out(st, st + s) for st, s in ((rng.choice(starts[s]), s) for s in spans)] for _ in range(DRAWS)])
print(f"① 段的结果（{len(eps)} 段）")
for cut in (.11, .08):
    k_real, k_sim = int((real <= -cut).sum()), (sims <= -cut).sum(axis=1)
    print(f"  跌 ≥{cut:.0%}：实际 {k_real} 段，随机平均 {k_sim.mean():.2f} 段，p = {(k_sim >= k_real).mean():.3f}")
print(f"  平均：实际 {real.mean() * 100:.2f}%，随机 {sims.mean() * 100:.2f}%，p = {(sims.mean(axis=1) <= real.mean()).mean():.3f}")

lo63 = pd.concat([pd.Series(q).shift(-k) for k in range(1, 64)], axis=1).min(axis=1, skipna=False).to_numpy() / q - 1
f30 = pd.Series(q).shift(-30).to_numpy() / q - 1
f63 = pd.Series(q).shift(-63).to_numpy() / q - 1
ok = near & np.isfinite(lo63) & np.isfinite(f63)


def first_day(lo_year, hi_year, label):
    yrs = cal.year
    firsts = np.array([a for a, _ in eps if ok[a] and lo_year <= yrs[a] <= hi_year])
    pool = np.flatnonzero(ok & (yrs >= lo_year) & (yrs <= hi_year))
    r = np.random.default_rng(SEED)
    idx = np.array([r.choice(pool, len(firsts), replace=False) for _ in range(DRAWS)])
    out = [f"{label}：{len(firsts)} 段（纳指高位日 {len(pool)} 天）"]
    for name, v in (("63日内最低", lo63), ("30日收益", f30), ("63日收益", f63)):
        m, s = v[firsts].mean(), v[idx].mean(axis=1)
        out.append(f"{name} 实际 {m * 100:+.2f}% 随机 {s.mean() * 100:+.2f}%（p = {(s <= m).mean():.3f}）")
    print("  " + "；".join(out))


print("② 段首日之后（结果已完整的段）")
first_day(2007, 2026, "全部")
first_day(2007, 2016, "2007~2016")
first_day(2017, 2026, "2017~2026")
