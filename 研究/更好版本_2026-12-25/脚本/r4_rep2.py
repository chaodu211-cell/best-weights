"""高地中心 1/4/3/3/0：换场地、换分位窗口、压力、把改动最赚的几段还原成现行红点。"""
from lab import *
import sig
L = Lab(); b = L.base; D = L.D; rep = json.load(open(ROB + '/work/rep.json')); w = dict(zip(OLD, map(float, rep))); T1, T0 = L.temp(w), L.T0
e1, R1 = L.reds(T1); e0, R0 = L.reds(T0); n = D.n; a, zz = L.a, L.b + 1
sh = lambda z: z.mean() / z.std() * np.sqrt(252)
def flat(f):
    c = np.cumsum(np.r_[0, f]); lo = np.maximum(0, np.arange(n) - 29); return np.r_[False, False, ((c[1:] - c[lo]) > 0)[:-2]]
px = {'QQQ': D.PQ, 'SOXX': D.PX}
for t in ('SPY', 'IWM', 'RSP'): px[t] = pd.read_csv(f'{ROB}/dl/yahoo/{t}.csv', index_col=0, parse_dates=True)['adj'].reindex(pd.DatetimeIndex(D.dates)).ffill().values
print('换场地（1 倍指数，亮灯空仓 30 天）夏普 旧 → 新，括号前段 / 后段的差')
for t, p in px.items():
    r = np.r_[0, np.diff(np.log(p))][a:zz]; u = [(~flat(e[0] | e[1]))[a:zz] * r for e in (e0, e1)]; print(f"   {t:5s} {sh(u[0]):.3f} → {sh(u[1]):.3f}（{sh(u[1][:L.cut]) - sh(u[0][:L.cut]):+.3f} / {sh(u[1][L.cut:]) - sh(u[0][L.cut:]):+.3f}）")
close = pd.Series(D.PQ, pd.DatetimeIndex(D.dates)); tp = [t for t in sig.tops(close) if t >= pd.Timestamp('2007-01-03')]
for nm, e in (('旧', e0), ('新', e1)):
    s = sig.report((e[0] | e[1]) & (np.arange(n) >= a), close, tp); print(f"   {nm} 段{s['段']} 天{s['天']} 抓{s['抓到']}/{s['顶']} 误报{s['误报']} 30日{s['f30']:+.1f}%", s['名单'])
print('换分位窗口（五项的 252 日换成别的，VIX 不变）')
for N in (126, 189, 200, 300, 378, 504):
    u = dict(U0, red_pctwin=N); L.M.red_temp(u); lg = {k: np.asarray(v, float) for k, v in L.M.comp.items()}
    def tt(ww): s = sum(ww.values()); return sum(lg[k] * v for k, v in ww.items() if v) / s
    q1, q0 = L.evaluate(tt(w)), L.evaluate(tt(W0)); print(f"   {N} 日：旧 {q0['E']['all'][2]:.3f}/{q0['R']['all'][2]:.3f} → 新 {q1['E']['all'][2]:.3f}/{q1['R']['all'][2]:.3f}   差 E {q1['E']['all'][2]-q0['E']['all'][2]:+.3f}（{q1['E']['A'][2]-q0['E']['A'][2]:+.3f}/{q1['E']['B'][2]-q0['E']['B'][2]:+.3f}） R {q1['R']['all'][2]-q0['R']['all'][2]:+.3f}（{q1['R']['A'][2]-q0['R']['A'][2]:+.3f}/{q1['R']['B'][2]-q0['R']['B'][2]:+.3f}）")
L.M.red_temp(U0)
print('压力')
for nm, p in [('晚一天', dict(delay=1)), ('晚一天+双倍成本', dict(delay=1, cost_mult=2)), ('空仓 24 天', dict(red_days=24, red_ad_days=24)), ('空仓 36 天', dict(red_days=36, red_ad_days=36))]:
    q1, q0 = L.run(e1, R1, p=p), L.run(e0, R0, p=p); print(f"   {nm}: 差 E {q1['E']['all'][2]-q0['E']['all'][2]:+.3f} R {q1['R']['all'][2]-q0['R']['all'][2]:+.3f}  回撤 新 {q1['E']['all'][1]*100:.1f}/{q1['R']['all'][1]*100:.1f} 旧 {q0['E']['all'][1]*100:.1f}/{q0['R']['all'][1]*100:.1f}")
# 去掉改动里最好的 k 段（把那几段还原成旧红点）
diff = ((e1[0] | e1[1]) != (e0[0] | e0[1])); diff[:a] = False
for m in range(16): diff |= ((R1[m][0] | R1[m][1]) != (R0[m][0] | R0[m][1])) & (np.arange(n) >= a)
seg = sig.segments(diff, 30); print('改动的段数（两套合并）', len(seg))
def undo(v1, v0, ss):
    x = v1.copy()
    for s in ss: x[s[0]:s[-1]+1] = v0[s[0]:s[-1]+1]
    return x
def ev(ss):
    r = L.run(tuple(undo(e1[k], e0[k], ss) for k in (0, 1)), [tuple(undo(R1[m][k], R0[m][k], ss) for k in (0, 1)) for m in range(16)]); return np.array([r[s]['all'][2] - b[s]['all'][2] for s in 'ER'])
full = ev([]); one = np.array([full - ev([s]) for s in seg]); dt = pd.DatetimeIndex(D.dates)
print('每段值多少夏普（E / R）', [(str(dt[s[0]].date()), round(o[0], 3), round(o[1], 3)) for s, o in zip(seg, one)])
for k in (1, 2, 3):
    o = np.argsort(-one.mean(1))[:k]; print(f'   还原最好的 {k} 段后：E/R 夏普差', np.round(ev([seg[i] for i in o]), 3), [str(dt[seg[i][0]].date()) for i in o])
