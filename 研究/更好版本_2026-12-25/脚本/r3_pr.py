"""公平比较：现行配方调严门槛 vs 一致度调严，同样的亮灯段数下抓顶和误报。"""
from lab import *
import sig
L = Lab(); b = L.base; D = L.D; idx = pd.DatetimeIndex(D.dates); close = pd.Series(D.PQ, idx)
tp = [t for t in sig.tops(close) if t >= pd.Timestamp('2007-01-03')]
P = pickle.load(open(ROB + '/work/r2_members.pkl', 'rb')); g = np.array(P['g']); fl = np.unpackbits(P['fl'], axis=1)[:, :D.n].astype(bool)
v = fl[g == 'G2'].mean(0) * 100
def show(nm, f):
    f = f.copy(); f[:L.a] = False; s = sig.report(f, close, tp); print(f"  {nm:26s} 段{s['段']:3d} 天{s['天']:4d} 抓{s['抓到']:2d}/14 误报{s['误报']:2d}（{s['误报']/max(1,s['段']):.0%}） 30日{s['f30']:+.1f}%")
print('现行配方，只挪门槛分位（实心和空心一起挪）')
for q in (95, 96, 97.02, 97.5, 98, 98.5, 99, 99.3):
    f = L.up(red_flags(L.T0, 1260, q, 3) | red_flags(L.T0, 756, q, 3)); show(f'分位 {q}', f)
print('现行配方，只用实心 / 只用空心'); show('实心', L.up(red_flags(L.T0, 1260, U0['red_q'], 3))); show('空心', L.up(red_flags(L.T0, 756, U0['red_q'], 3)))
print('现行配方，连亮天数'); 
for k in (3, 4, 5, 6, 8): show(f'连 {k} 日', L.up(red_flags(L.T0, 1260, U0['red_q'], k) | red_flags(L.T0, 756, U0['red_q'], k)))
print('一致度（200 组权重里亮灯的比例）')
for t in (10, 20, 30, 40, 50, 60, 70, 80, 90): show(f'≥ {t}%', v >= t)
print('现行红点 且 一致度')
for t in (30, 40, 50, 60, 70, 80): show(f'且 ≥ {t}%', fl[-1] & (v >= t))
