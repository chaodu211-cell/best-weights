"""A 组：现行 1/2/3/2/1 各加一个新因子（权重 2）。B1–B6：三根柱子。"""
from lab import *
import sig
L = Lab(); b = L.base
close = pd.Series(L.D.PQ, pd.DatetimeIndex(L.D.dates)); tp = [t for t in sig.tops(close) if t >= pd.Timestamp('2007-01-03')]
print('下跌顶', [str(t.date()) for t in tp])
def show(name, T):
    r = L.evaluate(T); c = stage1(r, b); e, R = L.reds(T)
    s = sig.report(e[0] | e[1], close, tp)
    print(row(name, r, b), '|', '过' if all(c) else '不过' + ''.join('123'[i] for i in range(3) if not c[i]), f"| 段{s['段']} 天{s['天']} 抓{s['抓到']}/{s['顶']} 误报{s['误报']} 30日{s['f30']:+.1f}%")
    return r, s
out = {}
out['现行'] = show('现行', L.T0)
for k in NEW:
    out['A_' + k] = show('A ' + CN[k], L.temp(dict(W0, **{k: 2.0})))
for i, (nm, cols) in enumerate([('旧', PIL_OLD), ('新', PIL_NEW)]):
    for j, (h, cn) in enumerate([('avg', '平均'), ('geo', '几何'), ('min', '最小')]):
        out[f'B{i*3+j+1}'] = show(f'B{i*3+j+1} 三柱{nm}{cn}', L.pillars(*cols, h))
pickle.dump({k: v for k, v in out.items()}, open(ROB + '/work/a_red.pkl', 'wb'))
