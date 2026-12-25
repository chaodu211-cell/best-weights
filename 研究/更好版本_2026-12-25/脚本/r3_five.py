"""原五项各自的分量：去掉一项、只留一项、权重和夏普的关系（分两段）。"""
from lab import *
import sig
L = Lab(); b = L.base; D = L.D
close = pd.Series(D.PQ, pd.DatetimeIndex(D.dates)); tp = [t for t in sig.tops(close) if t >= pd.Timestamp('2007-01-03')]
def go(nm, w):
    T = L.temp(w); r = L.evaluate(T); e, _ = L.reds(T); s = sig.report(e[0] | e[1], close, tp)
    print(row(nm, r, b), f"| 段{s['段']} 天{s['天']} 抓{s['抓到']}/{s['顶']} 误报{s['误报']} 30日{s['f30']:+.1f}%")
for k in OLD: go('去掉 ' + CN[k], {a: v for a, v in W0.items() if a != k})
for k in OLD: go('只留 ' + CN[k], {k: 1.0})
go('五项等权', {k: 1.0 for k in OLD})
P = pickle.load(open(ROB + '/work/r2_members.pkl', 'rb')); g = np.array(P['g']); m = g == 'G2'
X = np.array([[w[k] for k in OLD] for w, x in zip(P['w'], m) if x]); ret = P['ret'][m]
sh = lambda z: z.mean(-1) / z.std(-1) * np.sqrt(252)
from scipy.stats import spearmanr
print('原五项 200 组随机权重：各项权重和夏普的名次相关')
for nm, sl in [('前', slice(0, L.cut)), ('后', slice(L.cut, None)), ('全期', slice(None))]:
    print('  ', nm, {CN[k]: tuple(round(spearmanr(X[:, i], sh(ret[:, s, sl]))[0], 2) for s in (0, 1)) for i, k in enumerate(OLD)})
print('   前后两段名次相关', [round(spearmanr(sh(ret[:, s, :L.cut]), sh(ret[:, s, L.cut:]))[0], 2) for s in (0, 1)])
q = np.percentile(sh(ret[:, 0]), [5, 25, 50, 75, 95]), np.percentile(sh(ret[:, 1]), [5, 25, 50, 75, 95])
print('   夏普（对数口径）5/25/50/75/95', np.round(q, 3).tolist(), '现行', np.round(sh(P['ret'][-1]), 3))
