"""一致度能不能当天就用：首日读数、前 3 个亮灯日内最高、和更简单的量比；换投票人；置换检验。"""
from lab import *
import sig
from itertools import combinations
L = Lab(); b = L.base; D = L.D; idx = pd.DatetimeIndex(D.dates); c = D.PQ; n = D.n
P = pickle.load(open(ROB + '/work/r2_members.pkl', 'rb')); g = np.array(P['g']); fl = np.unpackbits(P['fl'], axis=1)[:, :n].astype(bool)
V = {'原五项 200': fl[g == 'G2'].mean(0) * 100, '18 项 1000': fl[(g == 'G3') | (g == 'X')].mean(0) * 100, '三柱 72': fl[g == 'G1'].mean(0) * 100}
cur = fl[-1].copy(); cur[:L.a] = False
# 温度超出门槛多少（实心、空心取较松的那个）
def margin(T, win, q):
    t3 = rmin(T, 3); th = quants(np.r_[np.nan, t3[:-1]], win, 504, np.array([q / 100]))[0]; x = np.full(n, np.nan); d = t3 - th; x[L.ok] = d[L.j[L.ok]]; return x
mg = np.fmax(margin(L.T0, U0['red_win'], U0['red_q']), margin(L.T0, U0['redad_win'], U0['redad_q']))
t3 = np.full(n, np.nan); t3[L.ok] = rmin(L.T0, 3)[L.j[L.ok]]
seg = sig.segments(cur); rows = []
for s in seg:
    z = c[s[0]:min(n, s[-1]+64)]; dd = (z / np.maximum.accumulate(z) - 1).min()
    w = c[s[0]:min(n, s[0]+64)]; d63 = (w / np.maximum.accumulate(w) - 1).min()
    rows.append(dict(段首=str(idx[s[0]].date()), 天=len(s), 首日=V['原五项 200'][s[0]], 段内最高=V['原五项 200'][s].max(), 首日18项=V['18 项 1000'][s[0]], 首日三柱=V['三柱 72'][s[0]],
        超出=mg[s[0]], 温度=t3[s[0]], 超出最高=np.nanmax(mg[s]), 深=dd * 100, 误报=dd > -.08, 深63=d63 * 100))
t = pd.DataFrame(rows); print(t.round(1).to_string())
def auc(x, y):                                   # y=True 为真警报
    a, z = x[y], x[~y]; return np.mean([(i > j) + .5 * (i == j) for i in a for j in z])
y = ~t['误报'].values
print('分辨真假警报的 AUC（0.5 = 瞎猜），括号里是 18 段置换 p：')
rng = np.random.default_rng(1)
for k in ['首日', '段内最高', '首日18项', '首日三柱', '超出', '温度', '超出最高', '天']:
    x = t[k].values.astype(float); a0 = auc(x, y); q = np.array([auc(x, rng.permutation(y)) for _ in range(4000)])
    print(f'   {k:8s} {a0:.2f}（p={(1 + (q >= a0).sum()) / 4001:.3f}）')
pd.to_pickle(t, ROB + '/work/r3_vote.pkl')
