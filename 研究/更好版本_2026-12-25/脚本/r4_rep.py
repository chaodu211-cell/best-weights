"""高地中心那组权重（事后）：分块、逐段、换门槛、换窗口、换场地、压力。"""
import itertools, sys
from lab import *
import sig
z = np.load(ROB + '/work/r4_grid.npz'); W, G = z['W'].astype(float), z['G']; L = Lab(); b = L.base; D = L.D
c = {(s, e, i): a * 15 + k * 3 + i for a, s in enumerate('ER') for k, e in enumerate(('all', 'A', 'B', 'H1', 'H2')) for i in range(3)}
d = lambda s, e: G[:, c[(s, e, 2)]] - b[s][e][2]
ok = np.all([d(s, e) >= 0 for s in 'ER' for e in 'AB'], 0) & ((d('E', 'all') + d('R', 'all')) / 2 >= .03) & np.all([G[:, c[(s, 'all', 1)]] >= b[s]['all'][1] - .035 for s in 'ER'], 0)
P = W / W.sum(1, keepdims=True); mu = P[ok].mean(0); i = int(np.argmin(np.abs(P - mu).sum(1) + np.where(W.sum(1) > 12, 9, 0))); rep = tuple(W[i])
print('过关 %d 个的平均占比' % ok.sum(), np.round(mu, 3), '→ 取', '/'.join(str(int(x)) for x in rep))
json.dump([int(x) for x in rep], open(ROB + '/work/rep.json', 'w'))
w = dict(zip(OLD, rep)); T1, T0 = L.temp(w), L.T0
e1, R1 = L.reds(T1); e0, R0 = L.reds(T0)
r1, r0 = L.run(e1, R1, full=True), L.run(e0, R0, full=True); print(row('中心', r1, b), stage1(r1, b)); print('  按 2016-10-21 分半', {s: [round(r1[s][h][2] - b[s][h][2], 3) for h in ('H1', 'H2')] for s in 'ER'})
# (a) 十块
lr = lambda r, k: np.r_[0, np.diff(np.log(r[k]['nav']))]
dt = pd.DatetimeIndex(D.dates[L.a:L.b+1])
for k, nm in (('x', 'Exeter'), ('y', 'River')):
    q = lr(r1, k) - lr(r0, k); bl = np.array_split(np.arange(len(q)), 10); print(f'  {nm} 十块对数收益差（点）', [f'{dt[i_[0]].year}:{q[i_].sum()*100:+.0f}' for i_ in bl], '赢', sum(q[i_].sum() > 0 for i_ in bl))
# (b) 逐段：两边目标不同的连续区间（间隔 ≤ 5 天并一起）
q = (lr(r1, 'x'), lr(r1, 'y')); q0 = (lr(r0, 'x'), lr(r0, 'y'))
f = (e1[0] | e1[1]) != (e0[0] | e0[1]); f[:L.a] = False; seg = sig.segments(f, 30); out = []
for s in seg:
    lo, hi = s[0] - L.a, min(s[-1] + 45, D.n - 1) - L.a; g = [(q[j][lo:hi+1] - q0[j][lo:hi+1]).sum() * 100 for j in (0, 1)]; out.append((str(dt[lo].date()), str(dt[min(hi, len(dt)-1)].date()), int((e1[0]|e1[1])[s[0]:s[-1]+1].sum()), int((e0[0]|e0[1])[s[0]:s[-1]+1].sum()), *g))
t = pd.DataFrame(out, columns=['起', '止', '新亮', '旧亮', 'E点', 'R点']); print(t.round(1).to_string())
tot = t[['E点', 'R点']].sum().values; print('  合计', tot.round(1), '去掉各自最好的两段', [round(tot[j] - np.sort(t.iloc[:, 4+j])[-2:].sum(), 1) for j in (0, 1)])
# (c) 换门槛：Exeter 27 组单门槛；River 各套在自己的参数上挪
fl = lambda T, win, q_, p: L.up(red_flags(T, win, q_, p)); zz = np.zeros(D.n, bool); X = []
for dq, fw, dp in itertools.product((-1., 0., 1.), (.75, 1., 1.25), (-1, 0, 1)):
    v = []
    for T in (T1, T0):
        g = lambda q_, win, p: fl(T, int(win * fw), min(99.5, q_ + dq), max(1, int(p) + dp))
        E_ = (g(U0['red_q'], U0['red_win'], 3), g(U0['redad_q'], U0['redad_win'], 3)); R_ = [(g(u['red_q'], u['red_win'], u['red_persist']), g(u['redad_q'], u['redad_win'], u['red_persist'])) for u in SETS]
        v.append(L.run(E_, R_))
    X.append([v[0][s][e][2] - v[1][s][e][2] for s in 'ER' for e in ('all', 'A', 'B')])
X = np.array(X); print('27 组门槛下 新 − 旧 的夏普差：中位', dict(zip(['E全', 'E前', 'E后', 'R全', 'R前', 'R后'], np.round(np.median(X, 0), 3))), '为正的比例', np.round((X > 0).mean(0), 2))
