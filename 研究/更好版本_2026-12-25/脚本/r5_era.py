"""红点的日期整体错开，分段看真实日期占不占优（事后补查）。

r2_shift 的对照偏向真实日期：红点优先级 99，高过蓝点 95 和 GFSI 底 94，错开的红点会落进恐慌里、把底部加仓挤掉。
真实红点从来不会这样：亮灯日 VIX 都在 25 以下，离上一个蓝点、vix反转、GFSI 底都有 17 个交易日以上。
所以另跑一遍「只在平静日子里错开」：先把不满足这两条的日子抽掉，再在剩下的日子里循环挪。这样只检验平静的时候挑得准不准。
范围三种：全期（至少挪 252 天）、只在前段内部、只在训练窗内部（至少挪 126 天）。
最后不用两套策略：1 倍指数，亮灯后空仓 30 天，同样错开。
"""
import sys
from multiprocessing import Pool
from lab import *

IDX = ('QQQ', 'SOXX', 'SPY', 'IWM', 'RSP')
_ = {}


def init():
    L = Lab()
    e, R = L.reds(L.T0)
    D, t = L.D, np.arange(L.D.n)
    vix = np.full(D.n, np.nan)
    vix[L.ok] = L.raw['vix'][L.j[L.ok]]
    bottom = D.S['blue'] | D.S['tri'] | D.S['gfsi']
    calm = (vix < 25) & (t - np.maximum.accumulate(np.where(bottom, t, -10**6)) >= 17)
    red = (e[0] | e[1]) & (t >= L.a - 1)
    assert not (red & ~calm).any()
    seg = dict(all=(L.a - 1, L.b + 1), A=(L.a - 1, L.a + L.cut), B=(L.a + L.cut, L.b + 1))
    days = {(c, k): t[a:b][calm[a:b] if c else slice(None)] for c in (False, True) for k, (a, b) in seg.items()}
    _.update(L=L, e=e, R=R, seg=seg, days=days)


def roll(v, d, k):
    """d：参加错开的日子。k = 0 是真实日期；其余时候 d 以外、同一段里的红点（River 有几条在平静日外）去掉"""
    if k == 0:
        return v
    w = v.copy()
    w[d[0]:d[-1] + 1] = False
    w[d] = np.roll(v[d], k)
    return w


def job(x):
    c, era, k = x
    L, g = _['L'], _['days'][c, era]
    r = L.run(tuple(roll(v, g, k) for v in _['e']), [tuple(roll(v, g, k) for v in y) for y in _['R']])
    return c, era, k, r['E'][era][2], r['R'][era][2], r['E'][era][1], r['R'][era][1]


def flat(f):
    """亮灯后空仓 30 天，晚一天成交"""
    c = np.cumsum(np.r_[0, f])
    lo = np.maximum(0, np.arange(len(f)) - 29)
    return np.r_[False, False, ((c[1:] - c[lo]) > 0)[:-2]]


if __name__ == '__main__':
    N, P = int(sys.argv[1]), int(sys.argv[2])
    init()
    L, seg = _['L'], _['seg']
    rng = np.random.default_rng([20261225, 51])
    gap = dict(all=252, A=126, B=126)
    ks = {x: rng.choice(np.arange(gap[x[1]], len(d) - gap[x[1]]), N, replace=False).tolist() for x, d in _['days'].items()}
    print('平静日', {nm: f"{len(_['days'][True, k])}/{len(_['days'][False, k])}" for k, nm in dict(all='全期', A='前段', B='训练窗').items()})
    todo = [(*x, k) for x in ks for k in [0] + ks[x]]
    with Pool(P, init) as p:
        res = p.map(job, todo, chunksize=10)
    n0 = L.run(tuple(np.zeros_like(v) for v in _['e']), [tuple(np.zeros_like(v) for v in y) for y in _['R']])
    nm = dict(all='全期', A='前段', B='训练窗')
    for c in (False, True):
        print('只在平静日子里错开（公平）' if c else '在全部日子里错开（偏向真实日期）')
        for era in seg:
            z = np.array([r[3:] for r in res if r[0] == c and r[1] == era])
            for j, s in enumerate(('Exeter', 'River')):
                x, y, o = z[0, j], z[1:, j], n0['ER'[j]][era][2]
                print(f"   {nm[era]} {s:6s} 没有红点 {o:.3f}  真实 {x - o:+.3f}  错开 中位 {np.median(y) - o:+.3f} 95% {np.quantile(y, .95) - o:+.3f}  p = {(1 + (y >= x).sum()) / (1 + N):.4f}   回撤 真实 {z[0, j + 2]:.1%} 错开中位 {np.median(z[1:, j + 2]):.1%}")
    D = L.D
    e = _['e'][0] | _['e'][1]
    px = {'QQQ': D.PQ, 'SOXX': D.PX}
    for t in IDX[2:]:
        px[t] = pd.read_csv(f'{ROB}/dl/yahoo/{t}.csv', index_col=0, parse_dates=True)['adj'].reindex(pd.DatetimeIndex(D.dates)).ffill().values
    sh = lambda x: x.mean() / x.std() * np.sqrt(252)
    for c, era in ks:
        g = seg[era]
        if era == 'all':
            print('只看指数，亮灯后空仓 30 天，' + ('只在平静日子里错开' if c else '在全部日子里错开'))
        m = slice(max(g[0], L.a), g[1])
        ret = np.array([np.r_[0, np.diff(np.log(px[t]))][m] for t in IDX])
        S = np.array([[sh(r * ~flat(roll(e, _['days'][c, era], k))[m]) for r in ret] for k in [0] + ks[c, era]])
        S = np.c_[S, S.mean(1)]
        h = np.array([sh(r) for r in ret])
        h = np.r_[h, h.mean()]
        for j, t in enumerate((*IDX, '五个平均')):
            y = S[1:, j]
            print(f"   {nm[era]} {t:5s} 一直拿着 {h[j]:.3f}  真实 {S[0, j]:.3f}  错开 中位 {np.median(y):.3f} 95% {np.quantile(y, .95):.3f}  p = {(1 + (y >= S[0, j]).sum()) / (1 + N):.4f}")
    # 每一段的好处靠哪几次：把其中一次去掉（两套一起），这一段的好处还剩多少
    import sig
    red = _['e'][0] | _['e'][1]
    for x in _['R']:
        red = red | x[0] | x[1]
    red = red & (np.arange(D.n) >= L.a - 1)
    print('两套合起来的红点，逐次去掉以后这一段还剩多少好处（Exeter / River）')
    for era in 'AB':
        o = [n0[s][era][2] for s in 'ER']
        full = [L.base[s][era][2] - o[i] for i, s in enumerate('ER')]
        out = []
        for g in sig.segments(red, 30):
            if not seg[era][0] <= g[0] < seg[era][1]:
                continue
            cut = lambda v: np.where((np.arange(D.n) >= g[0]) & (np.arange(D.n) <= g[-1]), False, v)
            r = L.run(tuple(cut(v) for v in _['e']), [tuple(cut(v) for v in y) for y in _['R']])
            out.append((str(D.dates[g[0]]), [r[s][era][2] - o[i] for i, s in enumerate('ER')]))
        print(f"   {nm[era]} 全部 {full[0]:+.3f} / {full[1]:+.3f}：" + '，'.join(f'去掉 {d} {a:+.3f} / {b:+.3f}' for d, (a, b) in out))
    # 好处从哪来：红点优先级降到 92.5，不许它平掉蓝点（95）、vix反转（99）、GFSI 底（94）的仓位，只能管常态和 CCC 那些日子
    core2.PRI['red'] = core2.PRI['red_ad'] = 92.5
    r = L.run(_['e'], _['R'])
    print('不许红点平掉底部的仓位，还剩多少好处：' + '，'.join(f"{nm[k]} {r['E'][k][2] - n0['E'][k][2]:+.3f} / {r['R'][k][2] - n0['R'][k][2]:+.3f}" for k in ('all', 'A', 'B')) + f"；最大回撤 {r['E']['all'][1]:.1%} / {r['R']['all'][1]:.1%}")
