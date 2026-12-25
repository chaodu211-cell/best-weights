"""G1–G3 读数；挑选诊断（252 种切法）；换场地诊断。"""
import itertools
from lab import *
import sig
L = Lab(); b = L.base; D, E = L.D, L.E
P = pickle.load(open(ROB + '/work/r2_members.pkl', 'rb'))
g = np.array(P['g']); ret = P['ret']; fl = np.unpackbits(P['fl'], axis=1)[:, :P['n']].astype(bool)
close = pd.Series(D.PQ, pd.DatetimeIndex(D.dates)); tp = [t for t in sig.tops(close) if t >= pd.Timestamp('2007-01-03')]
sel = E.exeter(full=True)['sel']; q = dict(core2.BASE, band=.10, scale=.85)
S = {}; com = {}
for k in ('G1', 'G2', 'G3'):
    xe, ee, xr, er, n = P['acc'][k]
    nE, tE, *_ = E.nav(core2.BASE, xe / n, sel, ee); nR, tR, *_ = E.nav(q, xr / n * .85, sel, er)
    r = dict(E=L.metrics(nE), R=L.metrics(nR)); S[k] = r; com[k] = (nE, nR)
    print(row({'G1': 'G1 三柱委员会', 'G2': 'G2 原五项委员会', 'G3': 'G3 全体委员会'}[k], r, b), stage1(r, b), n, '个成员')
    sh = lambda z: z.mean(-1) / z.std(-1) * np.sqrt(252)
    m = ret[g == k]
    print('    成员单独跑的夏普 中位 E %.3f R %.3f；现行在其中的名次 E %.1f%% R %.1f%%' % (np.median(sh(m[:, 0])), np.median(sh(m[:, 1])), (sh(m[:, 0]) < sh(ret[-1, 0])).mean() * 100, (sh(m[:, 1]) < sh(ret[-1, 1])).mean() * 100))
pickle.dump(dict(S=S, com=com), open(ROB + '/work/r2_com.pkl', 'wb'))
# —— 挑选 ——
sh = lambda z: z.mean(-1) / z.std(-1) * np.sqrt(252)
T = ret.shape[2]; blk = np.array_split(np.arange(T), 10)
cr = np.stack([np.stack([np.r_[0, np.diff(np.log(com[k][s]))] for s in (0, 1)]) for k in ('G1', 'G2', 'G3')])
pools = {'原五项随机权重（200）': g == 'G2', '18 项随机子集（1000）': (g == 'G3') | (g == 'X'), '三柱 72': g == 'G1'}
def moments(z):                         # 每块的 n、和、平方和
    return np.stack([[z[..., i].sum(-1), (z[..., i] ** 2).sum(-1)] for i in blk], -1), np.array([len(i) for i in blk])
def sharpe_of(mo, nb_, idx_):
    n = nb_[list(idx_)].sum(); s1 = mo[0][..., list(idx_)].sum(-1); s2 = mo[1][..., list(idx_)].sum(-1)
    mu = s1 / n; return mu / np.sqrt(s2 / n - mu ** 2) * np.sqrt(252)
splits = list(itertools.combinations(range(10), 5))
mc, nb_ = moments(cr); m0, _ = moments(ret[-1])
for s, nm in enumerate(['Exeter', 'River']):
    for pn, msk in pools.items():
        mo, _ = moments(ret[msk][:, s]); rk, best, med, cg, c0 = [], [], [], [], []
        for tr in splits:
            te = tuple(set(range(10)) - set(tr)); a = sharpe_of(mo, nb_, tr); z = sharpe_of(mo, nb_, te)
            i = int(np.argmax(a)); rk.append((z < z[i]).mean()); best.append(z[i]); med.append(np.median(z))
            cg.append(sharpe_of(mc[:, :, s], nb_, te)); c0.append(sharpe_of(m0[:, s], nb_, te))
        cg = np.array(cg); best = np.array(best); med = np.array(med)
        print(f"{nm:7s} {pn}: 挑出来的在另一半排名 平均 {np.mean(rk):.2f}（跌到后一半的占 {np.mean(np.array(rk) < .5):.0%}） 夏普 挑出的 {best.mean():.3f} 中位配方 {med.mean():.3f} 委员会 G1/G2/G3 {np.round(cg.mean(0), 3)} 现行 {np.mean(c0):.3f} | 委员会赢挑出的占比 {np.round((cg > best[:, None]).mean(0), 2)}")
# —— 换场地 ——
print('换场地：红点亮后空仓 30 天（晚 1 天成交），其余时间满仓 1 倍')
px = {'QQQ': D.PQ, 'SOXX': D.PX}
import paths
for t in ('SPY', 'IWM', 'RSP'):
    d = pd.read_csv(f'{ROB}/dl/yahoo/{t}.csv', index_col=0, parse_dates=True)['adj']; px[t] = d.reindex(pd.DatetimeIndex(D.dates)).ffill().values
def flat(f, days=30):
    c = np.cumsum(np.pad(f, ((0, 0), (1, 0))), axis=1); n = f.shape[1]; lo = np.maximum(0, np.arange(n) - days + 1)
    return (c[:, 1:] - c[:, lo]) > 0
F = flat(fl)
pos = 1.0 - np.concatenate([np.zeros((len(F), 2)), F[:, :-2]], axis=1)       # t 日信号 → t+1 收盘成交 → t+2 日收益
a, z = L.a, L.b + 1
X = {}
for t, p in px.items():
    r = np.r_[0, np.diff(np.log(p))][a:z]; u = pos[:, a:z] * r
    s_ = sh(u); w = -((1 - pos[:, a:z]) * r).sum(1)          # 躲掉的对数收益（正 = 躲对了）
    X[t] = (s_, w)
    pop = (g != '现行') & (g != 'G2'); p5 = g == 'G2'
    print(f"  {t:5s} 一直拿着 {sh(r):.3f} | 现行 {s_[-1]:.3f} 躲掉 {w[-1]*100:+.0f} | 18 项随机 中位 {np.median(s_[pop]):.3f} 躲掉中位 {np.median(w[pop])*100:+.0f} 现行名次 {(s_[pop] < s_[-1]).mean():.0%} | 原五项随机权重 中位 {np.median(s_[p5]):.3f} 名次 {(s_[p5] < s_[-1]).mean():.0%} | 三柱 中位 {np.median(s_[g=='G1']):.3f} 名次 {(s_[g=='G1'] < s_[-1]).mean():.0%}")
from scipy.stats import spearmanr
print('配方在 QQQ 场地上的夏普 与 两套策略夏普 的名次相关：', np.round([spearmanr(X['QQQ'][0][:-1], sh(ret[:-1, s]))[0] for s in (0, 1)], 2))
