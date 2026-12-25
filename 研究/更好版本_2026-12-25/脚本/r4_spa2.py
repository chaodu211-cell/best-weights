import itertools, json
from paths import ROB
import numpy as np, pandas as pd
from core2 import Data
from scipy.stats import spearmanr
D = Data(); dt = pd.DatetimeIndex(D.dates[D.start:]); R = np.load(ROB + '/work/r4_ret.npy').astype(float); W = np.load(ROB + '/work/r4_grid.npz')['W']; N, _, T = R.shape
P = W / W.sum(1, keepdims=True); i0 = int(np.argmin(np.abs(P - np.array([1, 2, 3, 2, 1]) / 9).sum(1))); rep = np.array(json.load(open(ROB + '/work/rep.json'))); i1 = int(np.argmin(np.abs(P - rep / rep.sum()).sum(1)))
Z = R / R.std(2, keepdims=True); d = (Z - Z[i0]).mean(1); ann = np.sqrt(252)                 # 同波动日收益差，两套平均 ≈ 日夏普差
obs = d.mean(1) * ann; print('现行', W[i0], ' 中心', W[i1], f'夏普差 {obs[i1]:+.3f}  网格最高 {obs.max():+.3f} {W[obs.argmax()]}')
rng = np.random.default_rng(7); B = 3000
for bl in (21, 63, 126):
    C = np.zeros((B, T), np.float32)
    for b in range(B):
        st = rng.random(T) < 1 / bl; st[0] = True; s = rng.integers(0, T, T); k = np.flatnonzero(st); g = np.cumsum(st) - 1; ix = (s[k][g] + np.arange(T) - k[g]) % T
        C[b] = np.bincount(ix, minlength=T)
    raw = (C @ d.T.astype(np.float32)) / T * ann; m = raw - obs                                # 去掉中心后的重抽样
    print(f'  平均块长 {bl:3d} 天：网格最好的那组 校正后 p = {(m.max(1) >= obs.max()).mean():.3f}；中心 校正后 p = {(m.max(1) >= obs[i1]).mean():.3f}，不校正 p = {(m[:, i1] >= obs[i1]).mean():.3f}')
    # 同一件事的 Hansen 版（除以各自的标准误，明显更差的配方不参与抬高门槛）：对「差配方拖累检验」更公平
    se = raw.std(0); ok = se > 1e-6; t = np.where(ok, obs / np.where(ok, se, 1), -9); keep = t >= -np.sqrt(2 * np.log(np.log(T)))
    M = ((raw - np.where(keep, obs, 0))[:, ok] / se[ok]).max(1)
    print(f'     Hansen 版：最好的 t = {t.max():.2f} {W[t.argmax()]} 校正后 p = {(M >= t.max()).mean():.3f}；中心 t = {t[i1]:.2f} 校正后 p = {(M >= t[i1]).mean():.3f}')
sh = lambda x: x.mean(-1) / x.std(-1) * ann
bk = np.array_split(np.arange(T), 10); S1 = np.stack([R[..., i].sum(-1) for i in bk], -1); S2 = np.stack([(R[..., i] ** 2).sum(-1) for i in bk], -1); nb_ = np.array([len(i) for i in bk])
def sp(ix): n = nb_[ix].sum(); a = S1[..., ix].sum(-1) / n; return (a / np.sqrt(S2[..., ix].sum(-1) / n - a * a) * ann).mean(1)
o = []
for tr in itertools.combinations(range(10), 5):
    tr = list(tr); te = [x for x in range(10) if x not in tr]; a, z = sp(tr), sp(te); k = np.argsort(-a)
    o.append((z[k[0]] - z[i0], z[k[:50]].mean() - z[i0], z[i1] - z[i0], (z < z[k[0]]).mean(), spearmanr(a, z)[0], np.median(z) - z[i0]))
o = np.array(o); print('252 种对半：挑出的第 1 名 − 现行 %+.3f（赢 %.0f%%），前 50 名平均 − 现行 %+.3f（赢 %.0f%%），中位配方 − 现行 %+.3f；第 1 名在另一半的名次 %.2f；两半名次相关 %.2f' % (o[:, 0].mean(), (o[:, 0] > 0).mean() * 100, o[:, 1].mean(), (o[:, 1] > 0).mean() * 100, o[:, 5].mean(), o[:, 3].mean(), o[:, 4].mean()))
# 逐年向前：每年初用此前全部历史挑两套平均夏普最高的，用一年
yr = dt.year.values; pick = {}; S = np.zeros((2, T)); 
for y in range(2012, 2027):
    te = yr == y; tr = np.arange(T) < np.flatnonzero(te)[0]; k = int(np.argmax(sh(R[:, :, tr]).mean(1))); pick[y] = '/'.join(map(str, W[k])); S[:, te] = R[k][:, te]
m = yr >= 2012; print('逐年向前挑：', pick)
for nm, x in (('逐年挑最好的', S), ('现行', R[i0]), ('中心', R[i1]), ('网格中位', None)):
    print('  ', nm, np.round(np.median(sh(R[:, :, m]), 0) if x is None else sh(x[:, m]), 3))
