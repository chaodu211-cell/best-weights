"""B11 读数：各分项边际贡献、选出的组合、现行版在随机子集里的位置、前后两段名次相关。"""
from lab import *
from scipy.stats import spearmanr
KEYS = OLD + NEW
z = np.load(ROB + '/work/b11.npz'); M, Y = z['M'], z['Y']
# Y 列：E/R × all/A/B × cagr/mdd/sharpe
col = {(s, e, i): a * 9 + b * 3 + i for a, s in enumerate('ER') for b, e in enumerate(('all', 'A', 'B')) for i in range(3)}
Sh = lambda s, e: Y[:, col[(s, e, 2)]]
print('子集', len(M), ' 夏普中位 E %.3f R %.3f' % (np.median(Sh('E', 'all')), np.median(Sh('R', 'all'))))
L = Lab(); b = L.base
for s in 'ER':
    for e in ('all', 'A', 'B'):
        print(s, e, '随机子集夏普 5/50/95 分位', np.round(np.percentile(Sh(s, e), [5, 50, 95]), 3), '现行', round(b[s][e][2], 3), '现行超过的比例 %.3f' % (Sh(s, e) < b[s][e][2]).mean())
print('前后两段夏普名次相关 E %.3f R %.3f' % (spearmanr(Sh('E', 'A'), Sh('E', 'B'))[0], spearmanr(Sh('R', 'A'), Sh('R', 'B'))[0]))
print('前段最好的 5%% 子集在后段的平均名次分位 E %.2f R %.2f；反过来 E %.2f R %.2f' % tuple(
    (np.argsort(np.argsort(Sh(s, y))) / len(M))[Sh(s, x) >= np.quantile(Sh(s, x), .95)].mean() for x, y in (('A', 'B'), ('B', 'A')) for s in 'ER'))
eff = {}
for i, k in enumerate(KEYS):
    m = M[:, i]
    eff[k] = [Sh(s, e)[m].mean() - Sh(s, e)[~m].mean() for s in 'ER' for e in ('A', 'B')]
t = pd.DataFrame(eff, index=['E前', 'E后', 'R前', 'R后']).T
t['都为正'] = (t > 0).all(axis=1)
t.index = [CN[k] for k in KEYS]
print(t.round(4).to_string())
pick = [k for k in KEYS if all(v > 0 for v in eff[k])]
print('选出', [CN[k] for k in pick])
if len(pick) >= 2:
    r = L.evaluate(L.temp({k: 1.0 for k in pick})); print(row('B11 全组合筛选', r, b), stage1(r, b))
