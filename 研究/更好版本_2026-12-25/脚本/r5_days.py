"""主场优势（事后）：两套策略的「红点后空仓 30 天」是照现行红点定的。给每个红点改法换空仓天数，看有没有哪个因此翻身。"""
from lab import *
L = Lab(); D = L.D; DAYS = (15, 20, 24, 30, 36, 45, 60)
T = {'现行': L.T0, **{'加' + CN[k]: L.temp(dict(W0, **{k: 2.0})) for k in NEW}}
for nm, c in (('原五项', PIL_OLD), ('补新因子', PIL_NEW)):
    for h, cn in (('avg', '平均'), ('geo', '几何平均'), ('min', '最小')): T[f'三柱{nm}·{cn}'] = L.pillars(*c, h)
T['事后 1/4/3/3/0'] = L.temp(dict(zip(OLD, map(float, json.load(open(ROB + '/work/rep.json'))))))
b = L.base; o = []
for k, t in T.items():
    e, R = L.reds(t); v = {d: L.run(e, R, p=dict(red_days=d, red_ad_days=d)) for d in DAYS}
    m = {d: np.mean([v[d][s]['all'][2] - b[s]['all'][2] for s in 'ER']) for d in DAYS}
    g = [d for d in DAYS if all(stage1(v[d], b)) and not (k == '现行' and d == 30)]
    print(f"{k:14s} 两套平均夏普差（对现行 30 天） " + ' '.join(f'{d}天{m[d]:+.3f}' for d in DAYS) + ('   过第一关：' + '、'.join(f'{d} 天' for d in g) if g else ''))
