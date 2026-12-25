"""把 31 + 5 个候选汇成一张表 → work/table.pkl（fig_scatter.py、r5_export.py 用）。
T：策略成绩；S：红点类候选「当预警看」的读数（多份取平均的，过半数亮才算亮）。"""
from lab import *
import sig
W = ROB + '/work/'; rd = lambda f: pickle.load(open(W + f, 'rb'))
a, bm, bs, c, r2, g = rd('a_red.pkl'), rd('b_mech.pkl'), rd('b_sig.pkl'), rd('c_right.pkl'), rd('r2_com.pkl'), rd('r2_tri_nl.pkl'); L = Lab(); T, S = {}, {'现行': a['现行'][1]}
close = pd.Series(L.D.PQ, pd.DatetimeIndex(L.D.dates)); tp = [t for t in sig.tops(close) if t >= pd.Timestamp('2007-01-03')]
for k in NEW: T['A ' + CN[k]], S['A ' + CN[k]] = a['A_' + k]
for i, n in enumerate(['三柱旧·平均', '三柱旧·几何', '三柱旧·最小', '三柱新·平均', '三柱新·几何', '三柱新·最小']): T[f'B{i+1} {n}'], S[f'B{i+1} {n}'] = a[f'B{i+1}']
for k, n in [('B7', '门槛取平均'), ('B8', '冷下来才回来'), ('B9', '又热又掉队'), ('B10', '逐年重训')]: T[k + ' ' + n], S[k + ' ' + n] = bm[k], bs[k]
T11 = L.temp({k: 1.0 for k in ['top2', 'lev', 'vix', 'share', 'pc', 'ts', 'cor', 'mom', 'hiv', 'ext']}); e, _ = L.reds(T11)      # b11_read.py 选出的 10 个
T['B11 全组合筛选'], S['B11 全组合筛选'] = L.evaluate(T11), sig.report(e[0] | e[1], close, tp)
for k, n in [('C1', '蓝点或GFSI底'), ('C2', 'VIX到过30'), ('C3', '再倒挂就收'), ('C4', '站上10日线'), ('D1', '蓝点加认沽认购比'), ('D2', '蓝点加VIX期货升水'), ('D3', '蓝点加隐含相关')]: T[k + ' ' + n] = c[k]
P = rd('r2_members.pkl'); gg = np.array(P['g']); fl = np.unpackbits(P['fl'], axis=1)[:, :P['n']].astype(bool)
for k, n in [('G1', '三柱委员会'), ('G2', '原五项委员会'), ('G3', '全体委员会')]: T[k + ' ' + n], S[k + ' ' + n] = r2['S'][k], sig.report(fl[gg == k].mean(0) >= .5, close, tp)
T['G4 vix反转委员会'] = g['G4']; T['G5 净流动性'], S['G5 净流动性'] = g['G5'], g['sigG5']
pickle.dump(dict(T=T, S=S, base=L.base), open(W + 'table.pkl', 'wb'))
for k in sorted(T, key=lambda k: -sum(T[k][s]['all'][2] - L.base[s]['all'][2] for s in 'ER')):
    s = S.get(k); print(row(k, T[k], L.base), '不过' + ''.join('123'[i] for i, x in enumerate(stage1(T[k], L.base)) if not x), f"| 段{s['段']} 天{s['天']} 抓{s['抓到']}/{s['顶']} 误报{s['误报']} 30日{s['f30']:+.1f}%" if s else '')
