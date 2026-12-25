"""把线上页面的 ERP 分位与折扣填进 bw_full.pkl，再与冻结面板逐日比五类信号。"""
from paths import ROB, REPO
import json, pickle, numpy as np, pandas as pd
import core2
P = pickle.load(open(ROB + '/work/bw_full.pkl', 'rb'))
L = json.load(open(ROB + '/dl/bw_live.json')); S = L['series']; li = pd.DatetimeIndex(S['dates'])
idx = P['rawdf'].index
g = lambda k: pd.Series(S[k], li, dtype=float).reindex(idx)
P['rawdf']['_erp_pct'] = 100 - g('erp_rank')
P['rawdf']['_erp_w'] = g('erp_w')
pickle.dump(P, open(ROB + '/work/bw_full.pkl', 'wb'))
import ups_bw as B
D = core2.Data()
M = B.BW(); M.set_s41(B.s41_repo())
Z = M.to_panel(D, B.U0)
r = (np.arange(D.n) >= D.start - 1) & (np.arange(D.n) <= D.sig_end)
for k in Z:
    d = np.flatnonzero((Z[k] != D.S[k]) & r)
    print(k, '面板', int(D.S[k][r].sum()), '重算', int(Z[k][r].sum()), '不同', len(d), [(str(D.dates[i]), bool(Z[k][i])) for i in d[:14]])
E = core2.Engine(D)
f = lambda m: {k: round(float(m[k]), 4) for k in ['cagr', 'mdd', 'sharpe']}
print('用重算信号跑 Exeter', f(E.exeter(S=Z)), ' 面板', f(E.exeter()))
# River：16 套用重算
sets = json.load(open(REPO + '/public/river-sets.json'))
sets = sets['sets']
R = []
for m, u in enumerate(sets):
    uu = dict(B.U0); uu.update({k: v for k, v in u.items() if k in uu})
    z = M.to_panel(D, uu)
    R.append(z)
    for k in z:
        d = np.flatnonzero((z[k] != D.R[m][k]) & r)
        if len(d) and m < 16:
            print('River', m, k, '面板', int(D.R[m][k][r].sum()), '重算', int(z[k][r].sum()), '不同', len(d))
print('用重算信号跑 River', f(E.river(R=R)), ' 面板', f(E.river()))
