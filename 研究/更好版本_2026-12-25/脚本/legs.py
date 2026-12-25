"""新因子的原始读数（不换分位）→ work/legs.pkl。只用 t 日收盘已知的数据；成分股只数当天在册的。"""
from paths import ROB, UP
import sys, os, json, glob, pickle, io
B = ROB + '/work/bw'
sys.path.insert(0, B); os.chdir(B)
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
import engine as E, members as MB

DL = ROB + '/dl/'
P = pickle.load(open(ROB + '/work/bw_full.pkl', 'rb'))
idx = P['rawdf'].index
L = {}

def cboe(name):
    d = pd.read_csv(f'{DL}cboeidx/{name}.csv')
    d.columns = [c.strip().upper() for c in d.columns]
    s = pd.Series(pd.to_numeric(d['CLOSE'] if 'CLOSE' in d else d.iloc[:, 1], errors='coerce').values, pd.to_datetime(d['DATE']))
    return s[~s.index.duplicated()].sort_index()

def fit(s, lim=5):
    """对到交易日上；缺的日子最多沿用 5 天"""
    s = s[~s.index.duplicated()].sort_index().dropna()
    return s.reindex(idx.union(s.index)).ffill(limit=lim).reindex(idx)

# —— 认沽认购比（个股期权）——
def rd(f):
    t = open(DL + 'cboe/' + f, encoding='latin1').read().splitlines()
    i = next(k for k, l in enumerate(t) if l[:1].isdigit())
    d = pd.read_csv(io.StringIO('\n'.join(t[i:])), header=None)
    d[0] = pd.to_datetime(d[0]); return d.set_index(0)
def ratios():
    a, b = rd('a_equitypcarchive.csv'), rd('a_equitypc.csv')
    eq = pd.concat([a[2] / a[1], b[2] / b[1]]); eq = eq[~eq.index.duplicated(keep='last')]
    a, b = rd('a_totalpcarchive.csv'), rd('a_totalpc.csv')
    o = rd('a_pcratioarchive.csv')[1].astype(float)
    to = pd.concat([o, a[2] / a[1], b[2] / b[1]]); to = to[~to.index.duplicated(keep='last')]
    je, jt = {}, {}
    for f in glob.glob(DL + 'cboe/json/*.json'):
        day = pd.Timestamp(os.path.basename(f)[:10])
        try:
            j = json.load(open(f))
        except Exception:
            continue
        v = {x['name']: x for x in j.get('EQUITY OPTIONS', [])}
        if 'VOLUME' in v and v['VOLUME']['call']:
            je[day] = v['VOLUME']['put'] / v['VOLUME']['call']
        v = {x['name']: x for x in j.get('SUM OF ALL PRODUCTS', [])}
        if 'VOLUME' in v and v['VOLUME']['call']:
            jt[day] = v['VOLUME']['put'] / v['VOLUME']['call']
    eq = pd.concat([eq, pd.Series(je)]); to = pd.concat([to, pd.Series(jt)])
    return eq[~eq.index.duplicated()].sort_index(), to[~to.index.duplicated()].sort_index()
eq, to = ratios()
eq, to = eq[(eq > .1) & (eq < 3)], to[(to > .1) & (to < 4)]
print('P/C 个股', eq.index[0].date(), eq.index[-1].date(), len(eq), ' 全部', to.index[0].date(), to.index[-1].date(), len(to))
L['pc_d'] = fit(eq); L['pc'] = L['pc_d'].rolling(10, min_periods=8).mean()
pd.to_pickle(dict(eq=eq, to=to), ROB + '/work/pc_long.pkl')

# —— VIX 期货升水 ——
import vx
c = vx.curve([str(d.date()) for d in idx], k=7)
c.index = idx
L['vx1'], L['vx4'] = c[1], c[4]
h = pd.read_csv(UP + '/best-weights/vix_term_history.csv', index_col=0, parse_dates=True)['S41'].reindex(idx)
v4 = c[4].fillna((c[3] + c[5]) / 2)     # 2013-03-20~05-17 的 7 月合约文件缺前半段，用前后两月的平均补
s41 = (v4 - c[1]).fillna(h)
print('S41 与仓库最大差', float((c[4] - c[1] - h).abs().max()))
L['s41'] = s41
L['ts'] = (s41 / c[1]).ffill(limit=5)

L['cor'] = fit(cboe('COR3M')); L['cor1m'] = fit(cboe('COR1M'))
L['skew'] = fit(cboe('SKEW'))
vix = P['vix']; L['vix'] = vix
q = P['qqq']; spy = P['spy']
qc, sc = q['close'].reindex(idx), spy['close'].reindex(idx)
L['rv'] = sc.pct_change().rolling(21).std() * np.sqrt(252) * 100
bb = pd.read_csv(UP + '/ccc-spread/data/bb_oas.csv', index_col=0, parse_dates=True).iloc[:, 0]
L['crd'] = fit(bb).shift(1)
L['svc'] = qc.pct_change().rolling(21).corr(vix.diff())
# 乖离用更长的历史算 200 日线
yq = pd.read_csv(DL + 'yahoo/QQQ.csv', index_col=0, parse_dates=True)
a = yq['adj']; L['ext'] = (a / a.rolling(200).mean() - 1).reindex(idx) * 100
r = a.pct_change()
L['dst'] = ((r <= -0.002) & (yq['volume'] > yq['volume'].shift(1))).rolling(25).sum().reindex(idx)

# —— 成分股 ——
SEC = E.SECTORS
led = MB.load()
stocks = {}
for s in led:
    d = E.load(s)
    if d is not None:
        stocks[s] = d
px = pd.DataFrame({t: d['close'] for t, d in stocks.items()}).reindex(idx)
dv = pd.DataFrame({t: d['rawclose'] * d['volume'] for t, d in stocks.items()}).reindex(idx)
mem = pd.DataFrame({t: MB.active(led, t, idx) for t in px}, index=idx)
print('成分股', px.shape, '在册中位', int(mem.sum(axis=1).median()))
ret = px.pct_change(fill_method=None)
ok = mem & px.notna() & (dv > 0)
V = dv.where(ok)
tot = V.sum(axis=1)
def top_share(x, frac=0.10):
    """在册且有读数的成分股里 x 最大的前 frac：占篮子成交额 %"""
    z = x.where(ok); n = z.notna().sum(axis=1)
    k = np.ceil(frac * n)
    rk = z.rank(axis=1, ascending=False, method='first')
    pick = rk.le(k, axis=0)
    s = V.where(pick).sum(axis=1) / tot * 100
    return s.where(n >= 100), pick
L['mom'], _ = top_share(px / px.shift(63) - 1)
L['hiv'], _ = top_share(ret.rolling(63, min_periods=60).std())
# 赢家抱团：过去 126 日涨幅前 10%，超额日收益 63 日两两平均相关
eqw = ret.where(mem).mean(axis=1)
ex = ret.sub(eqw, axis=0)
_, win = top_share(px / px.shift(126) - 1)
W = win.values; X = ex.values; com = np.full(len(idx), np.nan)
for t in range(130, len(idx)):
    j = np.flatnonzero(W[t])
    if len(j) < 15: continue
    Z = X[t-62:t+1][:, j]
    Z = Z[np.isfinite(Z).mean(axis=1) > .5]
    g = np.isfinite(Z).all(axis=0); Z = Z[:, g]
    if Z.shape[1] < 15: continue
    Z = (Z - Z.mean(0)) / Z.std(0)
    n = Z.shape[1]
    com[t] = (Z.mean(1).var() * n - 1) / (n - 1)
L['com'] = pd.Series(com, idx)
SEMI = 'NVDA AMD INTC TXN QCOM AVGO MU AMAT LRCX KLAC ADI MCHP NXPI ON MPWR SWKS QRVO TER XLNX LLTC MXIM BRCM ALTR NSM LSI NVLS MRVL COHR SNDK WDC STX'.split()
SEMI = [s for s in SEMI[:27] if s in V]
print('半导体股', SEMI)
L['semi'] = V[SEMI].sum(axis=1) / tot * 100
L = {k: pd.Series(v, idx).astype(float) for k, v in L.items()}
pickle.dump(L, open(ROB + '/work/legs.pkl', 'wb'))
for k, v in L.items():
    f = v.first_valid_index()
    print(f"{k:6s} 起 {f.date()} 缺 {int(v[f:].isna().sum()):4d}  中位 {v.median():9.3f}  最新 {v.dropna().iloc[-1]:9.3f}")
