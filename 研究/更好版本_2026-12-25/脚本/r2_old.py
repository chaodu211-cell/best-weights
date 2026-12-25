"""没用过的十年：拥挤 ext + 杠杆 pc（全部期权）+ 麻木（VIX / rv / skew / svc 各一），等权，门槛与现行相同。
纳指 100：亮灯后空仓 30 天（晚 1 天成交）。1998-10 起（5 年窗至少 504 天）到 2006-12；同样配方在 2007 年以后对照。"""
from lab import *
DL = ROB + '/dl/'
y = lambda s: pd.read_csv(f'{DL}yahoo/{s}.csv', index_col=0, parse_dates=True)
def cb(n):
    d = pd.read_csv(f'{DL}cboeidx/{n}.csv'); d.columns = [c.strip().upper() for c in d.columns]
    return pd.Series(pd.to_numeric(d['CLOSE'] if 'CLOSE' in d else d.iloc[:, 1], errors='coerce').values, pd.to_datetime(d['DATE'])).sort_index()
ndx = y('NDX'); px = (ndx['adj'] if 'adj' in ndx else ndx['close']); px = px[px > 0]; px = px['1990':'2026-12-24']; idx = px.index
spy = y('SPY')['adj'].reindex(idx).ffill(); spx = y('SPX'); spx = (spx['adj'] if 'adj' in spx else spx['close']).reindex(idx).ffill()
vix = cb('VIX').reindex(idx).ffill(limit=5); skew = cb('SKEW'); skew = skew[~skew.index.duplicated()].reindex(idx).ffill(limit=5)
to = pd.read_pickle(ROB + '/work/pc_long.pkl')['to']; pc = to.reindex(idx).ffill(limit=5).rolling(10, min_periods=8).mean()
p = lambda s, sg: (lambda v: v if sg > 0 else 100 - v)(pct_gap(np.asarray(s, float), 252, 227))
v = vix.values
leg = dict(ext=p(px / px.rolling(200).mean() - 1, 1), pc=p(pc, -1), rv=p(spx.pct_change().rolling(21).std(), -1), skew=p(skew, 1),
           svc=p(px.pct_change().rolling(21).corr(vix.diff()), 1),
           vix=100 - np.clip(np.where(v <= 20, (v - 10) / 10 * 50, 50 + (v - 20) / 20 * 50), 0, 100))
print('NDX 起', idx[0].date(), 'pc 起', pc.first_valid_index().date())
r = np.r_[0, np.diff(np.log(px.values))]
sh = lambda z: z.mean() / z.std() * np.sqrt(252)
def flat(f):
    c = np.cumsum(np.r_[0, f]); n = len(f); lo = np.maximum(0, np.arange(n) - 29); w = (c[1:] - c[lo]) > 0
    return np.r_[False, False, w[:-2]]
rng = np.random.default_rng(3)
from sig import segments
def test(F, a, z, nm):
    ps = 1 - np.mean([flat(f) for f in F], 0); u = (ps * r)[a:z]; hold = sh(r[a:z]); w = 1 - ps[a:z]
    n = z - a; q = []
    for s in rng.integers(63, n - 63, 2000):
        q.append(sh(np.roll(ps[a:z], s) * r[a:z]))
    q = np.array(q); cut = (w * r[a:z]).sum()
    print(f"  {nm:14s} 空仓占 {w.mean():.0%} 段数 {np.mean([len(segments(f[a:z])) for f in F]):.0f} 一直拿着 {hold:.3f} 用红点 {sh(u):.3f} 错开中位 {np.median(q):.3f} p={(1 + (q >= sh(u)).sum()) / 2001:.3f} 躲掉的对数收益 {-cut * 100:+.0f}")
for nm, a, z in [('1998-10~2006-12', idx.searchsorted(pd.Timestamp('1998-10-01')), idx.searchsorted(pd.Timestamp('2007-01-03'))),
                 ('2007-01~2026-12', idx.searchsorted(pd.Timestamp('2007-01-03')), len(idx))]:
    print(nm); Fs = []
    for k in ('vix', 'rv', 'skew', 'svc'):
        T = (leg['ext'] + leg['pc'] + leg[k]) / 3
        f = red_flags(T, 1260, U0['red_q'], 3) | red_flags(T, 756, U0['redad_q'], 3); Fs.append(f)
        test([f], a, z, '麻木=' + k)
        s = segments(f[a:z]); print('      段首', [str(idx[a + x[0]].date()) for x in s][:14])
    test(Fs, a, z, '四个取平均')
