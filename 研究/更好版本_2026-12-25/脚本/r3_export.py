from lab import *
L = Lab(); D = L.D; M = L.M; n = L.n; dts = D.dates.astype(str)
ds = lambda v: [str(x) for x in dts[v]]
out = {}
def red(nm, T):
    e, R = L.reds(T); r = L.run(e, R); out[nm] = dict(kind='red', E=[ds(e[0]), ds(e[1])], R=[[ds(a), ds(b)] for a, b in R], want=[r['E']['all'], r['R']['all']])
red('现行', L.T0); red('B6', L.pillars(*PIL_NEW, 'min')); red('A 追涨资金', L.temp(dict(W0, mom=2.0)))
gf = np.zeros(n, bool); pos = {str(d.date()): i for i, d in enumerate(L.idx)}
for k in list(D.raw['gfsi']['events']) + list(D.raw['gfsi'].get('restarts', {})):
    if k in pos: gf[pos[k]] = True
fl = lambda ev: (lambda z: (z.__setitem__(ev, True), L.up(z))[1])(np.zeros(n, bool))
us = [dict(U0, **{k: v for k, v in s.items() if k in U0}) for s in SETS]
tE = fl(B.release(M.blue(U0)[0] | gf, M.s41, 3, 126)); tR = [fl(B.release(M.blue(u)[0] | gf, M.s41, 3, 126)) for u in us]
e, R = L.reds(L.T0); r = L.run(e, R, extra=dict(tri=tE), extraR=[dict(tri=x) for x in tR])
out['C1'] = dict(kind='tri', E=ds(tE), R=[ds(x) for x in tR], red=out['现行'], want=[r['E']['all'], r['R']['all']])
json.dump(out, open(ROB + '/work/r3_export.json', 'w'), default=float)
