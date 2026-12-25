"""候选评估的公共部分：分项 → 温度 → 红点 → 两套策略，分时段成绩与逐段贡献。"""
from paths import ROB, REPO
import json, pickle, numpy as np, pandas as pd, numba as nb
import core2, ups_bw as B
from core2 import Data, Engine, stats
from ups_bw import rpct, rquant, rmin, U0

SETS = json.load(open(REPO + '/public/river-sets.json'))['sets']
ERA = np.datetime64('2017-10-18')
HALF = np.datetime64('2016-10-21')
OLD = ['narrow', 'top2', 'lev', 'vix', 'share']
W0 = dict(narrow=1.0, top2=2.0, lev=3.0, vix=2.0, share=1.0)
NEW = ['pc', 'ts', 'cor', 'rv', 'crd', 'skew', 'svc', 'mom', 'hiv', 'ext', 'com', 'dst', 'semi']
PIL_OLD = (['narrow', 'top2', 'share'], ['lev'], ['vix'])
PIL_NEW = (['narrow', 'top2', 'share', 'mom', 'com', 'semi'], ['lev', 'pc', 'hiv'], ['vix', 'ts', 'cor', 'crd'])
SIGN = dict(pc=-1, ts=1, cor=-1, rv=-1, crd=-1, skew=1, svc=1, mom=1, hiv=1, ext=1, com=1, dst=1, semi=1)
CN = dict(pc='认沽认购比', ts='VIX期货升水', cor='隐含相关', rv='实际波动', crd='信用利差', skew='尾部偏度', svc='股涨波动也涨',
          mom='追涨资金占比', hiv='高波动股成交占比', ext='价格乖离', com='赢家抱团', dst='派发日', semi='半导体成交占比',
          narrow='市值跑赢等权', top2='TOP2行业', lev='杠杆ETF', vix='VIX绝对刻度', share='前10%个股')


@nb.njit(cache=True)
def pct_gap(x, n, minp):
    """滚动分位，允许窗口内有缺（至少 minp 个读数）；当日缺则缺。口径同 rpct"""
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        c = x[i]
        if np.isnan(c):
            continue
        a = e = m = 0
        for k in range(max(0, i - n + 1), i + 1):
            v = x[k]
            if np.isnan(v):
                continue
            m += 1
            if v < c:
                a += 1
            elif v == c:
                e += 1
        if m >= minp and i >= n - 1:
            out[i] = (a + 0.5 * e) / m * 100
    return out


@nb.njit(cache=True)
def quants(x, n, minp, qs):
    """滚动窗口一次给出多个分位"""
    out = np.full((len(qs), len(x)), np.nan)
    buf = np.empty(n + 1)
    m = 0
    for i in range(len(x)):
        if i >= n and not np.isnan(x[i - n]):
            k = np.searchsorted(buf[:m], x[i - n])
            for z in range(k, m - 1):
                buf[z] = buf[z + 1]
            m -= 1
        if not np.isnan(x[i]):
            k = np.searchsorted(buf[:m], x[i])
            for z in range(m, k, -1):
                buf[z] = buf[z - 1]
            buf[k] = x[i]
            m += 1
        if m >= minp and m > 0:
            for a in range(len(qs)):
                h = qs[a] * (m - 1)
                l = int(np.floor(h))
                u = min(l + 1, m - 1)
                out[a, i] = buf[l] + (buf[u] - buf[l]) * (h - l)
    return out


def red_flags(T, win, q, persist, minp=504):
    t3 = rmin(T, int(persist))
    p = np.r_[np.nan, t3[:-1]]
    th = quants(p, int(win), min(minp, int(win)), np.array([q / 100.0]))[0]
    with np.errstate(invalid='ignore'):
        return t3 > th


class Lab:
    def __init__(s, pctwin=252):
        s.D = Data()
        s.E = Engine(s.D)
        s.M = B.BW()
        s.M.set_s41(B.s41_repo())
        s.idx = s.M.idx
        s.n = len(s.idx)
        s.raw = {k: np.asarray(v, float) for k, v in pickle.load(open(ROB + '/work/legs.pkl', 'rb')).items()}
        s.T0 = s.M.red_temp(U0)
        s.leg = {k: np.asarray(v, float) for k, v in s.M.comp.items()}
        for k in NEW:
            s.leg[k] = s.pct(s.raw[k], SIGN[k], pctwin)
        j = s.idx.get_indexer(pd.DatetimeIndex(s.D.dates))
        s.j = j
        s.ok = j >= 0
        s.a = s.D.start
        s.b = s.D.n - 1
        d = s.D.dates
        s.cut = int(np.searchsorted(d, ERA)) - s.a
        s.half = int(np.searchsorted(d, HALF)) - s.a
        # River：除红点外沿用冻结的 16 套
        s.base = s.evaluate(s.T0)

    def pct(s, x, sign=1, win=252):
        v = pct_gap(np.asarray(x, float), win, int(win * 0.9))
        return v if sign > 0 else 100 - v

    def up(s, v):
        z = np.zeros(s.D.n, bool)
        z[s.ok] = v[s.j[s.ok]]
        return z

    def temp(s, w, legs=None):
        """加权平均；某项缺读数的日子按其余项的权重归一（旧五项缺则缺）"""
        L = legs or s.leg
        num = np.zeros(s.n)
        den = np.zeros(s.n)
        for k, a in w.items():
            v = L[k]
            m = ~np.isnan(v)
            num[m] += a * v[m]
            den[m] += a
        with np.errstate(invalid='ignore', divide='ignore'):
            t = num / den
        old = np.zeros(s.n, bool)
        for k in OLD:
            old |= np.isnan(s.leg[k])
        t[old] = np.nan
        return t

    def pillars(s, C, Lv, N, how):
        """B1–B6：三根柱子各取平均（缺的跳过），再按 avg / geo / min 合成"""
        P = []
        for ks in (C, Lv, N):
            X = np.vstack([s.leg[k] for k in ks])
            m = ~np.isnan(X)
            with np.errstate(invalid='ignore', divide='ignore'):
                P.append(np.where(m.any(0), np.nansum(np.where(m, X, 0), 0) / np.maximum(m.sum(0), 1), np.nan))
        P = np.vstack(P)
        t = P.mean(0) if how == 'avg' else np.exp(np.log(np.maximum(P, 0.5)).mean(0)) if how == 'geo' else P.min(0)
        t[np.isnan(s.T0)] = np.nan
        return t

    def reds(s, T):
        """→ Exeter 的 (实心, 空心)，River 16 套的同两样"""
        e = (s.up(red_flags(T, U0['red_win'], U0['red_q'], 3)), s.up(red_flags(T, U0['redad_win'], U0['redad_q'], 3)))
        R = []
        for u in SETS:
            R.append((s.up(red_flags(T, u['red_win'], u['red_q'], u['red_persist'])),
                      s.up(red_flags(T, u['redad_win'], u['redad_q'], u['red_persist']))))
        return e, R

    def metrics(s, nav):
        d = s.D.dates[s.a : s.b + 1]
        out = {}
        for k, (i, j) in dict(all=(0, len(nav)), A=(0, s.cut + 1), B=(s.cut, len(nav)), H1=(0, s.half + 1), H2=(s.half, len(nav))).items():
            m = stats(nav[i:j], d[i:j])
            out[k] = (m['cagr'], m['mdd'], m['sharpe'])
        return out

    def run(s, e, R, p=None, full=False, extra=None, extraR=None, softE=None, softR=None):
        """e=(red, red_ad)，R=16 对。extra/extraR：另外要替换的信号"""
        S = dict(red=e[0], red_ad=e[1], **(extra or {}))
        SR = [dict(red=a, red_ad=b, **(extraR[m] if extraR else {})) for m, (a, b) in enumerate(R)]
        x = s.E.exeter(p, S=S, full=True, soft=softE)
        y = s.E.river(p, R=SR, full=True, soft=softR)
        r = dict(E=s.metrics(x['nav']), R=s.metrics(y['nav']))
        if full:
            r.update(x=x, y=y)
        return r

    def evaluate(s, T, **k):
        e, R = s.reds(T)
        return s.run(e, R, **k)


def delta(r, b, k='all', i=2):
    return r['E'][k][i] - b['E'][k][i], r['R'][k][i] - b['R'][k][i]


def row(name, r, b):
    """一行：两套策略全期成绩，夏普差（全期 / 17-10 前 / 后）"""
    e, y = r['E'], r['R']
    d = lambda s, k: r[s][k][2] - b[s][k][2]
    return (f"{name:<16s} E {e['all'][0]*100:6.1f}/{e['all'][1]*100:6.1f}/{e['all'][2]:.3f} Δ{d('E','all'):+.3f} 前{d('E','A'):+.3f} 后{d('E','B'):+.3f}"
            f" | R {y['all'][0]*100:6.1f}/{y['all'][1]*100:6.1f}/{y['all'][2]:.3f} Δ{d('R','all'):+.3f} 前{d('R','A'):+.3f} 后{d('R','B'):+.3f}")


def stage1(r, b):
    c1 = all(r[s][k][2] >= b[s][k][2] - 1e-9 for s in 'ER' for k in 'AB')
    c2 = np.mean([r[s]['all'][2] - b[s]['all'][2] for s in 'ER']) >= 0.03
    c3 = all(r[s]['all'][1] >= b[s]['all'][1] - 0.035 for s in 'ER')
    return c1, c2, c3


if __name__ == '__main__':
    import time
    t = time.time(); L = Lab(); print('载入', round(time.time() - t, 1))
    print(row('现行（重算）', L.base, L.base))
    t = time.time(); L.evaluate(L.T0); print('单次评估 ms', round((time.time() - t) * 1000))
    e, R = L.reds(L.T0)
    r = np.arange(L.D.n) >= L.a - 1
    print('实心/空心 与面板不同的天数', int((e[0] != L.D.S['red'])[r].sum()), int((e[1] != L.D.S['red_ad'])[r].sum()))
    for k in NEW:
        v = pd.Series(L.leg[k], L.idx)
        print(k, CN[k], '首日', v.first_valid_index().date(), '缺', int(v[v.first_valid_index():].isna().sum()), '与旧温度相关 %.2f' % v.corr(pd.Series(L.T0, L.idx)))
