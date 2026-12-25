"""2026-12-25 登记版的 numba 引擎：core.py 加 GFSI 顶、通用的「红点」规则、River 的 16 套平均。

规则编号 0–8 同 core.py，9 = GFSI 顶。红点一族除了开关量，还允许给逐日的常态乘数（连续版机制用）。
"""

import json
import numpy as np, numba as nb
import core
from core import Data as Data0, _nav, stats, rmean, W, BASE as BASE0

NAMES = core.NAMES + ['gfsi_top']
PRI = dict(core.PRI, gfsi_top=93)
TIE = np.r_[core.TIE, 12.0]
BASE = dict(BASE0, gtop_days=14, on_gtop=1, red_value=0.0, red_ad_value=0.0, scale=1.0)


class Data(Data0):
    def __init__(s, path=None):
        super().__init__(path)
        d = s.raw
        g = np.zeros(s.n, bool)
        for k in d['gfsi'].get('tops', {}):
            if k in s.idx:
                g[s.idx[k]] = True
        s.S['gtop'] = g
        # River 的 16 套信号
        r = d['river']
        pos = {x: i for i, x in enumerate(r['dates'])}
        codes = np.zeros((s.n, 16), np.int64)
        for i, x in enumerate(s.dates.astype(str)):
            if x in pos:
                codes[i] = r['codes'][pos[x]]
        s.codes = codes
        bit = lambda m, k: ((codes[:, m] >> k) & 1).astype(bool)
        s.R = [
            dict(
                red=bit(m, 0), red_ad=bit(m, 1), blue=bit(m, 2), blue_soft=bit(m, 3), yellow=bit(m, 4),
                top=bit(m, 5), bot=bit(m, 6), stress=bit(m, 7), above=bit(m, 8), tri=bit(m, 9),
                gfsi=s.S['gfsi'], gtop=g,
            )
            for m in range(16)
        ]


@nb.njit(cache=True)
def _targets2(
    n, F, conf, fall, tdc, dd52, mult, rz, cap, aboveMA, levmax, pri, tie, on, v, days,
    blue_win, blue_steps, yel_tdc, yel_rep, base, f_bbconf, f_cap, f_rel, f_gfab, f_capcmp, f_cmp, f_gate,
    maxw, soft,
):
    """F[t, 10]：逐日开关。soft[t]：常态多头的额外乘数（1 = 不动）。→ 敞口、赢家、抄底信号日、封顶"""
    NR = 10
    exp = np.zeros(n)
    win = np.full(n, -1)
    src = np.full(n, -1)
    capped = np.zeros(n, np.int8)
    last = np.full(NR, -(10**9))
    lock = False
    raw = np.zeros(NR)
    act = np.zeros(NR, np.bool_)
    for t in range(n):
        above_raw = F[t, 6]
        ab = above_raw and (conf[t] or not f_bbconf)
        for i in range(NR):
            f = ab if i == 6 else F[t, i]
            if f and on[i]:
                last[i] = t
        blue = F[t, 2]
        stress = F[t, 5]
        if not on[3]:
            lock = False
        elif F[t, 3]:
            lock = True
        elif lock:
            if (
                blue
                or (not np.isnan(tdc[t]) and tdc[t] < yel_tdc)
                or (not np.isnan(dd52[t]) and dd52[t] >= -yel_rep / 100)
            ):
                lock = False
        for i in range(NR):
            act[i] = on[i] and (t - last[i] < days[i])
        act[3] = lock
        act[5] = on[5] and stress
        act[6] = on[6] and ab
        cnt = 0
        for i in range(max(0, t - blue_win + 1), t + 1):
            if F[i, 2]:
                cnt += 1
        raw[0] = base * v[0]
        raw[1] = base * v[1]
        raw[3] = 0
        raw[9] = 0
        raw[2] = v[2] * min(1.0, cnt / blue_steps)
        raw[4] = base * v[4]
        raw[5] = base * v[5]
        raw[6] = base * v[6]
        raw[7] = v[7]
        raw[8] = v[8]
        if act[4] and (act[5] or act[6]):
            if act[5] and act[6]:
                c = 5 if (pri[5], -tie[5]) > (pri[6], -tie[6]) else 6
            else:
                c = 5 if act[5] else 6
            raw[4] = raw[c] = base * v[4] * v[c]
        g = (mult[t] if (f_gate and not rz[t]) else 1.0) * soft[t]
        def_first = -1
        first = -1
        for i in range(NR):
            if not act[i]:
                continue
            if first < 0 or pri[i] > pri[first] or (pri[i] == pri[first] and tie[i] < tie[first]):
                first = i
            if i != 2 and (
                def_first < 0 or pri[i] > pri[def_first] or (pri[i] == pri[def_first] and tie[i] < tie[def_first])
            ):
                def_first = i
        gf_nostress = False
        if act[8] and f_gfab and ab:
            gf_nostress = True
            for k in range(last[8], t + 1):
                if F[k, 5]:
                    gf_nostress = False
                    break
        rel = f_rel and fall[t] and aboveMA[t]
        w = first
        if act[2] and f_cmp:
            bx = raw[2]
            r = def_first
            y = base if r < 0 else raw[r]
            if r not in (3, 2, 7, 8) and y > 0:
                y *= g
            if r not in (7, 8):
                y = max(-3.0, min(3.0, y))
            if f_capcmp and f_cap:
                if stress and bx > cap[t] and not rel:
                    bx = cap[t]
                if (stress or (r == 8 and gf_nostress)) and y > cap[t] and not rel:
                    y = cap[t]
            if not (bx + 1e-12 * max(1.0, abs(bx), abs(y)) >= y) and first == 2:
                w = def_first
        x = base if w < 0 else raw[w]
        if w not in (2, 3, 7, 8) and x > 0:
            x *= g
        if w not in (2, 7, 8):
            x = max(-3.0, min(3.0, x))
        L = levmax[t]
        if w in (2, 7, 8):
            x = min(x, maxw * L)
        else:
            x = min(x, L)
        if f_cap and (stress or (w == 8 and gf_nostress)) and x > cap[t] and not rel:
            x = cap[t]
            capped[t] = 1
        exp[t] = x
        win[t] = w
        if w in (7, 8) and x > 0:
            src[t] = last[w] + (0 if w == 7 else 10**6)
    return exp, win, src, capped


@nb.njit(cache=True)
def _nav2(ret, cost, days, tool, lev, bil, sel, exp, enter, start, end, sig_end, band, cmult, rate, delay):
    """exp 已含仓位系数。enter[i]：第 i 天的目标带来新的抄底入场（带内也调仓）。"""
    m = ret.shape[1]
    nav = np.empty(end - start + 1)
    turn = np.zeros(end - start + 1)
    w = np.zeros(m)
    h = np.zeros(m)
    i0 = min(start - 1 - delay, sig_end)
    j = tool[i0, sel[i0]]
    if j >= 0:
        h[j] = exp[i0] / lev[j]
    h[bil] += 1 - h[j] if j >= 0 else 1.0
    nreb = 0
    for t in range(start, end + 1):
        i = min(t - 1 - delay, sig_end)
        if t > start:
            for k in range(m):
                if k == bil and h[k] < 0:
                    h[k] -= -h[k] * rate * days[t] / 365
                elif h[k] != 0:
                    h[k] *= 1 + ret[t, k]
        N = h.sum()
        if not N > 0:
            nav[t - start :] = 1e-300
            return nav, turn, nreb
        if t > start:
            jt = tool[i, sel[i]]
            w[:] = 0
            wt = 0.0
            if jt >= 0:
                wt = exp[i] / lev[jt]
                w[jt] = wt
            w[bil] += 1 - wt
            mx = 0.0
            diff = False
            tot = 0.0
            for k in range(m):
                b = h[k] / N
                d = abs(w[k] - b)
                if d > mx:
                    mx = d
                if (w[k] > 1e-9) != (b > 1e-9):
                    diff = True
                tot += d
            en = enter[i] and t - 1 - delay <= sig_end and mx > 1e-9
            if en or mx > band + 1e-12 or diff:
                c = 0.0
                bb = h[bil] / N
                for k in range(m):
                    d = abs(w[k] - h[k] / N)
                    if d > 0 and not (k == bil and (bb < 0 or w[bil] < 0)):
                        c += d * cost[t, k]
                c *= cmult
                N *= 1 - c
                for k in range(m):
                    h[k] = w[k] * N
                nreb += 1
                turn[t - start] = tot / 2
        nav[t - start] = N
    return nav, turn, nreb


KEYS = ['red', 'red_ad', 'blue', 'yellow', 'top', 'stress', 'above', 'tri', 'gfsi', 'gtop']


class Engine(core.Engine):
    def __init__(s, D):
        super().__init__(D)
        s.ret = np.nan_to_num(D.ret)
        s.cost = np.nan_to_num(D.cost, nan=0.002)

    def member(s, p, S, soft=None):
        D = s.D
        gate, sel, cap, up = s.parts(p)
        pr = np.array([PRI[k] for k in NAMES], float)
        on = np.array([p['on_red'], p['on_red_ad'], p['on_blue'], p['on_yellow'], p['on_top'], p['on_stress'],
                       p['on_above'], p['on_tri'], p['on_gfsi'], p['on_gtop']], bool)
        v = np.array([p['red_value'], p['red_ad_value'], p['blue_value'], 0, p['top_value'], p['stress_value'],
                      p['above_value'], p['tri_value'], p['gfsi_value'], 0], float)
        dy = np.array([p['red_days'], p['red_ad_days'], p['blue_window'], 1, p['top_days'], 1, 1, p['tri_days'],
                       p['gfsi_days'], p['gtop_days']], np.int64)
        tl = D.tool[np.arange(D.n), sel]
        levmax = np.where(tl >= 0, D.lev[tl], 0.0)
        rz = S.get('rzwin', D.rzwin) if p['on_rz'] else np.zeros(D.n, bool)
        F = np.column_stack([S[k] for k in KEYS])
        exp, win, src, capd = _targets2(
            D.n, F, S.get('bbconf', D.bbconf), S.get('bbfall', D.bbfall), S.get('tdc', D.tdc), D.dd52, gate, rz, cap,
            up, levmax, pr, TIE, on, v, dy, int(p['blue_window']), float(p['blue_steps']), float(p['yel_tdc']),
            float(p['yel_repair']), float(p['base_exp']), bool(p['on_bbconf']), bool(p['on_cap']),
            bool(p['on_release']), bool(p['on_gfsi_above'] and p['on_cap']), bool(p['on_blue_capcmp']),
            bool(p['on_blue_cmp']), bool(p['on_gate']), float(p['max_weight']),
            np.ones(D.n) if soft is None else np.asarray(soft, float),
        )
        return exp, win, src, sel, gate

    def nav(s, p, exp, sel, enter, start=None, end=None):
        D = s.D
        a = D.start if start is None else start
        b = D.n - 1 if end is None else end
        nav, turn, nreb = _nav2(
            s.ret, s.cost, D.days, D.tool, D.lev, D.b, sel, exp, enter, a, b, D.sig_end, p['band'], p['cost_mult'],
            float(p['fin_rate']), int(p['delay']),
        )
        return nav, turn, nreb, a, b

    def exeter(s, p=None, S=None, soft=None, full=False, start=None, end=None):
        p = dict(BASE, **(p or {}))
        S = dict(s.D.S, **(S or {}))
        exp, win, src, sel, gate = s.member(p, S, soft)
        enter = np.r_[False, (src[1:] >= 0) & (src[1:] != src[:-1])]
        nav, turn, nreb, a, b = s.nav(p, exp * p['scale'], sel, enter, start, end)
        m = stats(nav, s.D.dates[a : b + 1])
        m.update(turn=turn[1:].sum() / ((s.D.dates[b] - s.D.dates[a]).astype(int) / 365.25), nreb=nreb)
        if full:
            m.update(nav=nav, exp=exp, win=win, src=src, sel=sel, gate=gate, a=a, b=b, turnd=turn)
        return m

    def river(s, p=None, R=None, soft=None, full=False, start=None, end=None):
        """R：16 个 dict，只给要替换的键。soft：16 份或同一份。"""
        p = dict(BASE, band=0.10, scale=0.85, **(p or {}))
        ex, wins, en = [], [], np.zeros(s.D.n, bool)
        for m in range(16):
            S = dict(s.D.R[m], **(R[m] if R else {}))
            sf = soft[m] if isinstance(soft, list) else soft
            exp, win, src, sel, gate = s.member(p, S, sf)
            ex.append(exp)
            wins.append(win)
            en |= np.r_[False, (src[1:] >= 0) & (src[1:] != src[:-1])]
        mean = np.mean(ex, 0) * p['scale']
        nav, turn, nreb, a, b = s.nav(p, mean, sel, en, start, end)
        r = stats(nav, s.D.dates[a : b + 1])
        r.update(turn=turn[1:].sum() / ((s.D.dates[b] - s.D.dates[a]).astype(int) / 365.25), nreb=nreb)
        if full:
            r.update(nav=nav, exp=mean, wins=wins, exps=ex, sel=sel, gate=gate, a=a, b=b, turnd=turn)
        return r


if __name__ == '__main__':
    import time

    D = Data()
    E = Engine(D)
    o = json.load(open(W + '/now_out.json'))
    for name in ['exeter', 'river']:
        f = getattr(E, name)
        r = f(full=True)
        t = time.time()
        for _ in range(5):
            f()
        nav = np.array([h['nav'] for h in o[name]['history']])
        tex = np.array(o[name]['tex'])
        # history[i] 的目标是 start+i 的前一日
        mine = r['exp'][r['a'] - 1 : r['b']]
        print(name, {k: round(float(r[k]), 4) for k in ['cagr', 'mdd', 'sharpe', 'vol', 'turn']}, r['nreb'],
              '网站', {k: round(o[name]['metrics'][k], 4) for k in ['cagr', 'mdd', 'sharpe', 'vol']}, o[name]['nreb'],
              'nav最大相对差 %.2e' % np.abs(r['nav'] / nav - 1).max(), '目标最大差 %.2e' % np.abs(tex - mine).max(),
              'ms', round((time.time() - t) / 5 * 1000, 1))
