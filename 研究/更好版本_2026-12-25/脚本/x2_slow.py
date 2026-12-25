"""探索（事后）：温度的慢变量（过去 21 日均值、30 日最高）对次日收益有没有单调关系；常态日里看策略。"""
from lab import *
L = Lab(); D = L.D; E = L.E
x = E.exeter(dict(on_red=0, on_red_ad=0), full=True)
nav = np.full(D.n, np.nan); nav[x['a']:x['b']+1] = x['nav']; lr = np.r_[np.nan, np.diff(np.log(nav))]
base = np.r_[False, x['win'][:-1] == -1]                    # 次日持仓来自常态
def upf(v):
    o = np.full(D.n, np.nan); o[L.ok] = v[L.j[L.ok]]; return o
def rank(T, w=1260, m=504):
    o = np.full(len(T), np.nan)
    for i in range(len(T)):
        z = T[max(0, i-w):i]; z = z[np.isfinite(z)]
        if len(z) >= m and np.isfinite(T[i]): o[i] = (z < T[i]).mean() * 100
    return o
T0 = L.T0
sm = pd.Series(T0).rolling(21, min_periods=15).mean().values
t3 = rmin(T0, 3); mx = pd.Series(rank(t3)).rolling(30, min_periods=1).max().values
V = {'当日温度': rank(T0), '21日均温度': rank(sm), '30日内最高（连3日）': mx}
q = np.r_[np.nan, np.diff(np.log(D.PQ))]; sx = np.r_[np.nan, np.diff(np.log(D.PX))]
era = np.arange(D.n) >= L.a + L.cut
n1 = lambda r: np.r_[r[2:], np.nan, np.nan]                  # t 日信号 → t+1 收盘成交 → t+2 日收益
Q2, S2, B2 = n1(q), n1(lr), np.r_[base[2:], False, False]
bins = [0, 20, 40, 60, 80, 90, 97, 100.01]
sh = lambda v: np.nanmean(v) / np.nanstd(v) * np.sqrt(252) if len(v) > 20 else np.nan
for nm, v in V.items():
    v = upf(v); print(nm)
    for en, m0 in [('前', ~era), ('后', era)]:
        s = f'  {en} '
        for a, b in zip(bins[:-1], bins[1:]):
            m = m0 & (v >= a) & (v < b) & (np.arange(D.n) >= L.a) & np.isfinite(Q2)
            k = m & B2
            s += f"| {a:.0f}-{b:.0f}: Q {np.nanmean(Q2[m])*25200:5.0f}% {sh(Q2[m]):5.2f}; 常态 {np.nanmean(S2[k])*25200:5.0f}% {sh(S2[k]):5.2f} n{k.sum():4d} "
        print(s)
