# -*- coding: utf-8 -*-
"""宽度背离：纳指在一年高点附近，多数成分股却在掉队。2026-12-18 加，规则同日冻结，预登记起算日 2026-12-19。

为什么要有：2026-10-06 的顶（之后到 11-20 跌了 19.9%）红点没亮，顶前 30 日内单日温度最高 75（10-02），门槛 83。
那几周纳指连创新高，标普 500 成分股却在大面积掉队：8-14 → 10-06 纳指 +4%，站上 50 日线的占比 71% → 30%（9-30 只有 21%），
站上 200 日线 75% → 50%，涨跌线从 8 月中的高点一路往下，9 月下旬多数日子新低家数多于新高，等权 RSP 比自己的高点还低 4~6%。
红点量的是「热」（抱团、杠杆、恐慌缺席），这种「指数靠少数股票撑着、内部在派发」的顶不热，红点看不见；
黄点的内部损伤腿当时已到 78~88 分位，但黄点要纳指先跌 6% 才会响。这里补一个专门看这种形态的监测，
红点、蓝点、黄点、二次顶的计算、权重、门槛一律不动。研究与历史检验见 `研究/宽度背离_2026-12-18/结果.md`。

宽度背离分（0~100，越高 = 纳指在高位时宽度越差）＝ 下面六项「条件分位」的等权平均。
  条件分位：只拿过去 WIN 个交易日（不含当天）里「纳指也在高位」的日子作参照（至少 MIN_REF 天），看今天的读数比其中
  多大比例的日子更弱。和「纳指在高位的时候」比，而不是和全部日子比：熊市里的宽度天然很差，混进参照会让高位时的
  掉队永远显得不严重（2024-07、2025-02 两个顶前 30 日内，拿全部日子作参照的分数最高只有 64、67，条件分位是 89、88）。
  六项（成分股只数当天在册的，见 members.py；均线、高低点用每只股票自己的完整历史，与 tdc_signal 相同）：
    ma50    站上 50 日均线的占比（低 = 弱）
    ma200   站上 200 日均线的占比
    near10  收盘距自己 252 日最高不到 10% 的占比
    hl20    创 252 日新高的占比减创新低的占比，20 日均
    adl     涨跌线距它自己 252 日最高（涨跌线 = 每日（上涨家数 − 下跌家数）÷ 有效家数 × 100 的累计）
    ew63    等权相对市值加权的 63 日涨跌（RSP ÷ SPY）
「纳指在高位」= 纳指（QQQ）收盘距过去 252 个交易日（含当天）最高收盘不到 GATE。

亮灯：纳指在高位，且宽度背离分 ≥ TH，连续 PERSIST 个交易日（每天两条都要满足）。页面上把纳指走势线的这几天
染成橙色（2026-09 取消的旧「橙线」只看上涨拥挤度一项，与这里无关）。

历史（2007-07 有读数起；成分股按在册区间计，但 2026-11 以前被剔除的公司没有数据，早年样本偏少、偏幸存者）：
162 天 / 20 段，2005 年以来 15 个下跌顶抓到 8 个（2007-10、2011-07、2015-07、2015-12、2024-07、2025-02、2026-06、
2026-10），其中 2007-10、2011-07、2015-12、2025-02、2026-10 五个红点（实心、空心）都没抓到；两者合起来 15 个抓到 13 个。
20 段里 10 段之后从段内最高收盘跌了 11% 以上（同跨度随机段平均 4.1 段，p = 0.001）。但它亮得早：段首日之后
30 / 63 日收益与随机的纳指高位日没有差别，只有 63 日内最深回撤更深（−6.9% 对 −5.1%，p = 0.08）——
它说的是「下行风险变大了」，不是「明天见顶」。规则是在看过这些顶之后定的，以上都是样本内数字；能不能用，看起算日之后的预登记。
"""
import numpy as np
import pandas as pd

WIN, MIN_REF = 1260, 120     # 条件分位的回看：5 年，参照的「纳指高位日」至少 120 天才出数
GATE = 0.02                  # 纳指收盘距 252 日最高不到 2% 算「在高位」
HI_WIN = 252
TH, PERSIST = 80.0, 3        # 宽度背离分 ≥ 80，连 3 日
MA_SHORT, MA_LONG = 50, 200
NEAR = 0.10                  # 「距高点 10% 以内」
HL_SMOOTH = 20               # 新高减新低取 20 日均
EW_WIN = 63                  # 等权相对市值加权的回看
EW_SYM = "RSP"
GAP = 30                     # 相隔不超过 30 个交易日的亮灯算同一段（与红点事件同一口径）

# —— 预先登记（2026-12-18 冻结，起算日 2026-12-19，此后不改）——
# 登记：起算日（含）之后每一段的首日，由 GitHub 每日流水线（ALT_SNAPSHOT=1）在生产数据上追加写进 _宽度背离预登记.csv，
#       只追加、不改写；45 个自然日内已登记的算同一段（防数据修订让首日挪一两天）。
# 结果：首日收盘之后 63 个交易日里的最低收盘 ÷ 首日收盘 − 1（「63 日内最深」）。另列 30 日收益，只作描述。
# 检验：结果已知的段 ≥ 5 个后，从起算日（含）之后、纳指在高位且 63 日结果已知的交易日里无放回抽同样个数，
#       重复 10000 次（种子 20261218），p = 随机均值 ≤ 实际均值的比例（随机的跌得一样深或更深）。p < 0.10 为「通过」。
# 抓顶：漏报登记表（_漏报预登记.csv）里顶的日期在起算日（含）之后的下跌顶，看信号快照里宽度背离在顶前 30 日至顶后 5 日
#       亮没亮，≥ 5 个顶后按漏报登记同一套循环平移检验（alt_engine.recall_judge）。
REG_FROM = "2026-12-19"
REG_FWD, REG_FWD_SHOW = 63, 30
REG_MIN, REG_P = 5, 0.10
REG_DRAWS, REG_SEED = 10000, 20261218
REG_DEDUP_DAYS = 45

COMPS = (("ma50", "站上50日线占比"), ("ma200", "站上200日线占比"), ("near10", "距一年高点10%以内占比"),
         ("hl20", "新高减新低（20日均）"), ("adl", "涨跌线距一年高点"), ("ew63", "等权相对市值加权·63日"))


def measures(const, member, spy, rsp):
    """六项宽度的原始读数（DataFrame，列见 COMPS）。const：成分股复权收盘（全部历史）；member：在册掩码（同形状）。"""
    ok = const.notna() & member
    ma_s = const.rolling(MA_SHORT, min_periods=MA_SHORT).mean()
    ma_l = const.rolling(MA_LONG, min_periods=MA_LONG).mean()
    hi = const.rolling(HI_WIN, min_periods=HI_WIN).max()
    lo = const.rolling(HI_WIN, min_periods=HI_WIN).min()
    share = lambda hit, valid: (hit & valid).sum(axis=1) / valid.sum(axis=1).replace(0, np.nan) * 100
    v_s, v_l, v_h = ok & ma_s.notna(), ok & ma_l.notna(), ok & hi.notna()
    out = pd.DataFrame(index=const.index)
    out["ma50"] = share(const > ma_s, v_s)
    out["ma200"] = share(const > ma_l, v_l)
    out["near10"] = share(const >= hi * (1 - NEAR), v_h)
    out["hl20"] = (share(const >= hi, v_h) - share(const <= lo, v_h)).rolling(HL_SMOOTH, min_periods=HL_SMOOTH).mean()
    ch = const.diff()
    v_c = ok & ok.shift(1, fill_value=False) & ch.notna()
    ad = ((ch > 0) & v_c).sum(axis=1) - ((ch < 0) & v_c).sum(axis=1)
    adl = (ad / v_c.sum(axis=1).replace(0, np.nan) * 100).fillna(0).cumsum()
    out["adl"] = (adl - adl.rolling(HI_WIN, min_periods=HI_WIN).max()).where(v_c.sum(axis=1) > 0)
    ew = (rsp / spy).reindex(const.index)
    out["ew63"] = (ew / ew.shift(EW_WIN) - 1) * 100
    return out


def gate_of(ndx):
    """纳指在高位：收盘 ≥ 过去 252 个交易日（含当天）最高收盘 × (1 − GATE)。→ (布尔序列, 距高点 %)"""
    hi = ndx.rolling(HI_WIN, min_periods=HI_WIN).max()
    dd = (ndx / hi - 1) * 100
    return (dd >= -GATE * 100).fillna(False) & hi.notna(), dd


def cond_pct(x, gate, win=WIN, min_ref=MIN_REF):
    """x 在「过去 win 个交易日（不含当天）里 gate 为真的日子」中的分位（0~100，mean-rank 口径，与 engine.rolling_pct 一致）。"""
    v = x.to_numpy(dtype=float)
    g = gate.reindex(x.index).fillna(False).to_numpy(dtype=bool)
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        if not np.isfinite(v[i]):
            continue
        a = max(0, i - win)
        seg = v[a:i]
        ref = seg[g[a:i] & np.isfinite(seg)]
        if len(ref) < min_ref:
            continue
        out[i] = ((ref < v[i]).sum() + 0.5 * (ref == v[i]).sum()) / len(ref) * 100
    return pd.Series(out, index=x.index)


def score_of(raw, gate):
    """六项取「弱」的方向（读数越低越弱，所以取负）后做条件分位，等权平均；任一项缺读数当天不出分。"""
    pct = pd.DataFrame({k: cond_pct(-raw[k], gate) for k, _ in COMPS}, index=raw.index)
    return pct.mean(axis=1).where(pct.notna().all(axis=1)), pct


def flag_of(score, gate, th=TH, persist=PERSIST):
    hot = (score >= th) & gate
    return (hot.rolling(persist, min_periods=persist).sum() == persist).fillna(False)


def episodes(flag, gap=GAP):
    """相隔不超过 gap 个交易日的亮灯算同一段。→ [(首日, 末日, 天数), ...]"""
    pos = np.flatnonzero(flag.fillna(False).to_numpy(dtype=bool))
    out = []
    for p in pos:
        if out and p - out[-1][1] <= gap:
            out[-1][1] = p
            out[-1][2] += 1
        else:
            out.append([p, p, 1])
    return [(flag.index[a], flag.index[b], n) for a, b, n in out]


def compute_from(const, member, ndx, spy, rsp):
    raw = measures(const, member, spy, rsp)
    gate, dd = gate_of(ndx.reindex(const.index))
    score, pct = score_of(raw, gate)
    flag = flag_of(score, gate)
    return dict(score=score, pct=pct, raw=raw, gate=gate, dd=dd, flag=flag)


def compute(raw=None):
    """→ dict(score, pct（六项条件分位）, raw（六项原始读数）, gate, dd（纳指距一年高点 %）, flag)，日期轴同 tdc_signal（SPY）。"""
    import tdc_signal as TD
    from pathlib import Path
    px, _, const, ndx, member = TD.load(raw)
    rsp = TD._read(Path(raw) if raw else TD.HERE / "raw", EW_SYM)
    if rsp is None:
        raise FileNotFoundError(f"缺 raw/{EW_SYM}.csv：宽度背离的等权一项要用")
    return compute_from(const, member, ndx, px, rsp.reindex(px.index))


def outcome(close, t, fwd=REG_FWD):
    """t 日收盘之后 fwd 个交易日里的最低收盘 ÷ t 日收盘 − 1；不满 fwd 日返回 None。"""
    c = close.dropna()
    if t not in c.index:
        return None
    i = c.index.get_loc(t)
    if i + fwd >= len(c):
        return None
    return float(c.iloc[i + 1: i + fwd + 1].min() / c.iloc[i] - 1)


def reg_judge(firsts, close, gate):
    """预登记评判（规则见文件顶部 REG_* 注释）。firsts：登记在案的段首日；gate：纳指在高位（与信号同一口径）。"""
    c = close.dropna()
    lo = pd.concat([c.shift(-k) for k in range(1, REG_FWD + 1)], axis=1).min(axis=1, skipna=False) / c - 1
    g = gate.reindex(c.index).fillna(False).astype(bool)
    pool = lo[(c.index >= pd.Timestamp(REG_FROM)) & g.to_numpy()].dropna()
    got = [float(lo.get(t)) for t in firsts if pd.notna(lo.get(t, np.nan))]
    res = {"n": len(firsts), "n_known": len(got), "need": REG_MIN,
           "mean": float(np.mean(got)) if got else None, "base": float(pool.mean()) if len(pool) else None,
           "p": None, "verdict": "累积中"}
    if len(got) >= REG_MIN and len(pool) > len(got):
        rng = np.random.default_rng(REG_SEED)
        sims = np.array([rng.choice(pool.to_numpy(), len(got), replace=False).mean() for _ in range(REG_DRAWS)])
        p = float((sims <= np.mean(got)).mean())
        res.update(p=p, verdict="通过" if p < REG_P else "未通过")
    return res
