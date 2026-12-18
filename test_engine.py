# -*- coding: utf-8 -*-
"""独立复核：分位数、反向、等权、区间划分"""
import sys
import numpy as np, pandas as pd
from scipy import stats as sps
import engine as E

ok = True
def chk(name, cond, extra=""):
    global ok
    print(("  PASS  " if cond else "  FAIL  ") + name + ("  " + extra if extra else ""))
    if not cond: ok = False

print("1) 滚动分位 vs scipy.percentileofscore('mean')")
rng = np.random.default_rng(7)
s = pd.Series(rng.normal(size=600).cumsum())
mine = E.rolling_pct(s, window=252, min_periods=252)
# 独立实现：对每个 t，取 t-251..t 共252个点，算当前值的百分位
ref = []
for i in range(len(s)):
    if i < 251: ref.append(np.nan); continue
    w = s.values[i-251:i+1]
    ref.append(sps.percentileofscore(w, w[-1], kind="mean"))
ref = pd.Series(ref)
d = (mine - ref).abs().max()
chk("与 scipy 结果一致", d < 1e-9, f"最大偏差={d:.2e}")
chk("窗口=252：第252个点(idx251)才有值", (not np.isnan(mine.iloc[251])) and np.isnan(mine.iloc[250]))

print("2) 边界情形")
inc = pd.Series(np.arange(300, dtype=float))
p = E.rolling_pct(inc, 252, 252).dropna()
chk("单调递增序列分位恒为最高", np.allclose(p.values, (251+0.5)/252*100), f"值={p.iloc[0]:.4f}")
dec = pd.Series(np.arange(300, 0, -1, dtype=float))
p2 = E.rolling_pct(dec, 252, 252).dropna()
chk("单调递减序列分位恒为最低", np.allclose(p2.values, 0.5/252*100), f"值={p2.iloc[0]:.4f}")

print("3) ERP 反向 + 等权合成")
idx = pd.date_range("2024-01-01", periods=400, freq="B")
raw = pd.DataFrame({k: rng.normal(size=400).cumsum() for k in E.ORDER}, index=idx)
pct, adj, temp, temp_adj = E.compose(raw)
chk("输出6个指标", list(pct.columns) == E.ORDER, str(list(pct.columns)))
erp_plain = E.rolling_pct(raw["erp"])
chk("ERP 分位已取反 (100-pct)", np.allclose((100 - erp_plain).dropna(), pct["erp"].dropna()))
man = pct[E.ORDER].mean(axis=1, skipna=False)   # 引擎要求六项齐备，缺一不出温度
chk("温度=六项分位等权平均", np.allclose(man.dropna(), temp.dropna()))
chk("温度落在 0-100", float(temp.min()) >= 0 and float(temp.max()) <= 100, f"[{temp.min():.1f},{temp.max():.1f}]")
chk("无方向序列时修正=原始", np.allclose(temp.dropna(), temp_adj.dropna()))

print("3b) 方向修正")
dd = pd.Series(np.linspace(-1, 1, len(idx)), index=idx)
p2, a2, t2, t2a = E.compose(raw, dd)
for c in E.ORDER:
    if c in E.DIRECTIONAL:
        dev = (p2[c] - 50).clip(lower=0) if E.DIR_HALF else (p2[c] - 50)
        chk(f"{c} 已按方向定向", np.allclose((50 + dev*dd).dropna(), a2[c].dropna()))
    else:
        chk(f"{c} 未被改动", np.allclose(p2[c].dropna(), a2[c].dropna()))
chk("修正后温度仍在 0-100", float(t2a.min()) >= 0 and float(t2a.max()) <= 100, f"[{t2a.min():.1f},{t2a.max():.1f}]")
d0 = pd.Series(0.0, index=idx)
_, a0, _, _ = E.compose(raw, d0)
chk("方向=0 时活跃度记为中性50", all(np.allclose(a0[c].dropna(), 50.0) for c in E.DIRECTIONAL))

print("4) 任一指标缺失则不出温度")
raw2 = raw.copy(); raw2.loc[raw2.index[-1], "top2"] = np.nan
_, _, t3, _ = E.compose(raw2)
chk("末日有缺失 -> 温度为空", np.isnan(t3.iloc[-1]))

print("5) 情绪区间划分")
# 边界随 BANDS 走（参照系改动后已从 20/40/60/80 重标定为 28/46/61/76）
b = E.BANDS
names = ["极度恐慌", "偏冷", "中性", "偏热", "极度贪婪"]
cases = [(0, names[0]), (b[0]-0.1, names[0]), (b[0], names[1]), (b[1]-0.1, names[1]),
         (b[1], names[2]), (b[2]-0.1, names[2]), (b[2], names[3]), (b[3]-0.1, names[3]),
         (b[3], names[4]), (100, names[4])]
chk(f"十个边界值全部正确（边界 {'/'.join(f'{x:.0f}' for x in b)}）",
    all(E.regime(v)==lab for v,lab in cases),
    " ".join(f"{v}->{E.regime(v)}" for v,lab in cases if E.regime(v)!=lab) or "")

print("6) 新参照系")
chk("绝对锚点映射：中锚→50", abs(E.abs_map(pd.Series([53.0]), (35,53,70)).iloc[0] - 50) < 1e-9)
chk("绝对锚点映射：低于低锚截断为0", E.abs_map(pd.Series([10.0]), (35,53,70)).iloc[0] == 0)
chk("绝对锚点映射：高于高锚截断为100", E.abs_map(pd.Series([99.0]), (35,53,70)).iloc[0] == 100)
chk("绝对映射与年份无关（同值同读数）",
    E.abs_map(pd.Series([60.0]*2), (35,53,70)).nunique() == 1)
_e = E.expanding_pct(pd.Series(np.arange(1, 401, dtype=float)), min_periods=252)
chk("扩张分位：单调递增序列恒为最高", _e.dropna().min() > 99.0, f"min={_e.dropna().min():.2f}")
chk("扩张分位无前视：第252点才有值", _e.iloc[:251].isna().all() and np.isfinite(_e.iloc[251]))

print("\n" + ("全部通过" if ok else "存在失败项"))


# ---- 新增：实际利率重估期 & 熊市状态 ----
def _rr_series(seed=3):
    """构造一条有"水位维度"的实际利率序列，形状照着 2015-2023 的真实走法：

        常态高位(1.0) → 压到低位(-1.0)并长期趴着 → 从低位快速修复到 1.6 → 高位横盘

    只有"从被压低的水位往上快速修复"那一段才该被判成重估期。横盘段要带噪声——
    分位是相对量，常数序列的变动全为 0、分位恒等于 50，测不出东西。
    返回 (序列, 各段的起止下标)。
    """
    import numpy as np, pandas as pd
    rng = np.random.RandomState(seed)
    n1, n2, n3, n4 = 600, 550, 250, 300
    hi = 1.0 + rng.normal(0, 0.03, n1).cumsum() * 0.08          # 常态高位
    drop = np.linspace(hi[-1], -1.0, 60)                         # 快速压低（利率在跌）
    low = -1.0 + rng.normal(0, 0.03, n2 - 60).cumsum() * 0.06    # 低位长期趴着
    up = low[-1] + np.linspace(0, 2.6, n3)                       # 从低位快速修复
    top = up[-1] + rng.normal(0, 0.03, n4).cumsum() * 0.06       # 高位横盘：涨势停了
    v = np.concatenate([hi, drop, low, up, top])
    idx = pd.bdate_range("2016-01-01", periods=len(v))
    seg = {"low": (n1 + n2 - 200, n1 + n2), "up": (n1 + n2, n1 + n2 + n3),
           "top": (n1 + n2 + n3, len(v))}
    return pd.Series(v, index=idx), seg


def t_repricing():
    import pandas as pd, numpy as np, engine as E
    rr, seg = _rr_series()
    nom = rr + 2.0        # 名义与实际同向同幅 → 名义闸门恒通过
    on = E.repricing_regime(rr, nom)
    spd, lvl = E.real_rate_speed_pct(rr), E.real_rate_level_pct(rr)
    a, b = seg["up"]

    warm = E.RR_WIN + E.RR_PCT_MIN
    chk("重估期：分位预热完成前不判定（无前视）", on.iloc[:warm].sum() == 0)
    chk("重估期：从低位快速修复的那一段确实触发", on.iloc[a:b].sum() > 0,
        f"共 {int(on.iloc[a:b].sum())} 天")

    # 只看水位不行：低位横盘段水位分位很低，但利率没在涨，不该触发
    la, lb = seg["low"]
    chk("重估期：水位低但没在涨 → 不触发（只看水位会把 2020-03 判反）",
        on.iloc[la:lb].sum() == 0,
        f"低位段水位分位中位 {np.nanmedian(lvl.iloc[la:lb]):.0f}，触发 {int(on.iloc[la:lb].sum())} 天")

    # 水位退出：高位横盘段利率停在最高处（旧口径靠绝对水位退出，这里靠水位分位）
    ta, tb = seg["top"]
    tail = on.iloc[ta + E.RR_WIN:]
    chk("重估期：水位修复到位后退出", not tail.any(),
        f"高位横盘段仍为真 {int(tail.sum())} 天，水位分位 {lvl.iloc[-1]:.0f}")

    # 只看速度不行：同样的上涨幅度发生在"水位已经很高"时不该触发（2018Q4 那种）
    hi_rise = pd.Series(np.concatenate([
        1.0 + np.random.RandomState(1).normal(0, 0.03, 900).cumsum() * 0.05,
        np.linspace(0, 0.8, 300)]), index=pd.bdate_range("2016-01-01", periods=1200))
    hi_rise.iloc[900:] += hi_rise.iloc[899]
    on_hi = E.repricing_regime(hi_rise, hi_rise + 2.0)
    s_hi, l_hi = E.real_rate_speed_pct(hi_rise), E.real_rate_level_pct(hi_rise)
    chk("重估期：同样的涨速发生在高水位时不触发（2018Q4 那种）", not on_hi.iloc[900:].any(),
        f"涨速分位最高 {np.nanmax(s_hi.iloc[900:]):.0f}，水位分位最低 {np.nanmin(l_hi.iloc[900:]):.0f}，"
        f"触发 {int(on_hi.iloc[900:].sum())} 天")

    # 滞回：进入后短暂回落不应立刻熄灭（2022-03 俄乌避险那种闪断）
    v2 = rr.copy(); i0 = a + 60
    v2.iloc[i0:i0 + 15] -= 0.45
    on2 = E.repricing_regime(v2, nom)
    chk("重估期：滞回让短暂回落不熄灭", bool(on.iloc[i0]) and bool(on2.iloc[i0 + 8]))

    # 名义同向闸门：实际利率照样快速上行，但名义在下行（2020-03 通缩恐慌那种）
    nom_dn = pd.Series(np.linspace(3.0, 1.0, len(rr)), index=rr.index)
    chk("重估期：名义利率下行时不触发（通缩式上行不算重估）",
        not E.repricing_regime(rr, nom_dn).any())

    # 绝对下限：把涨幅整体压扁，分位再高也不该入场
    flat = (rr - rr.iloc[0]) * 0.02 + rr.iloc[0]
    chk("重估期：涨幅达不到绝对下限时不入场（死水利率环境的噪声）",
        not E.repricing_regime(flat, flat + 2.0).any())

    chk("重估期：无数据时返回 None", E.repricing_regime(None) is None)
    # 拿不到名义利率时整条闸门不启用（蓝点全记实心），而不是退化成不做这项检查
    chk("重估期：缺名义利率时整条闸门不启用", E.repricing_regime(rr) is None)


def t_rr_pct_series():
    """两条分位列本身：不能被 NaN 压低，不能有前视。"""
    import pandas as pd, numpy as np, engine as E
    rr, _ = _rr_series()
    spd = E.real_rate_speed_pct(rr)
    lvl = E.real_rate_level_pct(rr)
    warm = E.RR_WIN + E.RR_PCT_MIN
    chk("涨速分位：预热期无读数", spd.iloc[:warm - 1].isna().all())
    chk("水位分位：预热期无读数", lvl.iloc[:E.RR_LVL_MIN - 1].isna().all())
    # 单调上行段末端的 6 个月变动必是历史最大 → 分位应贴近 100；
    # 若 rolling 窗口把 NaN 计入分母，这里会明显低于 100（就是 dropna 要修的 bug）
    chk("涨速分位：历史最快的一段读数接近 100", spd.max() > 99.0, f"max={spd.max():.2f}")
    chk("水位分位：历史最高的一段读数接近 100", lvl.max() > 99.0, f"max={lvl.max():.2f}")
    # 无前视：截断序列后，公共区段的读数必须逐点一致
    cut = len(rr) - 60
    for name, fn in [("涨速分位", E.real_rate_speed_pct), ("水位分位", E.real_rate_level_pct)]:
        full, part = fn(rr).iloc[:cut].dropna(), fn(rr.iloc[:cut]).dropna()
        chk(f"{name}：无前视（截断后公共区段不变）",
            len(full) == len(part) and np.allclose(full.values, part.values, atol=1e-9))


def t_bear():
    import pandas as pd, numpy as np, engine as E
    idx = pd.bdate_range("2020-01-01", periods=500)
    up = pd.Series(np.linspace(100, 200, 500), index=idx)
    chk("熊市状态：单调上涨从不成立", not E.bear_regime(up).any())
    dn = pd.Series(np.linspace(200, 100, 500), index=idx)
    b = E.bear_regime(dn)
    chk("熊市状态：单调下跌在均线成型后恒成立", b.iloc[E.BEAR_MA + E.BEAR_SLOPE:].all())
    chk("熊市状态：均线未成型前不判定（无前视）", b.iloc[:E.BEAR_MA - 1].sum() == 0)


def t_alert_exclusive():
    import pandas as pd, numpy as np, engine as E
    idx = pd.bdate_range("2018-01-01", periods=800)
    t = pd.Series(np.random.RandomState(0).uniform(0, 100, 800), index=idx)
    px = pd.Series(np.linspace(300, 150, 800), index=idx)
    rp = pd.Series(np.arange(800) % 3 == 0, index=idx)   # 状态序列由 repricing_regime 预先算好
    vix = pd.Series(35.0, index=idx)
    al = E.build_alerts(t, pd.DataFrame(index=idx), vix=vix, temp_fast=t, ndx=px, repricing=rp)
    # 原来这里断言"红点与熊市反弹互斥"。熊市反弹（hot_bear）已于 2026-09 停用
    # （理由见 engine.py 里 BEAR_TH 上方），那条断言随之作废。换成下面这条更根本的：
    # build_alerts 的返回键必须与 ALERTS 的声明逐一对齐。以后再加/删规则时，
    # 漏改一边会在这里直接报出来，而不是等某个下游 KeyError ——这次就是那样炸的。
    chk("预警键集合与 ALERTS 声明一致", set(al) == {r["key"] for r in E.ALERTS},
        f'build_alerts={sorted(al)} ALERTS={sorted(r["key"] for r in E.ALERTS)}')
    chk("实心蓝点与空心蓝点互斥", not (al["cold"] & al["cold_soft"]).any())


# ---- 新增：减仓温度（SELL_W 加权合成）----
def t_compose_sell():
    import pandas as pd, numpy as np, engine as E
    idx = pd.bdate_range("2020-01-01", periods=200)
    adj = pd.DataFrame({c: pd.Series(np.linspace(10, 90, 200), index=idx) for c in E.ORDER})
    raw = pd.DataFrame({"_narrow_neutral": pd.Series(np.linspace(90, 10, 200), index=idx)})
    t = E.compose_sell(adj, raw)
    # 手算：只有 SELL_W 里的项参与，权重归一
    w = E.SELL_W; tot = sum(w.values())
    man = sum((raw["_narrow_neutral"] if k == "narrow" else adj[k]) * v for k, v in w.items()) / tot
    chk("减仓温度=SELL_W 加权平均", np.allclose(t.dropna(), man.dropna()))
    chk("减仓温度不含 ERP 与上涨占比",
        "erp" not in E.SELL_W and "advancing" not in E.SELL_W, str(sorted(E.SELL_W)))
    chk("减仓温度落在 0-100", float(t.min()) >= 0 and float(t.max()) <= 100,
        f"[{t.min():.1f},{t.max():.1f}]")
    # 任一分项缺失 -> 当日不出温度（与综合温度同一约定）
    adj2 = adj.copy(); adj2.loc[adj2.index[-1], "top2"] = np.nan
    chk("末日分项缺失 -> 减仓温度为空", np.isnan(E.compose_sell(adj2, raw).iloc[-1]))
    raw2 = raw.copy(); raw2.loc[raw2.index[-1], "_narrow_neutral"] = np.nan
    chk("末日上涨拥挤度缺失 -> 减仓温度为空", np.isnan(E.compose_sell(adj, raw2).iloc[-1]))
    chk("拿不到上涨拥挤度时返回 None", E.compose_sell(adj, pd.DataFrame(index=idx)) is None)
    # 无前视：改动第 i 天之后的值，不能影响第 i 天的读数
    adj3 = adj.copy(); adj3.iloc[120:] = 5.0
    chk("减仓温度无前视", np.allclose(E.compose_sell(adj3, raw).iloc[:120].dropna(),
                                      t.iloc[:120].dropna()))


def t_narrow_neutral():
    """_narrow_neutral 的两层 where：下跌市填 50，历史不足保留 NaN。"""
    import pandas as pd, numpy as np
    idx = pd.bdate_range("2020-01-01", periods=10)
    sc = pd.Series([np.nan, np.nan, 70.0, 80.0, 90.0, 60.0, 55.0, 40.0, 30.0, 20.0], index=idx)
    up = pd.Series([True] * 5 + [False] * 5, index=idx)     # 后半段为下跌市
    out = sc.where(up, 50.0).where(sc.notna())              # 与 engine 中同一行表达式
    chk("上涨拥挤度中性版：历史不足处仍为 NaN", bool(out.iloc[:2].isna().all()))
    chk("上涨拥挤度中性版：上涨市保留原值", np.allclose(out.iloc[2:5], sc.iloc[2:5]))
    chk("上涨拥挤度中性版：下跌市填 50", np.allclose(out.iloc[5:], 50.0))


def t_topshare():
    """前 CROWD_TOP_FRAC 成交额个股占比：k 的取法、占比算法及基础温度的接线。"""
    import pandas as pd, numpy as np, engine as E

    def share(vols, frac):
        """独立实现（排序取前 k 求和），与 engine 的向量化版本对照"""
        v = np.array(sorted([x for x in vols if x > 0], reverse=True), dtype=float)
        k = max(1, int(np.ceil(frac * len(v))))
        return v[:k].sum() / v.sum() * 100.0

    # k = ceil(frac * 当日有效样本数)：100 只、10% -> 前 10 只
    frac = E.CROWD_TOP_FRAC
    chk("个股成交额分项采用前10%", frac == 0.10)
    vols = list(range(1, 101))
    expected = sum(vols[-10:]) / sum(vols) * 100
    chk("k = ceil(frac × 有效样本数)", abs(share(vols, frac) - expected) < 1e-9)
    vols_101 = list(range(1, 102))
    expected_101 = sum(vols_101[-11:]) / sum(vols_101) * 100
    chk("101只的前10%向上取整到11只", abs(share(vols_101, frac) - expected_101) < 1e-9)
    # 不足一只时向上取整到 1
    chk("样本少时 k 至少为 1", abs(share([5.0, 3.0, 2.0], frac) - 50.0) < 1e-9)
    # 只数固定时，越集中占比越高（单调性）
    flat = share([10.0] * 50, frac)
    conc = share([500.0] + [10.0] * 49, frac)
    chk("越集中读数越高", conc > flat, f"{flat:.1f} -> {conc:.1f}")

    # 基础引擎跳过下划线列，最优拟合红点由 alt_engine 单独读取
    idx = pd.date_range("2024-01-01", periods=400, freq="B")
    rng = np.random.default_rng(3)
    raw = pd.DataFrame({k: rng.normal(size=400).cumsum() for k in E.ORDER}, index=idx)
    raw["_topshare"] = rng.normal(size=400).cumsum()
    pct, adj, temp, temp_adj = E.compose(raw)
    chk("_topshare 不进分位表（compose 跳过下划线列）", "_topshare" not in pct.columns)
    base = E.compose(raw.drop(columns=["_topshare"]))[3]
    chk("_topshare 存在与否不改变蓝点温度", np.allclose(temp_adj.values, base.values, equal_nan=True))
    # 红点温度同理：SELL_W 里没有它
    chk("基础红点温度权重表不含 topshare", "topshare" not in E.SELL_W and "_topshare" not in E.SELL_W)
    chk("黑框抱团门槛与上涨拥挤度门槛是两把尺子（分位 vs 评分）",
        E.CROWD_TOP_FRAC > 0 and 0 < E.CROWD_TOP2 <= 100)


def t_alert_wiring():
    """红点走减仓温度、蓝点走 COLD_TH、黑框走 CROWD_TOP2/CROWD_NARROW —— 阈值确实被接上了。"""
    import pandas as pd, numpy as np, engine as E
    n = 60
    idx = pd.bdate_range("2021-01-01", periods=n)
    calm = pd.Series(50.0, index=idx)
    px = pd.Series(np.linspace(100, 160, n), index=idx)     # 上涨，排除熊市反弹干扰
    # 红点：主温度压在 50（远低于 BANDS[3]），只有减仓温度越过 SELL_TH
    ts = pd.Series(E.SELL_TH + 5, index=idx)
    al = E.build_alerts(calm, pd.DataFrame(index=idx), ndx=px, temp_sell=ts)
    chk("红点由减仓温度触发（主温度仅50）", bool(al["hot"].iloc[E.PERSIST:].all()))
    ts2 = pd.Series(E.SELL_TH - 5, index=idx)
    al2 = E.build_alerts(calm, pd.DataFrame(index=idx), ndx=px, temp_sell=ts2)
    chk("减仓温度低于门槛则不触发红点", not al2["hot"].any())
    # 退回旧行为：不给减仓温度时，红点看主温度 > BANDS[3]
    hot_old = E.build_alerts(pd.Series(E.BANDS[3] + 5, index=idx), pd.DataFrame(index=idx), ndx=px)
    chk("未提供减仓温度时退回主温度口径", bool(hot_old["hot"].iloc[E.PERSIST:].all()))
    # 蓝点：快温度落在 COLD_TH 两侧
    vix = pd.Series(float(E.VIX_COLD), index=idx)
    hit = E.build_alerts(calm, pd.DataFrame(index=idx), vix=vix,
                         temp_fast=pd.Series(E.COLD_TH - 1, index=idx), ndx=px)
    miss = E.build_alerts(calm, pd.DataFrame(index=idx), vix=vix,
                          temp_fast=pd.Series(E.COLD_TH + 1, index=idx), ndx=px)
    chk("蓝点门槛用 COLD_TH（低于则触发）", bool(hit["cold"].any()))
    chk("蓝点门槛用 COLD_TH（高于则不触发）", not miss["cold"].any())
    chk("VIX 差一点就不触发蓝点",
        not E.build_alerts(calm, pd.DataFrame(index=idx), vix=pd.Series(E.VIX_COLD - 0.1, index=idx),
                           temp_fast=pd.Series(E.COLD_TH - 1, index=idx), ndx=px)["cold"].any())
    # 黑框：TOP2 抱团分位 > CROWD_TOP2 且 上涨拥挤度评分 > CROWD_NARROW，两项刚好跨过门槛
    cp    = pd.DataFrame({"top2": pd.Series(E.CROWD_TOP2 + 1, index=idx)})
    cp_lo = pd.DataFrame({"top2": pd.Series(E.CROWD_TOP2 - 1, index=idx)})
    nr    = pd.Series(E.CROWD_NARROW + 1, index=idx)
    nr_lo = pd.Series(E.CROWD_NARROW - 1, index=idx)
    chk("黑框门槛用 CROWD_TOP2/CROWD_NARROW（越过则触发）",
        bool(E.build_alerts(calm, pd.DataFrame(index=idx), crowd_pct=cp, narrow=nr, ndx=px)["crowd"]
             .iloc[E.PERSIST:].all()))
    chk("黑框：上涨拥挤度不够则不触发",
        not E.build_alerts(calm, pd.DataFrame(index=idx), crowd_pct=cp,
                           narrow=nr_lo, ndx=px)["crowd"].any())
    chk("黑框：TOP2 抱团分位不够则不触发",
        not E.build_alerts(calm, pd.DataFrame(index=idx), crowd_pct=cp_lo,
                           narrow=nr, ndx=px)["crowd"].any())
    chk("黑框：拿不到上涨拥挤度时不触发",
        not E.build_alerts(calm, pd.DataFrame(index=idx), crowd_pct=cp, ndx=px)["crowd"].any())
    # 抱团闸门优先读 topshare（前 CROWD_TOP_FRAC 个股成交额占比），取不到才退回 top2。
    # 两列给相反的值，看哪一列说了算。
    both_hi = pd.DataFrame({"top2":      pd.Series(E.CROWD_TOP2 - 1, index=idx),
                            "topshare":  pd.Series(E.CROWD_TOP2 + 1, index=idx)})
    both_lo = pd.DataFrame({"top2":      pd.Series(E.CROWD_TOP2 + 1, index=idx),
                            "topshare":  pd.Series(E.CROWD_TOP2 - 1, index=idx)})
    chk("黑框抱团闸门优先用 topshare（topshare 够则触发，哪怕 top2 不够）",
        bool(E.build_alerts(calm, pd.DataFrame(index=idx), crowd_pct=both_hi,
                            narrow=nr, ndx=px)["crowd"].iloc[E.PERSIST:].all()))
    chk("黑框抱团闸门优先用 topshare（topshare 不够则不触发，哪怕 top2 够）",
        not E.build_alerts(calm, pd.DataFrame(index=idx), crowd_pct=both_lo,
                           narrow=nr, ndx=px)["crowd"].any())
    chk("缺 topshare 时退回 top2（与旧版行为一致）",
        bool(E.build_alerts(calm, pd.DataFrame(index=idx), crowd_pct=cp,
                            narrow=nr, ndx=px)["crowd"].iloc[E.PERSIST:].all()))
    # 橙线已取消：规则表里不应再有它，build_alerts 也不应再产出该键
    chk("橙线预警已取消（ALERTS 中无 narrow）",
        not any(r["key"] == "narrow" for r in E.ALERTS))
    chk("橙线预警已取消（build_alerts 不产出 narrow）",
        "narrow" not in E.build_alerts(calm, pd.DataFrame(index=idx), crowd_pct=cp, narrow=nr, ndx=px))
    # 确认天数：第 PERSIST 天才置位，之前为假（无前视）
    chk(f"红点需连续 {E.PERSIST} 日才置位",
        (not al["hot"].iloc[:E.PERSIST - 1].any()) and bool(al["hot"].iloc[E.PERSIST - 1]))


for f in (t_repricing, t_rr_pct_series, t_bear, t_alert_exclusive, t_compose_sell,
          t_narrow_neutral, t_topshare, t_alert_wiring):
    f()
print("\n新增用例全部通过" if ok else "\n新增用例有失败")


# ---- 杠杆温度（leverage.py）----
def t_leverage():
    import pandas as pd, numpy as np, engine as E, leverage as LV

    idx = pd.bdate_range("2020-01-01", periods=400)
    def frame(px, vol):
        return pd.DataFrame({"close": px, "rawclose": px, "volume": vol}, index=idx)

    print("\n11) 杠杆ETF两条腿")
    # 做多 100×10=1000，做空 50×10=500，指数ETF 20×250=5000
    longs = {"TQQQ": frame(pd.Series(100.0, index=idx), pd.Series(10.0, index=idx))}
    shorts = {"SQQQ": frame(pd.Series(50.0, index=idx), pd.Series(10.0, index=idx))}
    base = {"SPY": frame(pd.Series(20.0, index=idx), pd.Series(250.0, index=idx))}
    raw, meta = LV.letf_components(idx, longs, shorts, base)
    chk("多空比 = 做多成交额/杠杆总成交额", np.allclose(raw["ratio"].dropna(), 1000/1500*100))
    chk("交易强度 = 杠杆总成交额/指数ETF成交额", np.allclose(raw["intensity"].dropna(), 1500/5000*100))
    chk("两条腿都给了未平滑当日值", {"ratio_daily", "intensity_daily"} <= set(raw))
    # 成交额用未复权价：拆股当天价格减半、成交量翻倍，成交额应连续
    px2 = pd.Series([100.0]*200 + [50.0]*200, index=idx)
    vol2 = pd.Series([10.0]*200 + [20.0]*200, index=idx)
    raw2, _ = LV.letf_components(idx, {"TQQQ": frame(px2, vol2)}, shorts, base)
    chk("拆股不制造跳变（成交额用未复权价×成交量）",
        abs(raw2["ratio_daily"].iloc[199] - raw2["ratio_daily"].iloc[200]) < 1e-9)
    # 缺做空篮子时只剩强度，且分子只含做多
    raw3, meta3 = LV.letf_components(idx, longs, {}, base)
    chk("缺做空篮子：不出多空比", "ratio" not in raw3)
    chk("缺做空篮子：强度退化为只含做多", np.allclose(raw3["intensity"].dropna(), 1000/5000*100))

    print("12) 杠杆温度的合成")
    p = pd.DataFrame({"ratio": pd.Series(80.0, index=idx), "intensity": pd.Series(20.0, index=idx)})
    w = LV.LEV_W
    man = (80.0 * w["ratio"] + 20.0 * w["intensity"]) / (w["ratio"] + w["intensity"])
    chk(f"按 LEV_W 加权（多空比:强度 = {w['ratio']:g}:{w['intensity']:g}）",
        np.allclose(LV.temperature(p).dropna(), man), f"读数={LV.temperature(p).iloc[-1]:.1f}")
    chk("方向腿权重更高（3:1，选法见 leverage.py 注释）", w["ratio"] > w["intensity"])
    p2 = p.copy(); p2.loc[p2.index[-1], "intensity"] = np.nan
    chk("缺一项时按剩余权重归一（不补 50）", abs(LV.temperature(p2).iloc[-1] - 80.0) < 1e-9)
    chk("两项全缺 -> 空", bool(LV.temperature(pd.DataFrame(index=idx)).isna().all()))
    chk("权重就是 LEV_W 里写的那两项", sorted(LV.LEV_W) == ["intensity", "ratio"])
    # 多空比那一腿在 leverage.py 里算、在 engine 里被当成第六个分项显示，两边的平滑窗口
    # 必须一致，否则页面上的"杠杆多空比"与进温度的那条线会是两条不同的线。
    chk("两处平滑窗口没分叉（LEV_SMOOTH == TO_SMOOTH）", LV.LEV_SMOOTH == E.TO_SMOOTH,
        f"{LV.LEV_SMOOTH} vs {E.TO_SMOOTH}")

    print("13) 接线：减仓温度那一格换成杠杆温度")
    adj = pd.DataFrame({c: pd.Series(np.linspace(10, 90, len(idx)), index=idx) for c in E.ORDER})
    rawd = pd.DataFrame({"_narrow_neutral": pd.Series(50.0, index=idx)})
    lev = pd.Series(np.linspace(90, 10, len(idx)), index=idx)
    base_t = E.compose_sell(adj, rawd)
    swap_t = E.compose_sell(adj, rawd, lev_temp=lev)
    w = E.SELL_W["leverage"] / sum(E.SELL_W.values())
    chk("杠杆那一格确实被顶替（差值=权重×两者之差）",
        np.allclose((swap_t - base_t).dropna(), (w * (lev - adj["leverage"])).dropna()))
    chk("不传 lev_temp 时行为与旧版一致", np.allclose(base_t.dropna(),
        sum((rawd["_narrow_neutral"] if k == "narrow" else adj[k]) * v
            for k, v in E.SELL_W.items()).dropna() / sum(E.SELL_W.values())))
    chk("杠杆温度全空时该日不出减仓温度",
        bool(np.isnan(E.compose_sell(adj, rawd, lev_temp=pd.Series(np.nan, index=idx)).iloc[-1])))

    print("14) 杠杆温度无前视")
    rngv = np.random.default_rng(11)
    rawdf = pd.DataFrame({"leverage": pd.Series(rngv.normal(70, 5, len(idx)), index=idx),
                          "_lev_intensity": pd.Series(rngv.normal(20, 4, len(idx)), index=idx)})
    _, t1 = E.leverage_monitor(rawdf)
    tampered = rawdf.copy(); tampered.iloc[300:] = 999.0
    _, t2 = E.leverage_monitor(tampered)
    chk("改动第 300 天之后的输入不影响之前的读数",
        np.allclose(t1.iloc[:300].dropna(), t2.iloc[:300].dropna()))
    chk("分位与页面其余分项同尺（走 engine.rolling_pct）",
        np.allclose(E.leverage_monitor(rawdf)[0]["ratio"].dropna(),
                    E.rolling_pct(rawdf["leverage"]).dropna()))
    chk("温度落在 0-100", bool(t1.dropna().between(0, 100).all()))

t_leverage()
print("\n杠杆温度用例全部通过" if ok else "\n杠杆温度用例有失败")


def t_etf_universe():
    import fetch_sp500 as fetch
    import single_lev as SL

    chk("指数 ETF：抓取与引擎使用相同的多空清单",
        (fetch.LEV_LONG, fetch.LEV_SHORT) == (E.LEV_LONG, E.LEV_SHORT))
    new_shorts = {"QID", "SPXU", "FAZ", "TECS", "SDOW"}
    chk("指数 ETF：新增的五只反向 ETF 都抓取并计入做空侧",
        new_shorts <= set(fetch.ETFS) and new_shorts <= set(E.LEV_SHORT))
    names = {
        "MSFD": "Direxion Daily MSFT Bear 1X ETF",
        "MSFU": "Direxion Daily MSFT Bull 2X ETF",
        "MSFQ": "Tradr 2X Short MSFT Daily ETF",
        "MSFO": "Direxion Daily MSFT Bull 1X ETF",
        "PSQ": "Tradr 1X Short QQQ Daily ETF",
    }
    providers = "https://stockanalysis.com/etf/provider/"
    pages = {
        providers: '<a href="/etf/provider/example/">Issuer</a>',
        providers + "example/": "".join(
            f'<tr><td><a href="/etf/{ticker.lower()}/">{ticker}</a></td><td class="slw">{name}</td></tr>'
            for ticker, name in names.items()
        ),
    }
    chk("单股 ETF：自动发现收录 −1 倍，仍过滤 +1 倍和指数 ETF",
        SL.discover(pages.__getitem__, {"MSFT"}) ==
        {"MSFT": {"long": [["MSFU", 2.0]], "short": [["MSFD", -1.0], ["MSFQ", -2.0]]}})


t_etf_universe()


# ---- 增量合并 ----
def t_merge():
    import fetch_sp500 as FS
    loc = [[f"2026-08-{d:02d}", f"{100+d}", f"{100+d}", "1000"] for d in range(28, 0, -1)]
    # 1) 正常追加：新区间与本地重叠且刻度一致
    fresh = [["2026-09-01", "130", "130", "1000"]] + loc[:5]
    m, full = FS.merge_rows(loc, fresh)
    chk("增量：正常追加不触发全量", not full)
    chk("增量：新日期被并入", m[0][0] == "2026-09-01")
    chk("增量：旧历史被保留", len(m) == len(loc) + 1)
    chk("增量：结果按日期新到旧", all(m[i][0] > m[i+1][0] for i in range(len(m)-1)))
    # 2) 拆股：重叠区间复权价被整体改写 → 必须全量重拉
    split = [[r[0], f"{float(r[1])/4:g}", r[2], r[3]] for r in loc[:5]]
    _, full = FS.merge_rows(loc, split)
    chk("增量：复权刻度变化触发全量", full)
    # 3) 容差内的浮点噪声不该误判
    noise = [[r[0], f"{float(r[1])*(1+1e-6):g}", r[2], r[3]] for r in loc[:5]]
    _, full = FS.merge_rows(loc, noise)
    chk("增量：微小浮点差异不触发全量", not full)
    # 4) 本地太旧、与新区间毫无重叠 → 不能硬接
    gap = [["2027-01-05", "200", "200", "1000"]]
    _, full = FS.merge_rows(loc, gap)
    chk("增量：无重叠时拒绝拼接、退回全量", full)

t_merge()
print("\n增量用例全部通过" if ok else "\n增量用例有失败")

# ---- 成分股在册区间（members.py，2026-11-10）----
def t_members():
    import members as MB
    uni = {f"S{i:03d}": "工业" for i in range(500)}
    add = {s: None for s in uni}; add["S001"] = "2020-12-21"
    led, _ = MB.update({}, uni, add, "2026-11-10")
    idx = pd.to_datetime(["2020-12-18", "2020-12-21", "2026-11-09", "2026-11-10", "2026-11-11"])
    chk("在册：纳入日之前不在册、纳入日当天起在册", list(MB.active(led, "S001", idx)) == [False, True, True, True, True])
    chk("在册：纳入日未知的按一直在册", MB.active(led, "S000", idx).all())
    chk("在册：台账里没有的代码按一直在册", MB.active(led, "ZZZ", idx).all())
    # 剔除：保留条目，剔除日当天起不在册
    uni2 = {s: v for s, v in uni.items() if s != "S001"}; uni2["NEW"] = "金融"
    led2, notes = MB.update(led, uni2, {"NEW": "2026-11-10"}, "2026-11-10")
    chk("在册：被剔除的留在台账里，只算到剔除日前一天",
        "S001" in led2 and list(MB.active(led2, "S001", idx)) == [False, True, True, False, False])
    chk("在册：新成员只从纳入日算起", list(MB.active(led2, "NEW", idx)) == [False, False, False, True, True])
    chk("在册：更新不改动传入的旧台账", led["S001"]["spans"] == [["2020-12-21", None]])
    # 已记下的纳入日不跟着维基百科改
    led3, _ = MB.update(led2, uni2, {"NEW": "2019-01-01"}, "2026-11-11")
    chk("在册：已记下的纳入日不再改", led3["NEW"]["spans"] == [["2026-11-10", None]])
    # 重新纳入：新开一段；名单抖动（纳入日不晚于剔除日）：接回原区间
    led4, _ = MB.update(led2, dict(uni2, S001="工业"), {"S001": "2027-03-01"}, "2027-03-01")
    chk("在册：重新纳入新开一段", led4["S001"]["spans"] == [["2020-12-21", "2026-11-10"], ["2027-03-01", None]])
    led5, _ = MB.update(led2, dict(uni2, S001="工业"), {"S001": "2020-12-21"}, "2026-11-11")
    chk("在册：名单抖动接回原区间", led5["S001"]["spans"] == [["2020-12-21", None]])
    # 名单解析坏了（只数太少）：台账不动
    led6, notes = MB.update(led2, {"S000": "工业"}, {}, "2026-11-12")
    chk("在册：名单过短时台账不动", led6 is led2 and len(notes) == 1)

t_members()
print("\n在册区间用例全部通过" if ok else "\n在册区间用例有失败")

# ---- 二次顶并行状态与预登记（2026-11-11 冻结）----
def t_retest():
    import alt_engine as A
    import make_alt_page as M
    import os
    from pathlib import Path
    import tempfile
    from unittest.mock import patch

    print("\n16) 二次顶：冻结规则与无前视")
    cal = pd.bdate_range("2026-01-01", periods=700)
    v = np.full(len(cal), 91.0)
    v[:260] = np.linspace(80, 99, 260)
    v[260], v[261:270] = 100, 99
    v[270:300] = np.linspace(88, 99, 30)
    v[300:360], v[360:380] = np.linspace(102, 104, 60), 98
    px = pd.Series(v, index=cal)
    red = pd.Series(False, index=cal); red.iloc[260] = True
    blank = pd.Series(False, index=cal)
    date = lambda i: f"{cal[i]:%Y-%m-%d}"
    state = A.retest_state(px, blank, red)
    r = state["periods"][0]
    chk("二次顶：参考顶/确认/进入/首次触发/结束正确", len(state["periods"]) == 1 and
        (r["top"], r["confirm"], r["entry"], r["trigger"], r["end"], r["reason"]) ==
        (date(260), date(270), date(300), date(360), date(380), "二次见顶确认"))
    chk("二次顶：只记首次触发，结束日收盘后退出", state["trigger"].sum() == 1 and
        state["observing"].iloc[300:380].all() and not state["observing"].iloc[380:].any())
    solid = A.retest_state(px, red, blank)["periods"]
    chk("二次顶：只认实心或空心均可，无红点不进入", len(solid) == 1 and solid[0]["trigger"] == r["trigger"] and
        not A.retest_state(px, blank, blank)["periods"])
    # 等号边界与首次重回：15%不准入，之后修复不再重试。
    deep = px.copy(); deep.iloc[270] = 85
    chk("二次顶：回撤恰好15%不进入，首次重回不合格不重试", not A.retest_state(deep, red, blank)["periods"])
    equal = px.copy(); equal.iloc[300] = 100
    chk("二次顶：平旧顶不算重回", A.retest_state(equal, red, blank)["periods"][0]["entry"] == date(301))
    breakout = px.copy(); breakout.iloc[330] = 110; breakout.iloc[331] = 111
    br = A.retest_state(breakout, red, blank)["periods"][0]
    chk("二次顶：高于旧顶10%才突破，突破后不再触发", br["end"] == date(331) and br["reason"] == "突破" and br["trigger"] is None)
    together = px.copy(); together.iloc[360:380] = 105; together.iloc[380] = 105 * (1-A.RETEST_DD)
    tr = A.retest_state(together, red, blank)
    chk("二次顶：回落恰好11%确认，结束日先触发再结束", tr["periods"][0]["trigger"] == date(380) and
        tr["periods"][0]["end"] == date(380) and bool(tr["trigger"].iloc[380]) and not tr["observing"].iloc[380])
    expiry = px.copy(); expiry.iloc[300:] = 99; expiry.iloc[512:] = 102
    er = A.retest_state(expiry, red, blank)["periods"][0]
    late = expiry.copy(); late.iloc[512] = 99
    chk("二次顶：顶后252日可进入，第253日不进入，378日到期", er["entry"] == date(512) and
        er["end"] == date(638) and er["reason"] == "到期" and not A.retest_state(late, red, blank)["periods"])
    fast = px.copy(); fast.iloc[261] = 88; fast.iloc[262:] = 102
    future = blank.copy(); future.iloc[263] = True
    chk("二次顶：极快重回不偷看顶后5日未来红点", not A.retest_state(fast, future, blank)["periods"])
    prefix_ok = True
    for stop in (260, 261, 270, 271, 300, 301, 340, 360, 361, 380, 381, 500, 700):
        part = A.retest_state(px.iloc[:stop], blank.iloc[:stop], red.iloc[:stop])
        prefix_ok &= part["observing"].equals(state["observing"].iloc[:stop]) and part["trigger"].equals(state["trigger"].iloc[:stop])
    changed = px.copy(); changed.iloc[380:] = 1000
    altered = A.retest_state(changed, red, blank)
    chk("二次顶：前缀截断及篡改未来价格均不改过去状态/触发", prefix_ok and
        altered["observing"].iloc[:380].equals(state["observing"].iloc[:380]) and
        altered["trigger"].iloc[:380].equals(state["trigger"].iloc[:380]))
    chk("二次顶：空输入返回空状态", not A.retest_state(px.iloc[:0], blank, blank)["periods"])

    print("17) 二次顶：隔离登记与判定")
    with tempfile.TemporaryDirectory(prefix="retest-unit-") as tmp:
        path = Path(tmp)/"_二次顶预登记.csv"
        with patch.object(M, "RETEST_CSV", str(path)), patch.dict(os.environ, {}, clear=False), patch.object(A, "RETEST_FROM", date(300)):
            os.environ.pop("ALT_SNAPSHOT", None)
            M.retest_reg(state, px, A, write=True)
            chk("二次顶：本地即使误传write=True也不创建登记", not path.exists())
            os.environ["ALT_SNAPSHOT"] = "1"
            M.retest_reg(state, px, A, write=False)
            chk("二次顶：非生产write=False在CI环境也不创建登记", not path.exists())
            before = A.retest_state(px.iloc[:350], red.iloc[:350], blank.iloc[:350])
            out = M.retest_reg(before, px.iloc[:350], A, write=True)
            entered = path.read_bytes()
            chk("二次顶：起算日等于进入日，旧参考顶允许登记", len(out["rows"]) == 1 and out["rows"][0]["event"] == "进入")
            out = M.retest_reg(state, px, A, write=True)
            appended = path.read_bytes()
            chk("二次顶：后续首次触发只追加，原有字节不改写", appended.startswith(entered) and len(out["rows"]) == 2 and out["rows"][1]["event"] == "触发")
            M.retest_reg(state, px, A, write=True)
            chk("二次顶：同截止日重跑不重复登记", path.read_bytes() == appended)
            isolated = M.retest_reg(state, px, A, write=True, production=False)
            chk("二次顶：非生产数据不混入正式登记，也不能写入", not isolated["rows"] and path.read_bytes() == appended)
            old = M.retest_load()
            saved = M.retest_registered(old)
            locked = A.retest_state(px, blank, blank, registered=saved)
            chk("二次顶：红点修订后保留已登记进入/首次触发", locked["periods"][0]["entry"] == r["entry"] and locked["periods"][0]["trigger"] == r["trigger"])
            revised = px.copy(); revised.iloc[350] = 80
            kept = A.retest_state(revised, blank, blank, registered=saved)
            chk("二次顶：价格修订提前结束也不抹掉已登记触发", kept["periods"][0]["trigger"] == r["trigger"] and bool(kept["trigger"].loc[cal[360]]))
            with patch.object(A, "RETEST_FROM", date(301)), patch.object(M, "RETEST_CSV", str(Path(tmp)/"other.csv")):
                earlier = M.retest_reg(state, px, A, write=True)
                chk("二次顶：起算日前进入的轮次，起算日后触发仍不登记", not earlier["rows"])
            shifted = {"periods": [{**r, "top": date(261)}]}
            M.retest_reg(shifted, px, A, write=True)
            chk("二次顶：参考顶日期修订不重复登记", path.read_bytes() == appended)
            # 入口当天就已有触发的补记，仍按进入、触发两条顺序记录。
            with patch.object(M, "RETEST_CSV", str(Path(tmp)/"catchup.csv")):
                catchup = M.retest_reg(state, px, A, write=True)
                chk("二次顶：漏跑可补记进入与触发，结果只评满63日", [x["event"] for x in catchup["rows"]] == ["进入", "触发"] and
                    catchup["rows"][1]["fwd"] is not None and catchup["rows"][1]["low"] is not None)
                chk("二次顶：未满63日不评价", A.retest_judge([cal[360]], px.iloc[:400])["n_known"] == 0)
    with patch.object(A, "RETEST_FROM", date(0)):
        firsts = list(cal[[300, 320, 340, 360, 380]])
        j = A.retest_judge(firsts, px)
        repeat = A.retest_judge(firsts, px)
        chk("二次顶：满5轮评判，固定随机种子可复现", j == repeat and j["n_known"] == 5 and j["p"] is not None and j["verdict"] in ("通过", "未通过"))
        flat = pd.Series(100.0, index=cal)
        jf = A.retest_judge(firsts, flat)
        chk("二次顶：随机收益平局算不利一边，p=1未通过", jf["p"] == 1 and jf["verdict"] == "未通过")
        chk("二次顶：不足5轮保持累积中", A.retest_judge(firsts[:4], px)["verdict"] == "累积中")
    chk("二次顶：起算日与冻结参数固定", (A.RETEST_FROM, A.RETEST_ENTRY_DAYS, A.RETEST_EXTRA_DAYS,
        A.RETEST_DD_LIMIT, A.RETEST_BREAKOUT, A.RETEST_DD, A.RETEST_MA, A.RETEST_FWD) ==
        ("2026-11-12", 252, 126, .15, .10, .11, 50, 63))

t_retest()
print("\n二次顶用例全部通过" if ok else "\n二次顶用例有失败")


def t_threshold_precision():
    import alt_engine as A
    import make_alt_page as M
    from pathlib import Path
    import tempfile
    from unittest.mock import patch

    print("\n18) 红点门槛精度与历史登记")
    cal = pd.bdate_range("2026-09-25", periods=80)
    temp = pd.Series(90.0, index=cal)
    values = {"hot": pd.Series(False, index=cal), "hot_ad": pd.Series(False, index=cal),
              "th_ad": pd.Series(81.12345, index=cal), "fwd": pd.Series(np.nan, index=cal),
              "th_red": pd.Series(82.6543, index=cal)}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "prereg.csv"
        path.write_text("信号,首日,温度,门槛,登记时间\n固定门槛,2026-09-25,90.0,82.1,2026-09-25 16:00\n", encoding="utf-8")
        with patch.object(M, "PREREG_CSV", str(path)):
            original = path.read_bytes()
            old = M.prereg(values, temp, A, log=True)
            chk("登记：历史门槛82.1及原有字节保留", path.read_bytes() == original and old["rows"][0]["th"] == 82.1)
            values["hot"].iloc[60] = True
            values["hot_ad"].iloc[60] = True
            out = M.prereg(values, temp, A, log=True)
            new_rows = out["rows"][1:]
            chk("登记：实心红点记当天滚动门槛（两位小数）", new_rows[0]["th"] == 82.65 and path.read_bytes().startswith(original))
            chk("登记：自适应门槛沿用一位小数", new_rows[1]["th"] == 81.1)
            appended = path.read_bytes()
            M.prereg(values, temp, A, log=True)
            chk("登记：新门槛重跑只读已有记录", path.read_bytes() == appended)

        snap = pd.DataFrame({"红点温度": np.arange(len(cal), dtype=float) + 50,
                             "红点门槛": 82.65, "自适应门槛": 81.1,
                             "实心红点": 0, "空心红点": 0}, index=cal)
        close = pd.Series(100.0, index=cal)
        recall_path = Path(tmp) / "recall.csv"
        with patch.object(M, "RECALL_CSV", str(recall_path)), \
                patch.object(A, "drawdown_tops", return_value=[(cal[20], cal[30])]):
            out = M.recall_reg(snap, close, A, write=True)
            chk("漏报登记：固定门槛保留快照的82.65", out["rows"][0]["th"] == 82.65)
            original = recall_path.read_bytes()
            snap["红点门槛"] = 90.0
            old = M.recall_reg(snap, close, A, write=True)
            chk("漏报登记：快照修订不改原门槛或字节", recall_path.read_bytes() == original and old["rows"][0]["th"] == 82.65)
            with patch.object(M, "RECALL_CSV", str(Path(tmp) / "missing.csv")):
                snap["红点门槛"] = np.nan
                missing = M.recall_reg(snap, close, A, write=True)
                chk("漏报登记：缺失的固定门槛保留为空", missing["rows"][0]["th"] is None)


t_threshold_precision()


def t_erp_point_in_time():
    """ERP 按当时可见的盈利重建（2026-12-15）：季度从可用日起才可见、窗口按当天版本重算、W 打折、发布记录。"""
    print("ERP 发布时间口径")
    import tempfile, alt_engine as A, fetch_sp500 as F
    from pathlib import Path
    idx = pd.bdate_range("2019-01-01", "2021-12-31")
    months = pd.date_range("2017-01-31", "2021-12-31", freq="ME")
    eps = pd.Series(np.linspace(100, 160, len(months)), index=months)
    eps[eps.index >= "2020-01-31"] = np.linspace(150, 90, (eps.index >= "2020-01-31").sum())   # 2020 起盈利下滑
    spx = pd.Series(3000.0, index=idx) * (1 + 0.1 * np.sin(np.arange(len(idx)) / 40))
    y = pd.Series(2.0, index=idx)
    r = E.erp_point_in_time(idx, eps, spx, y, log={}, lag=75)
    q = pd.Timestamp("2020-03-31")
    chk("季末 + 75 天以前看不到该季度", r.loc[:q + pd.Timedelta(days=74), "period"].max() < q)
    chk("季末 + 75 天起可见", r.loc[q + pd.Timedelta(days=75):"2020-07-01", "period"].min() == q)
    d = pd.Timestamp("2020-05-15")
    vis = r.loc[d, "period"]
    chk("当天只用可见季末的值，之后持平", abs(r.loc[d, "eps"] - eps[vis]) < 1e-12)
    # 独立实现：用当天可见的表重算整个 252 日窗口
    i = idx.get_loc(d)
    sub = idx[i - 251:i + 1]
    ev = eps[eps.index <= vis]
    e = ev.reindex(sub.union(ev.index)).ffill().reindex(sub)
    w = (e / spx[sub] * 100 - y[sub]).to_numpy()
    ref = ((w < w[-1]).sum() + 0.5 * (w == w[-1]).sum()) / 252 * 100
    chk("分位按当天版本重算窗口", abs(r.loc[d, "pct"] - ref) < 1e-9, f"{r.loc[d, 'pct']:.3f} vs {ref:.3f}")
    g = eps[vis] / eps[vis - pd.DateOffset(years=1) + pd.offsets.MonthEnd(0)] - 1
    chk("W = clip(1 + g/0.20, 0, 1)", abs(r.loc[d, "w"] - np.clip(1 + g / 0.2, 0, 1)) < 1e-12, f"g={g:.3f}")
    chk("盈利增长时 W = 1", r.loc["2019-06-03", "w"] == 1.0)
    log = {q: pd.Timestamp("2020-04-20")}
    r2 = E.erp_point_in_time(idx, eps, spx, y, log=log, lag=75)
    chk("有发布记录时按记录的首次看到日", r2.loc["2020-04-20", "period"] == q and r2.loc["2020-04-17", "period"] < q)
    erp = pd.Series([10.0, 40.0, 70.0, 30.0])
    wser = pd.Series([1.0, 0.5, 0.0, np.nan])
    got = A.blue_erp_judge(erp, wser).tolist()
    chk("blue_erp_judge：封顶 50 后按 W 打折，W 缺失按 1", np.allclose(got, [10.0, 45.0, 50.0, 30.0]), str(got))
    chk("blue_erp_judge：不传 W 即旧口径", np.allclose(A.blue_erp_judge(erp).tolist(), [10, 40, 50, 30]))
    with tempfile.TemporaryDirectory() as tmp:
        p = str(Path(tmp) / "log.csv")
        nom = [["2020-06-30", "100"], ["2020-05-31", "99"], ["2020-03-31", "98"]]
        n1 = F.update_eps_log(nom, path=p, today="2020-09-01")
        t = pd.read_csv(p, dtype=str).fillna("")
        chk("建档：只记季末行，首次看到留空", n1 == 2 and (t["首次看到"] == "").all(), str(t.values.tolist()))
        n2 = F.update_eps_log([["2020-09-30", "101"]] + nom, path=p, today="2020-11-20")
        n3 = F.update_eps_log([["2020-09-30", "105"]] + nom, path=p, today="2020-11-27")
        t = pd.read_csv(p, dtype=str).fillna("")
        chk("新季度记首次看到日；修订另起一行、不改首次看到", n2 == 1 and n3 == 1
            and t.iloc[2]["首次看到"] == "2020-11-20" and t.iloc[3]["首次看到"] == "" and "修订" in t.iloc[3]["说明"])
        chk("引擎读发布记录：修订行不改可用日", E.load_eps_log(p) == {pd.Timestamp("2020-09-30"): pd.Timestamp("2020-11-20")})
        chk("同一天重跑不重复追加", F.update_eps_log([["2020-09-30", "105"]] + nom, path=p, today="2020-11-27") == 0)
        n4 = F.update_eps_log([["2020-12-31", "110"], ["2020-09-30", "105"]] + nom, path=p, today="2021-04-01",
                              avail={"2020-12-31": "2021-03-16", "2020-09-30": "2020-12-14"})
        lg = E.load_eps_log(p)
        chk("手工补录：按正常发布时间可用，不按补录日；已记更早的不动", n4 == 1
            and lg[pd.Timestamp("2020-12-31")] == pd.Timestamp("2021-03-16")
            and lg[pd.Timestamp("2020-09-30")] == pd.Timestamp("2020-11-20"), str(lg))
        mp = str(Path(tmp) / "m.csv")
        open(mp, "w", encoding="utf-8").write("所属期,TTM名义EPS,公布日,来源\n2026-09-30,316.8,,x\n2026-06-30,295,2026-09-01,y\n")
        chk("manual_avail：没填公布日按季末 + 75 天", F.manual_avail(mp) == {"2026-09-30": "2026-12-14", "2026-06-30": "2026-09-01"})
        m2 = str(Path(tmp) / "l2.csv")
        open(m2, "w", encoding="utf-8").write("所属期,名义EPS,首次看到,说明,记录时间\n2026-09-30,316.8000,2026-12-15,新季度,x\n")
        F.update_eps_log([["2026-09-30", "316.8"]], path=m2, today="2026-12-16", avail={"2026-09-30": "2026-12-14"})
        chk("更正：已按补录日记过的季度改为季末 + 75 天", E.load_eps_log(m2) == {pd.Timestamp("2026-09-30"): pd.Timestamp("2026-12-14")})


t_erp_point_in_time()


def t_eps_manual():
    """multpl 抓不到时，用 _EPS手工补录.csv 接上新季度（2026-12-15）。"""
    print("EPS 手工补录")
    import tempfile, fetch_sp500 as F
    from pathlib import Path
    nom = [["2026-07-31", "300"], ["2026-06-30", "295.4"], ["2026-05-31", "284.1"], ["2026-03-31", "261.7"]]
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "m.csv"
        p.write_text("所属期,TTM名义EPS,公布日,来源\n2026-09-30,310,2026-12-10,S&P\n2026-06-30,999,,\n"
                     "2026-08-31,5,,\nbad,1,,\n2026-12-31,316,,\n", encoding="utf-8")
        m = F.load_manual_eps(str(p))
        chk("只读季末行、跳过坏行", m == [("2026-06-30", 999.0), ("2026-09-30", 310.0), ("2026-12-31", 316.0)], str(m))
        out, added = F.extend_eps(nom, m)
        d = {k: float(v) for k, v in out}
        chk("已有季度不覆盖", d["2026-06-30"] == 295.4)
        chk("季末之后的零散月份去掉、按两季末插值", "2026-07-31" in d and abs(d["2026-07-31"] - (295.4 + (310 - 295.4) / 3)) < 1e-3
            and abs(d["2026-08-31"] - (295.4 + 2 * (310 - 295.4) / 3)) < 1e-3, str(sorted(d.items())[-7:]))
        chk("补上两个季度、表仍新到旧", added == ["2026-09-30", "2026-12-31"] and out[0][0] == "2026-12-31"
            and d["2026-11-30"] > d["2026-10-31"] > 310)
        chk("没有补录时原样返回", F.extend_eps(nom, [])[1] == [])


t_eps_manual()


def t_eps_bottomup():
    print("\n[EPS 自下而上推算]")
    import eps_bottomup as BU
    import fetch_sp500 as F
    chk("财报季末归日历季度：苹果 9-26→Q3、零售 10-31→Q3、1-31→Q4", BU.calq("2026-09-26") == (2026, 3)
        and BU.calq("2026-10-31") == (2026, 3) and BU.calq("2027-01-31") == (2026, 4))
    dk = ["2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31", "2025-09-30"]
    recs = {"a": {"datekey": dk, "ni": [12, 10, 10, 10, 10], "cur": "USD"},
            "b": {"datekey": dk, "ni": [5, 5, 5, 5, 5], "cur": "USD"}}
    members = [("a", "A", 0.5, 1000.0), ("b", "B", 0.5, 400.0)]
    v, note = BU.estimate(members, recs, "2026-06-30", 100.0, "2026-09-30")
    exp = 100 * (0.5 * 42 / 1000 + 0.5 * 20 / 400) / (0.5 * 40 / 1000 + 0.5 * 20 / 400)
    chk("环比推算 = 上季 EPS × 本季/上季加权收益率", v is not None and abs(v - exp) < 1e-9, note)
    recs["b"] = {"datekey": dk[1:], "ni": [5, 5, 5, 5], "cur": "USD"}
    v2, note2 = BU.estimate(members, recs, "2026-06-30", 100.0, "2026-09-30")
    chk("本季覆盖不足不出数", v2 is None and "覆盖不足" in note2, note2)
    chk("只推相邻一季", BU.estimate(members, recs, "2026-03-31", 100.0, "2026-09-30")[0] is None)
    chk("下一季末", F._next_qend("2026-09-30") == "2026-12-31" and F._next_qend("2026-12-31") == "2027-03-31")
    nom = [["2026-06-30", "100"], ["2026-03-31", "98"]]
    def boom(u): raise AssertionError("不该联网")
    chk("季末后不满 60 天不推算、不联网", F.bottomup_next(nom, today="2026-11-20", get_fn=boom, force=True) == (nom, []))
    chk("本地运行（非流水线、未设 EPS_BU）不推算", F.bottomup_next(nom, today="2027-01-20", get_fn=boom) == (nom, []))


t_eps_bottomup()


# ---- 宽度背离（橙色线段，2026-12-18 冻结）----
def _breadth_synth(seed=7, n=1500, k=40, div=40, at_high=True):
    """合成数据：前面健康上涨；最后 div 天 30 只股票下跌、10 只上涨。at_high=True 时纳指这段天天创新高，
    False 时纳指同样在涨，但比一年高点低 15% 左右。"""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2015-01-01", periods=n)
    drift = np.full((n, k), 0.0006)
    drift[-div:, :30], drift[-div:, 30:] = -0.006, 0.004
    r = drift + rng.normal(0, 0.012, (n, k)) + rng.normal(0, 0.006, (n, 1))
    const = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=cal, columns=[f"S{i:02d}" for i in range(k)])
    nv = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.009, n)))
    base = nv[:-div].max() if at_high else nv[-div - 1] * 0.85
    nv[-div:] = base * 1.001 ** np.arange(1, div + 1)
    ndx = pd.Series(nv, index=cal)
    rsp = pd.Series(100 * np.exp(np.cumsum(np.log(const / const.shift(1)).fillna(0).mean(axis=1))), index=cal)
    member = pd.DataFrame(True, index=cal, columns=const.columns)
    return const, member, ndx, ndx.copy(), rsp


def t_breadth():
    import os, tempfile
    from pathlib import Path
    from unittest.mock import patch
    import breadth_signal as BS
    import alt_engine as A
    import make_alt_page as M

    print("\n[宽度背离] 读数、条件分位、亮灯规则与无前视")
    # 1) 六项读数 vs 逐日独立实现：带缺数（晚上市）与在册空档
    rng = np.random.default_rng(3)
    cal = pd.bdate_range("2020-01-01", periods=420)
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, .015, (420, 12)), axis=0)), index=cal,
                      columns=[f"T{i}" for i in range(12)])
    px.iloc[:150, 3] = np.nan                       # 晚上市
    mem = pd.DataFrame(True, index=cal, columns=px.columns)
    mem.iloc[:300, 5] = False                       # 300 日才进名单
    mem.iloc[350:, 7] = False                       # 350 日被剔除
    spy = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, .01, 420))), index=cal)
    rsp = spy * np.exp(np.cumsum(rng.normal(0, .003, 420)))
    got = BS.measures(px, mem, spy, rsp)
    v, mv = px.to_numpy(), mem.to_numpy()

    def share_at(i, test, win):
        hit = tot = 0
        for j in range(v.shape[1]):
            w = v[i - win + 1: i + 1, j] if i >= win - 1 else None
            if not mv[i, j] or np.isnan(v[i, j]) or w is None or np.isnan(w).any():
                continue
            tot += 1
            hit += bool(test(v[i, j], w))
        return np.nan if tot == 0 else hit / tot * 100

    ref = {"ma50": lambda i: share_at(i, lambda c, w: c > w.mean(), 50),
           "ma200": lambda i: share_at(i, lambda c, w: c > w.mean(), 200),
           "near10": lambda i: share_at(i, lambda c, w: c >= w.max() * .9, 252)}
    hl = lambda i: share_at(i, lambda c, w: c >= w.max(), 252) - share_at(i, lambda c, w: c <= w.min(), 252)
    days = [260, 299, 300, 349, 350, 419]
    err = max(abs(got[k].iloc[i] - f(i)) for k, f in ref.items() for i in days)
    err_hl = max(abs(got["hl20"].iloc[i] - np.mean([hl(t) for t in range(i - 19, i + 1)])) for i in days if i >= 270)
    adv = np.zeros(420)
    for i in range(1, 420):
        a = d = n = 0
        for j in range(v.shape[1]):
            if mv[i, j] and mv[i - 1, j] and not np.isnan(v[i, j]) and not np.isnan(v[i - 1, j]):
                n += 1; a += v[i, j] > v[i - 1, j]; d += v[i, j] < v[i - 1, j]
        adv[i] = (a - d) / n * 100 if n else 0
    adl = pd.Series(np.cumsum(adv), index=cal)
    err_adl = (got["adl"] - (adl - adl.rolling(252, min_periods=252).max())).abs().max()
    ew = rsp / spy
    err_ew = (got["ew63"] - (ew / ew.shift(63) - 1) * 100).abs().max()
    chk("宽度背离：六项读数与逐日独立实现一致（含晚上市、进出名单）",
        err < 1e-9 and err_hl < 1e-9 and err_adl < 1e-9 and err_ew < 1e-9,
        f"均线/高点 {err:.1e} 新高新低 {err_hl:.1e} 涨跌线 {err_adl:.1e} 等权 {err_ew:.1e}")

    # 2) 条件分位：只拿过去 win 日里 gate 为真的日子，不含当天，mean-rank 口径
    x = pd.Series(rng.normal(size=500), index=pd.bdate_range("2020-01-01", periods=500))
    g = pd.Series(rng.random(500) < .4, index=x.index)
    cp = BS.cond_pct(x, g, win=60, min_ref=10)
    refp = []
    for i in range(500):
        rr = [x.iloc[j] for j in range(max(0, i - 60), i) if g.iloc[j]]
        refp.append(sps.percentileofscore(rr, x.iloc[i], kind="mean") if len(rr) >= 10 else np.nan)
    refp = pd.Series(refp, index=x.index)
    chk("条件分位与 scipy（只取 gate 日、不含当天）一致",
        bool(((cp - refp).abs().max() < 1e-9) and cp.isna().equals(refp.isna())))
    y = pd.Series(np.arange(30, dtype=float), index=x.index[:30])
    chk("条件分位：当天不进参照（创新高 = 100，不是 (n−0.5)/n）",
        BS.cond_pct(y, pd.Series(True, index=y.index), win=60, min_ref=5).iloc[-1] == 100)
    chk("条件分位：参照日不足 min_ref 天不出数",
        BS.cond_pct(y, pd.Series(True, index=y.index), win=60, min_ref=5).iloc[:5].isna().all())

    # 3) 亮灯：分数 ≥ 门槛（等号算）且纳指在高位，连 3 日；段与段相隔 > 30 个交易日才分开
    ix = pd.bdate_range("2024-01-01", periods=8)
    sc = pd.Series([80, 80, 80, 79.9, 90, 90, 90, 90], index=ix, dtype=float)
    gt = pd.Series([True] * 5 + [False] + [True] * 2, index=ix)
    chk("亮灯：恰好 80 连 3 日亮；中间一天不在高位就断",
        BS.flag_of(sc, gt).tolist() == [False, False, True, False, False, False, False, False])
    fl = pd.Series(False, index=pd.bdate_range("2024-01-01", periods=100))
    fl.iloc[[0, 30, 61, 62]] = True
    chk("分段：相隔 30 日同一段，31 日另起一段", [(a, n) for a, _, n in BS.episodes(fl)] == [(fl.index[0], 2), (fl.index[61], 2)])
    chk("纳指在高位：距一年最高不到 2%，不满一年不判",
        (lambda gg: not gg.iloc[250] and bool(gg.iloc[251]) and bool(gg.iloc[252]) and not gg.iloc[253])(
            BS.gate_of(pd.Series([100.0] * 252 + [98.01, 97.99], index=pd.bdate_range("2020-01-01", periods=254)))[0]))

    # 4) 合成的「指数新高、多数股票掉队」：亮；同样的掉队但指数离高点 15%：不亮
    syn = _breadth_synth()
    b = BS.compute_from(*syn)
    f = b["flag"]
    chk("合成背离：指数新高、四分之三股票下跌 → 亮，之前几乎不亮",
        f.iloc[-20:].mean() >= .9 and f.iloc[:-45].mean() < .05, f"最后20日亮 {f.iloc[-20:].mean():.2f}，之前 {f.iloc[:-45].mean():.3f}")
    b_low = BS.compute_from(*_breadth_synth(at_high=False))
    chk("合成背离：同样掉队但纳指离一年高点 15% → 不亮（分数照算）",
        not b_low["flag"].iloc[-40:].any() and b_low["score"].iloc[-1] > 80, f"分数 {b_low['score'].iloc[-1]:.1f}")
    chk("任一项缺读数当天不出分", b["score"].isna().equals(b["pct"].isna().any(axis=1)))

    # 5) 无前视：截断重算与篡改未来，过去的分数与亮灯不变
    const, member, ndx, spy_s, rsp_s = syn
    same = True
    for stop in (1300, 1462, 1470, 1490):
        part = BS.compute_from(const.iloc[:stop], member.iloc[:stop], ndx.iloc[:stop], spy_s.iloc[:stop], rsp_s.iloc[:stop])
        same &= part["score"].equals(b["score"].iloc[:stop]) and part["flag"].equals(b["flag"].iloc[:stop])
    c2, n2 = const.copy(), ndx.copy()
    c2.iloc[1470:] *= 3; n2.iloc[1470:] /= 2
    alt = BS.compute_from(c2, member, n2, n2.copy(), rsp_s)
    chk("无前视：截断重算、篡改未来价格，过去的分数与亮灯都不变", same and
        alt["score"].iloc[:1470].equals(b["score"].iloc[:1470]) and alt["flag"].iloc[:1470].equals(b["flag"].iloc[:1470]))

    print("[宽度背离] 预先登记、抓顶与快照")
    close = ndx
    ep = BS.episodes(b["flag"])
    first = ep[-1][0]
    with tempfile.TemporaryDirectory(prefix="breadth-unit-") as tmp:
        path = Path(tmp) / "_宽度背离预登记.csv"
        with patch.object(M, "BREADTH_CSV", str(path)), patch.object(BS, "REG_FROM", f"{first - pd.Timedelta(days=1):%Y-%m-%d}"):
            out = M.breadth_reg(b, close, BS, write=False)
            chk("登记：本地（write=False）不创建文件", not path.exists() and not out["rows"])
            one = dict(b, flag=b["flag"].copy())
            one["flag"].iloc[-10:] = False
            M.breadth_reg(one, close, BS, write=True)
            head = path.read_bytes()
            out = M.breadth_reg(one, close, BS, write=True)
            chk("登记：起算日后的段首日只记一次，重跑不重复", len(out["rows"]) == 1 and out["rows"][0]["date"] == f"{first:%Y-%m-%d}"
                and path.read_bytes() == head)
            moved = dict(b, flag=b["flag"].shift(2, fill_value=False))
            M.breadth_reg(moved, close, BS, write=True)
            chk("登记：数据修订让首日挪两天，45 天内算同一段", path.read_bytes() == head)
            ix2 = b["flag"].index
            more = pd.concat([b["flag"], pd.Series(False, index=pd.bdate_range(ix2[-1] + pd.Timedelta(days=1), periods=80))])
            more.iloc[-3:] = True
            ext = {k: (v.reindex(more.index) if hasattr(v, "reindex") else v) for k, v in b.items()}
            ext["flag"] = more
            cl2 = close.reindex(more.index).ffill()
            out = M.breadth_reg(ext, cl2, BS, write=True)
            chk("登记：新的一段只追加，原有字节不改写", len(out["rows"]) == 2 and path.read_bytes().startswith(head))
            chk("登记：不满 63 日的结果留空", out["rows"][-1]["low"] is None)
            reg = pd.read_csv(path, dtype=str)
            chk("登记表：表头固定", list(reg.columns) == M.BREADTH_COLS)

    gate = BS.gate_of(close)[0]
    with patch.object(BS, "REG_FROM", f"{close.index[300]:%Y-%m-%d}"):
        days5 = list(close.index[[400, 500, 600, 700, 800]])
        j1, j2 = BS.reg_judge(days5, close, gate), BS.reg_judge(days5, close, gate)
        chk("评判：满 5 段才判，固定随机种子可复现", j1 == j2 and j1["n_known"] == 5 and j1["p"] is not None
            and j1["verdict"] in ("通过", "未通过"))
        chk("评判：不足 5 段保持累积中", BS.reg_judge(days5[:4], close, gate)["verdict"] == "累积中")
        flat = pd.Series(100.0, index=close.index)
        jf = BS.reg_judge(days5, flat, BS.gate_of(flat)[0])
        chk("评判：随机跌得一样深算不利一边，p = 1 未通过", jf["p"] == 1 and jf["verdict"] == "未通过")
        chk("评判：结果未满 63 日的段不计入", BS.reg_judge([close.index[-10]], close, gate)["n_known"] == 0)
    chk("结果：首日之后 63 日内最低收盘 ÷ 首日收盘 − 1，第 64 日不算", abs(BS.outcome(pd.Series([100.0] + [90.0] * 62 + [80.0, 50.0]),
        0) + .2) < 1e-12 and BS.outcome(pd.Series([100.0] * 63), 0) is None)

    with tempfile.TemporaryDirectory(prefix="breadth-recall-") as tmp:
        cal3 = close.index
        top = cal3[1450]
        rc = pd.DataFrame([[f"{top:%Y-%m-%d}", f"{cal3[1460]:%Y-%m-%d}", 0, 0, "", "", "", "x"]], columns=M.RECALL_COLS)
        rc.to_csv(Path(tmp) / "r.csv", index=False)
        snap = pd.DataFrame({"宽度背离": [""] * 1400 + [0] * 100}, index=cal3[:1500])
        snap.iloc[1425, 0] = 1                      # 顶前 25 日亮过
        with patch.object(M, "RECALL_CSV", str(Path(tmp) / "r.csv")), patch.object(BS, "REG_FROM", f"{cal3[1300]:%Y-%m-%d}"):
            r1 = M.breadth_recall(snap, close, BS, A)
            snap.iloc[1425, 0] = 0
            snap.iloc[1415, 0] = 1                  # 顶前 35 日：窗口外
            r2 = M.breadth_recall(snap, close, BS, A)
        chk("抓顶：顶前 30 日内亮过算抓到，窗口外不算；不足 5 个顶累积中",
            r1["rows"][0]["lit"] and not r2["rows"][0]["lit"] and r1["judge"]["caught"] == 1 and r2["judge"]["caught"] == 0
            and r1["judge"]["verdict"] == "累积中")

    chk("快照：末尾追加宽度背离分、宽度背离两列，红蓝黄列不变（live.py 依赖）",
        M.SNAP_COLS[-2:] == ["宽度背离分", "宽度背离"] and [c for c, _, _ in M.SNAP_FLAGS] ==
        ["实心红点", "空心红点", "实心蓝点", "空心蓝点", "黄点"])
    with tempfile.TemporaryDirectory(prefix="breadth-snap-") as tmp:
        sp_ = Path(tmp) / "snap.csv"
        old_cols = [c for c in M.SNAP_COLS if c not in M.SNAP_BREADTH_COLS]
        pd.DataFrame([["2026-12-17", "当日"] + ["1"] * (len(old_cols) - 2)], columns=old_cols).to_csv(sp_, index=False)
        before = pd.read_csv(sp_, dtype=str, keep_default_na=False)
        dd = {"series": {"dates": ["2026-12-17", "2026-12-18"], "breadth_score": [70.5, 83.2],
                         "breadth_flag": [False, True]}, "alerts": {"flags": {}}}
        with patch.object(M, "SNAP_CSV", str(sp_)):
            n = M.snap_append(dd, M.snap_load())
        after = pd.read_csv(sp_, dtype=str, keep_default_na=False)
        chk("快照：旧文件补两列空值、旧行不动，新行写分数与 0/1", n == 1 and list(after.columns) == M.SNAP_COLS
            and after.loc[0, old_cols].equals(before.loc[0, old_cols]) and after.loc[0, "宽度背离"] == ""
            and after.loc[1, "宽度背离分"] == "83.2" and after.loc[1, "宽度背离"] == "1")

    chk("宽度背离：冻结参数固定", (BS.REG_FROM, BS.TH, BS.PERSIST, BS.GATE, BS.WIN, BS.MIN_REF, BS.HI_WIN, BS.GAP,
        BS.REG_FWD, BS.REG_MIN, BS.REG_P, BS.REG_DRAWS, BS.REG_SEED, BS.REG_DEDUP_DAYS) ==
        ("2026-12-19", 80.0, 3, .02, 1260, 120, 252, 30, 63, 5, .10, 10000, 20261218, 45))


t_breadth()
print("\n宽度背离用例全部通过" if ok else "\n宽度背离用例有失败")

# 退出码：任一 chk 失败即非零。CI 靠这个判定成败——
# 没有它的话，脚本打印一堆 FAIL 仍然 exit 0，workflow 会一路绿灯放行。
if not ok:
    print("\n有失败项，退出码 1")
sys.exit(0 if ok else 1)
