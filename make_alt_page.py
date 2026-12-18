#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 dashboard_alt.html：最优拟合口径红点 + 原样蓝点，去掉黑框与温度走势图。

做法是**复用生产管线**：先让 engine.main() 产出标准结构，再把红点那一部分换掉。
这样分项面板、杠杆面板、实际利率图、宏观状态行全部照旧，不用再抄一遍接线——
oos_check.py 里手抄 pipeline() 的教训（"存在与 main() 走样的风险"）不必重演。

与生产页面的差别，全部在本文件的 patch() 里：
  · 红点温度换成 alt_engine 的权重（来历与局限见该文件顶部）
  · 黑框预警整条摘掉
  · 分项里补上 VIX（绝对刻度）与 前10%成交额个股占比
  · 蓝点、实际利率重估期分级、杠杆面板全部不动
模板 alt_tpl.html 是 dash_tpl.html 的派生：只删了温度走势那一节，区间滑块挪到纳指图上方。

用法：
    python3 make_alt_page.py                  # 用 raw/（与生产同源）
    python3 make_alt_page.py --raw raw_long   # 用拼接长面板，历史更长
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from vix_term import chart_data as vix_term_chart_data

BASE = os.path.dirname(os.path.abspath(__file__))
H = 30   # 前瞻窗口：2026-09-18 起红点的检验周期改为 30 个交易日（此前仓库各处是 63）
# 展示与评估标的：2026-09-18 曾改用费城半导体 SOXX，2026-09-20 按用户要求改回纳指。
# 权重本来就是以 QQQ 为标的标定的（见 alt_engine 顶部），标的与标定口径现在一致。
TARGET = "QQQ"
TARGET_LABEL = "纳斯达克100 · QQQ"


# 计算一直使用全部历史；页面补展2006—2016年，不改权重、门槛或标定窗口。
# 2017年标定前的过渡段保留在“全部”与自定义滑块中。
DISPLAY_FROM = "2006-01-01"
IN_SAMPLE_FROM = "2017-10-18"


def extend_display_history(d, E, start):
    """图表日历按QQQ交易日扩展；信号所需因子未预热时保留空值。"""
    old_dates = d["series"]["dates"]
    target = E.load(TARGET)
    dates = target.loc[start:d["as_of"]].index
    if not len(dates) or dates[0].strftime("%Y-%m-%d") >= old_dates[0]:
        return d
    labels = [str(t.date()) for t in dates]
    positions = {day: i for i, day in enumerate(old_dates)}
    n = len(old_dates)

    def walk(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if isinstance(value, list) and len(value) == n:
                    missing = False if all(isinstance(v, bool) for v in value) else None
                    obj[key] = [value[positions[day]] if day in positions else missing for day in labels]
                else:
                    walk(value)
        elif isinstance(obj, list):
            for value in obj:
                walk(value)
    walk(d)
    d["series"]["dates"] = labels
    rr, nominal = E.load_real_rate(), E.load_nominal_rate()
    repricing = E.repricing_regime(rr, nominal)
    sources = {"vix": (E.load_vix(dates), 2), "real_rate": (E.align_to(rr, dates), 2),
               "rr_pct": (E.align_to(E.real_rate_speed_pct(rr), dates), 1),
               "rr_lvl_pct": (E.align_to(E.real_rate_level_pct(rr), dates), 1)}
    for key, (values, dp) in sources.items():
        if values is not None:
            prior = d["series"].get(key)
            d["series"][key] = [prior[i] if prior is not None and labels[i] in positions
                                else None if not np.isfinite(v) else round(float(v), dp)
                                for i, v in enumerate(values)]
    if repricing is not None:
        d["series"]["repricing"] = E.align_to(repricing.astype(float), dates).fillna(0).astype(bool).tolist()
    return d


def trim_display(d, start):
    """把 engine 输出里所有与 series.dates 等长的列表截到 start 及以后"""
    dates = d["series"]["dates"]
    n = len(dates)
    i0 = next((i for i, x in enumerate(dates) if x >= start), 0)
    if i0 == 0:
        return d

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, list) and len(v) == n:
                    o[k] = v[i0:]
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(d)
    return d


def validate_display_history(d):
    """拒绝发布旧段输入缺失、却被显示成蓝点从未触发的页面。"""
    dates = d["series"]["dates"]
    if not dates or dates[0] > "2006-12-31" or dates[-1] < "2008-01-01":
        return
    early = [i for i, day in enumerate(dates) if day < "2008-01-01"]
    for label, values in (("实际利率", d["series"].get("real_rate")),
                          ("蓝点当日温度", d["series"].get("temperature_fast"))):
        if not values or not any(values[i] is not None for i in early):
            raise ValueError(f"样本外{label}历史缺失，不能把缺测显示成未触发；请补齐利率与因子输入")


PREREG_CSV = os.path.join(BASE, "_红点预登记.csv")
PREREG_COLS = ["信号", "首日", "温度", "门槛", "登记时间"]


def prereg(V, temp, A, log):
    """预先登记：起算日之后首日出现的红点事件追加写进 _红点预登记.csv，再按事先定好的标准评判。

    只追加、不改写——登记表记的是"当时看到了什么"，之后权重或数据怎么变都不回头改它。
    log=False（非生产数据，如 --raw raw_long）时只读不写。
    """
    old = (pd.read_csv(PREREG_CSV, dtype={"信号": str}, parse_dates=["首日"])
           if os.path.exists(PREREG_CSV) else pd.DataFrame(columns=PREREG_COLS))
    start, now = pd.Timestamp(A.PREREG_FROM), pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    # 固定门槛保留标定精度，自适应门槛沿用一位小数的登记格式。
    # 实心红点 2026-12-12 起用滚动门槛，登记时记当天门槛；信号名沿用「固定门槛」以免拆开历史登记。
    sigs = (("固定门槛", V["hot"], lambda t: round(float(V["th_red"].get(t)), 2)),
            ("自适应门槛", V["hot_ad"], lambda t: round(float(V["th_ad"].get(t)), 1)))
    new = []
    for key, flag, th in sigs:
        have = pd.to_datetime(old.loc[old["信号"] == key, "首日"])
        for a, _ in A.events(flag):
            if a < start:
                continue
            # 数据修订可能让同一事件的首日挪一两天：45 个自然日内已登记的算同一次
            if len(have) and ((have - a).abs() <= pd.Timedelta(days=45)).any():
                continue
            new.append({"信号": key, "首日": a, "温度": round(float(temp.get(a)), 1),
                        "门槛": float(th(a)), "登记时间": now})
    if log:
        if not os.path.exists(PREREG_CSV):
            pd.DataFrame(columns=PREREG_COLS).to_csv(PREREG_CSV, index=False, encoding="utf-8")
        if new:
            nd = pd.DataFrame(new, columns=PREREG_COLS)
            nd["首日"] = nd["首日"].dt.strftime("%Y-%m-%d")
            nd.to_csv(PREREG_CSV, mode="a", header=False, index=False, encoding="utf-8")
            print(f"  预先登记：新增 {len(new)} 条 → {os.path.basename(PREREG_CSV)}")
        nd_all = pd.DataFrame(new, columns=PREREG_COLS)
        rows = nd_all if old.empty else (old if nd_all.empty else pd.concat([old, nd_all], ignore_index=True))
    else:
        rows = old
    fwd = V["fwd"]
    out_rows = []
    for r in rows.itertuples(index=False):
        t = pd.Timestamp(r[1])
        f = fwd.get(t, np.nan)
        out_rows.append({"sig": r[0], "date": f"{t:%Y-%m-%d}", "temp": float(r[2]), "th": float(r[3]),
                         "logged": str(r[4]), "fwd": (None if pd.isna(f) else round(float(f) * 100, 2))})
    judge = {k: A.prereg_judge([pd.Timestamp(x) for x in rows.loc[rows["信号"] == k, "首日"]], fwd)
             for k, _, _ in sigs}
    return {"from": A.PREREG_FROM, "min_events": A.PREREG_MIN_EVENTS, "p_cut": A.PREREG_P,
            "draws": A.PREREG_DRAWS, "rows": out_rows, "judge": judge}


# —— 漏报的预先登记（2026-10-11 加）：以真实下跌顶为条件，看顶前红点亮没亮。规则与来历见 alt_engine 的 RECALL_* 注释 ——
RECALL_CSV = os.path.join(BASE, "_漏报预登记.csv")
RECALL_COLS = ["下跌顶", "确认日", "实心红点", "空心红点", "窗口内连3日温度最高", "当日固定门槛", "当日自适应门槛", "登记时间"]
RECALL_SIGS = (("固定门槛", "实心红点"), ("自适应门槛", "空心红点"))


def recall_reg(snap, close, A, write):
    """漏报的预先登记：顶的日期在起算日（含）之后的下跌顶，等快照覆盖到顶后 RECALL_POST 日，追加写进 _漏报预登记.csv，
    记下快照里顶前窗口内实心 / 空心红点亮没亮；再按事先定好的标准评判。

    红点只认快照（当时页面上显示的），不用重算值；只追加、不改写。write=True 只在 GitHub 每日流水线
    （ALT_SNAPSHOT=1）——和快照同一个写入方，本地运行只读。
    """
    old = (pd.read_csv(RECALL_CSV, parse_dates=["下跌顶", "确认日"])
           if os.path.exists(RECALL_CSV) else pd.DataFrame(columns=RECALL_COLS))
    cal = close.dropna().index
    have = pd.to_datetime(old["下跌顶"])
    t3 = pd.to_numeric(snap["红点温度"], errors="coerce").rolling(A.ALT_PERSIST, min_periods=A.ALT_PERSIST).min()
    fixed_th = pd.to_numeric(snap["红点门槛"], errors="coerce")
    fnum = lambda v: None if pd.isna(pd.to_numeric(v, errors="coerce")) else round(float(v), 1)
    now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    new = []
    for p, q in A.drawdown_tops(close):
        if p < pd.Timestamp(A.RECALL_FROM):
            continue
        # 数据修订可能让顶挪一两天：45 个自然日内已登记的算同一轮
        if len(have) and ((have - p).abs() <= pd.Timedelta(days=45)).any():
            continue
        i = cal.get_loc(p)
        if i + A.RECALL_POST >= len(cal) or snap.index[-1] < cal[i + A.RECALL_POST]:
            continue                              # 快照还没覆盖到顶后 RECALL_POST 日，下次再登记
        win = A.recall_window(cal, p)
        lit = {c: int((pd.to_numeric(snap[c], errors="coerce").reindex(win).fillna(0) > 0).any())
               for _, c in RECALL_SIGS}
        tw = t3.reindex(win).dropna()
        k = tw.idxmax() if len(tw) else None
        new.append({"下跌顶": p, "确认日": q, "实心红点": lit["实心红点"], "空心红点": lit["空心红点"],
                    "窗口内连3日温度最高": None if k is None else round(float(tw[k]), 1),
                    "当日固定门槛": None if k is None or pd.isna(fixed_th.at[k]) else float(fixed_th.at[k]),
                    "当日自适应门槛": None if k is None else fnum(snap.at[k, "自适应门槛"]), "登记时间": now})
    if write:
        if not os.path.exists(RECALL_CSV):
            pd.DataFrame(columns=RECALL_COLS).to_csv(RECALL_CSV, index=False, encoding="utf-8")
        if new:
            nd = pd.DataFrame(new, columns=RECALL_COLS)
            for c in ("下跌顶", "确认日"):
                nd[c] = pd.to_datetime(nd[c]).dt.strftime("%Y-%m-%d")
            nd.to_csv(RECALL_CSV, mode="a", header=False, index=False, encoding="utf-8")
            print(f"  漏报登记：新增 {len(new)} 个下跌顶 → {os.path.basename(RECALL_CSV)}")
        nd_all = pd.DataFrame(new, columns=RECALL_COLS)
        rows = nd_all if old.empty else (old if nd_all.empty else pd.concat([old, nd_all], ignore_index=True))
    else:
        rows = old
    tops = [pd.Timestamp(x) for x in rows["下跌顶"]]
    judge = {k: A.recall_judge(tops, snap[c], cal) for k, c in RECALL_SIGS}
    num = lambda v: None if pd.isna(v) else float(v)
    out_rows = [{"top": f"{pd.Timestamp(r['下跌顶']):%Y-%m-%d}", "confirm": f"{pd.Timestamp(r['确认日']):%Y-%m-%d}",
                 "hot": bool(int(r["实心红点"])), "hot_ad": bool(int(r["空心红点"])),
                 "peak": num(r["窗口内连3日温度最高"]), "th": num(r["当日固定门槛"]),
                 "th_ad": num(r["当日自适应门槛"]), "logged": str(r["登记时间"])} for _, r in rows.iterrows()]
    return {"from": A.RECALL_FROM, "min": A.RECALL_MIN, "p_cut": A.RECALL_P, "dd": A.RECALL_DD,
            "look": A.RECALL_LOOK, "hi": A.RECALL_HI, "pre": A.RECALL_PRE, "post": A.RECALL_POST,
            "rows": out_rows, "judge": judge}


# —— 二次顶预登记（2026-11-11 冻结）：进入/首次触发各追加一行，本地只读 ——
RETEST_CSV = os.path.join(BASE, "_二次顶预登记.csv")
RETEST_COLS = ["事件", "参考顶", "确认日", "进入日", "事件日", "实心红点", "空心红点",
               "重回前最深回撤", "事件收盘", "MA50", "登记时间"]


def retest_load():
    return (pd.read_csv(RETEST_CSV, dtype=str).fillna("") if os.path.exists(RETEST_CSV)
            else pd.DataFrame(columns=RETEST_COLS))


def retest_registered(rows):
    """已登记日期是当时看到的事实，后续红点重算不抹掉它；不改写CSV。"""
    saved = []
    for _, r in rows[rows["事件"] == "进入"].iterrows():
        triggered = rows[(rows["事件"] == "触发") & (rows["参考顶"] == r["参考顶"])]
        saved.append({"top": r["参考顶"], "confirm": r["确认日"], "entry": r["进入日"],
                      "solid": str(r["实心红点"]) == "1", "hollow": str(r["空心红点"]) == "1",
                      "trigger": None if triggered.empty else triggered.iloc[0]["事件日"]})
    return saved


def retest_reg(state, close, A, write=False, production=True):
    """仅ALT_SNAPSHOT=1的每日流水线追加；起算日按进入日，旧轮次的后续触发不纳入。

    与旧登记一样，45个自然日内的参考顶视为同一轮（防顶日期修订）；进入/触发分别去重。
    只追加进入和首次触发，63日结果在展示时按同一版复权收盘计算，不回填CSV。
    """
    old = retest_load() if production else pd.DataFrame(columns=RETEST_COLS)
    rows = old.to_dict("records")
    c = close.dropna()
    ma = c.rolling(A.RETEST_MA, min_periods=A.RETEST_MA).mean()
    pending = []
    now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    for period in state["periods"]:
        if period["entry"] < A.RETEST_FROM:
            continue
        same = [r for r in rows if r["事件"] == "进入" and
                abs((pd.Timestamp(r["参考顶"]) - pd.Timestamp(period["top"])).days) <= 45]
        anchor = same[0] if same else None
        for event, when in (("进入", period["entry"]), ("触发", period["trigger"])):
            if when is None:
                continue
            top = anchor["参考顶"] if anchor else period["top"]
            if any(r["事件"] == event and r["参考顶"] == top for r in rows):
                continue
            t = pd.Timestamp(when)
            record = {"事件": event, "参考顶": top,
                      "确认日": anchor["确认日"] if anchor else period["confirm"],
                      "进入日": anchor["进入日"] if anchor else period["entry"], "事件日": when,
                      "实心红点": int(period["solid"]), "空心红点": int(period["hollow"]),
                      "重回前最深回撤": period["depth"], "事件收盘": float(c.loc[t]),
                      "MA50": None if pd.isna(ma.loc[t]) else float(ma.loc[t]), "登记时间": now}
            pending.append(record)
            rows.append(record)
            if event == "进入":
                anchor = record
    # 双重闸门：调用者与环境都授权写入，--raw等非生产数据的调用方永远传False。
    if production and write and os.environ.get("ALT_SNAPSHOT") == "1":
        if not os.path.exists(RETEST_CSV):
            pd.DataFrame(columns=RETEST_COLS).to_csv(RETEST_CSV, index=False, encoding="utf-8")
        if pending:
            pd.DataFrame(pending, columns=RETEST_COLS).to_csv(RETEST_CSV, mode="a", header=False, index=False, encoding="utf-8")
            print(f"  二次顶登记：新增 {len(pending)} 行 → {os.path.basename(RETEST_CSV)}")
    else:
        rows = old.to_dict("records")
    triggers = [pd.Timestamp(r["事件日"]) for r in rows if r["事件"] == "触发"]
    out = []
    for r in rows:
        item = {"event": r["事件"], "top": r["参考顶"], "entry": r["进入日"],
                "date": r["事件日"], "logged": r["登记时间"], "fwd": None, "low": None}
        if r["事件"] == "触发":
            i = c.index.get_loc(pd.Timestamp(r["事件日"]))
            if i + A.RETEST_FWD < len(c):
                path = c.iloc[i:i + A.RETEST_FWD + 1]
                item.update(fwd=float(path.iloc[-1] / path.iloc[0] - 1),
                            low=float(path.min() / path.iloc[0] - 1))
        out.append(item)
    return {"from": A.RETEST_FROM, "min": A.RETEST_MIN, "p_cut": A.RETEST_P,
            "fwd": A.RETEST_FWD, "draws": A.RETEST_DRAWS, "seed": A.RETEST_SEED,
            "rows": out, "judge": A.retest_judge(triggers, c)}


def retest_payload(close, V, dates, A, snap=None, production=True):
    """历史按生产红点；快照覆盖的日期优先认当时显示的红点。新字段整块独立下发。"""
    hot, hot_ad = V["hot"].copy(), V["hot_ad"].copy()
    if snap is not None:
        for flag, col in ((hot, "实心红点"), (hot_ad, "空心红点")):
            known = pd.to_numeric(snap[col], errors="coerce").dropna()
            ix = flag.index.intersection(known.index)
            flag.loc[ix] = known.reindex(ix).astype(bool)
    saved = retest_registered(retest_load()) if production else []
    state = A.retest_state(close, hot, hot_ad, registered=saved)
    payload = {"frozen": "2026-11-11", "entry_days": A.RETEST_ENTRY_DAYS, "extra_days": A.RETEST_EXTRA_DAYS,
               "dd_limit": A.RETEST_DD_LIMIT, "breakout": A.RETEST_BREAKOUT, "dd": A.RETEST_DD,
               "ma": A.RETEST_MA, "periods": state["periods"],
               "current": [r for r in state["periods"] if r["end"] is None],
               "latest": state["periods"][-1] if state["periods"] else None,
               "series": {"observing": state["observing"].reindex(dates).fillna(False).astype(bool).tolist(),
                          "trigger": state["trigger"].reindex(dates).fillna(False).astype(bool).tolist()}}
    return payload, state


# —— 宽度背离（纳指图上的橙色线段，2026-12-18 冻结）：读数卡片、历史各段、预先登记。规则与来历见 breadth_signal.py ——
BREADTH_CSV = os.path.join(BASE, "_宽度背离预登记.csv")
BREADTH_COLS = ["首日", "宽度背离分", "纳指收盘", "纳指距一年高点", "站上50日线占比", "站上200日线占比",
                "距一年高点10%以内占比", "新高减新低20日均", "涨跌线距一年高点", "等权相对市值加权63日", "登记时间"]


def breadth_payload(b, close, BS, A):
    """当前读数、六项分项、历史各段（含之后的走势），供卡片展示。close：QQQ 收盘（截止日为止）。"""
    num = lambda v, n=1: None if v is None or not np.isfinite(v) else round(float(v), n)
    sc = b["score"].dropna()
    t = sc.index[-1] if len(sc) else None
    c = close.dropna()
    tops = [p for p, _ in A.drawdown_tops(c)]
    eps = []
    for a, z, n in BS.episodes(b["flag"]):
        ia, iz = c.index.get_indexer([a])[0], c.index.get_indexer([z])[0]
        if ia < 0 or iz < 0:
            continue
        hi = c.iloc[ia:iz + 1].max()
        done = iz + BS.REG_FWD < len(c)
        after = c.iloc[ia: min(len(c), iz + BS.REG_FWD + 1)].min()
        top = next((p for p in tops if ia - 5 <= c.index.get_loc(p) <= iz + BS.REG_FWD), None)
        eps.append({"first": f"{a:%Y-%m-%d}", "last": f"{z:%Y-%m-%d}", "days": int(n),
                    "peak_score": num(b["score"].loc[a:z].max()),
                    "low": num((after / hi - 1) * 100), "low_done": bool(done),
                    "low63": (lambda v: None if v is None else num(v * 100))(BS.outcome(c, a)),
                    "top": None if top is None else f"{top:%Y-%m-%d}"})
    now = None
    if t is not None:
        now = {"date": f"{t:%Y-%m-%d}", "score": num(sc.iloc[-1]), "gate": bool(b["gate"].get(t, False)),
               "dd": num(b["dd"].get(t, np.nan), 2), "flag": bool(b["flag"].get(t, False)),
               "comps": [{"key": k, "name": nm, "raw": num(b["raw"][k].get(t, np.nan), 2),
                          "pct": num(b["pct"][k].get(t, np.nan))} for k, nm in BS.COMPS]}
    return {"frozen": "2026-12-18", "win": BS.WIN, "min_ref": BS.MIN_REF, "gate": BS.GATE, "th": BS.TH,
            "persist": BS.PERSIST, "gap": BS.GAP, "fwd": BS.REG_FWD, "now": now, "episodes": eps,
            "days": int(b["flag"].sum()), "first_score": (f"{sc.index[0]:%Y-%m-%d}" if len(sc) else None)}


def breadth_reg(b, close, BS, write=False):
    """预先登记：起算日（含）之后每一段的首日追加进 _宽度背离预登记.csv，只追加、不改写。
    write=True 只在 GitHub 每日流水线（生产数据 + ALT_SNAPSHOT=1）；本地与 --raw 只读，也不创建文件。"""
    old = (pd.read_csv(BREADTH_CSV, dtype=str).fillna("") if os.path.exists(BREADTH_CSV)
           else pd.DataFrame(columns=BREADTH_COLS))
    have = pd.to_datetime(old["首日"]) if len(old) else pd.Series(dtype="datetime64[ns]")
    now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    f2 = lambda v: "" if v is None or not np.isfinite(v) else f"{float(v):.2f}"
    new = []
    for a, _, _ in BS.episodes(b["flag"]):
        if a < pd.Timestamp(BS.REG_FROM):
            continue
        # 数据修订可能让同一段的首日挪一两天：45 个自然日内已登记的算同一段
        if len(have) and ((have - a).abs() <= pd.Timedelta(days=BS.REG_DEDUP_DAYS)).any():
            continue
        r = b["raw"].loc[a]
        new.append([f"{a:%Y-%m-%d}", f2(b["score"].get(a)), f2(close.get(a, np.nan)), f2(b["dd"].get(a))]
                   + [f2(r[k]) for k, _ in BS.COMPS] + [now])
    if write:
        if not os.path.exists(BREADTH_CSV):
            pd.DataFrame(columns=BREADTH_COLS).to_csv(BREADTH_CSV, index=False, encoding="utf-8")
        if new:
            pd.DataFrame(new, columns=BREADTH_COLS).to_csv(BREADTH_CSV, mode="a", header=False, index=False,
                                                          encoding="utf-8")
            print(f"  宽度背离登记：新增 {len(new)} 段 → {os.path.basename(BREADTH_CSV)}")
        rows = pd.concat([old, pd.DataFrame(new, columns=BREADTH_COLS)], ignore_index=True) if new else old
    else:
        rows = old
    c = close.dropna()
    firsts = [pd.Timestamp(x) for x in rows["首日"]]
    out = []
    for _, r in rows.iterrows():
        t = pd.Timestamp(r["首日"])
        lo = BS.outcome(c, t)
        i = c.index.get_indexer([t])[0]
        ret30 = (float(c.iloc[i + BS.REG_FWD_SHOW] / c.iloc[i] - 1)
                 if 0 <= i and i + BS.REG_FWD_SHOW < len(c) else None)   # 只作描述，不参与评判
        out.append({"date": r["首日"], "score": r["宽度背离分"], "dd": r["纳指距一年高点"], "logged": r["登记时间"],
                    "low": None if lo is None else round(lo * 100, 2),
                    "ret30": None if ret30 is None else round(ret30 * 100, 2)})
    return {"from": BS.REG_FROM, "fwd": BS.REG_FWD, "fwd_show": BS.REG_FWD_SHOW, "min": BS.REG_MIN,
            "p_cut": BS.REG_P, "draws": BS.REG_DRAWS, "rows": out,
            "judge": BS.reg_judge(firsts, c, BS.gate_of(c)[0])}


def breadth_recall(snap, close, BS, A):
    """抓顶：漏报登记表里顶的日期在起算日（含）之后的下跌顶，宽度背离以信号快照为准（快照加这一列以前的日子按不亮计，
    平移也只在有这一列的日子里做），按 alt_engine.recall_judge 同一套循环平移检验。"""
    old = (pd.read_csv(RECALL_CSV, parse_dates=["下跌顶"]) if os.path.exists(RECALL_CSV)
           else pd.DataFrame(columns=RECALL_COLS))
    tops = [pd.Timestamp(x) for x in old["下跌顶"] if pd.Timestamp(x) >= pd.Timestamp(BS.REG_FROM)]
    cal = close.dropna().index
    col = pd.to_numeric(snap["宽度背离"], errors="coerce") if "宽度背离" in snap.columns else pd.Series(dtype=float)
    rows = []
    for p in tops:
        win = A.recall_window(cal, p) if p in cal else []
        rows.append({"top": f"{p:%Y-%m-%d}", "lit": bool((col.reindex(win).fillna(0) > 0).any())})
    return {"rows": rows, "judge": A.recall_judge(tops, col, cal)}


# —— 每日信号快照（2026-09-30 加）——
# 页面上的历史读数每次都按"今天的成分股名单 + 今天的十年数据"从头重算：名单季度调整、数据起点后移都会改写
# 历史红/蓝/黄点（实测：只换 3 只成分股，2018-08-27、28 的红点消失；起点后移一年，2022-01-20 的黄点推迟到 01-24）。
# 快照每天只追加截止日那一行，记下"当时页面上显示的是什么"，之后怎么重算都不回头改。
# 只由 GitHub 每日流水线写（环境变量 ALT_SNAPSHOT=1）：单一写入方，本地运行只读，免得两边各记一份互相冲突。
SNAP_CSV = os.path.join(BASE, "_信号快照.csv")
SNAP_FLAGS = (("实心红点", "hot", "red"), ("空心红点", "hot_ad", "red_ad"), ("实心蓝点", "cold", "blue"),
              ("空心蓝点", "cold_soft", "blue_soft"), ("黄点", "tdc", "yellow"))   # 列名 / 页面旗标 / live.py 信号名
# 2026-12-15 起在末尾追加 ERP 分项（旧行留空）：ERP 值、反向分位、盈利同比权重 W、当天用到的 EPS 所属季末与数值。
# 以后复核蓝点不必再反推当时的盈利版本。所属期与 EPS 只在「当日」行写（补记行是今天重算的，不代表当时）。
SNAP_ERP_COLS = ["ERP", "ERP反向分位", "ERP权重W", "EPS所属期", "EPS"]
# 2026-12-18 起再在末尾追加宽度背离的分数与是否亮（旧行留空）。不进 SNAP_FLAGS：live.py 只认红蓝黄点。
SNAP_BREADTH_COLS = ["宽度背离分", "宽度背离"]
SNAP_COLS = (["日期", "来源", "红点温度", "红点门槛", "自适应门槛"] + [c for c, _, _ in SNAP_FLAGS]
             + ["蓝点温度", "TDC", "VIX", "策略状态", "策略持仓", "记录时间", "代码版本"] + SNAP_ERP_COLS
             + SNAP_BREADTH_COLS)


def snap_load():
    if not os.path.exists(SNAP_CSV):
        return None
    s = pd.read_csv(SNAP_CSV, dtype={"日期": str, "策略持仓": str, "代码版本": str})
    return s.set_index(pd.to_datetime(s["日期"])) if len(s) else None


def snap_signals(s):
    """快照 → live.py 的信号列（red / red_ad / blue / blue_soft / yellow / tdc）；空格子为 NaN，不覆盖重算值"""
    if s is None:
        return None
    out = pd.DataFrame({k: pd.to_numeric(s[c], errors="coerce") for c, _, k in SNAP_FLAGS}, index=s.index)
    out["tdc"] = pd.to_numeric(s["TDC"], errors="coerce")
    return out


def snap_append(d, s):
    """追加截止日一行；上次记录之后漏掉的交易日（流水线没跑、推送失败）用本次重算值补上，来源记"补记"。
    已记过的日子一律不动。返回新增行数。"""
    dates = pd.to_datetime(d["series"]["dates"])
    S, F = d["series"], d["alerts"]["flags"]
    last = s.index[-1] if s is not None else dates[-1] - pd.Timedelta(days=1)   # 第一次只记截止日
    new_i = [i for i, t in enumerate(dates) if t > last]
    if not new_i:
        return 0
    at = lambda key, i, src=S: (lambda v: "" if v is None else v)((src.get(key) or [None] * len(dates))[i])
    flag = lambda key, i: ("" if F.get(key) is None else int(bool(F[key][i])))
    bflag = lambda i: ("" if S.get("breadth_flag") is None else int(bool(S["breadth_flag"][i])))
    now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    sha = os.environ.get("GITHUB_SHA", "")[:7]
    ee = d.get("erp_eps") or {}
    rows = []
    for i in new_i:
        today = (i == len(dates) - 1)
        rows.append([f"{dates[i]:%Y-%m-%d}", "当日" if today else "补记", at("temperature_sell", i),
                     d.get("sell_threshold"), at("th_adaptive", i)]
                    + [flag(k, i) for _, k, _ in SNAP_FLAGS]
                    + [at("temperature_fast", i), at("tdc", i), at("vix", i),
                       "", "",  # 保留历史CSV的两列位置；取消持仓功能后不再写入
                       now, sha]
                    + [at("erp_raw", i), at("erp_rank", i), at("erp_w", i),
                       ee.get("period", "") if today else "", ee.get("eps", "") if today else ""]
                    + [at("breadth_score", i), bflag(i)])
    if s is None and not os.path.exists(SNAP_CSV):
        pd.DataFrame(columns=SNAP_COLS).to_csv(SNAP_CSV, index=False, encoding="utf-8")
    else:
        # 旧文件没有新列：补空列、按 SNAP_COLS 重排后重写一次表头（已记的内容不动）
        old = pd.read_csv(SNAP_CSV, dtype=str, keep_default_na=False)
        if list(old.columns) != SNAP_COLS:
            for c in SNAP_COLS:
                if c not in old.columns:
                    old[c] = ""
            old[SNAP_COLS].to_csv(SNAP_CSV, index=False, encoding="utf-8")
    pd.DataFrame(rows, columns=SNAP_COLS).to_csv(SNAP_CSV, mode="a", header=False, index=False, encoding="utf-8")
    return len(rows)


def snap_summary(d, s):
    """快照范围，以及"今天重算"与快照不一致的地方（历史被改写的直接证据）"""
    pos = {t: i for i, t in enumerate(pd.to_datetime(d["series"]["dates"]))}
    diffs = []
    for t, r in s.iterrows():
        i = pos.get(t)
        if i is None:
            continue
        for c, k, _ in SNAP_FLAGS:
            f = d["alerts"]["flags"].get(k)
            v = pd.to_numeric(r[c], errors="coerce")
            if f is not None and pd.notna(v) and bool(v) != bool(f[i]):
                diffs.append({"date": f"{t:%Y-%m-%d}", "sig": c, "snap": bool(v), "now": bool(f[i])})
    return {"from": f"{s.index[0]:%Y-%m-%d}", "last": f"{s.index[-1]:%Y-%m-%d}", "n": int(len(s)),
            "n_fill": int((s["来源"] == "补记").sum()), "n_diff": len(diffs), "diffs": diffs[-20:]}


def _runs(pos, gap=1):
    out = []
    for i in pos:
        if out and i - out[-1][-1] <= gap:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def patch(d, E, A, log=False):
    """把标准结构改成最优拟合口径。所有差异集中在这里。

    做三件事：① 换成最优拟合红点的温度与旗标、摘掉黑框；② 展示与评估标的按 TARGET 设定
    （现为纳指 QQQ）；③ **按实际参与计算的因子重建分项面板**——生产结构里的 panel 是按生产权重
    拼的，直接沿用会出现"页面写着某因子、实际权重是 0"这类对不上的情况。
    """
    dates = pd.to_datetime(d["series"]["dates"])
    num = lambda v, n=1: (None if v is None or not np.isfinite(v) else round(float(v), n))
    ser = lambda s: [num(v) for v in s.reindex(dates).values]

    # —— 重算最优拟合红点温度（再取一次原始面板；比抄一份接线安全）——
    rawdf, meta, spy, _ = E.build_indicators()
    dirs = E.direction(spy, rawdf.index)
    _, adj, _, _ = E.compose(rawdf, dirs)
    lev_pct, _ = E.leverage_monitor(rawdf)
    # 2026-09-30 起杠杆因子并入正股成交额前十的单股杠杆及反向 ETF（single_lev.py）。
    # 红点的杠杆因子在这里换；蓝点的多空比在下面 compose 之后用 lev_raw 换（blue_lev_splice）
    lev_pct, lev_single, lev_raw = A.lev_single(rawdf.index, lev_pct)
    # 传 lev_pct 而不是 lev_temp：杠杆温度的内部比例由 alt_engine.LEV_INNER 决定（1:1），
    # 不走 leverage.py 的 LEV_W（3:1）。实测这一处就值 2.65pp。
    parts = A.alt_inputs(rawdf, adj, lev_pct, spy, rawdf.index)
    temp_alt = A.alt_temperature(parts)
    if temp_alt is None:
        sys.exit(f"最优拟合红点温度算不出来：分项缺失（检查 {TARGET} / {A.EW_SYM} / VIX / 杠杆ETF 是否齐全）")
    ta = temp_alt.reindex(dates)
    # 蓝点用的当日口径分项（换手率/上涨占比/杠杆多空比取未平滑值），与生产完全一致
    rf = rawdf.copy()
    for k, v in {"turnover": "_turnover_daily", "advancing": "_advancing_daily",
                 "leverage": "_leverage_daily"}.items():
        rf[k] = rawdf[v]
    _, adjf, _, _ = E.compose(rf, dirs, fast=True)
    # 蓝点自 2026-09-30 起也并入单股 ETF，判定用当日口径，展示用平滑口径。
    adj_blue = adj
    if lev_raw is not None:
        adjf = A.blue_lev_splice(adjf, dirs, lev_raw["ratio_daily"], fast=True)
        adj_blue = A.blue_lev_splice(adj, dirs, lev_raw["ratio"], fast=False)

    d["temperature_sell"] = num(ta.iloc[-1])
    d["series"]["temperature_sell"] = ser(temp_alt)
    th_red = A.red_threshold(temp_alt)            # 实心红点门槛：滚动 5 年分位（2026-12-12 起）
    d["sell_threshold"] = num(th_red.reindex(dates).iloc[-1], 2)
    d["series"]["th_red"] = ser(th_red)
    d["sell_weights"] = {k: v for k, v in A.ALT_W.items()}
    d["sell_labels"] = {k: A.LABELS.get(k, k) for k in A.ALT_W}
    d["alt"] = {"legs": list(A.ALT_LEGS), "lev_inner": list(A.LEV_INNER),
                "vix_anchors": list(A.VIX_ANCHORS), "persist": A.ALT_PERSIST,
                "fwd": H, "target": TARGET, "lev_single": lev_single}
    if lev_single:
        ls = lev_single
        print(f"  杠杆因子·单股杠杆 ETF（{ls['from']} 起{'生效' if ls['active'] else '，尚未生效'}）："
              f"今天前 {ls['top_n']} 只 {','.join(ls['picks'])}，占全部杠杆 ETF 成交额 {ls['share']}%；"
              f"同日旧口径 多空比 {ls['old_now']['ratio']} 强度 {ls['old_now']['intensity']} → "
              f"新口径 {ls['new_now']['ratio']} / {ls['new_now']['intensity']}（{ls['n_etfs']}/{ls['n_map']} 只 ETF 有数据）")
    else:
        print("  ! 杠杆因子·单股杠杆 ETF 未计算（缺对照表或行情），沿用旧口径")

    # —— ② 展示与评估标的（TARGET，现为纳指 QQQ）——
    tgt = E.load(TARGET)
    if tgt is None:
        sys.exit(f"缺 raw/{TARGET}.csv，先抓一次行情再跑")
    d["series"]["ndx"] = [None if not np.isfinite(v) else round(float(v), 2)
                          for v in tgt["close"].reindex(dates).values]
    d["ndx_label"] = TARGET_LABEL

    # —— 红点旗标重算；黑框整条摘掉；蓝点原样保留 ——
    t3 = ta.rolling(A.ALT_PERSIST, min_periods=A.ALT_PERSIST).min()
    hot = t3 > th_red.reindex(dates)
    d["alerts"]["flags"]["hot"] = [bool(x) for x in hot.fillna(False).values]
    for box in (d["alerts"].get(k) for k in ("flags", "counts", "persist")):
        if isinstance(box, dict):      # persist 在生产结构里是个整数，不是字典
            box.pop("crowd", None)
    d["alerts"]["rules"] = [r for r in d["alerts"]["rules"] if r["key"] != "crowd"]

    # —— 蓝点也换权重（BLUE_W），闸门 VIX >= VIX_COLD 不动 ——
    bt_fast = A.blue_temperature(adjf, judge=True, erp_w=rawdf.get("_erp_w"))   # 判定用：当日未平滑口径，ERP 封顶并按盈利同比打折
    bt_show = A.blue_temperature(adj_blue, judge=False)   # 展示用：平滑口径，不封顶
    if bt_fast is None or bt_show is None:
        sys.exit("蓝点温度算不出来：BLUE_W 里的分项缺失")
    vix_all = E.load_vix(dates)
    cold_all = ((bt_fast.reindex(dates) < A.BLUE_TH)
                & (vix_all.reindex(dates) >= E.VIX_COLD)).fillna(False)
    if E.PERSIST_COLD > 1:
        cold_all = (cold_all.rolling(E.PERSIST_COLD, min_periods=E.PERSIST_COLD)
                    .sum() == E.PERSIST_COLD).fillna(False)
    rp = pd.Series(d["series"].get("repricing") or [False]*len(dates), index=dates).astype(bool)
    d["alerts"]["flags"]["cold"] = [bool(x) for x in (cold_all & ~rp).values]
    d["alerts"]["flags"]["cold_soft"] = [bool(x) for x in (cold_all & rp).values]
    d["temperature_fast"] = num(bt_fast.reindex(dates).iloc[-1])
    d["series"]["temperature_fast"] = ser(bt_fast)
    d["temperature"] = num(bt_show.reindex(dates).iloc[-1])
    d["series"]["temperature"] = ser(bt_show)
    d["regime"] = E.regime(d["temperature"])
    d["blue_weights"] = dict(A.BLUE_W)
    d["blue_threshold"] = A.BLUE_TH
    # ERP 分项逐日留底（2026-12-15 起写进信号快照）：当天可见盈利算的 ERP、反向分位、盈利同比权重 W、用到的季末
    d["series"]["erp_raw"] = [num(v, 3) for v in rawdf["erp"].reindex(dates).values]
    d["series"]["erp_rank"] = ser(adjf["erp"])
    if "_erp_w" in rawdf.columns:
        d["series"]["erp_w"] = [num(v, 3) for v in rawdf["_erp_w"].reindex(dates).values]
    if meta.get("erp_eps"):
        d["erp_eps"] = meta["erp_eps"]

    # —— 趋势下跌预警（黄点）：与红/蓝点并列的第三种信号，计算核心在 tdc_signal.py ——
    try:
        import tdc_signal as TD
        t = TD.compute(getattr(E, "RAW", None))
        d["series"]["tdc"] = ser(t["tdc"])
        for k in TD.LEGS:
            d["series"]["tdc_" + {"内部损伤": "dmg", "波动中枢": "vol", "趋势结构": "trend"}[k]] = \
                ser(t["legs"][k])
        d["alerts"]["flags"]["tdc"] = [bool(v) for v in t["red"].reindex(dates).fillna(False)]
        d["alerts"]["rules"].append({
            "key": "tdc", "name": "趋势下跌预警", "mark": "dot", "color": "#E8C24A",
            "persist": TD.PERSIST,
            "desc": (f"<b>触发</b>：TDC > {TD.TH:g} 连续 {TD.PERSIST} 个交易日，当天纳指（QQQ）距 52 周高点回落在 "
                     f"{-TD.GATE_LO:.0%}~{-TD.GATE_HI:.0%} 之间，且探测器处于武装状态。<br>"
                     f"<b>武装</b>：报警后解除武装，TDC 跌回 {TD.REARM:g} 以下才重新武装（同一轮下跌只报一次）；"
                     f"TDC 连 {TD.PERSIST} 日过 {TD.TH:g} 时纳指已跌破 {-TD.GATE_HI:.0%}，本轮不报，同样解除武装。<br>"
                     f"<b>TDC</b> = (内部损伤 + 波动中枢 + 趋势结构) ÷ 3，每组 = 组内三个因子分位的平均，"
                     f"每个因子取过去 {TD.WIN} 个交易日（至少 {TD.MINP} 日）的滚动分位（0~100，越高越像下跌）：<br>"
                     f"<b>内部损伤</b>：成分股站上 200 日均线的比例（取负）、创 52 周新低的比例、较 52 周高点跌 20% 以上的比例<br>"
                     f"<b>波动中枢</b>：标普500（SPY）20 日已实现波动率、20 日内单日跌 1% 以上的天数、VIX 的 20 日最低值<br>"
                     f"<b>趋势结构</b>：SPY 距 200 日均线的偏离（取负）、SPY 120 日涨幅（取负）、SPY 50 日均线 ÷ 200 日均线 − 1（取负）")})
    except Exception as exc:                      # 缺数据时整块跳过，不要让页面挂掉
        print(f"  ! 趋势下跌预警未计算：{exc}")

    # —— 宽度背离（纳指图上的橙色线段，2026-12-18）：纳指在高位、多数成分股掉队。计算核心在 breadth_signal.py ——
    # 与二次顶一样只加独立序列与独立子树：不进 alerts、不进计数，红蓝黄点的计算与统计一概不动。
    try:
        import breadth_signal as BS
        b = BS.compute(getattr(E, "RAW", None))
        d["series"]["breadth_score"] = ser(b["score"])
        d["series"]["breadth_flag"] = [bool(v) for v in b["flag"].reindex(dates).fillna(False)]
        d["series"]["breadth_gate"] = [bool(v) for v in b["gate"].reindex(dates).fillna(False)]
        d["breadth"] = breadth_payload(b, tgt["close"].loc[:d["as_of"]], BS, A)
        d["breadth"]["registry"] = breadth_reg(b, tgt["close"].loc[:d["as_of"]], BS,
                                               write=log and os.environ.get("ALT_SNAPSHOT") == "1")
    except Exception as exc:                      # 缺数据时整块跳过，不要让页面挂掉
        print(f"  ! 宽度背离未计算：{exc}")

    # —— 红点有效性检验（2026-09-24）：自适应门槛（空心红点）、滚动 IC、预先登记（近 2 年触发频率 2026-10-11 取消）——
    # 全部在全历史上算（温度与标的都用 rawdf 的索引），再截到展示窗口；来历见 alt_engine 的常量注释。
    V = A.validity(temp_alt, tgt["close"].reindex(temp_alt.index))
    red_rule = next(r for r in d["alerts"]["rules"] if r["key"] == "hot")
    d["alerts"]["flags"]["hot_ad"] = [bool(x) for x in V["hot_ad"].reindex(dates).fillna(False).values]
    d["alerts"]["rules"].append({
        "key": "hot_ad", "name": "空心红点（自适应门槛）", "mark": "dot", "hollow": True,
        "color": red_rule["color"], "persist": A.ALT_PERSIST,
        "desc": (f"<b>触发</b>：红点温度 > 自适应门槛，连续 {A.ALT_PERSIST} 个交易日。<br>"
                 f"<b>自适应门槛</b> = 前一日及以前 {A.AD_WIN // 252} 年（至少 {A.AD_MINP // 252} 年）"
                 f"「连 {A.ALT_PERSIST} 日最低温度」的第 {100 - A.ALT_DESIGN_RATE * 100:.1f} 分位，"
                 f"使触发频率约为 {A.ALT_DESIGN_RATE:.1%}。与实心红点同时成立时画实心。")})
    d["series"]["th_adaptive"] = ser(V["th_ad"])
    d["series"]["red_ic"] = [num(v, 3) for v in V["ic"].reindex(dates).values]
    icm = V["ic_m"]
    ic_end = None
    if len(icm):
        j = temp_alt.index.get_loc(icm.index[-1]) - A.FWD
        ic_end = f"{temp_alt.index[j]:%Y-%m-%d}"
    lastv = lambda s_: (lambda z: None if z.empty else z.iloc[-1])(s_.reindex(dates).dropna())
    d["validity"] = {
        "th_fixed": num(lastv(V["th_red"]), 2), "th_ad_now": num(lastv(V["th_ad"])),
        "ad_win": A.AD_WIN, "ad_minp": A.AD_MINP, "ic_win": A.IC_WIN, "fwd": A.FWD,
        "ic_now": num(lastv(V["ic"]), 3), "ic_month": (f"{icm.index[-1]:%Y-%m}" if len(icm) else None),
        "ic_window_end": ic_end,
        "ic_hist": [{"m": f"{t:%Y-%m}", "v": round(float(v), 3)} for t, v in icm.items()],
        "prereg": prereg(V, temp_alt, A, log),
    }
    # 二次顶只加独立子树，既不改alerts也不改变红蓝黄点的统计。
    retest_close = tgt["close"].loc[:d["as_of"]]
    d["validity"]["retest"], _ = retest_payload(retest_close, V, dates, A,
                                               snap=snap_load() if log else None, production=log)
    # —— 热端表现（2026-10-01 起替代网页上的滚动 IC）：来历见 alt_engine 的 HOT_* 注释 ——
    HE = A.hot_end(temp_alt, tgt["close"].reindex(temp_alt.index))
    if len(HE):   # 2026-10-07 起网页不再画热端表现走势图，只下发最新一期给数字卡片
        r_ = HE.iloc[-1]
        d["validity"]["hot"] = {
            "lvl": A.HOT_LVL, "win": A.HOT_WIN, "min": A.HOT_MIN, "fwd": A.FWD,
            "month": f"{HE.index[-1]:%Y-%m}", "end": f"{r_['end']:%Y-%m-%d}", "n": int(r_["n"]),
            "edge": num(float(r_["edge"]), 2), "hot_mean": num(float(r_["hot_mean"]), 2),
            "hot_neg": num(float(r_["hot_neg"])), "all_mean": num(float(r_["all_mean"]), 2),
            "all_neg": num(float(r_["all_neg"]))}
    # 集中度状态提示（2026-09-28 加）2026-10-12 删掉，原因见 alt_engine 的注释

    d["alerts"]["counts"] = {k: int(sum(v)) for k, v in d["alerts"]["flags"].items()}

    # —— 规则说明：把每个因子的权重写清楚 ——
    tot = sum(A.ALT_W.values())
    pc = {k: v/tot*100 for k, v in A.ALT_W.items()}
    wtxt = "、".join(f"{A.LABELS[k]} {pc[k]:.0f}%" for k in
                     sorted(A.ALT_W, key=lambda k: -A.ALT_W[k]))
    btot = sum(A.BLUE_W.values())
    bpc = {k: v/btot*100 for k, v in A.BLUE_W.items()}
    btxt = "、".join(f"{A.BLUE_LABELS[k]} {bpc[k]:.0f}%" for k in
                    sorted(A.BLUE_W, key=lambda k: -A.BLUE_W[k]))
    li, lj = A.LEV_INNER
    n_index = d["coverage"]["lev_long"] + d["coverage"]["lev_short"]
    lev_scope = f"{n_index} 只指数杠杆 ETF"
    if lev_single and lev_single["active"]:
        lev_scope += f"与正股成交额前 {lev_single['top_n']} 只股票的杠杆及反向 ETF（含 −1 倍）"
    for r in d["alerts"]["rules"]:
        if r["key"] == "hot":
            r["name"] = "红点预警（最优拟合）"
            lo, mid, hi = A.VIX_ANCHORS
            r["desc"] = (
                f"<b>触发</b>：红点温度 > 门槛，连续 {A.ALT_PERSIST} 个交易日。<b>门槛</b> = 前一日及以前 {A.RED_ROLL_WIN // 252} 年"
                f"（至少 {A.RED_ROLL_MINP // 252} 年）「连 {A.ALT_PERSIST} 日最低温度」的第 {100 - A.ALT_DESIGN_RATE * 100:.1f} 分位，"
                f"今天 {d['sell_threshold']:g}（2026-12-12 前为固定 {A.ALT_TH:g}）。<br>"
                f"<b>红点温度</b> = " + " + ".join(f"{A.LABELS[k]} × {pc[k]:.0f}%" for k in
                                                   sorted(A.ALT_W, key=lambda k: -A.ALT_W[k])) + "。<br>"
                f"除 VIX 外，各项都取过去 {E.WINDOW} 个交易日的滚动分位（0~100）：<br>"
                f"<b>杠杆温度</b> = 多空比分位 × {li / (li + lj):.0%} + 交易强度分位 × {lj / (li + lj):.0%}"
                f"（多空比 = 做多杠杆 ETF 成交额 ÷ 杠杆 ETF 总成交额，交易强度 = 杠杆 ETF 总成交额 ÷ SPY、QQQ 成交额，"
                f"均取 5 日均；纳入 {lev_scope}）<br>"
                f"<b>TOP2抱团</b> = 成交额最大的两个 GICS 行业占全部成分股成交额的比例<br>"
                f"<b>{A.LABELS['topshare']}</b> = 当日成交额最大的前 {E.CROWD_TOP_FRAC:.0%} 成分股占全部成交额的比例<br>"
                f"<b>VIX绝对刻度</b> = 100 − 按 VIX {lo:g}/{mid:g}/{hi:g} 对应 0/50/100 分段线性映射（VIX 越低越热）<br>"
                f"<b>市值加权跑赢等权</b> = (1 + SPY 近 {E.NT_WIN} 日收益) ÷ (1 + {A.EW_SYM} 近 {E.NT_WIN} 日收益) − 1，"
                f"SPY 近 {E.NT_WIN} 日下跌时记 50")
        elif r["key"] == "cold":
            r["name"] = "蓝点预警（最优拟合）"
            r["desc"] = (
                f"<b>触发</b>：蓝点温度 &lt; {A.BLUE_TH:g} 且 VIX 收盘 ≥ {E.VIX_COLD}，"
                f"{'当日成立即触发' if E.PERSIST_COLD <= 1 else f'连续 {E.PERSIST_COLD} 个交易日'}。<br>"
                f"<b>蓝点温度</b> = (" + " + ".join(f"{A.BLUE_LABELS[k]}分位" for k in A.BLUE_W) + f") ÷ {len(A.BLUE_W)}，"
                f"其中 ERP 分位取 100 − 分位（估值越贵越热），高于 {A.BLUE_ERP_CAP:g} 记 {A.BLUE_ERP_CAP:g}（只计便宜一侧）；"
                f"当时已公布的 TTM EPS 同比下滑时，便宜一侧的加分按 W = clip(1 + 同比 ÷ {E.ERP_TTM_SCALE:g}, 0, 1) 打折"
                f"（盈利在下滑时，滞后的 E 让 E/P 高估便宜程度）；"
                f"杠杆多空比取当日值（不平滑），各项为过去 {E.WINDOW} 个交易日的滚动分位。<br>"
                f"ERP = 标普500 名义 TTM 每股收益 ÷ 标普500 点位（SPY 未复权收盘 × 10）− 10 年期美债收益率；"
                f"历史上每天只用当时已公布的季度盈利（有发布记录按记录，否则按季末后 {E.EPS_LAG_DAYS} 天），分位按当天可见的版本重算；"
                f"站上MA20占比 = 收盘价在 20 日均线之上的成分股比例。<br>"
                f"VIX 只作闸门，不进温度。实际利率重估期内画成空心蓝点。")
        elif r["key"] == "cold_soft":
            r["desc"] = (
                f"<b>触发</b>：蓝点条件成立，且当天处于<b>实际利率重估期</b>。<br>"
                f"<b>进入</b>重估期需同时满足：10 年期实际利率 {E.RR_WIN} 日变动在过去 {E.RR_PCT_WIN // 252} 年中的分位 > {E.RR_PCT_TH}"
                f"、且涨幅 > {E.RR_MIN_RISE:g} 个百分点；实际利率水位在过去 {E.RR_LVL_WIN // 252} 年中的分位 &lt; {E.RR_LVL_TH}"
                + (f"；名义 10 年期美债同期上行" if E.RR_NEED_NOMINAL else "") +
                f"。<br><b>退出</b>：变动分位 &lt; {E.RR_PCT_EXIT} 或水位分位 > {E.RR_LVL_EXIT}。")

    # —— ③ 按实际计算重建分项面板 ——
    raw_pct = lambda c: (rawdf[c].reindex(dates) if c in rawdf.columns else None)
    # 市值跑赢等权的原始值与红点读数同源（SPY 对 RSP），不用 engine 的 _narrow_gap（那是自建等权篮子）
    ew_gap = A.cap_vs_equal(spy["close"].reindex(rawdf.index), rawdf.index)
    ew_gap = None if ew_gap is None else (ew_gap * 100.0).reindex(dates)
    vix_s = E.load_vix(dates)
    rows = [
        ("narrow", "市值加权跑赢等权", "指数靠大票撑着的程度",
         f"红点 {pc['narrow']:.0f}%", parts["narrow"],
         (lambda: (lambda g: "—" if g is None else f"{g:+.2f}%")(None if ew_gap is None else num(ew_gap.iloc[-1], 2)))(),
         f"SPY 近 {E.NT_WIN} 日相对等权 ETF（{A.EW_SYM}）的超额；下跌市记中性 50"),
        ("top2", "TOP2行业成交额占比", "资金抱团度",
         f"红点 {pc['top2']:.0f}% · 蓝点 {bpc['top2']:.0f}%", adj["top2"],
         f"{num(rawdf['top2'].reindex(dates).iloc[-1])}%", "当日占比（红蓝两条温度共用）"),
        ("lev", "杠杆温度", "加杠杆的方向与强度",
         f"红点 {pc['lev']:.0f}% · 蓝点 {bpc['leverage']:.0f}%（仅多空比）", parts["lev"],
         f"多空比 {num(lev_pct['ratio'].reindex(dates).iloc[-1]):.0f} · "
         f"强度 {num(lev_pct['intensity'].reindex(dates).iloc[-1]):.0f}",
         f"两项分位按 {li:g}:{lj:g} 合成；蓝点只用多空比的当日口径"
         + (f"；{lev_single['from']} 起并入正股成交额前 {lev_single['top_n']} 的单股杠杆及反向 ETF（含 −1 倍）"
            + (f"（今天：{'、'.join(lev_single['picks'])}，占全部杠杆 ETF 成交额 {lev_single['share']}%）"
               if lev_single["active"] else "")
            if lev_single else "")),
        ("vix_abs", "VIX（绝对刻度）", "恐慌／麻木",
         f"红点 {pc['vix_abs']:.0f}%", parts["vix_abs"],
         f"{num(vix_s.iloc[-1])}",
         f"100 − 按锚点 {'/'.join(f'{x:g}' for x in A.VIX_ANCHORS)} 分段线性映射；VIX 越低越热"),
        ("topshare", f"前{E.CROWD_TOP_FRAC:.0%}成交额个股占比", "成交额挤进头部多少只",
         f"红点 {pc['topshare']:.0f}%", parts["topshare"],
         f"{num(rawdf['_topshare'].reindex(dates).iloc[-1])}%",
         f"成交额最大的前 {E.CROWD_TOP_FRAC:.0%} 成分股占全篮子的比例，252 日滚动分位"),
        ("ma20", "站上MA20占比", "中期趋势宽度", f"蓝点 {bpc['ma20']:.0f}%", adjf["ma20"],
         f"{num(rawdf['ma20'].reindex(dates).iloc[-1])}%", "当日占比"),
        ("erp", "风险溢价 ERP", "估值性价比（反向）", f"蓝点 {bpc['erp']:.0f}%", adjf["erp"],
         f"{num(rawdf['erp'].reindex(dates).iloc[-1], 2)}%", f"E/P − 10年期美债（名义 EPS ÷ 未复权价）；分位已反向，蓝点判定时高于 {A.BLUE_ERP_CAP:g} 记 {A.BLUE_ERP_CAP:g}"),
        ("vix_gate", "VIX 收盘", "蓝点的独立闸门", f"蓝点闸门 ≥{E.VIX_COLD}", None,
         f"{num(vix_s.iloc[-1])}", "不进任何温度，只作为蓝点的必要条件"),
    ]
    # 逐日原始值：页面上"查看某一天"要用。格式与上面 value 列逐字一致，所以直接下发字符串，
    # 不在前端再写一遍格式化（同一条规则写两份迟早走样）。
    def fmt(s, f):
        if s is None:
            return None
        return [None if not np.isfinite(v) else f(float(v)) for v in s.reindex(dates).values]
    lr = lev_pct["ratio"].reindex(dates).values
    lt = lev_pct["intensity"].reindex(dates).values
    raw_by_key = {
        "narrow":   fmt(ew_gap, lambda v: f"{v:+.2f}%"),
        "top2":     fmt(rawdf["top2"], lambda v: f"{v:.1f}%"),
        "lev":      [None if not (np.isfinite(a) and np.isfinite(b))
                     else f"多空比 {a:.0f} · 强度 {b:.0f}" for a, b in zip(lr, lt)],
        "vix_abs":  fmt(vix_s, lambda v: f"{v:.1f}"),
        "topshare": fmt(rawdf["_topshare"], lambda v: f"{v:.1f}%"),
        "ma20":     fmt(rawdf["ma20"], lambda v: f"{v:.1f}%"),
        "erp":      fmt(rawdf["erp"], lambda v: f"{v:.2f}%"),
        "vix_gate": fmt(vix_s, lambda v: f"{v:.1f}"),
    }

    # 逐日原始值的数值版：点开分项看的走势图画它（2026-10-07 起，原来画分位——分位把当日占比类因子的
    # 日常波动放大成二三十分的来回跳）。一条线 = {name, unit, dp, v}，杠杆温度没有单一原始值，画多空比与交易强度两条。
    # 杠杆两条用现行口径（含单股杠杆 ETF）回算整段，免得在 2026-09-30 换口径处凭空跳一截；
    # 那之前红点使用纯指数口径的分位。
    # 杠杆两条另带各自的分位 p（2026-10-12 加，就是红点实际用、按 LEV_INNER 合成的那两列），悬浮读数里分别标出。
    nums = lambda s, n: [num(v, n) for v in s.reindex(dates).values]
    line = lambda nm, unit, dp, s, p=None: None if s is None else dict(
        {"name": nm, "unit": unit, "dp": dp, "v": nums(s, dp)}, **({} if p is None else {"p": nums(p, 1)}))
    lev_src = lev_raw if lev_raw is not None else {"ratio": rawdf.get("leverage"), "intensity": rawdf.get("_lev_intensity")}
    raw_lines = {
        "narrow":   [line("SPY 相对 RSP 63 日超额", "%", 2, ew_gap)],
        "top2":     [line("TOP2行业成交额占比", "%", 1, rawdf["top2"])],
        "lev":      [line("多空比（5 日均）", "%", 1, lev_src["ratio"], lev_pct["ratio"]),
                     line("交易强度（5 日均）", "%", 1, lev_src["intensity"], lev_pct["intensity"])],
        "vix_abs":  [line("VIX 收盘", "", 1, vix_s)],
        "topshare": [line(f"前{E.CROWD_TOP_FRAC:.0%}成交额个股占比", "%", 1, rawdf["_topshare"])],
        "ma20":     [line("站上MA20占比", "%", 1, rawdf["ma20"])],
        "erp":      [line("ERP（E/P − 10年期美债）", "%", 2, rawdf["erp"])],
        "vix_gate": [line("VIX 收盘", "", 1, vix_s)],
    }

    panel = []
    for key, name, desc, tag, s, val, sub in rows:
        panel.append({"key": key, "name": name, "desc": desc, "tag": tag,
                      "value": val, "sub": sub,
                      "pct": (None if s is None else num(s.reindex(dates).iloc[-1])),
                      "series": ([] if s is None else ser(s)),
                      "raw_series": raw_by_key.get(key),
                      "raw_lines": [x for x in raw_lines.get(key, []) if x is not None]})
    d["panel"] = panel

    # 杠杆面板的权重标注要跟实际合成一致
    lm = d.get("leverage_monitor")
    if isinstance(lm, dict):
        lm["weights"] = {"ratio": li, "intensity": lj}
        lm["temperature"] = num(parts["lev"].reindex(dates).iloc[-1])
        for c in lm.get("components", []):
            c["weight"] = li if c.get("key") == "ratio" else lj
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None, help="原始数据目录（默认用 engine 的 raw/）")
    ap.add_argument("--out", default="dashboard_alt.html")
    ap.add_argument("--data-out", default="data_alt.json")
    ap.add_argument("--refresh-vix-term", action="store_true", help="更新 Cboe 月度 VX 期货结算价")
    a = ap.parse_args()

    import engine as E
    import alt_engine as A
    if a.raw:
        E.RAW = a.raw if os.path.isabs(a.raw) else os.path.join(BASE, a.raw)
        if not os.path.isdir(E.RAW):
            sys.exit(f"目录不存在：{E.RAW}")
        print(f"原始数据目录：{E.RAW}")

    out_json = os.path.join(BASE, a.data_out)
    E.OUT = out_json
    E.main()                       # 产出标准结构（不碰 data.json，OUT 已改向）
    d = json.load(open(out_json, encoding="utf-8"))
    if a.raw is None:
        d = extend_display_history(d, E, DISPLAY_FROM)
        d = trim_display(d, DISPLAY_FROM)
    d = patch(d, E, A, log=(a.raw is None))   # 只有生产数据才写预先登记表
    d["sample_ranges"] = {
        "in": {"start": IN_SAMPLE_FROM, "end": d["as_of"]},
        "out": {"start": "2006-01-01", "end": "2016-12-31"},
    }
    if a.raw is None:
        validate_display_history(d)
    # 长面板等非生产数据不读也不写快照（快照只对生产页面上显示过的信号成立）
    snap = snap_load() if a.raw is None else None
    if a.raw is None and os.environ.get("ALT_SNAPSHOT") == "1":
        n = snap_append(d, snap)
        print(f"  信号快照：新增 {n} 行 → {os.path.basename(SNAP_CSV)}" if n else "  信号快照：截止日已记过，不追加")
        snap = snap_load()
    if snap is not None:
        d["snapshot"] = snap_summary(d, snap)
        sm = d["snapshot"]
        print(f"  信号快照：{sm['from']} ~ {sm['last']} 共 {sm['n']} 天（补记 {sm['n_fill']}）  "
              f"今天重算与快照不一致 {sm['n_diff']} 处"
              + "".join(f"\n    {x['date']} {x['sig']}：快照{'亮' if x['snap'] else '不亮'}、重算{'亮' if x['now'] else '不亮'}"
                        for x in sm["diffs"]))
    # —— 漏报的预先登记（2026-10-11 加）：红点只认快照，所以放在快照追加之后；算不出来就不显示，不影响其余部分 ——
    if snap is not None and d.get("validity"):
        try:
            d["validity"]["recall"] = recall_reg(snap, E.load(TARGET)["close"], A,
                                                 write=os.environ.get("ALT_SNAPSHOT") == "1")
        except Exception as exc:
            print(f"  ! 漏报登记未计算：{exc}")
    # 与快照同一写入方；本地与--raw只读。状态在patch中算好，截止日快照与当日重算相同。
    rt = d["validity"]["retest"]
    rt["registry"] = retest_reg({"periods": rt["periods"]}, E.load(TARGET)["close"].loc[:d["as_of"]], A,
                                write=a.raw is None and os.environ.get("ALT_SNAPSHOT") == "1", production=a.raw is None)
    # —— 宽度背离抓顶（2026-12-18 加）：宽度背离同样只认快照，下跌顶与漏报登记共用一张表；算不出来就不显示 ——
    if snap is not None and d.get("breadth"):
        try:
            import breadth_signal as BS
            d["breadth"]["recall"] = breadth_recall(snap, E.load(TARGET)["close"].loc[:d["as_of"]], BS, A)
        except Exception as exc:
            print(f"  ! 宽度背离抓顶未计算：{exc}")
    d["vix_term_release"] = vix_term_chart_data(d["series"]["dates"], d["alerts"]["flags"]["cold"],
                                              E.RAW, refresh=a.refresh_vix_term)
    json.dump(d, open(out_json, "w", encoding="utf-8"), ensure_ascii=False)

    tpl = open(os.path.join(BASE, "alt_tpl.html"), encoding="utf-8").read()
    html = tpl.replace("__DATA__", json.dumps(d, ensure_ascii=False))
    open(os.path.join(BASE, a.out), "w", encoding="utf-8").write(html)

    # —— 回执：信号统计，拿来跟生产页对比 ——
    px = pd.Series(d["series"]["ndx"], index=pd.to_datetime(d["series"]["dates"]), dtype=float)
    fwd = px.shift(-H) / px - 1
    base = fwd.dropna()
    print(f"\n写入 {a.out}（{len(html)} 字节）与 {a.data_out}")
    print(f"覆盖 {d['series']['dates'][0]} ~ {d['series']['dates'][-1]}"
          f"（{len(d['series']['dates'])} 个交易日）")
    print(f"截止日：最优拟合红点温度 {d['temperature_sell']}（门槛 {d['sell_threshold']:g}）  "
          f"蓝点当日温度 {d.get('temperature_fast')}  "
          f"重估期 {'是' if (d['series'].get('repricing') or [False])[-1] else '否'}")
    print(f"基准 后{H}日 {base.mean()*100:+.2f}% / {(base < 0).mean()*100:.0f}%为负")
    v = d.get("validity") or {}
    if v:
        pj = v["prereg"]["judge"]
        print(f"有效性：自适应门槛 {v['th_ad_now']}（固定 {v['th_fixed']:g}）  "
              + (lambda h: f"热端表现 {h['edge']}pp（温度≥{h['lvl']:g} 共 {h['n']} 天，样本止于 {h['end']}）  "
                 if h else "热端表现 无读数  ")(v.get("hot"))
              + f"预先登记 自 {v['prereg']['from']}："
              + "；".join(f"{k} {j['n']} 次/{j['verdict']}" for k, j in pj.items()))
        rc = v.get("recall")
        if rc:
            print(f"漏报登记 自 {rc['from']}：" + "；".join(
                f"{k} 下跌顶 {j['n']} 个、抓到 {j['caught'] if j['caught'] is not None else 0} 个/{j['verdict']}"
                + (f"（p = {j['p']:.3f}）" if j["p"] is not None else "") for k, j in rc["judge"].items()))
    br = d.get("breadth")
    if br:
        nw, rg = br.get("now") or {}, br["registry"]
        print(f"宽度背离：截止 {nw.get('date')} 分 {nw.get('score')}（门槛 {br['th']:g}、连 {br['persist']} 日）  "
              f"纳指距一年高点 {nw.get('dd')}%{'（在高位）' if nw.get('gate') else ''}  "
              f"{'亮' if nw.get('flag') else '不亮'}  历史 {br['days']} 天 / {len(br['episodes'])} 段  "
              f"登记 自 {rg['from']}：{len(rg['rows'])} 段/{rg['judge']['verdict']}"
              + (lambda r: f"  抓顶 {r['judge']['n']} 个/{r['judge']['verdict']}" if r else "")(br.get("recall")))
    for k, fl in d["alerts"]["flags"].items():
        pos = np.where(np.array(fl))[0]
        if not len(pos):
            print(f"  {k:10s}   0 天"); continue
        f = fwd.iloc[pos].dropna()
        print(f"  {k:10s} {len(pos):3d}天 / {len(_runs(pos)):2d}段 / {len(_runs(pos, H))} 事件   "
              f"后{H}日 {f.mean()*100:+.2f}% / {(f < 0).mean()*100:.0f}%为负 / 最差 {f.min()*100:+.1f}%")


if __name__ == "__main__":
    main()
