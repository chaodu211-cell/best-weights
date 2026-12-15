"""multpl 停更时，自下而上推算下一个季度的标普500 TTM 名义 EPS（2026-12-15 加）。

做法：stockanalysis.com 的 S&P 500 成分股表给出每家的指数权重和市值；各家季度报表页给出归属普通股的季度净利润
（来源 S&P Global Market Intelligence）。指数的盈利收益率 = Σ 权重 × (近四季净利润 ÷ 市值)，与 S&P 指数 EPS ÷ 点位
是同一个量（多类股各按公司总市值算，自动抵消）。用同一组权重分别算出上一季、本季的收益率，
本季 TTM EPS = 上一季已知 TTM EPS × 本季收益率 ÷ 上一季收益率——只取环比，权重、股数和成分的差别相互抵消。

2024Q3~2026Q2 与 multpl 逐季核对：季度环比除 2024Q3（差 1.3 个百分点）外都在 0.4 个百分点以内。
它是推算值，不是 S&P 公布值；multpl 或 S&P 有了真实值，表里的值优先（refresh_eps 里表 > 手工补录 > 推算）。

只在需要时运行（refresh_eps 判断：下一季度季末后 ≥ BU_START_DAYS 天、表和手工补录里都还没有）。
每家报表缓存在 raw/eps_bu/，只重抓还没出本季报表的公司，所以第一次约 10 分钟，之后每天只补零星几家。
"""
import json, os, re, time
from datetime import datetime, timedelta

BU_START_DAYS = 60      # 季末后多少天开始试算（大部分公司 45 天内发完财报，零售商约 60 天）
BU_MIN_COVER = 0.97     # 本季、上一季都要有 ≥ 97% 指数权重的公司报出完整四季，才出数
BU_PACE = 0.8           # 两次请求间隔（秒），对网站客气一点
LIST_URL = "https://stockanalysis.com/list/sp-500-stocks/"
FIN_URL = "https://stockanalysis.com/stocks/{slug}/financials/?p=quarterly"


def calq(datekey):
    """财报季末日 → 日历季度（往前挪 45 天再取季度：苹果 9-26 → Q3，零售商 10-31 → Q3、1-31 → Q4）。"""
    t = datetime.strptime(datekey, "%Y-%m-%d") - timedelta(days=45)
    return t.year, (t.month - 1) // 3 + 1


def qkey(qend):
    t = datetime.strptime(qend, "%Y-%m-%d")
    return t.year, (t.month - 1) // 3 + 1


def prev_q(yq, k=1):
    y, q = yq
    q -= k
    while q <= 0:
        q += 4
        y -= 1
    return y, q


def parse_list(html):
    """成分股表 → [(slug, symbol, 权重, 市值)]。页面内嵌的数据行形如 ["AAPL","Apple Inc.",8.0641,332.67,-1.77,4834420985940]。"""
    rows = re.findall(r'\["([A-Z][A-Z.\-]*)","(?:[^"\\]|\\.)*",([\d.eE\-]+),[\d.]+,-?[\d.]+,(\d+)\]', html)
    slugs = dict(re.findall(r'href="/stocks/([^/"]+)/">([^<]+)</a>', html))
    bysym = {v: k for k, v in slugs.items()}
    out = []
    for sym, w, cap in rows:
        if sym in bysym:
            out.append((bysym[sym], sym, float(w) / 100, float(cap)))
    return out


def parse_fin(html):
    dk = re.search(r'overviewPeriods:\{datekey:(\[[^\]]*\])', html)
    ni = re.search(r'netinccmn:(\[[^\]]*\])', html)
    cur = re.search(r'details:\{source:"[^"]*",currency:"([^"]+)"', html)
    if not (dk and ni):
        raise ValueError("页面里找不到季度净利润")
    return {"datekey": json.loads(dk.group(1)), "ni": json.loads(ni.group(1)), "cur": cur.group(1) if cur else None}


def quarter_ni(rec):
    out = {}
    for d, v in zip(rec["datekey"], rec["ni"]):
        if v is not None:
            out.setdefault(calq(d), float(v))
    return out


def ttm(qs, yq):
    ks = [prev_q(yq, k) for k in range(4)]
    return sum(qs[k] for k in ks) if all(k in qs for k in ks) else None


def index_yield(members, recs, yq):
    """Σ 权重 × TTM 净利润 / 市值，按有完整四季的公司的权重归一。返回 (收益率, 覆盖权重)。"""
    num = cov = 0.0
    for slug, sym, w, cap in members:
        r = recs.get(slug)
        if not r or cap <= 0 or r.get("cur") not in (None, "USD"):
            continue
        t = ttm(quarter_ni(r), yq)
        if t is None:
            continue
        num += w * t / cap
        cov += w
    return (num / cov if cov else None), cov


def fetch_members(get):
    return parse_list(get(LIST_URL))


def load_recs(members, cache_dir, get, need_q, today, log=print):
    """各家报表：缓存里已有本季（need_q）的直接用；没有的（还没发财报或缓存过期）重抓。"""
    os.makedirs(cache_dir, exist_ok=True)
    recs, fetched, failed = {}, 0, []
    for slug, sym, w, cap in members:
        f = os.path.join(cache_dir, f"{slug}.json")
        rec = None
        if os.path.exists(f):
            try:
                rec = json.load(open(f))
            except ValueError:
                rec = None
        if rec is None or need_q not in quarter_ni(rec):
            try:
                time.sleep(BU_PACE)
                rec = parse_fin(get(FIN_URL.format(slug=slug)))
                rec["fetched"] = today
                json.dump(rec, open(f, "w"))
                fetched += 1
            except Exception as e:
                failed.append(f"{sym}:{type(e).__name__}")
        if rec is not None:
            recs[slug] = rec
    log(f"   自下而上：{len(members)} 家，重抓 {fetched} 家" + (f"，失败 {len(failed)}（{', '.join(failed[:8])}…）" if failed else ""))
    return recs


def estimate(members, recs, base_qend, base_eps, target_qend, min_cover=BU_MIN_COVER):
    """返回 (target TTM EPS 或 None, 说明)。"""
    tq, bq = qkey(target_qend), qkey(base_qend)
    if prev_q(tq) != bq:
        return None, f"只推相邻一季（{base_qend} → {target_qend} 不相邻）"
    yt, ct = index_yield(members, recs, tq)
    yb, cb = index_yield(members, recs, bq)
    if not yt or not yb or ct < min_cover or cb < min_cover:
        return None, f"覆盖不足：本季 {ct:.1%}、上一季 {cb:.1%}（需 ≥ {min_cover:.0%}）"
    v = base_eps * yt / yb
    return v, f"{base_qend} {base_eps:.2f} × 收益率 {yt:.5f}/{yb:.5f}（{yt / yb - 1:+.1%}）= {v:.2f}；覆盖 {ct:.1%} / {cb:.1%}"


def check_against(members, recs, known):
    """用表里已知的相邻季度对照环比（只打印，不影响出数）。known: {季末: EPS}，升序取最后三季。"""
    ks = sorted(known)[-3:]
    msg = []
    for a, b in zip(ks, ks[1:]):
        ya, _ = index_yield(members, recs, qkey(a))
        yb, _ = index_yield(members, recs, qkey(b))
        if ya and yb:
            msg.append(f"{b[:7]} 推算 {yb / ya - 1:+.1%} / 表 {known[b] / known[a] - 1:+.1%}")
    return "；".join(msg)
