# -*- coding: utf-8 -*-
"""最优拟合口径的红点：与 engine.SELL_W 不同的一套权重，单独成页，不影响生产流水线。

—— 这套权重是怎么来的（2026-09-18 重标）——
在训练窗（2017-10 至今）上把**12 个最小独立因子**当自由参数扫，判据是**真实规则**
（温度 > 门槛连 3 日，门槛对齐到 66 天）触发后 **30 个交易日** QQQ 的平均收益。
两段式：先用 0/1/2 三档扫全部 12 个因子（531441 个组合）定形状，再对入选的
6 个因子用 0~4 细扫（14833 个组合）。最优解：

    市值跑赢等权 11% · TOP2抱团 22% · 杠杆多空比 17% · 杠杆交易强度 17%
    · VIX绝对刻度 22% · 前2%成交额个股占比 11%

落到本文件里时**没有把因子拆开**（保住上涨拥挤度"只在上涨市成立、下跌市填 50"
那道语义门闸），而是把扫描结果折进两个复合量的内部比例：
  · 上涨拥挤度 = 市值跑赢等权 1 : 宽度恶化 0 : 贴近峰值 0（后两个扫出来就是 0）
  · 杠杆温度   = 多空比 1 : 交易强度 1  ←  **不是 leverage.py 的 3:1**
实测门闸加不加**逐日完全相同**（拥挤度只占 11% 权重，下跌市那些天离门槛太远，
门闸从没在触发边缘生效过），所以保留它零成本。

实测（raw_long，训练窗 2017-10 起，前瞻 30 日，基准 +2.46%／32%为负）：
    本口径（杠杆1:1）  门槛 81.7  65天/12段/7事件  -9.16%／94%为负  边际 -11.62pp
    同权重但杠杆3:1    门槛 82.9  66天/14段/9事件  -6.51%／74%为负  边际  -8.98pp
    上一版（63日标定） 门槛 83.0  67天/18段/8事件  -5.33%／73%为负  边际  -7.79pp
也就是说，光把杠杆内部从 3:1 改成 1:1 就值 2.65pp——扫描里杠杆交易强度的权重
秩相关是 -0.475（12 个因子里最强），多空比只有 -0.017（几乎无影响），
而 leverage.py 把 75% 的权重给了多空比，方向正好反过来。

【必读】这套权重**只在训练窗上标定过**，是用户明确要求"只考虑训练窗"下的产物。
留出集（2011-2017）没有参与筛选，也没有为它背书；同类扫描里训练窗前 50 名在
留出集上的边际是 +0.04pp（≈零）。别把上面的数字当成前瞻预期。
完整方法与反面证据见 `过拟合风险评估.md` 第七节。

与生产红点（engine.SELL_W）的差别：
  · 删掉 站上MA20、换手率（扫描里这两格加权重只会变差：秩相关 +0.317 / -0.020）
  · 删掉 上涨拥挤度里的 宽度恶化 与 贴近峰值 两项
  · 加入 VIX 绝对刻度 与 前10%成交额个股占比（2026-11-12 起）
  · 杠杆温度权重 2/9 → 3/9，且内部比例 3:1 → 1:1
"""
import json
import os
import numpy as np
import pandas as pd
import engine as E

# 检验前瞻窗口：30 个交易日（2026-09-18 起，此前仓库各处用的是 63）
FWD = 30

# 上涨拥挤度内部：市值跑赢等权 : 宽度恶化 : 贴近峰值
ALT_LEGS = (1.0, 0.0, 0.0)
# 「市值跑赢等权」的等权一侧：真实等权 ETF 的复权价（2026-10-01 起）。原先用今天的 503 只成分股自建、
# 回填全部历史，有幸存者偏差（2005-2026 年化 16.4%，RSP 只有 10.0%），成分股每次调整还会改写历史读数。
# 同口径（63 日、下跌市记 50）下这个因子读数 ≥90 之后 30 日 QQQ 的热端边际（2008-16 / 2017-26）：
# 自建 −1.17 / −1.13pp，RSP −2.61 / −2.34pp，官方 ^SP500EW −2.37 / −2.62pp。
# 取 RSP 而不是 ^SP500EW：效果相同，RSP 2003 年起就有、与 SPY 同为复权（含分红）口径，且走同一个数据源。
EW_SYM = "RSP"
RAW_HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
# 杠杆温度内部：多空比 : 交易强度（leverage.py 锁死的是 3:1，这里按扫描结果取 1:1）
# 2026-09-30 起两项的原始量并入「正股成交额前十」的单股杠杆与反向 ETF；
# 蓝点用的杠杆多空比同日起也换成同一口径（blue_lev_splice）
LEV_INNER = (1.0, 1.0)
# 五个格子的权重（归一后 = 拥挤度11% / TOP2 22% / 杠杆33% / VIX 22% / 前10%占比11%）
#
# —— 2026-09-20 曾把抱团类减半，2026-09-21 已全部回退，原因记在这里 ——
# 减半版（TOP2 13%、前2% 7%、门槛 81.6）的出发点是："若 AI 集中行情延续，抱团水平
# 变成常态就不再含信息"。2023 年后抱团的秩相关确实塌到 -0.002±0.189，看着像失效。
# 回退的三条理由，按说服力排序：
#
# 1. **它砍掉的正是这轮行情最可能的收尾形态。** 2018-08-27~30 是全样本里最典型的
#    极致抱团顶（TOP2 93~99.8、前2% 81~98.2 同时顶格，触发后 30 日 QQQ -6.8/-9.0/
#    -6.3%）。减半后 08-29 温度 81.5，比门槛低 **0.1**，三日连续链从中间断开，整段消失。
#    若真如假设那样"集中度继续升高"，这类顶只会更可能出现——在需要探头的前夜拆探头。
# 2. **33% 是扫描出来的峰值，不是随手落的点。** 内核固定、抱团按 TOP2:前2%=2:1 从 0
#    扫到 53%（门槛每档重标到 66 天）：0% -5.47% / 11% -6.49% / 20% -7.68% /
#    27% -8.77% / **33% -9.02%** / 38% -8.86% / 50% -7.93%。两侧都下滑，峰在 33%。
#    而且抱团要 ≥27% 才开始捞到 2018-08，≥33% 才完整捞到。
# 3. **"抱团失效"的证据只有 1.4σ**（2025-2026 段 -0.002±0.189 vs 2023-2024 的
#    -0.311±0.109，该段只相当于 13 个互不重叠的 30 日区间）。同一批数据同样支持另一种
#    读法：集中度一路在升但尚未兑现，所以统计上看不出预测力——那不等于指标坏了。
#    佐证：2025-2026 段 TOP2 的离散度是全样本最高的 32.2，不是被钉住，是波动了没兑现。
#
# 两个附带结论（2026-09-21、成分股回填旧口径的历史记录）：
#   · **CROWD_TOP_FRAC = 0.02 是最优**。前 0.5/1/2/3/5/10% 六档，门槛各自重标到 66 天：
#     -7.54 / -8.13 / **-9.02** / -8.80 / -8.56 / -8.79%。1%~10% 是一片平台，2% 是峰。
#   · **抱团两项都不要平滑**。前2% 取 MA5：秩相关从 -0.084 改善到 -0.106，实际成绩却从
#     -9.02% 掉到 -7.69%，2018-08 从 4 天削到 2 天；六个百分比档位无一例外。TOP2 取
#     MA3/5/10 同样：秩相关 -0.134/-0.142/-0.154 一路变好，成绩 -7.23/-7.36/-7.42%
#     一路变差。抱团见顶是**尖峰事件**，平滑正好削在信号最需要分辨力的地方。
#     这是"别拿秩相关去挑闸门因子"（见 engine.py）的又一个实例。
#
# 什么情况下才重新考虑减半：抱团的秩相关在**独立区间数 ≥20** 的样本上仍然接近零
# （即再观察 6~9 个月），并且那期间出现过至少一次抱团顶而红点没响。
# 完整论证与这次往返的全过程见 `权重改动记录.md`。
ALT_W = {"narrow": 1.0, "top2": 2.0, "lev": 3.0, "vix_abs": 2.0, "topshare": 1.0}
# 门槛：训练窗内对齐到 66 天（与生产红点同频）。加门闸与不加门闸的最优门槛都是 81.7。
# 改权重必须同时重标门槛——2026-09-20 减半时重标到 81.6，回退时一并改回 81.7。
# 2026-10-01 等权一侧换成 RSP（EW_SYM）后重标，训练窗 2017-10-18~2026-09-30：连 3 日温度第 65~67 高并列 82.569，
# 恰好 66 天取不到，取最接近的 82.5（67 天/8 段，与换源前 81.7 的 67 天同频）；82.6 只剩 64 天。
# 2026-11-10 成分股改按在册区间取样本（members.py：后来才纳入的股票，纳入日之前不进横截面因子）后重标。
# 同一训练窗里新口径连 3 日温度第 64~67 高是 82.21 / 82.21 / 82.21 / 82.20，第 68 高 81.94：82.0~82.2 都是 67 天/7 次，
# 取中间的 82.1（与此前 82.5 的 67 天同频，ALT_DESIGN_RATE 不变）；门槛留在 82.5 只剩 63 天。
# 新旧对照（同一份行情，训练窗，之后 30 日 QQQ）：旧 67 天/8 次、比基准 −11.25pp、93% 为负、事件首日 −2.24%；
# 新 67 天/7 次、−8.95pp、82% 为负、事件首日 −3.36%；抓到的下跌顶都是 5/8。少掉的主要是 2020-01~02 那段（26 → 17 天，
# 当时还没进指数的特斯拉占了全篮子成交额的一成多）和 2017-11-07 那 1 天误报。以前的数字偏乐观，现在这个更接近当时真能看到的。
# 2026-11-12 个股成交额分项改为前 10% 后，沿用训练窗 2017-10-18~2026-09-30（2249 日）重标。
# 连 3 日温度第 64~66 高并列 82.65238，第 67~69 高并列 82.64850，第 70 高 82.58536，67 天不可达。
# 最近可达的是 66 天，门槛区间 [82.64850088, 82.65238095)，取中间的 82.65（66 天/13 段/7 事件）。
# 一位小数 82.6 为 69 天、82.7 为 63 天，因此本次保留两位小数以对齐最近的触发天数。
# 设计频率仍为 67/2249。空心红点门槛与二次顶参考红点随新温度自动重算。
# 2026-12-08 重标：2026-11-17 扩充指数及单股反向 ETF 篮子，杠杆因子全部历史随之重算，门槛未动，
# 训练窗在 82.65 下只剩 63 天（线上 11-16 数据为 62 天），等于把红点悄悄调严。同一训练窗、全精度温度重算：
# 连 3 日温度第 64~66 高并列 82.64850，第 67 高 82.53369，第 68 高 82.48730，67 天的门槛区间为
# [82.48730, 82.53369)，取 82.5（67 天/7 事件，回到设计频率 67/2249）。新增的 4 天是 2021-11-11/12/15、2024-05-28。
# 训练窗之后 30 日 QQQ：82.65 为 63 天、比基准 −8.61pp、82% 为负；82.5 为 67 天、−8.02pp、77% 为负（重标只对齐频率，不按成绩挑）。
ALT_TH = 82.5   # 2026-12-12 起实心红点不再用这个固定门槛，只留作历史标定记录与对照（见下方 RED_ROLL_*）
# —— 实心红点门槛改为滚动 5 年分位（2026-12-12）——
# 固定门槛是用 2017-10~2026-09 全部数据一次标定的，回测里用了"未来"才知道的门槛。改为：前一日及以前
# 5 年（至少 2 年）「连 3 日最低温度」的第 1−67/2249 分位，触发频率仍按设计值 ALT_DESIGN_RATE，无前视。
# 对 strategy- 设置_11 的回测（2007-2026）：固定 82.5 为 99.3%/−38.4%；滚动 3 年 94.9%/−44.3%、
# 5 年 96.9%/−38.4%、10 年 91.4%/−38.4%；全部按年重标为 78~84%。取 5 年。
RED_ROLL_WIN, RED_ROLL_MINP = 1260, 504
ALT_PERSIST = 3

# —— 红点有效性检验（2026-09-24 加，只加显示与一种并列信号，不改上面的红点）——
# 起因：放到 2007-2016 长面板上，81.7 十年只亮 2 天。原因是四个滚动分位因子把原始值的
# **趋势方向**变成读数高低：TOP2、杠杆交易强度的原始值 2010-16 下降、2017 后上升，
# 温度基数因此差 6.7 分，因子间相关 0.02 对 0.21。固定门槛在另一个时代就够不着。
# 设计触发频率：标定窗口生产数据上红点占交易日的比例。它是"设计值"，定下后不随数据更新，只在重标门槛时
# 跟着重定；现在只用来定自适应门槛取哪个分位（见下）。2026-09-18 标定（2017-10-18~2026-09-18）为 65/2241；
# 2026-10-01 换 RSP 重标（~2026-09-30）为 67/2249。2026-11-12 仍沿用这个设计值。
ALT_DESIGN_RATE = 67 / 2249
# 近 2 年实际触发频率（RATE_WIN = 504，对照上面的设计值）2026-10-11 按用户要求取消：它不看这两年有没有
# 该亮的顶，近 2 年确实没有该标红点的时点时读数就是 0，说明不了红点失效。实测训练窗里它报过 4 段「明显低于
# 设计」（2017-10~2018-03、2019-07~2020-01、2023-11~2024-07、2026-07 起），没有一段对应漏掉的顶——前三段
# 之后红点按时抓到 2018-08、2020-02、2024-07 的顶，第四段开始前 6 周刚抓到 2026-06 的顶；训练窗里真正漏掉的
# 2020-09、2022-08（熊市反弹）、2025-02 三个顶，发生时它都没报。
# （更早还试过"过去一年温度第 97 分位 < 81.7 就判亮不了"：之后 63 日内仍有 10% 会亮，
#   2016-12 以来 9 次红点里 5 次恰恰从这个状态里冒出来——单看一年说明不了什么。）
# 自适应门槛（空心红点）：前一日及以前 3 年（至少 2 年）连 3 日温度的同频分位，无前视。
# 长面板实测：2010-16 固定门槛只亮 2 天，自适应 64 天 / 相对基准 −1.83pp，下跌顶多抓 3 个
# （2010-04、2012-04、2015-07）；2017 后 −8.19pp（固定 −10.68pp）。代价是训练窗里弱一些。
AD_WIN, AD_MINP = 756, 504
# 滚动 IC：温度与之后 FWD 日收益的 Spearman 相关，窗口 252 日，月末更新。t 日只能用到
# t−FWD 为止的样本（之后的收益那天还不知道）。负值＝温度高之后跌。长面板上 2010-16
# 平均 −0.20、2018-26 平均 −0.30；它量的是整个分布（含"温度低之后涨"那一端），不等于顶部预警质量。
IC_WIN = 252
# 热端表现（2026-10-01 起替代网页上的滚动 IC）：IC 量的是整个分布的单调关系，红点却只用最热的一小段。
# 2026-09 的 IC 只有 −0.08，拆开看是冷端失灵——温度 <40 的日子之后 64% 还在跌（2026-02~03 一边跌一边冷），
# 热端照常（>81.7 的 9 天之后 89% 为负）。所以网页改看热端：过去 HOT_WIN 日里温度 ≥ HOT_LVL 的日子，
# 之后 FWD 日收益减同期全部日子的均值（pp）；窗口与 IC 相同（止于 t−FWD，月末更新），热端少于 HOT_MIN 天不出数。
# 70 取的是分档收益开始明显走弱的位置（2018-26：60-70 +2.7%、70-81.7 +1.1%、>81.7 −4.8%），没有按结果挑。
# 2026-11-12 按原分档规则复核，训练窗新口径 60~70 +2.56%、70~82.65 +0.85%、≥82.65 −4.68%，仍取 70。
# 参照：生产数据 2018-26 年 94% 的月份为负、中位 −2.4pp；长面板 2008-16 年 68% 为负、中位 −0.9pp，
# 但那段 41% 的月份热端不足 10 天。
HOT_LVL, HOT_WIN, HOT_MIN = 70.0, 252, 10
# 预先登记：起算日之后首日出现的红点事件写进 _红点预登记.csv（只追加、不改写），
# 按事先定好的标准评判——这是唯一不受标定过拟合影响的检验。标准写在 说明.md。
PREREG_FROM = "2026-09-25"
PREREG_MIN_EVENTS, PREREG_P, PREREG_DRAWS, PREREG_SEED = 5, 0.10, 10000, 20260924
# 漏报的预先登记（2026-10-11 定，起算日 2026-10-12，此后不改）：上面那份只看红点亮了之后准不准，
# 红点一直不亮时它永远「累积中」。这份反过来，以真实下跌顶为条件，看顶前红点亮没亮；没有顶就不评判。
# 下跌顶（只算非熊市反弹）：纳指某日收盘比它低 RECALL_DD 以上时确认，顶 = 确认日之前 RECALL_LOOK 个交易日里
# 收盘最高的那天，且须是过去 RECALL_HI 个交易日（含当天）的最高收盘；已登记的顶之后 RECALL_LOOK 个交易日内
# 再出现的顶算同一轮。这样写只用确认那天已有的数据，2007-07 以来逐个复现了 scan_window.tops 去掉熊市反弹后的
# 14 个顶，确认日也相同。顶前 RECALL_PRE 日至顶后 RECALL_POST 日内亮过红点算抓到，红点以 _信号快照.csv 为准。
# 评判：登记的顶 ≥ RECALL_MIN 个后，把快照里的红点序列整体循环平移（每种平移各算一次，不抽样），
# p = 平移后抓到的顶不少于实际的比例；p < RECALL_P 判通过。实心、空心分开判。标准写在 说明.md。
RECALL_FROM = "2026-10-12"
RECALL_DD, RECALL_LOOK, RECALL_HI = 0.11, 63, 252
RECALL_PRE, RECALL_POST = 30, 5
RECALL_MIN, RECALL_P = 5, 0.10

# 二次顶监测（2026-11-11 冻结；独立于红蓝黄点，预登记起算日 2026-11-12）。
# QQQ复权收盘；参考顶沿用drawdown_tops，顶前30至顶后5交易日亮过任一红点。
# 确认日之后、顶后252日以内首次收盘重回旧顶，且此前最深回撤严格小于15%才进入。
# 观察期内首次收盘低于MA50触发；含进入及结束日，每轮只记一次。
# 结束先到者：收盘严格高于旧顶10%、距观察期最高收盘回落至少11%、顶后378日。
# 同一天先记触发再结束。参考红点只看当日及以前；未来5日的红点不会提前认定。
# 预登记只收起算日（含）后新进入的轮次；每轮进入/首次触发各追加一行。
# 评价沿用红点登记的收益随机对照法，但窗口为本研究冻结的63日；最低收盘跌幅另列。
RETEST_FROM = "2026-11-12"
RETEST_ENTRY_DAYS, RETEST_EXTRA_DAYS = 252, 126
RETEST_DD_LIMIT, RETEST_BREAKOUT, RETEST_DD = .15, .10, .11
RETEST_MA, RETEST_FWD = 50, 63
RETEST_MIN, RETEST_P, RETEST_DRAWS, RETEST_SEED = 5, .10, 10000, 20261111

# —— 集中度状态提示：2026-09-28 加，2026-10-12 按用户要求删掉（卡片、conc_state / conc_label、CONC_* 常量）——
# 它只是页面上的读数说明，不进任何信号：按 TOP2、前2% 原始值的「上升占比」「水平分位」分成趋势上升期 / 高位走平期 /
# 回落期 / 正常，再配一句怎么读（趋势上升期的高读数「单看意义有限」、正常时「读数可以直接看」等）。
# 删掉的原因：这些读法和数据对不上。2007-07~2026-09 TOP2 读数 ≥80 之后 30 日相对基准：趋势上升期 −1.7pp（7 段）、
# 高位走平期 −0.7pp（20 段）、回落期 −0.7pp（8 段）、正常 +1.0pp（11 段）——和卡片说的强弱顺序相反（段数少，
# 差别在噪声里，但至少不支持）。2017 年后红点抓到的 5 个顶里，2018-08、2024-07、2026-06 三个在红点亮的那几天
# TOP2 都是趋势上升期、读数 72~100，卡片当时说的正是「单看意义有限」。它要防的两种失真（持续上升误报、
# 高位走平沉默）改由两份预先登记按实际结果判；真正改集中度权重的条件仍是上面 2026-09-21 写的那条。

# VIX 绝对刻度的锚点：10→最热(100)，20→中性(50)，40→最冷(0)。
# 用固定锚点而不是滚动分位是实测结论；30 日口径下 VIX 是 12 个因子里秩相关最强的
# 一个（-0.177），而 63 日口径下它几乎无用（-0.074）——它量的本来就是眼前的恐慌。
VIX_ANCHORS = (10.0, 20.0, 40.0)

LABELS = {"narrow": "市值加权跑赢等权", "top2": "TOP2抱团", "lev": "杠杆温度",
          "vix_abs": "VIX绝对刻度", "topshare": f"前{E.CROWD_TOP_FRAC:.0%}成交额占比"}


def lev_single(idx, lev_pct):
    """红点杠杆因子并入「正股成交额前十」的单股杠杆 ETF（2026-09-30 起，规则与来历见 single_lev.py）。

    lev_pct: engine.leverage_monitor 的分位（只含指数杠杆 ETF）。
    → (拼接后的 lev_pct, 页面用的说明 dict 或 None, 新口径原始量 dict（ratio/ratio_daily/intensity）或 None)。
    single_lev.FROM 之前用纯指数的分位；
    之后换成新口径的分位——新口径的原始量与它自己同口径的过去 252 日比，不和旧口径混比。
    多空比、交易强度的公式与 leverage.letf_components 完全相同，只是做多/做空两边各加上单股杠杆 ETF 的成交额；
    单股部分为 0 的年份，新旧原始量逐日相同。蓝点的杠杆多空比用返回的原始量另行拼接（blue_lev_splice）。
    """
    import leverage as LV
    import single_lev as SL
    m = SL.load()
    if not m:
        return lev_pct, None, None
    got = E.load_many(SL.etfs(m))
    if not got:
        return lev_pct, None, None
    dvl = LV._sum_dv(E.load_many(E.LEV_LONG), idx)
    dvs = LV._sum_dv(E.load_many(E.LEV_SHORT), idx)
    base = {t: E.load(t) for t in LV.BASE_ETFS}
    dvb = LV._sum_dv({t: d for t, d in base.items() if d is not None}, idx)
    if dvl is None or dvs is None or dvb is None:
        return lev_pct, None, None
    # 正股成交额排名只在当时在册的成分股里排（E.load_stocks，2026-11-10 起；此前是今天的名单）
    sdv = pd.DataFrame({t: LV.dollar_volume(d) for t, d in E.load_stocks().items()}).reindex(idx)
    edv = pd.DataFrame({t: LV.dollar_volume(d) for t, d in got.items()}).reindex(idx)
    la, sa, picks = SL.components(idx, sdv, edv, m)
    L, S = dvl + la, dvs + sa
    ratio_daily = L / (L + S).replace(0, np.nan) * 100.0
    ratio = ratio_daily.rolling(LV.LEV_SMOOTH, min_periods=1).mean()
    inten = ((L + S) / dvb.replace(0, np.nan) * 100.0).rolling(LV.LEV_SMOOTH, min_periods=1).mean()
    new = pd.DataFrame({"ratio": E.rolling_pct(ratio), "intensity": E.rolling_pct(inten)}, index=idx)
    on = idx >= pd.Timestamp(SL.FROM)
    out = lev_pct.copy()
    for c in ("ratio", "intensity"):
        if c in out.columns:
            out.loc[on, c] = new.loc[on, c]
    t = idx[-1]
    tot = float((L + S).loc[t])
    info = {"from": SL.FROM, "top_n": SL.TOP_N, "active": bool(on[-1]), "picks": list(picks.loc[t]),
            "share": (None if not tot else round(float((la + sa).loc[t]) / tot * 100, 1)),
            "n_etfs": len(got), "n_map": len(SL.etfs(m)), "map_updated": json.load(open(SL.MAP_JSON, encoding="utf-8"))["updated"],
            # 新旧两种口径在同一天的读数，供核对"切换处没有跳变"
            "old_now": {c: (None if c not in lev_pct.columns or not np.isfinite(lev_pct[c].loc[t]) else round(float(lev_pct[c].loc[t]), 1)) for c in ("ratio", "intensity")},
            "new_now": {c: (None if not np.isfinite(new[c].loc[t]) else round(float(new[c].loc[t]), 1)) for c in ("ratio", "intensity")}}
    return out, info, {"ratio": ratio, "ratio_daily": ratio_daily, "intensity": inten}


def blue_lev_splice(adj_like, dirs, ratio, fast):
    """蓝点的杠杆多空比同样自 single_lev.FROM 起换新口径（2026-09-30 用户定：红点、蓝点用同一个多空比）。

    adj_like: engine.compose 的方向修正后分位（fast=True 是判定用的当日口径 adjf，False 是展示用的平滑口径 adj）；
    ratio: 对应口径的新多空比原始量（当日值或 5 日均）。分位与方向修正走 engine.compose 同一条路，只换这一列的输入；
    FROM 之前用纯指数的分位。首次并入时的对比（2022-08 起 31 个 VIX ≥ 30 的日子）：蓝点逐日相同，温度差最大 2.3 分。
    """
    import single_lev as SL
    if "leverage" not in adj_like.columns:
        return adj_like
    _, adj_new, _, _ = E.compose(pd.DataFrame({"leverage": ratio}), dirs, fast=fast)
    out = adj_like.copy()
    on = out.index >= pd.Timestamp(SL.FROM)
    out.loc[on, "leverage"] = adj_new["leverage"].reindex(out.index)[on]
    return out


def equal_weight(idx):
    """等权一侧（EW_SYM 的复权收盘）。分析脚本用的长面板（~/us2/raw_long）里没有它，就从本仓库 raw/ 取——
    它是外部 ETF，与用哪套成分股面板无关。取不到返回 None。"""
    d = E.load(EW_SYM)
    if d is None and os.path.abspath(E.RAW) != RAW_HERE:
        saved, E.RAW = E.RAW, RAW_HERE
        try:
            d = E.load(EW_SYM)
        finally:
            E.RAW = saved
    return d["close"].reindex(idx) if d is not None else None


def cap_vs_equal(cw, idx):
    """市值跑赢等权：cw（SPY 复权收盘，与 idx 同索引）近 NT_WIN 日相对等权一侧的超额，小数。等权缺失返回 None。"""
    eq = equal_weight(idx)
    return None if eq is None else (cw / cw.shift(E.NT_WIN)) / (eq / eq.shift(E.NT_WIN)) - 1.0


def alt_inputs(rawdf, adj, lev_pct, spy, idx):
    """返回最优拟合红点的五个分项（都是 0-100，与主口径同尺）。

    lev_pct: engine.leverage_monitor 返回的第一项（含 ratio / intensity 两列分位）。
    注意这里**不用**它返回的 lev_temp——那个是按 leverage.py 的 3:1 合成的。
    """
    cw = spy["close"].reindex(idx) if spy is not None else None
    nq = E.load("QQQ")
    nq = nq["close"].reindex(idx) if nq is not None else cw
    out = {}

    # 上涨拥挤度：内部只剩"市值跑赢等权"，但保留上涨市门闸与下跌市填 50 的语义
    gap = cap_vs_equal(cw, idx) if cw is not None else None
    if gap is not None and nq is not None:
        dd = (nq / nq.cummax() - 1.0) * 100.0
        near = ((dd + E.NT_DD) / E.NT_DD * 100.0).clip(0, 100)
        brd = E.rolling_pct(-(rawdf["ma20"] - rawdf["ma20"].shift(E.NT_WIN)))
        w1, w2, w3 = ALT_LEGS
        sc = (w1 * E.rolling_pct(gap) + w2 * brd + w3 * near) / (w1 + w2 + w3)
        out["narrow"] = sc.where(cw.pct_change(E.NT_WIN) > 0, 50.0).where(sc.notna())

    out["top2"] = adj.get("top2")
    if lev_pct is not None and {"ratio", "intensity"} <= set(lev_pct.columns):
        a, b = LEV_INNER
        out["lev"] = (a * lev_pct["ratio"] + b * lev_pct["intensity"]) / (a + b)
    vix = E.load_vix(idx)
    if vix is not None:
        out["vix_abs"] = 100.0 - E.abs_map(vix, VIX_ANCHORS)   # VIX 低 = 麻木 = 热
    if "_topshare" in rawdf.columns:
        out["topshare"] = E.rolling_pct(rawdf["_topshare"])
    return out


def alt_temperature(parts):
    """按 ALT_W 加权合成。任一分项缺失则当日无读数——与 compose_sell 同样的态度：
    宁可不出，也不用半套输入产出一个看似正常的数。"""
    keys = [k for k in ALT_W if k in parts and parts[k] is not None]
    if len(keys) != len(ALT_W):
        return None
    X = pd.concat([parts[k] for k in keys], axis=1)
    w = np.array([ALT_W[k] for k in keys], dtype=float)
    w = w / w.sum()
    t = pd.Series((X.values * w).sum(axis=1), index=X.index)
    return t.where(X.notna().all(axis=1))


# ---------- 蓝点：四项等权（2026-09-18） ----------
# 原本是六项等权（换手率/TOP2/上涨占比/站上MA20/杠杆多空比/ERP 各 1/6）。
# 2026-09-18 在训练窗上把 9 个候选因子 × 权重 0~3 扫了 261121 个组合，判据是真实规则
# （温度 < 门槛 且 VIX >= 30）触发后 30 日收益。扫描的最优是
# 「TOP2 1 / 站上MA20 1 / 杠杆多空比 3 / ERP 1」（多空比占 50%），但拆开看，改进的
# 四分之三来自**删掉两个因子**，而不是给多空比加权（SOXX 后 30 日，门槛每步重标到 42 天）：
#     六项等权（原）          +12.53% / 38%为负
#     只删换手率与上涨占比      +16.11% / 29%为负   ← +3.58pp，本文件采用这一步
#     再把多空比加到 3         +17.18% / 27%为负   ← 只再值 +1.07pp
#     对照：加 ERP 而不是多空比  +12.70% / 33%为负
# 那 +1.07pp 说不清：多空比单独用在 VIX>=30 的日子里，对后 30 日收益的秩相关只有
# -0.041（近零），而 ERP 是 -0.336；全网格上 ERP 的权重秩相关 +0.764 压倒性第一，
# 多空比只有 +0.158。"局部最优给多空比 50%"与"网格整体说该加 ERP"互相矛盾，
# 更像是把 2020-03 的入场点往后推了几天的局部拟合。故只取有机制解释的那一步。
#
# 为什么删这两项（这是有机制的部分）：
#   · 换手率——恐慌与狂热都会让成交额暴增，方向不可知；DIR_HALF 又让低于常态的部分
#     一律记 50，在暴跌里经常直接失声。
#   · 上涨个股占比——VIX >= 30 的日子里它几乎必然极低，等于常数，区分不出
#     "恐慌到位"与"恐慌刚开始"。
# 留下的四项覆盖两个维度：定位（杠杆多空比、站上MA20、TOP2抱团）与估值（ERP）。
#
# 【VIX >= 30 仍是独立闸门，不进温度】它是外生的绝对刻度，不是标出来的。
# 实测只用这道闸门就有 +6.2pp 边际，温度筛选再加约 5.6pp。
#
# 【必读】删因子这一步同样只在训练窗上验证过。按独立事件算（42 天只有 6~7 个事件），
# 标准误约 4.1pp，+3.58pp 仍在噪声量级内。留着这段话，别把它当前瞻预期。
BLUE_W = {"top2": 1.0, "ma20": 1.0, "leverage": 1.0, "erp": 1.0}   # 各 25%
BLUE_TH = 21.8   # 对齐到现行蓝点在生产数据上的触发天数（42 天）后重标；原六项等权口径是 25
BLUE_LABELS = {"top2": "TOP2行业成交额占比", "ma20": "站上MA20占比",
               "leverage": "杠杆资金多空比", "erp": "风险溢价ERP"}
# —— 判定用的蓝点温度里，ERP 只计便宜一侧（2026-10-09）——
# ERP 反向分位高于 BLUE_ERP_CAP 一律记 BLUE_ERP_CAP（中性），只能把温度往冷拉，不能一票否决。
# 起因：分位 ≥ 87.2 时另外三项全是 0 也到不了 21.8，蓝点在数学上亮不了。这种状态占全部交易日约三分之一
# （正确 ERP 口径下训练窗 32%、样本外 27%），而它恰好常出现在底部附近：「贵」来自慢变量追上来——
# 2022-06、2022-09/10 是 10 年期利率一年涨了 2.5 个百分点（重估期 2022-06-13 已退出，空心蓝点管不到），
# 2009-03 是滚动盈利崩塌。那几次另外三项平均只有 3~11。
# 实测（门槛 21.8 不动，实心蓝点之后 QQQ 30 / 63 日，正确 ERP 口径）：
#     训练窗 2017-10~  32 天/5 次 +17.9/+28.3%、63 日 0% 为负 → 39 天/6 次 +16.2/+23.6%、8% 为负
#     样本外 2007-16   66 天/5 次 +2.3/+4.4%、27% 为负     → 76 天/5 次 +4.4/+7.9%、24% 为负
# 现有蓝点一个不少；新增的要求另外三项均值 < 12.4（= (21.8×4 − 50) ÷ 3）。训练窗新增 2022-06-14/16/21（30 日 +12~16%）、
# 2022-09-26/27/30 与 10-12（63 日 −2.3/−3.7/−0.1/+6.5%，纳指 12 月回探），样本外新增 2009-02-23~03-09 大底（63 日 +21~43%）。
# 代价要认：训练窗里「贵」的一侧有信息（VIX ≥ 30 且另三项极冷时，ERP 便宜之后 63 日 +27%、贵只有 +3%）；
# 样本外正好反过来（便宜 +3.7%、贵 +22.9%）。两个时代反号，所以不让它否决。
# 上限 70~100 训练窗不变、40~60 结果相近；取 50 是因为它是中性点（与 DIR_HALF「低于常态不表态」同一思路），不是按结果挑的。
# 试过更差的：重估期内不计 ERP（实心不变，修不到 2022-10）、利率急升期不计 ERP（样本外 +1.2/+3.5%）、
# 只在利率急升期封顶（样本外抓不到 2009）、全程不计 ERP（训练窗 +13.6/+16.2%）、ERP > 50 时弃权（两段都更差）。
# 只用于判定；页面展示的蓝点温度（平滑口径）不封顶。
# —— 2026-12-15 复核（111 仓库 Codex 研究 + 独立审计）——
# 上面这些数字都是在「事后插值的盈利」上测的：multpl 季中月份的值要等季度公布后才写进表，旧引擎把今天的表整张前向填充，
# 2008-10~2009-02 的 ERP 因此提前"知道"了盈利崩塌、读成"贵"，蓝点没亮。按当时可见的盈利（engine.erp_point_in_time），
# 同一段 ERP 读成"便宜"，蓝点 2008-07~2009-06 亮 61 天（事后数据 27 天），阶梯在 2009 年 1~3 月顶在 3 倍。
# 所以判定再加一层：当时已公布 TTM EPS 同比下滑时，便宜加分按 W 打折（engine.ERP_TTM_SCALE，见 blue_erp_judge）。
# 2009 年中以后它一个蓝点都不改（2015-08/09 降幅小，温度仍够；2020-03 暴跌时已公布的盈利还在增长）。
# 证据只有 2008 一段、而且是看过之后定的规则——预先登记：下次 W<1 时单独记录被它取消的蓝点之后的走势。
# 门槛 21.8 与封顶 50 不动。
BLUE_ERP_CAP = 50.0


def blue_erp_judge(erp, erp_w=None):
    """判定用的 ERP 分项：先封顶 BLUE_ERP_CAP，再按盈利同比权重 W 把便宜一侧的加分打折：
    effective = CAP − W × (CAP − min(分位, CAP))。W=1 即旧口径，W=0 记中性。W 缺失按 1（不回填）。"""
    capped = erp.clip(upper=BLUE_ERP_CAP)
    if erp_w is None:
        return capped
    w = pd.Series(erp_w).reindex(erp.index).astype(float).fillna(1.0).clip(0.0, 1.0)
    return BLUE_ERP_CAP - w * (BLUE_ERP_CAP - capped)


def blue_temperature(adj_like, judge=True, erp_w=None):
    """按 BLUE_W 合成蓝点温度。传当日口径（adjf）、judge=True 得到判定用的那条（ERP 封顶 BLUE_ERP_CAP，
    并按 erp_w 打折，见 blue_erp_judge；生产传 rawdf["_erp_w"]），
    传平滑口径（adj）、judge=False 得到页面展示的那条（不封顶）。任一分项缺失则当日无读数。"""
    ks = [k for k in BLUE_W if k in adj_like.columns]
    if len(ks) != len(BLUE_W):
        return None
    X = pd.concat([blue_erp_judge(adj_like[k], erp_w) if (judge and k == "erp") else adj_like[k] for k in ks], axis=1)
    w = np.array([BLUE_W[k] for k in ks], dtype=float)
    w = w / w.sum()
    t = pd.Series((X.values * w).sum(axis=1), index=X.index)
    return t.where(X.notna().all(axis=1))


# ───────────────────────── 红点有效性检验 ─────────────────────────

def red_threshold(temp):
    """实心红点门槛：前一日及以前 RED_ROLL_WIN 日（至少 RED_ROLL_MINP 日）连 3 日最低温度的同频分位。"""
    t3 = temp.rolling(ALT_PERSIST, min_periods=ALT_PERSIST).min()
    return t3.shift(1).rolling(RED_ROLL_WIN, min_periods=RED_ROLL_MINP).quantile(1 - ALT_DESIGN_RATE)


def validity(temp, px):
    """红点有效性检验要用的几条序列，全部只用当时已有的数据。

    temp: 最优拟合红点温度（全历史）；px: 标的收盘（与 temp 同索引）。
    返回 dict：t3（连 3 日温度）、hot（滚动 5 年门槛红点）、th_red（其门槛）、th_ad（自适应门槛）、hot_ad（自适应红点）、
    ic（滚动 IC，月末更新后前向填充）、ic_m（只含月末那几个点）、fwd（之后 FWD 日收益）。
    """
    t3 = temp.rolling(ALT_PERSIST, min_periods=ALT_PERSIST).min()
    th_red = red_threshold(temp)
    hot = (t3 > th_red).fillna(False)
    th_ad = t3.shift(1).rolling(AD_WIN, min_periods=AD_MINP).quantile(1 - ALT_DESIGN_RATE)
    hot_ad = (t3 > th_ad).fillna(False)
    fwd = px.shift(-FWD) / px - 1
    ic = pd.Series(np.nan, index=temp.index)
    ends = temp.index.to_series().groupby([temp.index.year, temp.index.month]).max()
    for t in ends:
        i = temp.index.get_loc(t) - FWD          # 窗口止于 t−FWD：那天的前瞻收益在 t 日刚好可知
        if i < IC_WIN - 1:
            continue
        a, b = temp.iloc[i - IC_WIN + 1: i + 1], fwd.iloc[i - IC_WIN + 1: i + 1]
        m = a.notna() & b.notna()
        if m.sum() >= IC_WIN * 0.8:
            ic.loc[t] = a[m].corr(b[m], method="spearman")
    return dict(t3=t3, hot=hot, th_red=th_red, th_ad=th_ad, hot_ad=hot_ad, ic=ic.ffill(), ic_m=ic.dropna(), fwd=fwd)


def events(flag, gap=FWD):
    """把旗标切成事件：相隔不超过 gap 个交易日的算同一次。返回 [(首日, 末日), ...]。"""
    pos = np.where(flag.fillna(False).values)[0]
    out = []
    for p in pos:
        if out and p - out[-1][1] <= gap:
            out[-1][1] = p
        else:
            out.append([p, p])
    return [(flag.index[a], flag.index[b]) for a, b in out]


def prereg_judge(firsts, fwd):
    """按预先登记的标准评判一类信号。

    firsts: 该信号登记在案的事件首日；fwd: 之后 FWD 日收益。
    标准：前瞻收益已可知的事件 ≥ PREREG_MIN_EVENTS 次后，把同样个数的日子随机放在起算日之后
    （前瞻收益已可知的交易日里无放回抽取，PREREG_DRAWS 次），p = 随机均值 ≤ 实际均值的比例；
    p < PREREG_P 判"通过"，否则"未通过"。事件不够时是"累积中"。
    """
    pool = fwd[(fwd.index >= pd.Timestamp(PREREG_FROM))].dropna()
    got = [float(fwd.get(t)) for t in firsts if pd.notna(fwd.get(t, np.nan))]
    res = {"n": len(firsts), "n_known": len(got), "need": PREREG_MIN_EVENTS,
           "mean": (float(np.mean(got)) if got else None),
           "base": (float(pool.mean()) if len(pool) else None), "p": None, "verdict": "累积中"}
    if len(got) >= PREREG_MIN_EVENTS and len(pool) > len(got):
        rng = np.random.default_rng(PREREG_SEED)
        v = pool.values
        sims = np.array([rng.choice(v, len(got), replace=False).mean() for _ in range(PREREG_DRAWS)])
        p = float((sims <= np.mean(got)).mean())
        res.update(p=p, verdict="通过" if p < PREREG_P else "未通过")
    return res


def drawdown_tops(close):
    """下跌顶（只算非熊市反弹），按确认那天已有的数据逐日确认。返回 [(顶, 确认日), ...]，规则见 RECALL_* 注释。"""
    c = close.dropna()
    v = c.values
    hi = c.rolling(RECALL_HI, min_periods=RECALL_HI).max().values
    out, last = [], None
    for q in range(1, len(v)):
        a = max(0, q - RECALL_LOOK)
        p = a + int(np.argmax(v[a:q]))
        if last is not None and p - last <= RECALL_LOOK:
            continue
        if np.isfinite(hi[p]) and v[p] >= hi[p] and v[q] <= v[p] * (1 - RECALL_DD):
            out.append((c.index[p], c.index[q]))
            last = p
    return out


def recall_window(cal, top):
    """顶前 RECALL_PRE 日至顶后 RECALL_POST 日（交易日历 cal 上数），返回这些日期。"""
    i = cal.get_loc(top)
    return cal[max(0, i - RECALL_PRE): i + RECALL_POST + 1]


def retest_state(close, hot, hot_ad, registered=()):
    """逐日二次顶状态。信号只用截至当天的输入；评价不在本函数内。

    返回JSON可用的periods，以及按完整QQQ日历的observing（收盘后尚在观察）、trigger。
    registered为已登记轮次的日期/红点记录：当时登记的进入与触发日期优先，防后续红点修订抹掉轮次。
    价格始终用同一版复权序列，避免未来拆股让旧价格锚与新价格刻度混用。
    """
    c = close.dropna()
    cal, values = c.index, c.to_numpy()
    observing = pd.Series(False, index=cal)
    triggered = pd.Series(False, index=cal)
    if not len(c):
        return {"periods": [], "observing": observing, "trigger": triggered}
    solid = hot.reindex(cal).fillna(False).astype(bool).to_numpy()
    hollow = hot_ad.reindex(cal).fillna(False).astype(bool).to_numpy()
    ma = c.rolling(RETEST_MA, min_periods=RETEST_MA).mean().to_numpy()
    # drawdown_tops返回确认日，只在推进到确认日时加入，不能提前使用未来确认的顶。
    confirmed = {cal.get_loc(q): cal.get_loc(p) for p, q in drawdown_tops(c)}
    frozen = []
    for saved in registered:
        if not all(pd.Timestamp(saved[k]) in cal for k in ("top", "confirm", "entry")):
            raise ValueError("已登记二次顶的日期缺少QQQ收盘，不能静默丢弃")
        frozen.append({**saved, **{k: cal.get_loc(pd.Timestamp(saved[k])) for k in ("top", "confirm", "entry")},
                       "trigger": None if not saved.get("trigger") else cal.get_loc(pd.Timestamp(saved["trigger"]))})
    seeds = {r["entry"]: [] for r in frozen}
    for row in frozen:
        seeds[row["entry"]].append(row)
    rows = []
    for today, value in enumerate(values):
        if today in confirmed:
            p = confirmed[today]
            # 日期小幅修订仍由原登记轮次接管，不重复开一轮。
            if not any(abs((cal[p] - cal[r["top"]]).days) <= 45 for r in frozen):
                rows.append({"p": p, "q": today, "solid": False, "hollow": False,
                             "recross": None, "depth": None, "entry": None,
                             "trigger": None, "end": None, "reason": None, "high": None, "high_at": None,
                             "saved_trigger": None, "locked": False})
        for saved in seeds.get(today, []):
            p = saved["top"]
            rows.append({"p": p, "q": saved["confirm"], "solid": bool(saved["solid"]),
                         "hollow": bool(saved["hollow"]), "recross": today,
                         "depth": float(values[p:today + 1].min() / values[p] - 1),
                         "entry": today, "trigger": None, "end": None, "reason": None,
                         "high": value, "high_at": today, "saved_trigger": saved["trigger"], "locked": True})
        for row in rows:
            p = row["p"]
            if not row["locked"]:
                stop = min(today, p + RECALL_POST)
                row["solid"] = bool(solid[max(0, p - RECALL_PRE):stop + 1].any())
                row["hollow"] = bool(hollow[max(0, p - RECALL_PRE):stop + 1].any())
            if row["recross"] is None and row["q"] < today <= p + RETEST_ENTRY_DAYS and value > values[p]:
                row["recross"] = today
                row["depth"] = float(values[p:today + 1].min() / values[p] - 1)
                if (row["solid"] or row["hollow"]) and row["depth"] > -RETEST_DD_LIMIT:
                    row["entry"], row["high"], row["high_at"] = today, value, today
            if row["entry"] is None or row["end"] is not None:
                continue
            if value > row["high"]:
                row["high"], row["high_at"] = value, today
            # 已登记触发优先；未登记的轮次仍只取第一次低于均线。
            fire = (today == row["saved_trigger"] if row["saved_trigger"] is not None else value < ma[today])
            if row["trigger"] is None and fire:
                row["trigger"] = today
                triggered.iloc[today] = True
            if value > values[p] * (1 + RETEST_BREAKOUT):
                row["reason"] = "突破"
            elif value <= row["high"] * (1 - RETEST_DD):
                row["reason"] = "二次见顶确认"
            elif today >= p + RETEST_ENTRY_DAYS + RETEST_EXTRA_DAYS:
                row["reason"] = "到期"
            if row["reason"]:
                row["end"] = today
        observing.iloc[today] = any(r["entry"] is not None and r["end"] is None for r in rows)
    # 已登记触发不因后续价格修订改变结束日而从图上消失；日期是不可改写的记录。
    for row in rows:
        if row["saved_trigger"] is not None:
            row["trigger"] = row["saved_trigger"]
            triggered.iloc[row["saved_trigger"]] = True
    day = lambda i: None if i is None else f"{cal[i]:%Y-%m-%d}"
    periods = []
    for row in rows:
        if row["entry"] is None:
            continue
        periods.append({"top": day(row["p"]), "confirm": day(row["q"]),
                        **{k: day(row[k]) for k in ("entry", "trigger", "end", "high_at")},
                        "solid": row["solid"], "hollow": row["hollow"], "depth": row["depth"],
                        "reason": row["reason"]})
    periods.sort(key=lambda r: (r["entry"], r["top"]))
    return {"periods": periods, "observing": observing, "trigger": triggered}


def retest_judge(firsts, close):
    """独立预登记：每轮首次触发后63日收益，≥5次后按固定随机对照法评判。

    池为RETEST_FROM（含）后收益已知的所有交易日，无放回抽同样个数，10000次。
    p=随机均值≤实际均值的比例，p<0.10通过。未满63日不评价，不挑敏感度参数。
    """
    c = close.dropna()
    fwd = c.shift(-RETEST_FWD) / c - 1
    pool = fwd.loc[RETEST_FROM:].dropna()
    got = [float(fwd.get(t)) for t in firsts if pd.notna(fwd.get(t, np.nan))]
    res = {"n": len(firsts), "n_known": len(got), "need": RETEST_MIN,
           "mean": float(np.mean(got)) if got else None, "base": float(pool.mean()) if len(pool) else None,
           "p": None, "verdict": "累积中"}
    if len(got) >= RETEST_MIN and len(pool) > len(got):
        rng = np.random.default_rng(RETEST_SEED)
        sims = np.array([rng.choice(pool.to_numpy(), len(got), replace=False).mean() for _ in range(RETEST_DRAWS)])
        p = float((sims <= np.mean(got)).mean())
        res.update(p=p, verdict="通过" if p < RETEST_P else "未通过")
    return res


def recall_judge(tops, flag, cal):
    """按漏报的预先登记标准评判一类红点。

    tops: 登记在案的顶；flag: 快照里这类红点的逐日 0/1；cal: 交易日历。
    平移的范围是快照覆盖的交易日，快照之前的日子按不亮计。返回抓到几个、平移后平均抓到几个、p 与结论。
    """
    res = {"n": len(tops), "need": RECALL_MIN, "caught": None, "sim_mean": None, "p": None, "verdict": "累积中"}
    f = pd.to_numeric(flag, errors="coerce").dropna()
    if not len(tops) or not len(f):
        return res
    span = cal[(cal >= f.index[0]) & (cal <= f.index[-1])]
    fv = f.reindex(span).fillna(0).astype(bool).values
    wins = []
    for t in tops:
        i = span.searchsorted(t)
        wins.append((max(0, i - RECALL_PRE), i + RECALL_POST + 1))
    caught = lambda x: sum(bool(x[a:b].any()) for a, b in wins)
    res["caught"] = caught(fv)
    if len(tops) >= RECALL_MIN and len(span) > 1:
        sims = np.array([caught(np.roll(fv, k)) for k in range(1, len(span))])
        p = float((sims >= res["caught"]).mean())
        res.update(sim_mean=float(sims.mean()), p=p, verdict="通过" if p < RECALL_P else "未通过")
    return res


def hot_end(temp, px):
    """热端表现，月末更新（当月按最新一日）。返回以月末日期为索引的 DataFrame：
    n（热端天数）、edge（热端之后 FWD 日均值减全部日子均值，pp；热端 < HOT_MIN 天时为 NaN）、
    hot_mean / hot_neg、all_mean / all_neg（% ）、end（样本止于哪天）。只用当时已有的数据。"""
    fwd = px.shift(-FWD) / px - 1
    ix = temp.index
    ends = ix.to_series().groupby([ix.year, ix.month]).max()
    rows = {}
    for t in ends:
        i = ix.get_loc(t) - FWD               # 窗口止于 t−FWD：那天之后的收益在 t 日刚好可知
        if i < HOT_WIN - 1:
            continue
        a, b = temp.iloc[i - HOT_WIN + 1: i + 1], fwd.iloc[i - HOT_WIN + 1: i + 1]
        m = a.notna() & b.notna()
        if m.sum() < HOT_WIN * 0.8:
            continue
        h = m & (a >= HOT_LVL)
        n = int(h.sum())
        rows[t] = {"n": n,
                   "edge": (b[h].mean() - b[m].mean()) * 100 if n >= HOT_MIN else np.nan,
                   "hot_mean": b[h].mean() * 100 if n else np.nan,
                   "hot_neg": (b[h] < 0).mean() * 100 if n else np.nan,
                   "all_mean": b[m].mean() * 100, "all_neg": (b[m] < 0).mean() * 100, "end": ix[i]}
    return pd.DataFrame.from_dict(rows, orient="index")
