# 怎么跑

`best-weights`、`strategy-`、`ccc-spread`、`GFSI`、`earnings-revision` 五个仓库放在同一个目录下。公用的库（`paths`、`core`、`ups_bw`、`vx`、`bw_build`）在 `strategy-/scripts/robustness-2026-12/`，这里不重复放。

```bash
pip install numpy pandas scipy numba matplotlib requests
```

先下载数据（约 200 MB，已有的跳过）。`fetch.py` 里的 `LAST` 要改成最新交易日，这次用的是 2026-12-24：

```bash
python3 ../../../../strategy-/scripts/robustness-2026-12/fetch.py
```

```bash
PYTHONPATH=../../../../strategy-/scripts/robustness-2026-12 python3 fetch_more.py
```

再从头跑一遍（4 核约 17 分钟），日志在 `$EXETER_ROB/work/logs`，表和图写回上一级目录：

```bash
python3 run_all.py
```

图要用中文字体 WenQuanYi Zen Hei，没有就改 `fig_scatter.py` 开头那一行。

这次用的版本：best-weights `de06b29`、strategy- `c2f5c1d`、ccc-spread `fbe776f`、GFSI `c7b7ed7`、earnings-revision `5d7ff79`，行情到 2026-12-24。Yahoo 会改最近几天的复权价，重新下载会有极小的差别。

目录可以用环境变量改：`EXETER_REPO`（strategy-）、`EXETER_UP`（其余仓库所在的目录）、`EXETER_ROB`（下载的数据和中间结果，默认在上一级的 `exeter-rob`）、`BETTER_OUT`（表和图写到哪里）。只读仓库，不改模型、面板和登记的策略。

## 各脚本

| 文件 | 内容 |
|---|---|
| `lab.py` | 分项 → 温度 → 红点 → 两套策略，分前段和训练窗算成绩；第一关 |
| `core2.py` | 2026-12-25 登记版的引擎（Exeter 加 GFSI 顶、River 的 16 套平均） |
| `legs.py`、`fetch_more.py` | 13 个新因子的原始读数；额外下载的数据 |
| `sig.py` | 只当预警看：抓顶、误报、亮灯后 30 日 |
| `dump_now.mjs`、`fill_erp.py`、`r2_fix41.py`、`r3_export.py`、`r3_site.mjs` | 核对：信号和面板逐日比，成绩和网站引擎比，VIX 期限结构补全 |
| `a_red.py`、`b_mech.py`、`b11_subsets.py`、`b11_read.py`、`c_right.py` | 第一轮 31 个 |
| `r2_members.py`、`r2_read.py`、`r2_tri_nl.py` | 第二轮 5 个 |
| `r3_table.py`、`r5_export.py`、`fig_scatter.py` | 汇总成表和图 |
| `r5_ladder.py` | 第一节的表：红点的价值分几层 |
| `r5_era.py` | 红点日期只在平静日子里错开 600 种，分前段和训练窗；只看指数的同一检验；每段的好处靠哪几次 |
| `r2_shift.py`、`r3_local.py` | 方案原来的错开检验（在全部日子里挪）。它偏向真实日期，以 `r5_era.py` 为准 |
| `r2_ceiling.py`、`r2_ceiling2.py`、`r3_ceiling3.py`、`r3_cover.py`、`r3_base.py` | 事后知道每个顶、每个底能好多少；两个顶部信号盖住了哪些顶 |
| `r3_five.py`、`r3_g2.py`、`r5_days.py` | 原五项各自的分量；随机权重取平均和现行的比较；换空仓天数 |
| `r3_signal.py`、`r3_pr.py`、`r3_vote.py`、`r3_vote2.py` | 只当预警看，配方之间能不能分出好坏；随机权重投票 |
| `r3_search.py` | 撒网 8,000 个配方 |
| `r4_region.py`、`r4_read.py`、`r4_rep.py`、`r4_rep2.py`、`r4_spa.py`、`r4_spa2.py` | 1,074 组整数权重，和 1/4/3/3/0 的逐项检查 |
| `r2_old.py`、`x2_slow.py` | 1998–2006 年的替身；温度和次日收益的关系 |
