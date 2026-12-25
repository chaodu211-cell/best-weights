"""把候选明细和权重网格导出成 CSV，并印出报告用的 markdown 表。参数：输出目录。"""
import csv, sys
from lab import *
out = sys.argv[1]; P = pickle.load(open(ROB + '/work/table.pkl', 'rb')); T, S, b = P['T'], P['S'], P['base']; L = Lab(); G = np.load(ROB + '/work/r4_grid.npz')
HOW = {'A': '现行五项之外再加这一项，权重 2', 'B1': '拥挤、杠杆、麻木各占 1/3，原五项，取平均', 'B2': '同上，取几何平均', 'B3': '同上，取最小（三样都高才算高）', 'B4': '三根柱子各补进新因子，取平均', 'B5': '同上，取几何平均', 'B6': '同上，取最小',
       'B7': '27 组门槛各跑一份，仓位取平均', 'B8': '空仓到温度回落才回来，10–63 天', 'B9': '红点当天宽度背离分也要 ≥ 50', 'B10': '18 个因子每年初重训一次权重', 'B11': '4,000 个随机组合里筛出 10 个因子等权',
       'C1': '倒挂里有蓝点或 GFSI 底都算', 'C2': '倒挂里 VIX 到过 30 就算，不要蓝点', 'C3': '持有期内再倒挂，当天收掉 4 倍', 'C4': '解除那天还要站上 10 日线，最多等 10 天', 'D1': '蓝点温度加认沽认购比', 'D2': '蓝点温度加 VIX 期货升水', 'D3': '蓝点温度加隐含相关',
       'G1': '每根柱子各挑一项，72 种各跑一份取平均', 'G2': '原五项 200 组随机权重各跑一份取平均', 'G3': '18 个因子 200 个随机子集各跑一份取平均', 'G4': '期货月份和天数 9 种各跑一份取平均', 'G5': '现行五项之外加净流动性，权重 2'}
NAME = {'B1': '三柱取平均', 'B2': '三柱取几何平均', 'B3': '三柱取最小', 'B4': '三柱补新因子、取平均', 'B5': '三柱补新因子、取几何平均', 'B6': '三柱补新因子、取最小', 'B7': '门槛不押一组，27 组取平均', 'B8': '冷下来才回来', 'B9': '又热又掉队',
        'B10': '逐年重训权重', 'B11': '全组合筛因子', 'C1': '反转也认 GFSI 底', 'C2': '反转只要 VIX 到过 30', 'C3': '反转后再倒挂就收', 'C4': '反转要站上 10 日线', 'D1': '蓝点加认沽认购比', 'D2': '蓝点加 VIX 期货升水', 'D3': '蓝点加隐含相关',
        'G1': '三柱各挑一项，72 种取平均', 'G2': '原五项 200 组随机权重取平均', 'G3': '18 个因子 200 个组合取平均', 'G4': '反转的月份和天数，9 种取平均', 'G5': '加净流动性'}
name = lambda k: (lambda c: f'{c} {NAME[c]}' if c in NAME else 'A 加' + k[2:].replace('VIX期货', ' VIX 期货') if c == 'A' else k)(k.split()[0])
d = lambda r, s, e: r[s][e][2] - b[s][e][2]; avg = lambda r: np.mean([d(r, s, 'all') for s in 'ER']); fail = lambda r: ''.join('123'[i] for i, x in enumerate(stage1(r, b)) if not x)
rep = L.evaluate(L.temp(dict(zip(OLD, map(float, json.load(open(ROB + '/work/rep.json')))))))
with open(out + '/候选成绩.csv', 'w', newline='', encoding='utf-8-sig') as h:
    w = csv.writer(h); w.writerow(['候选', '做法', *[f'{n}_{x}' for n in ('Exeter', 'River') for x in ('年化%', '最大回撤%', '夏普', '夏普差', '夏普差_前段', '夏普差_训练窗')], '两套平均夏普差', '没过的条款', '红点段数', '红点天数', '抓到的顶（共14）', '误报段数', '段首后30日QQQ%'])
    def line(k, how, r):
        s = S.get(k); v = [round(x, 3) for a in 'ER' for x in (r[a]['all'][0] * 100, r[a]['all'][1] * 100, r[a]['all'][2], d(r, a, 'all'), d(r, a, 'A'), d(r, a, 'B'))]
        for i in (0, 1, 6, 7): v[i] = round(v[i], 1)
        w.writerow([name(k), how, *v, round(avg(r), 3), '' if k[0] in '现（' else fail(r), *([s['段'], s['天'], s['抓到'], s['误报'], round(s['f30'], 1)] if s else [''] * 5)])
    line('现行', '1/2/3/2/1', b)
    for k, r in T.items(): line(k, HOW.get(k.split()[0], HOW['A']), r)
    line('（事后）权重 1/4/3/3/0', 'TOP2 行业 2→4，VIX 2→3，前 10% 个股占比 1→0', rep)
with open(out + '/权重网格.csv', 'w', newline='', encoding='utf-8-sig') as h:
    w = csv.writer(h); w.writerow(['市值跑赢等权', 'TOP2行业', '杠杆ETF', 'VIX', '前10%个股', *[f'{n}_{x}' for n in ('Exeter', 'River') for x in ('夏普', '夏普_前段', '夏普_训练窗', '最大回撤%')]])
    for ww, g in zip(G['W'], G['G']): w.writerow([*ww, *[round(g[i], 3) for i in (2, 5, 8)], round(g[1] * 100, 1), *[round(g[15 + i], 3) for i in (2, 5, 8)], round(g[16] * 100, 1)])
m = lambda x: f'{x:+.3f}'.replace('-', '−'); c = lambda r, s: f"{r[s]['all'][0]*100:.1f}% / {r[s]['all'][1]*100:.1f}% / {r[s]['all'][2]:.3f}".replace('-', '−')
print('| 改法 | Exeter 年化 / 回撤 / 夏普 | River 年化 / 回撤 / 夏普 | 夏普差 | 前段 | 训练窗 | 抓顶 / 误报 |\n|---|---|---|---:|---:|---:|---:|')
def md(k, r):
    s = S.get(k); e = lambda x: m(np.mean([d(r, a, x) for a in 'ER'])); z = ['', '', ''] if k == '现行' else [m(avg(r)), e('A'), e('B')]
    print('| ' + ' | '.join([f'**{k} 1/2/3/2/1**' if k == '现行' else name(k), c(r, 'E'), c(r, 'R'), *z, f"{s['抓到']} / {s['误报']}" if s else '']) + ' |')
md('现行', b)
for k in sorted(T, key=lambda k: -avg(T[k])): md(k, T[k])
