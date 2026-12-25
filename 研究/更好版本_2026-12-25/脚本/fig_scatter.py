"""报告用图：36 个改法在两段的夏普变化，和「事后知道每个顶」、事后挑的权重的位置。输出 SVG（字已转成轮廓）和 2 倍 PNG。"""
import json, pickle, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from paths import ROB
fm.fontManager.addfont('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'); plt.rcParams.update({'font.family': 'WenQuanYi Zen Hei', 'svg.fonttype': 'path', 'axes.unicode_minus': False, 'svg.hashsalt': 'x'})
P = pickle.load(open(ROB + '/work/table.pkl', 'rb')); T, b = P['T'], P['base']
ink, sub, grid = '#191919', '#666666', '#e6e6e6'
S = {'红点 28 个': ('#257de0', lambda k: k[0] in 'AB' or k[:2] in ('G1', 'G2', 'G3', 'G5')), 'vix反转 5 个': ('#f47230', lambda k: k[0] == 'C' or k[:2] == 'G4'), '蓝点 3 个': ('#00b894', lambda k: k[0] == 'D')}
xy = {k: tuple(np.mean([r[s][e][2] - b[s][e][2] for s in 'ER']) for e in 'AB') for k, r in T.items()}
# 事后挑的权重 1/4/3/3/0（r4_rep.py），成绩取自权重网格；网格列：两套 × 五段 × 三个量，夏普在第 3 个
g = np.load(ROB + '/work/r4_grid.npz'); i = int(np.flatnonzero((g['W'] == json.load(open(ROB + '/work/rep.json'))).all(1))[0]); pk = [np.mean([g['G'][i, a * 15 + k * 3 + 2] - b[s][e][2] for a, s in enumerate('ER')]) for k, e in ((1, 'A'), (2, 'B'))]
fig, ax = plt.subplots(figsize=(9.6, 6.2), dpi=200); fig.patch.set_facecolor('#ffffff')
ax.add_patch(plt.Rectangle((0, 0), .50, .20, color='#f3f5f8', zorder=0, lw=0)); ax.axhline(0, color='#9c9c9c', lw=1, zorder=1); ax.axvline(0, color='#9c9c9c', lw=1, zorder=1)
for nm, (c, f) in S.items():
    ks = [k for k in xy if f(k)]; ax.scatter(*zip(*[xy[k] for k in ks]), s=62, color=c, edgecolor='#ffffff', linewidth=1.6, label=nm, zorder=3)
    print(nm, len(ks))
for (x, y), t, off, ha in [((.230, -.011), '事后知道每个顶\n当天亮灯、空仓 30 天', (0, -15), 'center'), ((.403, .022), '从最高点空到最低点\n（做不到，只作上限）', (0, 13), 'center')]:
    ax.scatter([x], [y], s=74, facecolor='#ffffff', edgecolor=ink, linewidth=1.8, zorder=4); ax.annotate(t, (x, y), xytext=off, textcoords='offset points', ha=ha, va='top' if off[1] < 0 else 'bottom', fontsize=10, color=ink, linespacing=1.35)
ax.scatter(*[[v] for v in pk], s=74, facecolor='#ffffff', edgecolor='#257de0', linewidth=1.8, zorder=4); ax.annotate('事后从 1,074 组权重里挑的', pk, xytext=(10, -3.5), textcoords='offset points', fontsize=10, color=ink); print('事后挑的权重', np.round(pk, 3))
lab = {'B6 三柱新·最小': ('三柱补新因子、取最小', (-9, 6), 'right'), 'G2 原五项委员会': ('权重或门槛不挑、取平均', (9, -4), 'left'), 'B10 逐年重训': ('逐年重训权重', (9, -4), 'left'),
       'C2 VIX到过30': ('反转不要蓝点前提', (-9, -4), 'right'), 'A 信用利差': ('加信用利差', (0, 9), 'center'), 'C1 蓝点或GFSI底': ('反转也认 GFSI 底', (9, 8), 'left')}
for k, (t, o, ha) in lab.items(): ax.annotate(t, xy[k], xytext=o, textcoords='offset points', ha=ha, fontsize=9.5, color=sub)
ax.text(.462, .150, '两段都胜过现行', ha='right', fontsize=10, color=sub)
ax.scatter([0], [0], s=46, color=ink, edgecolor='#ffffff', linewidth=1.4, zorder=5, label='现行（原点）')
ax.set_xlim(-.26, .47); ax.set_ylim(-.45, .17); tk = lambda v: [f'{x:+.1f}' if abs(x) > 1e-9 else '0' for x in v]
xt, yt = np.arange(-.2, .41, .1), np.arange(-.4, .11, .1); ax.set_xticks(xt, tk(xt)); ax.set_yticks(yt, tk(yt)); ax.tick_params(length=0, labelsize=10, colors=sub); ax.grid(color=grid, lw=.8, zorder=0); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xlabel('2017-10-18 以前的夏普变化（定权重时没用过这一段）', fontsize=10.5, color=sub, labelpad=8); ax.set_ylabel('2017-10-18 以后的夏普变化（现行权重的训练窗）', fontsize=10.5, color=sub, labelpad=8)
fig.text(.065, .955, '36 个改法，没有一个在前后两段都明显胜过现行', fontsize=15, color=ink, ha='left'); fig.text(.065, .915, '每点一个改法，相对现行的夏普变化，Exeter 和 Exeter-River 平均。2017-10-18 以后，连「事后知道每个顶」也不比现行好。', fontsize=10.5, color=sub, ha='left')
lg = ax.legend(loc='lower right', frameon=False, fontsize=10, handletextpad=.3, labelcolor=ink); fig.subplots_adjust(left=.095, right=.975, top=.885, bottom=.105)
out = sys.argv[1]; fig.savefig(out + '.svg', metadata={'Date': None}); fig.savefig(out + '.png')
