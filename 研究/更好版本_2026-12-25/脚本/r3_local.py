"""更严的对照：红点只挪 35–125 个交易日（同一段行情里），看准不准时差多少。"""
from multiprocessing import Pool
import r2_shift as S
from lab import *
if __name__ == '__main__':
    k = [0] + [s * x for x in range(35, 126, 15) for s in (1, -1)]
    with Pool(2, S.init) as p: res = dict(p.imap_unordered(S.job, k))
    for i, nm in enumerate(['G1 三柱', 'G2 原五项', 'G3 全体', '现行']):
        z = np.array([res[x][i] for x in k[1:]]); x0 = res[0][i]
        for j, s in ((0, 'Exeter'), (1, 'River')):
            print(f"{nm:8s} {s:7s} 实际 {x0[j]:.3f} | 往后挪 {np.mean([res[x][i][j] for x in k if x > 0]):.3f} 往前挪 {np.mean([res[x][i][j] for x in k if x < 0]):.3f} 14 种里最高 {z[:, j].max():.3f}，胜过 {(x0[j] > z[:, j]).sum()}/14")
