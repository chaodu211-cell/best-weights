"""B11：18 个分项的随机子集等权 → 两套策略；每个分项「放进去比不放进去」的平均夏普差，分前后两段。"""
import sys, pickle
from multiprocessing import Pool
from lab import *
KEYS = OLD + NEW
_L = None
def init():
    global _L
    _L = Lab()
def job(seed_n):
    seed, n = seed_n
    rng = np.random.default_rng([20261225, 11, seed])
    out = []
    for _ in range(n):
        k = rng.integers(3, 16)                       # 子集大小 3–15，均匀
        ks = rng.choice(len(KEYS), k, replace=False)
        T = _L.temp({KEYS[i]: 1.0 for i in ks})
        r = _L.evaluate(T)
        m = np.zeros(len(KEYS), bool); m[ks] = True
        out.append((m, [r[s][e][i] for s in 'ER' for e in ('all', 'A', 'B') for i in (0, 1, 2)]))
    return out
if __name__ == '__main__':
    N, blk = int(sys.argv[1]), 25
    with Pool(4, init) as p:
        res = [x for z in p.imap_unordered(job, [(i, blk) for i in range(N // blk)]) for x in z]
    M = np.array([x[0] for x in res]); Y = np.array([x[1] for x in res])
    np.savez(ROB + '/work/b11.npz', M=M, Y=Y)
    print('子集数', len(M))
