"""把挑选算进去：网格 1,074 组权重的日收益 → Reality Check；十块对半；逐年向前挑。"""
import itertools
from multiprocessing import Pool
from lab import *
_L = None
def init():
    global _L; _L = Lab()
def job(ws):
    o = np.empty((len(ws), 2, _L.b - _L.a + 1), np.float32)
    for i, w in enumerate(ws):
        r = _L.run(*_L.reds(_L.temp(dict(zip(OLD, w)))), full=True)
        o[i, 0] = np.r_[0, np.expm1(np.diff(np.log(r['x']['nav'])))]; o[i, 1] = np.r_[0, np.expm1(np.diff(np.log(r['y']['nav'])))]
    return o
if __name__ == '__main__':
    W = np.load(ROB + '/work/r4_grid.npz')['W'].astype(float); blk = [W[i:i+12] for i in range(0, len(W), 12)]
    with Pool(4, init) as p: R = np.concatenate(list(p.imap(job, blk)))
    np.save(ROB + '/work/r4_ret.npy', R); print(R.shape)
