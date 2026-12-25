"""核对仓库 S41 是稀疏文件：全序列下 ▲、C1–C4 是否不变。"""
import vx
from lab import *
L = Lab(); M, n = L.M, L.n
c = vx.curve([str(d.date()) for d in L.idx], k=7); c.index = L.idx
f = lambda k: (c[k].fillna((c[k-1] + c[k+1]) / 2) - c[1])
full = pd.Series(f(4).values, L.idx); rep = pd.Series(M.s41, L.idx)
print('全序列缺', int(full['2006-11':].isna().sum()), '天（2013-03-20~05-17，一份合约文件缺）')
print('仓库文件行数', int(rep.notna().sum()), ' 全序列里 <0 的天数', int((full < 0).sum()), ' 其中仓库没存的', int(((full < 0) & rep.isna()).sum()))
full2 = full.fillna(rep)
bl = M.blue(U0)[0]
a, b = B.release(bl, rep.values, 3, 126), B.release(bl, full2.values, 3, 126)
print('▲ 稀疏/全序列', len(a), len(b), a == b)
gf = np.zeros(n, bool); pos = {str(d.date()): i for i, d in enumerate(L.idx)}
for k in list(L.D.raw['gfsi']['events']) + list(L.D.raw['gfsi'].get('restarts', {})):
    if k in pos: gf[pos[k]] = True
for nm, pre in [('C1', bl | gf), ('C2', M.vix >= 30)]:
    a, b = B.release(pre, rep.values, 3, 126), B.release(pre, full2.values, 3, 126)
    print(nm, len(a), len(b), a == b, [str(L.idx[i].date()) for i in sorted(set(a) ^ set(b))])
ev = B.release(bl, rep.values, 3, 126)
for i in ev:
    x = [k - i for k in range(i, min(i+34, n)) if rep.values[k] < 0]; y = [k - i for k in range(i, min(i+34, n)) if full2.values[k] < 0]
    if x != y: print('C3 不同', L.idx[i].date(), x, y)
pd.to_pickle(full2, ROB + '/work/s41_full.pkl')
