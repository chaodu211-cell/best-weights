"""按依赖把这次研究从头跑一遍。日志在 $EXETER_ROB/work/logs，表和图写回上一级目录（或 $BETTER_OUT）。

python3 run_all.py              全部
python3 run_all.py r4 r5        只跑名字以这些开头的（不补跑依赖）
"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
UP = Path(os.environ.get('EXETER_UP', HERE.parents[3]))
REPO = Path(os.environ.get('EXETER_REPO', UP / 'strategy-'))
ROB = os.environ.get('EXETER_ROB', str(UP / 'exeter-rob'))
OUT = os.environ.get('BETTER_OUT', str(HERE.parent))
LIB = REPO / 'scripts' / 'robustness-2026-12'          # paths、core、ups_bw、vx、bw_build 在这里
SLOTS = os.cpu_count() or 4

BASE = ['fill_erp', 'legs']
# 名字: (依赖, 占几个核, 参数)
JOBS = {
    # 数据
    'bw_build': ([], 1, []),
    'dump_now.mjs': ([], 1, []),
    'fill_erp': (['bw_build', 'dump_now.mjs'], 1, []),
    'legs': (['fill_erp'], 1, []),
    'lab': (BASE, 1, []),
    'r2_fix41': (BASE, 1, []),
    # 第一轮
    'b11_subsets': (BASE, 4, ['4000']),
    'a_red': (BASE, 1, []),
    'b_mech': (BASE, 1, []),
    'c_right': (BASE, 1, []),
    'b11_read': (['b11_subsets'], 1, []),
    # 第二轮
    'r2_members': (BASE, 4, []),
    'r2_read': (['r2_members'], 1, []),
    'r2_tri_nl': (['r2_fix41'], 1, []),
    'r2_shift': (BASE, 3, ['600']),
    'r2_ceiling': (BASE, 1, []),
    'r2_ceiling2': (BASE, 1, []),
    'r2_old': (BASE, 1, []),
    'x2_slow': (BASE, 1, []),
    # 追查
    'r3_table': (['a_red', 'b_mech', 'c_right', 'r2_read', 'r2_tri_nl'], 1, []),
    'r3_export': (BASE, 1, []),
    'r3_site.mjs': (['r3_export'], 1, []),
    'r3_base': (BASE, 1, []),
    'r3_cover': (BASE, 1, []),
    'r3_ceiling3': (BASE, 1, []),
    'r3_five': (['r2_members'], 1, []),
    'r3_pr': (['r2_members'], 1, []),
    'r3_signal': (['r2_members'], 1, []),
    'r3_vote': (['r2_members'], 1, []),
    'r3_vote2': (['r2_members'], 1, []),
    'r3_g2': (BASE, 1, []),
    'r3_local': (BASE, 2, []),
    'r3_search': (['b11_subsets'], 4, ['4000', '4']),
    # 权重网格
    'r4_region': (['r3_search'], 4, []),
    'r4_read': (['r4_region'], 1, []),
    'r4_rep': (['r4_region'], 1, []),
    'r4_rep2': (['r4_rep'], 1, []),
    'r4_spa': (['r4_region'], 4, []),
    'r4_spa2': (['r4_spa', 'r4_rep'], 1, []),
    # 表和图
    'r5_ladder': (['r4_rep'], 1, []),
    'r5_days': (['r4_rep'], 1, []),
    'r5_era': (BASE, 4, ['600', '4']),
    'r5_export': (['r3_table', 'r4_rep'], 1, [OUT]),
    'fig_scatter': (['r3_table', 'r4_rep'], 1, [OUT + '/两段对比']),
}


def main():
    logs = ROB + '/work/logs'
    os.makedirs(logs, exist_ok=True)
    picked = [n for n in JOBS if not sys.argv[1:] or any(n.startswith(a) for a in sys.argv[1:])]
    env = dict(os.environ, EXETER_UP=str(UP), EXETER_REPO=str(REPO), EXETER_ROB=ROB, PYTHONPATH=f'{HERE}:{LIB}',
               NUMBA_NUM_THREADS='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    lock = threading.Condition()
    waiting, done, failed, free, t0 = list(picked), set(), [], SLOTS, time.time()

    def run(name, slots):
        nonlocal free
        script = HERE / (name if name.endswith('.mjs') else name + '.py')
        if not script.exists():
            script = LIB / script.name
        cmd = ['node' if name.endswith('.mjs') else sys.executable, str(script)] + JOBS[name][2]
        start = time.time()
        with open(f'{logs}/{name}.log', 'w') as log:
            code = subprocess.run(cmd, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        with lock:
            print(f"{'完成' if code == 0 else '失败'} {name:14s} {time.time() - start:5.0f} 秒", flush=True)
            (failed.append(name) if code else done.add(name))
            free += slots
            lock.notify_all()

    threads = []
    with lock:
        while waiting:
            for n in [n for n in waiting if any(d in failed for d in JOBS[n][0])]:
                print('跳过', n, '（依赖失败）', flush=True)
                waiting.remove(n)
                failed.append(n)
            ready = [n for n in waiting if all(d in done or d not in picked for d in JOBS[n][0])]
            job = next((n for n in ready if min(JOBS[n][1], SLOTS) <= free), None)
            if job:
                waiting.remove(job)
                slots = min(JOBS[job][1], SLOTS)
                free -= slots
                threads.append(threading.Thread(target=run, args=(job, slots)))
                threads[-1].start()
            elif waiting and len(done) + len(failed) < len(picked) - len(waiting):
                lock.wait()
    for t in threads:
        t.join()
    print(('全部完成' if not failed else '失败：' + '、'.join(failed)) + f'，{time.time() - t0:.0f} 秒')
    sys.exit(bool(failed))


if __name__ == '__main__':
    main()
