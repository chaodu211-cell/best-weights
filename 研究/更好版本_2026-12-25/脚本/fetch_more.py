"""strategy-/scripts/robustness-2026-12/fetch.py 没有下载、这里要用的几样公开数据。已有的文件跳过。"""
import os
import requests
from paths import ROB

UA = {'User-Agent': 'Mozilla/5.0'}
JOBS = [(f'https://cdn-api.cboe.com/api/global/us_indices/daily_prices/{s}_History.csv', f'cboeidx/{s}.csv', UA) for s in ('VIX', 'SKEW', 'COR1M', 'COR3M')]
JOBS += [(f'https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/{f}.csv', f'cboe/a_{f}.csv', UA)
         for f in ('equitypcarchive', 'equitypc', 'totalpcarchive', 'totalpc', 'pcratioarchive')]
JOBS += [(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}', f'fred/{s}.csv', None) for s in ('WALCL', 'WTREGEN', 'RRPONTSYD')]   # FRED 不收浏览器请求头
for url, name, head in JOBS:
    path = f'{ROB}/dl/{name}'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        continue
    r = requests.get(url, headers=head, timeout=60)
    if r.status_code != 200:
        print('缺', url, r.status_code)
        continue
    open(path, 'wb').write(r.content)
    print('下载', name, len(r.content))
