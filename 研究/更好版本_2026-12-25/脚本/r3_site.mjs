// 用网站自己的引擎重跑几个候选，和 Python 端对数。
import {readFileSync} from 'node:fs';
const REPO = process.env.EXETER_REPO, {run, loadEngine} = await import(REPO + '/scripts/robustness/lib.mjs');
const X = JSON.parse(readFileSync(process.env.EXETER_ROB + '/work/r3_export.json', 'utf8'));
const conf = JSON.parse(readFileSync(REPO + '/tracking/config.json', 'utf8')); const C = loadEngine();
const src = readFileSync(REPO + '/scripts/robustness/lib.mjs', 'utf8'); const MASK = eval(src.match(/const MASK\s*=\s*(\[[^\]]*\])/)[1]);
const iR = MASK.indexOf('red'), iA = MASK.indexOf('red_adaptive') >= 0 ? MASK.indexOf('red_adaptive') : MASK.indexOf('red_ad'), bR = 1 << iR, bA = 1 << iA;
console.log('MASK', MASK.join(','), iR, iA);
const setRed = (sig, dates, [s, h]) => { const S = new Set(s), H = new Set(h); return sig.map((v, t) => (v ?? 0) & ~(bR | bA) | (S.has(dates[t]) ? bR : 0) | (H.has(dates[t]) ? bA : 0)); };
const setTri = (x, ds) => ({...x, vixTermRelease: {...x.vixTermRelease, events: Object.fromEntries(ds.map(d => [d, Object.values(x.vixTermRelease?.events ?? {})[0] ?? 1]))}});
for (const [k, v] of Object.entries(X)) for (const [i, cfg] of [[0, conf.custom], [1, conf.parallel[0].custom]]) {
  const red = v.kind === 'red' ? v : v.red;
  const r = run(C, cfg, {}, undefined, data => { let y = {...data};
    if (i === 0) { y.signals = setRed(y.signals, y.dates, red.E); if (v.kind === 'tri') y = setTri(y, v.E); }
    else y.ensembleMembers = data.ensembleMembers.map((m, j) => { let z = {...m, signals: setRed(m.signals, data.dates, red.R[j])}; if (v.kind === 'tri') z = setTri(z, v.R[j]); return z; });
    return y; });
  const m = r.metrics, w = v.want[i]; console.log(k, i ? 'River ' : 'Exeter', '网站', m.cagr.toFixed(5), m.mdd.toFixed(5), m.sharpe.toFixed(4), '| 我的', w[0].toFixed(5), w[1].toFixed(5), w[2].toFixed(4));
}
