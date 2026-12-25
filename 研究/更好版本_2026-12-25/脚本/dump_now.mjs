// 导出当前登记版（Exeter、River）在网站引擎上的输入与逐日目标，供 Python 端对数。
import {mkdir, writeFile} from 'node:fs/promises';
import {readFileSync} from 'node:fs';
const REPO = process.env.EXETER_REPO;
const {run, frozenInputs, loadEngine} = await import(REPO + '/scripts/robustness/lib.mjs');
const WORK = process.env.EXETER_ROB + '/work';
const conf = JSON.parse(readFileSync(REPO + '/tracking/config.json', 'utf8'));
const cfgE = conf.custom, cfgR = conf.parallel[0].custom;
const C = loadEngine();
const I = frozenInputs();
const out = {};
for (const [name, cfg] of [['exeter', cfgE], ['river', cfgR]]) {
  const t0 = Date.now();
  const r = run(C, cfg);
  console.log(name, r.range, r.metrics.cagr, r.metrics.mdd, r.metrics.sharpe, r.metrics.vol, 'ms', Date.now() - t0);
  out[name] = {metrics: r.metrics, history: r.history, bench: r.benchmark,
    tex: r.history.map(p => r.details.points[p.date].targetExposure),
    win: r.history.map(p => r.details.points[p.date].winningRule),
    sel: r.history.map(p => r.details.points[p.date].selection),
    gate: r.history.map(p => r.details.points[p.date].bearGate?.multiplier ?? null),
    nreb: r.audit?.rebalanceDays};
}
const data = C.extendInputs(I.panel, null, I.rates, I.vix, cfgE, I.gfsi, I.bb, I.rz, I.breadth, I.river);
await writeFile(`${WORK}/src.json`, JSON.stringify({
  symbols: data.symbols, dates: data.dates, returns: data.returns, costs: data.costs, tradable: data.tradable,
  signals: data.signals, readings: data.readings, tdc: data.yellowContext.tdc, dd52: data.yellowContext.qqqDrawdown52,
  dgs30: data.dgs30, vix: data.vixTermRelease, gfsi: data.gfsiSignals, signalThrough: data.signalThrough, meta: data.meta,
  bb: I.bb.observations, rzWeekly: I.rz.weekly, rzEvents: I.rz.events, baseEnd: I.panel.meta.end,
  breadth: data.breadthSignals, river: I.river,
}));
await writeFile(`${WORK}/now_out.json`, JSON.stringify(out));
console.log('panel', data.dates[0], data.dates.at(-1), data.dates.length, 'signalThrough', data.signalThrough);
