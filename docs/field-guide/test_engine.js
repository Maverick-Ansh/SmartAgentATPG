// Node checks for engine.js. Usage: node test_engine.js <iscas85 dir> <out json>
const fs = require('fs'), path = require('path');
const A = require('./engine.js');
const dir = process.argv[2], outJson = process.argv[3];
const circuits = ['c17', 'c432', 'c499', 'c880', 'c1355', 'c1908', 'c2670', 'c3540', 'c5315', 'c6288', 'c7552'];
const dump = {};
let bad = 0;

for (const name of circuits) {
  const c = A.parseBench(fs.readFileSync(path.join(dir, name + '.bench'), 'utf8'));
  const faults = A.faultList(c);

  // 1. good sim words for the python oracle
  const r = A.rng(7), piW = new Int32Array(c.piList.length), good = new Int32Array(c.n);
  for (let p = 0; p < piW.length; p++) piW[p] = r() | 0;
  A.goodSimWord(c, piW, good);
  dump[name] = {
    pi: Object.fromEntries([...c.piList].map((id, k) => [c.names[id], piW[k] >>> 0])),
    po: Object.fromEntries([...c.poList].map(id => [c.names[id], good[id] >>> 0])),
  };

  // 2. bit-parallel fault sim vs scalar three-valued eval, 300 sampled faults x 32 patterns
  const sim = A.makeFaultSim(c), rr = A.rng(11);
  let checked = 0, mism = 0;
  for (let s = 0; s < 300; s++) {
    const f = faults[rr() % faults.length];
    const d = sim(good, f);
    for (let b = 0; b < 32; b++) {
      const pv = Int8Array.from(piW, w => (w >>> b) & 1);
      const e = A.evalWithFault(c, pv, f);
      let det = 0;
      for (const p of c.poList) if (e.gv[p] !== e.fv[p]) det = 1;
      if (det !== ((d >>> b) & 1)) mism++;
      checked++;
    }
  }

  // 3. random phase then PODEM
  const t0 = Date.now();
  const run = A.randomRun(c, faults, 1, 32768);
  run.step(1e9);
  const t1 = Date.now();
  const at = A.atpgRun(c, faults, run.detAt, 1, 100);
  at.step(1e9);
  const t2 = Date.now();

  // 4. faults PODEM called untestable must survive 65,536 more random patterns
  const unt = []; for (let i = 0; i < faults.length; i++) if (at.status[i] === 3) unt.push(faults[i]);
  const chk = A.randomRun(c, unt, 99, 65536); chk.step(1e9);

  const pct = x => (100 * x / faults.length).toFixed(2);
  const res = {
    gates: c.gateCount, pi: c.piList.length, po: c.poList.length, depth: c.depth, faults: faults.length,
    randomDet: run.detected, atpgDet: at.byAtpg, untestable: at.untestable, aborted: at.aborted,
    patternsAtpg: at.patterns, avgCare: at.patterns ? +(at.careBits / at.patterns).toFixed(1) : 0,
    fc: pct(run.detected + at.byAtpg), tc: (100 * (run.detected + at.byAtpg) / (faults.length - at.untestable)).toFixed(2),
    msRandom: t1 - t0, msAtpg: t2 - t1, simMismatch: mism + '/' + checked, podemMismatch: at.mismatch || 0,
    untestableHitByRandom: chk.detected,
  };
  if (mism || at.mismatch || chk.detected) bad++;
  console.log(name, JSON.stringify(res));
}
fs.writeFileSync(outJson, JSON.stringify(dump));
console.log(bad ? 'FAILURES: ' + bad : 'all engine checks passed');
