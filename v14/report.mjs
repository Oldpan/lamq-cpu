// Recompute the comparison from paired JSONL, without a model or npm packages.
// Fails closed on missing peers, duplicate runs and any unmatched output.
import fs from 'node:fs';
import assert from 'node:assert/strict';

const records = fs.readFileSync(process.argv[2] || 0, 'utf8').trim()
  .split(/\r?\n/).filter(Boolean).map(s => JSON.parse(s)).filter(x => x.round > 0);
assert(records.length, 'no measurements');
const labels = (process.env.COMPARE || 'v13,v14').split(',');
assert(labels.length===2 && new Set(labels).size===2 && labels.every(s => /^[a-z][a-z0-9]*$/.test(s)));
const [reference, candidate] = labels;
const pairs = new Map();
const tasks = new Set();
const tracing = records[0].logits_sha256 != null;
const signatures = new Map();
for (const x of records) {
  assert(labels.includes(x.name));
  assert(x.match && x.limit === records[0].limit && x.n > 0 && x.out > 1 && x.out <= x.limit);
  assert(x.ttft > 0 && x.decode_s > 0 && x.peak_GiB > 0);
  assert(Math.abs(x.pp * x.ttft - x.n) < 1e-6);
  assert(Math.abs(x.tg * x.decode_s - (x.out - 1)) < 1e-6);
  assert.equal(x.logits_sha256 != null, tracing, 'cannot mix traces and timing');
  if (tracing) assert.match(x.logits_sha256, /^[0-9a-f]{64}$/);
  for (const hash of [x.prompt_sha256, x.text_sha256, x.signature])
    assert.match(hash, /^[0-9a-f]{64}$/);
  const signature = [x.n, x.out, x.ended, x.prompt_sha256, x.text_sha256, x.signature, x.logits_sha256];
  if (signatures.has(x.task)) assert.deepEqual(signatures.get(x.task), signature);
  signatures.set(x.task, signature);
  tasks.add(x.task);
  const id = x.task + '/' + x.round;
  if (!pairs.has(id)) pairs.set(id, Object.create(null));
  const pair = pairs.get(id);
  assert(!pair[x.name], 'duplicate ' + id);
  pair[x.name] = x;
}
for (const [id, pair] of pairs) assert(pair[reference] && pair[candidate], 'missing peer ' + id);
if (process.env.EXPECTED_PAIRS) assert.equal(pairs.size, +process.env.EXPECTED_PAIRS);
const sum = (rows, k) => rows.reduce((n, r) => n + r[k], 0);
const median = values => {
  const a = [...values].sort((u, v) => u - v);
  return (a[(a.length - 1) >> 1] + a[a.length >> 1]) / 2;
};
function stats(rows) {
  const values = k => rows.map(x => x[k]);
  const count = rows.length;
  const inTokens = sum(rows, 'n'), decodeTokens = sum(rows, 'out') - count;
  return {
    count, inTokens, decodeTokens,
    prefill: inTokens / sum(rows, 'ttft'), decode: decodeTokens / sum(rows, 'decode_s'),
    medianPP: median(values('pp')), medianTG: median(values('tg')),
    minTG: Math.min(...values('tg')), maxTG: Math.max(...values('tg')),
    over8: rows.filter(x => x.tg > 8).length,
    medianGiB: median(values('peak_GiB')), peakGiB: Math.max(...values('peak_GiB')),
    accepted: sum(rows, 'accepted'), offered: sum(rows, 'offered'),
    medianStealPct: rows.every(x => Number.isFinite(x.vm_steal_pct)) ? median(values('vm_steal_pct')) : null
  };
}
if (tracing) {
  const positions = records.filter(x => x.name === reference).reduce((n, x) => n + x.out, 0);
  console.log(JSON.stringify({pairs: pairs.size, positions, fp32Values: positions * 248320, identical: true}));
} else {
  for (const task of [...tasks, 'all']) {
    const rows = records.filter(x => task === 'all' || task === x.task);
    const a = stats(rows.filter(x => x.name === reference));
    const b = stats(rows.filter(x => x.name === candidate));
    const matches = [...pairs.values()].filter(p => task === 'all' || p[reference].task === task);
    const ppWins = matches.filter(p => p[candidate].pp > p[reference].pp).length;
    const tgWins = matches.filter(p => p[candidate].tg > p[reference].tg).length;
    console.log(JSON.stringify({task, [reference]:a, [candidate]:b, ppWins, tgWins,
      prefillGainPct: 100 * (b.prefill / a.prefill - 1),
      decodeGainPct: 100 * (b.decode / a.decode - 1)}));
  }
}
