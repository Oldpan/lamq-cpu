# v14 · Qwen4-35B-A3B Stock on Intel Xeon

[简体中文](README.zh-CN.md) · [Experiment code](bench.mjs) · [Raw measurements](results/) · [v13 replay](../README.md)

On 2026-12-21 we rebuilt [v13](https://github.com/Oldpan/lamq-cpu/tree/c7273a586b54be00c6828fbf60de235655646563) and v14 on the same Intel VM. **v14 decoded at 2.97 tok/s overall (-0.7% vs v13). None of its 12 short runs reached 8 tok/s.** Combined prefill was 10.38 tok/s (+5.0%). Peak native RSS across the short runs was 3.121 GiB.

## Same-host results

| Task | Prompt tokens | v13 prefill | v14 prefill | v13 decode | v14 decode | v13 peak GiB | v14 peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Code | 40 | 6.59 | 6.81 | 3.46 | 3.73 | 3.022 | 3.091 |
| Chinese explanation | 71 | 6.51 | 7.59 | 2.54 | 2.94 | 3.053 | 3.121 |
| SVG | 33 | 5.04 | 7.06 | 3.62 | 4.07 | 2.998 | 3.072 |
| Table analysis | 249 | 15.35 | 13.86 | 2.66 | 2.04 | 3.076 | 3.068 |
| Combined | 1,179 | 9.89 | 10.38 | 3.00 | 2.97 | 3.076 | 3.121 |

All rates are in tok/s. Each version processed 1,179 input tokens and 384 timed decode tokens. v14 won 9/12 decode pairs, ranging from 1.58 to 4.73 with median 3.50. v13 ranged from 2.21 to 3.82 with median 3.25. Accepted/offered MTP counts were 222/312 for v13 and 222/327 for v14. Median VM steal was 17.2% and 15.7% respectively. Host scheduling and the shared file cache can affect individual pairs. [Short runs](results/paired.jsonl)

**Longer generation.** Both versions emitted 129 tokens for the pelican-on-a-bicycle SVG prompt, v14 first. v13 and v14 took 41.25 and 33.83 seconds for the 128 timed decode tokens, achieving 3.10 and 3.78 tok/s. Peak RSS was 3.072 and 3.148 GiB. Only the fixed-length opening of the SVG was measured. [Longer run](results/long.jsonl)

**Numerical regression.** All timed pairs matched in token IDs, stop status and text hashes. In a separate build we hashed the entire FP32 target vocabulary at 17 positions per prompt. The digests matched for all four prompts, covering 16,885,760 values per version. This checks equivalence to the v13 Stock engine on the tested inputs. We did not run a benchmark accuracy suite or compare with BF16. [FP32 traces](results/exact.jsonl)

Decode gained 7.8% on code, 16.0% on Chinese explanation and 12.3% on SVG. The table task lost 23.5%. Its longer decode time offset those gains in the pooled rate. Across the short runs, v14 offered 15 more proposals for the same 222 accepted tokens.

**Table follow-up.** On the same v14 build with profiling enabled, a fixed depth of 2 won both order-reversed comparisons, reaching 2.97 tok/s vs 2.65 for adaptive (+12.1%). Each adaptive run had ten rounds at depth 1 and eight at depth 2. Each fixed run had fifteen rounds at depth 2. Outputs matched. This small follow-up cannot isolate the cause of the entire regression. To try this setting use `V14_DEPTH=2 LAMQ_ENGINE=v14`. [Depth sweep](results/depth.jsonl)

**Pi integration check.** The v14 worker made one local test inventory call and returned the expected JSON Schema record. The second turn reused 290 of 351 input tokens. The test took 38.13 seconds with peak worker RSS of 3.251 GiB. It used prefix caching and is separate from the paired measurements. [Tool run](results/pi.json)

**What these numbers cover.** We ran each of four prompts three times per version. Each request used a fresh process, the same Stock template with reasoning Off, greedy selection, FP32 KV and zero reused prefix tokens. The order alternates by task and round. Both versions shared the same files and Linux file cache. We did not evict pages or remove slow runs. This is single-request CPU text inference. SVG measures code generation. The vision encoder, Pi tools and animation are outside the timing window.

- Effective prefill is the number of input tokens divided by time to the first sampled token. The time includes tokenization, prefill, MTP synchronization and the first output projection. Native worker initialization is outside TTFT. Full process duration is available as `process_s`.
- Decode excludes the first token. For combined throughput we divide total tokens by total elapsed time in each phase. A short run has 33 emitted tokens and 32 measured decode tokens. The longer SVG run is separate.
- RSS is the maximum resident set of the native language worker in GiB, including resident file mappings. The 3 GB target is approximate. The worker's peak excludes Node, unmapped tmpfs pages and the rest of the OS file cache. This setup needs more system RAM than the worker RSS. File-backed and tmpfs memory can overlap with RSS.
- The Linux VM reported Xeon Platinum 8573C, 9 vCPUs, 9.73 GiB RAM, no swap and no GPU. We used Linux 6.18.64, GCC 14.2.0 and Node 24.24.0. Checkpoint hot files and MTP were on tmpfs. Cold experts, embeddings and the n-gram table were on the virtual disk. `vm_steal_pct` samples VM-wide counters from `/proc/stat` across each worker lifetime. It is diagnostic only. All rates use elapsed time as observed.

## What changed

1. **AVX-512 VBMI.** The 2-bit expert kernel looks up two FP32 values with a 14-bit index. Its active table is 128 KiB, down from 4 MiB. For 4-bit projections and selected 3-bit shapes, a 16-lane gather reads the original 4,096 FP32 entries directly. The short 3-bit down projection keeps the old path for multi-token tiles. The large prefill path uses a separate panel kernel. [Assembly](../v11/zen4.S) · [Dispatch](xeon.h)
2. **Expert reads.** During batched verification, run the ready experts through activation, Hadamard transform and down projection while background readers fetch the remaining experts. The fence still precedes the first cold access. Final routed sums follow the original order. [Layer](../v11/layer.hpp)
3. **MTP.** Start at depth 2. After at least eight proposals, move to 3 for strong acceptance, back off to 2 or 1 for lower acceptance, and reset the window. Only the target can emit. Discard failed draft state using v13's rollback path. [Controller](policy.hpp)
4. **CPU placement.** The default uses 9 prefill threads and 8 pinned decode threads, with two readers sharing the ninth vCPU during decode. Reader placement and compute count can be changed independently. [Readers](../v11/stage.hpp)

The [pilot](results/pilot.jsonl) used one short code prompt with profiling on an earlier build. It predated the direct 3/4-bit gathers. Its `v14` row corresponds to `early` in the current driver. A single reader, a fixed depth of 3, and nine compute threads all underperformed the default in that sweep. Use the paired results above for the final build. [Kernel timings](results/kernels.csv) compare individual assembly functions on seeded matrices and include optional paths. They cannot predict end-to-end throughput.

## Reproduce

Use Linux x86-64 with AVX-512F/BW/VL, VBMI, F16C and support for MADV_POPULATE_READ. The worker uses the [pinned Stock checkpoint](../v4/weights.sh) and [MTP bundle](../v11/mtp-weights.sh). Allow about 20.3 GB for both. Use private, writable paths. On a host with a small tmpfs, move HOT and MTP to disk and record that change.

```bash
git clone -b v14 https://github.com/Oldpan/lamq-cpu.git
cd lamq-cpu
# Run from the repository root. Use Bash, g++ 14 and Node 24.
# Debian packages: build-essential libjson-c5 libpcre2-dev libdnnl-dev curl
set -euo pipefail
mkdir -p v14/local
export WEIGHTS="$PWD/weights"
# Choose a tmpfs with at least 3.1 GiB free for HOT and MTP.
export HOT="/tmp/lamq-hot" MTP="/tmp/lamq-mtp"
bash v4/weights.sh --download
bash v11/mtp-weights.sh --download
bash v13/build.sh
bash v14/build.sh check >v14/local/kernels.csv

# Build the unmodified reference in a separate checkout.
git worktree add --detach v14/local/ref c7273a586b54be00c6828fbf60de235655646563
bash v14/local/ref/v13/build.sh
export V13_BIN="$PWD/v14/local/ref/v13/worker"
export V14_BIN="$PWD/v14/worker"
export CASES=code,zh,svg,table
ROUNDS=3 LIMIT=33 VARIANTS=v13,v14 node v14/bench.mjs >v14/local/paired.jsonl
EXPECTED_PAIRS=12 node v14/report.mjs v14/local/paired.jsonl
ROUNDS=1 LIMIT=129 CASES=svg VARIANTS=v14,v13 node v14/bench.mjs >v14/local/long.jsonl
EXPECTED_PAIRS=1 node v14/report.mjs v14/local/long.jsonl
LIMIT=17 bash v14/trace.sh >v14/local/exact.jsonl
EXPECTED_PAIRS=4 node v14/report.mjs v14/local/exact.jsonl
V14_PROFILE=1 CASES=table LIMIT=33 ROUNDS=2 VARIANTS=v14,d2 node v14/bench.mjs >v14/local/depth.jsonl
COMPARE=v14,d2 EXPECTED_PAIRS=2 node v14/report.mjs v14/local/depth.jsonl
```

To check the archived run without weights, run `EXPECTED_PAIRS=12 node v14/report.mjs v14/results/paired.jsonl`. Run the same command with 1 for `long.jsonl` and 4 for `exact.jsonl`. The trace uses separate builds that stream target rows into SHA-256 via a pipe. It logs digests only. Its timing includes instrumentation and is excluded from speed comparisons.

The Pi adapter keeps v13 as its default. For v14, use `(cd v13 && npm ci && LAMQ_ENGINE=v14 npm run test:pi)` after exporting the paths above. The vision encoder still needs the [v13 vision setup](../README.md). Raw worker options are listed below. The benchmark driver fixes its own settings for each variant.

| Option | Default | Values |
|---|---|---|
| `V14_PAIRS` | `1` | `0` uses the original 2-bit table |
| `V14_DIRECT` | `1` | `1` shape selection, `0` off, `3` or `4` single width, `34` both |
| `V14_OVERLAP` | `1` | `0` waits before finishing hot projections |
| `V14_DEPTH` | `auto` | `auto`, `1`, `2`, `3` |
| `V14_READER_CPUS` | `1` | Last N allowed CPUs with PIN and RESERVE enabled, `0` unpinned |
| `READERS` | `2` | 1–8 readers |
| `OMP_NUM_THREADS`, `DECODE_THREADS` | `9`, `8` | Set according to the available CPUs |
| `V14_PROFILE` | `0` | `1` prints stage timings and proposal counts to stderr |
