# Reproduce the v16 experiments

Run from the repository root on x86-64 Linux with AVX-512 including VBMI, FP16 conversion support, GCC 14, OpenMP, glibc libmvec, PCRE2, json-c and Node 24. See the [basic setup](../README.md) for dependencies. Use an otherwise idle VM. The measurements use one request at a time, with 9 vCPUs and no other inference running. Make room for the **whole** checkpoint and MTP on storage. This is a split checkpoint with on-demand reads. The process RSS is a different quantity.

## Build and measure

```bash
(cd v13 && npm ci --ignore-scripts --no-fund --no-audit)
bash v4/weights.sh --download
bash v11/mtp-weights.sh --download
bash v15/build.sh
bash v16/build.sh
mkdir -p v16/local/replay

# Optional kernel profiling, no model execution
g++ -std=c++17 -march=native -O3 v14/check.cpp v14/{base,prompt,xeon,xeprompt}.o -o v16/bench-kernel
v16/bench-kernel >v16/local/replay/kernels.csv
bash v16/kernels.sh >v16/local/replay/concurrent.csv

# Profiled builds, separate from the speed measurements
bash v16/build.sh base-profile
bash v16/build.sh profile
for version in 15 16; do
  variants=v15
  if [[ $version == 16 ]]; then variants=3,4,6; fi
  LAMQ_PROFILE=1 VARIANTS=$variants ROUNDS=1 LIMIT=49 node v16/bench.mjs \
    >v16/local/replay/profile$version-speed.jsonl 2>v16/local/replay/profile$version.jsonl
done

# Hash every target logit, including on speculative acceptance and rollback
bash v16/trace.sh >v16/local/replay/trace.jsonl

# Two passes, reversing the order of the configurations
node v16/bench.mjs >v16/local/replay/speed.jsonl
LAMQ_ENGINE=v16 V16_TIER=4 node v15/test-cache.mjs >v16/local/replay/cache.json
node v16/report.mjs v16/local/replay/{profile15,profile16,speed}.jsonl
```

Leave external overrides unset for the measured settings. The Node wrapper applies [the same worker environment](../v13/engine.mjs) to both builds. The v15 build reuses the previous engine without the v16 macro. v16 can also serve the same chat, structured output, tool and image interfaces described in [v13](../v13/) and [v15](../v15/).

```bash
LAMQ_ENGINE=v16 V16_TIER=3 node v13/adapter.mjs
```

The tier selects an **extra cache allowance**, not a limit on total RAM. Tier 3 adds no cache. Tiers 4 and 6 allow up to 912 and 2,432 MiB divided across 40 layers. They fill on demand. During initial prefill, routing counts prioritize recurring experts. The retained slots stay fixed until process exit. This favors repeated domains and has no eviction policy across unrelated sessions. KV cache and the separate session cache still grow with usage. The host must also accommodate tmpfs, OS page cache, the driver, and other processes. The measured peaks are worker high-water marks from getrusage, with current and anonymous RSS from /proc after each request. Weight files, page cache and RSS can overlap.

## Accuracy sample

Python and PyArrow are used only for preparing public test data. Inference and scoring use the C++ worker and Node. The [data loader](fixtures.py) pins three source revisions. [The manifest](sample.json) lists only public dataset identifiers. The runner never executes generated code. It writes only timings, counters, scores and hashes. Choose a new output path for each run.

```bash
python -m pip install pyarrow
python v16/fixtures.py
V16_TIER=3 node v16/eval.mjs v16/local/replay/eval.jsonl
node v16/report.mjs v16/local/replay/eval.jsonl
```

The test uses the first four items per MMLU-Pro subject from a fixed 200-question list, the first 12 per MedQA exam group from 150 items, and the first 16 integer-answer problems from a 150-item MATH-500 list. The initial pass takes one response per question. The English system message requests a single answer line for multiple choice and concise reasoning for math. The last matching Answer line or boxed integer determines correctness. Missing answers score zero. A generation reaching the limit can still earn credit for a complete matching answer. Report intervals are descriptive Wilson intervals. Stratification, answer type, short caps and reasoning Off all limit generalization.

## Reading the logs

- Speed runs always use greedy decoding, reasoning Off, FP32 KV, no prompt cache, no tools and no images. Each variant starts one worker per pass. Requests follow code, Chinese explanation, SVG and table analysis. Subsequent prompts inherit warm weight pages and any retained experts. Process startup is logged separately. No OS cache flushing, time correction or outlier removal.
- Effective prefill divides total input tokens by total engine time to first token. Decode divides the total tokens after each first token by the sum of the remaining wall times. SVG is a generation throughput task with a token cap.
- Profile durations use seconds. Target and draft contain **nested** timing categories. In particular the reader fence is inside access, and producer tail is time the producer waits for outstanding jobs during a launch. Neither is extra time to add to the phase. OS read volume uses Linux input blocks, and logical staged bytes count requested expert payload, including cached file pages. No hardware PMU counters were available.
- The three columns in concurrent.csv are assembly, alternate gather and intrinsic implementations on eight experts at a time. Single-thread kernels.csv uses two paths and also covers prefill. Timings are medians in microseconds after an exact FP32 output check.
- In the worker, V14_DEPTH=1, 2 or 3 fixes proposal depth. V16_POLICY=legacy restores v15's depth rule. V16_DRAFT=full restores full vocabulary for draft tokens. V16_ZEN=0 turns off the new AMD routing policy. V14_PAIRS and V14_DIRECT explicitly override table selection. ASYNC_HINTS=1 moves file hints to reader threads. All proposed tokens still require validation against the full target model.

## Tuning log

[The exploratory runs](results/tuning.jsonl) precede the final conditional job merging. Each configuration used one pass of 33 tokens per task with instrumentation. They were used to select candidates. Use the two-pass uninstrumented speed log for comparisons between versions.

| Label | Experiment |
|---|---|
| fixed1, fixed2, fixed3 | v15, alternate lookup tables (both V14_PAIRS and V14_DIRECT disabled), fixed draft depth 1, 2 or 3 |
| tune | Early v16, retaining reclaimable file aliases in tiers 4 and 6 |
| async | File aliases, asynchronous hints and three readers |
| full | File aliases, asynchronous hints, full draft vocabulary and legacy depth |
| nine | File aliases, asynchronous hints, nine compute threads, unrestricted reader affinity |
| low | No extra cache, asynchronous hints and three readers |
| anon | Anonymous cache with asynchronous hints |
| old | Tier 3, asynchronous hints, full draft vocabulary and legacy depth |
| sync | Anonymous cache with foreground hints, V14_OVERLAP=0 |
| blend | Tier 3, depth 2, alternate lookup tables |
| revert | Tier 3 with V16_ZEN=0 |

Reproduce the additional two-pass control with the same input and output lengths as the primary comparison.

```bash
V16_DRAFT=full V16_POLICY=legacy VARIANTS=v15,3 node v16/bench.mjs >v16/local/replay/control.jsonl
node v16/report.mjs v16/local/replay/control.jsonl
```

## Longer outputs for capped answers

After the initial pass, run a length sensitivity check. Keep all answers that ended normally. Regenerate **every** capped item, including correct ones, with exactly the same prompt and greedy settings, using 256 tokens for multiple choice and 512 for math.

```bash
V16_TIER=3 node v16/eval.mjs v16/local/replay/extended.jsonl v16/local/replay/eval.jsonl
node v16/report.mjs v16/local/replay/extended.jsonl
```

Rows marked reused keep their original timing. Every regenerated row includes prefixMatch, a check against the original token IDs through the original cap. The extended report combines reused and regenerated rows, one per question. To compute additional wall time, sum only the regenerated rows. This extension was prompted by early truncations. It measures sensitivity to the output budget on the same items.

Run `node v16/audit.mjs` to check the published traces, speed records, profile order, sample IDs and prefix matches without loading weights. The audit checks consistency of the logs. Rerunning the experiment is necessary to reproduce their contents.
