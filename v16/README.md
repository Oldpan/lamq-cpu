# v16 · CPU experiments with Qwen4-35B-A3B Stock

[中文实测](README.zh-CN.md) · [Build and reproduce](REPRODUCE.md) · [Measurements](results/)

**Keep v15 for routine chat on this VM.** The best of the three v16 cache sizes averaged 5.45 tok/s, 3.9% behind v15. None of 24 v16 runs reached 8 tok/s. v16 is an experimental branch. It retains the original Stock target weights, router and FP32 KV.

## Same-host comparison

On December 23, 2026 we used a Codex Linux VM with an AMD EPYC 9V74, 9 vCPUs, 9.73 GiB RAM, no swap and no GPU. The C++ worker was built with GCC 14.2 and driven by Node 24. Hot weights and MTP used tmpfs. Cold experts, embeddings and the n-gram table were on the virtual disk.

| Worker | Peak RSS | Effective prefill | Pooled decode | Median decode | Range | Accepted / proposed |
|---|---:|---:|---:|---:|---:|---:|
| v15 | 3.37 GiB | 19.53 | 5.66 | 5.61 | 4.91–7.25 | 298 / 410 |
| v16 · 3 | 3.39 GiB | 18.73 | 5.26 | 5.42 | 4.36–6.92 | 294 / 448 |
| v16 · 4 | 4.24 GiB | 18.10 | 5.45 | 5.50 | 4.31–7.06 | 294 / 448 |
| v16 · 6 | 5.69 GiB | 17.52 | 5.43 | 5.37 | 4.41–7.11 | 294 / 448 |

Rates are tokens per second. Each configuration ran four independent prompts twice in a persistent worker per pass, reversing configuration order for the second pass. Greedy, reasoning Off, no prefix reuse. Each run emitted 65 tokens, for 786 prompt tokens and 512 timed decode tokens per configuration. Effective prefill includes all engine time to the first token. Decode excludes that first token. Both columns pool tokens over total time. Worker loading is separate. See the [32 raw records](results/speed.jsonl) for individual times and output hashes. RSS covers the native worker. The VM also needs memory for the OS, file cache and driver.

| Pooled decode | Python | Chinese explanation | SVG | Table analysis |
|---|---:|---:|---:|---:|
| v15 | 6.29 | 4.97 | 6.92 | 4.97 |
| v16 · 3 | 5.80 | 4.38 | 6.33 | 4.95 |
| v16 · 4 | 6.03 | 4.61 | 7.06 | 4.76 |
| v16 · 6 | 5.50 | 4.42 | 7.04 | 5.37 |

SVG measures the beginning of a drawing in code. The test does not include image encoding or complete drawings. Two passes show VM variability and are insufficient to establish small gains.

In a [separate 16-run control](results/control.jsonl), v16 tier 3 used the original full draft vocabulary and v15 depth rule. Acceptance returned to 72.68%. Decode reached 5.47 tok/s against a fresh 5.61 tok/s v15 baseline. These measurements do not support a speedup claim.

## Profile and implementation

The [instrumented v15 build](results/profile15.jsonl) ran four prompts with 49 output tokens each before tuning. Target verification took 92.36% of decode. Expert gate/up and down accounted for 49.06% of decode, attention plus hyper-connection work excluding GDN updates for 20.94%, and expert access for 10.54%. Draft generation took 7.35%. The producer waited for outstanding worker jobs for 8.41% of decode, overlapping the phase times. Hardware PMU counters were unavailable. The [v16 profile](results/profile16.jsonl) uses the same inputs. Cases with profiling are excluded from the main speed table.

1. **Expert kernels.** We compared 78 single-thread shapes and 24 eight-thread combinations using identical inputs and bitwise FP32 checks. On AMD, dispatch considers the weight bit width, projection direction and number of routed tokens. It uses a four-value table and vector arithmetic for the 2-bit down projection, with direct lookup on selected wider 3/4-bit projections.
2. **Speculation.** v16 adjusts depth after streaks of accepted or rejected guesses. The new draft projection scores small Stock buckets and a contiguous CJK range. Every emission still uses all 248,320 target scores. Acceptance fell from 72.68% to 65.63% with the experimental settings. The extra verification consumed much of the savings.
3. **Cold experts.** A reader copies selected packed experts into bounded anonymous memory. The owner publishes them only after the reader fence. The per-process budgets add 0, 912 or 2,432 MiB across 40 layers. In exploratory three-prompt runs, tier 6 decode major faults fell from 191,709 with reclaimable file aliases to 6,363 with anonymous copies. The hint settings also changed. Extra copies compete with the OS page cache, and increased RSS yielded little sustained benefit.
4. **Scheduling and fusion.** Schedule larger jobs first. Merge ready and cold jobs when the reader is done, otherwise compute ready projections while staging continues. Read packed signs in the activation loop and accumulate the eight routed products in order without a 2,048-float temporary.

## Regression checks

The [logit trace](results/trace.jsonl) compares all 248,320 FP32 target scores for the first 17 tokens of each of four prompts. All three tiers matched v15 bit for bit on all 16,885,760 values per tier. Every corresponding output-token hash also matched in the speed and control runs. These checks cover the measured inputs and lengths. They do not prove general equivalence to BF16.

In the [session regression](results/cache.json) the v16 tier 4 worker restored 38 tokens after switching from session A to B and back. The test also checked eviction, edits to earlier replies and uncached replay.

### Why adding cache did not solve throughput

| v16 profile | Reused cold groups | Logical bytes staged | Linux input blocks converted to GiB | Reader fence time | Draft share |
|---|---:|---:|---:|---:|---:|
| 3 | 0% | 48.36 GiB | 5.60 | 3.08 s | 3.67% |
| 4 | 18.43% | 38.81 GiB | 6.33 | 1.94 s | 3.69% |
| 6 | 41.20% | 27.56 GiB | 6.14 | 1.30 s | 3.82% |

The logical payload counts every request for a packed expert in decode. The OS counters include other reads and reflect page-cache hits. Fewer requests to the staging threads did not yield fewer OS-accounted reads on this VM. The primary compute cost remained the low-bit experts at about half the decode time. At the best measured three-tier rate, 8 tok/s would require cutting another 59 ms per generated token on average.

## Accuracy and output length on 96 public items

The tier 3 worker used greedy decoding, reasoning Off, independent prompts, no tools and no prefix cache. The fixed sample includes four questions in each of 14 MMLU-Pro subjects, 12 from each of two MedQA groups and 16 MATH-500 problems with integer answers. Missing answers count as wrong.

| Sample | Short | Extended | Extended accuracy | Capped before → after | Still unparsed |
|---|---:|---:|---:|---:|---:|
| MMLU-Pro | 29/56 | 40/56 | 71.4% | 20 → 6 | 5 |
| MedQA | 16/24 | 18/24 | 75.0% | 14 → 0 | 0 |
| MATH-500 integer subset | 6/16 | 11/16 | 68.8% | 10 → 5 | 5 |

The [initial pass](results/eval.jsonl) took 23m10s with caps of 24, 24 and 192 tokens. After observing truncation we increased the caps to 256, 256 and 512 and replayed every capped item, including correct answers. Those 44 requests took another 29m51s. Every original token prefix matched. All 51 initially correct answers stayed correct and 18 additional answers earned credit. The [extended log](results/extended.jsonl) combines 52 unchanged responses and 44 new ones. Across those 96 responses the worker spent 39m11s, peaked at 3.56 GiB and decoded at 6.65 tok/s. The actual two passes cost 53m01s of request time.

These small, format-sensitive samples cannot establish leaderboard results or measure a loss against BF16. At the observed mix of 24.5 seconds per question, an eight-hour budget with 20% held in reserve could cover about 940 similar short items. Longer reasoning, code generation and tool use need separate estimates.
