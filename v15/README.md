# v15 · Time to first visible text in ten-turn CPU chat

[中文实测](README.zh-CN.md) · [Prompts](dialogue.mjs) · [Raw responses and timings](results/) · [Report](report.mjs)

**All 18 follow-ups on the AMD EPYC 9V74 VM displayed text in 1.20–2.36 s with v15.** Median time to first visible text fell 60.1%, from 4.21 s to 1.68 s. The client now receives text during generation and the worker reuses the committed part of each answer.

With the service ready and an empty conversation cache, v15 still took 4.52 and 4.12 s for the two first questions. For an app with a fixed system message, a startup preload took 3.14 and 2.93 s. The first questions then took 1.67 and 1.65 s. Including the preload yields about 4.81 and 4.58 s, respectively, before counting model initialization. A process started on demand still incurs that cost.

## Paired runs

2026-12-22, Codex VM, Linux 6.18.64, 9 vCPUs, 9.73 GiB RAM, GCC 14.2, Node 24.24, no GPU. The previous Intel Xeon instance was unavailable. We rebuilt the [v14 baseline](https://github.com/Oldpan/lamq-cpu/tree/6a795dbbc35424a910647497fa2f052b9d6dfa67) and ran both versions on the same AMD host. The older [Intel single-request numbers](../v14/README.md) describe another workload.

Each process ran ten consecutive turns about a trip budget. The system prompt requested short replies. The client sent the full actual history, including the most recent answer. We ran v14, v15, v15, v14 in that order and then two additional v15 processes with a preloaded system prompt. All used checksum-verified Qwen4-35B-A3B LAMQ Stock, FP32 KV, adaptive MTP, greedy decoding, reasoning off and a 64-token generation limit. Hot weights and MTP used tmpfs. Cold experts, embeddings and the n-gram table used the virtual disk. Linux managed the page cache.

| Metric | v14 | v15 | v15 with preload |
|---|---:|---:|---:|
| Median client wait over 20 turns | 4.25 s | 1.71 s | 1.65 s |
| First text in 1–3 s | 2/20 | 18/20 | 20/20 |
| Median client wait, 18 follow-ups | 4.21 s | 1.68 s | 1.65 s |
| Client wait range, follow-ups | 2.74–6.21 s | 1.20–2.36 s | 1.30–2.19 s |
| Median engine TTFT, follow-ups | 2.14 s | 1.68 s | 1.64 s |
| Cached input fraction, follow-ups | 85.90% | 90.79% | 90.79% |
| New input tokens, follow-ups | 594 | 388 | 388 |
| Cached input fraction, all turns | 83.17% | 87.91% | 89.93% |
| Pooled decode | 6.37 tok/s | 6.70 tok/s | 6.78 tok/s |
| Mean sum of ten complete HTTP responses | 42.35 s | 36.66 s | 33.71 s |
| Native process peak RSS | 3.250 GiB | 3.141 GiB | 3.141 GiB |

Client wait runs from the HTTP request to the first non-whitespace content delta on loopback. It ignores headers and empty or role-only events. Engine TTFT ends when the native worker selects its first token. v14 buffers the entire reply and v15 streams text. The median engine TTFT improvement on follow-ups was about 22%. The client saw a larger benefit. Cache fractions use the sums of cached and input tokens. Pooled decode divides all tokens after the first in each response, including EOS, by the corresponding generation time. v15 measured 6.45 and 6.98 tok/s in its two runs. VM load varied, so the observed 5% difference in throughput may vary.

RSS covers resident mapped pages in the native process. Node, unmapped tmpfs pages and the system file cache are separate. **3.14 GiB was the process peak for this short chat.** The host needs headroom. Turn ten had 366 prompt tokens. Longer contexts and extra sessions can increase usage.

## First visible text by turn

Times in seconds. A slash separates runs A and B. The cache column compares unprimed versions. The preload covered 44 fixed system and user-header tokens, with no question text. Subsequent cache hits matched ordinary v15.

| Turn | Input | Cached v14 → v15 | v14 | v15 | v15 with preload |
|---:|---:|---:|---:|---:|---:|
| 1 | 69 | 0 → 0 | 5.37/5.04 | 4.52/4.12 | 1.67/1.65 |
| 2 | 101 | 69 → 76 | 3.68/3.16 | 1.76/1.88 | 2.19/1.74 |
| 3 | 133 | 101 → 108 | 4.20/4.32 | 2.04/1.69 | 1.66/1.75 |
| 4 | 170 | 133 → 148 | 4.17/4.87 | 1.75/2.36 | 1.59/1.55 |
| 5 | 208 | 170 → 186 | 3.86/4.81 | 1.55/1.75 | 1.83/1.64 |
| 6 | 234 | 208 → 217 | 3.51/4.32 | 1.29/1.20 | 1.35/1.30 |
| 7 | 266 | 234 → 249 | 2.88/2.74 | 1.42/1.25 | 1.38/1.51 |
| 8 | 297 | 266 → 272 | 4.51/4.23 | 1.73/1.68 | 1.95/1.69 |
| 9 | 331 | 297 → 313 | 4.26/3.83 | 1.33/1.38 | 1.43/1.43 |
| 10 | 366 | 331 → 343 | 6.21/4.71 | 1.67/1.80 | 1.65/1.72 |

On turn five, v14 reused 170 of 208 input tokens. v15 resumed after 186, saving 16 tokens of prefill. Across all 18 unprimed follow-ups, v15 saved 206 tokens of prefill, or 34.7%.

**All six travel chats matched, including an arithmetic error.** The report compares hashes of rendered prompts and visible token IDs, output text, token counts and stop reasons. On turn three the model failed to deduct lunch from 540 yuan. It should have returned 360. After the drink substitution, the correct final balance is 900 − 360 − 180 − 180 − 30 = 150 yuan. Both versions reported 330. These are sample-level regression checks. We did not rerun a general accuracy benchmark. Use a calculator tool for financial arithmetic.

## Technical conversation with longer replies

We also ran ten technical turns per version, v15 first, without preloading. The questions covered prefill, decode, editing history, cache behavior and MoE disk reads. Both generated 480 tokens with matching output for every turn. The last answer in each run hit the 64-token limit.

| Metric | v14 | v15 |
|---|---:|---:|
| Median follow-up client wait | 11.78 s | 1.62 s |
| Median follow-up engine TTFT | 3.48 s | 1.62 s |
| Cached follow-up tokens | 83.00% | 94.93% |
| New follow-up tokens | 587 | 175 |
| Pooled decode | 5.79 tok/s | 5.56 tok/s |
| Sum of response times | 118.29 s | 103.06 s |
| Peak native RSS | 3.425 GiB | 3.263 GiB |

The first v15 turn took 3.75 s to show text. Follow-ups ranged from 1.41 to 1.90 s. On turn ten, v15 reused 630 of 650 tokens and v14 reused 587. v15 showed text after 1.76 s and reached the token limit after 11.98 s. This single pair does not establish performance on other machines, long inputs or concurrent requests.

In the [two-slot test](results/cache.json), switching A, B, A restored 38/53 input tokens. Inserting C then evicted B, which returned 0/53 on its next request. An edited reply fell back to the input snapshot and matched an uncached run.

## Try the chat server

Run on Linux x86-64 with the [v14 CPU and compiler prerequisites](../v14/README.md). Use a private working directory, about 20.3 GB of checkpoint storage, enough RAM for Linux and its file cache, and a tmpfs with at least 3.1 GiB free for the hot weights and drafter. If tmpfs is small, both directories can live on disk. Storage latency affects the results.

```bash
git clone -b v15 https://github.com/Oldpan/lamq-cpu.git
cd lamq-cpu
set -euo pipefail
export WEIGHTS="$PWD/weights" HOT=/tmp/lamq-hot MTP=/tmp/lamq-mtp
bash v4/weights.sh --download
bash v11/mtp-weights.sh --download
(cd v13 && npm ci)
bash v14/build.sh
bash v15/build.sh
LAMQ_ENGINE=v15 node v13/adapter.mjs
```

In a second terminal:

```bash
curl -NsS http://127.0.0.1:8088/v1/chat/completions \
 -H 'Content-Type: application/json' \
 -d '{"model":"lamq-stock","temperature":0,"stream":true,"cache_session":"trip","messages":[{"role":"user","content":"Three people share 900 yuan equally. How much each?"}]}'
```

Append the actual assistant message and the next user question to `messages`. Send the complete history with the same `cache_session`. Check `usage.prompt_tokens_details.cached_tokens` in the last usage event. Use `cache:false` to disable reuse for the request. A pinned `cache_prefix` keeps the v14 behavior. The original v13 is still the default when `LAMQ_ENGINE` is unset.

## What changes

- Plain text uses Off by default. The next turn can resume from the target's last committed token. A pending token, a re-tokenized answer or changed history can reduce reuse. Token IDs must match from the start. The worker retains a prompt snapshot as a fallback for the active chat. A session switch parks one state per conversation.
- The worker synchronizes the MTP KV even at a length limit or accepted EOS. FP32 KV, recurrent state, convolution and n-gram history, hidden state and QSA groups follow the committed position. Sparse attention storage grows only as groups arrive. The Stock files, routing and sampling rules remain unchanged.
- For ordinary text, HTTP SSE flushes nonempty UTF-8 deltas as they arrive. With no tools enabled, tool-like markup in plain text stays literal. Tools, JSON constraints, images and thinking still use the validated, buffered path. Speculation may release several tokens at once.
- This is a serial loopback server for a trusted client. A session name is a cache key, not authentication. Use 1–64 ASCII letters, digits, dots, hyphens or underscores, or omit the field to share the default slot. The default `V15_SESSIONS=3` includes the active chat. `V15_PARK_MIB=160` budgets inactive snapshot payloads. Oversized or least recently used snapshots are discarded. The budget excludes the live engine, temporary transfers, allocator overhead and OS page cache. Set `V15_SESSIONS=1` for a single chat. No conversations survive restart.

## Reproduce

```bash
# From the repository root, with the same weight paths
(cd v13 && npm test)
WEIGHTS="$PWD/v13/test" node v15/test-http.mjs
bash v15/compare.sh
node v15/test-cache.mjs
# Audit checked-in runs without downloading any weights
node v15/report.mjs v15/results/*.jsonl
```

The [HTTP test](test-http.mjs) holds back the second chunk until the first is observed. It uses a mock, with no benchmark timings. The [session test](test-cache.mjs) runs real inference with two slots, including a length-limited answer, an A/B/A switch, eviction, edits, exact replay and uncached checks. [Prompts](dialogue.mjs) · [Client](bench.mjs) · [Cache code](sessions.hpp) · [Worker](../v13/worker.cpp)

### Preload a fixed system prompt

For a service that knows the exact first system message, set `V15_PRELOAD_SYSTEM` to that text before starting the v15 adapter. Optionally set `V15_PRELOAD_SESSION` to the client’s session name. Send the full system message again with every request. Preloading runs once before listening. It discards the predicted token, takes no user question and only helps on an exact token prefix match.

To reproduce the extra measurements, run these commands from the repository root after the ordinary comparison. The two technical chats use no preload.

```bash
bash v15/preload.sh
mkdir -p v15/local/technical
for v in v15 v14; do
  LAMQ_ENGINE="$v" node v15/bench.mjs "$v-technical" --technical > "v15/local/technical/$v.jsonl"
done
node v15/report.mjs v15/local/technical/*.jsonl
# Validate the checked-in supplemental runs
node v15/report.mjs v15/results/v14-*.jsonl v15/results/preload/*.jsonl
node v15/report.mjs v15/results/technical/*.jsonl
```
