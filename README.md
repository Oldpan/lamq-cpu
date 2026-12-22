# LAMQ CPU · Qwen4-35B-A3B

**[v16 CPU profiling and memory tiers](v16/README.md)** · [中文实测](v16/README.zh-CN.md) · [Reproduce](v16/REPRODUCE.md)

The experimental v16 worker matched v15 on the target logit checks. The best of three cache sizes reached 5.45 tok/s on the AMD VM, behind the 5.66 tok/s v15 baseline. Keep v15 for ordinary chat on this host.

**[v15 multi-turn chat](v15/README.md)** · [中文实测](v15/README.zh-CN.md) · [Ten-turn transcripts](v15/results/)

Set `LAMQ_ENGINE=v15` after building the chat worker for incremental HTTP text, reuse of committed replies and bounded session switching. The v15 comparison used an AMD EPYC VM. The Intel measurements below cover a different workload.

**[v14 on Intel Xeon](v14/README.md)** · [中文实测](v14/README.zh-CN.md) · [Raw data](v14/results/)

The v14 branch adds a CPU text benchmark and an opt-in worker. The recording below was made with v13.

**English** · [简体中文](README.zh-CN.md) · [60-second replay](docs/pelicans.mp4) · [Raw timings](v13/recorded/timings.csv)

We ran **Qwen4-35B-A3B** on a Codex Linux VM with **9 vCPUs, 9.73 GiB of available RAM and no GPU**. The v13 experiment took a drawing through two passes. First the model wrote SVG from a single prompt. Then it inspected a PNG of its own drawing and called a local tool to edit the SVG. At the Off setting this took **13 min 22 s**, with **5.99 tokens/s** during decoding and a peak of **3.38 GiB** in the language model process.

The engine uses C++17 and AVX-512. Node.js runs Pi Agent Core, the prompt template and the local API. Inference requires neither Python nor CUDA. This is an independent CPU implementation for the **LookAtMyQuant Stock 3.5 + 17.1 GB** checkpoint. The 3.5 GB label describes a memory budget. **Allow about 20.44 GB of downloads** for the model, MTP and vision weights, plus room for dependencies.

## What the model drew

The exact prompt was `使用 svg 画一个鹈鹕骑自行车` (“Draw a pelican riding a bicycle using SVG”). The first row shows the original drafts. The second row shows the edits after visual review. Select an image for the full-size PNG.

| | Off | High | xhigh |
|---|---|---|---|
| Draft | [![Off draft](v13/recorded/off/draft.png)](v13/recorded/off/draft.png) | [![High draft](v13/recorded/high/draft.png)](v13/recorded/high/draft.png) | [![xhigh draft](v13/recorded/xhigh/draft.png)](v13/recorded/xhigh/draft.png) |
| After review | [![Off final](v13/recorded/off/final.png)](v13/recorded/off/final.png) | [![High final](v13/recorded/high/final.png)](v13/recorded/high/final.png) | [![xhigh final](v13/recorded/xhigh/final.png)](v13/recorded/xhigh/final.png) |
| Tool arguments | [4 lines](v13/recorded/off/review.json) | [6 lines](v13/recorded/high/review.json) | [1 line](v13/recorded/xhigh/review.json) |

**Look at the neck in the middle column.** High moved the detached head closer to the body. Off adjusted the torso and legs. xhigh spent over two hours on the two passes and changed one curve where the wing meets the handlebar. More time bought a smaller edit in this example.

| Effort | Draft (s) | Review (s) | Total (m:ss) | Generated tokens | Decode (tok/s) | Peak LM RSS (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| Off | 594.05 | 208.83 | 13:22 | 3,804 | 5.99 | 3.38 |
| High | 576.02 | 727.87 | 21:43 | 7,051 | 5.86 | 3.53 |
| xhigh | 2,301.88 | 6,284.83 | 143:06 | 40,514 | 4.80 | 4.58 |

One observation per setting. Total time sums the two Pi runs and is displayed in whole seconds. Decode throughput divides generated tokens after each request’s first token by the sum of decode times. Counts include reasoning and stop tokens. Image tokens count as input. Peak RSS covers the native language worker only. Budget separately for Node, the vision encoder, tmpfs and the OS file cache.

[View the comparison sheet](docs/pelicans.png) · [Download the MP4](https://raw.githubusercontent.com/Oldpan/lamq-cpu/main/docs/pelicans.mp4) · [Inspect the measurements](v13/recorded/summary.json)

## 1. Replay the experiment without model weights

Use Node.js 24 with npm. The first three commands below also set up the JavaScript dependencies for a fresh model run.

```bash
git clone https://github.com/Oldpan/lamq-cpu.git
cd lamq-cpu/v13
npm ci
npm test
npm run demo
npm run audit
```

Open `recorded/LAMQ-v13-Pelicans.html` locally to switch between drafts, edits and highlighted differences. The gallery and film use Chinese captions. `npm test` uses a mock worker and a test-only template. `npm run audit` rerenders SVGs, checks the image hashes, reapplies each tool call and validates the saved visible output events. Expect three lines ending with `hashes and events OK`. Differences in fonts or rendering libraries can change pixel hashes.

To export the synchronized one-minute replay, install FFmpeg with libx264 and Noto Sans CJK SC, then run `node film.mjs recorded` in `v13/`. The replay aligns each run by generation stage and compresses time. The counters show the original measurements.

## 2. Run inference on your CPU

**Target hardware.** Linux x86-64 with `MADV_POPULATE_READ`, F16C and AVX-512 F/BW/DQ/VL/VBMI/BF16. The reference CPU was an AMD EPYC 9V74 (Zen 4). Compile on the target host. There is no scalar fallback. A local SSD helps with expert reads.

**Toolchain.** GCC 14, glibc with libmvec, GNU OpenMP, libjson-c.so.5, PCRE2 8-bit development files, oneDNN 3.6, Bash, GNU coreutils and curl. The optional video export needs FFmpeg and CJK fonts. On Debian with these packages available, use the following commands. Install Node.js 24 separately if needed.

```bash
sudo apt-get install build-essential libjson-c5 libpcre2-dev libdnnl-dev curl
# Optional video export
sudo apt-get install ffmpeg fonts-noto-cjk
```

**Start at the repository root** (run `cd ..` if you are still in `v13/`). Build before downloading weights to catch incompatible hosts early. If the linker cannot find oneDNN, export `DNNL` with the absolute path to `libdnnl.so`. The three scripts pin their upstream revisions and verify each file. Keep the environment variables set in the shell that starts the worker.

```bash
bash v13/build.sh
# Skip the next line if you ran the replay setup above.
(cd v13 && npm ci)

export WEIGHTS="$PWD/weights"
export HOT="$WEIGHTS/hot" MTP="$WEIGHTS/mtp" VISION="$WEIGHTS/vision"
bash v4/weights.sh --download
bash v11/mtp-weights.sh --download
bash v13/vision-weights.sh --download
```

The example keeps all weights on disk under the ignored `weights/` directory. For the original memory layout, point `HOT` and `MTP` at private directories on a sufficiently large tmpfs **before downloading**. The original worker uses 9 prefill threads, 8 decode threads and 2 reader threads sharing the same 9 vCPUs. Use `--verify` in place of `--download` to check existing files.

**Start with two small checks.** The Pi test calls a local inventory tool for `GX-42` and expects bin `C17` with 23 units. The image test swaps a red circle for a blue square, then repeats the square. The recorded cache hits were 0, 0 and 108 of 108 input tokens.

```bash
cd v13
npm run test:pi
npm run test:vision
```

**Run the drawing task.** All commands below run from `v13/`. One High draft and review took about 22 minutes on the reference machine. The three settings together took just under three hours.

```bash
node draft.mjs high
node review.mjs high
# Continue with the remaining modes and build the comparison page.
npm run pelicans
node audit.mjs results
# Optional export of your own run
npm run film
```

Open `results/LAMQ-v13-Pelicans.html` or inspect `results/high/final.svg`. `npm run pelicans` skips completed stages according to `draft.json` and `review.json`. Move a mode’s directory aside before rerunning it. The audit expects the vision probes and all three modes. Reference data lives separately in `recorded/`.

## 3. Call the local API

Run `npm start` from `v13/` with the same weight paths. In a second terminal, try a short request.

```bash
curl -sS http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"lamq-stock","reasoning_effort":"off","temperature":0,"max_tokens":32,"messages":[{"role":"user","content":"What is 17 + 25? Give only the number."}]}'
```

The adapter implements a subset of Chat Completions for a trusted single-user machine. Keep it on loopback. It accepts one inline PNG or JPEG per context, supports tool calls and validates JSON Schema after generation with up to one corrective retry. HTTP SSE buffers validated responses. The [v15 worker](v15/README.md) streams ordinary text with thinking off. The drawing harness uses the local Pi bridge directly for incremental text. See [image input](v13/probes.mjs), [structured extraction](v13/extract.mjs), [prefix reuse](v13/cache.mjs) and [tool calling](v13/pi.mjs).

## Optional text benchmark

From the repository root, with the same weight paths, the v11 text CLI can compare MTP off and depth 2. Both use FP32 KV. Inspect `pp` and `tg` (prefill and decode tokens/s), `ttft_s`, `peak` (GiB), `accepted` and `offered` in each JSON file. The first run can warm the OS file cache, so repeat with reversed order before comparing. This measures text generation separately from the two-pass Pi task.

```bash
bash v11/build.sh
mkdir -p v13/results
for depth in 0 2; do
  ./v11/lamq "Explain how a CPU cache works in three sentences." \
    --kv fp32 --depth "$depth" -n 96 --stats "v13/results/text-$depth.json"
done
```

## How it works and what to compare

- [Expert staging](v11/stage.hpp) keeps frequently used weights available and fetches selected cold experts from local files. [Zen 4 assembly](v11/zen4.S) handles low-bit matrix operations. The [worker](v13/worker.cpp) uses 512-token prefill tiles, a reusable prefix, FP32 KV and up to two MTP proposals per verification. The 65,536-token cap includes reserved output. The longest full-model run we tested was 32K. At 64K we only tested single-layer KV access and boundary checks.
- [Vision](v13/vit.cpp) expands the 2.5 bpw weights matrix by matrix and uses BF16 inputs with FP32 accumulation. [Image positions](v13/image-positions.hpp) and feature bytes participate in cache checks. The encoder exits after processing the image.
- [Pi](v13/pi-bridge.mjs) first requests a drawing without a reference image. A second request receives a 512-pixel-wide PNG, numbered source and the [edit tool](v13/edit.mjs). It can replace up to eight lines in one accepted call. All three succeeded on the first attempt. The extra source and tool instructions also affect the result, so this does not isolate the effect of vision.
- The archived Off draft used the v12 text worker. All other stages used v13. Fresh runs use v13 throughout. A background build overlapped part of the experiment and file-cache pressure slowed xhigh. Compare the raw stage times before drawing conclusions. We have not established bitwise parity with the upstream CUDA or MLX implementations.

## Pinned upstream sources

[LookAtMyQuant implementation](https://github.com/ShinMegamiBoson/lookatmyquant/tree/2de6663dd2d704337b6eecae820d210734825814) · [Stock text checkpoint](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB/tree/80a08ecdc5c7cd0e95bac145ce3d8f6a14d69f04) · [MTP](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp/tree/6d3a256b807fabf043e117367d15d43a691690f5) · [Vision](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-vision/tree/36c564cb898919db32160ede13451944d0e1500b)

The model weights are distributed by their respective maintainers. Review the upstream terms before downloading or redistributing them.
