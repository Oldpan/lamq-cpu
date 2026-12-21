# v14 · 在 Intel Xeon 上实测 Qwen4-35B-A3B Stock

[English](README.md) · [测试脚本](bench.mjs) · [原始记录](results/) · [v13 演示](../README.zh-CN.md)

2026 年 12 月 21 日，在同一台 Intel 虚拟机上重新编译并实测 [v13](https://github.com/Oldpan/lamq-cpu/tree/c7273a586b54be00c6828fbf60de235655646563) 和 v14。**v14 的汇总 decode 为 2.97 tok/s，比 v13 低 0.7%。12 次短测均未达到 8 tok/s。** 汇总 prefill 为 10.38 tok/s，提高了 5.0%。短测的原生进程最高 RSS 为 3.121 GiB。

## 同机实测

| 输入 | 输入长度 | v13 prefill | v14 prefill | v13 decode | v14 decode | v13 峰值 GiB | v14 峰值 GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 代码 | 40 | 6.59 | 6.81 | 3.46 | 3.73 | 3.022 | 3.091 |
| 中文解释 | 71 | 6.51 | 7.59 | 2.54 | 2.94 | 3.053 | 3.121 |
| 鹈鹕 SVG | 33 | 5.04 | 7.06 | 3.62 | 4.07 | 2.998 | 3.072 |
| 表格分析 | 249 | 15.35 | 13.86 | 2.66 | 2.04 | 3.076 | 3.068 |
| 汇总 | 1,179 | 9.89 | 10.38 | 3.00 | 2.97 | 3.076 | 3.121 |

速度单位为 tok/s。每个版本共处理 1,179 个输入 token 和 384 个计时的 decode token。v14 的 decode 在 9/12 对测试中更快，单次范围为 1.58–4.73，中位数为 3.50。v13 的范围为 2.21–3.82，中位数为 3.25。MTP 接受数与提议数分别为 v13 的 222/312、v14 的 222/327。两版 CPU steal 中位数分别为 17.2% 和 15.7%。虚拟机负载存在波动，单次差异可能受调度和文件缓存影响。[逐次记录](results/paired.jsonl)

**延长生成**　同一条“使用 svg 画一个鹈鹕骑自行车”提示，各生成 129 个 token，v14 先跑。v13 和 v14 的 128 个 decode token 分别耗时 41.25 秒和 33.83 秒，分别为 3.10 和 3.78 tok/s，峰值 RSS 为 3.072 和 3.148 GiB。这里只比较同长度的生成片段。[延长测试](results/long.jsonl)

**数值回归**　短测和延长测试的生成 token ID、结束标志和输出文本摘要均一致。另用独立构建，在四个输入各 17 个位置比较了主模型的全词表 FP32 分数。每个版本共 16,885,760 个数，按任务计算的字节摘要一致。该检查只覆盖这些样本，没有复测通用准确率或与 BF16 对比。[全词表校验](results/exact.jsonl)

按任务拆开看，代码、中文解释、SVG 的 decode 分别提高了 7.8%、16.0% 和 12.3%，表格分析慢了 23.5%。表格任务用时更长，因此对汇总吞吐的影响也更大。两个版本在全部短测中都接受了 222 个 MTP 提议，v14 多提议了 15 个。

**表格任务的补测**　在相同 v14 引擎上，开启分阶段计时，交替顺序跑两对。固定深度 2 两轮均快于自适应，合计 2.97 对 2.65 tok/s，提高 12.1%。自适应组每次有 10 轮只提议 1 个 token，8 轮提议 2 个。固定组每次提议 2 个，共 15 轮。两种模式的输出一致。样本量较小，这组测试无法单独解释原对照中全部差异。此类输入可试用 `V14_DEPTH=2 LAMQ_ENGINE=v14`。[补测记录](results/depth.jsonl)

**Pi 接入检查**　v14 用真实推理调用了一次本地模拟库存工具，返回符合 JSON Schema 的库存记录。第二轮的 351 个输入 token 中有 290 个从前缀缓存复用。整个测试用了 38.13 秒，语言模型进程的峰值 RSS 为 3.251 GiB。该任务开启了前缀缓存，未计入配对测试。[工具调用记录](results/pi.json)

**测试范围**　四个输入各跑三轮，每次启动独立进程，按任务和轮次交替运行 v13、v14。两版使用同一套 Stock 权重和聊天模板，关闭思考，贪心解码，保留 FP32 KV，前缀缓存命中数为零。文件系统缓存由 Linux 自行管理，没有主动清空，也没有删除慢样本。测试覆盖纯 CPU 单请求文本推理，鹈鹕任务只测 SVG 源码生成。视觉编码、Pi 工具和视频制作均未计时。

- **有效 prefill** 用输入 token 数除以首 token 耗时。计时包含分词、提示词计算、MTP 状态同步和首次输出投影。权重初始化在收到请求前完成，完整进程时间另记为 `process_s`。
- **Decode** 从第二个 token 开始计时。短测每次生成 33 个 token，其中 32 个计入 decode。汇总速度按该阶段总 token 数除以总时间计算。较长的 SVG 测试单列。
- **内存** 按原生语言模型进程的峰值 RSS 统计，单位为 GiB，计入该进程映射且驻留的文件页。Node、未映射的 tmpfs 页面和其他系统文件缓存另占内存。部分页面会重复计入 RSS 和 tmpfs，因此不能直接相加。部署时需要预留高于 3 GiB 的整机内存。
- **环境** 为 Codex Linux 6.18.64 虚拟机，Xeon Platinum 8573C，9 个 vCPU，9.73 GiB 内存，未使用交换空间或 GPU。编译器为 GCC 14.2.0，驱动脚本使用 Node 24.24.0。热权重和 MTP 放在 tmpfs，冷专家、嵌入和 n-gram 大表放在虚拟磁盘。每次进程运行期间从 `/proc/stat` 读取整台虚拟机的 `vm_steal_pct`，记录虚拟 CPU 等待宿主机调度的时间占比，吞吐量按实际经过的时间计算。

## 四处改动

1. **低比特 AVX-512 内核**　2-bit 专家使用 14 位索引，一次查出两个原始 FP32 值，常用查找表从 4 MiB 缩至 128 KiB。4-bit 和部分 3-bit 矩阵使用 16 路 gather 直接读原始的 4,096 项 FP32 表。3-bit 多 token 的短下投影保留旧路径。高频专家的大批量 prefill 使用独立矩阵分块内核。[汇编](../v11/zen4.S) · [分发逻辑](xeon.h)
2. **读盘与计算重叠**　MTP 批量验证期间，后台读取冷专家，已就绪的专家先完成激活、Hadamard 变换和下投影。访问冷专家之前仍会等待数据就绪，最后按原始路由顺序累加。[MoE 层](../v11/layer.hpp)
3. **动态 MTP**　每次请求从深度 2 开始。累计至少 8 个提议后，根据接受率在 1、2、3 之间升降。每个输出都由主模型决定，拒绝时复用 v13 的状态回滚逻辑。[策略](policy.hpp)
4. **计算与读盘线程**　默认 9 个 prefill 线程、8 个绑核的 decode 线程，两个读盘线程在 decode 时共享第 9 个 vCPU。计算线程数和读盘线程位置可以独立设置。[线程调度](../v11/stage.hpp)

[调参记录](results/pilot.jsonl)来自一次代码短测。该轮开启了分阶段计时，当时尚未加入 3/4-bit 直接查表，记录中的 `v14` 对应当前脚本的 `early`。单个读盘线程、固定深度 3、9 个计算线程在这轮都慢于默认设置。最终版本请看同机配对数据。[内核微测](results/kernels.csv)覆盖固定随机种子的矩阵，含默认配置未启用的候选路径，内核加速比无法直接套用到整模型。

## 复现

需要 Linux x86-64、AVX-512F/BW/VL、VBMI、F16C 和支持 MADV_POPULATE_READ 的内核。[Stock 权重](../v4/weights.sh)和 [MTP](../v11/mtp-weights.sh)都锁定了上游版本，并逐个校验文件。两者合计约 20.3 GB。请使用私有可写目录。若 tmpfs 空间不足，可把 HOT 和 MTP 改到磁盘上，并在比较时标注存储差异。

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

只复核已有数据时，无须下载模型。在仓库根目录运行 `EXPECTED_PAIRS=12 node v14/report.mjs v14/results/paired.jsonl`。检查 `long.jsonl` 时将配对数设为 1，`exact.jsonl` 设为 4。精度检查使用额外编译的版本，通过管道对每一个已输出位置的全词表分数连续计算 SHA-256。只保存摘要，检查期间的耗时不进入速度统计。

Pi 默认使用 v13。导出权重路径后，在仓库根目录执行 `(cd v13 && npm ci && LAMQ_ENGINE=v14 npm run test:pi)` 即可切到 v14 跑工具测试。视觉输入仍需按 [v13 文档](../README.zh-CN.md)准备视觉权重。下表为原生 worker 参数，配对脚本会为每个变体固定参数。

| 参数 | 默认 | 可选值 |
|---|---|---|
| `V14_PAIRS` | `1` | `0` 使用原版 2-bit 查找表 |
| `V14_DIRECT` | `1` | `1` 按形状选择，`0` 关闭，`3` 或 `4` 仅指定该位宽，`34` 两者都开 |
| `V14_OVERLAP` | `1` | `0` 先等待冷专家，再完成热专家下投影 |
| `V14_DEPTH` | `auto` | `auto`、`1`、`2`、`3` |
| `V14_READER_CPUS` | `1` | 开启 PIN 和 RESERVE 时使用最后 N 个可用 CPU，`0` 不绑核 |
| `READERS` | `2` | 1–8 个读盘线程 |
| `OMP_NUM_THREADS`、`DECODE_THREADS` | `9`、`8` | 根据可用 CPU 数调整 |
| `V14_PROFILE` | `0` | `1` 向 stderr 打印各阶段耗时和提议深度统计 |
