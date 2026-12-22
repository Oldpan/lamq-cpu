# LAMQ CPU · Qwen4-35B-A3B

**[v16 纯 CPU 性能分析与三档内存实测](v16/README.zh-CN.md)** · [English](v16/README.md) · [复现命令](v16/REPRODUCE.md)

实验版 v16 在测试样例上与 v15 的主模型分数逐位一致。三档中最快一档汇总解码为 5.45 tok/s，低于同机 v15 的 5.66 tok/s。这台 AMD 虚拟机上仍建议日常聊天使用 v15。

**[v15 多轮聊天实测](v15/README.zh-CN.md)** · [English](v15/README.md) · [10 轮对话原始记录](v15/results/)

编译 v15 后设置 `LAMQ_ENGINE=v15`，即可启用普通文本实时推送、已生成回答复用和多会话缓存。v15 对照在 AMD EPYC 虚拟机完成。下面的 Intel 实验使用不同的任务。

**[v14 的 Intel Xeon 实测](v14/README.zh-CN.md)** · [English](v14/README.md) · [原始数据](v14/results/)

v14 分支增加了可选的 CPU 推理引擎和纯文本对照测试。下方鹈鹕视频来自 v13。

[English](README.md) · **简体中文** · [一分钟演示](docs/pelicans.mp4) · [逐阶段计时](v13/recorded/timings.csv)

我们在 Codex 自带的 Linux 虚拟机上，用 **9 个 vCPU、9.73 GiB 可用内存，纯 CPU 跑通了千问 Qwen4-35B-A3B**。我们让它先写 SVG，再看一眼自己画的图，调用工具改一遍。关闭思考时，两轮共耗时 **13 分 22 秒**，合并解码速度 **5.99 tok/s**，语言模型进程的峰值 RSS 为 **3.38 GiB**。

仓库收录了 v13 版引擎、视觉编码器、Pi Agent Core 适配和实测记录。推理用 C++17 和 AVX-512，Node.js 负责套用聊天模板、调用 Pi 和提供本机 API。无需 Python、CUDA 或 GPU。我们使用 **LookAtMyQuant Stock 3.5 + 17.1 GB** 这组权重。3.5 GB 指上游的内存预算，**文本、MTP 和视觉权重合计要下载约 20.44 GB**，依赖和输出文件还需额外空间。

## 先看三档成图

第一轮只给一句话「使用 svg 画一个鹈鹕骑自行车」。第二轮把初稿渲染成 PNG，连同带行号的 SVG 源码交回模型，请它挑出最影响骑行观感的一处问题，调用一次 `edit_svg`，最多替换 8 行。没有按画得好不好重试或挑图。

[![上排是初稿，下排是看图修改后的终稿。由左至右为 Off、High、xhigh。](docs/pelicans.png)](docs/pelicans.png)

**重点看中间那只鹈鹕的脖子。** High 把悬空的头移到了躯干旁。Off 改了身体和腿。xhigh 两轮花了两个多小时，最后只改了一条曲线，把翅膀尖端往车把上搭了一点。

| 档位 | 初稿（秒） | 回看（秒） | 合计（分:秒） | 总生成 token | 解码 tok/s | 语言进程峰值 GiB | 实际修改 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Off | 594.05 | 208.83 | 13:22 | 3,804 | 5.99 | 3.38 | [4 行](v13/recorded/off/review.json) |
| High | 576.02 | 727.87 | 21:43 | 7,051 | 5.86 | 3.53 | [6 行](v13/recorded/high/review.json) |
| xhigh | 2,301.88 | 6,284.83 | 143:06 | 40,514 | 4.80 | 4.58 | [1 行](v13/recorded/xhigh/review.json) |

每档只有一次样本。合计时长取两次 Pi 请求的墙钟时间之和，显示到整秒。解码速度按每次请求扣除首个 token 后的生成量之和，除以各次解码用时之和计算。生成量包含思考与停止标记，视觉 token 计入输入。RSS 只统计语言模型原生进程，整机还要给 Node、独立视觉进程、tmpfs 和文件页缓存留空间。

[下载 60 秒 MP4](https://raw.githubusercontent.com/Oldpan/lamq-cpu/main/docs/pelicans.mp4) · [三档原始数据](v13/recorded/summary.json) · [Off 终稿](v13/recorded/off/final.svg) · [High 终稿](v13/recorded/high/final.svg) · [xhigh 终稿](v13/recorded/xhigh/final.svg)

## 1. 不下载模型，先回放并校验

准备好 Node.js 24 和 npm。只想看结果、研究工具调用或核对每一秒花在哪儿，执行下面几条就够了。

```bash
git clone https://github.com/Oldpan/lamq-cpu.git
cd lamq-cpu/v13
npm ci
npm test
npm run demo
npm run audit
```

在浏览器打开生成的 `recorded/LAMQ-v13-Pelicans.html`，可以切换初稿、终稿和像素差异图。`npm test` 使用模拟工作进程和测试专用模板。`npm run audit` 会重放工具修改、重新渲染 SVG、比对图片摘要并校验可见输出事件。正常情况下三档都会打印 `hashes and events OK`。字体或渲染库差异可能影响像素摘要。

想自己导出三栏同步视频，装好带 libx264 的 FFmpeg 和 Noto Sans CJK SC 字体，在 `v13/` 下执行 `node film.mjs recorded`。视频把各档的生成进度按阶段对齐，时间经过压缩，画面中的计数器保留实测值。

## 2. 在自己的 CPU 上重新推理

**硬件。** 原机是 AMD EPYC 9V74（Zen 4）。需要 Linux x86-64、`MADV_POPULATE_READ`、F16C，以及 AVX-512 F、BW、DQ、VL、VBMI、BF16。请在目标机器编译，当前没有通用标量实现。建议把需要按需读取的专家权重放在本地 SSD。

**软件。** 实测使用 GCC 14、带 libmvec 的 glibc、GNU OpenMP、libjson-c.so.5、PCRE2 8 位开发包、oneDNN 3.6、Bash、GNU coreutils、curl 和 Node.js 24。Debian 环境可参考下列依赖名，Node.js 24 单独准备。

```bash
sudo apt-get install build-essential libjson-c5 libpcre2-dev libdnnl-dev curl
# 导出视频时再安装
sudo apt-get install ffmpeg fonts-noto-cjk
```

**从仓库根目录开始。** 如果还在上一步的 `v13/`，先执行 `cd ..`。先编译，尽早发现指令集或依赖问题。找不到 oneDNN 时，把环境变量 `DNNL` 设为 `libdnnl.so` 的绝对路径。下载脚本已固定上游版本，逐文件校验。后面的推理命令要沿用同一组环境变量。

```bash
bash v13/build.sh
# 如果上一步已经安装过依赖，可跳过下一行。
(cd v13 && npm ci)

export WEIGHTS="$PWD/weights"
export HOT="$WEIGHTS/hot" MTP="$WEIGHTS/mtp" VISION="$WEIGHTS/vision"
bash v4/weights.sh --download
bash v11/mtp-weights.sh --download
bash v13/vision-weights.sh --download
```

示例把所有权重放在 Git 忽略的 `weights/` 目录。原实验把热权重和 MTP 放进 tmpfs，冷专家、输入 embedding 和 n-gram 表留在磁盘。如需复现这种布局，请在下载前把 `HOT` 和 `MTP` 指向空间充足的 tmpfs 私有目录。已有权重可以把三条命令的 `--download` 换成 `--verify`。预填充开 9 个线程，解码开 8 个，另有 2 个读盘线程，共用 9 个 vCPU。

**先跑两个短任务。** Pi 会调用库存工具，查 `GX-42`，预期库位 `C17`、库存 23。视觉测试会用同一句提示词分别询问红圆、蓝方块、重复的蓝方块。记录中三次分别命中 0、0、108 个缓存 token，最后一次复用了全部 108 个输入 token。

```bash
cd v13
npm run test:pi
npm run test:vision
```

**再跑鹈鹕。** 下面都在 `v13/` 下执行。按原机速度，只跑 High 约 22 分钟，完整三档合计接近 3 小时。

```bash
node draft.mjs high
node review.mjs high
# 自动补跑其余档位并生成对照页。
npm run pelicans
node audit.mjs results
# 可选，导出你自己这轮的对照视频。
npm run film
```

单档成图保存在 `results/high/final.svg`，三档对照页在 `results/LAMQ-v13-Pelicans.html`。`npm run pelicans` 会根据 `draft.json` 和 `review.json` 跳过已完成的阶段。需要重跑某档时，先把该档目录移走。`node audit.mjs results` 需要前面的视觉测试和三档成图全部完成。仓库中的原始记录单独放在 `recorded/`，新一轮推理不会覆盖它们。

## 3. 调用本机 API

在设置好权重路径的终端进入 `v13/`，运行 `npm start`。另开一个终端，试一个短问题。

```bash
curl -sS http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"lamq-stock","reasoning_effort":"off","temperature":0,"max_tokens":32,"messages":[{"role":"user","content":"What is 17 + 25? Give only the number."}]}'
```

接口实现了 Chat Completions 的常用子集，仅适合可信的本机单用户环境。每段上下文可传一张内联 PNG 或 JPEG，支持工具调用和 JSON Schema。结构化输出采用生成后校验，失败时最多再纠正一次。需要校验的回答仍会缓冲。[v15 引擎](v15/README.zh-CN.md)在关闭思考的普通文本聊天中实时推送文字。画图实验通过 Pi 直接接收增量文本。

可参考[图片输入](v13/probes.mjs)、[结构化抽取](v13/extract.mjs)、[前缀缓存](v13/cache.mjs)和[工具调用](v13/pi.mjs)。

## 单独测预填充和解码

如果只想比较 MTP 开关对文本速度的影响，回到仓库根目录并保留权重环境变量，用 v11 的纯文本命令行跑下面两组。两组都用 FP32 KV。JSON 里的 `pp` 和 `tg` 分别是预填充、解码的 tok/s，`ttft_s` 是首 token 秒数，`peak` 是进程峰值 GiB，`accepted` 和 `offered` 是 MTP 接受数和提议数。先跑的一组可能预热了系统文件缓存，建议交换顺序再测。这里的速度只覆盖文本推理，应当和 Pi 的两轮任务分开比较。

```bash
bash v11/build.sh
mkdir -p v13/results
for depth in 0 2; do
  ./v11/lamq "Explain how a CPU cache works in three sentences." \
    --kv fp32 --depth "$depth" -n 96 --stats "v13/results/text-$depth.json"
done
```

## 读代码和解读数据

- [专家调度](v11/stage.hpp)按路由结果从本地文件读取冷专家。[Zen 4 汇编](v11/zen4.S)处理低比特矩阵运算。[主工作进程](v13/worker.cpp)将预填充分成最多 512 token 一块，复用一段前缀，保留 FP32 KV，每轮最多验证 2 个 MTP 候选。65,536 token 的总上限包含预留输出。完整模型最长实测到 32K，64K 只做了单层 KV 读写和边界检查。
- [视觉编码器](v13/vit.cpp)对 2.5 bpw 权重逐矩阵展开，用 BF16 输入、FP32 累加，编码完成即退出。缓存命中还会核对[图像位置、网格和特征字节](v13/image-positions.hpp)，防止换图后复用旧状态。
- [Pi](v13/pi-bridge.mjs)第一轮没有参考图。第二轮同时加入宽 512 像素的渲染图、源码和[编辑工具](v13/edit.mjs)。三档都在第一次工具调用完成修改。由于多项条件同时改变，不能把差异全部归因于视觉编码器。
- 存档中 Off 初稿用的是 v12 文本工作进程，其余阶段均为 v13。新下载的仓库全程使用 v13。部分测试与编译同时进行，xhigh 回看期间还遇到了文件页缓存压力。速度差异受这些因素影响。我们没有验证与上游 CUDA、MLX 实现逐位一致。

## 上游实现与固定版本

[LookAtMyQuant 参考实现](https://github.com/ShinMegamiBoson/lookatmyquant/tree/2de6663dd2d704337b6eecae820d210734825814) · [Stock 文本权重](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB/tree/80a08ecdc5c7cd0e95bac145ce3d8f6a14d69f04) · [MTP](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp/tree/6d3a256b807fabf043e117367d15d43a691690f5) · [视觉权重](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-vision/tree/36c564cb898919db32160ede13451944d0e1500b)

模型权重由各自的维护者分发。本仓库只提供代码、校验清单和实验记录。下载或转发权重前请查看上游使用条款。
