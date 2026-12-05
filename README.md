# DeepGEMM Ascend

DeepGEMM Ascend is a port of DeepGEMM to the HUAWEI Ascend platform. It is fully API-compatible with DeepGEMM and supports BF16, FP8, FP4 GEMM, MQA logits, and MegaMoE. On Ascend platforms, users can simply install the package and use the same APIs and development workflow as DeepGEMM on other supported platforms.

DeepGEMM Ascend provides a lightweight abstraction over the Ascend MAD (matrix multiply-add) primitives, hiding much of the complexity associated with fractal layouts, alignment constraints, address calculations, and verbose low-level parameters. This enables GEMM kernels to remain both concise and efficient. DeepGEMM Ascend makes extensive use of Ascend-specific optimization techniques, such as sparse data loading and coroutine-based pipelining, to approach the performance limits of the Ascend hardware. These implementations can also serve as references for extreme performance optimization on the Ascend platform.

Despite its lightweight codebase, DeepGEMM Ascend can achieve peak hardware performance across a wide range of matrix shapes.

DeepGEMM Ascend 是华为昇腾平台上的 DeepGEMM 实现。它完全兼容 DeepGEMM 的 API，支持 BF16、FP8、FP4 GEMM、MQA logits 和 MegaMoE 算子。DeepGEMM Ascend 和 DeepGEMM 使用相同的包名，用户只需安装当前包，即可沿用其他平台上 DeepGEMM 的 API 和开发流程。

DeepGEMM Ascend 对昇腾平台的矩阵乘加原语（MAD）提供了一个轻量的抽象，能够隐藏分形矩阵布局、对齐约束、地址计算、参数转换等细节，让 GEMM kernel 的实现保持简洁高效。DeepGEMM Ascend 广泛采用昇腾平台特有的优化技术，包括稀疏数据加载、基于协程的流水线等，以接近硬件的性能极限。这些实现也可以作为昇腾平台极致性能优化的参考。

DeepGEMM Ascend 代码轻量，并且在多种矩阵形状上能达到硬件极限性能。

## News

- 2026.11.26: New release with latest features, optimizations, and fixes. Please see [#35](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/35) for more details.
- 2026.09.30: Initial release of DeepGEMM Ascend, with support for Ascend 950 devices. The kernels are designed to achieve near-peak hardware performance.

## Quick Start

### Requirements

- HUAWEI Ascend NPU (developed and validated on the Ascend 950 series)
- CANN 9.3.0 toolkit providing `bin/bisheng`, `bin/ld.lld`, with `aclnnGemmSyrk` headers and library installed
- Torch NPU package `torch_npu`
- Python 3.10 or higher
- Compilers and standard libraries with C++20 `<format>` support
- `tilelang`, used by the HC prenorm kernel (declared as a package dependency)
- `tree-sitter` and `tree-sitter-cpp`, used to generate Python type stubs when building from source

### Development

```bash
# Submodule must be cloned
git clone --recursive https://github.com/deepseek-ai/DeepGEMM-Ascend.git
cd DeepGEMM-Ascend

# Link some essential includes and build the C++ extension
cat develop.sh
./develop.sh
```

### Installation

```bash
pip install . --no-build-isolation
```

## Interfaces

### Kernel Interface

Please refer to [DeepGEMM's interfaces](https://github.com/deepseek-ai/DeepGEMM#interfaces) for the kernel APIs.

> [!NOTE]
> The scaling factor format on Ascend differs from NVIDIA's: each pair of UE8M0 scaling factors along the K dimension is packed into an `int16`, and the packed values are stored in MN-major order for optimal hardware efficiency.

Dense BF16, FP8, FP4 and mixed FP8×FP4 GEMMs accept `c` with shape `[M, N]` or `[1, N]`
and the same dtype as `d`. Full C uses atomic add. A contiguous `[1, N]` bias is loaded
and added in the AIV epilogue before the output cast.
The `bf16_gemm_nn` and `fp8_fp4_gemm_nn` interfaces take `A[M, K]` and `B[K, N]`:

```python
deep_gemm.bf16_gemm_nn(a, b, c=bias, d=d)
```

### Utilities

The library provides some utility functions besides the above kernels:

- `deep_gemm.set_num_sms` / `get_num_sms`: set/get the number of AI cores the kernels may use
- `deep_gemm.set_npu_arch` / `get_npu_arch`: override/query the `dav-*` NPU architecture used for JIT compilation, `0` queries the device
- `deep_gemm.set_mk_alignment_for_contiguous_layout` / `get_mk_alignment_for_contiguous_layout`: set/get the group-level M/K alignment for contiguous layout
- `deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout`: get the theoretical minimum M/K alignment
- `deep_gemm.use_deterministic_algorithms` / `get_deterministic_algorithms`: enable/disable deterministic algorithms
- `deep_gemm.transform_sf_into_required_layout`: transform scaling factors into the required layout
- `deep_gemm.transform_k_grouped_sf_into_required_layout`: transform K-grouped scaling factors into the required layout
- `deep_gemm.get_paged_mqa_logits_metadata`: build the scheduling metadata for the paged MQA kernels
- `deep_gemm.aclnn_fp8_fp4_gemm_{nt, nn, tn, tt}` and `deep_gemm.aclnn_bf16_gemm_{nt, nn, tn, tt}`: ACLNN reference GEMMs used to cross-check the kernels in tests
- `deep_gemm.batched_syrk` and `deep_gemm.batched_symm`: ACLNN wrappers computing `D = A @ A.mT` and `D = A @ B` (symmetric `A`), respectively; support 2D and batched 3D tensors.

### Environment Variables

Ascend home path is given by `ASCEND_HOME_PATH` or `ASCEND_TOOLKIT_HOME`.

Each `DG_JIT_*` variable falls back to the corresponding global `DJ_JIT_*` variable when unset, and is snapshotted when the JIT runtime is first created.

- General
    - `DG_JIT_DEBUG`: `0` or `1`, enable JIT debugging features, including compiler commands, load-time reporting, and the selected config per shape; `0` by default
    - `DG_PRINT_CONFIGS`: `0` or `1`, print the selected config for each shape, `0` by default
- JIT cache
    - `DG_JIT_CACHE_DIR`: string, cache directory (or a `:`-separated list of directories) for compiled kernels; lookup searches all paths front-to-back (first hit wins) and a cache miss compiles into the first path, `$HOME/.dj` by default
- Compiler output and artifacts
    - `DG_JIT_PRINT_COMPILER_COMMAND`: `0` or `1`, print compiler and disassembler commands, `0` by default
    - `DG_JIT_PRINT_LOAD_TIME`: `0` or `1`, print kernel load time, `0` by default
    - `DG_JIT_KERNEL_DEBUG_INFO`: `0` or `1`, add Bisheng kernel debug information, `0` by default
- Debugging
    - `DG_JIT_LAUNCH_TIMEOUT`: integer, Ascend kernel launch timeout in seconds; `300` by default, `0` disables it
    - `ASCEND_LAUNCH_BLOCKING`: synchronize the device after every launch, turning asynchronous launch errors into in-line failures

## Performance

Measured on Ascend 950DT (CANN 9.20) using `bench_msprof` with cold L2. Shapes and cases follow the DeepGEMM test suite and cover inference and training workloads of the DeepSeek model series; see `tests/` for reproduction.

### Dense GEMM

Dense GEMM reaches up to **99.8%** of the hardware limit across types:

| Type | M | N | K | Latency (us) | Computation (TFLOPS) | Hardware limit (TFLOPS) | Utilization (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP4×FP4 | 4096 | 7168 | 16384 | 565.6 | 1701 | 1730 | 98.3 |
| FP8×FP4 | 4096 | 7168 | 16384 | 1117.8 | 861 | 865 | 99.5 |
| FP8×FP8 | 4096 | 7168 | 16384 | 1117.6 | 861 | 865 | 99.5 |
| BF16×BF16 | 4096 | 7168 | 16384 | 2229.9 | 431 | 432 | 99.8 |

FP8 GEMM for inference:

| M | N | K | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 128 | 2112 | 7168 | 15.0 | 258 | 1205 |
| 128 | 576 | 7168 | 10.1 | 105 | 564 |
| 128 | 24576 | 1536 | 20.6 | 468 | 2068 |
| 128 | 32768 | 512 | 10.4 | 415 | 1829 |
| 128 | 7168 | 16384 | 54.8 | 549 | 2456 |
| 128 | 4096 | 7168 | 19.0 | 397 | 1797 |
| 128 | 7168 | 2048 | 10.1 | 373 | 1670 |
| 4096 | 2112 | 7168 | 156.9 | 790 | 319 |
| 4096 | 576 | 7168 | 54.6 | 619 | 689 |
| 4096 | 24576 | 1536 | 362.2 | 854 | 137 |
| 4096 | 32768 | 512 | 164.3 | 837 | 129 |
| 4096 | 7168 | 16384 | 1117.6 | 861 | 186 |
| 4096 | 4096 | 7168 | 282.9 | 850 | 234 |
| 4096 | 7168 | 2048 | 143.4 | 838 | 181 |

### M-Grouped GEMM

Grouped GEMM for DeepSeek MoE experts (FP8×FP4, BF16 output). `#Groups` is the number of experts, and `M per group` the average tokens each receives.

| #Groups | M per group | N | K | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | 8192 | 6144 | 7168 | 3722.4 | 818 | 104 |
| 4 | 8192 | 7168 | 3072 | 1778.0 | 856 | 98 |
| 4 | 8192 | 4096 | 4096 | 1356.1 | 855 | 148 |
| 4 | 8192 | 4096 | 2048 | 680.6 | 852 | 148 |
| 8 | 4096 | 6144 | 7168 | 3689.4 | 831 | 136 |
| 8 | 4096 | 7168 | 3072 | 1778.9 | 862 | 130 |
| 8 | 4096 | 4096 | 4096 | 1356.5 | 861 | 180 |
| 8 | 4096 | 4096 | 2048 | 681.0 | 858 | 179 |

### MQA Logits

MQA scoring for the DeepSeek Lightning Indexer. The kernel is FIX-pipe bound rather than compute bound, saturating the FIX pipe at 99% utilization.

| Type | Format | #Q Tokens | #K Tokens | #Heads | Dim | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Prefill | FP8 | 4096 | 8192 | 32 | 128 | 302.6 | 681 | 283 |
| Prefill | FP4 | 4096 | 8192 | 32 | 128 | 277.4 | 743 | 277 |
| Decode | FP8 | 256 | 8192 | 32 | 128 | 150.9 | 565 | 2006 |
| Decode | FP4 | 256 | 8192 | 32 | 128 | 124.2 | 708 | 1349 |

### MegaMoE

Mega MoE fuses EP dispatch, two grouped GEMMs, SwiGLU, and combine. Benchmarked over EP8 with top-k=6 (each token routed to 6 experts) and one shared expert; all values are averaged across 8 ranks.

| #Experts | Hidden | Intermediate | Tokens | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) | Communication bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 96 | 5120 | 2304 | 64 | 138.7 | 228.5 | 1850.0 | 37.5 |
| 96 | 5120 | 2304 | 256 | 225.5 | 562.5 | 1257.4 | 91.6 |
| 96 | 7168 | 3072 | 64 | 222.2 | 266.4 | 2136.9 | 32.8 |
| 96 | 7168 | 3072 | 256 | 359.2 | 659.2 | 1425.4 | 80.5 |
| 384 | 5120 | 2304 | 4096 | 2567.7 | 790.3 | 567.5 | 128.8 |
| 384 | 5120 | 2304 | 16384 | 9768.6 | 831.0 | 325.0 | 135.2 |
| 384 | 7168 | 3072 | 4096 | 4600.7 | 823.4 | 531.3 | 100.6 |
| 384 | 7168 | 3072 | 16384 | 17904.2 | 846.3 | 269.3 | 103.3 |

#### 在主节点一键测真实 EP64 MegaMoE

在第一台机器 `141.61.54.180` 上启动。其余七台按脚本中的 IP 顺序分配节点 rank。
每台使用 8 张卡，节点间使用兼容的 CPU 架构、Python、PyTorch 和 CANN 环境。多机运行只需在主节点拉取要测的分支。主节点通过 SSH 非交互登录其余节点，结束后通过 SCP 收集结果。首次连接会将主机密钥写入当前用户的 `known_hosts`。
启动器取主节点当前 Git 提交，在 `<repo>/.megamoe-runs/code/` 下准备只包含已提交源码和本次使用的 `_C` 扩展的运行副本。首次用主节点的开发环境编译扩展，按需初始化 DeepJIT 和 magic_enum 子模块。仅修改测试脚本时复用扩展。远端需对相同绝对路径有写权限，可直接通过 SSH 接收运行副本，无需 GitHub 访问或切换自己的工作分支。同一版本再次运行会命中缓存。
每次归档里的 `code_sync.json` 记录提交和各节点的 `source`、`synced` 或 `cached` 状态。`package.log` 保存主节点打包和编译日志。
默认走 LL，使用 FP8 激活、FP4 路由专家权重、一个 FP8 共享专家、384 个路由专家、Top-6、H=5120、I=2304、clamp=10。
默认输入按专家严格均衡，每 rank 的 token 数依次为 32、64、128、256、512、1024。`--routing uniform` 可改用随机路由。

默认启用 EP64 Flash 选型。运行含 V5 的档位时，用 `--union-port-order` 提供按 `--hosts` 顺序排列的 8 个实际物理端口 ID。`--combine-policy mte` 运行全互拉 MTE 基线。启动器逐 rank 校验每档的路径和跨机写回行数，回执保存为 `rankNNNN_combine.json`。

在希望归档结果的目录运行。`${PORT_ORDER[@]}` 来自本次部署拓扑。

```bash
python3 /path/to/DeepGEMM-Ascend/scripts/run_megamoe_ep64.py --timer 0 --union-port-order "${PORT_ORDER[@]}"
python3 /path/to/DeepGEMM-Ascend/scripts/run_megamoe_ep64.py --timer 1 --union-port-order "${PORT_ORDER[@]}"
python3 /path/to/DeepGEMM-Ascend/scripts/run_megamoe_ep64.py --timer 0 --combine-policy mte
```

在 `.180` 上可用 `bash scripts/pull_and_run_megamoe_ep64.sh` 传入同样的参数，先快进更新当前分支再运行。主仓 HTTPS 拉取、子模块初始化和补取提交默认使用 HTTP 代理 `http://141.1.171.5:55667`。可用 `MEGAMOE_GIT_PROXY` 指定其他代理，设为空字符串可直连。代理仅在执行 Git 的子进程中生效。

各节点的非交互 shell 若需加载 CANN/Python，追加 `--env-file /absolute/path/to/env.sh`。
该文件在每台机器上分别 source。`--hosts` 可覆盖节点列表，第一项为当前主节点及 rendezvous 地址。`--port` 可覆盖默认端口 8361。

- `--timer 0` 使用无算子内打点的特化。每个 case 预热 10 次，msprof 正式采 30 次。预热前执行 AllReduce，正式每轮按清 L2、NPU sleep、单元素 FP32 AllReduce、MegaMoE 的顺序执行。每个 rank 的 `*_msprof.csv` 保留 30 个按设备时间排序的 kernel 主记录，含迭代编号、task ID、起止时间和耗时。`rank_max_percentiles.csv` 先按每轮取最慢 rank，再对 30 个值计算 P50/P95/P99（线性插值）。
- `--timer 1` 每个 BS 先做 AllReduce，再用同一输入、同一 timer-on 算子预热 10 轮。随后清零计时器缓冲区，做 AllReduce，执行第 11 轮，仅导出该轮所有 rank 的原始 cycle CSV 和 trace JSON。
- 每次启动在主节点当前目录按本地时间（月日时分，24 小时制）创建归档。例如 8 月 3 日 06:05 开启打点会生成 `megamoe_ep64_timer1_08030605`，同一分钟再次启动同一模式会生成 `megamoe_ep64_timer1_run2_08030605`。目录内含参数、每节点日志及 `nodeNN/caseNNN_bs*_shared1/rankNNNN_*`。远端节点的副本保存在 checkout 下的 `.megamoe-runs/<本次目录名>/nodeNN`。启动器在收齐并检查全部结果后返回成功。

#### 单机 EP8：采集 Flash EP64 算量模拟的设备侧 timer

设备源码基于官方 `main` 的 `fd5d22d`，未带批量反量化与 UB 交错优化。
对照时两版都用 timer v4。从各自分支在隔离环境重新编译、安装 DeepGEMM，保证 Python、C++ 扩展和 JIT 头文件版本一致。
真实 EP64 共 384 个 routed experts，每 rank 6 个。这里用实际 EP8、48 个 routed experts 保持每 rank 6 个，
H5120 / I2304 / TopK6；exact balanced 路由下每专家收 BS 条。`shared=1` 是 Flash 配置，`shared=0` 只是附加对照。
这是单机算量模拟，不是 EP64 通信、拓扑或端到端实测。用 8 张健康独占卡；两版各用独立 JIT 缓存和输出目录。

```bash
git submodule update --init --recursive
python -m pip install . --no-build-isolation

export DG_JIT_CACHE_DIR=/absolute/version-specific/jit
export TRACE_ROOT=/absolute/version-specific/traces
mkdir "$TRACE_ROOT"  # 当前 run 新目录，不覆盖原采集
COMMON=(--num-processes 8 --hidden 5120 --intermediate-hidden 2304 --num-experts 48 --num-topk 6
        --num-shared-experts 1 0 --activation-clamp 10 --routing balanced --low-latency 1
        --skip-baseline --skip-correctness --skip-prof)
# 可先用 --num-shared-experts 1 --num-tokens 32 在另一个输出目录做烟测。
python tests/test_mega_moe.py "${COMMON[@]}" --num-tokens 32 64 94 128 256 512 1024 \
  --timer-dir "$TRACE_ROOT/regular"
python tests/test_mega_moe.py "${COMMON[@]}" --num-tokens 4096 --timer-dir "$TRACE_ROOT/bs4096"
```

4096 单独启动，避免将常规组的注册容量从 1024 拉大到 4096。4096 是强制 low-latency 的边界；两版使用相同模式，
覆盖优化版的 UB 双槽交错路径。`--timer-dir` 每个 case 预热 10 轮 timer-on forward，再导出第 11 轮的流水。
每个 case 每 rank 各有一份 `rank0000_timer.json` / `rank0000_timer.csv`（以 rank 为文件名）；CSV 保留原始 cycle，
跨 rank 时钟**没有对齐**。GMM 的 ISSUE 不等于 FIX 完成，不能用它推算硬件忙时或 timer 开销。

自己的脚本可以直接传 `timer=`：

```python
from deep_gemm.mega.timer import allocate_timer, export_trace

timer = allocate_timer(y.device)
deep_gemm.fp8_fp4_mega_moe(y, l1_weights, l2_weights, sym_buffer, timer=timer)
export_trace(timer.cpu().numpy(), "traces/my_run", rank=global_rank)
```

每次采集使用新 buffer 或在同一 stream 中先清零；在 kernel 完成前不要释放或复用。单 rank 的设备 buffer 约 217 MiB；每个逻辑核、每类动态事件上限 8192 条，超限会报错，不输出截断结果。默认 `timer=None`，JIT 使用关闭打点的特化。

`*_ISSUE` 标的是 Scalar 发出指令的区间，不是 DMA、向量或 FIX 完成。GMM1/GMM2 的 ISSUE 从首块输入就绪后开始（若有原生 Scalar 等待），到发布 issued 计数为止；共享专家的 GMM、SwiGLU 和 GMM2 等待单独命名。AIV0 权重预处理在低延时模式按 tile 记，流式模式按会让出执行权的 K block 记。`AIV_METADATA` 包含原生 metadata 完成等待；没有把它当成单独的 AllGather 带宽测量。v4 使用独立的 raw 格式，解码 v2/v3 raw 时需要对应版本的解析器。

v4 记录 AIV1 调度轮询和组切换排空，并记录最终归约的轮询区间。轮询区间可包含发射或搬运阶段，查看 JSON 中的瞬时标记及其 duration_us 或 CSV 中的起止 cycle。Dispatch wait/issue/sync 与 routed GMM1 issue 每类事件每核的前 256 条带有 routed_tile，Dispatch issue 另外记录 dispatch_rows。

需要测打点开销时，用相同的配置分别跑有无 --profile-timer 的两轮。--profile-timer 让每次 fused profiling 都开启 v4；--timer-dir 单独启用时仅采集流水。

### EP64 Flash policy for POD Union

For the Flash shape (H5120, I2304, 384 routed experts, top-k 6 and one shared expert), create the workspace using the same active per-rank batch size on every rank. Supply host IDs in process-group rank order and physical port IDs for V5. Each mapping assigns a distinct ID to each consecutive block of eight ranks. Fused launches use the workspace strategy by default.

| Tokens per rank | Dispatch | Combine |
| --- | --- | --- |
| 32, 64 | Full exchange | MTE |
| 128, 256 | Full exchange | URMA |
| 512, 1024 | V5 two-group schedule | URMA |
| Other sizes | Full exchange | MTE |

V5 enables delayed Combine when both source groups fill whole M-blocks and the results fit in the existing GMM2 ring. Otherwise it uses its fixed M-block schedule.

```python
sym_buffer, _ = deep_gemm.create_pod_union_flash_buffer(
    group, num_tokens, union_port_ids=rank_union_ports, rank_hosts=rank_hosts,
)
# Fill sym_buffer.x, sym_buffer.x_sf, sym_buffer.topk_idx and sym_buffer.topk_weights.
deep_gemm.fp8_fp4_mega_moe(
    y, l1_weights, l2_weights, sym_buffer,
    shared_l1_weights=shared_l1_weights,
    shared_l2_weights=shared_l2_weights,
)
```

All ranks must construct and use these buffers in the same order. Reuse a buffer for the same per-rank batch size. The existing `SymmBuffer` API continues to default to MTE. To select a phased mode explicitly, pass `union_port_ids` and `union_sync` to `SymmBuffer` and prepare the URMA channels before launching with `combine_urma=True`.

### HC Prenorm GEMM

Prenorm GEMM for the DeepSeek mHC (Manifold-Constrained Hyper-Connections) module, which nearly saturates the HBM write bandwidth.

| M | N | K | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 13 | 24 | 28672 | 6.7 | 3 | 519 |
| 137 | 24 | 28672 | 9.6 | 20 | 1110 |
| 512 | 24 | 28672 | 15.4 | 46 | 2082 |
| 4096 | 24 | 28672 | 72.7 | 78 | 3276 |
| 8192 | 24 | 28672 | 136.7 | 82 | 3463 |

## Contributors

* Project Leads: Kexing Zhou, Zhean Xu, Chenggang Zhao
* GEMM Kernels: Kexing Zhou, Zhean Xu, Yunfan Xiao, Yuhao Meng
* MQA Logits: Anyi Xu, Zhean Xu, Kaifeng Chen
* mHC Kernel: Yuxuan Zhou, Chenggang Zhao, Ruifan Xu, Huanqi Cao, Chenhao Xu
* MegaMoE: Zhean Xu
* SF Layout Kernels: Guanglin Li
* Infrastructure: Kexing Zhou, Kuai Yu

## Acknowledgements

DeepGEMM-Ascend follows the design of the upstream [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) project, which is inspired by [CUTLASS](https://github.com/nvidia/cutlass). The JIT runtime is provided by [DeepJIT](https://github.com/deepseek-ai/DeepJIT). The mHC kernel is backed by [Tilelang](https://github.com/tile-ai/tilelang). We sincerely thank the developers of these projects for their contributions, and gratefully acknowledge Huawei for its technical support and engineering expertise throughout the development of DeepGEMM-Ascend.

## License

This code repository is released under the [MIT License](LICENSE).

## Citation

If you use DeepGEMM-Ascend in your work, please cite:

```bibtex
@misc{deepgemm_ascend2026,
  title     = {DeepGEMM-Ascend: Clean and Efficient BLAS Kernel Library on Ascend NPU},
  author    = {Kexing Zhou and Zhean Xu and Anyi Xu and Chenggang Zhao and
               Yuxuan Zhou and Yunfan Xiao and Guanglin Li and Kaifeng Chen and Yuhao Meng and
               Huanqi Cao and Ruifan Xu and Chenhao Xu and Kuai Yu},
  year      = {2026},
  publisher = {GitHub},
  url       = {https://github.com/deepseek-ai/DeepGEMM-Ascend}
}
```
