# 推理模型接入 MegaMoE 和 MegaMHC

[develop/main](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/develop/main) 的 `deep_gemm_pod` 可以与原仓 `deep_gemm` 在同一个 worker 中使用。MegaMoE、MegaMHC 及配套的权重转换和通信 buffer 使用 POD，GEMM、Attention、Gate 等其他算子继续使用原仓。

<a id="pod-install"></a>

## 1. 选择并安装 wheel

| 使用场景 | 操作 | 设备内核 |
| --- | --- | --- |
| 已拿到 Flash + DSpark 预编译包 | [核对范围](#dspark-profile) → [安装和验证](#dspark-install) → [主草稿接入](#dspark-view) | 从包内加载，缺键报错 |
| 需要重新构建同规格预编译包 | [从源码出包](#dspark-build) | 需要配套补丁和两套 CANN 工具链 |
| 需要其他配置，允许现场编译 | [构建普通 JIT 包](#jit-build) | 按实际调用编译，仍受算子和硬件约束 |

两种 wheel 的导入名都是 `deep_gemm_pod`，安装到同一个 Python 环境会相互替换。核对文件名、SHA256 和包内清单，单看 `0.1.6` 无法区分构建版本。

<a id="dspark-profile"></a>

### 1.1 Flash + DSpark 预编译范围

以下范围对应 `deep_gemm_pod-0.1.6-3torch213dspark-cp312-cp312-linux_aarch64.whl`，基线为 [d488218](https://github.com/baimangmang3/DeepGEMM-Ascend-public/commit/d488218ad678a81497a6422849d03894a1886b1c)。每档 EP 均包含下表三种配置。专家数指整个 EP 组的**物理路由专家总数**，表内数字为每卡专家数。另有 1 个共享专家。

| 模型 | 总专家数 | TopK | EP8 | EP16 | EP32 | EP64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flash 主模型 | 384 | 6 | 48 | 24 | 12 | 6 |
| Flash 主模型 | 448 | 6 | 56 | 28 | 14 | 7 |
| DSpark 草稿模型 | 128 | 3 | 16 | 8 | 4 | 2 |

- **运行环境**为 Linux aarch64、CPython 3.12、`torch 2.13.0+cpu`、`torch_npu 2.13.0.post1`、Ascend950DT_9582、32 核。内置 CANN 9.3.0.P253 和 9.3.0.P257 两套缓存。DeepJIT 用 `bisheng` 和 `ld.lld` 的版本输出生成缓存键，部署时仍需加载匹配的工具链。
- **MegaMoE** 固定 H=5120、I=2304、SwiGLU、BF16 输出，不融合 RMSNorm。路由专家支持 A8W4 和 A4W4，共享专家使用 A8W8。包含 timer0 和 timer1，LL 使用 URMA V0，HT 使用 MTE。LL 的每卡实际行数 ≤32 和 >32 分别有对应内核，通信方式相同。
- **Buffer 容量** `num_max_tokens_per_rank` 只取 1024 或 4096。实际每卡 token 行数可以在容量内变化，捕图时按填充后的行数检查。主模型和 DSpark 均可独立分配。共用时支持的（主容量，草稿容量）为（1024，1024）、（4096，1024）、（4096，4096）。例如 BS=32 时可用容量 1024，直接注册容量 32 会被拒绝。
- **MegaMHC** 覆盖 1～4096 行、`hc_mult=4`、20 次 Sinkhorn 迭代，使用 `buf.mhc_outputs(...)` 的行优先 FP8 或 FP8+FP4 输出，未覆盖额外的 BF16 输出。

<a id="dspark-install"></a>

### 1.2 安装、校验和重启

在每个 worker 的目标 Python 环境中进入交付目录。目录内应有 wheel、`SHA256SUMS` 和 `verify_dspark.py`。同一 EP 组部署同一份文件。

```bash
set -e
source "${CANN_ENV_FILE:-/usr/local/Ascend/cann/set_env.sh}"
sha256sum -c SHA256SUMS
python3 -m pip install --no-index --no-deps --force-reinstall \
    ./deep_gemm_pod-0.1.6-3torch213dspark-cp312-cp312-linux_aarch64.whl
python3 - <<'PY'
import json, pathlib, torch, torch_npu, deep_gemm_pod as pod
p = pathlib.Path(pod.__file__).resolve().parent
m = json.loads((p / "jit_cache.json").read_text())
print(p, m["build"], m["revision"], m["device"], m["cann_profiles"])
print(torch.__version__, torch_npu.__version__, len(m["kernels"]))
PY
```

在有空闲卡的目标环境执行 `python3 verify_dspark.py --device 0`，将 0 换成进程可见的空闲卡号。预期输出包含 `MegaMoE profile complete 384`、`MegaMHC profile complete 8192` 和 `PASS`。脚本校验全部 1256 个内核的摘要，并用当前工具链枚举缓存键，不启动 EP 通信。每套工具链包含 576 个 MegaMoE、50 个 MegaMHC 和 2 个时钟内核。

安装后重启已加载旧扩展的 worker，重新创建 buffer 和捕图。

原发布包在 P253、P257 上均验证过安装、导入及 96 组布局，P257 另通过单卡 dry-run。多机通信、主草稿交替推理精度和尾批退出需要在目标模型上另行验证。

<a id="dspark-build"></a>

### 1.3 从源码重建双工具链预编译包

准备随包交付的 `dspark-build-kit.tar.gz`。其中 `pod-jit-cache.patch` 增加预编译及包内加载能力，`dspark.patch` 增加草稿视图预编译入口和分配前的配置检查。`profile.json`、`build_dspark.py` 和 `verify_dspark.py` 用于枚举配置、打包和校验。**仅执行原仓的 `setup.py bdist_wheel` 会得到普通 JIT 包。** 下列流程从源码重新生成两套缓存，不依赖旧 wheel 或构建机的缓存目录。

> 本指南配套脚本已用发布包的内核校验合包结果，1256 个内核摘要均一致。两套环境从零采集缓存的步骤尚未端到端复测。

使用两个环境都能访问的空目录，下例为 `/workspace/pod-dspark`。两个环境均使用第 1.1 节所列的 Python、torch、torch_npu 和设备。主机编译还需 `setuptools`、`wheel`、`tree-sitter`、`tree-sitter-cpp`、elfutils 开发头文件和支持 C++20 的编译器。可用 `tree-sitter==0.25.2`、`tree-sitter-cpp==0.23.4`。若 HCC 找不到 `elfutils/libdwfl.h`，可将 `elfutils/`、`gelf.h`、`libelf.h`、`dwarf.h` 放入单独的 include 目录并通过 `CPATH` 指定，避免把宿主机整套 glibc 头文件混入 HCC 的 sysroot。

**第一步，在 P253 环境构建一次主机扩展。** 将材料归档放入共享目录，使用干净的源码副本，避免给日常 JIT 构建带入补丁。

```bash
set -e
export JOB=/workspace/pod-dspark
cd "$JOB"
tar -xzf dspark-build-kit.tar.gz
KIT="$JOB/dspark-build-kit"
git clone --branch develop/main --single-branch \
    https://github.com/baimangmang3/DeepGEMM-Ascend-public.git src
cd src
git checkout --detach d488218ad678a81497a6422849d03894a1886b1c
git submodule update --init --recursive -- third-party/deep-jit third-party/magic_enum
for patch in pod-jit-cache.patch dspark.patch; do
    git apply --check "$KIT/$patch"
    git apply "$KIT/$patch"
done
source "${CANN_ENV_FILE:-/usr/local/Ascend/cann/set_env.sh}"
export CC="$ASCEND_HOME_PATH/tools/hcc/bin/aarch64-target-linux-gnu-gcc"
export CXX="$ASCEND_HOME_PATH/tools/hcc/bin/aarch64-target-linux-gnu-g++"
unset DG_JIT_CACHE_DIR DG_JIT_WITH_LINEINFO DG_JIT_KERNEL_DEBUG_INFO
mkdir "$JOB/base"
DG_USE_LOCAL_VERSION=0 DG_SKIP_BUILD=0 MAX_JOBS=2 \
    python3 setup.py bdist_wheel --dist-dir "$JOB/base"
```

**第二步，在 P253 和 P257 环境各执行一次下段命令。** 每次使用同一个 `base/` 下的基础 wheel 和一张空闲卡。第一轮设置 `CANN_VERSION=9.3.0.P253`，第二轮改为 `9.3.0.P257`，同时切换到对应的 CANN 环境。两套产物按版本分目录保存。

```bash
set -e
export JOB=/workspace/pod-dspark
CANN_VERSION=9.3.0.P253  # 在 P257 环境改为 9.3.0.P257
source "${CANN_ENV_FILE:-/usr/local/Ascend/cann/set_env.sh}"
unset DG_JIT_CACHE_DIR DG_JIT_WITH_LINEINFO DG_JIT_KERNEL_DEBUG_INFO
cd "$JOB"
python3 dspark-build-kit/build_dspark.py "$JOB" --collect "$CANN_VERSION" --device 0
```

**第三步，合并两套缓存并交付。** 在任一构建环境执行下列命令，将 `release/` 整个目录复制到各 worker，按[第 1.2 节](#dspark-install)安装。若基础 wheel 的 SHA256 不一致、缓存键重复或缺少内核，打包步骤会报错。

```bash
set -e
cd /workspace/pod-dspark
python3 dspark-build-kit/build_dspark.py "$PWD" --pack
(cd release && sha256sum -c SHA256SUMS)
```

<a id="jit-build"></a>

### 1.4 构建普通 JIT 包

普通 JIT 包使用未应用上述补丁的 `develop/main` 源码。构建容器需已配置与目标 worker 匹配的 CANN、torch、torch_npu，以及 `setuptools`、`wheel`、`tree-sitter`、`tree-sitter-cpp` 和支持 C++20 `<format>` 的编译器。

```bash
set -e
git clone --branch develop/main --single-branch \
    https://github.com/baimangmang3/DeepGEMM-Ascend-public.git
cd DeepGEMM-Ascend-public
git rev-parse HEAD  # 记录本次 wheel 对应的源码提交

git submodule update --init --recursive -- third-party/deep-jit third-party/magic_enum
source "${CANN_ENV_FILE:-/usr/local/Ascend/cann/set_env.sh}"
wheel_dir="$(mktemp -d)"
DG_USE_LOCAL_VERSION=0 DG_SKIP_BUILD=0 python3 setup.py bdist_wheel --dist-dir "$wheel_dir" &&
    python3 -m pip install --no-deps --force-reinstall "$wheel_dir"/deep_gemm_pod-*.whl
```

默认 CANN 脚本路径与仓库八机用例一致。其他安装路径可提前设置 `CANN_ENV_FILE`。构建使用当前 Python 和已加载的 CANN 环境。独立输出目录只包含本次 wheel。将该 wheel 复制到其他 worker 后，用各自的 Python 执行同一条安装命令，将路径换为该文件的实际路径。`--force-reinstall` 可更新同版本的旧 POD 包。`--no-deps` 沿用现有 torch 和 torch_npu。

此 wheel 保持 `deep_gemm_pod` 包名，只提供 MegaMHC、MegaMoE，以及所需的 buffer、权重转换、运行时配置、通信和计时辅助功能。包内保留这两个算子的 JIT 头文件及其传递依赖。构建时会排除 `csrc/`、其他算子的头文件、`testing/`、TileLang 实现和无关 Python 模块，也不再依赖 TileLang。仓库中的其他算子源码仍保留。

POD 的设备 kernel 使用 `deep_gemm_pod` 命名空间。profiling 导出的 C++ 符号名包含 `deep_gemm_pod`，解码后分别为 `deep_gemm_pod::mega_mhc::mega_mhc_kernel<...>` 和 `deep_gemm_pod::mega_moe::mega_moe_impl<...>`。

普通包的两个算子按实际调用进行 JIT 编译，运行环境需要匹配的 CANN 编译工具链。其他算子（例如 `bf16_gemm_nt`、`bf16_mega_gate` 和 attention）不由此包提供，模型中相关调用继续使用原 `deep_gemm` 包。

从源码目录外验证安装结果。

```bash
python3 -c 'import deep_gemm_pod; print(deep_gemm_pod.__version__, deep_gemm_pod.__file__)'
```

多机部署将同一份 `deep_gemm_pod-*.whl` 安装到各 EP worker，核对 SHA256 和 Python ABI、torch、torch_npu、CANN 环境。重启 worker 后重新创建 buffer 和捕获执行图。原仓 `deep_gemm` 可继续保留。

## 2. 在模型的三个位置切换包名

仅使用 MegaMHC、MegaMoE 的模块，导入 POD 包。

```python
import deep_gemm_pod
```

同一模块还使用原仓的 GEMM、Attention、Gate 等算子时，分别导入两个包。

```python
import deep_gemm
import deep_gemm_pod
```

MegaMHC 使用 `deep_gemm_pod.mega_mhc(...)`，MegaMoE 同步替换下表三个调用点。其他算子继续通过 `deep_gemm` 调用。

| 模型位置 | 原调用 | 替换后的调用 |
| --- | --- | --- |
| 通信 buffer 管理器，包括 base 和各层的 view | `deep_gemm.SymmBuffer(...)` | `deep_gemm_pod.SymmBuffer(...)` |
| 加载权重后的格式转换，包括 routed experts 和 shared expert | `deep_gemm.transform_weights_for_mega_moe(...)` | `buf.transform_weights(...)`（`buf` 为 POD buffer） |
| 推理 forward 或初始化时保存的函数指针 | `deep_gemm.fp8_fp4_mega_moe` | `deep_gemm_pod.fp8_fp4_mega_moe` |

替换后按第 4 节配置 buffer 和 decode forward。POD 当前的 Ascend 接口为 `mma_type='fp8xfp4'`、`activation='swiglu'`，通过 buffer 的 `input_dtype` 准备路由权重，通过 forward 的 `y_fp4` 选择 routed A8W4 或 A4W4。两种模式的 shared expert 均使用 A8W8。模型中独立的 GPU 或 BF16 MegaMoE 分支继续调用它们原本的后端。[POD 接口实现](../deep_gemm/mega/inference.py)

**接口差异。** 已验证环境的旧 fork 额外提供 `dispatch_phase_trace` 和 `SymmBuffer(dispatch_urma_write=...)`，本包不支持这些扩展，显式传 `None` 或 `False` 仍会报未知关键字。未使用专用功能时移除对应关键字。依赖旧 Dispatch URMA WRITE 的模型需另行迁移。它与本包支持的 Combine URMA 不同。

选定 NPU 后，使用 Flash + DSpark 预编译包的每个 worker 都调用 `deep_gemm_pod.set_num_sms(32)`。普通包按部署配置设置核数。POD 和原仓各自维护运行时状态。JIT 使用包名区分缓存键，`DG_JIT_*` 环境变量仍为进程级默认配置。

**Buffer 必须从分配到消费都属于同一个库。** POD 有自己的原生 `SymmBuffer` 类型。已有 EP process group 可以直接传给 POD。若管理器同时缓存原仓和 POD 的 buffer，应按后端分别缓存，POD view 的 `base=` 只能取自 POD。量化应写入当前 POD buffer 的 `x/x_sf`，Gate 应写入同一 buffer 的 `topk_idx/topk_weights`，随后把这个 buffer 传给 POD forward。只换 forward、继续传旧 buffer，会让输入和原生句柄来自不同后端。

## 3. DeepInfer / DeepSeek V4.1 Flash 的具体改点

以下以 DeepInfer `68f0edb` 为例。目录是相对模型仓库根目录的路径。已有派生版本可按符号名定位。

| 文件和符号 | 建议修改 |
| --- | --- |
| `deepinfer/model_executor/parallel_utils/userbuffer.py` 的 `_UserBufferManager.allocate_sym_buffer()` | 在 NPU MegaMoE 分支用 `deep_gemm_pod.SymmBuffer(**spec._asdict(), base=base)` 创建 buffer，并同步调整类型标注。根 buffer 传入与路由模式相符的 `input_dtype`，view 继承根 buffer 的 dtype。 |
| `deepinfer/model_executor/models/v4_modules/mlp.py` 的 `_convert_mega_moe_weight()` | 在 NPU 量化权重分支用 `buf.transform_weights((src_l1, src_l1.sf), (src_l2, src_l2.sf))`。现有 `post_load_weights()` 会分别转换路由专家和共享专家，两处都应使用这个分支。 |
| 同一文件中给 `self.mega_moe_func` 赋值的位置 | NPU FP8 激活路径绑定到 `deep_gemm_pod.fp8_fp4_mega_moe`。原有 forward 继续调用 `self.mega_moe_func`，共享专家权重、EPLB 计数、activation clamp 和 decode 的 `low_latency=True` 均可沿用。删除旧的 `combine_urma` 关键字。 |
| 同一文件的激活准备和 Gate 调用 | 用 `self.sym_buffer.mhc_outputs(tokens, use_a4=use_mxfp4)` 给 mHC 提供输出位置。将其中的 `y_fp4` 传入 MegaMoE 的同名参数 `y_fp4`，将 Gate 输出写入同一个 buffer。Gate 算子本身仍可用 `deep_gemm.bf16_mega_gate`。 |

如果一份模型代码同时用于 GPU 和 NPU，把 `import deep_gemm_pod` 放在已有的 `PLATFORM.is_npu` 条件内。如果原模型显式用 `set_num_sms()` 限制 MegaMoE 可用核数，进入和退出对应上下文时也要设置、恢复 POD 自己的值。两套库分别维护运行时状态。[DeepInfer buffer 管理](https://github.com/deepseek-ai/DeepInfer/blob/68f0edb/deepinfer/model_executor/parallel_utils/userbuffer.py) · [DeepInfer 权重准备与 forward](https://github.com/deepseek-ai/DeepInfer/blob/68f0edb/deepinfer/model_executor/models/v4_modules/mlp.py)

<a id="urma-combine"></a>

## 4. 所有 BS 的低延迟 decode 固定使用 URMA V0

本节适用于 DeepSeek V4.1 Flash 的 EP8、16、32、64 低延迟 decode。BS 按每个 rank 实际传入算子的 token 行数计算。所有受支持的行数均走 V0，例如 1、8、16、32、64、128、192、256、512、768 和 1024。填充后也按相同配置运行。低延迟接口要求每个 rank 最多 4096 行、同一 token 的 top-k 专家互异。

**初始化和捕图。** 各 rank 在捕图前按相同顺序创建根 buffer。EP8/16/32/64 的根 buffer 通过进程组收集各 rank 的主机标识，在支持的拓扑上自动准备通道。单机 EP8 和每台 rank 数相等且为 2 的幂的跨机拓扑支持 LL。各层和捕获桶用 `base=base` 创建 view，共享根 buffer 的通道及 Combine bank。迁移旧调用时删除构造参数 `union_sync`、`union_port_ids` 和手动建链步骤。

```python
import torch
import deep_gemm_pod

# 预编译包在选好本地 NPU 后执行。所有 EP rank 使用相同的 use_mxfp4。
deep_gemm_pod.set_num_sms(32)
max_tokens_per_rank = 4096  # 预编译包也支持 1024
dtype = torch.int8 if use_mxfp4 else torch.float8_e4m3fn
base = deep_gemm_pod.SymmBuffer(
    group, 384, max_tokens_per_rank, 6, 5120, 2304,
    num_shared_experts=1, input_dtype=dtype,
)

# 示例使用根 buffer。模型若使用 view，此处和 forward 均使用该模型的 view。
buf = base
routed_w1, routed_w2 = buf.transform_weights(raw_w1, raw_w2)
shared_w1, shared_w2 = buf.transform_weights(raw_shared_w1, raw_shared_w2)
```

**每次前向。** 从对应模型配置读取 `activation_clamp`，未启用截断时传 `None`。将 mHC 和 Gate 的结果写入本次使用的 buffer。所有 rank 在 decode 时传 `low_latency=True`，显式 LL 与自动判定为 LL 的调用都使用 URMA V0。省略 `low_latency` 时，已准备通道且注册容量不超过 4096 行的 buffer 默认进入 LL。同一组按注册容量统一决策，支持范围内不按 BS 或本地专家数切换通信方式。显式 LL 如果拓扑不支持或通道未就绪会报错。Prefill 可传 `low_latency=False` 使用 MTE。

```python
quant = buf.mhc_outputs(tokens, use_a4=use_mxfp4)
deep_gemm_pod.mega_mhc(**mhc_args, **quant)
buf.topk_idx[:tokens].copy_(expert_ids)
buf.topk_weights[:tokens].copy_(routing_weights)
deep_gemm_pod.fp8_fp4_mega_moe(
    y, routed_w1, routed_w2, buf, shared_w1, shared_w2,
    y_fp4=quant["y_fp4"], low_latency=True,
    activation_clamp=activation_clamp,  # 沿用当前模型的配置
)
```

`tokens` 是本 rank 本次调用的输入行数。A8W4 时 `quant["y_fp4"]` 为 `None`。A4W4 时 mHC 同时生成 MXFP8 `[T,H]` 和打包的 MXFP4 `[T,H/2]`，两份激活各有独立的 `int16 [T,H/64]` scale。路由专家读取 MXFP4，共享专家继续读取 MXFP8。模式切换时用对应 dtype 的根 buffer 和从原始权重转换出的权重。

主模型和草稿模型共用工作区时，按[第 5 节](#dspark-view)创建 view。

旧调用中的 `x_A4=` 改为 `y_fp4=`。buffer 上的 `x_A4` 与 `x_A4_sf` 仍是打包激活和 scale 的存储视图。[本分支 Python 接口](../deep_gemm/mega/inference.py)

<a id="dspark-view"></a>

## 5. DSpark 草稿模型复用主模型的 buffer

在 DeepInfer 的 buffer 管理器中，先创建主模型根 buffer，再创建草稿 view。以下示例在各 EP rank 选好本地设备、初始化同一个 `group` 后执行，适用于 EP8、16、32、64。

```python
import torch
import deep_gemm_pod as pod

pod.set_num_sms(32)
use_mxfp4 = False  # A8W4。全组设为 True 切换到 A4W4
dtype = torch.int8 if use_mxfp4 else torch.float8_e4m3fn
main_buf = pod.SymmBuffer(
    group, 384, 4096, 6, 5120, 2304,  # 448 个物理专家时将 384 改成 448
    num_shared_experts=1, input_dtype=dtype,
)
draft_buf = pod.SymmBuffer(
    group, 128, 1024, 3, 5120, 2304,
    num_shared_experts=1, base=main_buf,
)
```

草稿 view 继承主模型的激活类型、通信句柄、进度区和 Combine 双 bank 的位置及跨度。独立分配草稿 buffer 时，去掉 `base=main_buf` 并显式传入 `input_dtype=dtype`。保持根 buffer 存活到所有 view 使用结束。

1. 加载主模型和草稿模型权重时，分别用 `main_buf.transform_weights(...)` 和 `draft_buf.transform_weights(...)` 转换各自的路由和共享专家权重。
2. 按[第 4 节](#urma-combine)执行前向。主模型用 `buf = main_buf`，草稿用 `buf = draft_buf`。共用工作区时串行执行，每次都重新写入当前模型的激活、scale 和 Gate 结果。主模型的路由索引及权重形状为 `[T, 6]`，草稿为 `[T, 3]`。
3. 所有 EP rank 必须按相同顺序调用主模型和草稿模型。DP>1 时，框架应在每个调度步同步 DP 元数据，统一决定是否执行草稿，尤其要覆盖尾批和局部空闲 rank。算子包无法替未进入算子的 rank 完成调度同步。

### 常见问题

| 现象 | 排查方法 |
| --- | --- |
| 包版本为 0.1.6，但找不到 `jit_cache.json` | 先打印 `deep_gemm_pod.__file__`，确认 worker 的解释器和安装路径。按第 1.2 节重装带 `3torch213dspark` 标识的 wheel，重启进程。 |
| `Unsupported precompiled MegaMoE buffer` | 按错误中的 EP、专家数、TopK、容量和根布局逐项对照第 1.1 节。检查是否误把实际 BS 当成注册容量，或先分配了草稿再创建主模型。 |
| `POD precompiled cache miss` | 核对 `jit_cache.json`、工具链版本、设备架构、模型参数、输出类型及 JIT 编译选项。用同一环境运行 `verify_dspark.py`。超出清单时需重新预编译，或使用支持该配置的普通 JIT 包。 |
| 主草稿交替时结果异常或尾批等待 | 先检查 view 的根对象、激活类型、权重和路由是否匹配，再对齐各 rank 的前向顺序与 DP 调度决定。单卡 dry-run 不验证这些跨 rank 行为。 |
