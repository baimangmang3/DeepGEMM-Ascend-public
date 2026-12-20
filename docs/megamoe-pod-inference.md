# 推理模型替换 MegaMoE 指南

本指南对应 [baimangmang3/DeepGEMM-Ascend-public 的 `develop/main` 分支](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/develop/main)。正式构建使用该分支，不再使用历史集成分支 `develop/integrate-pr46-pr36` 或旧的 `develop/deepGemmPod`。

适用于已接入原仓 `deep_gemm` 的推理模型。目标是在同一个 Python worker 中用原仓执行 GEMM、Attention、Gate 等算子，用 `deep_gemm_pod` 执行 baimangmang3 的 Ascend MegaMoE。本分支只在打包时将现有 `deep_gemm/` 源码映射为 `deep_gemm_pod`，并在构建目录中筛选 MegaMHC、MegaMoE 及其依赖。仓库源码和原有接口保持完整。

**接入速查**　[选择 LL/HT 与工作区容量](#urma-combine) · [切换精度和 BS](#mixed-memory) · [五种场景的完整代码和启动命令](#examples)

<a id="pod-install"></a>

## 1. 将 POD 安装到模型 worker 的 Python 环境

从 `develop/main` 检出源码后，在仓库根目录使用 `setup.py` 出包。构建容器需已配置与目标 worker 匹配的 CANN、torch、torch_npu，以及 `setuptools`、`wheel`、`tree-sitter`、`tree-sitter-cpp` 和支持 C++20 `<format>` 的编译器。

```bash
set -e
git clone --branch develop/main --single-branch \
    https://github.com/baimangmang3/DeepGEMM-Ascend-public.git
cd DeepGEMM-Ascend-public
git rev-parse HEAD  # 记录本次 wheel 对应的源码提交

git submodule update --init --recursive -- third-party/deep-jit third-party/magic_enum
source "${CANN_ENV_FILE:-/usr/local/Ascend/cann/set_env.sh}"
wheel_dir="$(mktemp -d)"
DG_USE_LOCAL_VERSION=0 python setup.py bdist_wheel --dist-dir "$wheel_dir" &&
    python -m pip install --no-deps --force-reinstall "$wheel_dir"/deep_gemm_pod-*.whl
```

默认 CANN 脚本路径与仓库八机用例一致。其他安装路径可提前设置 `CANN_ENV_FILE`。构建使用当前 Python 和已加载的 CANN 环境。独立输出目录只包含本次 wheel。将该 wheel 复制到其他 worker 后，用各自的 Python 执行同一条安装命令，将路径换为该文件的实际路径。`--force-reinstall` 可更新同版本的旧 POD 包；`--no-deps` 沿用现有 torch 和 torch_npu。

此 wheel 保持 `deep_gemm_pod` 包名，只提供 MegaMHC、MegaMoE，以及所需的 buffer、权重转换、运行时配置、通信和计时辅助功能。包内保留这两个算子的 JIT 头文件及其传递依赖；不再复制整个 `csrc/`、其他算子的头文件、`testing/`、TileLang 实现和无关 Python 模块，也不再依赖 TileLang。仓库中的其他算子源码仍保留。

POD 的设备 kernel 使用 `deep_gemm_pod` 命名空间。profiling 导出的 C++ 符号名包含 `deep_gemm_pod`，解码后分别为 `deep_gemm_pod::mega_mhc::mega_mhc_kernel<...>` 和 `deep_gemm_pod::mega_moe::mega_moe_impl<...>`。

两个算子仍按实际调用进行 JIT 编译，运行环境需要匹配的 CANN 编译工具链。这次只精简 wheel 的源码范围，无需预先指定模型参数、缓存目录或输入 wheel。其他算子（例如 `bf16_gemm_nt`、`bf16_mega_gate` 和 attention）不由此包提供，模型中相关调用继续使用原 `deep_gemm` 包。

从源码目录外验证安装结果：

```bash
python -c 'import deep_gemm_pod; print(deep_gemm_pod.__version__, deep_gemm_pod.__file__)'
```

多机部署将同一份 `deep_gemm_pod-*.whl` 安装到各 EP worker，核对 SHA256 和 Python ABI、torch、torch_npu、CANN 环境；重启 worker 后重新创建 buffer 和捕获执行图。原仓 `deep_gemm` 可继续保留。

## 2. 在模型的三个位置切换包名

仅使用 MegaMHC、MegaMoE 的模块，导入 POD 包：

```python
import deep_gemm_pod
```

同一模块还使用原仓的 GEMM、Attention、Gate 等算子时，分别导入两个包：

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

替换后按第 4、5 节配置 buffer 和 forward。两种精度均保留默认的 `mma_type='fp8xfp4'` 和 `activation='swiglu'`。用 buffer 的 `input_dtype` 准备路由权重，用 forward 的 `y_fp4` 选择路由专家的 A8W4 或 A4W4 路径。共享专家均使用 A8W8。模型中独立的 GPU 或 BF16 MegaMoE 分支继续调用原有后端。[POD 接口实现](../deep_gemm/mega/inference.py)

**接口差异。** 已验证环境的旧 fork 额外提供 `dispatch_phase_trace` 和 `SymmBuffer(dispatch_urma_write=...)`，本包不支持这些扩展，显式传 `None` 或 `False` 仍会报未知关键字。未使用专用功能时移除对应关键字；依赖旧 Dispatch URMA WRITE 的模型需另行迁移。它与本包支持的 Combine URMA 不同。

选定 NPU 后，确保 `deep_gemm_pod.get_num_sms()` 为 32。当前 [MegaMoE 入口](../csrc/apis/mega_moe.hpp)校验该值，设备提供至少 32 核时可调用 `deep_gemm_pod.set_num_sms(32)`。仅设置原仓的运行时值不会配置 POD。JIT 使用包名区分缓存键，`DG_JIT_*` 环境变量仍为进程级默认配置。

**Buffer 必须从分配到消费都属于同一个库。** POD 有自己的原生 `SymmBuffer` 类型。已有 EP process group 可以直接传给 POD。若管理器同时缓存原仓和 POD 的 buffer，应按后端分别缓存，POD view 的 `base=` 只能取自 POD。量化应写入当前 POD buffer 的 `x/x_sf`，Gate 应写入同一 buffer 的 `topk_idx/topk_weights`，随后把这个 buffer 传给 POD forward。只换 forward、继续传旧 buffer，会让输入和原生句柄来自不同后端。

## 3. DeepInfer / DeepSeek V4.1 Flash 的具体改点

以下以 DeepInfer `68f0edb` 为例。目录是相对模型仓库根目录的路径。已有派生版本可按符号名定位。

| 文件和符号 | 建议修改 |
| --- | --- |
| `deepinfer/model_executor/parallel_utils/userbuffer.py` 的 `_UserBufferManager.allocate_sym_buffer()` | 在 NPU MegaMoE 分支用 `deep_gemm_pod.SymmBuffer(**spec._asdict(), base=base)` 创建 buffer，并同步调整类型标注。根 buffer 传入与路由模式相符的 `input_dtype`，view 继承根 buffer 的 dtype。 |
| `deepinfer/model_executor/models/v4_modules/mlp.py` 的 `_convert_mega_moe_weight()` | 在 NPU 量化权重分支用 `buf.transform_weights((src_l1, src_l1.sf), (src_l2, src_l2.sf))`。现有 `post_load_weights()` 会分别转换路由专家和共享专家，两处都应使用这个分支。 |
| 同一文件中给 `self.mega_moe_func` 赋值的位置 | NPU 量化激活路径绑定到 `deep_gemm_pod.fp8_fp4_mega_moe`。原有 forward 继续调用 `self.mega_moe_func`，共享专家权重、EPLB 计数和 activation clamp 均可沿用。按第 4 节设置 `low_latency`。删除旧的 `combine_urma` 关键字。 |
| 同一文件的激活准备和 Gate 调用 | 用 `self.sym_buffer.mhc_outputs(tokens, use_a4=use_mxfp4)` 给 mHC 提供输出位置；将其中的 `y_fp4` 传入 MegaMoE 的同名参数 `y_fp4`，将 Gate 输出写入同一个 buffer。Gate 算子本身仍可用 `deep_gemm.bf16_mega_gate`。 |

如果一份模型代码同时用于 GPU 和 NPU，把 `import deep_gemm_pod` 放在已有的 `PLATFORM.is_npu` 条件内。如果原模型显式用 `set_num_sms()` 限制 MegaMoE 可用核数，进入和退出对应上下文时也要设置、恢复 POD 自己的值。两套库分别维护运行时状态。[DeepInfer buffer 管理](https://github.com/deepseek-ai/DeepInfer/blob/68f0edb/deepinfer/model_executor/parallel_utils/userbuffer.py) · [DeepInfer 权重准备与 forward](https://github.com/deepseek-ai/DeepInfer/blob/68f0edb/deepinfer/model_executor/models/v4_modules/mlp.py)

<a id="urma-combine"></a>

## 4. 选调度模式，设置通信工作区

先确定 EP 进程组、精度和**每卡最大输入行数**，再分配 `SymmBuffer`。下表以 DeepSeek V4.1 Flash 为例。表中容量是部署示例，可以按实际最大桶调整。

| 场景 | 每卡传入行数 | `num_max_tokens_per_rank` | `low_latency` | Combine |
| --- | ---: | ---: | --- | --- |
| EP64 Decode | 1～1024 | 1024 | `True` | LL，URMA V0 |
| EP64 Decode，最大桶为 4096 | 1～4096 | 4096 | `True` | LL，URMA V0 |
| EP8 Prefill | 2048～16384 | 16384 | `False` | HT，MTE |
| EP8 Prefill，单次传入 32K | 32768 | 32768 | `False` | HT，MTE |
| EP4 | 按业务输入 | 覆盖最大桶 | `False` | HT，MTE |

### 4.1 窗口大小怎么选

- **模型侧对称通信工作区**由 `SymmBuffer(..., num_max_tokens_per_rank=C)` 配置。单位是每个 rank 的 token 行数。C 取同一个工作区所有调用中，所有 rank 可能传入的最大行数，包含 padding。若 32K 输入分四次送入，每次每卡最多 8192 行，且没有更大的捕图桶，按 8192 配置即可。无需乘 EP 或 TopK。
- **算子内部的 Combine 完成窗口**由 kernel 管理，当前常量为 16 个 M 块。模型无需传窗口参数。[对称工作区](../csrc/backends/hccl.hpp)由 POD 在 NPU 上单独分配并向 HCCL 注册，调整 `HCCL_BUFFSIZE` 不能扩大 `SymmBuffer` 的行数上限。
- **图捕获桶**决定这张图每次传入的固定行数 T，即 `y.size(0)`。例如有效 35 行，补到 64 行回放，工作区容量为 1024，则 `35 ≤ T=64 ≤ C=1024`。有效行数由推理框架保存。只消费有效输出。
- 同一次调用各 rank 使用一致的 buffer 配置，满足 `EP × C × TopK < 2**24`。还需满足 [C++ 形状检查](../csrc/apis/mega_moe.hpp)和可用显存。输入超过 C 时，在捕图前选更大的工作区或按模型语义分块执行。不要直接改 buffer 的属性。

### 4.2 LL 和 HT 怎么选

LL（Low Latency，低延迟）用于 Decode，HT（High Throughput，高吞吐）适合长序列 Prefill。所有 EP rank 必须按同一顺序执行相同模式和精度，允许各卡传入不同的行数。没有有效请求的 rank 也要参与，不能跳过本层。

| `low_latency` | [当前主线的选择规则](../csrc/jit_kernels/mega_moe.hpp) |
| --- | --- |
| `True` | 强制 LL。EP8/16/32/64，URMA 通道就绪，每卡 T ≤ 4096，同一 token 的有效专家 ID 互异。超限不会自动回退。 |
| `False` | 强制 HT。任何 rank 可能超过 4096 行时，整组使用 HT。EP4 也使用此模式。 |
| 省略或 `None` | 通道就绪且当前传入的根或 view 的 C ≤ 4096 时走 LL，其他情况走 HT。 |

例如，直接传容量 16384 的根并省略参数，Decode 即使只有 32 行也走 HT。容量 2048 的 EP8 Prefill 在通道就绪时省略参数会走 LL。建议按整组的推理阶段显式指定模式。**不要逐卡用本地 BS 判断 LL/HT**。当前 LL 没有按 BS 在 MTE 和 URMA 之间切换的用户开关。

捕图前所有 rank 同序创建根 buffer。EP8/16/32/64 会自动检查拓扑和准备通道。单机 EP8，或各机 rank 数相等且每机 rank 数为 2 的幂的跨机部署，符合当前 [LL 拓扑检查](../deep_gemm/mega/inference.py)。其他拓扑使用 HT。移除旧的 `union_sync`、`union_port_ids`、`combine_urma` 和手动建链步骤。

<a id="mixed-memory"></a>

## 5. 不同精度和 BS 怎样复用内存

| 场景 | 使用方式 |
| --- | --- |
| 同组、同精度，只有 BS 变化 | 复用容量足够的根。按本次 T 重填前 T 行，输出按 T 分配。 |
| 同组、同精度，不同捕图桶或主草模型 | 可在大根上用 `base=` 建 view。根须容纳 view 的工作区、Combine bank 和进度计数。创建时会校验。 |
| 同组、不同精度，逐层或逐次切换 | A8W4 和 A4W4 各建一个根，各自按所需最大容量分配。所有 rank 同步切换相同的精度与对应权重。 |
| 同一次调用不同 rank 使用不同精度 | 不支持。 |
| EP 组不同，或多流、双批可能并发写入 | 为各组和重叠的调用分配独立工作区。同一根及其 view 只能顺序使用。 |

**根 buffer** 是未传 `base` 的 `SymmBuffer`。同一进程组内的 view 继承根的激活类型，不能在 A8W4 根上建 A4W4 view。每个根只计一次 `buf.num_bytes`。以 H=5120、I=2304、384 个路由专家、TopK=6、1 个共享专家为例，EP64 容量 1024 每根约 456 MiB，两根约 912 MiB。EP8 容量 16384 每根约 2964 MiB，两根约 5928 MiB。权重、通信队列和框架占用另计。

注册内存由池保留，`destroy()` 不会立即释放 HBM。捕图和回放期间保持根、view、权重及输入输出地址有效。前一次消费结束后才能覆盖同一片工作区，包含下一次 mHC 和 Gate 的写入。

### 5.1 把 buffer、权重和激活绑定到每层

| 路由精度 | 根的 `input_dtype` | `mhc_outputs` | MegaMoE 的 `y_fp4` |
| --- | --- | --- | --- |
| A8W4 | `torch.float8_e4m3fn` | `use_a4=False` | `None` |
| A4W4 | `torch.int8`，每字节两个 MXFP4 | `use_a4=True` | 打包的 `int8 [T,H/2]` |

A4W4 仍需生成 MXFP8 激活供共享专家使用，MXFP8 和 MXFP4 各有一份独立的 `int16 [T,H/64]` scale。下例中 `raw_routed` 和 `raw_shared` 各为 `((w1, sf1), (w2, sf2))`。两套精度必须从原始权重分别转换。仅切换 `y_fp4` 不会转换权重，错误组合可能通过形状检查。每层精度固定时只需转换该层使用的一套。

```python
import torch
import deep_gemm_pod as pod


def prepare_layer(buf, raw_routed, raw_shared):
    # 加载权重时调用一次，保存到对应层。
    return buf, buf.transform_weights(*raw_routed), buf.transform_weights(*raw_shared)


def forward(layer, y, mhc_args, gate, *, use_ll, activation_clamp=None):
    buf, routed, shared = layer
    rows = y.size(0)
    quant = buf.mhc_outputs(rows, use_a4=(buf.input_dtype == torch.int8))
    # mhc_args 含本层输入、残差、混合参数以及 y_bf16 等输出，排除 quant 中的键。
    pod.mega_mhc(**mhc_args, **quant)
    ids, scores = gate(mhc_args["y_bf16"])  # 模型的 Gate 封装，均为 [rows, TopK]
    buf.topk_idx[:rows].copy_(ids)
    buf.topk_weights[:rows].copy_(scores)
    pod.fp8_fp4_mega_moe(
        y, *routed, buf, *shared, y_fp4=quant["y_fp4"],
        low_latency=use_ll, activation_clamp=activation_clamp,
    )
    return y
```

Gate 输出的专家 ID 为 `int64`，权重为 `float32`。模型有 padding 时，Gate 封装应将无效行的专家 ID 设为 `-1`、权重置零。不要把上轮残留的行带入本轮。旧调用中的 `x_A4=` 改为 `y_fp4=`，buffer 的 `x_A4` 和 `x_A4_sf` 仍是打包激活与 scale 的存储视图。

### 5.2 一个进程组内共用 Prefill 大根和 Decode 小窗口

```python
def phase_buffers(group, dtype):
    spec = dict(group=group, num_experts=384, num_topk=6, hidden=5120,
                intermediate_hidden=2304, num_shared_experts=1)
    prefill = pod.SymmBuffer(**spec, num_max_tokens_per_rank=16384, input_dtype=dtype)
    decode = pod.SymmBuffer(**spec, num_max_tokens_per_rank=1024, base=prefill)
    assert decode.handle is prefill.handle
    return prefill, decode
```

Prefill 调用传大根和 `use_ll=False`，Decode 传小 view 和 `use_ll=True`。使用哪个 view 就通过它准备输入、路由及 forward。若 Prefill 是 EP8、Decode 是 EP64，二者进程组不同，分别建根。

<a id="examples"></a>

## 6. 五个可独立运行的示例

[完整 Python 代码](examples/megamoe_inference.py)包含 HCCL 初始化、权重构造与转换、输入填充、前向和结果检查。示例用合成的已量化输入及路由代替模型的 mHC 和 Gate，真实模型按第 5.1 节写入。运行结果用于检查接入流程，不能用来衡量模型精度或性能。

先按第 1 节安装 wheel，在单机 8 卡的 CANN 环境中从仓库根目录运行。每条命令独立启动一个进程组。

```bash
torchrun --standalone --nproc-per-node=8 docs/examples/megamoe_inference.py decode
torchrun --standalone --nproc-per-node=8 docs/examples/megamoe_inference.py prefill
torchrun --standalone --nproc-per-node=8 docs/examples/megamoe_inference.py mixed
torchrun --standalone --nproc-per-node=8 docs/examples/megamoe_inference.py speculative
torchrun --standalone --nproc-per-node=8 docs/examples/megamoe_inference.py graphs
```

| 入口 | 执行顺序和检查点 |
| --- | --- |
| `decode` | 同一个 1024 行根，依次执行 BS32、各卡 28～35、128、1024、32。整组保持 LL。 |
| `prefill` | 单根 16384 行，依次执行 2048、4096、8192、16384。显式 HT，避免前两档因容量设置误入 LL。 |
| `mixed` | 在同一 EP 组选择两个根，依次执行 A8W4/32 → A4W4/64 → A4W4/128 → A8W4/32 → A4W4/64。分别与同精度首次输出比较。 |
| `speculative` | 主模型 384 专家、TopK=6、容量 1024。草稿模型 256 专家、TopK=4、容量 64。用同精度 view 依次执行主 256 → 草 32 → 草 16 → 主 256，校验主模型两次输出。主草精度不同时按 `mixed` 使用独立根。 |
| `graphs` | 预热并分别捕获 32、64、128 三个桶。调度器给出全组上界 32、35、95、30，依次回放 32、64、128、32 桶。每轮更新固定地址的输入，逐卡只比较有效行与未捕图的结果。 |

捕图示例只捕获 MegaMoE。桶选择在图外完成，示例直接使用已知的全组上界，不在算子前增加集合通信。如果精度或模式也变化，分别按精度、模式和桶预热与捕图。再次回放同一桶会覆盖静态输出，需先消费或复制。

在八机 EP64 上运行混合精度示例时，每台设置本机的 `NODE_RANK`（0～7），使用同一主节点地址和端口，所有机器启动相同场景。

```bash
torchrun --nnodes=8 --nproc-per-node=8 --node-rank="${NODE_RANK}" \
    --master-addr="${MASTER_ADDR}" --master-port="${MASTER_PORT}" \
    docs/examples/megamoe_inference.py mixed
```
