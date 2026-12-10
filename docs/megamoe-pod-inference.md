# DeepInfer 整网接入 MegaMoE

本指南适用于 `develop/ll-urma-v0`，以 DeepSeek V4.1 Flash 的 NPU W4A8 路径为例。**decode 时各 EP rank 传 `low_latency=True` 即可**。根 buffer 在初始化时按进程组拓扑准备通信通道，所有进入 LL 的 batch 均使用 URMA V0 Combine，包括 BS 512、1024 和各 rank 实际 BS 不同的情况。

## 1. 将 POD 安装到模型 worker 的 Python 环境

在本分支根目录使用现有 `setup.py` 出包。构建容器需已配置与目标 worker 匹配的 CANN、torch、torch_npu，以及 `setuptools`、`wheel`、`tree-sitter`、`tree-sitter-cpp` 和支持 C++20 `<format>` 的编译器。

```bash
git switch develop/ll-urma-v0
git submodule update --init third-party/deep-jit third-party/magic_enum
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
DG_USE_LOCAL_VERSION=0 python setup.py bdist_wheel
python -m pip install --no-deps dist/deep_gemm_pod-*.whl
```

`DG_USE_LOCAL_VERSION=0` 去掉 Git 版本后缀；`--no-deps` 假设环境中已安装匹配的依赖。构建示例中的 CANN 路径按目标环境配置。

此 wheel 保持 `deep_gemm_pod` 包名，只提供 MegaMHC、MegaMoE，以及所需的 buffer、权重转换、运行时配置、通信和计时辅助功能。包内保留这两个算子的 JIT 头文件及其传递依赖；不再复制整个 `csrc/`、其他算子的头文件、`testing/`、TileLang 实现和无关 Python 模块，也不再依赖 TileLang。仓库中的其他算子源码仍保留。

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
| 加载权重后的格式转换，包括 routed experts 和 shared expert | `deep_gemm.transform_weights_for_mega_moe(...)` | `deep_gemm_pod.transform_weights_for_mega_moe(...)` |
| 推理 forward 或初始化时保存的函数指针 | `deep_gemm.fp8_fp4_mega_moe` | `deep_gemm_pod.fp8_fp4_mega_moe` |

替换后按第 4 节配置 buffer 和 decode forward。POD 当前的 Ascend 接口为 `mma_type='fp8xfp4'`、`activation='swiglu'`，支持 routed A8W4 和 shared A8W8 的组合。模型中独立的 GPU 或 BF16 MegaMoE 分支继续调用它们原本的后端。[POD 接口实现](../deep_gemm/mega/inference.py)

**接口差异。** 已验证环境的旧 fork 额外提供 `dispatch_phase_trace` 和 `SymmBuffer(dispatch_urma_write=...)`，本包不支持这些扩展，显式传 `None` 或 `False` 仍会报未知关键字。未使用专用功能时移除对应关键字；依赖旧 Dispatch URMA WRITE 的模型需另行迁移。它与本包支持的 Combine URMA 不同。

选定 NPU 后，如果模型显式配置核数，调用 `deep_gemm_pod.set_num_sms(num_sms)`，其中 `num_sms` 沿用模型或部署环境的实际配置；仅设置原仓的运行时值不会配置 POD。JIT 使用包名区分缓存键，`DG_JIT_*` 环境变量仍为进程级默认配置。

**Buffer 必须从分配到消费都属于同一个库。** POD 有自己的原生 `SymmBuffer` 类型。已有 EP process group 可以直接传给 POD。若管理器同时缓存原仓和 POD 的 buffer，应按后端分别缓存，POD view 的 `base=` 只能取自 POD。量化应写入当前 POD buffer 的 `x/x_sf`，Gate 应写入同一 buffer 的 `topk_idx/topk_weights`，随后把这个 buffer 传给 POD forward。只换 forward、继续传旧 buffer，会让输入和原生句柄来自不同后端。

## 3. 对接 DeepInfer 的三个位置

以下符号已按 DeepInfer `f894829` 核对。在 NPU 量化路径将下列调用切到 POD。Gate、GEMM 和 Attention 继续使用原仓 `deep_gemm`。

| DeepInfer 位置 | 接入方式 |
| --- | --- |
| `deepinfer/model_executor/parallel_utils/userbuffer.py` 的 `_UserBufferManager.allocate_sym_buffer()` | 保留模型已有的 EP group、容量计算和 buffer 缓存，在捕图前由所有 rank 按相同顺序用 `deep_gemm_pod.SymmBuffer` 创建根 buffer。各层和捕图桶通过 `base=base` 创建 view，复用根 buffer 的通道。 |
| `deepinfer/model_executor/models/v4_modules/mlp.py` 的 `_convert_mega_moe_weight()` | 在 NPU 量化分支中，对 routed 和 shared 权重分别调用 `deep_gemm_pod.transform_weights_for_mega_moe((src_l1, src_l1.sf), (src_l2, src_l2.sf))`，沿用模型已有的权重缓存。 |
| 同一文件的 `mega_moe_forward()` | 将 NPU FP8 激活路径的 `self.mega_moe_func` 绑定到 `deep_gemm_pod.fp8_fp4_mega_moe`。量化结果写入本次 view 的 `x/x_sf`，Gate 将物理专家 ID 和路由权重写入同一 view 的 `topk_idx/topk_weights`，再将这个 view 传给 forward。保留 shared 权重、EPLB 计数和模型的激活参数。 |

## 4. EP64 初始化与 decode 示例

<a id="urma-combine"></a>

下面以 8 机 × 8 卡、384 个路由专家、每卡额外部署 1 个冗余专家为例。传给 `num_experts` 的是**全 EP 组的物理路由专家槽位数**，此例为 `64 × 7 = 448`；若每卡只有 6 个原始专家，则传 384。共享专家由 `num_shared_experts` 单独指定。实际接入时使用模型的 EPLB 映射和 buffer 管理器提供的容量。

```python
import deep_gemm_pod as moe

# 初始化阶段。max_tokens_per_rank 应覆盖最大的捕图桶。
base = moe.SymmBuffer(
    group=ep_group, num_experts=448, num_max_tokens_per_rank=max_tokens_per_rank,
    num_topk=6, hidden=5120, intermediate_hidden=2304, num_shared_experts=1,
)
```

业务 fork 若曾按 BS 设置 `combine_urma`、`union_sync` 或 `union_port_ids`，请移除这些参数和手工调用 `prepare_combine_urma(rank_hosts)` 的初始化代码。根 buffer 会识别实际主机分布。这里的 EP64 部署要求每台主机承载相同数量的 EP rank。

```python
# decode forward。sym_buffer 是量化和 Gate 本次实际写入的 base 或 view。
moe.fp8_fp4_mega_moe(
    out, routed_w1, routed_w2, sym_buffer,
    shared_l1_weights=shared_w1, shared_l2_weights=shared_w2,
    cumulative_local_expert_recv_stats=expert_count,
    activation="swiglu", activation_clamp=swiglu_clamp_value,
    low_latency=True,
)
```

| 调用方式 | Combine 行为 |
| --- | --- |
| `low_latency=True` | 在支持的 EP8/16/32/64 拓扑上固定使用 URMA V0。每个 rank 的算子输入最多 4096 行（含 padding），同一有效 token 的 top-k 专家互异。各 rank 可有不同的行数，须传相同的 LL 设置。 |
| `low_latency=False` | 显式走非 LL，使用 MTE。要固定 prefill 的通信行为时可用此设置。 |
| 省略 `low_latency` 或传 `None` | 由算子按注册容量、专家配置和可用通道选择模式；选中 LL 时走 V0，选中非 LL 时走 MTE。若业务要求大桶 decode 一律走 V0，应显式传 `True`。 |

## 5. 32 核与 36 核设备

MegaMoE 和 MegaMHC 均要求运行时可用 AI 核数 **≥32**，两个 kernel 都固定启动 **32 核**。36 核设备可以直接使用同一份 wheel，无需为这两个算子调用 `set_num_sms(32)`。若模型已有控核上下文，应确保在这两个算子执行期间可用核数至少为 32。[MegaMoE 接口](../deep_gemm/mega/inference.py) · [MegaMoE 启动实现](../csrc/jit_kernels/mega_moe.hpp) · [MegaMHC 启动实现](../csrc/jit_kernels/mega_mhc.hpp)
