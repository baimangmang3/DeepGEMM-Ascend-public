# 推理模型替换 MegaMoE 指南

**EP64 低延迟 decode 的所有 BS 均固定使用 URMA V0 Combine。** 小 BS、非标准行数和大桶都用同一套配置。直接使用本分支 `develop/36core-compat` 构建的 wheel 时，在模型里用 `import deep_gemm as moe`，然后按[第 4 节](#urma-combine)创建 buffer、建链和调用。 需要本分支的 36 核启动时，使用本分支构建的 wheel。

如果模型同时需要原仓 `deep_gemm` 执行 GEMM、Attention、Gate 等算子，第 1 至 3 节介绍独立 POD 包的安装和接入。此时以 `import deep_gemm_pod as moe` 使用第 4 节的同一套 V0 配置。双包部署的 POD 交付分支为 `develop/deepGemmPod`，提交为 `bd340e8`，基于已合入 PR19 的 `develop/main` 提交 `aaca970`。[交付分支](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/develop/deepGemmPod) · [固定版本](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/bd340e82bbcd1d01e72269ceef5973d0f6ee7947) · [PR19](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/19)

## 1. 将 POD 安装到模型 worker 的 Python 环境

保留当前模型环境里的原仓 `deep_gemm`。在已加载模型所用 CANN、torch 和 torch_npu 的构建容器中，使用与 worker 相同的 Python 执行以下命令。这里假设模型镜像已有构建依赖，包括支持 C++20 的编译器、`tree-sitter` 和 `tree-sitter-cpp`。

```bash
git clone -b develop/deepGemmPod https://github.com/baimangmang3/DeepGEMM-Ascend-public.git DeepGEMM-Ascend-POD
cd DeepGEMM-Ascend-POD
git checkout --detach bd340e82bbcd1d01e72269ceef5973d0f6ee7947
git submodule update --init --recursive
python -m pip install --no-build-isolation --no-deps .
```

多机部署时，可在上述目录用 `python -m pip wheel --no-build-isolation --no-deps . -w dist` 构建一次，将同一份 `deep_gemm_pod-*.whl` 安装到每个 EP worker 的模型镜像。各节点使用匹配的 Python ABI、torch、torch_npu 和 CANN 环境。发布模型代码后重新启动 worker，由新进程创建 buffer 和捕获执行图。

## 2. 在模型的三个位置切换包名

**专用 MegaMoE 模块**如果只使用 MegaMoE 的接口，改一行导入即可，原有函数调用可以原样使用。

```diff
-import deep_gemm
+import deep_gemm_pod as deep_gemm
```

**混合算子模块**应保留两个名字。只把下表列出的调用切到 `moe`，原仓的普通 GEMM、Attention、`bf16_mega_gate` 等调用继续使用 `deep_gemm`。

```python
import deep_gemm
import deep_gemm_pod as moe
```

| 模型位置 | 原调用 | 替换后的调用 |
| --- | --- | --- |
| 通信 buffer 管理器，包括 base 和各层的 view | `deep_gemm.SymmBuffer(...)` | `moe.SymmBuffer(...)` |
| 加载权重后的格式转换，包括 routed experts 和 shared expert | `deep_gemm.transform_weights_for_mega_moe(...)` | `moe.transform_weights_for_mega_moe(...)` |
| 推理 forward 或初始化时保存的函数指针 | `deep_gemm.fp8_fp4_mega_moe` | `moe.fp8_fp4_mega_moe` |

替换后按第 4 节配置 buffer 和 decode forward。POD 当前的 Ascend 接口为 `mma_type='fp8xfp4'`、`activation='swiglu'`，支持 routed A8W4 和 shared A8W8 的组合。模型中独立的 GPU 或 BF16 MegaMoE 分支继续调用它们原本的后端。[POD 接口实现](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/bd340e82bbcd1d01e72269ceef5973d0f6ee7947/deep_gemm_pod/mega/inference.py)

**Buffer 必须从分配到消费都属于同一个库。** POD 有自己的原生 `SymmBuffer` 类型和 HCCL 注册标签。已有 EP process group 可以直接传给 POD。若管理器同时缓存原仓和 POD 的 buffer，应按后端分别缓存，POD view 的 `base=` 只能取自 POD。量化应写入当前 POD buffer 的 `x/x_sf`，Gate 应写入同一 buffer 的 `topk_idx/topk_weights`，随后把这个 buffer 传给 POD forward。只换 forward、继续传旧 buffer，会让输入和原生句柄来自不同后端。

## 3. DeepInfer / DeepSeek V4.1 Flash 的具体改点

以下以 DeepInfer `68f0edb` 为例。目录是相对模型仓库根目录的路径。已有派生版本可按符号名定位。

| 文件和符号 | 建议修改 |
| --- | --- |
| `deepinfer/model_executor/parallel_utils/userbuffer.py` 的 `_UserBufferManager.allocate_sym_buffer()` | 在 NPU MegaMoE 分支用 `moe.SymmBuffer(**spec._asdict(), base=base)` 创建 buffer，并同步调整类型标注。保留现有的 process group、device fence 和容量计算。 |
| `deepinfer/model_executor/models/v4_modules/mlp.py` 的 `_convert_mega_moe_weight()` | 在 NPU 量化权重分支用 `moe.transform_weights_for_mega_moe((src_l1, src_l1.sf), (src_l2, src_l2.sf))`。现有 `post_load_weights()` 会分别转换路由专家和共享专家，两处都应使用这个分支。 |
| 同一文件中给 `self.mega_moe_func` 赋值的位置 | NPU FP8 激活路径绑定到 `moe.fp8_fp4_mega_moe`。原有 forward 继续调用 `self.mega_moe_func`，共享专家权重、EPLB 计数、activation clamp 和 decode 的 `low_latency=True` 均可沿用；每次 decode forward 还需显式传入 `combine_urma=True`。 |
| 同一文件的激活准备和 Gate 调用 | 从 `self.sym_buffer` 取 POD 的输出视图给量化和 Gate。Gate 算子本身仍可用 `deep_gemm.bf16_mega_gate`。 |

如果一份模型代码同时用于 GPU 和 NPU，把 `import deep_gemm_pod as moe` 放在已有的 `PLATFORM.is_npu` 条件内。如果原模型显式用 `set_num_sms()` 限制 MegaMoE 可用核数，进入和退出对应上下文时也要设置、恢复 POD 自己的值。两套库分别维护运行时状态。[DeepInfer buffer 管理](https://github.com/deepseek-ai/DeepInfer/blob/68f0edb/deepinfer/model_executor/parallel_utils/userbuffer.py) · [DeepInfer 权重准备与 forward](https://github.com/deepseek-ai/DeepInfer/blob/68f0edb/deepinfer/model_executor/models/v4_modules/mlp.py)

<a id="urma-combine"></a>

## 4. 所有 BS 的低延迟 decode 固定使用 URMA V0

适用场景为 DeepSeek V4.1 Flash、8 机 × 8 rank 的 EP64 低延迟 decode。BS 按每个 rank 实际传入算子的 token 行数计算。所有受支持的行数均走 V0，例如 1、8、16、32、64、128、192、256、512、768 和 1024。填充后也按相同配置运行。低延迟接口要求每个 rank 最多 4096 行、同一 token 的 top-k 专家互异。

**初始化和捕图。** 创建普通布局的根 buffer，将 `union_sync` 和 `union_port_ids` 都设为 `None`。下面的 `rank_hosts` 假设同一主机的 8 个 EP rank 连续编号；其他排列请按 EP rank 顺序填写真实主机 ID。所有 rank 按相同顺序，在捕图前为每个独立根 buffer 建链一次。供各层或捕获桶复用的 view 应通过 `base=base` 继承这个根 buffer 的布局和通道。

```python
base = moe.SymmBuffer(
    group, 384, max_tokens_per_rank, 6, 5120, 2304,
    num_shared_experts=1, union_sync=None, union_port_ids=None,
)
rank_hosts = [rank // 8 for rank in range(group.size())]
base.prepare_combine_urma(rank_hosts)
```

**每次前向。** 将量化结果和 Gate 输出写入本次使用的 buffer，示例直接使用 `base`。每个 rank 在 eager 和图捕获时均显式传入以下两个开关。移除模型侧按 BS 选择 buffer 或通信方式的分支，包括 V5 大桶、MTE 回退以及自动选路的 token 阈值。

```python
moe.fp8_fp4_mega_moe(
    y, routed_w1, routed_w2, base, shared_w1, shared_w2,
    low_latency=True, combine_urma=True,
)
```

这里固定的是低延迟 decode 的 Combine 通信方式。Prefill 的非低延迟调用沿用其原有配置。[本分支 Python 接口](../deep_gemm/mega/inference.py)
