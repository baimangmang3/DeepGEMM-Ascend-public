# 推理模型替换 MegaMoE 指南

适用于已接入原仓 `deep_gemm` 的推理模型。目标是在同一个 Python worker 中用原仓执行 GEMM、Attention、Gate 等算子，用 `deep_gemm_pod` 执行 baimangmang3 的 Ascend MegaMoE。交付分支为 `develop/deepGemmPod`，提交为 `bd340e8`，基于已合入 PR19 的 `develop/main` 提交 `aaca970`。[交付分支](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/develop/deepGemmPod) · [固定版本](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/bd340e82bbcd1d01e72269ceef5973d0f6ee7947) · [PR19](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/19)

**性能选路建议**：DeepSeek V4.1 Flash 使用下文指定的 EP64 配置做低延迟 decode 时，每卡 32、64、128、256 行 token 开 URMA V0，每卡 512、1024 行开 URMA V5。其他行数和 prefill 沿用 MTE。模型需在 forward 显式传入选路结果。各档位的条件见[第 4 节](#urma-combine)。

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

替换后，三个位置沿用已有的参数和调用顺序。POD 当前的 Ascend 接口为 `mma_type='fp8xfp4'`、`activation='swiglu'`，支持 routed A8W4 和 shared A8W8 的组合。模型中独立的 GPU 或 BF16 MegaMoE 分支继续调用它们原本的后端。[POD 接口实现](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/bd340e82bbcd1d01e72269ceef5973d0f6ee7947/deep_gemm_pod/mega/inference.py)

**Buffer 必须从分配到消费都属于同一个库。** POD 有自己的原生 `SymmBuffer` 类型和 HCCL 注册标签。已有 EP process group 可以直接传给 POD。若管理器同时缓存原仓和 POD 的 buffer，应按后端分别缓存，POD view 的 `base=` 只能取自 POD。量化应写入当前 POD buffer 的 `x/x_sf`，Gate 应写入同一 buffer 的 `topk_idx/topk_weights`，随后把这个 buffer 传给 POD forward。只换 forward、继续传旧 buffer，会让输入和原生句柄来自不同后端。

## 3. DeepInfer / DeepSeek V4.1 Flash 的具体改点

以下以 DeepInfer `68f0edb` 为例。目录是相对模型仓库根目录的路径。已有派生版本可按符号名定位。

| 文件和符号 | 建议修改 |
| --- | --- |
| `deepinfer/model_executor/parallel_utils/userbuffer.py` 的 `_UserBufferManager.allocate_sym_buffer()` | 在 NPU MegaMoE 分支用 `moe.SymmBuffer(**spec._asdict(), base=base)` 创建 buffer，并同步调整类型标注。保留现有的 process group、device fence 和容量计算。 |
| `deepinfer/model_executor/models/v4_modules/mlp.py` 的 `_convert_mega_moe_weight()` | 在 NPU 量化权重分支用 `moe.transform_weights_for_mega_moe((src_l1, src_l1.sf), (src_l2, src_l2.sf))`。现有 `post_load_weights()` 会分别转换路由专家和共享专家，两处都应使用这个分支。 |
| 同一文件中给 `self.mega_moe_func` 赋值的位置 | NPU FP8 激活路径绑定到 `moe.fp8_fp4_mega_moe`。原有 forward 继续调用 `self.mega_moe_func`，共享专家权重、EPLB 计数、activation clamp 和 decode 的 `low_latency=True` 均可沿用。 |
| 同一文件的激活准备和 Gate 调用 | 从 `self.sym_buffer` 取 POD 的输出视图给量化和 Gate。Gate 算子本身仍可用 `deep_gemm.bf16_mega_gate`。 |

如果一份模型代码同时用于 GPU 和 NPU，把 `import deep_gemm_pod as moe` 放在已有的 `PLATFORM.is_npu` 条件内。如果原模型显式用 `set_num_sms()` 限制 MegaMoE 可用核数，进入和退出对应上下文时也要设置、恢复 POD 自己的值。两套库分别维护运行时状态。[DeepInfer buffer 管理](https://github.com/deepseek-ai/DeepInfer/blob/68f0edb/deepinfer/model_executor/parallel_utils/userbuffer.py) · [DeepInfer 权重准备与 forward](https://github.com/deepseek-ai/DeepInfer/blob/68f0edb/deepinfer/model_executor/models/v4_modules/mlp.py)

<a id="urma-combine"></a>

## 4. 什么时候开启 URMA Combine

**建议在 DeepSeek V4.1 Flash 主模型的低延迟 decode 路径按每卡 token 数开启 URMA。** 适用配置为 8 机 × 8 rank、EP64、hidden size 5120、intermediate size 2304、384 个实际物理路由专家、top‑6、1 个共享专家，路由专家 A8W4、共享专家 A8W8。匹配这套配置时，按下表选择后端。BS 取当前 rank 实际传给 MegaMoE 的 token 行数，即输出张量的 `y.shape[0]`。例如，192 行输入填充到 256 行再调用算子，就按 256 选 V0；直接传 192 行则走 MTE。[固定版本的选路实现](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/bd340e82bbcd1d01e72269ceef5973d0f6ee7947/deep_gemm_pod/mega/pod_union_policy.py)

| 实际场景 | `combine_urma` | 推荐路径与 buffer |
| --- | --- | --- |
| 上述 LL decode，每卡恰好 32、64、128 或 256 行 | `True` | **URMA V0**。普通 POD base，`union_sync=None`。BS256 也用 V0。 |
| 上述 LL decode，每卡恰好 512 或 1024 行 | `True` | **URMA V5**。使用独立 V5 base，传 `union_sync='v5'` 和物理 `union_port_ids`。 |
| 上述 LL decode，其他行数，包括 1、8、16、192、768、2048 | `False` | **MTE**。策略只匹配表中六个离散档位。 |
| Prefill、非低延迟路径，或 EP / 模型配置有差异，例如 EP32、开启冗余专家后物理专家数为 448 | `False` | **MTE**。模型调用端只在符合条件的 decode 步进入本策略。 |

**模型接法。** `moe.fp8_fp4_mega_moe()` 的 `combine_urma` 默认为 `False`。切换 Python 包名后，还要接入以下两步，URMA 才会实际运行。

1. **初始化时准备通道。** 所有 EP rank 按相同顺序创建需要的 POD base。对会走 V0 或 V5 的每个 base，在执行图捕获前集体调用 `base.prepare_combine_urma(rank_hosts)`。`rank_hosts` 是按 EP rank 排列的主机 ID，V5 的 `union_port_ids` 另取物理 Union 口映射。
2. **每步选择 buffer 和开关。** 在量化和 Gate 写入前调用 `deep_gemm_pod.mega.pod_union_policy.select_pod_union_flash_policy(...)`，传入当步实际行数和模型的物理配置。按返回的 `policy.union_sync` 选 buffer，并在同一次 LL forward 传 `low_latency=True, combine_urma=policy.combine_urma`。图模式按捕获桶选择，所有 EP rank 对同一步使用相同后端。[模型可参考的调用顺序](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/bd340e82bbcd1d01e72269ceef5973d0f6ee7947/tests/test_mega_moe.py)

**如何判断线上收益。** PR19 公布的性能数据来自合入前候选版本，使用 balanced 路由，且没有同轮 MTE 对照。上表给出分支推荐的启用档位。对于 uniform、skew 或线上专家负载偏斜的场景，选路函数也会返回相同档位；是否保留 URMA，建议用真实路由在同一 BS、同一权重、`timer=0` 下比较默认选路和 `force_mte=True` 的端到端 MegaMoE P50/P95/P99。[PR19 性能记录及测量口径](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/19)

如果线上仅有较小的 BS 更适合 MTE，可通过 `DEEP_GEMM_POD_UNION_URMA_MIN_TOKENS` 提高 V0 的启用门槛，默认值为 `32`。例如设为 `256` 后，32、64、128 都走 MTE，256 走 V0，512 和 1024 仍走 V5。要对所有档位做纯 MTE 对照，给策略函数传 `force_mte=True`。[阈值和强制 MTE 的行为](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/bd340e82bbcd1d01e72269ceef5973d0f6ee7947/tests/test_pod_union_flash_policy_cpu.py)
