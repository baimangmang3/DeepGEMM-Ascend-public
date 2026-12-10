# 推理模型替换 MegaMoE 指南

适用于已接入原仓 `deep_gemm` 的推理模型。目标是在同一个 Python worker 中用原仓执行 GEMM、Attention、Gate 等算子，用 `deep_gemm_pod` 执行 baimangmang3 的 Ascend MegaMoE。本分支在构建时将现有 `deep_gemm/` 源码映射为 `deep_gemm_pod` 安装包，源码目录保持原样。默认 wheel 同时包含 MegaMHC、MegaMoE 和原有其他算子，并保留设备源码以支持 JIT；也可按下文将已预热的缓存打成精简 wheel。

**性能选路建议**：DeepSeek V4.1 Flash 使用下文指定的 EP64 配置做低延迟 decode 时，每卡 32、64、128、256 行 token 开 URMA V0，每卡 512、1024 行开 URMA V5。其他行数和 prefill 沿用 MTE。模型需在 forward 显式传入选路结果。各档位的条件见[第 4 节](#urma-combine)。

## 1. 将 POD 安装到模型 worker 的 Python 环境

在本分支根目录使用现有 `setup.py` 出包。构建容器需已配置与目标 worker 匹配的 CANN、torch、torch_npu、Ascend TileLang，以及 `setuptools`、`wheel`、`tree-sitter`、`tree-sitter-cpp` 和支持 C++20 `<format>` 的编译器。

```bash
git submodule update --init third-party/deep-jit third-party/magic_enum
source /usr/local/Ascend/cann-9.3.0/set_env.sh
DG_USE_LOCAL_VERSION=0 python setup.py bdist_wheel
python -m pip install --no-deps dist/deep_gemm_pod-*.whl
```

`DG_USE_LOCAL_VERSION=0` 去掉 Git 版本后缀；`--no-deps` 假设环境中已安装匹配的依赖。完整 POD 包仍需要包含 `tilelang.ascend` 的 Ascend TileLang。构建示例中的 CANN 路径按目标环境配置。

从源码目录外验证安装结果：

```bash
python -c 'import deep_gemm_pod; print(deep_gemm_pod.__version__, deep_gemm_pod.__file__)'
```

多机部署将同一份 `deep_gemm_pod-*.whl` 安装到各 EP worker，核对 SHA256 和 Python ABI、torch、torch_npu、CANN 环境；重启 worker 后重新创建 buffer 和捕获执行图。原仓 `deep_gemm` 可继续保留。

### 可选：缓存二进制精简包

先安装本分支的默认 wheel，在目标 NPU/CANN 环境执行需要部署的模型或算子预热，将缓存写入单独目录。例如，`your_model_warmup.py` 是调用方自己的预热入口，需要覆盖实际使用的形状、数据类型、EP 卡数及 LL/通信模式：

```bash
mkdir -p /tmp/pod-cache
DG_JIT_CACHE_DIR=/tmp/pod-cache python your_model_warmup.py
python scripts/build_cached_wheel.py \
  dist/deep_gemm_pod-0.1.6-cp312-cp312-linux_aarch64.whl \
  --cache-dir /tmp/pod-cache --output-dir dist/cached
python -m pip install --no-deps --force-reinstall dist/cached/*-1cached-*.whl
```

打包脚本用输入 wheel 的头文件重新计算缓存哈希，拒绝与该 wheel 不匹配的缓存。精简包保留 Python API、`_C.so`、已编译的 `kernel.o` 和哈希清单；移除包内 `include/`、`csrc/`、`testing/`、TileLang 算子源码及缓存中的 `kernel.asc`。仓库源码不删除。导入仍是 `import deep_gemm_pod`。

精简包只加载自身附带的二进制，不读取用户缓存，也不在缺失时退回 JIT；未覆盖配置会明确报错。它仍使用匹配版本的 CANN、torch、torch_npu；当前 DeepJIT 初始化还会查询 `bisheng`/`ld.lld` 版本，因此尚不是脱离编译工具链的运行包。TileLang 的 `tf32_hc_prenorm_gemm` 使用另一套 JIT，不包含在此精简包中，调用时会明确报错；需要它时使用默认 wheel。

已有单卡样例的缓存只用于验证这种打包方式，不能作为完整模型或多卡配置覆盖的依据。

## 2. 在模型的三个位置切换包名

统一导入一个包，无需别名：

```python
import deep_gemm_pod
```

MegaMHC 使用 `deep_gemm_pod.mega_mhc(...)`。MegaMoE 同步替换下表三个调用点；如果还需要原仓其他算子，可保留 `import deep_gemm` 和相应调用。

| 模型位置 | 原调用 | 替换后的调用 |
| --- | --- | --- |
| 通信 buffer 管理器，包括 base 和各层的 view | `deep_gemm.SymmBuffer(...)` | `deep_gemm_pod.SymmBuffer(...)` |
| 加载权重后的格式转换，包括 routed experts 和 shared expert | `deep_gemm.transform_weights_for_mega_moe(...)` | `deep_gemm_pod.transform_weights_for_mega_moe(...)` |
| 推理 forward 或初始化时保存的函数指针 | `deep_gemm.fp8_fp4_mega_moe` | `deep_gemm_pod.fp8_fp4_mega_moe` |

替换后，三个位置沿用已有的参数和调用顺序。POD 当前的 Ascend 接口为 `mma_type='fp8xfp4'`、`activation='swiglu'`，支持 routed A8W4 和 shared A8W8 的组合。模型中独立的 GPU 或 BF16 MegaMoE 分支继续调用它们原本的后端。[POD 接口实现](../deep_gemm/mega/inference.py)

**接口差异。** 已验证环境的旧 fork 额外提供 `dispatch_phase_trace` 和 `SymmBuffer(dispatch_urma_write=...)`，本包不支持这些扩展，显式传 `None` 或 `False` 仍会报未知关键字。未使用专用功能时移除对应关键字；依赖旧 Dispatch URMA WRITE 的模型需另行迁移。它与本包支持的 Combine URMA 不同。

选定 NPU 后，为 MegaMHC/MegaMoE 调用 `deep_gemm_pod.set_num_sms(32)`；仅设置原仓的运行时值不会配置 POD。JIT 使用包名区分缓存键，`DG_JIT_*` 环境变量仍为进程级默认配置。

**Buffer 必须从分配到消费都属于同一个库。** POD 有自己的原生 `SymmBuffer` 类型和 HCCL 注册标签。已有 EP process group 可以直接传给 POD。若管理器同时缓存原仓和 POD 的 buffer，应按后端分别缓存，POD view 的 `base=` 只能取自 POD。量化应写入当前 POD buffer 的 `x/x_sf`，Gate 应写入同一 buffer 的 `topk_idx/topk_weights`，随后把这个 buffer 传给 POD forward。只换 forward、继续传旧 buffer，会让输入和原生句柄来自不同后端。

## 3. DeepInfer / DeepSeek V4.1 Flash 的具体改点

以下以 DeepInfer `68f0edb` 为例。目录是相对模型仓库根目录的路径。已有派生版本可按符号名定位。

| 文件和符号 | 建议修改 |
| --- | --- |
| `deepinfer/model_executor/parallel_utils/userbuffer.py` 的 `_UserBufferManager.allocate_sym_buffer()` | 在 NPU MegaMoE 分支用 `deep_gemm_pod.SymmBuffer(**spec._asdict(), base=base)` 创建 buffer，并同步调整类型标注。保留现有的 process group、device fence 和容量计算。 |
| `deepinfer/model_executor/models/v4_modules/mlp.py` 的 `_convert_mega_moe_weight()` | 在 NPU 量化权重分支用 `deep_gemm_pod.transform_weights_for_mega_moe((src_l1, src_l1.sf), (src_l2, src_l2.sf))`。现有 `post_load_weights()` 会分别转换路由专家和共享专家，两处都应使用这个分支。 |
| 同一文件中给 `self.mega_moe_func` 赋值的位置 | NPU FP8 激活路径绑定到 `deep_gemm_pod.fp8_fp4_mega_moe`。原有 forward 继续调用 `self.mega_moe_func`，共享专家权重、EPLB 计数、activation clamp 和 decode 的 `low_latency=True` 均可沿用。 |
| 同一文件的激活准备和 Gate 调用 | 从 `self.sym_buffer` 取 POD 的输出视图给量化和 Gate。Gate 算子本身仍可用 `deep_gemm.bf16_mega_gate`。 |

如果一份模型代码同时用于 GPU 和 NPU，把 `import deep_gemm_pod` 放在已有的 `PLATFORM.is_npu` 条件内。如果原模型显式用 `set_num_sms()` 限制 MegaMoE 可用核数，进入和退出对应上下文时也要设置、恢复 POD 自己的值。两套库分别维护运行时状态。[DeepInfer buffer 管理](https://github.com/deepseek-ai/DeepInfer/blob/68f0edb/deepinfer/model_executor/parallel_utils/userbuffer.py) · [DeepInfer 权重准备与 forward](https://github.com/deepseek-ai/DeepInfer/blob/68f0edb/deepinfer/model_executor/models/v4_modules/mlp.py)

<a id="urma-combine"></a>

## 4. 什么时候开启 URMA Combine

**建议在 DeepSeek V4.1 Flash 主模型的低延迟 decode 路径按每卡 token 数开启 URMA。** 适用配置为 8 机 × 8 rank、EP64、hidden size 5120、intermediate size 2304、384 个实际物理路由专家、top‑6、1 个共享专家，路由专家 A8W4、共享专家 A8W8。匹配这套配置时，按下表选择后端。BS 取当前 rank 实际传给 MegaMoE 的 token 行数，即输出张量的 `y.shape[0]`。例如，192 行输入填充到 256 行再调用算子，就按 256 选 V0；直接传 192 行则走 MTE。[固定版本的选路实现](../deep_gemm/mega/pod_union_policy.py)

| 实际场景 | `combine_urma` | 推荐路径与 buffer |
| --- | --- | --- |
| 上述 LL decode，每卡恰好 32、64、128 或 256 行 | `True` | **URMA V0**。普通 POD base，`union_sync=None`。BS256 也用 V0。 |
| 上述 LL decode，每卡恰好 512 或 1024 行 | `True` | **URMA V5**。使用独立 V5 base，传 `union_sync='v5'` 和物理 `union_port_ids`。 |
| 上述 LL decode，其他行数，包括 1、8、16、192、768、2048 | `False` | **MTE**。策略只匹配表中六个离散档位。 |
| Prefill、非低延迟路径，或 EP / 模型配置有差异，例如 EP32、开启冗余专家后物理专家数为 448 | `False` | **MTE**。模型调用端只在符合条件的 decode 步进入本策略。 |

**模型接法。** `deep_gemm_pod.fp8_fp4_mega_moe()` 的 `combine_urma` 默认为 `False`。切换 Python 包名后，还要接入以下两步，URMA 才会实际运行。

1. **初始化时准备通道。** 所有 EP rank 按相同顺序创建需要的 POD base。对会走 V0 或 V5 的每个 base，在执行图捕获前集体调用 `base.prepare_combine_urma(rank_hosts)`。`rank_hosts` 是按 EP rank 排列的主机 ID，V5 的 `union_port_ids` 另取物理 Union 口映射。
2. **每步选择 buffer 和开关。** 在量化和 Gate 写入前调用 `deep_gemm_pod.mega.pod_union_policy.select_pod_union_flash_policy(...)`，传入当步实际行数和模型的物理配置。按返回的 `policy.union_sync` 选 buffer，并在同一次 LL forward 传 `low_latency=True, combine_urma=policy.combine_urma`。图模式按捕获桶选择，所有 EP rank 对同一步使用相同后端。[模型可参考的调用顺序](../tests/test_mega_moe.py)

**如何判断线上收益。** PR19 公布的性能数据来自合入前候选版本，使用 balanced 路由，且没有同轮 MTE 对照。上表给出分支推荐的启用档位。对于 uniform、skew 或线上专家负载偏斜的场景，选路函数也会返回相同档位；是否保留 URMA，建议用真实路由在同一 BS、同一权重、`timer=0` 下比较默认选路和 `force_mte=True` 的端到端 MegaMoE P50/P95/P99。[PR19 性能记录及测量口径](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/19)

如果线上仅有较小的 BS 更适合 MTE，可通过 `DEEP_GEMM_POD_UNION_URMA_MIN_TOKENS` 提高 V0 的启用门槛，默认值为 `32`。例如设为 `256` 后，32、64、128 都走 MTE，256 走 V0，512 和 1024 仍走 V5。要对所有档位做纯 MTE 对照，给策略函数传 `force_mte=True`。[阈值和强制 MTE 的行为](../tests/test_pod_union_flash_policy_cpu.py)

## 5. 本次验证

2026-12-10 在 Linux AArch64、CPython 3.12.16、CANN 9.3.0、torch 2.10.0+cpu、torch_npu 2.10.0.post7、Ascend TileLang 0.1.16 环境中，已从原有 `deep_gemm/` 源码构建 `deep_gemm_pod-0.1.6-cp312-cp312-linux_aarch64.whl`。

构建、隔离安装、独立导入、包内辅助模块导入、与同源原包的两种导入顺序及原生类型/运行状态隔离均通过；原有 21 项 CPU 测试通过。单卡 MegaMHC 的 row/col scale 布局、两包 BF16 GEMM，以及 MegaMoE 的 1/33 tokens、LL/非 LL 对比均通过。两套 MegaMoE buffer 共用同一 HCCL communicator。

构建环境、wheel SHA256、验证脚本及日志随产物保存。未验证整模型、多卡、多机通信及性能。

同日还生成了带 `1cached` 标记的精简验证包，包含 6 个设备二进制。移除算子源码后，在独立安装环境、空用户缓存、禁止编译器执行编译的条件下，单卡 MHC（hidden=4096，1/65 tokens，row/col）、BF16 GEMM，以及 MoE（EP1、4 experts、top-2、hidden=1024、intermediate=512，1/33 tokens，LL/非 LL）与原包结果对比通过。MHC 的未缓存 hidden=5120 配置明确报错；普通 wheel 仍能 JIT 编译并运行该配置。精简包独立导入不依赖原 `deep_gemm` 或 TileLang，且不初始化 NPU；包内容及 RECORD 哈希检查通过。此精简产物仅是单卡样例验证包。
