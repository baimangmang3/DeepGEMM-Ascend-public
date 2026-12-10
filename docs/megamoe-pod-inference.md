# 推理模型适配 MegaMoE：EP64 decode 固定使用 URMA V0

本指南对应 `develop/pr36-a4w4-urma-v0`，基于 `develop/main@501ed15` 合入 [PR #36（c70825b）](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/36)。DeepSeek V4.1 Flash 的 EP64 低延迟 decode 在模型侧固定使用 URMA V0。所有受支持的每卡 BS 都使用普通布局的 base 和预先准备的 V0 通道。BS 按实际传入算子的 token 行数计算；小桶（如 1、8、16）、常用桶（32 至 1024）及非标准行数（如 192、768）均执行相同配置。Prefill 和其他模型路径沿用各自的调用配置。

## 1. 安装到模型 worker 的 Python 环境

本分支构建并导入的包名是 `deep_gemm`。在已加载模型所用 CANN、torch 和 torch_npu 的独立构建环境中，用与 worker 相同的 Python 执行：

```bash
git clone --branch develop/pr36-a4w4-urma-v0 --recurse-submodules https://github.com/baimangmang3/DeepGEMM-Ascend-public.git
cd DeepGEMM-Ascend-public
python -m pip wheel --no-build-isolation --no-deps . -w dist
```

将同一个 wheel 安装到所有 EP worker 的模型环境，重启 worker 后重新创建 buffer 并捕获执行图。安装此 wheel 会替换该环境中已有的同名包。需要同时导入原仓 `deep_gemm` 和旧版 `deep_gemm_pod` 的部署可参阅[双包迁移指南](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/501ed15b12bf1fcaf4adbf1fccb9d38f9fc9293e/docs/megamoe-pod-inference.md)。

<a id="urma-combine"></a>

## 2. 检查 36 核运行环境，初始化普通 base 并准备 V0 通道

每个 EP worker 绑定本 rank 的 NPU 后，先检查 DeepGEMM 可用的 AIC 数。此分支的 MegaMoE 每卡固定启动 **36 个 AIC、72 个 AIV**，URMA V0 的通道和 timer 布局使用相同核数。部署时移除旧的 `set_num_sms(32)` 限制，重新构建本分支的 wheel，重启 worker 后重新建链和捕图。上游量化算子 mHC 仍按自身的 32 AIC 布局启动。

以下示例使用 8 机 × 8 rank、384 个路由专家、top‑6、1 个共享专家、hidden 5120、intermediate 2304。示例假设同一主机的 8 个进程在 EP 组中连续编号；自定义 rank 排列时，按真实拓扑填写 `rank_hosts`，每个 EP rank 都传相同的列表。

```python
import torch
import deep_gemm

# 每个 EP worker 绑定设备后、分配 buffer 前执行一次。
if deep_gemm.get_num_sms() < 36:
    raise RuntimeError("MegaMoE requires at least 36 available AICs per rank")
rank_hosts = [ep_rank // 8 for ep_rank in range(group.size())]
base = deep_gemm.SymmBuffer(
    group, 384, capacity, 6, 5120, 2304,
    num_shared_experts=1, input_dtype=torch.int8,
    union_sync=None, union_port_ids=None,
)
base.prepare_combine_urma(rank_hosts)
```

`capacity` 覆盖模型要捕获的最大 decode 桶。每个独立 base 都要在图捕获前由全组集体建链一次。各层或各桶若创建 view，应通过 `base=base` 继承这块普通布局。V0 建链使用的 `rank_hosts` 是主机映射；把它填入 `union_port_ids` 会改变布局。

## 3. 准备 A4W4 权重和 MXFP4、MXFP8 两路输入

模型加载时，从原始权重及其 scale 调用 `buf.transform_weights(...)`。这里 `buf` 为上述 base 或由它创建的 view。路由专家使用 MXFP4 激活和 FP4 权重，共享专家使用 MXFP8 激活和 FP8 权重。

```python
buf = base
w1, w2 = buf.transform_weights(raw_w1, raw_w2)
shared_w1, shared_w2 = buf.transform_weights(raw_shared_w1, raw_shared_w2)
```

每个 decode 步先让 mHC 将两种激活及各自的 scale 写入同一个 buffer，再写入 Gate 结果。前向显式传入 `x_A4` 选择路由 A4W4，并传入 `low_latency=True, combine_urma=True` 使用已建好的 V0 通道。所有 rank 在 eager 和图捕获时均使用这段调用。所有桶共用同一选路规则，包括 BS 512、1024 以及填充后的输入。

```python
quant = buf.mhc_outputs(tokens, use_a4=True)
deep_gemm.mega_mhc(**mhc_args, **quant)
buf.topk_idx[:tokens].copy_(expert_ids)
buf.topk_weights[:tokens].copy_(routing_weights)
deep_gemm.fp8_fp4_mega_moe(
    out, w1, w2, buf, shared_w1, shared_w2,
    x_A4=quant["y_fp4"], low_latency=True, combine_urma=True,
)
```

固定 V0 由 base 布局和前向参数共同决定。模型若已有按 BS 调用 `select_pod_union_flash_policy(...)` 的逻辑，在此 decode 路径直接使用上述 base 和固定参数即可。`combine_urma` 默认值为 `False`，因此捕图和 eager 调用都需要显式传 `True`。接口的低延迟约束仍适用：每 rank 最多 4096 个 token，同一 token 的 top‑k 专家须互异。[Python 接口](../deep_gemm/mega/inference.py) · [原生前向检查](../csrc/apis/mega_moe.hpp)

## 4. DeepInfer 的对应调用点

| 模型位置 | 适配内容 |
| --- | --- |
| `deepinfer/model_executor/parallel_utils/userbuffer.py` 的 `_UserBufferManager.allocate_sym_buffer()` | 创建 A4W4 普通 base，在捕图前准备 V0 通道。共用该分配的 view 继承同一 base。 |
| `deepinfer/model_executor/models/v4_modules/mlp.py` 的 `_convert_mega_moe_weight()` | 在 NPU 分支通过目标 buffer 转换路由与共享专家权重。 |
| 同一文件的激活准备、Gate 和 `self.mega_moe_func` 调用 | mHC 和 Gate 写入当前 buffer；decode 调用传入本步的 `x_A4`，固定 `low_latency=True, combine_urma=True`。 |

模型文件位置参考 [DeepInfer buffer 管理](https://github.com/deepseek-ai/DeepInfer/blob/68f0edb/deepinfer/model_executor/parallel_utils/userbuffer.py) 和 [DeepInfer 权重准备与前向](https://github.com/deepseek-ai/DeepInfer/blob/68f0edb/deepinfer/model_executor/models/v4_modules/mlp.py)。
