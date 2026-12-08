# MegaMoE 的 TileXR RecordMarker 打点

在本分支执行原入口即可采集 TileXR 打点：

```bash
bash scripts/pull_and_run_megamoe_ep64.sh --timer 1
```

应先安装本分支构建的 wheel，确保所有 worker 使用匹配的 native 扩展、JIT 头文件和 Python 解码器。入口会对当前分支执行 `pull --ff-only`；不要从其他分支运行。容器部署路径仍通过现有 wrapper 绑定当前 checkout。

`--timer 0` 保持关闭；原有 clock、正确性校验、PMU 采样和 trace 输出参数继续使用。Recorder SDK 是随包安装的头文件，不需要额外安装 TileXR 通信运行时，也没有切换通信后端。

## 覆盖范围

全部 7 类固定事件和 18 类动态事件均经过 `Recorder<1>::RecordMarker<0, EventId>()`，不在 DeepGEMM 侧直接读取 cycle 或调用 `Recorder::RecordAt()`。

| 部分 | 保留的事件与信息 |
| --- | --- |
| kernel 与元数据 | 各 AIC/AIV lane 的 kernel 起止、metadata、metadata wait |
| Dispatch | 输入等待、M-block 完成区间、进度同步、实际行数和双行搬运次数 |
| GMM | routed/shared GMM1/GMM2 issue、AIC 等待、AIV prologue issue |
| SwiGLU | routed/shared tile 完成区间，保留 M/N-block 和实际行数 |
| Combine | 等待、M-block 完成区间、pass、MTE3 或 CQ+MTE3 完成标签 |
| 收尾 | reduce issue、scheduler poll、跨 rank 等待、output sync、final reduce poll、AIC end sync |

原有 timer-on 完成等待位置不变，Marker 自身不增加业务流水屏障。工作区间仍包含内部流水重叠；issue 事件仍只表示命令下发，不能解释为硬件完成。

## 记录与解码

每个打点临时使用一个固定槽，然后通过指定 SDK 版本的 `Flush(writer, 1)` 追加到 `DirectWriter`。因此即使循环重复使用槽 0，也不会覆盖已写出的历史事件。这里没有采用 256 条本地缓存，不声称打点开销低于旧实现；写出仍为逐条 GM store。

SDK 单记录段最多容纳 65536 个 marker。每个物理 lane 预留 5 段，保留原每类动态事件最多 8192 个区间的容量。记录段采用 `EMPTY → WRITING → COMMITTED`，结束时发布数量；溢出、未完成、未配对或计数不符会使导出失败，不生成伪完整 trace。

新内存格式为 MegaMoE timer **v9**，内部使用 TileXR `DeviceView ABI 2`。CSV 字段、物理核泳道、事件名、路由/tile 标签和 clock 坐标映射保持原有含义；离线解码器仍支持 v4/v8。v9 缓冲区每 rank 约 369 MiB，timer-off 不分配此空间。v9 buffer 不能交给旧扩展或旧解码器。

### 接入开销与优化边界

按TileXR `AGENTS.md` 指向的profiling规格与调试经验核对，当前接入有以下开销点，尚未完成对应的优化A/B：

- `PipelineTimer::mark()` 每次构造 `Recorder<1>`、采样并立即 `Flush(writer, 1)`，没有使用Recorder多个本地槽暂存事件。`DirectWriter` 每个marker分别向GM的timestamp和event ID数组赋值。可考虑在保持固定Marker语法、事件顺序、短尾和溢出检测的前提下批量暂存；SDK的Flush自身仍逐条写GM，批量并不自动减少写出字节数，不能预先承诺加速幅度。
- 所有96个lane均按全部18个动态事件族的上限预留5段，实际kernel与解码器限制了AIC、AIV0、AIV1各自允许的事件族。按现有每族8192个区间的上限静态计算，三种角色分别最多需要2、1、3段；保留现有tag字段时，布局理论大小约152.62MiB，而当前为368.67MiB。这只是尚未实现的静态容量估算，需同时修改Host/device布局、映射和边界测试，不能直接截短现有buffer。
- 当前分配清零整个约368.67MiB的buffer，调用方导出也通过整buffer的 `timer.cpu().numpy()` 拷贝到Host。SDK按count读取有效前缀，未写的payload不参与解码；可核对是否仅初始化协议状态、按已提交前缀收集。该成本位于已报告PMU区间外，会影响Host侧采集耗时和内存占用，不能用它解释kernel内的全部timer增量。

优化时保留64-byte lane/state间距及stream完成后的Host读取约定。`timer0` 的空编译特化、实际加载二进制、框架PMU与kernel插桩开关要分开验证。三处工作完成 `wait_for_stores()` 在原生v8基线中已经存在；未经单独对照，不应将其成本归为本PR新增，也不应直接删除这些完成边界。当前没有汇编或PMU证据证明switch分支或寄存器spill是BS512较高增量的原因。

手动调用时复用原 API，并在每次采样前重置状态：

```python
from deep_gemm.mega.timer import allocate_timer, reset_timer, export_trace

timer = allocate_timer(y.device)
reset_timer(timer)  # 保留 descriptor，清空计数、状态和标签
deep_gemm.fp8_fp4_mega_moe(..., timer=timer)
export_trace(timer.cpu().numpy(), output_dir, rank=rank)
```

必须在完成读取之后才能复用 buffer。不要对 timer 调用 `zero_()`，也不要 clone 后复用旧 descriptor：描述符中的地址绑定原始分配。标准 `test_mega_moe.py` 入口已使用 `reset_timer()`。Host 在 stream 完成后读取，`COMMITTED` 标量不是实时轮询同步协议。

## SDK 来源

随仓四个 SDK 头文件来自 DeepGEMM 历史提交 [`c6cd22e`](https://github.com/baimangmang3/DeepGEMM-Ascend-public/commit/c6cd22e2ea2ca73743d27bbeed977990bf36e30f)，仅将相对 include 规范为完整的 `<tilexr/profiling/...>` 路径，以适配 DeepJIT 的依赖扫描，记录实现保持不变。其中 `RecordAt(slot, eventId, timestamp)` 和 `Flush(DirectWriter&, recordCount)` 是该版本已有的扩展，不能视为已进入 TileXR 主仓；本接入只使用后者，不使用前者。

保留 TileXR 版权及 [SDK 许可证](../deep_gemm/include/tilexr/LICENSE)，不改变 DeepGEMM 其余源码的许可证。

## 验证边界

CPU 检查覆盖事件流配对、跨 65536 条边界、路由/完成标签、旧格式、异常 trace 和 timer-off；真实 SDK 头可由 CPU stub 编译执行。这些检查不能单独证明 AICore 指令可见性、设备端正确性或性能。另见下方八卡小负载验证。

本次代码验证：

- `python -m unittest discover -s tests -p 'test_megamoe*cpu.py' -v`：16 项通过。
- 真实 SDK 头的 C++17 CPU stub 在 `-O2 -Wall -Wextra -Werror` 下编译、执行通过；覆盖全部 25 类事件、分段追加、标签、容量上限与关闭路径。
- C++ 写出的 buffer 经 Python 解码得到 32864 个区间，与 `96 + 4 × 8192` 一致。
- PyTorch CPU buffer 的 descriptor 地址、布局和 `reset_timer()` 保留行为通过。
- CANN 9.3.0 B036、`dav-3510`：实际 `mega_moe_impl` 的 EP64/LL1 实例，MTE/URMA × timer0/1 × BS32/1024，共 8 组 AICore 编译全部通过。
- 使用真实 DeepJIT Parser 的 C++20 检查通过，覆盖所有传递头及条件分支内的 include；避免直接 AICore 编译通过但 JIT 依赖扫描失败。
- 完整 native 扩展已构建；尚未打包 wheel。

### 单机八卡 BS32 验证

固定代码候选 `184bb5a6e97669dfd5ad702a49f355cf7888bfbb`，运行 `smoke-20261208-210527`。单机 8 张 Ascend950DT、H/I=5120/2304、E384/topk6/shared1、balanced、LL1、BF16 输出，clock 开启、提前量 200000 us；EP8 的原 auto 策略选择 MTE，未切换通信后端。

- 8/8 ranks、输入 seed 0/1：timer-off/on 输出逐位一致，输出全部有限；专家计数与独立 bincount + all-reduce 结果一致。
- 8/8 ranks 成功导出 v9 CSV/JSON；每 rank 11394～11523 个区间，全部通过时间范围、配对、标签和 clock 验证。
- 该轮退出 0，前后 8/8 卡空闲，资源锁已释放。
- 对照证明 timer 接入保持该小负载的输出不变；本轮没有调用独立 DeepEP 数值参考，不能将此描述为独立数学参考验证。

正式 BS32～1024、timer 0/1 的 ABBA 对比现已完成，结果、共享环境干扰和5760个原始rank样本见 [八卡性能报告](megamoe-recordmarker-ep8-performance.md)。本节BS32记录属于独立的先行小负载验证。
