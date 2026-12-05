# MegaMoE Recorder 与时钟对齐

指定入口保持不变：

```bash
bash scripts/pull_and_run_megamoe_ep64.sh --timer 1
```

该入口运行融合 `fp8_fp4_mega_moe`，默认 EP64、H=5120、I=2304、E=384、top6、共享专家 1、balanced routing、low-latency、FP8 输入/FP4 routed 权重/BF16 输出。默认每 rank BS 为 32/64/128/256/512/1024，`--num-tokens` 可选子集。

所有业务阶段沿用 `mega_moe.hpp` 的原打点位置，覆盖 AIC/AIV 的 dispatch、GMM1、SwiGLU、GMM2、combine/reduce 及等待/同步。这里只替换记录后端，没有换成 TileXR 独立 dispatch/combine 算子。`issue` 是标量指令发出区间，不表示硬件完成。

`--timer 1` 预热 10 次、导出第 11 次，每次融合 launch 默认开启时钟对齐。JIT 编译和 Recorder 状态重置之后，native 回调校准设备到 rank0 的偏移，在当前 stream 排队 sleep-until-tick，紧接融合 kernel。tick 为 1 ms，预留时间默认 200 ms（`--clock-align-lead-us`），`--clock-align 0` 可关闭。错过 deadline 时测试失败，trace 写入实际 release skew 和估计误差界。校准和 sleep 的时间不等于融合 kernel 耗时。

每 lane 用 `Recorder<256>` 缓存，分批追加到 DirectWriter，尾部 Publish 一次。96 lanes（32 AIC + 64 AIV），每 lane GM 容量 65536 条。Host 等待 stream 完成，严格要求 COMMITTED、零 dropped、事件完整配对。Recorder 不保证比 DirectWriter 更快。kernel envelope 的结束点仍位于最终 drain/Publish 之前，不能代替完整 launch 的 ACL Event 耗时。

`allocate_timer(device)` 返回含 descriptor 的 int64 Tensor，native 每次 launch 仅清状态区。禁止整个 Tensor `zero_()` 或 clone/move 改变地址。新协议为 4 / TileXR DeviceView ABI 2，离线解码保留协议 3 支持。CSV 保留本地 cycle；JSON 使用 rank0 tick 参考系。SDK 版权、来源和文件哈希见 [来源](../deep_gemm/include/tilexr/来源.md)。

## 八机容器运行

在 node0 宿主启动控制脚本，所有现有容器须运行中。源码和输出根目录需在每台宿主/容器间以相同绝对路径共享；脚本启动前验证双向读写映射，不会重建容器。node0 在指定容器中构建 `_C`，按固定 HEAD 打包、分发相同 snapshot，并逐节点校验导入路径。

```bash
bash scripts/pull_and_run_megamoe_ep64.sh --timer 1 \
  --revision <当前完整提交SHA> \
  --container deepep_test \
  --output-dir /home/c00996840/ai/DeepGEMM-Ascend-public/results \
  --ssh-key /path/to/npass_id_rsa \
  --git-proxy http://141.1.209.5:9999
```

`--revision` 校验 HEAD 并跳过自动 pull，防止验证时源码漂移；其他参数用途及默认值见 `--help`。私钥只由宿主 SSH 使用，不复制到容器。当前 CANN、torch_npu 和测试依赖需已安装在容器内。

输出包含 package/import/worker 日志、`config.json`、`code_sync.json`、每 rank CSV/JSON、`timer_summary.json`。远端暂存位于已映射源码目录 `.megamoe-runs`，成功后汇总到 node0 输出目录。`kernel_us` 是一次捕获的 lane envelope 最大值，不是 profiling 开关的统计性能对比。

本地验证包括解码回归、C++ CPU stub 的跨批次/短尾/重复 launch、Python/Bash 语法。绿区 CANN 构建和八机 EP64 结果需单独记录，未完成前不宣称实机通过。

## 时钟对齐前后的耗时极差

使用同一提交、相同八机和 Recorder 开启状态，分别运行 `--timer 1 --measure-timer --clock-align 0` 与 `--timer 1 --measure-timer --clock-align 1`。建议按 off/on/on/off 顺序交叉运行，保留全部样本。该额外采样默认关闭，不改变原入口的 10 次预热和第 11 次 trace 导出。

每组额外进行 10 次预热、30 次正式采样；两种模式均保留相同 all-reduce barrier、L2 flush 和 msprof 设置。每次 clock-on 的校准/sleep 都通过 native 回调排在融合 task 之前，PMU 只选择 `mega_moe_impl`，不把校准、sleep 或 host 等待计入融合 task 耗时。该 PMU task duration 包括 kernel 尾部 flush/Publish，与 trace envelope 不同。

保存每 rank 的 `rankXXXX_msprof.csv` 和 `rankXXXX_clock_samples.json`。`kernel_distributions.json` 按同一 iteration 的全部 rank 计算 `max(duration)-min(duration)`，输出每轮值及极差分布 min/p50/p95/max，同时输出最慢 rank 耗时分布。clock-on 验证每个正式 iteration 的所有 rank 使用同一个 reference；耗时比较不相减不同设备的绝对时间戳。

## Recorder 打点开销

固定 `--clock-align 1 --measure-timer`，分别运行 `--timer 0` 和 `--timer 1`。timer=0 传入空 timer、使用 `PipelineTimer<false>` 编译特化；timer=1 使用 Recorder。两组采用相同的算子前对齐、11轮准备运行、10轮采样预热和30轮正式采样，以及相同的PMU采集、barrier和L2设置。

以 off/on/on/off 交叉运行，按每种模式完整60轮统计 min/max/P50/P95。开启后的绝对增量为 `on-off`（μs），百分比为 `(on-off)/off*100%`，正值表示增加，负值表示减少。主表使用每轮最慢rank耗时，另保留全部rank样本分布及同轮rank极差。PMU涵盖融合kernel尾部Recorder flush/Publish，不含校准、sleep和host等待。两组的外部PMU测量均开启，切换的是算子内部Recorder。
