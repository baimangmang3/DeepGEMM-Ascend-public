# MegaMoE 算子前时钟对齐

保持原生 MegaMoE kernel、打点位置和 v3 timer，仅为融合算子增加可选的设备时钟校准和定时放行。默认关闭，需要显式开启：

```bash
bash scripts/pull_and_run_megamoe_ep64.sh --timer 1 --clock-align 1
```

调用路径为入口脚本 → 集群 runner → `tests/test_mega_moe.py` → `fp8_fp4_mega_moe`。`--clock-align 1` 覆盖融合算子的性能采样、正确性主调用和 timer 采集；不改变原生 timer 开关。默认测试配置仍为 H/I=5120/2304、E384、top6、共享专家1、balanced、low-latency、FP8输入/FP4 routed权重/BF16输出。

## 放行位置与时间映射

独立的 HCCL SymmBuffer mailbox 用于校准，采用64组四时间戳样本中的有效最小RTT估计本卡到rank0偏移。所有rank使用共同reference，将放行时刻取整到rank0的1ms tick。默认预留200000 μs，可通过 `--clock-align-lead-us` 调整。

native 在JIT编译完成后调用 `before_launch`。回调先等待当前stream上的输入准备和timer清零完成，执行校准，再在当前stream排队sleep-until-tick，紧接融合launch。JIT冷编译及timer清零不会落在定时放行之后。组内所有rank必须以相同顺序调用；校准超时或错过deadline会报错，不把失效对齐当作成功。

沿用原 `allocate_timer(device)`、原生v3缓冲布局及逐事件GM打点。测试helper在每次timer-on调用前清零原buffer；timer-off传None，仍走原无打点编译特化。设备端timer不作修改。

CSV保留本地cycle，JSON根据校准偏移映射到共同rank0 tick参考系，并保存offset、估计误差界和release记录。校准后release时间戳极差不能直接解释成物理跨卡时钟精度。未开启clock时，trace保持原rank-relative坐标。

## 性能采样与统计

原 `--timer 1` 保留10次准备及第11次trace导出。显式追加 `--measure-timer` 后，再做10轮采样预热和30轮正式PMU采样：

```bash
bash scripts/pull_and_run_megamoe_ep64.sh \
  --timer 1 --measure-timer --clock-align 0
bash scripts/pull_and_run_megamoe_ep64.sh \
  --timer 1 --measure-timer --clock-align 1
```

两组固定相同timer、输入、机器、barrier、L2 flush和PMU设置，仅切换clock；建议按off/on/on/off交叉运行，保留所有慢样本。timer=0同样支持 `--measure-timer` 和独立clock开关。PMU只选择 `mega_moe_impl` 的完整task duration，包含原timer尾部flush，排除校准、sleep及host等待；这不是含提前等待的端到端耗时。

每rank原始数据写入 `rankXXXX_msprof.csv`，正式采样的clock元数据写入 `rankXXXX_clock_samples.json`。`kernel_distributions.json` 保存同轮所有rank的max-min极差、最慢rank及全rank样本分布，包含min/max/P50/P95。开启clock时逐轮核对所有rank的reference一致。BS是每rank token数，总BS为其乘实际EP数。

## 容器与固定版本验证

在node0宿主启动，使用已有容器。源码和输出根目录在宿主/容器中须通过同一绝对路径访问同一映射目录，脚本会双向校验，不重建容器。

```bash
bash scripts/pull_and_run_megamoe_ep64.sh --timer 1 --clock-align 1 \
  --revision <当前完整提交SHA> \
  --repo /home/c00996840/ai/DeepGEMM-Ascend-public/checkout \
  --container deepep_test \
  --output-dir /home/c00996840/ai/DeepGEMM-Ascend-public/results \
  --ssh-key /path/to/npass_id_rsa \
  --git-proxy http://141.1.209.5:9999
```

`--revision` 校验HEAD并跳过pull，防止版本漂移。node0构建并分发同一snapshot，逐节点验证实际导入路径，记录 `code_sync.json`。私钥只由宿主SSH引用，不复制进容器。CANN/torch_npu及依赖需预先安装。

`--hosts`数量×`--num-processes`决定实际EP；4台×8卡为EP32，8台×8卡为EP64，默认每台使用从0开始的本地卡号。384专家须能被实际EP整除。各节点原始数据和日志保留在宿主映射目录，成功后汇总到node0。
