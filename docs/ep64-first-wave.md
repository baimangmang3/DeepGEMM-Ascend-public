# PR #53 · EP64 Flash 第二轮实验

**任务**　在能直连 8 台目标机的跳板机上执行一次测试。默认每 rank BS32，按 balanced、uniform 的顺序各跑四组。只比较同一轮、同一分布下的结果。记录正确性、整核耗时、rank 极差和尾部回发。保留其他作业、容器及环境原状。

## 1. 跳板机一行启动

将测试负责人提供的 **`ep64_b0.zip`** 放到跳板机的可写目录。它是可直接执行的 Python ZIP 应用，内含本轮提交、两个子模块的头文件和现场配置的八个 SSH 目标。不要解压。第一轮的 `ep64_first_wave.pyz` 和同名压缩包仍会跑旧实验。

```bash
python3 ep64_b0.zip --run
```

- 跳板机有 Python 3.10+ 和 OpenSSH 即可。无需安装 Git、CANN 或访问 GitHub。脚本从跳板机直连 SSH 目标，默认不再套一层跳板。
- 去掉 `--run` 可以先在本地校验包、查看版本、机器顺序和模式，不会连接目标机。应显示 `b0, stagger, wqe, both` 四种模式。只启动一次带 `--run` 的命令。记录该次打印的 `Output` 路径。
- 预先确认已有目标机的免交互 SSH 认证、主机密钥和 Docker 权限，八台机器均可用，每台已有 8 张可用 NPU。容器内需具备编译本仓库的工具链、torch、torch_npu、msprof、tar、sha256sum 和 timeout。
- 使用原先的 `deepep_test` 容器和容器内的 `/workspace`。若默认环境有差异，可追加 `--container`、`--root`、`--env-file`、`--python`。默认环境脚本为 `/usr/local/Ascend/cann-9.3.0.P257/set_env.sh`，容器内解释器为 `/usr/local/python3.12.13/bin/python`。
- MASTER_ADDR 默认使用首个 SSH 目标去掉用户名后的地址。若使用 SSH 别名或通信网地址不同，追加 `--master-addr` 和所有容器都可达的节点 0 地址。默认从 `--port 29600` 起每档递增，默认两档使用 29600、29601。时钟对齐预留时间为 200000 µs。

## 2. 实验定义

固定 LL A8W4、H=5120、I=2304、384 个路由专家、top-k=6、一个共享专家、activation clamp=10、URMA V0。每 rank 支持 1–32 行。worker 按模式设置 `DG_EP64_B0_VARIANT`，未设置该环境变量的普通调用仍走上游调度。本轮已移除 D1 接管逻辑，不再使用旧的 `DG_EP64_FIRST_WAVE`。

| 编号 | 模式 | B0 前移 | 奇数计算 rank 错峰 | 提前构建 WQE |
|---|---|---|---|---|
| 0 | b0 | 是 | 关 | 关 |
| 1 | stagger | 是 | 开 | 关 |
| 2 | wqe | 是 | 关 | 开 |
| 3 | both | 是 | 开 | 开 |

- **B0** 指逻辑块 0 的 GMM2。每 rank 恰有六个路由 M 块时，B0 的 20 个分片各提前一个 GMM1 任务，B1 顺序不变。其余块数保留原调度。
- **错峰** 只改变本地专家访问顺序。偶数计算 rank 按 0、1、2、3、4、5，奇数计算 rank 按 3、4、5、0、1、2。空专家跳过，同一专家多块时连续处理。AIC、AIV0、AIV1 共同使用这一映射。路由、回发地址的含义、专家权重和最终归约顺序不变。判断是否减少奇偶接收端差异，同时检查最慢 rank 是否反而受影响。
- **WQE** 在当前计算块的本核 Dispatch 完成、GMM2 尚未就绪、队列容量足够且发送槽可用时，只在 UB 填写远端 WRITE 描述符。观察到 kLinear2Ready 后才按原行顺序推进队列。已就绪块和容量不足的情况继续按需构建，本地行仍走 mapped 回发。

## 3. 测试过程及验收

1. 八台机器接收并校验相同源码包，每台只构建一次并验证扩展导入路径。每个路由和 BS 组合启动独立进程组。各模式共享相同权重和输入。两组种子分别检查 timer 关闭、开启时输出有限，且 BF16 与模式 0 逐位一致。这是相对 B0 的等价性检查。
2. 每模式先预热 10 次，再用 timer-off 做 30 轮 PMU 采样。另以 timer-on 预热 10 次，导出第 11 次的 v11 CSV 和 JSON。worker 按核核对实际远端 WRITE 数等于 Dispatch 行数减去 mapped 回发行数。
3. 等待脚本以 0 退出。默认 `summary.csv` 有 8 行。每组 64 份 PMU CSV 和 64 对 timer CSV、JSON。balanced 下 `b0_ranks` 各为 64，`rotated_order_ranks` 依次为 0、32、0、32。uniform 可能因空专家或块数不同而变化。
4. 模式 0、1 的 `prepared_rows` 必须为 0。模式 2、3 查看 `prepared_rows / remote_rows` 和 `prepared_pct`。未命中任何预构建时，不能用该组推断预构建收益。
5. 每轮先取 64 rank 的最大耗时，再对 30 个最大值算 P50 和 P95。`delta_us` 和 `delta_p95_us` 均减去本分布、本 BS 的 B0，负数代表更快。`range_p50_us` 和 `range_p95_us` 是同轮最大减最小的分位数。`odd_minus_even_p50_us` 为每轮奇数 rank 中位数减偶数 rank 中位数后再取中位数，`odd_slowest_rounds` 记录最慢 rank 为奇数的轮数。
6. `trace_median_*` 是独立的带 timer 采样，按 rank 汇总。B0/B1/B5 为逻辑块，错峰后对应的物理专家可能不同。查看 `local_expert`、`AIV_WQE_PREPARE`、末次 URMA 提交、末个 CQE 和末次归约发射。SEND 可包含不同数量的行。不要把 PREPARE 和 SEND 的发射区间当作纯硬件耗时。

## 4. 回传与异常处理

先回传本次 `Output` 下的 **`summary.csv`**、提交号、时钟配置、正确性结果。分别评价错峰、预构建和组合对两种路由的 P50、P95、极差和回发尾部的影响。若仅极差变小、最慢 rank 耗时变大，明确标记退化。

需要复盘时保留 `balanced_bs32_b0.json` 等 8 份汇总及同 rank 的原始 CSV。举例，`node0/balanced/bs32/2/rank0000_timer.csv` 对应 WQE 单项。不要公开包含现场信息的包、config.json 或未脱敏日志。

- 只有本地包和配置时，确认使用了 `--run` 和正确的输出目录。
- 构建、SSH 或导入失败时，检查 `nodeN-build.log`。通信、计时、行数或 BF16 校验失败时，检查 `nodeN-worker.log`。收集失败时，保留容器中的 `<root>/<本次目录名>/nodeN/results/`，查看 `nodeN-collect.log`。
- 默认每档超时 3600 秒。失败时先记录首个错误及节点、模式、路由，确认本轮其他 worker 已退出再复跑。不要重启容器或清理其他人的任务。
- 后续单独复测可追加 `--routing balanced`、`--bs 8 16 32` 或 `--modes 0 3 2 1`。基线 0 必须在首位。

## 5. 从源码制作跳板机包

仅在没有新包时执行。控制机上的 Git checkout 需包含本 PR 当前提交和对应的子模块。将八个 SSH 目标写入仓库外的 `../ep64-hosts.txt`，每行一个 `user@host`，按节点顺序排列，不含密码。

```bash
git clone --no-checkout --depth 1 https://github.com/baimangmang3/DeepGEMM-Ascend-public.git ep64-pr53
cd ep64-pr53
git fetch origin refs/pull/53/head
git switch --detach FETCH_HEAD
git submodule update --init -- third-party/deep-jit third-party/magic_enum
mapfile -t nodes < ../ep64-hosts.txt
python3 scripts/ep64_first_wave.py --make-zip ../ep64_b0.zip --hosts "${nodes[@]}"
```

Windows PowerShell 可在同一干净 checkout 内用下列两行代替最后两行。

```powershell
$nodes = Get-Content ..\ep64-hosts.txt
python scripts/ep64_first_wave.py --make-zip ../ep64_b0.zip --hosts @nodes
```

将生成的 ZIP 单独交给测试负责人。只打包 HEAD，已跟踪文件有未提交的修改时会中止。已有文件不会被覆盖。若目标机地址由现场提供，也可在打包时省略 `--hosts`，在运行时传八个目标。
