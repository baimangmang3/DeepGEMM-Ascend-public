# 独立通信场景测试验证记录

日期：2026-12-07。

本目录来自 [原测试 PR #3](https://github.com/WUHUastronaut/DeepGEMM-Ascend-public/pull/3)
的提交 `fe60dadde1f3be72888b971ada21760fa3dea555`，移入目标 `develop/main`
基线 `16cdc6b21273b80d7020d841c647481fedc4e4a0`。测试 kernel 和 Host 适配保持原样；
Python runner 增加 `--resume` 断点续跑，并补充相应记录与检查。
以目标分支为基线消除原 `main` 历史带来的冲突，目标仓的正式源码、API、依赖、submodule 与构建入口均保留。

## 已完成的实机检查

使用原测试提交 `fe60dad` 的独立 `_comm_scenarios_test` 扩展，在 Ascend950DT / CANN 9.3.0
上执行一个固定带宽场景 B01。驱动为 25.1.rc5，Python 3.12，torch 2.12.0+cpu，
torch_npu 2.12.0.post2。正式 `_C` 沿用环境已有版本，测试前后文件 SHA256 一致。
本次未重建或替换正式扩展；不能将结果表述为已验证目标仓所有正式算子。

| 项目 | 配置或结果 |
| --- | --- |
| 拓扑 | 8 台主机，每机 8 卡，共 64 rank |
| 场景 | `bandwidth`，`clos_fullmesh`，BF16 WRITE |
| 数据 | BS=256，hidden=5120 |
| 描述符 | SIMT，连续 4 段 SGE，16 WQE 提交一次 |
| Owner | `8:4`，实际端点 channel 数由原生拓扑确定，不等于 owner 数 |
| 轮次 | 1 轮预热 + 1 轮校验采样 |
| 正确性 | 8 个节点退出码均为 0；64 rank 的源数据、接收数据逐字校验通过 |
| 最慢 rank kernel 时间 | 173.041992 μs |
| 每 rank 平均有效带宽 | CLOS 79.533065 GB/s；机内 MTE 9.941633 GB/s；合计 89.474698 GB/s |

总逻辑 payload 为 990904320 字节，其中 CLOS 为 880803840 字节、机内为 110100480 字节。
带宽按总 payload / 最慢 rank 时间 / 64 计算，属于单次有效 payload 测量，
不代表物理链路峰值或稳定性能。进程启动至退出约 101.4 秒，包含初始化、首次 JIT、时钟校准与校验，
不可与 kernel 事件时间混用。

在每台参与主机设置相同的 `MASTER_ADDR`、空闲的 `MASTER_PORT` 及各自 `NODE_RANK=0..7`，
从仓库根目录执行以下同一条命令。`RESULTS` 应为每次运行新建的目录，避免 JSONL 追加旧结果。

```bash
torchrun --nnodes=8 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  tests/comm_scenarios/run.py --run --suite bandwidth \
  --world 64 --local-world 8 --plane clos_fullmesh --bs 256 --hidden 5120 \
  --direction write --dtype bf16 --builder simt --pack 4 --batch 16 \
  --sge-layout contiguous --jetties 8:4 --warmup 1 --samples 1 \
  --output "$RESULTS/B01.jsonl"
```

实机证据归档 SHA256：`3354c47927b18cafe7fc512eb9106a38d93aaa46b3511059ce05eb73840f61e5`。
归档包含版本清单、CPU/构建结果、各节点日志、退出码与原始 B01 JSONL。

## 移入目标分支后的检查

针对目标基线复核既有 `SymmBuffer(rank, world, group, bytes)` 构造方式与只读
`buffer` / `buffer_ptrs` 接口；独立测试扩展仍通过这三个既有接口借用注册内存。
测试 kernel 与 Host 适配和已测 `fe60dad` 相同，已逐文件核对；
Python 调度的续跑变更另做下述检查。

| 检查 | 结果 | 边界 |
| --- | --- | --- |
| Python CPU 检查 | 32 项通过 | 原有 13 项、16 项续跑检查及 3 项矩阵失败策略检查，禁用 site-packages 执行 |
| 独立 Host 扩展 | 编译通过，退出码 0 | 使用目标基线头文件及相同 DeepJIT `18fe520` |
| B01 设备 kernel | 编译通过，退出码 0 | `comm_scenario_test::run<64, false, 1>`，dav-3510 / CANN 9.3 |
| 正式代码差异 | 无 | 变更全部位于 `tests/comm_scenarios/` |

目标基线的构建复核没有占用 NPU 或额外启动设备用例。上面的实机数据来自原测试提交 `fe60dad`；
不能将其表述为已经在目标基线重建正式 `_C` 并重跑设备测试。

## 断点续跑检查

新增 CPU 检查覆盖完整配置/轮数/源码指纹、失败重试、旧记录和不完整测量拒绝、
末尾半条记录备份恢复、中间损坏报错、rank 选择一致性、rank 0 读写及不启用续跑时的原有行为。

最终合并版本使用两个真实 Gloo rank，在三个用例中注入第二例的同步校验失败：
首次继续跑完第三例，保留 passed/failed/passed，并返回退出码 1；
第二次只补跑第二例，第三次跳过全部。两个 rank 的实际调用序列一致。
还故意让非 rank 0 的本地结果文件无效，确认它始终使用 rank 0 广播的清单。
此检查只验证 CPU 调度，不是设备吞吐测量。

两张空闲 Ascend950DT 上的 HCCL 实机检查也通过，使用 SIMT、连续 4 段 SGE、
机内 CTP WRITE 的 normal/wrap 两个配置，各做 1 轮预热和 1 轮采样。
最终合并版本在同一个 HCCL 作业内做三次独立调度，每次重新读取进度：

| 调度 | 选中 | 跳过 | 实际执行 | 结果文件中的 passed 条数 |
| --- | ---: | ---: | ---: | ---: |
| 只选 normal 首次执行 | 1 | 0 | 1 | 1 |
| 扩为 normal/wrap 并续跑 | 2 | 1 | 1 | 2 |
| 再次执行相同矩阵并续跑 | 2 | 2 | 0 | 2 |

最终作业退出 0；源码指纹为
`68d6e45a7ff37417b47dc8ab3ec026b4d43fbcba068e81a84e1f4a987f3920d3`，与最终源码一致。
第三次调度只确认进度，没有执行测试 kernel，未重复追加结果。
断点初版 `ad9cc20` 另完成过三次独立 torchrun 进程启动的同等恢复检查，记录一并保留。

期间一次重启在第一条 HCCL 元数据 all-gather、进入用例前出现 AICPU 初始化错误（507018），
随后最小 all-gather/broadcast 检查、完整恢复和全部跳过检查均通过。原失败日志保留，
本改动不声称修复该启动异常。另有占用检查返回 unknown 时按要求未启动设备进程。
本次 HCCL 续跑检查仅覆盖单机两 rank，未重新做 64 rank 的续跑验收。

## 覆盖边界

矩阵失败处理的 3 项 CPU 回归检查确认：校验失败后记录并运行下一例、单例保持报错、
非校验类运行异常仍终止。连同原有 13 项和 16 项断点续跑检查，当前共 32 项通过。
新增检查用 stub 代替 NPU 执行边界，不代表已在设备上注入故障；原生测试算子未作修改。
`--run --matrix` 跑完后输出统计，有校验失败时返回退出码 1。

本次只选了一个典型带宽场景，未执行完整矩阵，也未在本版本上重跑 F01–F07。
READ、FP8+scale、离散 SGE、源地址轮换、预聚合、分阶段 pacing 和完整 SQ/CQ 跨环覆盖
不属于 B01 的通过结论。先前其他迁移分支的七项通过记录不能替代本次独立模块的这些边界。
