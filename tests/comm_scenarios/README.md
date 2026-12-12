# 隔离的通信测试算子与用例

迁移通信场景并通过测试专用算子执行 READ/WRITE、MTE 混跑、SGE、stage 合批和跨环检查。
场景、Host 扩展、设备 kernel、通信适配和构建入口全部位于本目录。
正式算子、正式 API、通信实现、依赖声明和根目录构建保持不变。

CPU 的 `--list` / `--plan` 仅依赖 Python 标准库。设备执行使用单独构建的 `_comm_scenarios_test` 模块，
通过新仓已有 `SymmBuffer` API 借用注册缓冲区；测试 READ/SGL/端点配比适配放在测试扩展内部。

从仓库根目录执行：

```bash
python3 tests/comm_scenarios/run.py --list --suite bandwidth
python3 tests/comm_scenarios/run.py --plan --suite paced --direction read \
  --bs 256 --pack 4 --mode group32p --wait-stages 1 --rank 0
python3 -m unittest discover -s tests/comm_scenarios -p 'test_*.py' -v
```

## 场景清单

以下为 EP64 默认矩阵的条目数，表示可构造的配置数量。它们不是已执行或已通过的硬件用例数量。

| 场景族 | 构造内容 | 默认条目 |
| --- | --- | ---: |
| `bandwidth` | FullMesh、CLOS、两者混跑；READ/WRITE；BS 256/512/1024；single/SIMT/SIMD；pack 1–4；每 4/8/16/32 个 WQE 提交 | 864 |
| `controls` | CLOS 按 peer 或 expert-M-block/peer 合包；direct 与节点 gateway 预聚合；上述 BS、builder、pack 和 batch 组合 | 1152 |
| `grouped` | flat64p 与先本组 32P、再另一组对照；BS 32/64/128/256/512；READ/WRITE；pack 1–4 | 80 |
| `paced` | flat64p、group32p 中间 drain、group32p_nodrain；BS 32–1024；READ/WRITE；BF16/FP8+scale；pack 1–4；stage 间隔与合批 | 2256 |
| `probe` | CTP READ/WRITE；SIMT/SIMD；1–4 SGE；普通传输、SQ 环尾和 CQ 相位翻转的计划；小拓扑 | 56 |

普通工作负载使用单机 8 rank 或 8 机 64 rank。probe 支持 2–64 rank、每机 1–8 rank 的等规模拓扑。
`--local-world` 指定每机 rank 数，默认为 8。CLOS 的每机 rank 数为 3/5/6/7 时仍可构造计划，
输出的 `backend_constraint` 会记录已知原生通道限制；空值也不代表已经具备设备执行能力。

## 计划规则

- 每 rank 六个 expert，按旧分支的均匀路由和奇数步长生成数据。expert M-block 至多 256 行，stage 数为 `6 * ceil(BS / 256)`。
- expert rank 发起 WRITE，将数据写向 token 来源 rank；expert rank 发起 READ，从 token 来源 rank 拉取。源行、目标行和发起方保持旧用例的含义。
- `--scope expert_peer` 保持 expert M-block/peer 合包边界，`peer` 允许跨该边界合包。预聚合把跨机目标映射到节点 gateway，未构造数值归约算子。
- `--sge-layout auto` 在普通场景中使用连续 SGE，在 probe 中使用离散 SGE。`contiguous` 和 `discrete` 可显式指定；离散 SGE 本地段间安排保护行，远端范围连续。
- paced 中 `--wait-stages N` 每累计 N+1 个 stage 提交一次，阶段末剩余部分也提交。选择 `--plane clos_only` 时，每条 SQ 累计到 `--batch` 条 WQE 就提交，余量按上述边界提交。group32p 的本组/另一组之间安排 drain；group32p_nodrain 保持连续计划。分组 paced 要求 BS >= 256。
- 纯 MTE 用例轮换 8 个 UB 槽位，每个槽位 11 KiB，超过槽位大小的连续数据分段搬运。MTE3 完成写回后，MTE2 才复用该槽，分组和轮次的 drain 等待所有写回完成。
- `--jetties native` 描述原生 owner 策略。`48_16`、`24_24`、`16_16`、`16_8`、`8_8`、`16_0` 或 `SIX:TWO` 描述指定的六口/两口 owner 数；SIX > 0、TWO >= 0、总数 <= 64。计划对跨机任务使用随 rank 错开的 3:1 序列，再分配到对应端点的 owner；`16_0` 全走六口。
- READ benchmark 矩阵默认构造超过 128 MiB 的最小源工作集，计算对称槽位数和总地址范围。单个计划和 probe 默认一个槽位；`--read-working-set-mib 0 128` 可列出两种配置。这里只计算地址，没有分配或访问这片设备内存。

`--list` 输出 JSONL 配置，`--plan` 输出一个 rank 的 JSON 计划，`--run` 执行一个设备用例，
`--run --matrix` 执行选中的矩阵。列举和计划输出标记 `construction_only: true`，设备结果另行记录。
矩阵中某例的数据或队列校验失败时，所有 rank 在已有的全局校验后结束该例，写出
`status: failed` 和错误信息，然后继续下一例。最后打印 `COMM_MATRIX_SUMMARY`，统计
passed/failed/unsupported；有失败时，在整个矩阵跑完后返回退出码 1。
单例 `--run` 保持失败即报错。设备崩溃、通信超时、编译或初始化异常仍终止运行，
以免在已损坏或 rank 不同步的状态中继续；这里没有增加进程重启或额外协调服务。
`--bs`、`--direction`、`--pack` 等选项过滤矩阵；jetty、SGE 布局、pause、wait 和 READ 工作集选项接受多个值，展开配置组合。
paced 默认矩阵使用 single builder，显式选择 SIMT/SIMD 也可构造。使用 `--plane clos_only` 可在矩阵中选择纯 URMA，并指定 `--batch`。`--plan` 每个选项只能选择一个值。

```bash
# 查看 READ、连续/离散 SGE、多配比与不同 stage 合批组合。
python3 tests/comm_scenarios/run.py --list --suite paced --bs 256 \
  --direction read --pack 4 --mode group32p --builder simt \
  --jetties 8:4 12:4 48_16 --pause-us 0 10 13 --wait-stages 0 1 2 \
  --sge-layout contiguous discrete --read-working-set-mib 0 128

# 两卡机内 probe，以及两机各一个 rank 的 CLOS probe。
python3 tests/comm_scenarios/run.py --plan --suite probe --world 2 --local-world 2 \
  --plane fullmesh_only --builder simt --pack 4
python3 tests/comm_scenarios/run.py --plan --suite probe --world 2 --local-world 1 \
  --plane clos_only --direction read --builder simd --pack 4 --probe wrap
```

## 矩阵批跑与断点续跑

`--run --matrix` 顺序执行筛选后的配置；增加 `--resume` 后，读取同一个 `--output`
JSONL，跳过已通过且配置、预热/采样轮数、测试源码和仓库头文件指纹均匹配的用例。
这是用例粒度的续跑：失败或中断的用例会从预热开始重跑，不从 kernel 内部或某个采样轮恢复。

例如两卡探针矩阵包含 normal 和 wrap 两个配置。首次执行与中断后的恢复使用相同命令和结果路径：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  tests/comm_scenarios/run.py --run --matrix --resume \
  --suite probe --world 2 --local-world 2 --plane fullmesh_only \
  --bs 256 --hidden 512 --direction write --builder simt --pack 4 \
  --sge-layout contiguous --warmup 1 --samples 1 \
  --output tests/comm_scenarios/results/probe-resume.jsonl
```

多机执行时所有节点使用相同选择参数。只有 rank 0 读取结果并广播待执行清单，
其它 rank 不读取各自本地的结果文件；每例结果完成写入并同步落盘后才开始下一例。
`event=resume` 的启动日志报告 selected、skipped 和 pending 数量，不写入结果 JSONL。

矩阵中的全局数据/队列校验失败会记录为 `status=failed` 并继续后续用例，最后以退出码 1 报告失败；
其它设备、通信或初始化异常仍终止。启用续跑时会尽可能记录这些异常，重跑成功后追加新的 passed，
历史记录保留；同一配置以最后一个匹配指纹的记录为准。未完成、unsupported、测量值不完整
或旧版本缺少 checkpoint 指纹的记录均不会被视为已通过。不带 `--resume` 时照常重新执行。
末尾被写断的半条 JSON 会先备份为结果文件旁的 `.partial-*` 文件，再恢复到完整记录边界；
中间记录损坏则报错，不继续追加。

每个独立任务使用不同的结果文件，不支持多个作业同时写同一个 `--output`。
更换主机、NPU、驱动或运行环境时应使用新的结果路径；源码指纹不代替硬件和环境身份。
`COMM_MATRIX_SUMMARY` 统计本次实际执行的 passed/failed/unsupported，已复用的记录计入
`event=resume` 的 skipped，不重复计入执行统计。

## 七个基础功能配方

这些配方保留此前 F01–F07 的功能点。配合 `--plan` 可检查计划；构建测试扩展后，配合下文的
`--run` 和 torchrun 启动参数即可执行。七个固定功能用例命令见 [最小功能说明](MINIMAL_FUNCTIONAL_TEST_CN.md)。

| 配方 | 功能点 | 构造参数 |
| --- | --- | --- |
| F01 | 机内 MTE WRITE、单 SGE | `--suite bandwidth --world 8 --plane fullmesh_only --direction write --pack 1` |
| F02 | 机内 MTE READ、FP8+scale | `--suite bandwidth --world 8 --plane fullmesh_only --direction read --dtype fp8_scale` |
| F03 | 混跑 WRITE、分阶段提交、中间 drain、16+8 owner | `--suite paced --bs 256 --mode group32p --pack 4 --pause-us 10 --wait-stages 1 --jetties 16_8` |
| F04 | 混跑 READ、SIMT 离散 SGE、中间不 drain、48+16 owner | `--suite paced --bs 256 --direction read --dtype fp8_scale --mode group32p_nodrain --builder simt --sge-layout discrete --pack 4 --pause-us 10 --wait-stages 1 --jetties 48_16` |
| F05 | 机内 CTP WRITE、SIMT 4-SGE、保护行 | `--suite probe --world 8 --plane fullmesh_only --builder simt --pack 4` |
| F06 | CLOS READ、SIMD 4-SGE、SQ/CQ 跨环、六口独占 | `--suite probe --plane clos_only --direction read --dtype fp8_scale --builder simd --pack 4 --probe wrap --jetties 16_0` |
| F07 | CLOS WRITE、SIMD 离散 SGE、预聚合 | `--suite controls --plane clos_only --layout pre_aggregated --builder simd --sge-layout discrete --pack 3` |

例如查看 F04：

```bash
python3 tests/comm_scenarios/run.py --plan --hidden 512 --rank 0 \
  --suite paced --bs 256 --direction read --dtype fp8_scale \
  --mode group32p_nodrain --builder simt --sge-layout discrete --pack 4 \
  --pause-us 10 --wait-stages 1 --jetties 48_16
```

## 目录与构建隔离

```text
cases.py / run.py / test_cases.py   场景、runner 与 CPU 检查
build.py                          独立 Host 扩展构建/加载
clock_align.py                    测试时钟校准和同步放行
compile.py                        独立设备编译检查
native/extension.cpp              测试模块绑定、独立 JIT 与 launcher
native/descriptor_cpu.cpp         测试描述符与跨环 CPU 检查
native/include/comm_scenario_test/
  kernel.hpp / layout.hpp         测试 kernel、UB 和 trace 布局
  jetty.hpp / descriptor.hpp      测试 READ/SGL 与多 BB 适配
  channels.hpp / lane_layout.hpp  测试通道资源及 owner 配比
  clock_kernel.hpp               测试时钟校准 kernel
build/ / results/                 本目录内的构建、JIT 和结果产物
```

测试扩展使用 `comm_scenario_test` C++ 命名空间、隐藏符号和独立的
`COMM_SCENARIO_TEST_*` JIT 配置。它不注册到 `deep_gemm._C`，也不修改正式扩展的 JIT 实例或配置。
测试通道使用独立的注册名和资源生命周期；设备测试通过单独的 torchrun 进程启动。
原先迁移分支中的测试专用 READ/SGE/配比实现保存在 `native/`，不写入正式头文件。

需要准备正式仓库本来就需要的 PyTorch、torch_npu、DeepGEMM 安装及 CANN/driver 环境。
本轮目标为 Ascend950DT / CANN 9.3；Host 编译器需支持 C++20 的 `std::format`，并具备
`elfutils/libdwfl.h`。已有正式 `_C` 可直接复用，本测试构建不会重编或替换它，也不新增安装依赖。

```bash
git submodule update --init third-party/deep-jit
python3 tests/comm_scenarios/build.py
```

Host 产物写入 `tests/comm_scenarios/build/host`，JIT 默认写入本目录 `build/jit`。
可用 `COMM_SCENARIO_TEST_JIT_CACHE_DIR` 指定测试缓存；正式 `DG_*` 配置保持原样。

```bash
# 单机 8 卡，通过测试 kernel 执行 MTE WRITE。
torchrun --standalone --nproc-per-node=8 tests/comm_scenarios/run.py \
  --run --world 8 --plane fullmesh_only --bs 32 --hidden 512 \
  --warmup 1 --samples 1

# 在 8 台机器分别启动：NODE_RANK=0..7，MASTER_ADDR/PORT 相同。
torchrun --nnodes=8 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  tests/comm_scenarios/run.py --run --suite paced --direction read \
  --bs 256 --hidden 512 --builder simt --sge-layout discrete --pack 4 \
  --mode group32p_nodrain --wait-stages 1 --jetties 48_16 --warmup 1 --samples 1
```

runner 在热身和测量后检查接收数据、源数据及保护行；probe 还检查 SQ/CQ 推进位置。
结果默认写入本目录 `results/comm_scenarios.jsonl`。ClockAlign 在测试模块内校准并同步放行，
不会调用本迁移曾向正式 `_C` 添加的私有接口。

不占用 NPU 的设备编译检查：

```bash
python3 tests/comm_scenarios/compile.py --sdk "$ASCEND_HOME_PATH" \
  --output tests/comm_scenarios/build/device --worlds 2 8 64
```

## 验证边界

CPU 检查覆盖原始 route 放置、READ 的 expert 行归属、搬运后接收槽、保护行、唯一写入、
pack 与 stage/分组边界、矩阵选择、owner 分配、小拓扑、轮换地址、独立构建配置和时钟偏移计算。
C++ CPU 检查覆盖 READ/WRITE 描述符、连续/离散 SGE、SQ 跨环拷贝和端点策略。
这些检查不证明设备传输、队列跨环或性能。

独立模块已在 Ascend950DT / CANN 9.3 上完成一个 64 卡混合带宽场景的正确性检查，
使用 SIMT 连续 4 段 SGE、BF16 WRITE 和 `8:4` owner 配比。版本、复现命令及覆盖边界见
[验证记录](VALIDATION_CN.md)。该结果不代表 F01–F07、READ 或完整矩阵全部通过。

## 来源和范围

对照 TileXR `feat/urma-stage-pacing-merge` 的 `eb1b5c1c`：
`tools/urma_coalesce_bench/{run.py,run_grouped_32p.py,run_stage_merge.py,probe/run.py,host/plan.cpp,host/main.cpp}`。
本提交基于 `baimangmang3/DeepGEMM-Ascend-public` 的 `develop/main`，
移入 [原测试 PR #3](https://github.com/WUHUastronaut/DeepGEMM-Ascend-public/pull/3)
的独立测试实现，只修改 `tests/comm_scenarios/` 文件。
本目录保留测试算子与适配层，复用仓库已有的缓冲区、设备基础原语和 SDK。
迁移五类场景的构造逻辑；旧仓控制面、物理 SQ 深度覆盖、WQE/CQE 原始字节检查和性能报表不在迁移范围内。
