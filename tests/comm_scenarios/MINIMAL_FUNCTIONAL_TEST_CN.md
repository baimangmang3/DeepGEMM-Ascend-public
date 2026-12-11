# 通信场景最小功能测试

执行下面 **7 个固定用例**，检查迁移后的功能是否可用。每例只热身 1 轮、校验并记录 1 轮，不加 `--matrix`，不扫 BS、hidden 或 jetty 配比，也不比较带宽。

本改动面向 `baimangmang3/DeepGEMM-Ascend-public` 的 `develop/main`，评审分支为 `WUHUastronaut/DeepGEMM-Ascend-public:codex/comm-scenarios-develop-main`。本目录保留独立测试 kernel、Host 扩展及 runner；正式算子和 API 保持不变。
需要使用本目录构建的 `_comm_scenarios_test` 模块。此前其他分支的硬件结果不能代替隔离后的验证；已完成的单个带宽场景及其边界见 [验证记录](VALIDATION_CN.md)。下面七项仍为待执行的完整功能配方。

## 1. 准备代码和构建

需要 Ascend950/A5、与现有 MegaMoE URMA 一致的 CANN/driver/PyTorch 环境。F01、F02、F05 需要单机 8 卡；其余需要 8 机各 8 卡，rank 按节点顺序连续排列。

在独立目录准备代码，所有节点使用相同提交和相同构建环境：

```bash
git clone --branch codex/comm-scenarios-develop-main \
  https://github.com/WUHUastronaut/DeepGEMM-Ascend-public.git comm-scenarios
cd comm-scenarios
git submodule update --init --recursive
git rev-parse HEAD
```

加载该机器原有的 CANN 和 Python 环境，并准备可导入的正式 DeepGEMM 安装。Host 编译需要支持 `std::format` 的 C++20 编译器，以及 `elfutils/libdwfl.h` 开发头文件；已验证环境使用 GCC 14 和 elfutils 0.196。包导入还依赖 Ascend 版 TileLang，已验证工作环境使用 0.1.16，本测试不修改正式包的依赖声明。详细版本与执行范围见验证记录。

再从仓库根目录只构建测试扩展：

```bash
set -euo pipefail
git submodule update --init third-party/deep-jit
python tests/comm_scenarios/build.py > tests/comm_scenarios/build-host.log 2>&1
python -m unittest discover -s tests/comm_scenarios -p 'test_*.py' -v
```

后续所有命令都从仓库根目录执行。正式 DeepGEMM 安装仅提供已有的 `SymmBuffer` API；
`_prepare_comm_scenario`、`_run_comm_scenario` 和时钟绑定全部由测试模块提供，不要求向正式 `_C` 添加接口。

第一条设备用例会 JIT 编译对应 kernel。编译失败时，回传日志并停在该用例；不要改成其他 builder 或 backend 后将原用例记为通过。

## 2. 定义两个启动函数

每台参与测试的机器都定义以下函数。每次测试使用一个新的 `RESULTS` 目录，因为 JSONL 会追加结果。

```bash
set -euo pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RESULTS="$PWD/tests/comm_scenarios/results/functional-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RESULTS"

run8() {
  local case_id="$1"
  shift
  timeout 900s torchrun --standalone --nproc-per-node=8 \
    tests/comm_scenarios/run.py --run --world 8 --hidden 512 \
    --warmup 1 --samples 1 --output "$RESULTS/$case_id.jsonl" "$@" \
    2>&1 | tee "$RESULTS/$case_id.log"
}

run64() {
  local case_id="$1"
  shift
  timeout 900s torchrun --nnodes=8 --nproc-per-node=8 \
    --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    tests/comm_scenarios/run.py --run --world 64 --hidden 512 \
    --warmup 1 --samples 1 --output "$RESULTS/$case_id.jsonl" "$@" \
    2>&1 | tee "$RESULTS/$case_id.log"
}
```

运行 `run64` 前，各节点设置 `NODE_RANK=0..7`，共同设置同一个可达的 `MASTER_ADDR` 和空闲的 `MASTER_PORT`。每例在 8 个节点执行同一条命令，只改变各自的 `NODE_RANK`；上一例所有节点退出后再启动下一例。日志保存在每台机器本地，JSONL 由全局 rank 0 写入。

## 3. 需要执行的 7 个用例

| 用例 | 检查的功能点 | 规模 |
| --- | --- | --- |
| F01 | MTE WRITE、机内 FullMesh、单 SGE | 单机 8 卡 |
| F02 | MTE READ、FP8+scale 行大小 | 单机 8 卡 |
| F03 | URMA WRITE 与机内 MTE 混跑；双 32P 中间排空 CQ；stage 等待与合批；16+8 SQ owner | 8 机 64 卡 |
| F04 | URMA READ；SIMT 离散 SGE；双 32P 中间不排空 CQ；48+16 SQ owner | 8 机 64 卡 |
| F05 | 机内原生 CTP WRITE；SIMT gather；SGE 间隙保护 | 单机 8 卡 |
| F06 | URMA READ；SIMD scatter；多 BB WQE 跨 SQ 环尾和 CQ 相位翻转；只用六口 | 8 机 64 卡 |
| F07 | URMA WRITE；SIMD gather；按专家/peer 合包；CLOS 预聚合；原生端口策略 | 8 机 64 卡 |

### F01：机内 MTE WRITE

在一台机器执行：

```bash
run8 F01 --suite bandwidth --plane fullmesh_only \
  --bs 32 --direction write --dtype bf16 --builder single --pack 1
```

### F02：机内 MTE READ

在同一台机器执行：

```bash
run8 F02 --suite bandwidth --plane fullmesh_only \
  --bs 32 --direction read --dtype fp8_scale --builder single --pack 1
```

### F03：混跑 WRITE、分阶段合批和中间 CQ 排空

在 8 台机器分别执行：

```bash
run64 F03 --suite paced --plane clos_fullmesh \
  --bs 256 --direction write --dtype bf16 --builder single --pack 4 \
  --mode group32p --pause-us 10 --wait-stages 1 --jetties 16_8
```

该例共 6 个 stage，前后两个 32P 阶段各占 3 个 stage。每等到 2 个 stage 合批提交，阶段尾部剩余 1 个 stage 也必须提交，然后排空该阶段 CQ。

### F04：跨机 READ、SIMT SGE 和无中间 CQ 排空

在 8 台机器分别执行：

```bash
run64 F04 --suite paced --plane clos_fullmesh \
  --bs 256 --direction read --dtype fp8_scale --builder simt --pack 4 \
  --sge-layout discrete \
  --mode group32p_nodrain --pause-us 10 --wait-stages 1 --jetties 48_16
```

该例使用 64 个网络 SQ owner，另加 7 个 MTE owner；检查大于原生 32 owner 的配置能否启动和完成。READ 从远端连续区域读取，再写入本地分散的 SGE 槽；槽间保护行必须保持不变。

### F05：机内 CTP 的 SIMT WRITE 探针

在一台机器执行：

```bash
run8 F05 --suite probe --plane fullmesh_only \
  --bs 32 --direction write --dtype bf16 --builder simt --pack 4 \
  --probe normal --jetties native
```

`probe` 强制走 CTP；这里检查的是机内 CTP 链路，与 F01 的 MTE 不同。每 rank 只发送一条环形 peer 边，4 个本地离散 SGE 写到远端连续区域。

### F06：SIMD READ、SQ 跨环和 CQ 相位翻转

在 8 台机器分别执行：

```bash
run64 F06 --suite probe --plane clos_only \
  --bs 32 --direction read --dtype fp8_scale --builder simd --pack 4 \
  --probe wrap --jetties 16_0
```

该例先通过真实 NOP 和完成等待把 SQ/CQ 推进到环尾，再发 2-BB 的 4-SGE READ。不能通过直接改队列计数器代替推进。runner 会检查环尾位置、传输后的 SQ/CQ tail，以及 payload 和保护行。

### F07：SIMD WRITE 与 CLOS 预聚合

在 8 台机器分别执行：

```bash
run64 F07 --suite controls --plane clos_only \
  --bs 32 --direction write --dtype bf16 --builder simd --pack 3 \
  --sge-layout discrete \
  --scope expert_peer --layout pre_aggregated --jetties native
```

该例把 CLOS 目标映射到节点 gateway，检查迁移后的路由和接收槽。这里不包含数值归约或聚合算子。

## 4. 如何判定通过

每例必须同时满足：

1. 所有参与节点的 `torchrun` 正常退出，命令退出码为 0。
2. rank 0 写出本例 JSONL，唯一一行结果的 `status` 为 `passed`，`warmup=1`、`samples=1`。
3. `rank_us` 包含完整的 8 或 64 个 rank，每个 rank 有 1 个测量值。
4. F03、F04 的 `payload_bytes.clos` 和 `payload_bytes.fullmesh` 均大于 0；F07 只有 CLOS payload。

runner 在热身轮和测量轮都会校验每个接收字、源数据以及 SGE 保护行；探针还会检查队列推进。任一 rank 校验失败时，本例不能记为通过。时延和带宽只作为诊断信息，不设性能通过阈值。

`--jetties 16_8` 等参数表示参与发送的六口/两口 SQ owner 数量。原生控制面还需要 peer channel，实际创建数可能更多；`created_channels` 会单独记录，不能要求它必须等于 16 和 8。

单机用例不具备对应 CTP 链路时，F05 记录为链路未覆盖；不能用 F01 的 MTE 通过代替它。F06 作为正确性探针包含 NOP 推进时间，不用它评估带宽。

## 5. 回传哪些结果

回传以下文件即可，不需要导出 device dump：

- `git rev-parse HEAD` 的完整提交号，以及 CANN、driver、PyTorch/torch_npu 版本。
- `build-host.log`。
- rank 0 生成的 `F01.jsonl` 到 `F07.jsonl`。
- 失败用例的各节点 `.log`，并写明节点编号、用例编号和退出码。全部通过时，附 rank 0 的各用例 `.log` 即可。

可以按以下表格记录，缺少环境或设备时间的用例填“未运行”，不要填“通过”：

| 用例 | 结果 | 提交号 / 首个错误 / 日志位置 |
| --- | --- | --- |
| F01 | 待测 | |
| F02 | 待测 | |
| F03 | 待测 | |
| F04 | 待测 | |
| F05 | 待测 | |
| F06 | 待测 | |
| F07 | 待测 | |
