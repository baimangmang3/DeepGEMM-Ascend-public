# EP16 跨机发送带宽

固定两机各八卡，global rank 0–7 和 8–15 分别位于两台主机。每卡 BS64 个原始 token，
每个 token 5120 B，模拟 FP8 字节数据，不包含 scale。TopK6 的目标 rank 为
(token × 6 + choice) % 16，每个 token 的六个 rank 互异。Expert 数按每卡六个理解，
本测试只生成通信所需的目标 rank 与接收槽位，不执行 expert 计算。

仅执行跨机路由，每个 peer 24 行，每卡 192 行、983040 B。源区为原始 64 行，
多个目的端复用同一 token 地址。这个极简场景使用较小的热工作集，结果依赖源数据缓存复用，
不能当作大工作集或完整 MoE 的带宽。

三项用例按 mem、urma、hybrid 顺序运行。固定 16 个 AIV worker，每个处理 12 行。
纯模式使用全部 16 个 worker。Hybrid 使用 8 个 URMA worker 与 8 个 MEM worker，
每个 peer 两种路径各 12 行。每条路由只传一次。

URMA 复用 DeepGEMM Jetty 与 HCCL/Hcomm 建链，通过 `UrmaChannels::device_jetty_cache`
在预热首轮后热加载 `State<16>`（单次 MTE2 拉入 UB，与生产 `mega_moe` 一致），两个 UB WQE stage，每门铃最多
8 个 WRITE，批末最后一个 WRITE 请求 CQE，最终排空 CQ。固定每核只有 12 个 WRITE，
启动前检查 SQ 容量，无 SQ 空间等待循环。MEM 复用 SymmBuffer 映射与原生
MTE2/MTE3，12 行（60 KiB）全部常驻独立 UB 槽，消除 MTE3→MTE2 credit 等待，
每批 4 行聚拢后合并为单次 20 KiB 连续 MTE3 写入（共 3 批）。未使用 TileXR 的数据传输底座。

## 时钟与发行包

默认使用 DeepGEMM ClockAlign，每次调用重新校准。可通过 --clock-backend tilexr
使用 TileXR PR #276 的自闭环 Session。PR 接口核对版本为
9d57bd51b9536a7e5b283c95cfaa88abb3260af2。随仓提供用户已有的 0.3 wheel，
使用基础 Session 接口，不要求 0.4 的 clock_validation。

部署端安装与 Python ABI、aarch64、CANN、SoC 匹配的 tilexr wheel 即可。wheel 内
已有校时所需编译扩展、Host .so 和设备 .o，不需要 TileXR 头文件或部署端 JIT。
DeepGEMM 业务 kernel 仍使用自己的 JIT。选择 tilexr 后缺少包会直接失败。
随仓 wheel 与安装说明见 [vendor/tilexr](vendor/tilexr/NOTICE.md)。该 wheel 的构建提交未确认，
来源与 SHA256 保存在 provenance.json，原始使用说明及测试报告一并保留。

校准与 deadline 生成发生在正式计时前，`sleep_at` 将等待任务加入业务 current stream，
业务起始 event 与发送 kernel 紧随其后。错过 deadline 或 payload 错误会拒绝整轮，
不会回退为未校时样本。跨 rank 的 reference 与频率必须一致。两套实现都不使用 Drift。
跨卡 offset 和 RTT/2 指标不能证明物理同步精度。

## 运行

在匹配 DeepGEMM 基线的 CANN/PyTorch 环境构建此 checkout，先初始化项目所需 submodule，
按仓库 build.sh 构建扩展。目标设备为 Ascend950，基线实际使用的环境为 CANN9.3。
设置 PYTHONPATH 指向此 checkout，确认 import deep_gemm 加载此版本扩展。

CPU 上可以检查场景与统计，不需要 torch。

    python3 tests/ep16_send/run.py --output /tmp/ep16-plan --dry-run
    python3 -m unittest discover -s tests/ep16_send -p test_cpu.py -v

配置 CANN 后，从仓库根目录 source 测试目录的编译脚本。脚本会在
`tests/ep16_send/.build` 创建临时源码 overlay，将测试目录中的 native patch
应用到 overlay，再编译测试专用 `_C` 扩展和两个设备 kernel 特化；仓库正式
`csrc/`、`deep_gemm/` 源码不会被修改。也可以通过 `EP16_TEST_ROOT` 指定临时
目录。脚本会安装随仓提供的 TileXR release wheel 到 overlay 的 `site` 目录。

    source tests/ep16_send/compile.sh

在两台目标机上分别启动以下命令。NODE_RANK 分别为 0、1，MASTER_ADDR 是节点0可达地址。
OUTPUT 是本次运行的新目录，两台机可以使用相同路径名。启动前确认目标16卡空闲，
为进程设置本次 run ID，使用外层 controller 控制占用窗口及退出清理。

    PYTHONPATH="$EP16_TEST_ROOT:$EP16_TEST_ROOT/site" torchrun       --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK"       --master-addr="$MASTER_ADDR" --master-port=49530       "$EP16_TEST_ROOT/tests/ep16_send/run.py" --output "$OUTPUT"

使用 TileXR wheel 时给上述命令追加以下参数。校时与业务使用独立端口。
memory 后端通过平台提供的跨机 memory 能力校准，在该 POD 上需实际验证可达性。

    --clock-backend tilexr     --clock-endpoint "$MASTER_ADDR:10067"     --clock-domain 100 --clock-transport memory

也支持 auto、urma 传输选择。此极简入口未暴露 RDMA 的 NIC/doorbell 配置，因此拒绝 rdma。
所有 rank 必须使用相同参数和编译产物。输出目录已经存在时会拒绝覆盖。

## 打点与统计

复用 DeepGEMM PipelineTimer 的设备时钟写入方法，使用独立的 16×64 个 int64 紧凑记录区，
不使用 MegaMoE 算子的大型事件布局。原有 MegaMoE Timer 协议保持兼容。
此记录区由本目录解码，不能直接交给 deep_gemm.mega.timer.export_trace。

Performance 每核只记录起止两个时间戳。Profile 增加阶段边界，分别记录初始化、
WQE buffer 等待、WQE 构造、SQ copy 下发、SQ copy 完成等待、doorbell、CQ 等待，
以及 MEM 的 3 批 MTE2 下发、MTE2→MTE3 依赖、20 KiB MTE3 下发、尾部排空。
门铃阶段包含 SQ head 更新与内存屏障。MTE2→MTE3 的时间线依赖允许管线异步执行，
这些阶段描述软件提交边界，无法单靠时间戳推算独立硬件搬运忙时。
不为打点添加额外强制同步。

每轮主耗时使用所有有效 worker 的公共时间轴最晚完成减最早开始。
每卡带宽为 983040 / (耗时微秒 × 1000)，单位 GB/s/rank。
集群总带宽为其乘16，计数每条发送一次，不把接收再加一遍。
Hybrid 的 URMA/MEM 贡献使用同一个总耗时分母，各占一半。
同时保存最慢 rank 的 ACL Event 耗时供对照。逐轮算带宽，再对带宽取中位数。

主计时包含 kernel 内初始化、构包、下发与完成等待。排除校准、定时等待、
输入生成、接收区清零、Host 协同和正确性检查。完成语义为发送侧 CQE/MTE3 完成。
正确性校验前另做全 rank rendezvous 并逐字节检查接收区，不把校验称为带宽终点。

默认每项10轮预热、30轮正式采样、1轮详细打点。每轮更新数据，清空接收区，
校验全部参与 rank，保留原始端点、offset、误差指标和 release 时间。
Profile 单独测量并输出相对 Performance 的开销比例。

每个 rank 保存 manifest.json、逐轮 JSONL、profile 原始记录、Perfetto trace JSON，
以及 summary.json/CSV。Trace 时间采用 rank0 reference，文件可直接放入 Perfetto，
同一轮各 rank 的 traceEvents 可合并到同一个 JSON。
thread ID使用1000 + rank × 16 + worker，全局唯一且非零，避免Perfetto轨道身份冲突。
逻辑rank和worker同时保存在事件args中。

## 当前验证状态

CPU七项核心检查通过。Ascend950DT、CANN9.3.0.P257、Python3.12环境已完成
两节点Host/Device编译与扩展加载，Host使用CANN HCC GCC14.3。
随仓TileXR0.3 wheel已在独立site目录安装并成功运行。

测试提交45eeffd完成EP16三项用例，每项10轮预热、30轮采样和1轮Profile，
逐rank校验通过，两台进程正常退出且本任务残留为0。
运行控制保留占用干扰标记，独占环境带宽未验证。
详细结果、校时指标和分段口径见 [验证记录](VALIDATION.md)。
