# tilexr.clock 0.3.0 安装与使用

本安装包提供 `tilexr.clock`：通过原生 Device 四时间戳交换，将各 NPU 的时间校准到 rank 0 的 cycle 时间轴。`Session` 内部持有 TileXR 通信域、GM buffer、网络注册和记录槽，使用端不需要编译源码或传入 AllGather。

## 安装包与环境

安装文件：`tilexr-0.3.0-cp312-cp312-linux_aarch64.whl`。

本 wheel 针对 **Linux aarch64、CPython 3.12、Ascend950/A5** 构建。实测环境为 CANN 9.2、Python 3.12.13、PyTorch 2.10.0+cpu、torch_npu 2.10.0.post7、glibc 2.35。其他 Python ABI、操作系统、SoC 和框架版本不在此次验证范围内。

目标环境需已安装匹配的 CANN、驱动、PyTorch 和 torch_npu，并有可用的 NPU 及 Host 网络。MTE 需要实际可访问的 peer GM；URMA 需要 TileXR 对应的 UDMA/URMA 运行时及网络拓扑配置。wheel 不包含这些系统依赖。

wheel 内只有编译后的 `tilexr.clock` 扩展、三个 Host `.so`、两个独立 kernel `.o` 及包元数据，不含 `.py`、C/C++、头文件或源码发行包。部署端无需 Cython、编译器或 TileXR 源码，也不会执行 JIT 编译。

## 安装

将 ZIP 解压并进入目录，在目标 Linux 的已配置 Ascend Python 环境执行以下 Bash 命令：

```bash
# 如已通过镜像或启动脚本设置 CANN 环境，可省略；路径按现场安装位置调整。
source /usr/local/Ascend/ascend-toolkit/set_env.sh

python -c 'import sys, platform; print(sys.version); print(platform.machine())'
python -m pip install --no-deps ./tilexr-0.3.0-cp312-cp312-linux_aarch64.whl
python -c 'from tilexr import clock; print(clock.__file__)'
```

最后一条应打印 `tilexr/clock.cpython-312-aarch64-linux-gnu.so` 的安装路径。已有同名旧版本时，可在安装命令中加 `--force-reinstall` 替换旧版本。各 rank 使用同一 wheel 和兼容的 CANN/框架环境。

## 最小调用

每个 rank 独立运行，所有 rank 以相同顺序进入 Session 创建、校准、共同目标选择和关闭：

```python
from tilexr import clock

with clock.Session(
    rank=rank,
    world_size=world_size,
    device=device,
    endpoint="<rank-0-host-ip>:10067",
    domain=100,
    transport="auto",
) as session:
    result = session.synchronize()
    target = session.deadline_after(500_000_000)
    record = session.sleep_at(target)
    timing = record.read()
```

`endpoint` 为 rank 0 所在主机的 IPv4 和基础端口，实际端口为 `port + domain`，例中是 10167。所有主机需能访问该端口。同机可使用 `127.0.0.1`。不同任务使用不同的端口或 domain。

`device` 是本进程有效的 NPU 编号。本次测试直接使用未重排的 device 6、7，对应物理卡 6、7。采用设备可见性重映射时，需确保现场 runtime 和网络 RootInfo 的设备映射一致。

## 可直接运行的示例

把下面的应用示例保存为 `demo_clock.py`。这是调用示例，wheel 本身不包含 Python 源码文件。

```python
import argparse
import json
import os
from tilexr import clock

parser = argparse.ArgumentParser(description="运行自闭环 TileXR 时钟校准")
parser.add_argument("--endpoint", required=True, help="rank 0 的 IPv4:基础端口")
parser.add_argument("--devices", default="6,7", help="本机有效 NPU 编号，默认 6,7")
parser.add_argument("--transport", default="auto",
                    choices=["auto", "memory", "urma", "memory,urma"],
                    help="允许的传输，默认 auto")
parser.add_argument("--domain", type=int, default=100, help="独立域编号，默认 100")
args = parser.parse_args()

# RANK/WORLD_SIZE/LOCAL_RANK 由 torchrun 提供，用于进程编号。
rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
local_rank = int(os.environ["LOCAL_RANK"])
devices = [int(value) for value in args.devices.split(",")]
transport = tuple(args.transport.split(",")) if "," in args.transport else args.transport

with clock.Session(rank=rank, world_size=world, device=devices[local_rank],
                   endpoint=args.endpoint, domain=args.domain,
                   transport=transport) as session:
    result = session.synchronize()
    target = session.deadline_after(500_000_000)
    timing = session.sleep_at(target).read()
    print(json.dumps({
        "rank": rank,
        "protocol": result.protocol,
        "reference_path": result.reference_path,
        "transport_by_peer": result.transport_by_peer,
        "valid_samples": result.local.valid_samples,
        "offset_cycles": result.local.offset_cycles,
        "generation": result.generation,
        "missed_deadline": timing.missed_deadline,
    }), flush=True)
```

`torchrun` 只负责启动进程及提供 rank 信息；示例不调用 `init_process_group`。clock 的控制交换由同域 TileXR Host bootstrap 完成，不创建 Gloo 域。

同机双卡：

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=2 demo_clock.py \
  --devices 6,7 --endpoint 127.0.0.1:10067 --transport memory
```

双机四卡，在两台主机上分别启动以下命令，将 `<rank-0-host-ip>` 替换为第一台主机的可达 IPv4：

```bash
# 第一台主机：rank 0、1
torchrun --nnodes=2 --node-rank=0 --nproc-per-node=2 \
  --master-addr=<rank-0-host-ip> --master-port=29567 \
  demo_clock.py --devices 6,7 --endpoint <rank-0-host-ip>:10067 --transport memory
```

```bash
# 第二台主机：rank 2、3
torchrun --nnodes=2 --node-rank=1 --nproc-per-node=2 \
  --master-addr=<rank-0-host-ip> --master-port=29567 \
  demo_clock.py --devices 6,7 --endpoint <rank-0-host-ip>:10067 --transport memory
```

上述尖括号内容是占位符，执行前必须替换；29567 为启动器端口，10167 为本例 clock 的实际端口，两者分别保持可达。`--transport urma` 可用于强制 URMA；`--transport auto` 或 `--transport memory,urma` 用于自动选择。

## MTE、URMA 与自动选择

| 配置 | 行为 |
| --- | --- |
| `transport="memory"` | 只允许 memory/MTE，要求可形成双向可达的校准树；memory 可跨 server |
| `transport="urma"` | 强制使用 URMA，需要可用的网络资源和有效的设备/拓扑配置 |
| `transport=("memory", "urma")` | 在允许集合内选择，优先小消息的 memory 路径 |
| `transport="auto"` | 优先 memory，必要时初始化可用网络；RDMA 还需额外显式 NIC/ABI 参数 |

URMA 在每台主机上需能读取适合本机的 `/etc/hccl_rootinfo.json`，以及其中 `topo_file_path` 指向的拓扑文件。容器部署时将现场文件以只读方式挂载到对应路径；这些文件不包含在安装包中，不由包生成或覆盖。

通过 `result.parent_ranks`、`result.edge_transports`、`result.reference_path` 和 `result.transport_by_peer` 查看实际选路。`auto` 或允许 MTE+URMA 不代表两类网络一定同时参与；若 memory 已连接全部节点，会全部选择 memory，并保持原生 memory 星形采样路径。

## 参数、结果与业务 stream

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `rank`、`world_size` | 必填 | 2..128 个 rank，rank 从 0 开始；本次实测双 rank 和四 rank |
| `device` | 当前 NPU | 传入本进程有效设备编号 |
| `endpoint`、`domain` | `127.0.0.1:10067`、`0` | 实际控制端口为基础端口加 domain |
| `transport` | `auto` | 三类传输之一或非空允许集合 |
| `samples`、`warmup_samples` | `128`、`32` | 正式采样 4..256，预热 0..256 |
| `timeout_ms` | `5000` | 校准和 Host 控制交换超时；不保证缺失 peer 时 bootstrap 的总耗时 |

安装包没有写死为四卡。`world_size=32` 在接口的 2..128 范围内，Host 计划、边表和结果数组也按该范围处理。**本轮 NPU 实测仅到四 rank，不能保证未经验证的 32p 环境一定成功。** 32p 还需验证所有节点的网络、注册资源、启动顺序、校准耗时及超时设置；Host 规模检查不能替代这些验证。

启动 32p 时，将 `torchrun` 的 `nnodes × nproc-per-node` 配置为 32，并让 `--devices` 包含每机参与进程对应的全部设备编号。例如四机各八进程可使用 `--nnodes=4 --nproc-per-node=8 --devices 0,1,2,3,4,5,6,7`，各机 `--node-rank` 分别为 0..3；这只是启动方式示例，尚未实测。

`synchronize()` 阻塞完成采样，默认使用内部 stream，先排空 Session 用过的 stream。`now()` 同步返回参考 cycle；`deadline_after(delay_ns)` 是所有 rank 必须进入的集合调用，选取 rank 0 打点加延时的共同目标。延时需覆盖控制交换、提交与排队耗时。

等待业务 stream 时传入 `session.sleep_at(target, stream=business_stream)`；后续同 stream 的任务排在等待之后。`WaitRecord.read()` 同步并回读记录。`missed_deadline=True` 表示 kernel 进入时目标已经到期，等待会立即放行，需增大目标延时或检查业务队列。

使用创建线程及相同 NPU 调用 Session/记录。`with` 和可重复调用的 `close()` 排空已用 stream 并释放本 Session 持有的资源，不 finalize PyTorch 的全局 runtime；等待记录可在 Session 关闭后读取。不要在未关闭时直接丢弃对象。某 rank 失败时应停止该任务的后续提交并共同收尾，不单独重跑一个 rank 继续使用旧域。

## 验证范围与限制

测试摘要见同目录 `TEST_REPORT.md`。本安装包提供 offset 校准和等待，不包含 `tilexr.clock_drift`；graph capture、RDMA 数据面、任意异构 NIC 子域自动拆域及长期稳定性尚未验收。

结果对齐到 rank 0 的设备 cycle 时间轴，不提供 UTC 校时。`error_bound_cycles` 是最小 RTT/2 派生指标，多跳时累加各边指标，不能当作同一物理时刻的实测绝对误差。本轮流程测试不重新测量物理残差。

多跳情况下，`local_samples` 相对父节点，最终 `offset_cycles` 已组合到 rank 0；每条边的模型均假定相同 cycle 频率，仅修正 offset。原生 provider 当前仍按全参与域初始化，需要参与该 transport 的节点兼容；任意异构子域的自动拆域不在本版范围内。

安装失败时先核对 Python 3.12、aarch64 和 wheel 文件名；缺少 `libascendcl.so`/`libruntime.so` 时核对 CANN 环境；URMA 建链失败时核对设备编号、现场 RootInfo、拓扑文件及网络能力。各 rank 必须使用相同采样参数、允许传输集合和调用顺序。
