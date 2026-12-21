# EP16 带宽与校时验证

在两台兼容的 Ascend950 主机上运行 EP16；每台使用 8 张卡，测试提交由运行清单固定记录。
三类用例均通过，16 个 rank 正常退出，收尾确认两台本任务进程残留均为0。

每项10轮预热、30轮正式采样、1轮详细打点。每项核对480个有效rank样本，
三项共48份完整Trace。运行输出中的 `summary.json`、`summary.csv` 和 Profile 文件保存每轮指标。

## 环境与规格

| 项目 | 本次配置 |
| --- | --- |
| 主机 | 两台兼容主机，各 8 卡 |
| NPU | Ascend950DT，驱动26.3.0.b061 |
| 容器环境 | CANN9.3.0.P257，Python3.12.13，torch2.10.0、torch_npu2.10.0.post7 |
| Host编译 | CANN HCC GCC14.3，系统GCC12缺少所需format头文件 |
| 输入 | 每卡64个token，TopK6，5120 B/token，目标rank互异且均衡 |
| 实际路由 | 仅执行跨机8个peer，每peer24行，每卡192行、983040 B |
| 并行度 | 每卡16个AIV worker，每个12行 |
| Hybrid | URMA/MEM各8个worker，每peer各12行 |
| 校时 | TileXR0.3.0 wheel，显式 --clock-backend tilexr，无Drift |

业务通信使用DeepGEMM Jetty、SymmBuffer和MTE。TileXR仅负责独立校准与同stream定时放行。
包安装于各节点本任务的site目录，没有替换系统包。两台加载的时钟扩展SHA256均为
0de6f9e3671b30855bd5e4a2f8280811f363d27ff7ea6aa6b8eb7ee73ed05ba2。

## 带宽结果

| 用例 | P50耗时 μs | P95耗时 μs | P50 GB/s/rank | 最慢rank Event P50 μs |
| --- | ---: | ---: | ---: | ---: |
| MEM | 26.6405 | 27.3012 | 36.9002 | 27.1910 |
| URMA | 19.6800 | 21.2626 | 49.9512 | 20.2660 |
| Hybrid50% | 27.3250 | 27.9628 | 35.9758 | 27.9115 |

主耗时为校正到rank0时间轴后的最晚worker发送完成减最早worker开始。
URMA等最终CQE，MEM等最终MTE3完成。每卡带宽为983040/(耗时μs×1000)。
每轮先算带宽，再对30轮取中位数。Event口径采用各rank耗时的最大值作辅助对照。

此规格下纯URMA带宽最高，固定50%混合未取得收益。该结论仅覆盖本次小BS、热源工作集、
固定核数和路由。未扫描比例、QP数、token行宽或更大规模，也未测完整MoE吞吐。

按用户要求，目标16卡连续空闲5秒、启动前复查后启动，运行中出现其他占用继续执行。
控制器保存了interference_observed/performance_contended标记。最后一次记录中的部分
被标记PID与本任务采样PID重合，归属读取可能与进程退出竞争，无法单凭此标记证明正式采样
持续受到外部任务竞争。本报告保留标记，不宣称这是独占环境带宽。

## 校时记录

| 用例 | 每轮启动极差P50 μs | 校正后release极差P50 μs | 每轮最大RTT/2指标P50 μs | RTT/2最大值 μs |
| --- | ---: | ---: | ---: | ---: |
| MEM | 0.1215 | 0.008 | 1.3530 | 1.702 |
| URMA | 0.1345 | 0.008 | 1.3550 | 1.701 |
| Hybrid | 0.0820 | 0.008 | 1.3555 | 1.703 |

每次调用重新校准，验证共同reference，拒绝错过deadline的轮次。
release极差和RTT/2都是协议观测指标，不能当作实际物理同步误差或精度证明。
没有外部硬件真值或独立残差验证，本次没有测量端到端接收可见性。

## 分段记录

下面为单轮Profile中每worker累计阶段耗时的均值，跨16卡所有该路径worker统计。
URMA每worker构造两批，MEM每worker搬运12行。均值已累计重复事件，
不能把不同worker、不同路径的阶段相加解释为全局关键路径。

| URMA阶段 | 均值 μs/worker |
| --- | ---: |
| Jetty初始化 | 5.840 |
| WQE buffer等待，两批累计 | 0.055 |
| WQE构造，两批累计 | 1.986 |
| SQ Copy下发，两批累计 | 0.261 |
| SQ Copy完成等待，两批累计 | 0.227 |
| SQ Head、屏障与Doorbell，两批累计 | 0.267 |
| 最终CQ等待 | 9.602 |

| MEM阶段 | 均值 μs/worker |
| --- | ---: |
| 初始化 | 0.025 |
| UB credit等待，12行累计 | 1.999 |
| MTE2下发，12行累计 | 0.548 |
| MTE2→MTE3依赖，12行累计 | 0.820 |
| MTE3下发，12行累计 | 0.509 |
| 最终MTE3排空 | 10.795 |

本用例每核仅12个WRITE，启动前检查SQ容量，没有实际SQ空间等待循环。
CQ等待与WQE写入SQ的完成等待已独立打点。阶段描述软件提交边界，
MTE异步执行允许重叠，不能据此直接推算链路忙时。

Profile总时间分别为MEM26.231、URMA20.426、Hybrid27.573 μs。
相对Performance中位数分别为0.9846、1.0379、1.0091倍。每项仅1轮Profile，
该比值混合了采样波动与打点开销，不能当作稳定开销估计。

## 原始记录与复现

两台节点分别在任务专属目录下保存 `measure-v1/rankNN` 输出。
每rank目录有manifest、逐轮JSONL、profile原始记录、Trace、summary JSON及CSV。
节点父目录的measure-harvest.json保存逐节点核对摘要和48份Trace的哈希。
控制器目录中的 `result.json` 保存资源准入、运行状态和清理回执。
原始大文件由运行环境按任务目录保存；提交只包含可复现的程序、接口约定和使用说明。

两台分别执行README中的torchrun命令，并追加以下参数。

    --clock-backend tilexr --clock-endpoint "$MASTER_ADDR:49716"     --clock-domain 100 --clock-transport memory     --warmups 10 --samples 30 --profile-samples 1

MASTER_PORT本次为49548。复现前确认端口可用，使用新的输出目录和run ID。

既往失败记录仍保留，包含脚本传输转义、Windows CRLF、UB State声明编译错误、
系统GCC缺少format、外部占用后停止和启动锁目录复用。本次成功记录对应上述明确提交，
没有将旧失败轮或被中止轮混入30轮结果。


## Perfetto轨道修正

初版Trace将worker 0–15直接用作thread ID，跨rank复用且包含0。
Perfetto的线程身份及tid=0处理会导致轨道归属冲突，实际观察到rank01的worker 1
显示两条重叠INIT。使用Trace Processor的16进程复现确认了此问题。

导出器现使用1000 + rank × 16 + worker作为thread ID，逻辑worker保存在事件args。
七项CPU检查通过，并用Trace Processor导入16 rank的合成Trace，确认256条worker轨道
均只有一个INIT，rank01的16个worker均独立。现有合并文件从原始Trace重新生成，
仅调整线程标识与展示元数据，不改原始时间戳、带宽样本或校验结果。

## MEM目标分组与incast对照

逐peer检查原始Trace后，两个节点的目标本地卡号0–3平均约4 μs，目标本地卡号4–7
平均约25 μs。Rank0、Rank1、Rank4轮转worker后，快慢关系继续跟随目标peer。
初始的same-half/opposite-half平均值约14.6–15.0 μs，不支持仅按发送与接收卡号
是否位于同一半组来解释差异。

为检查incast是否为必要条件，基于测试提交制作独立诊断副本，每次固定一个worker、
发送12行共60 KiB，对比目标Rank8（节点1本地卡0）和Rank12（节点1本地卡4），
再将发送者从Rank0一个增加到Rank0–7共八个。其余rank仍参与通信域和TileXR校时，
不发送业务payload。每项3轮预热、10轮采样，逐字节检查独立接收槽位。

| 活跃发送者 | 目标Rank8 P50 μs | 目标Rank12 P50 μs |
| --- | ---: | ---: |
| 1 | 4.4840 | 25.6015 |
| 8 | 4.8145 | 25.7025 |

四项通过，两台正常退出，本任务进程残留为0。控制器保留占用干扰标记。
诊断run ID为ep16-4abdd6b8-memprobe-run-v1，原始位置与诊断overlay哈希见
对照结果由运行环境保存。这是独立实验副本，
没有把修改后的kernel声称为原benchmark提交本身。

单发送者、单worker时，慢目标仍多出约21.12 μs，说明incast不是出现这一差异的必要条件。
将发送者增加到8个后，Rank12的P50仅增加约0.10 μs。结果把问题收敛到目标相关的
MEM访问路径或接收资源，尚未证明硬件内部的具体机制。

两台设备映射均为device_id=local_id=0..7。实际layer1的CLOS端口配置存在一致的
目标分组，本地卡0–3为0/1、0/2加六个1/*端口，本地卡4–7为1/1、1/2加六个0/*端口。
这与快慢分组相关，但静态配置不证明实际选路或跨域代价。此前返回的layer0链路样例
属于另一层，未将它作为跨机路径归因证据。当前不能进一步断言是二口/六口选路、
跨域访问、缓存行为或映射配置中的哪一项。


## Endpoint交换候选的否定结果

候选提交06119310c538238df262411674b6ff2b75998699按本端报告的带宽系数选择
UB_MEM endpoint，并交换各rank对peer的本端选择，用于填写远端endpoint后再建立channel。
两台Host编译成功，但独立single-worker探针没有消除目标分组差异：

| 活跃发送者 | 目标Rank8 P50 μs | 目标Rank12 P50 μs |
| --- | ---: | ---: |
| 1 | 4.7815 | 25.2750 |
| 8 | 4.9230 | 25.5320 |

每项3轮预热、10轮采样，四项payload检查通过，两台退出0、残留0。
run ID为ep16-4abdd6b8-endpoint-probe-v1，诊断副本在两台各自的
任务专属目录中的 `endpoint-probe-v1`。
控制器保留占用标记，未声称独占性能。此结果不证明endpoint对所有场景无影响，
但不支持把这一候选当作当前差异的修复；已用独立revert提交撤回。

原始Profile的URMA按目标peer统计，纯URMA每worker阶段总时间均值约17.95–18.99 μs，
Hybrid的URMA约16.10–16.71 μs，没有MEM的4/25 μs两组现象。因此当前未修改URMA选路。

参考TileXR发现另一条待验证路径：IPC导入前通过aclrtIpcMemSetAttr设置
ACL_RT_IPC_MEM_ATTR_ACCESS_LINK_UB_MULTI_PORT_PATH。它控制内存映射访问属性，
与HCCL channel endpoint选择不同。DeepGEMM的HCCL远端映射不能直接套用该IPC开关。
现阶段仅作为下一项实验假设，尚未证明能改善此用例；未引入TileXR源码。


## 原生IPC访问属性的否定结果

后续使用相同HCCL allocation和单worker搬运代码，分别经现有HCCL映射、
ACL默认IPC映射、ACL指定UB_MULTI_PORT_PATH的IPC映射访问接收区。
只在独立诊断副本中替换远端offset，未修改主benchmark通信后端，也未引入TileXR源码。

| 路径 | 单发送者到Rank8 P50 μs | 单发送者到Rank12 P50 μs | 8发送者到Rank12 P50 μs |
| --- | ---: | ---: | ---: |
| 原HCCL映射 | 4.6175 | 25.4870 | 25.6200 |
| 默认IPC映射 | 5.0575 | 25.6905 | 未完成 |
| IPC多端口属性 | 4.9355 | 28.6105 | 25.9080 |

每格对应3轮预热、10轮采样，已完成项通过payload检查。默认IPC未完成的第四项遇到
TileXR校准超时-5，首次run整体NOT_PASS。多端口项在新进程中以15秒校时超时重新运行，
4项测量完成、16rank均写出summary，但随后两台进程退出1，故第二次run也整体NOT_PASS。
两次收尾均确认本任务残留0；不能用测量项的PASS替代完整进程退出检查。

这些数据不支持用默认IPC映射或多端口访问属性修复当前快慢分组，亦不证明实际端口选择。
详细 run ID 与状态由运行环境保存。
当前未将该实验实现纳入生产通信后端。
