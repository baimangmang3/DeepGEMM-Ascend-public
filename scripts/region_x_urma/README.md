# Region X EP64 Combine URMA 实验包

固定 Flash H5120 / I2304 / E384 / TopK6 / shared1 / LL，负载为 balanced。
八个节点各八 rank。只测一窗 URMA，MTE 前向只做 BF16 和专家计数对照。
实发跨机行数、profiler timer-off rank-max/min、v4 热态 trace 和审计回执都在一个 RUN。

## 在 .180 宿主机一键运行八档 BS

在此分支的仓库根目录执行：

```bash
bash scripts/run-pr5-ep64.sh
```

脚本用当前 checkout 的提交构建一次 wheel，8 台 `deepep_test` 容器在同一 EP64 会话中依次测试每卡 BS8、16、32、64、128、256、512、1024。跨机 Combine 开启 PR5 双 SQ URMA，同机使用 MTE。每档先逐 rank 对拍 BF16、专家计数和跨机行数，再热身 10 轮、采集 20 轮 timer-off 整核耗时，最后导出一轮 timer v4。八档全部通过后，主机打印各档耗时并在本次任务目录写入 `summary.json`。

默认共享目录为 `/mnt/share/ep64-flash-region-x`，需在宿主机与八台容器中以相同路径挂载。.180 通过宿主机 SSH 在另外七台执行 `docker exec`。数据面地址默认读取主容器的 EP64 部署配置，也可通过 `DATA_HOSTS_FILE` 指定按 rank 排列的八个容器 IPv4 地址，每行一个。宿主机 SSH 目标可通过同序的 `SSH_HOSTS_FILE` 指定。若单独验证 POD Union V5 调度，设置 `UNION_PORT_ORDER` 为八台节点实际物理 Union 端口 ID，以空格分隔。

下方的独立实验包入口默认运行单档 BS1024。

## 构建和封存

在匹配 X 的 Linux aarch64 构建容器中加载 CANN 环境，用有 PyTorch 和 torch-npu
构建依赖的 CPython 3.12。wheel 和实验包目录须是新路径。

```bash
bash scripts/region_x_urma/build_bundle.sh \
  /usr/local/python3.12.13/bin/python /deepep-test/ds-timer-build/main-timer \
  /mnt/share/ep64-flash-region-x/artifacts-timer/urma-ep64-<commit> \
  /mnt/share/ep64-flash-region-x/artifacts-timer/urma-ep64-<commit>-sealed
```

脚本复用仓库的 wheel 构建器，验证源码提交、wheel SHA 和包内 JIT 文件，再一次性发布
封存目录。若只改了允许复用 wheel 的 runner 文件，可以在源码 checkout 直接用
`python3 scripts/region_x_urma/run_once.py --seal-wheel <wheel> --output <新包目录>`。

## 交接与运行

交接前对封存目录实际运行一次下列命令，附加 `--prepare-only`。它核对 SHA，
封存一个新 RUN 和 manifest，返回 `PREPARED`。

```bash
python3 <封存目录>/run_once.py --hosts <预约的八节点文件> --port <预约端口>
```

正式运行需要八个既有可信 SSH 目标和各节点的 `deepep_test` 容器。
如 SSH 目标与容器 IP 不同，传同序的 `--ssh-hosts`。健康门禁默认八卡 OK
且八卡空闲。已获授权的单节点例外传 `--allow-alarm-node <0–7>`。
每次生成新 RUN。失败时看 `launcher-logs/node_*.log`、`control/abort_*.json`
和 abort 回执里的 node-local worker 路径。实机成功以 `summary.json` 完整审计为准。
