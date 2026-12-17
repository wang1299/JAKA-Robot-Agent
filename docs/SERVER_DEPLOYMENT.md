# 服务器部署与地图工作进程

## 单卡模型服务

树莓派通过独立的 SSH 隧道访问服务器上的两路模型。8000 端口运行 MiniCPM 视觉服务，8001 端口运行 Qwen3.5-9B Agent 服务。以下是当前服务器上的实际启动脚本。

```bash
bash $HOME/MiniCPM/Code/start_serve.sh start
bash $HOME/Qwen3.5-9B/Code/start_qwen35.sh start

curl -fsS --max-time 10 http://127.0.0.1:8000/v1/models
curl -fsS --max-time 10 http://127.0.0.1:8001/v1/models
```

模型名称以各自接口返回的 `id` 为准。正常使用优先由树莓派上的 `jaka-model-tunnel.service` 维护隧道。首次配置手动转发时，先确认这两个本地端口可用，再在树莓派设置连接参数。

```bash
cd /home/pi/jaka-robot
JAKA_MODEL_SSH_USER=model-user JAKA_MODEL_SSH_HOST=model-host bash scripts/tunnel.sh foreground
```

替换服务器用户名和地址，并使用现场已经核对过的 SSH 主机密钥。可通过 `JAKA_MODEL_SSH_IDENTITY` 指定当前操作者的私钥路径。

## BoxFusion 增量建图

**新目录的入口**　新部署在完整仓库中执行 `python main.py map-queue --help`。命令行可用 `python main.py map-queue` 替换下文示例的 `./server-run app/task_map_server.py`，保留后面的操作和参数。在 BoxFusion 环境里运行，并把包含 `incremental_map.py` 和 `map_pipeline.py` 的外部工程目录加入该环境的 Python 搜索路径。

**树莓派通过 SSH 调用时**　协议只传入一个脚本路径，配置里的 `server.entrypoint` 应填写计算端 [deploy/server/map_queue.py](../deploy/server/map_queue.py) 的绝对路径，`server.profile` 应指定实际配置路径。入口会调用同一队列模块。原有服务器仍使用下方的现场路径，已配置的专用通道无需随展示仓库改动。


树莓派 `map_update_config.json` 的地图服务器指向现用单卡服务器，使用 982 基线专属队列。与视觉和 Agent 推理共用机器，各自通过自己的接口或队列工作。

| 项目 | 当前服务器配置 |
| --- | --- |
| 队列根目录 | `$HOME/jaka-map-982/queue` |
| 基线文件 | `$HOME/jaka-map-982/queue/baseline/zmq_scene_graph.json` |
| 工作进程入口 | `$HOME/jaka-map-982/app/task_map_server.py` |
| 工作进程配置 | `$HOME/jaka-map-982/profile.json` |
| BoxFusion 工程 | `$HOME/JAKA-THOR/3D_Code-local` |
| Python 环境 | `$HOME/JAKA-THOR/envs/boxfusion/bin/python` |

首次部署时，核对 BoxFusion 权重、语义模型入口、采集标定、SLAM 坐标系与 982 基线记录。树莓派端的 `map_update_config.json` 中，SSH 连接、远端 Python、入口与 `queue_root` 应和现场服务对应。基线、结果和审核记录都保存在该队列内。

### 前台启动队列

在**单卡服务器**上执行。已有工作进程时使用现有进程。以下命令使用现场的 `server-run` 载入 BoxFusion 环境。

```bash
cd $HOME/jaka-map-982
./server-run app/task_map_server.py worker \
  --root $HOME/jaka-map-982/queue \
  --profile $HOME/jaka-map-982/profile.json \
  --execute --watch
```

排查前先核对单卡显存是否够用。任务确认结束后，可在原启动终端按 `Ctrl+C` 结束工作进程。

### 查询任务和审核

在 Agent 任务卡中手动提交已经封存的采集批次。服务器完成局部建图后，在网页核对候选物体和证据，确认后合并。当前配置禁用自动删除旧物体。

在单卡服务器上查询某个已提交任务时，把 `TASK_ID` 换成原任务卡中的真实任务编号。

```bash
cd $HOME/jaka-map-982
./server-run app/task_map_server.py status \
  --root $HOME/jaka-map-982/queue \
  --task-id TASK_ID
```

### BoxFusion 离线回放

`BoxFusion-ZMQ-source.zip` 中的 `RUNNING.zh-CN.md` 说明如何读取封存的 RGB-D 与位姿、通过 ZMQ 回放并导出场景图。按压缩包里的说明配置离线环境及模型权重，输出放到独立目录。Agent 网页的正式地图更新使用上面的 982 队列和人工审核流程。

## 独立工作台的批次提交

上面的脚本和服务路径是已经部署好的主机示例。仓库包含 [队列入口](../src/jaka_robot/scene_graph/boxfusion/queue.py)、[局部建图适配器](../src/jaka_robot/scene_graph/boxfusion/build.py) 和 [模型目录适配器](../deploy/server/serve_local_models.py)。模型启动脚本、服务器环境、BoxFusion 引擎及其发布模块需在计算端另行准备。

工作台通过 `python main.py mapping --boxfusion-profile /path/to/profile.json` 开启封存后的批次建图。默认服务模板没有配置这个选项。配置字段由 [BoxFusionJobs](../src/jaka_robot/scene_graph/boxfusion/jobs.py) 读取。

| 字段 | 作用 |
| --- | --- |
| `host`、`port`、`identity` | 授权的 SSH 目标、端口和私钥路径。使用已验证的主机密钥 |
| `remote_directory`、`python` | 服务器批次根目录与计算环境解释器 |
| `repo`、`config`、`semantic_model` | BoxFusion 工程位置、运行配置和语义模型参数 |
| `device`、`interval` | 计算设备和回放间隔，按部署设置 |
| `sahi` | 可选的批次后处理，包含本地解释器和权重路径。交互式单卡重搜使用[独立服务](RETRIEVAL.md) |

[远程执行器](../src/jaka_robot/scene_graph/boxfusion/remote.py) 依赖计算端已有的 `map_update_protocol` 和 `update_map`。这条路径需要允许受控的远程执行与文件传输。仅能提交 Agent 增量任务的专用密钥不能直接复用。新批次应先在独立目录核验回执与场景图。
