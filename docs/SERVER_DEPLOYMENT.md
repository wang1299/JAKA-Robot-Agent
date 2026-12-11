# 服务器部署与地图工作进程

> 以下记录用于配合单独部署的模型服务与 BoxFusion 建图服务。相关服务器工作进程保存在各自部署环境。

## 三种服务不能混为一谈

1. 视觉模型接口：树莓派通过本机 8000 转发访问，当前参考模型 MiniCPM-V-4.6。
2. Agent 决策接口：树莓派通过本机 8001 转发访问，当前参考模型 Qwen3.5-9B。
3. 地图工作进程：接收已提交的 RGB-D，建立局部图，等待人工审核，再维护版本化的地图。

网页能打开，不表示模型端已启动；模型端正常，也不表示地图 worker 正在运行。此仓库不捆绑模型权重、完整推理服务或 BoxFusion 工程。

## 模型接口

当前模型服务器为 `MODEL_SSH_USER@MODEL_SSH_HOST`（Tailscale，SSH 22），使用一张 RTX 5090 D 32GB。两个模型保留各自现有环境、权重和 BF16 精度，共享物理 GPU 0；服务只监听服务器本机 `127.0.0.1`，由树莓派通过 SSH 转发访问。

在该服务器执行：

```bash
bash /home/admin1/MiniCPM/Code/start_serve.sh start
bash /home/admin1/Qwen3.5-9B/Code/start_qwen35.sh start
```

视觉模型位于 `/home/admin1/MiniCPM/Model/MiniCPM-V-4.6`，Agent 模型位于 `/home/admin1/Qwen3.5-9B/Model/Qwen3.5-9B`。本仓库不包含这些权重或完整环境，上述命令适用于已有环境。

两个启动脚本各自调用其 `Code/serve_local_models.py`（源文件为 `deploy/server/serve_local_models.py`）。该入口修正当前 Transformers 5.17 对本地模型的 `/v1/models` 登记：返回实际配置的本地模型路径，不依赖下载缓存目录；不修改模型权重或生成流程。复制入口文件到其他机器时，应先核对当地 Transformers 接口版本。

```bash
curl --fail --max-time 10 http://127.0.0.1:8000/v1/models
curl --fail --max-time 10 http://127.0.0.1:8001/v1/models
```

`/health` 与模型列表正常后，还应测试一次文字工具协议和一次图像理解。单次请求通过不代表持续并发、长上下文或真机验收通过；共享显卡时按实际输入长度和图片数量检查显存峰值。

## 地图服务器所需外部工程

本节仍指原多卡服务器上的地图工作进程；2026-11-24 的切换仅迁移视觉和 Agent 模型，没有迁移 BoxFusion、地图队列、GPU 5 绑定或地图语义接口。

当前参考路径 `/home/lpq/3D_Code-local`、Python `/home/lpq/anaconda3/envs/flt/bin/python`。应使用现场完整工程，而不是把客户端仓库误当作 BoxFusion 全量源码。

该工程至少需要现有的：

```text
BoxFusion/batch_demo.py
BoxFusion/config/online.server-qwen9b.yaml
BoxFusion/models/cutr_rgbd.pth
BoxFusion/models/open_clip_pytorch_model.bin
batch_replay.py
update_map.py
map_pipeline.py
map_update_protocol.py
map_version_store.py
incremental_map.py
map_visibility.py
```

外部工程自身的依赖也必须完整可用。上述文件、权重和环境不是本次发布新生成的内容。`task_map_build.py` 会调用真实 batch_demo/replay，不包含伪建图替代实现。

将本仓库下列适配文件同步到该工程的根目录；先停止该地图 worker，备份旧文件，保留它原有的其他代码、配置、权重及结果：

```text
task_map_server.py
task_map_build.py
task_map_changes.py
task_map_review.py
map_update_common.py
robot_capture_timing.py
robot_stationary_capture.py
robot_object_names.py
start_task_map_worker.sh
```

`map_pipeline.task-updates.json` 与 `task_map_visibility.json` 属于现场配置，初装时核对，更新时不要覆盖服务器已有版本。

## 配置核对

`map_pipeline.task-updates.json` 定义：

- `repo_root`：完整外部工程。
- `captures`、`batches`、`results_dir`、`output_root`、`base_map`：专属于 `task_map_updates` 的路径，不能指向另一实验队列。
- `config`、`model_path`、`clip_path`：实际 BoxFusion 配置和权重。
- `semantic_base_url`、`semantic_model`：建图语义通道的真实模型服务。
- `coordinate_frame_id`、`verified_base_map_sha256`：与树莓派正式采集绑定的坐标系和基线身份。
- `absence_mode`：当前正式适配器强制 disabled，不因漏识别自动归档旧物体。

首次有效批次提供的基线必须通过校验，worker 不悄悄初始化空地图。1280×800、毫米深度和相机内参仍须满足采集合同。部署到新场地要重新核对，不能只复制旧场地的 verified 字段。

树莓派 `map_update_config.json` 中 SSH 用户、端口、密钥、known_hosts、远端 Python/入口及 queue_root 必须与这里一致。运行用户需对对应队列和结果目录有权限；不能通过关闭主机公钥校验绕过错误。

## 启动地图工作进程

先预检，不启动 GPU 建图：

```bash
cd /home/lpq/3D_Code-local
bash start_task_map_worker.sh --check
```

若返回 blocked，检查 problems，先补齐外部依赖、路径、标定与模型服务，不反复启动推理。`--check` 不是一次真实建图验收。

确认本机 5555 未被另一建图流程占用，再在独立终端前台启动：

```bash
cd /home/lpq/3D_Code-local
JAKA_MAP_GPU=<GPU_UUID> bash start_task_map_worker.sh --run
```

该 UUID 是现有参考服务器物理 GPU 5 的绑定，用 UUID 避免 CUDA 排序变化。其他服务器先用 `nvidia-smi -L` 核对，再指定自己的 UUID。进程内 GPU 会成为逻辑 `cuda:0`，不是让程序再选 `cuda:5`。不要因此改动视觉/决策模型服务占用的 GPU。

脚本还允许通过 `JAKA_MAPPING_PYTHON`、`JAKA_MAPPING_PROFILE`、`JAKA_MAPPING_QUEUE` 覆盖环境/配置/队列；改路径时三者必须一致。脚本默认 CUDA_HOME 为现场 `/usr/local/cuda-12.8`，新机器按实际环境覆盖。

## 查询与关闭

带真实任务 ID 查询服务器已有任务：

```bash
/home/lpq/anaconda3/envs/flt/bin/python task_map_server.py status \
  --root /home/lpq/3D_Code-local/task_map_updates \
  --task-id <真实任务ID>
```

任务 ID 必须来自原任务卡，不使用局部对象编号替代。网页也会显示上传、建图、待审核、合并和结果状态。

停止时在该 worker 原终端按 Ctrl+C；不要广泛结束 Python/CUDA 进程。再次启动会沿已有队列/审核状态恢复，不应重新推理已经封存的局部图。确认审核结果后由 worker 合并，不另行运行旧的无人审核增量合并流程。

地图版本和变更在 `results_dir` 指定的版本存储中，服务器还保存每任务的 jobs、reviews、deliveries 和回退记录。不要通过删除队列目录解决等待状态，否则会损坏审核与地图血缘。
