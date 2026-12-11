# JAKA Robot Agent

2026 年 12 月 11 日的树莓派端源码快照，包含 JAKA Vision 聊天与任务规划、机器人导航、参考图寻物、拟物体地图，以及独立的 SLAM 建图和 RGB-D 采集工作台。

| 功能 | 入口 |
| --- | --- |
| Agent 网页 | `robot_web.py` |
| 独立建图工作台 | `rgbd_collector/jaka_step.py` |
| RGB-D 相机中继 | `rgbd_collector/camera_relay.py` |
| 模型服务转发 | `tunnel.sh` |

## 启动

树莓派需要安装 [依赖](requirements.txt)、与设备匹配的 Orbbec SDK，并准备自己的场景图、标定和模型接口配置。语音功能还需要 [语音依赖](requirements-voice.txt)及本地语音模型。

```bash
python -m pip install -r requirements.txt
python robot_web.py --host 127.0.0.1 --port 8080
```

在 Agent 目录放置现场地图 `zmq_scene_graph.json`，或用 `JAKA_WEB_GRAPH` 指定地图。模型接口可通过 `model_config.json` 或环境变量配置。需要 SSH 转发时，设置 `JAKA_MODEL_SSH_USER` 和 `JAKA_MODEL_SSH_HOST` 后运行 `bash tunnel.sh start`。

建图工作台通过 [服务定义](deploy/raspberrypi/) 启动。安装前根据现场网络、相机和数据目录调整服务参数，建立工作台登录文件，并核对树莓派和底盘连接。相机与建图数据由运行环境单独保存。

部署细节见 [启动流程](docs/STARTUP.md) 和 [操作手册](docs/OPERATIONS.md)。[快照清单](SOURCE-SNAPSHOT.json) 记录了导出的源码与发布时的调整。项目来源为 [Zhu-Yakun/JAKA-Robot](https://github.com/Zhu-Yakun/JAKA-Robot)。
