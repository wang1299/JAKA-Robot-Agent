# JAKA Robot Agent

2026 年 12 月 11 日的树莓派端源码快照，包含 JAKA Vision 聊天与任务规划、机器人导航、参考图寻物、拟物体地图，以及独立的 SLAM 建图和 RGB-D 采集工作台。

| 功能 | 入口 |
| --- | --- |
| Agent 网页 | `robot_web.py` |
| 独立建图工作台 | `rgbd_collector/jaka_step.py` |
| RGB-D 相机中继 | `rgbd_collector/camera_relay.py` |
| 模型服务转发 | `tunnel.sh` |

## 启动和操作

- 确认两路模型和 SSH 转发后，在树莓派前台运行 Agent。另一台电脑也可以按同一流程接入。[Agent 启动流程](docs/STARTUP.md)
- 连接机器人无线网络后可访问 9002 端口的建图工作台。自动抓拍默认间隔 1 秒。[独立建图工作台](docs/OPERATIONS.md#11-独立建图工作台)
- 单卡服务器同时提供 MiniCPM、Qwen 和 BoxFusion 增量建图。拟物体地图更新使用 982 基线队列。[服务器部署](docs/SERVER_DEPLOYMENT.md)

[快照清单](SOURCE-SNAPSHOT.json) 记录了导出的源码及发布时的调整。项目来源为 [Zhu-Yakun/JAKA-Robot](https://github.com/Zhu-Yakun/JAKA-Robot)。
