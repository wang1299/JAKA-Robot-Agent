# 从一张参考图读懂 JAKA Robot Agent

[项目首页](../README.md) · [功能清单](FEATURES.md) · [运行指南](STARTUP.md) · [测试](../tests/)

打开[寻物录像](https://github.com/wang1299/JAKA-Robot-Agent/releases/download/showcase-2026.12.17/JAKA-Object-Search.mp4)，从机器人转向储物柜的那一刻往前看。系统需要先决定去哪找，再决定眼前的东西能否和参考图对应。这两次判断分别依赖已有地图和现场照片。

## 读一条任务

```mermaid
flowchart LR
    UI["JAKA Vision"] --> API["HTTP 接口"]
    API --> A["会话、工具与规划"]
    A --> T{"用户确认任务？"}
    T -->|确认且底盘可用| E["任务执行器"]
    T -->|取消| X["结束"]
    E --> D["底盘导航"]
    D --> P["沿途抓拍与到点核验"]
    P -->|还需查找| E
    P -->|确认目标| R["返回位置与观测证据"]
    R --> UI
```

| 看录像时的问题 | 代码入口 | 可以核对什么 |
| --- | --- | --- |
| 用户的参考图和指令从哪里进入？ | [浏览器](../frontend/vision/robot_web_page.html) → [请求处理](../src/jaka_robot/web/server.py) → [会话状态](../src/jaka_robot/web/state.py) | 图片、任务和当前会话如何关联 |
| 如何决定去哪里？ | [工具定义](../src/jaka_robot/agent/skills.py) · [路线候选](../src/jaka_robot/agent/routing.py) · [规划器](../src/jaka_robot/agent/planner.py) | 哪些目标来自地图，何时需要澄清或确认 |
| 谁真正下发动作？ | [RobotTaskManager](../src/jaka_robot/web/tasks.py) → [PlanExecutor](../src/jaka_robot/navigation/executor.py) → [底盘驱动](../src/jaka_robot/navigation/chassis.py) | 任务状态、动作顺序、取消和停车 |
| 为什么能回看一次判断？ | [相机](../src/jaka_robot/perception/camera.py) · [视觉判断](../src/jaka_robot/perception/vision.py) · [观测记录](../src/jaka_robot/perception/journal.py) · [会话存储](../src/jaka_robot/agent/memory.py) | 参考图、现场照片、模型响应和任务记录 |
| 移动抓拍晚于到点返回时会怎样？ | [寻物回归用例](../tests/test_find_replay_fix.py) | 结果归属、失效条件和异常输出的处理 |

## 从采集到再次检索

```mermaid
flowchart TD
    W["建图工作台"] --> L["激光 SLAM"]
    W --> C["RGB-D 与位姿"]
    L --> B["配准、校验与批次封存"]
    C --> B
    B -->|配置计算端后| F["BoxFusion 批次重建"]
    F --> M["拟物体地图"]
    B -->|同一坐标系| S["原始照片与深度"]
    M --> Q["物体检索"]
    S -->|注册后按需重搜| G["GPU · SAHI + Grounding DINO"]
    G --> Q
    S --> V["彩色点云与三维漫游"]
```

- [工作台](../src/jaka_robot/mapping/workbench.py) 提供独立的设备端网页。[激光匹配](../src/jaka_robot/mapping/slam/laser.py)、[栅格更新](../src/jaka_robot/mapping/slam/occupancy.py) 和 [RGB-D 采集](../src/jaka_robot/mapping/rgbd/) 各有独立模块。
- [工作台批次](../src/jaka_robot/scene_graph/boxfusion/jobs.py) 按配置提交封存数据。[Agent 增量更新](../src/jaka_robot/scene_graph/updates.py) 有自己的队列和[审核逻辑](../src/jaka_robot/scene_graph/review.py)。导航栅格启用、物体图审核和历史重搜是三个独立操作。
- [检索客户端](../src/jaka_robot/retrieval/client.py) 与 [GPU 服务](../src/jaka_robot/retrieval/sahi/server.py) 核对数据版本。检索结果保留原图和分数，供人工核实。相关配置见[检索部署](RETRIEVAL.md)。
- [点云融合](../src/jaka_robot/reconstruction/reconstruct_atlas.py) 使用已配准的 RGB-D 帧。[InfiniSplat v3](INFINISPLAT_V3.md) 使用独立的计算环境和分块流程。外部引擎、模型和完整现场数据需要单独准备。

## 目录与运行边界

| 目录 | 主要内容 |
| --- | --- |
| [src/jaka_robot/](../src/jaka_robot/) | Python 源码。模块按 Agent、感知、导航、采集建图、场景图、检索、重建和 Web 分组 |
| [frontend/](../frontend/) | Vision、建图工作台和共用图标。页面由各自的服务提供 |
| [configs/](../configs/) | 建图数据协议。现场凭据和设备配置保存在部署环境 |
| [deploy/](../deploy/) | 树莓派和计算端服务模板、SSH 队列入口 |
| [scripts/](../scripts/) | SSH 隧道、历史数据导入和静态视图导出 |
| [demo/](../demo/) · [tests/](../tests/) | 离线样例与无需机器人即可运行的回归用例 |

### 旧入口速查

| 旧文件 | 当前入口 | 实现 |
| --- | --- | --- |
| `robot_web.py` | `python main.py vision` | [web/](../src/jaka_robot/web/) |
| `rgbd_collector/jaka_step.py` | `python main.py mapping` | [工作台](../src/jaka_robot/mapping/workbench.py) |
| 根目录的 `jaka_step.py` | `python main.py legacy-capture` | [旧版手动采集](../src/jaka_robot/mapping/legacy_capture.py)，需外部采集环境 |
| `qwen_planner.py` | `python main.py planner cmds` 打印指令示例 | [规划](../src/jaka_robot/agent/planner.py) · [底盘](../src/jaka_robot/navigation/chassis.py) · [视觉](../src/jaka_robot/perception/vision.py) |
| `task_map_server.py` | `python main.py map-queue` | [队列](../src/jaka_robot/scene_graph/boxfusion/queue.py) · [SSH 单脚本入口](../deploy/server/map_queue.py) |
| `tools/atlas_gpu/search_server.py` | `python main.py retrieval` | [SAHI 服务](../src/jaka_robot/retrieval/sahi/) |
| `tools/reconstruct_atlas.py` | `python main.py pointcloud` | [重建](../src/jaka_robot/reconstruction/) |

同一份代码可部署在不同设备上。[命令表](../src/jaka_robot/cli.py) 只加载被选中的入口。[路径配置](../src/jaka_robot/paths.py) 从源码位置解析页面、协议和演示数据，命令行传入的数据目录以调用时的工作目录为基准。相对的环境变量 `JAKA_WEB_GRAPH` 则以仓库根目录为基准。
