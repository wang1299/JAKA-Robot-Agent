# JAKA Robot Agent

**让移动机器人按自然语言指令去现场找物、巡逻、带路，并把判断依据带回来。**

用户上传一张物品照片，系统从地图中选出值得查看的位置。用户确认路线后，机器人沿途抓拍，到点再核验。回看任务时，可以从地图上的物体追到原图、检测框和拍摄位置。

[实机视频](#实机任务演示)　·　[建图工作台视频](#建图工作台离线回放)　·　[下载交互演示](https://github.com/wang1299/JAKA-Robot-Agent/releases/download/showcase-2026.12.17/JAKA-Scene-Replay.zip)　·　[代码导览](docs/ARCHITECTURE.md)　·　[功能与实现](docs/FEATURES.md)　·　[实机操作](docs/OPERATIONS.md)　·　[部署指南](docs/STARTUP.md)　·　[三维重建](docs/INFINISPLAT_V3.md)

## 实机任务演示

左侧是机器人现场实拍，右侧是同一次任务的 JAKA Vision 录屏。可以同时看到机器人如何移动、相机拍到了什么，以及任务卡何时更新。

[![实机任务片段，机器人根据参考图寻找白色瓶子，到电梯口接人并带路](docs/media/tasks.gif)](https://github.com/wang1299/JAKA-Robot-Agent/releases/tag/showcase-2026.12.17)

| 实机录像 · 1080p | 时长 | 关键画面 |
| --- | --- | --- |
| [下载 MP4 · 参考图寻物](https://github.com/wang1299/JAKA-Robot-Agent/releases/download/showcase-2026.12.17/JAKA-Object-Search.mp4) | 01:26 | 上传白色瓶子照片，逐点查找。**01:20** 看机器人转向木质储物柜，对照现场画面和网页返回的位置。 |
| [下载 MP4 · 迎宾带路](https://github.com/wang1299/JAKA-Robot-Agent/releases/download/showcase-2026.12.17/JAKA-Guest-Guide.mp4) | 01:30 | 机器人到电梯口接人。**00:49** 看任务卡中的来客画面，**00:55** 看机器人开始带路，最后到达送客点。 |

两段录像均为实机演示剪辑，已静音并遮挡来客面部和参考照片。迎宾录像记录了早期的语音确认流程。当前版本由操作者在网页上[核对现场照片并确认](https://github.com/wang1299/JAKA-Robot-Agent/blob/main/docs/OPERATIONS.md)，机器人再开始引导。

## 建图工作台离线回放

**[下载《从扫图到寻物》 · MP4 · 1080p · 01:30](https://github.com/wang1299/JAKA-Robot-Agent/releases/download/showcase-2026.12.17/JAKA-Mapping-Workbench.mp4)**　机器人离开办公室后，还能从扫图时留下的照片里找到桌上的绿色纸巾吗？

[![建图工作台离线回放，展示激光扫图、彩色与深度图、物体定位、三维点云和纸巾检索](docs/media/mapping.gif)](https://github.com/wang1299/JAKA-Robot-Agent/releases/download/showcase-2026.12.17/JAKA-Mapping-Workbench.mp4)

| 时间 | 看什么 |
| --- | --- |
| **00:06** | 以 8 倍速回放激光和里程计日志，观察 13.40 米轨迹与 2 次回环纠偏。 |
| **00:26** | 对照彩色图、深度图与位姿，再看 BoxFusion 如何将不同视角的办公室门关联到同一条记录。 |
| **00:43** | 在走廊和室内合并地图中查看 158 条物体记录。**00:53** 切换到三维点云，旋转视角进入办公室。 |
| **01:05** | 在 76 组室内图像里重搜绿色纸巾。**01:14** 对比整图与切片检测分，再用三张照片核对同一候选。 |

视频用[工作台前端](frontend/mapping/)重放实机数据，叠加采集统计与步骤解说。SLAM 由原始日志离线重算，封存时展示原底图。BoxFusion 和 SAHI 使用已保存的结果。视频已静音并遮挡入镜人脸和屏幕，观看无需连接机器人。

## 离线体验 · 从照片定位到三维物体

[![接待区实拍，左侧是航空箱的观测框，右侧是同一物体在局部点云中的位置](docs/media/replay.png)](demo/)

解压[离线演示包](https://github.com/wang1299/JAKA-Robot-Agent/releases/download/showcase-2026.12.17/JAKA-Scene-Replay.zip)，双击 **`index.html`**。如果已克隆仓库，直接打开 [demo/index.html](demo/index.html)。演示完全在本机运行，无需 Python、GPU 或机器人。

1. 选中 **黑色航空箱**，切换下方三张照片。相机视角改变，点云里标记的仍是同一个物体。
2. 在 14 号原图上分别点两把 **皮质扶手椅**。两者标签相同，实例编号、三维位置和可回看的照片都不同。
3. 拖动点云，比较航空箱和木质储物柜。按地图中心点计算，两者水平间距约 **1.20 米**。原图可以用来核对它们的相对位置。

演示使用 3 张历史实拍、12 个观测框和局部点云。这里重放已有结果。在线推理与底盘控制由实机系统提供。

## 快速启动

在仓库根目录运行。离线回放只使用 Python 标准库，打开 [本机演示页](http://127.0.0.1:8090/) 即可体验。

```bash
python main.py demo
```

| 想体验什么 | 命令 | 运行条件 |
| --- | --- | --- |
| 模拟任务与地图交互 | `python main.py vision --mock` | 安装基础依赖后打开 [JAKA Vision](http://127.0.0.1:8080/)，全新副本使用样例地图 |
| 采集、扫图与导航 | `python main.py mapping` | 在设备端打开 [建图工作台](http://127.0.0.1:9002/mapping)，实操需要底盘、相机及标定 |
| 在历史帧中检索小物体 | `python main.py retrieval` | 在配置好权重、数据和认证的 [GPU 服务器](docs/RETRIEVAL.md) 上启动 |
| 查看所有入口 | `python main.py --help` | 使用 `python main.py <命令> --help` 查看单项参数 |

[设备部署与旧版本迁移](docs/STARTUP.md) · [源码导览](docs/ARCHITECTURE.md) · [回归测试](tests/)

## 两个操作入口

| 入口 | 可以完成的工作 | 核心代码 |
| --- | --- | --- |
| **JAKA Vision** | 文字、语音和参考图交互，地图问答，五类任务，任务确认与停止，照片核验，历史回放，增量地图审核 | [任务执行](src/jaka_robot/web/tasks.py) · [技能定义](src/jaka_robot/agent/skills.py) |
| **建图工作台** | 底盘遥控、激光 SLAM、RGB-D 同步采集、续扫修图、地图切换、校正导航、物体检索、点云与漫游 | [工作台](frontend/mapping/mapping.html) · [采集服务](src/jaka_robot/mapping/workbench.py) |

| 按路线执行任务 | 核对新物体的多帧证据 |
| --- | --- |
| [![导航任务卡与机器人地图](docs/media/navigation.png)](docs/media/navigation.png) | [![三帧观测与候选物体审核](docs/media/review.png)](docs/media/review.png) |
| **查看相机轨迹、彩色图和深度图** | **查看融合点云和物体框** |
| [![采集位置与历史 RGB-D](docs/media/rgbd.png)](docs/media/rgbd.png) | [![独立的 17 组数据重建样例](docs/media/fusion.png)](docs/media/fusion.png) |

以上为不同批次的系统测试截图。点击图片可看原图。[查看完整功能清单与更多案例 →](docs/FEATURES.md)

## 系统如何工作

```mermaid
flowchart LR
  U["用户指令与参考图"] --> A["JAKA Vision<br/>Qwen 规划 · MiniCPM 观察"]
  M["已发布的拟物体地图"] --> A
  A --> C{"任务卡确认"}
  C -->|确认后| R["树莓派<br/>导航 · 拍摄 · 核验"]
  R --> E["任务记录与照片证据"]
  W["工作台遥控扫图"] --> S["激光匹配与回环优化"]
  S --> D["封存 RGB-D 与位姿"]
  R -->|按需采集| D
  D --> B["BoxFusion 局部建图"]
  B -->|Agent 增量审核| M
  B -->|工作台批次| V["物体检索与历史原图"]
  D -->|已配准批次| G["单卡 GPU<br/>SAHI 切片重搜"]
  G --> V
  D --> P["彩色点云与三维漫游"]
```

**设备分工**　树莓派就近处理相机、底盘状态、遥控时限和任务记录。单卡服务器运行视觉模型、规划模型与按需检索。BoxFusion 和三维重建使用单独的计算环境，按批次运行。

**两条地图更新路径**　工作台封存后可按配置触发独立批次重建。Agent 的正式物体图采用手动上传、逐项审核、版本校验和确认合并。底盘用于导航的占据栅格另行启用和校正。

## 从任务读代码

| 问题 | 从哪里开始 | 下一步 |
| --- | --- | --- |
| 一句话怎样变成受约束的动作？ | [Agent 工具调用](src/jaka_robot/agent/runner.py) · [规划校验](src/jaka_robot/agent/planner.py) | [任务状态](src/jaka_robot/web/tasks.py) · [步骤执行](src/jaka_robot/navigation/executor.py) · [底盘通信](src/jaka_robot/navigation/chassis.py) |
| 机器人为什么认为找到了目标？ | [相机采集](src/jaka_robot/perception/camera.py) · [视觉核验](src/jaka_robot/perception/vision.py) | [观测记录](src/jaka_robot/perception/journal.py) · [物体证据](src/jaka_robot/scene_graph/evidence.py) |
| 建图后如何再次检索？ | [激光 SLAM](src/jaka_robot/mapping/slam/laser.py) · [BoxFusion 队列](src/jaka_robot/scene_graph/boxfusion/) | [切片检索](src/jaka_robot/retrieval/sahi/) · [三维重建](src/jaka_robot/reconstruction/) |

## 三个值得展开的工程问题

| 问题 | 实现与取舍 |
| --- | --- |
| 如何防止一句含糊指令让机器人直接移动？ | 规划器只能引用当前地图中的目标。存在歧义就澄清，移动前检查任务卡、地图和底盘状态。执行器单独管理取消、会话占用和遥控超时。[执行流程](docs/FEATURES.md#任务与控制) |
| 地图中没有小物品怎么办？ | 在线寻物按可放置物品的地点规划现场核验。历史检索对同批原图做整图和切片检测，合并重复框，再用深度估计位置。两条路径分别回答“现在能否看到”和“过去在哪拍到”。[检索实现](docs/RETRIEVAL.md) |
| 如何保留定位精度，同时让三维浏览更流畅？ | 导航使用二维栅格，测量与核对使用 RGB-D 点云，沉浸式浏览使用独立的高斯漫游包。点云拖动保持绘制点数，漫游包按地图摘要匹配。[渲染对照](docs/INFINISPLAT_V3.md) |

### 从现场问题到回归测试

| 现场出现过的问题 | 处理方式 | 可运行的测试 |
| --- | --- | --- |
| 到点时，行进中的识别恰好返回，结果被丢弃 | 按任务身份和取消状态决定是否接收迟到的结果，格式异常保留为无效识别 | [寻物结果交接](tests/test_find_replay_fix.py) |
| 巡逻第二轮取景改变，影响变化判断 | 首轮锁定观察位姿，复访时检查拍照前后的位姿偏差 | [固定视角巡逻](tests/test_patrol_fixed_pose.py) |
| 无人画面也出现了迎宾确认卡 | 先独立判断现场是否有人，再进行外观比对，最后由操作者确认 | [空场景误报](tests/test_welcome_false_positive.py) |

## 一次室内与走廊联合建图

| 输入 | 物体图 | 几何重建 | 可视化实验 |
| --- | --- | --- | --- |
| **289** 组 RGB-D，走廊 213 组、室内 76 组 | **158** 条物体记录 | **1,738,724** 个融合点 | InfiniSplat v3 共 **25** 个重叠分块 |

这些数字描述这一批数据的规模。物体记录可能存在重复或漏检，识别准确率需要另行标注评估。完整原始数据、模型权重、现场配置与凭据均留在部署环境中。

## 运行与验证

- **离线查看**　[演示目录](demo/) 包含可独立运行的页面、实拍样本和局部几何数据。
- **模拟 Agent**　[启动流程](docs/STARTUP.md) 提供样例场景图、模拟网页和实机启动方法。
- **部署计算服务**　参阅 [模型与 BoxFusion](docs/SERVER_DEPLOYMENT.md)、[GPU 切片检索](docs/RETRIEVAL.md) 和 [漫游包构建](docs/INFINISPLAT_V3.md)。外部模型、硬件 SDK 与 BoxFusion 引擎需单独准备。
- **回归验证**　[离线测试](tests/) 覆盖寻物、巡逻、迎宾、工作台网络边界、地图操作、检索、资源匹配和点云拖动。实机验收还需要现场检查底盘、相机和定位状态。

本项目使用 [SAHI](https://github.com/obss/sahi)、[Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) 和 [InfiniSplat v3](https://github.com/zju3dv/InfiniSplat/tree/main/InfiniSplat_v3) 等组件。图标授权见 [Font Awesome](frontend/assets/map_icons/FONT-AWESOME-LICENSE.txt)。
