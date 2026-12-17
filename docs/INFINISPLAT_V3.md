# 同一批 RGB-D，两个三维视图

[回到首页](../README.md) · [场景检索](RETRIEVAL.md)

工作台的三维点云适合核对几何位置。空间漫游使用单独生成的 InfiniSplat v3 资源，适合站在相机附近看环境。两者都不会给底盘下发移动指令。

## 先检查数据

本次样例包含走廊 213 组、室内 76 组。每组包含彩色图、对齐深度、相机内参和相机到地图的变换。两批数据完成配准后，必须检查坐标系标识、照片次序、帧数和标定。重复应用室内到走廊的变换会导致双墙或重影。

| 层次 | 算法和产物 | 能回答的问题 |
| --- | --- | --- |
| 几何点云 | 深度反投影、相机外参变换、体素聚合、近邻过滤、位置量化与颜色打包 | 物体中心落在场景的哪个位置 |
| 物体图 | BoxFusion 生成实例和观测记录，检索使用历史 RGB 与图像框 | 从哪张照片可以核对这个物体 |
| 漫游 | InfiniSplat v3 位姿条件推理、分块与尺度检查、高斯筛选和分片加载 | 从相邻位置看现场是什么样子 |

## 拖动时为什么会碎

旧版为了降低交互开销，拖动时减少绘制的点。放大后，这些空隙会把连续墙面割成碎片。当前 [点云渲染器](../frontend/mapping/mapping-indoor.js) 通过 WebGL2 绘制完整的点缓冲区，软件绘制也保留深度比较。移动和静止保持相同的采样密度。

| 调整前的拖动画面 | 调整后的拖动画面 |
| --- | --- |
| ![拖动时的稀疏点云](media/old-drag.png) | ![保持绘制密度的点云](media/pi-drag.png) |

在相同的 860 × 460 截图区域，纯背景色 `#F4F6F7` 的像素从 200,951 个降至 7,049 个，占比从 50.8% 降至 1.8%。这只反映该视角的显示连续性，不能推导出几何误差、识别精度或实时帧率。[回归测试](../tests/test_workbench_cloud_ui.js) 在两个缩放倍率下比较静止与拖动的输出。

## 289 组重建记录

| 记录 | 数值 | 计算方式 |
| --- | --- | --- |
| RGB-D 点云 | 1,738,724 个点 | 体素边长 4.5 cm，读取 `scene.json` 中的 `model.vertices` |
| 高斯推理 | 25 个分块，896 × 560 | 按 `extra/audit.json` 的 `blocks` 统计，帧号去重后覆盖 289 帧 |
| 打包结果 | 17,269,794 个高斯，89 个空间分片 | 汇总 `tiles[].n`。重叠推理块会重复看到同一片空间，不能直接相加各块的中间候选 |

[几何重建](../src/jaka_robot/reconstruction/reconstruct_atlas.py) 和 [漫游制作](../src/jaka_robot/reconstruction/infinisplat/tour/) 是独立程序。浏览器演示只取了接待区的几何子集，按 4 cm 网格编码，颜色按高度映射。它可以用来查看多视角证据，无需下载完整漫游包。

## 制作与接入

从仓库根目录运行 `python main.py export-v3 --help` 查看相机位姿与图像导出参数。独立实验脚本保留计算端的工作目录约定，运行前需切换到包含 `atlas/`、`InfiniSplat/InfiniSplat_v3/` 的目录。几何融合可用 `python main.py pointcloud <批次目录>`，它会写入 `cloud.bin` 并更新该目录的 `scene.json`，请使用数据副本。


1. 在计算端单独准备 [InfiniSplat v3](https://github.com/zju3dv/InfiniSplat/tree/main/InfiniSplat_v3)、模型权重和 CUDA 环境。导出已配准的 `atlas/` 与对应标定文件。`plyfile` 用于读取高斯 PLY。
2. [build.py](../src/jaka_robot/reconstruction/infinisplat/tour/build.py) 检查批次摘要、帧号、相机位姿和内参，创建重叠输入块并调用 [低显存推理入口](../src/jaka_robot/reconstruction/infinisplat/tour/infer_lowmem.py)。分块输出要先验证相机变换和尺度。
3. [pack.py](../src/jaka_robot/reconstruction/infinisplat/tour/pack.py) 处理空间重叠、筛选和量化。[reinforce.py](../src/jaka_robot/reconstruction/infinisplat/tour/reinforce.py) 用于补充视角，[depth_grids.py](../src/jaka_robot/reconstruction/infinisplat/tour/depth_grids.py) 准备深度辅助信息。[make_tour.py](../src/jaka_robot/reconstruction/infinisplat/tour/make_tour.py) 核验文件哈希并生成本地及工作台资源。
4. 树莓派的工作台数据目录下，`tour289/` 与 `atlas/`、`batches/` 同级。部署生成的 `site/` 内容到 `tour289/`，用 `atlas.sha256` 绑定对应的 `atlas/scene.json`。进入漫游后，W/S 前进后退、A/D 旋转、Q/E 横移。只有摘要匹配时，[工作台](../src/jaka_robot/scene_graph/scenes.py) 才提供 `/mapping-tour` 入口。

**数据依赖**　上述构建脚本保留了该实验的帧数、批次摘要、相机约定和目录结构。更换地点时，需要重新做配准、验证并更新批次约束。缺少原始数据和权重时可使用 [离线回放](../demo/)。稀疏视角、反光和遮挡会造成空洞、重影或模糊。核对小物品时优先查看原始照片。
