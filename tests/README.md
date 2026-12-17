# 离线回归

在仓库根目录运行。建议使用 Python 3.11 或更新版本，JavaScript 检查使用 Node.js 18 或更新版本。

```bash
python -m pip install -r requirements.txt pytest
python -m pytest -q tests
node tests/test_workbench_cloud_ui.js
node tests/test_manual_map_update_ui.js
```

| 范围 | 检查内容 |
| --- | --- |
| [包结构与数据](test_project_layout.py) | 模块引用、文档链接、SSH 与本机协议、标定文件和合成 RGB-D 点云融合 |
| [统一入口](test_entrypoints.py) | 从外部目录逐一执行帮助命令，并启动离线回放、模拟 Vision、工作台核对 HTTP 响应与前端资源 |
| [寻物](test_find_replay_fix.py) · [巡逻](test_patrol_fixed_pose.py) · [播报](test_patrol_speech.py) · [迎宾](test_welcome_false_positive.py) | 识别响应与任务交接、视角偏差、巡逻反馈、无人场景过滤 |
| [离线样例](test_demo.py) | 场景图与观测框的一致性、图片尺寸、点云范围、本机资源 |
| [控制台](test_workbench_console.py) · [网络](test_workbench_network.py) | 地图操作、定位回读、网络绑定与请求限制 |
| [室内视图](test_workbench_indoor.py) · [漫游](test_workbench_tour.py) | 数据访问、资源路径、地图与漫游包匹配 |
| [检索](test_workbench_search.py) · [GPU 桥接](test_atlas_gpu.py) | 模拟任务、数据版本、范围和结果处理 |
| [点云](test_workbench_cloud_ui.js) · [审核](test_manual_map_update_ui.js) | 拖动与静止渲染对照、任务归属、防止重复操作 |

新增或移动文件后，先暂存要发布的文件，再执行下列命令刷新[源码清单](../docs/SOURCE-SNAPSHOT.json)。清单基于 Git 暂存区生成，排除清单自身。

~~~bash
python scripts/snapshot.py
git add docs/SOURCE-SNAPSHOT.json
python scripts/snapshot.py --check
~~~

这些测试使用临时目录、样例、模拟接口和本机回环连接，不依赖现场设备或模型权重。测试通过后，现场仍需独立验证相机标定、地图坐标、实际定位与行驶安全。
