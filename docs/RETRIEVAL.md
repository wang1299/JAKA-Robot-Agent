# 建图工作台的单卡检索

[单卡检索服务](../src/jaka_robot/retrieval/sahi/server.py)供树莓派 9002 的拟物体地图使用。独立网页 18147 属于可选的外部服务。单卡机使用与其一致的 Grounding DINO Tiny 权重、短边 640、512 像素切片、20% 重叠及同一组整图与切片对比规则。一次把同一张图的 6 个切片送入 GPU。任一帧缺失或批次更换都会拒绝返回不完整的查询。

## 运行位置

- 树莓派工作台通过 `src/jaka_robot/retrieval/client.py` 将词、阈值、范围及校验值发给单卡机。仅首次提交时逐张读取原图计算摘要。浏览器只请求 9002。
- 将完整仓库放在单卡机 `~/jaka-robot`，使用 [服务模板](../deploy/server/jaka-atlas-gpu.service) 或在同一运行环境执行 `python main.py retrieval`。模型、数据、缓存及令牌的目录默认为 `~/jaka-atlas-gpu`，可通过 `JAKA_ATLAS_ROOT` 配置。代码在 [retrieval/sahi](../src/jaka_robot/retrieval/sahi/)。服务以普通用户运行，使用专门的 `atlas-env` 环境。检索用的模型放在 `inference/dino-tiny`。本次部署使用 Python 3.10、PyTorch 2.14.0+cu130、torchvision 0.29.0、SAHI 0.14.2、Transformers 4.57.6。PyTorch 和 CUDA 库通过该环境的 `torch-base.pth` 引用单卡机已有安装，迁移时需要一并检查。
- 两端分别在 `~/.config/jaka-atlas-gpu.token` 和 `~/jaka-atlas-gpu/workbench.token` 保存同一份 32 字节随机值的十六进制文本，权限 600。服务只绑定指定 Tailscale 地址，验证源地址和令牌。请勿把令牌放入网页或仓库。
- 系统用户服务名为 `jaka-atlas-gpu.service`。检查运行情况可用 `systemctl --user status jaka-atlas-gpu` 和 `journalctl --user -u jaka-atlas-gpu -n 30`。空闲时只保留接收请求的进程。新词检索通过子进程加载模型，结束后释放显存。

GPU 端的 `~/.config/jaka-atlas-gpu.env` 包含两行，`ATLAS_GPU` 是绑定的 GPU 主机地址，`ATLAS_PI` 是允许的树莓派来源地址。树莓派工作台的 `runtime.env` 也应设置同一个 `ATLAS_GPU`。服务使用端口 18476，在受控的 Tailscale 网络内运行。请核对两端的素材摘要、源地址和令牌文件权限。

## 图像和坐标

`atlas/` 内包含与树莓派同版的 `scene.json`、`rgb/`，以及合并后的 `metadata.jsonl` 和 `depth/`。数据为 1280 × 800 的彩色图、对齐的 16 位深度图和 OpenCV 相机到 SLAM 坐标系的变换。室外 0–212、室内 213–288 已经配准，服务按所属批次读取对应相机内参，禁止再次应用室内到室外变换。更换数据应在空闲时整批更换并重启用户服务。新数据须遵循同一格式，否则先适配导入器。

每帧先对整图、切片的重合框去重，保留最高分原始框。由框中心深度中位数估计可见表面中心，深度不足时仅提供图像证据。两个批次分别进行跨帧聚类，避免无意合并两次采集中的物品。列表按每组最高检测分排序，分数不代表物品存在概率。检测结果只作核验，不写入导航地图。缓存位于单卡机 `cache/`，键包括地图与彩色图摘要、检测代码、模型权重和英文检索词。阈值和范围的变化可复用检测结果。

## 独立的重建预览

[重建工具目录](../src/jaka_robot/reconstruction/infinisplat/) 中的 `render_splats.cpp`、`preview.py` 和 `make_viewer.py` 仅用于 InfiniSplat v3 试验，与检索服务互相独立。使用方法见 [重建说明](INFINISPLAT_V3.md)。
