# 启动流程

适用当前版本，整理于 2026-10-26。日常启动优先使用现场现有环境；首次安装与日常启动不要混在一起执行。

## 1. 先确认安全与进程状态

1. 检查机器人电量、急停、障碍物和底盘网络连接。
2. 关闭占用相机的 OrbbecViewer、其他采集程序；不要同时启动两份网页。
3. 启动网页本身不授权移动。后续仍需检查任务卡并点击执行。
4. 更新代码或停止服务前，先通过网页结束/取消机器人任务，等待任务真正停止。

树莓派原有程序位置：`/home/pi/jaka-robot`；Python 环境：`/home/pi/jaka/bin/python`。

只读检查：

```bash
cd /home/pi/jaka-robot
pgrep -af '[r]obot_web.py'
ss -ltnp 'sport = :8080'
```

如果进程已经在运行，打开原网页，不要再运行启动命令。预检只检查本机文件和包，不开启传感器、不调用模型、不查询底盘。

## 2. 准备模型服务器

需要两个实际可用的 OpenAI 兼容接口：

| 用途 | 树莓派入口 | 当前配置中的模型名称 |
| --- | --- | --- |
| 现场视觉理解 | `http://127.0.0.1:8000/v1` | `/home/admin1/MiniCPM/Model/MiniCPM-V-4.6` |
| Agent 决策 | `http://127.0.0.1:8001/v1` | `/home/admin1/Qwen3.5-9B/Model/Qwen3.5-9B` |

以上来自当前 `model_config.json`，模型名称必须与服务器 `/v1/models` 返回的 `id` 一致。环境变量可以覆盖配置；不能把磁盘路径仅凭经验改成另一个名称。

2026-11-24 起，两个模型切换到 `MODEL_SSH_USER@MODEL_SSH_HOST` 的单卡服务器（RTX 5090 D，32GB），通过 Tailscale + SSH 隧道调用。地图更新 / BoxFusion 仍保留原服务器配置，未随本次切换迁移。

在单卡服务器使用已有启动脚本运行两个模型；详见 [服务器模型接口](SERVER_DEPLOYMENT.md)。仓库不包含模型权重和完整推理环境，不能只 clone 本仓库就获得这两个服务。

服务器端先检查：

```bash
curl --fail --max-time 10 http://127.0.0.1:8000/v1/models
curl --fail --max-time 10 http://127.0.0.1:8001/v1/models
```

这只确认模型列表接口可达，不是完整视觉推理或硬件验收。

## 3. 在树莓派检查或建立 SSH 隧道

`tunnel.sh` 同时转发 8000 和 8001。模型服务器地址和用户由 `JAKA_MODEL_SSH_HOST` 和 `JAKA_MODEL_SSH_USER` 设置。若使用 Tailscale，树莓派与模型服务器须保持在线。SSH 密钥位置见脚本，发布不包含密钥及口令。

首次连接前，通过可信渠道核对服务器主机公钥，再配置操作者自己的 SSH 密钥登录。不要关闭主机公钥校验。

```bash
cd /home/pi/jaka-robot
bash tunnel.sh status
```

未运行时再执行：

```bash
JAKA_MODEL_SSH_USER=model-user JAKA_MODEL_SSH_HOST=model-host bash tunnel.sh start
```

如果系统已安装 `jaka-model-tunnel.service`，脚本交由该服务管理；没有服务时使用脚本自带循环。不要同时开启第二个隧道。需要终端前台隧道时，可单独使用 `bash tunnel.sh foreground`，但必须先确认已有管理方式没有占用端口。

树莓派验证两个转发端口：

```bash
curl --fail --max-time 10 http://127.0.0.1:8000/v1/models
curl --fail --max-time 10 http://127.0.0.1:8001/v1/models
```

失败时先查隧道及模型服务器。网页仍可读取已有聊天和照片，但新的模型理解/规划不能因此被视为可用。

## 4. 前台启动网页

```bash
cd /home/pi/jaka-robot
/home/pi/jaka/bin/python -u robot_web.py --host 0.0.0.0 --port 8080
```

## 5. 浏览器访问与语音

- 同网段或 VPN 访问：`http://<树莓派地址>:8080`。
- 同一台树莓派：`http://127.0.0.1:8080`。
- Windows 经 SSH 访问，命令中的用户和地址替换为实际值：

```powershell
ssh -N -L 127.0.0.1:8080:127.0.0.1:8080 alph16@<树莓派地址>
```

转发后在该电脑打开 `http://localhost:8080`。这只转发已有网页服务，不会在树莓派启动第二份网页。

浏览器录音需要安全上下文：HTTPS 或浏览器认可的 localhost 页面。普通远程 HTTP 不满足条件时，应使用已正确配置证书的 HTTPS/VPN 入口或电脑 localhost 转发，不能通过禁用浏览器安全检查绕过。

页面更新后按 Ctrl+F5 刷新。首次录音需授权麦克风；默认识别只回填文字，是否自动发送由“识别后发送”控制，不能绕过机器人动作确认。

## 6. 需要真实地图增量更新时

先在服务器准备独立的地图工作进程，详见 [服务器建图部署](SERVER_DEPLOYMENT.md)。该进程不是网页，也不是语言模型服务。

网页流程为：本会话勾选采集 → 确认并执行任务 → 数据封存 → 手动点击“更新拟物体地图” → 局部图建好 → 人工审核 → 确认合并。只勾选采集不会自动上传。

## 7. 停止顺序

1. 在网页停止机器人任务，等待状态不再为执行中/正在停止。
2. 在运行网页的原终端按 Ctrl+C，等网页退出并释放相机。
3. 如果确需停地图工作进程，在其原终端按 Ctrl+C；不要杀死不相关的模型服务。
4. 需要断开模型隧道时再执行 `bash tunnel.sh stop`。

不要用关闭 SSH 窗口代替机器人急停，也不要在仍移动时直接断电或替换代码。

## 8. 首次安装或换机器

现有已验证环境不执行这一节。新安装示意：

```bash
git clone https://github.com/Zhu-Yakun/JAKA-Robot.git
cd JAKA-Robot
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-voice.txt
```

还需要：

- 与设备架构、Python 版本和 Orbbec SDK 版本匹配的 `pyorbbecsdk` wheel/原生库及 USB 权限。不要用不匹配 wheel 强行替换现有 SDK。
- 系统音频与图像依赖。Debian/Raspberry Pi OS 常见安装项为 `ffmpeg libportaudio2 alsa-utils libgl1 libglib2.0-0`；原生 SDK 的附加要求按现场 SDK 环境补齐。
- `/home/pi/voice/asr-paraformer`、`/home/pi/voice/vits-piper-zh_CN-huayan-medium` 中的真实语音模型；`voice.py` 当前使用这些路径，仓库不含模型。
- 操作者自己的服务器 SSH 身份、主机公钥记录、模型端点及底盘网络。
- 与设备相符的 SLAM 底图、拟物体地图、相机安装和坐标系标定。仓库内场地参考值不是对新现场的确认。

新环境先运行无硬件界面：

```bash
python robot_web.py --mock --host 127.0.0.1 --port 8081
```

`--mock` 不接相机、模型和底盘，其展示与结果不能用于真实设备验收。切换真机前按 [配置说明](CONFIGURATION.md) 完成现场核对。
