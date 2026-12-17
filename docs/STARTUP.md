# 启动流程

> 以下命令适用于主分支的模块化目录。历史发行包及尚未迁移的设备继续使用原有启动命令。请在独立目录验证新版本后再切换服务。新旧文件路径见[代码导览](ARCHITECTURE.md)。

快速查看演示可从项目根目录运行 `python main.py demo`，访问 `http://127.0.0.1:8090/`。不需要安装第三方依赖。

只想看样例时，解压离线演示并打开 `index.html`。下文第 1 至 4 节用于已有设备。新环境先看第 5 节，模拟运行见第 6 节。

## 1. 检查单卡服务器上的两个模型

以下命令用于已经部署模型的服务器。模型服务停止或服务器重启后，登录单卡服务器，按需启动 MiniCPM 和 Qwen。

```bash
bash $HOME/MiniCPM/Code/start_serve.sh start
bash $HOME/Qwen3.5-9B/Code/start_qwen35.sh start

curl -fsS --max-time 10 http://127.0.0.1:8000/v1/models
curl -fsS --max-time 10 http://127.0.0.1:8001/v1/models
```

端口 8000 用于视觉，8001 用于 Agent 决策。两条检查都应返回模型列表。

## 2. 从 Windows 登录树莓派并转发网页

Windows 电脑需要能通过 Tailscale 访问树莓派，并有已授权的 SSH 账号。把 `PI_USER` 和 `PI_HOST` 换成这台电脑实际使用的账号和树莓派 Tailscale 地址或 SSH 别名。

```powershell
ssh -o ExitOnForwardFailure=yes -L 127.0.0.1:18080:127.0.0.1:8080 PI_USER@PI_HOST
```

如果现场必须经跳板连接，在同一条命令上加 `-J JUMP_USER@JUMP_HOST`，或用本机 SSH 配置中已经设置跳板的主机别名。每台新电脑使用各自的 SSH 配置和密钥路径。

登录树莓派后，检查模型隧道和两路转发。

```bash
systemctl is-active --quiet jaka-model-tunnel.service || sudo systemctl start jaka-model-tunnel.service

curl -fsS --max-time 10 http://127.0.0.1:8000/v1/models
curl -fsS --max-time 10 http://127.0.0.1:8001/v1/models
```

若隧道刚启动，等端口监听后再检查一次。持续失败时查看 `systemctl status jaka-model-tunnel.service`，再核对服务器模型是否已运行。没有安装该服务的环境可按 [服务器部署说明](SERVER_DEPLOYMENT.md) 配置手动隧道。

## 3. 启动 Agent 网页并访问

两个模型列表都可读取后，在树莓派前台运行这一行。网页正在运行时直接访问现有服务。

```bash
cd /home/pi/jaka-robot && /home/pi/jaka/bin/python -u main.py vision --host 127.0.0.1 --port 8080
```

保持 SSH 终端开着，在 Windows 浏览器打开 [JAKA Vision](http://localhost:18080/)。用完后先结束网页里的机器人任务，确认底盘停稳，再到启动网页的终端按 `Ctrl+C`。

## 4. 打开独立建图工作台

使用已授权网络中的树莓派地址替换 `PI_HOST`，打开 `http://PI_HOST:9002/mapping`。示例服务需要登录，页面由树莓派直接提供。树莓派上可用下面一条命令查看三项服务。

```bash
systemctl --user status jaka-mapping-workbench.service jaka-mapping-camera.service jaka-mapping-drive.service
```

已有部署的服务文件见 [deploy/raspberrypi](../deploy/raspberrypi/)。首次安装时，按现场地址核对服务里的监听 IP、工作路径、Python 环境和工作台登录文件。现场操作步骤见 [独立建图工作台](OPERATIONS.md#11-独立建图工作台)。

## 5. 首次安装或换开发电脑

新电脑从当前项目仓库克隆，按需安装语音依赖。真机使用对应 Python 版本和处理器架构的 Orbbec SDK，并配置现场地图、标定、模型地址和 SSH 密钥。

```bash
git clone https://github.com/wang1299/JAKA-Robot-Agent.git
cd JAKA-Robot-Agent
python -m venv .venv
```

Windows PowerShell 安装依赖。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux 和树莓派安装到新建环境。

```bash
.venv/bin/python -m pip install -r requirements.txt
# 需要语音功能时再安装
.venv/bin/python -m pip install -r requirements-voice.txt
```

增量建图另需树莓派端的 `map_update_config.json` 和服务端的 982 基线队列。现场已有环境以实际服务路径和 [BoxFusion 部署配置](SERVER_DEPLOYMENT.md) 为准。

## 6. 本地模拟 JAKA Vision

在仓库根目录运行。Windows PowerShell 使用以下命令。

```powershell
$env:JAKA_WEB_GRAPH = "demo/scene.json"
.\.venv\Scripts\python.exe main.py vision --mock --host 127.0.0.1 --port 8081
```

Linux 使用以下命令。

```bash
JAKA_WEB_GRAPH=demo/scene.json .venv/bin/python main.py vision --mock --host 127.0.0.1 --port 8081
```

浏览器打开 [模拟页面](http://127.0.0.1:8081/)。模拟模式可查看交互流程，任务反馈由模拟逻辑产生。真实照片与点云的联动演示请单独打开 [离线回放](../demo/index.html)。

样例场景图只包含六个物体，坐标系为 `offline-reception`，仅供模拟。退出模拟后，在 PowerShell 中运行 `Remove-Item Env:JAKA_WEB_GRAPH` 或关闭该终端。请勿将该文件设为实机地图或导入底盘。

## 7. 从公开代码配置设备

1. 树莓派和验证采集包的服务器都要设置 `JAKA_HEAD_CAM_SN`，值为实际用于标定的头部相机序列号。使用手部相机时另设 `JAKA_HAND_CAM_SN`。根据现场标定核对相机内外参，设备或分辨率改变后需要重新验证。占位符不能代替标定。
2. 将实际场景图路径配置为 `JAKA_WEB_GRAPH`，核对激光地图、坐标系和版本摘要。更新服务需单独配置 `map_update_config.json`，通过标定和基线验证后才能开启。首次部署时不要照搬历史批次的参数。
3. Agent 的 `model_config.json` 可按 [允许的配置字段](../src/jaka_robot/agent/model_config.py) 设置。双模型部署中，`DASHSCOPE_BASE_URL` 指向视觉端 `http://127.0.0.1:8000/v1`，`JAKA_AGENT_BASE_URL` 指向规划端 `http://127.0.0.1:8001/v1`。`QWEN_VISION_MODEL` 和 `JAKA_AGENT_MODEL` 使用服务自身返回的 ID。该配置文件不接受密钥。
4. 核对 [systemd 用户服务](../deploy/raspberrypi/) 的 `WorkingDirectory` 和解释器路径。工作目录必须包含完整的 `main.py`、`src/`、`frontend/` 和 `configs/`，无需把旧项目加到 `PYTHONPATH`。工作台与相机中继读取 `~/.config/jaka-mapping-workbench/runtime.env`。以下内容仅展示字段，替换成实际值后使用。

```dotenv
JAKA_HEAD_CAM_SN=YOUR_CALIBRATED_SERIAL
LAN_CIDR=192.168.10.42/24
ATLAS_GPU=YOUR_GPU_TAILSCALE_IP
```

工作台默认模板通过 `--lan-auth-file` 指定访问凭据。`~/.config/jaka-mapping-workbench/auth` 包含一行 `username:password`，用户名 1 至 24 位，密码 24 至 96 位，均限英文字母、数字、下划线与短横线。限制为服务用户可读。若需双网访问，在 Linux 上额外设置 `--tailscale-bind` 并指定本机 Tailscale IPv4。请限制可连接设备，避免把控制服务暴露到公网。

独立拍照页可用 `python main.py mapping --port 8082` 启动。需要先满足底盘、相机和权限条件，避免与已启动的相机中继同时占用同一台设备。

Agent 的 `8080`、工作台的 `9002` 与独立拍照服务的 `8082` 是不同的入口。`8183`、`8184` 供控制与相机中继在本机使用。运行实机任务前，检查设备占用与急停状态。


## 8. 迁移现有设备

- **启动入口**　原来的 `python robot_web.py` 改为 `python main.py vision`，其余参数继续传给子命令。默认只监听本机。SSH 转发和模型端口沿用前文设置。
- **采集服务**　原工作台改为 `python main.py mapping`，本机可访问 `/mapping`。单独拍照仍可指定 `--port 8082` 访问根路径。使用独立相机和底盘中继时沿用服务模板的代理参数。
- **已有数据**　为工作台显式传入原来的 `--data` 和 `--mapping-data`，避免误用空目录。新副本未指定时使用 `mapping_data/received_frames` 和同级的 `mapping_batches/`。模型、队列和现场地图的配置继续放在项目根目录，或使用 `JAKA_MODEL_CONFIG`、`JAKA_MAP_UPDATE_CONFIG`、`JAKA_WEB_GRAPH` 指向绝对路径。标定协议在 `configs/mapping_data_contract.json`。
- **切换**　先用独立数据库和样例地图验证，再在现场确认任务结束、机器人停稳、录制封存后，依次切换服务。保留原目录及服务配置，必要时停掉新版并恢复旧配置。不要让两套进程同时占用相机、底盘或同一会话库。
