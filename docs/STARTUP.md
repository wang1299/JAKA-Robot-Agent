# 启动流程

适用于 2026 年 12 月 11 日发布的 Agent 和独立建图工作台。

## 1. 检查单卡服务器上的两个模型

以下命令用于已经部署模型的服务器。模型服务停止或服务器重启后，登录单卡服务器，按需启动 MiniCPM 和 Qwen。

```bash
bash /home/admin1/MiniCPM/Code/start_serve.sh start
bash /home/admin1/Qwen3.5-9B/Code/start_qwen35.sh start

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
cd /home/pi/jaka-robot && /home/pi/jaka/bin/python -u robot_web.py --host 127.0.0.1 --port 8080
```

保持 SSH 终端开着，在 Windows 浏览器打开 [JAKA Vision](http://localhost:18080/)。用完后先结束网页里的机器人任务，确认底盘停稳，再到启动网页的终端按 `Ctrl+C`。

## 4. 打开独立建图工作台

现场 Windows 电脑连接机器人无线网络 `admin_D104407`，用工作台账号打开 [建图工作台](http://192.168.10.71:9002/)。这个入口使用树莓派的常驻服务。树莓派上可用下面一条命令查看三项服务。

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
