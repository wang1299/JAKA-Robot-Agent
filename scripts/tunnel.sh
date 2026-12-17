#!/bin/bash
# 机器人（上位机）到模型服务器的 SSH 隧道，支持自动重连。
#
# 用法：
#   ./scripts/tunnel.sh start
#   ./scripts/tunnel.sh stop
#   ./scripts/tunnel.sh status
#   ./scripts/tunnel.sh restart
#   ./scripts/tunnel.sh wait-forward  # Wait for both local SSH listeners.
#
# 前置（只需做一次）：配置免密登录，否则自动重连会卡在密码输入：
#   ssh-keygen -t ed25519 -N ""                         # 没有密钥时执行
#   ssh-copy-id MODEL_SSH_USER@MODEL_SSH_HOST
#   ssh MODEL_SSH_USER@MODEL_SSH_HOST 'echo ok'
set -euo pipefail

REMOTE_USER="${JAKA_MODEL_SSH_USER:-}"
REMOTE_HOST="${JAKA_MODEL_SSH_HOST:-}"
REMOTE_PORT="${JAKA_MODEL_SSH_PORT:-22}"
LOCAL_PORT="8000"
REMOTE_TARGET="127.0.0.1:8000"
# 独立的 Agent 决策通道；视觉和旧流程继续使用 8000。
AGENT_LOCAL_PORT="8001"
AGENT_REMOTE_TARGET="127.0.0.1:8001"
IDENTITY_FILE="${JAKA_MODEL_SSH_IDENTITY:-$HOME/.ssh/id_ed25519}"

PID_FILE="$HOME/.minicpm-tunnel.pid"
LOG_FILE="$HOME/.minicpm-tunnel.log"

SSH_OPTS=(
  -N
  -T
  -L "127.0.0.1:${LOCAL_PORT}:${REMOTE_TARGET}"
  -L "127.0.0.1:${AGENT_LOCAL_PORT}:${AGENT_REMOTE_TARGET}"
  -p "${REMOTE_PORT}"
  -i "${IDENTITY_FILE}"
  -o IdentitiesOnly=yes
  -o BatchMode=yes
  -o ConnectTimeout=10
  -o ServerAliveInterval=30
  -o ServerAliveCountMax=3
  -o ExitOnForwardFailure=yes
  -o "UserKnownHostsFile=$HOME/.ssh/known_hosts"
  -o StrictHostKeyChecking=yes
)

is_running() {
  [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null
}

require_model_server() {
  if [[ -z "$REMOTE_USER" || -z "$REMOTE_HOST" ]]; then
    printf '请设置 JAKA_MODEL_SSH_USER 和 JAKA_MODEL_SSH_HOST\n' >&2
    exit 2
  fi
}

# 内部模式：SSH 断开后等待 3 秒再连接。
if [[ "${1:-}" == "__loop__" ]]; then
  require_model_server
  while true; do
    ssh "${SSH_OPTS[@]}" "${REMOTE_USER}@${REMOTE_HOST}" || true
    echo "[$(date '+%F %T')] SSH 隧道断开，3 秒后重连……" >&2
    sleep 3
  done
fi

if [[ "${1:-}" == "foreground" ]]; then
  require_model_server
  exec ssh "${SSH_OPTS[@]}" "${REMOTE_USER}@${REMOTE_HOST}"
fi

wait_forward() {
  local deadline=$((SECONDS + 15))
  until (( SECONDS >= deadline )); do
    if ss -H -ltn "sport = :${LOCAL_PORT}" | grep -Fq "127.0.0.1:${LOCAL_PORT}" &&
       ss -H -ltn "sport = :${AGENT_LOCAL_PORT}" | grep -Fq "127.0.0.1:${AGENT_LOCAL_PORT}"; then
      return 0
    fi
    sleep 0.2
  done
  printf '模型隧道未在 15 秒内监听本地端口 %s 和 %s\n' "$LOCAL_PORT" "$AGENT_LOCAL_PORT" >&2
  return 1
}

if [[ "${1:-}" == "wait-forward" ]]; then
  wait_forward
  exit $?
fi

# 已安装 systemd 服务时只使用一个管理者，避免手动 start 再创建抢端口的循环。
if [[ -f /etc/systemd/system/jaka-model-tunnel.service ]]; then
  case "${1:-start}" in
    start|stop|restart)
      sudo -n systemctl "${1:-start}" jaka-model-tunnel.service
      echo "模型隧道由 jaka-model-tunnel.service 管理（${1:-start}）"
      exit 0 ;;
    status)
      systemctl --no-pager status jaka-model-tunnel.service
      exit $? ;;
  esac
fi

start() {
  if is_running; then
    echo "隧道已在运行（PID $(cat "${PID_FILE}")）"
    return 0
  fi
  require_model_server

  for port in "$LOCAL_PORT" "$AGENT_LOCAL_PORT"; do
    if ss -ltn "sport = :$port" | grep -q LISTEN; then
      echo "本地端口 $port 已占用，不重复启动隧道" >&2
      return 1
    fi
  done

  nohup "$0" __loop__ > "${LOG_FILE}" 2>&1 &
  echo $! > "${PID_FILE}"
  sleep 1

  if ! is_running; then
    echo "隧道启动失败，请查看 ${LOG_FILE}" >&2
    rm -f "${PID_FILE}"
    exit 1
  fi

  echo "隧道已启动（PID $(cat "${PID_FILE}")）"
  echo "本地服务：http://127.0.0.1:${LOCAL_PORT}"
  echo "Agent 决策：http://127.0.0.1:${AGENT_LOCAL_PORT}"
  echo "日志：${LOG_FILE}"
}

stop() {
  if [[ -f "${PID_FILE}" ]]; then
    kill "$(cat "${PID_FILE}")" 2>/dev/null || true
  fi
  # 只清理与本脚本转发规则完全匹配的 SSH 子进程。
  pkill -f "ssh .*-L 127.0.0.1:${LOCAL_PORT}:${REMOTE_TARGET}.*-p ${REMOTE_PORT}" 2>/dev/null || true
  rm -f "${PID_FILE}"
  echo "隧道已停止"
}

status() {
  if is_running; then
    echo "隧道运行中（PID $(cat "${PID_FILE}")）"
  else
    echo "隧道未运行"
    return 1
  fi
}

case "${1:-start}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) status ;;
  *) echo "用法：$0 {start|stop|restart|status|foreground|wait-forward}"; exit 1 ;;
esac
