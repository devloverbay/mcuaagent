#!/bin/zsh
# 双击即可在后台启动 MCUAAgent 菜单栏 App（关闭终端窗口不会退出）
cd "$(dirname "$0")" || exit 1
PIDFILE="/tmp/mcuaagent_gui.pid"
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "MCUAAgent 已在运行（pid $(cat "$PIDFILE")），请查看菜单栏眼睛图标。"
  exit 0
fi
nohup .venv/bin/python -u -m mcuaagent gui >> /tmp/mcuaagent_gui.log 2>&1 &
echo $! > "$PIDFILE"
sleep 1.5
if kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "MCUAAgent 已启动（pid $(cat "$PIDFILE")）。"
  echo "查看屏幕右上角菜单栏的眼睛图标；日志：/tmp/mcuaagent_gui.log"
else
  echo "启动失败，日志如下："
  tail -20 /tmp/mcuaagent_gui.log
fi
