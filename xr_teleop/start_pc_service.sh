#!/bin/bash
# 启动 XRoboToolkit PC 服务
#
# 两个要点：
#   1. 清除代理环境变量 —— 机器上跑着 clash-verge(127.0.0.1:7897)，
#      服务启动时会枚举网卡判断本机地址，代理会干扰这个判断
#   2. 用 exec 让脚本进程本身变成服务进程 —— 否则父脚本退出后
#      服务会被一起杀掉（官方 runService.sh 就是这个问题）

DIR=/opt/apps/roboticsservice

export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$DIR:$DIR/lib:$DIR/SDK/x64"
export QT_PLUGIN_PATH="$DIR/plugins/"
export QT_QML_PATH="$DIR/qml/"

unset http_proxy https_proxy all_proxy no_proxy
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY
unset ws_proxy wss_proxy WS_PROXY WSS_PROXY

cd "$DIR"
exec ./RoboticsServiceProcess
