# SDK / ROS Python3.10 轻量客户端

JAX 服务器运行在包内Python3.11进程。SDK/ROS保持自己的Python环境，通过localhost WebSocket通信，不需要加载模型权重或JAX。

`wheelhouse_py310/` 为Linux x86_64 Python3.10准备了numpy、msgpack、websockets、typing_extensions离线wheel。先在SDK自己的环境中检查依赖约束，再执行：

```bash
# BUNDLE取实际解压路径；以下python必须是SDK使用的Python3.10。
python -m pip install --no-index --find-links "$BUNDLE/clients/wheelhouse_py310" -r "$BUNDLE/clients/requirements-client.txt"
export PYTHONPATH="$BUNDLE/code/openpi/packages/openpi-client/src:$BUNDLE/scripts${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import numpy,msgpack,websockets; from timed_client import TimedPolicyClient; from openpi_client.rtc import ActionQueue,AsyncRTCClient; print("client imports OK")'
```

不要把服务器的cp311 site-packages放进Python3.10。若SDK已有不同版本的NumPy约束，由平台端AI处理依赖兼容；包内服务器环境保持不变。Python3.10/ROS SDK本身未在构建机验证，需在机器人平台完成导入和通信试跑。

`TimedPolicyClient`使用原OpenPI的MsgPack NumPy协议，连接时先接收metadata。它有连接/接收超时；控制停止时可先abort网络连接，再等待AsyncRTCClient工作线程结束。真实SDK动作下发需实现`robot_adapter_template.py`，不能将示例历史观测当作实时状态。
