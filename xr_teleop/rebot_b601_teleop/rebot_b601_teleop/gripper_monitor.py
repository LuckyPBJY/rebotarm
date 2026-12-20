"""Diagnostic-only gripper monitoring. Never sends commands or stops the arm."""
import math


class GripperMonitor:
    def __init__(self, lower, upper, torque_limit=.7, duration=.1):
        self.lower, self.upper = lower, upper
        self.torque_limit, self.duration = torque_limit, duration
        self.since = None
        self.previous_time = None
        self.last_warning = -math.inf

    def update(self, timestamp, measured, command, torque):
        if self.previous_time is not None and (timestamp <= self.previous_time or
                                               timestamp-self.previous_time > .1):
            self.since = None  # A missing sample interval is not sustained evidence.
        self.previous_time = timestamp
        message = None
        if not all(math.isfinite(v) for v in (measured, command, torque)):
            self.since = None
            message = '夹爪遥测无效'
        elif measured < self.lower-.08 or measured > self.upper+.08:
            message = '夹爪实测位置超出标定范围 0.08 rad'
        elif command < self.lower+.02-.002 or command > self.upper+.002:
            message = '夹爪指令超出配置范围'
        elif abs(torque) > self.torque_limit:
            if self.since is None:
                self.since = timestamp
            if timestamp-self.since >= self.duration-1e-9:
                message = '夹爪反馈力矩持续超过 0.7 N·m（≥100 ms）'
        else:
            self.since = None
        if message and timestamp-self.last_warning >= 1.:
            self.last_warning = timestamp
            return message
        return None
