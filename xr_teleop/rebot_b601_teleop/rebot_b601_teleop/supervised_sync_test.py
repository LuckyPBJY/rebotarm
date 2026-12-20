"""Explicitly selected supervised hardware test; production defaults untouched."""
import json
import time
import numpy as np

from . import config as C
from .hardware_controller import RebotB601DMHardwareController
from .synchronized_reference_shaper import SynchronizedReferenceShaper


class SupervisedSyncTestController(RebotB601DMHardwareController):
    support_warning_fraction = .7

    def __init__(self, *args, **kwargs):
        if (not kwargs.get('continuous_limit_guard') or not kwargs.get('enable_hold_transfer')
                or not kwargs.get('enable_shaping', True) or kwargs.get('tune_file') is not None):
            raise ValueError('Test requires continuous limit protection, hold transfer, shaping and no hot tuning')
        # Fail before opening devices if the optional dependency is missing.
        import ruckig  # noqa: F401
        self._test_warnings = 0
        self._test_last_warning_ns = 0
        self._test_last_event = None
        super().__init__(*args, **kwargs)
        jc = self.joint_controller
        old = jc.shaper
        jc.shaper = SynchronizedReferenceShaper(old.vmax, old.amax, old.jmax,
            omega=old.omega, lower=C.ARM_LOWER, upper=C.ARM_UPPER,
            synchronization='time', target_filter_tau=.04, target_filter_tau_max=.2)
        jc.shaper.reset(old.p, v=old.v, a=old.a)

    def _start_hardware(self):
        super()._start_hardware()
        self._frozen = True
        print('[同步测试] 已使能并冻结在当前位置。连接Pico后按X解除冻结；不设置额外运动幅度限制。', flush=True)

    def _pre_ik_update(self):
        x = self.xr_client.get_button_state_by_name('X')
        if x and not self._prev_x_button:
            if not self._frozen:
                self._frozen = True
                print('[同步测试] 已冻结。', flush=True)
            else:
                grip = float(self.xr_client.get_key_value_by_name(
                    self.manipulator_config['right_arm']['control_trigger']))
                if not getattr(self,'_mit_delivery_healthy',True):
                    print('[发送故障] 保持指令尚未完整提交，继续带支撑冻结。',flush=True)
                elif grip > .9:
                    print('[同步测试] 请先松开跟随键，再按X解除冻结。', flush=True)
                elif self._q_meas is None or not np.isfinite(self._q_meas).all():
                    print('[同步测试] 无有效关节反馈，保持冻结。', flush=True)
                elif self._vel_meas is None or not np.isfinite(self._vel_meas).all() or np.max(abs(self._vel_meas)) > .05:
                    print('[同步测试] 等机械臂停稳后再按X。', flush=True)
                else:
                    self._frozen = False
                    print('[同步测试] 已解除冻结。', flush=True)
        self._prev_x_button = x

    def _start_return_to_zero(self):
        self._frozen = True
        print('[同步测试] 本轮A键只冻结，不执行自动回零。', flush=True)

    def _test_guard(self):
        jc = self.joint_controller
        if (self._q_meas is None or self._frozen or not self._was_following
                or self._returning or jc._holding or jc._last_command is None):
            return
        reference = np.clip(self._q_meas, C.ARM_LOWER, C.ARM_UPPER)
        required = (jc.hold_bias + jc._last_command.kp*(jc._last_command.pos-reference)
                    + jc._fric_static + jc.limit_guard_correction)
        ratios = abs(required)/jc.hold_bias_limit
        now_ns = time.monotonic_ns()
        if (np.max(ratios) >= self.support_warning_fraction
                and now_ns-getattr(self, '_test_last_warning_ns', 0) >= 2_000_000_000):
            self._test_last_warning_ns = now_ns
            self._test_warnings += 1
            self._test_last_event = dict(t_mono_ns=now_ns, reason='support_budget_margin_warning',
                required_hold_bias_nm=required.tolist(), budget_ratios=ratios.tolist(),
                action='diagnostic_only', count=self._test_warnings)
            print('[同步测试承重告警] '+json.dumps(self._test_last_event), flush=True)

    def _send_command(self):
        # A warning does not replace the controller's physical joint-limit guard
        # or its command-payload limit. Normal load must not lock the XR input.
        if self.robot is not None and self._started:
            self._test_guard()
        super()._send_command()

    def _live_controller_json(self):
        info = json.loads(super()._live_controller_json())
        info['supervised_sync_test'] = dict(enabled=True, synchronization='time',
            target_filter_tau_s=.04, target_filter_tau_max_s=.2,
            filter_velocity_tau_s=.1, filter_speed_scale_rad_s=.05, omega_used=False,
            support_warning_fraction=self.support_warning_fraction,
            support_warning_action='diagnostic_only',
            additional_motion_amplitude_limit=False,
            startup_frozen=True, automatic_return_disabled=True,
            last_guard_event=self._test_last_event)
        return json.dumps(info)
