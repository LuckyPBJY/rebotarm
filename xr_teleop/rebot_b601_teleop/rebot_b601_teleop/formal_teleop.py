"""Accepted V5 teleop with operator A-button homing through normal commands.

The homing producer owns only pre-shaper action. It cannot send motor commands,
reset the shared shaper or bypass its limits/support/transport/recording path.
Historical supervised entry retains its A-freeze policy unless selected.
"""
import json,time
import numpy as np
import meshcat.transformations as tf
from . import config as C
from .continuous_load_test import ContinuousLoadTestController,CompletedArmInput


class FormalTeleopController(ContinuousLoadTestController):
    def _home_now(self):return time.monotonic()

    def _start_return_to_zero(self):
        jc=self.joint_controller
        if getattr(self,'_formal_home_x_edge',False):
            print('[回零] X键冻结优先，本次A键不启动回零。',flush=True);return
        if (not jc.load_support_ready or jc.load_support_fault
                or not getattr(self,'_mit_delivery_healthy',True)
                or not getattr(self,'_feedback_delivery_healthy',True)):
            print('[回零] 支撑或反馈/发送未就绪，保持当前位置。',flush=True);return
        q=np.clip(self._action_reference(),C.ARM_LOWER,C.ARM_UPPER)
        if q.shape!=(6,) or not np.isfinite(q).all():raise ValueError('Invalid homing action anchor')
        distance=abs(q)
        # Quintic peak v=1.875D/T,a=10sqrt(3)D/(3T²),j=60D/T³.
        # The existing shaper still bounds every actual command independently.
        duration=max(float(getattr(self,'return_duration',2.)),
            1.15*float(np.max(1.875*distance/jc.shaper.vmax))+.3,
            1.15*float(np.max(np.sqrt((10*np.sqrt(3)/3)*distance/jc.shaper.amax))),
            1.15*float(np.max(np.cbrt(60*distance/jc.shaper.jmax))))
        self._formal_home_q0=q.copy();self.return_duration_actual=duration
        self._formal_home_t0=self._home_now();self._formal_home_last_error=None
        self._formal_home_improve_t=self._formal_home_t0
        self._formal_home_publish_pending=False;self._returning=True;self._frozen=False
        print(f'[回零] A键平滑回零，规划{duration:.1f}s；沿用当前六轴限速/加速度/jerk，X可中途冻结。',flush=True)

    def _pre_ik_update(self):
        was_returning=getattr(self,'_returning',False)
        previous_x=getattr(self,'_prev_x_button',False)
        super()._pre_ik_update()
        self._formal_home_x_edge=bool(self._prev_x_button and not previous_x)
        if was_returning and self._frozen:
            self._returning=False;self._formal_home_publish_pending=False
            print('[回零] 已取消并冻结；未自动继续回零。',flush=True)

    def _drive_return_to_zero(self):
        if not self._returning:return False
        jc=self.joint_controller
        if (not jc.load_support_ready or jc.load_support_fault
                or not getattr(self,'_mit_delivery_healthy',True)
                or not getattr(self,'_feedback_delivery_healthy',True)):
            self._returning=False;self._frozen=True
            self._formal_home_publish_pending=False
            print('[回零] 支撑/反馈/发送故障，取消回零并保留带支撑冻结。',flush=True);return False
        elapsed=self._home_now()-self._formal_home_t0
        s=float(np.clip(elapsed/self.return_duration_actual,0.,1.))
        alpha=10*s**3-15*s**4+6*s**5
        self._formal_home_target=(1-alpha)*self._formal_home_q0
        self._seed_ik(self._formal_home_target)
        pose=np.asarray(self.placo_robot.get_T_world_frame(C.TCP_FRAME_NAME),float)
        self._formal_home_goal=np.r_[pose[:3,3],tf.quaternion_from_matrix(pose)]
        self._formal_home_publish_pending=True
        if s>=1.:
            err=float(np.max(abs(self._q_meas)));speed=float(np.max(abs(self._vel_meas)))
            now=self._home_now()
            if self._formal_home_last_error is None or err<self._formal_home_last_error-np.radians(.05):
                self._formal_home_last_error=err;self._formal_home_improve_t=now
            reference_arrived=max(abs(jc.shaper.p))<np.radians(.05) and max(abs(jc.shaper.v))<.01
            settled=reference_arrived and err<np.radians(1.5) and speed<.05
            stalled=reference_arrived and speed<.02 and now-self._formal_home_improve_t>.5
            timeout=elapsed>self.return_duration_actual+3.
            if settled or stalled or timeout:
                self._returning=False;self._frozen=True
                for name in self.manipulator_config:
                    for attr in ['ref_ee_xyz','ref_ee_quat','ref_controller_xyz','ref_controller_quat']:
                        getattr(self,attr)[name]=None
                message='已到零位附近' if settled else '未完全到零位，已停稳冻结' if stalled else '回零等待超时，已冻结'
                print(f'[回零] {message}，实测最大残差{np.degrees(err):.2f}°。松开侧键后按X，再重新接合继续遥操。',flush=True)
        return True

    def _publish_completed_arm_input(self):
        if not getattr(self,'_formal_home_publish_pending',False):
            return super()._publish_completed_arm_input()
        target=self._formal_home_target.copy();goal=self._formal_home_goal.copy()
        target.setflags(write=False);goal.setflags(write=False)
        feedback=getattr(self,'_feedback_record_snapshot',None) or {}
        # active=False prevents a held side key overriding the home producer;
        # the ordinary _returning command branch consumes this atomic target.
        self._completed_arm_input=CompletedArmInput(False,target,goal,time.monotonic_ns(),int(feedback.get('sequence',-1)))
        self._completed_cartesian_goal=goal
        self._formal_home_publish_pending=False

    def _send_command(self):
        # The historical return path skips the ordinary hold handoff after
        # returning=True. Restore that handoff for an interrupted formal home,
        # on the control-thread owner, never by mutating it from the IK thread.
        if (self._frozen and not self._returning and getattr(self,'_cmd_was_returning',False)
                and getattr(self,'_mit_delivery_healthy',True)
                and getattr(self,'_feedback_delivery_healthy',True)):
            self.joint_controller.enter_hold(self._q_meas)
        super()._send_command()

    def _live_controller_json(self):
        info=json.loads(super()._live_controller_json())
        info['supervised_sync_test']['automatic_return_disabled']=False
        info['operator_buttons']=dict(A='smooth_joint_zero_then_freeze',X='freeze_or_unfreeze',B='record_or_confirm_save',Y='discard')
        info['homing']=dict(action_source='continuous_retained_action_quintic',limits_source='existing_joint_shaper',
            clock='monotonic',completion='reference_arrived_and_actual_settled',completion_position_tolerance_deg=1.5,
            interruption='X_or_support_feedback_transport_fault',normal_control_parameters_unchanged=True)
        return json.dumps(info)
