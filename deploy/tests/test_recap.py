"""Device-free RECAP contract, arbitration and real H5 writer regressions."""
import ast
import dataclasses
import json
import os
from pathlib import Path
import tempfile
import time
import types
import unittest
from unittest.mock import patch

import test_robot_inference as setup
import h5py
import numpy as np
from robot_inference.recap import RecapTokenize, conditioning_metadata
from robot_inference.intervention import Intervention, HumanInput
from robot_inference.tasks import activate_task, available_tasks, validation_directory, task_fingerprint, RECAP_ENV
from robot_inference.recap_recording import RecapEpisodeRecorder, RecapAsyncRecorder, publish_labeled
from robot_inference.recording_admission import ReceiveCameraHealth, camera_admission, ADMISSION_WAIT_NS
from robot_inference.gripper_handoff import GripperTakeover
from rebot_b601_teleop import config as C
from rebot_b601_teleop.binary_gripper import closed_from_travel
from robot_inference.supervisor import TaskRunner
from test_task_supervisor import FakeBackend, FakeConsole
from test_tasks import TaskTests, BLOCKS
from check_compact_recording import sample

ROOT = setup.ROOT
TASK = 'Stack all three blocks on top of one another in the plate.'
PACKAGE = ROOT.parent/'checkpoints/RECAP'/TASK


class Encoder:
    def encode(self, text, add_bos=True):
        self.text = text
        return [1]+list(text.encode())
    def decode(self, values): return bytes(values[1:]).decode()


def tokenizer(limit=500):
    return types.SimpleNamespace(_tokenizer=Encoder(), _max_len=limit)


class TokenTests(unittest.TestCase):
    def test_exact_parity_with_delivered_adapter_for_100_states(self):
        tree = ast.parse((PACKAGE/'run_recap.py').read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'RecapTokenize')
        namespace = dict(dataclasses=dataclasses, np=np)
        exec(compile(ast.Module(body=[cls], type_ignores=[]), '<delivered-tokenizer>', 'exec'), namespace)
        rng = np.random.default_rng(42)
        states=[np.linspace(-1,1,7), *rng.uniform(-1.5,1.5,(99,7))]
        for condition in ('positive','negative'):
            for state in states:
                data = dict(prompt=np.asarray(TASK), state=state)
                ours = RecapTokenize(tokenizer(),condition)(data)
                reference = namespace['RecapTokenize'](tokenizer(),condition)(data)
                np.testing.assert_array_equal(ours['tokenized_prompt'], reference['tokenized_prompt'])
                np.testing.assert_array_equal(ours['tokenized_prompt_mask'], reference['tokenized_prompt_mask'])

    def test_text_order_and_original_prompt_punctuation(self):
        for condition in ('positive','negative'):
            tok = tokenizer(); RecapTokenize(tok,condition)(dict(prompt=TASK, state=np.zeros(7)))
            self.assertIn('plate., State: ', tok._tokenizer.text)
            self.assertTrue(tok._tokenizer.text.endswith(f';\nAdvantage: {condition};\nAction: '))

    def test_invalid_state_condition_and_overflow_are_rejected(self):
        for state in (np.zeros(32), np.full(7,np.nan)):
            with self.assertRaises(ValueError): RecapTokenize(tokenizer())(dict(prompt=TASK,state=state))
        with self.assertRaises(ValueError): RecapTokenize(tokenizer(), 'neutral')(dict(prompt=TASK,state=np.zeros(7)))
        with self.assertRaises(ValueError): RecapTokenize(tokenizer(2))(dict(prompt=TASK,state=np.zeros(7)))

    def test_condition_metadata_is_specific_and_rejects_invalid_conditions(self):
        positive=conditioning_metadata(True,'positive');negative=conditioning_metadata(True,'negative')
        self.assertEqual(negative['advantage_condition'],'negative')
        self.assertNotEqual(positive['encoding_version'],negative['encoding_version'])
        self.assertIsNone(conditioning_metadata(False,'negative')['advantage_condition'])
        with self.assertRaises(ValueError):conditioning_metadata(True,'neutral')

    def test_current_task_server_condition_must_match_selected_manifest(self):
        from robot_inference.mode import validate_metadata
        with patch.dict(os.environ):
            deployment=activate_task(ROOT,TASK,recap=True)
            condition=deployment['advantage_condition']
            meta=dict(profile='rtc',checkpoint_step=deployment['profiles']['rtc']['step'],
                task_name=TASK,prompt=deployment['prompt'],task_fingerprint=task_fingerprint(ROOT),
                normalization_sha256=deployment['profiles']['rtc']['normalization_sha256'],
                action_dim=7,action_horizon=50,control_hz=30,action_space='absolute_joint_positions',
                state_key='obs/joints/qpos',camera_keys=['obs/images/base_camera','obs/images/wrist_camera'],
                execution=dict(rtc_enabled=True,rtc_method='trained'),rtc=dict(mode='trained',max_delay=10),
                **conditioning_metadata(True,condition))
            validate_metadata(meta,True,'rtc')
            opposite='positive' if condition=='negative' else 'negative'
            meta.update(conditioning_metadata(True,opposite))
            with self.assertRaisesRegex(ValueError,'Advantage encoding'):validate_metadata(meta,True,'rtc')


class SelectionTests(unittest.TestCase):
    def test_condition_is_explicit_and_changes_fingerprint_without_changing_language(self):
        helper=TaskTests('test_new_task_selects_both_197500_models_and_own_assets');helper.setUp()
        try:
            import shutil
            nested=helper.base/'checkpoints/RECAP'/BLOCKS;nested.parent.mkdir()
            shutil.copytree(helper.base/'checkpoints'/BLOCKS,nested)
            manifest=nested/'manifest.json';value=json.loads(manifest.read_text());fingerprints=[]
            for condition in ('positive','negative'):
                value['advantage_condition']=condition;manifest.write_text(json.dumps(value))
                deployment=activate_task(helper.root,BLOCKS,recap=True)
                self.assertEqual(deployment['advantage_condition'],condition)
                self.assertEqual(deployment['prompt'],BLOCKS+'.')
                fingerprints.append(task_fingerprint(helper.root))
            self.assertNotEqual(*fingerprints)
            for invalid in ('neutral',None,True):
                value['advantage_condition']=invalid;manifest.write_text(json.dumps(value))
                with self.assertRaises(ValueError):activate_task(helper.root,BLOCKS,recap=True)
        finally:helper.doCleanups()

    def test_nested_selection_is_explicit_and_preserves_manifest_language(self):
        helper = TaskTests('test_new_task_selects_both_197500_models_and_own_assets')
        helper.setUp()
        try:
            base = helper.base/'checkpoints'
            original = base/BLOCKS
            nested = base/'RECAP'/BLOCKS
            nested.parent.mkdir(); import shutil; shutil.copytree(original, nested)
            manifest = nested/'manifest.json'; value = json.loads(manifest.read_text())
            value['advantage_condition']='positive'; value['profiles'].pop('baseline')
            manifest.write_text(json.dumps(value))
            normal = activate_task(helper.root,BLOCKS,recap=False)
            normal_report = validation_directory(helper.root)
            normal_fp = task_fingerprint(helper.root)
            recap = activate_task(helper.root,BLOCKS,recap=True)
            self.assertEqual(recap['prompt'],BLOCKS+'.')
            self.assertEqual(normal['prompt'],BLOCKS)
            self.assertNotEqual(validation_directory(helper.root),normal_report)
            self.assertNotEqual(task_fingerprint(helper.root),normal_fp)
            self.assertEqual(available_tasks(helper.root)[0]['models'],{'rtc':197500})
            self.assertTrue(recap['profiles']['rtc']['checkpoint'].startswith(str(nested)))
        finally: helper.doCleanups()

    def test_missing_recap_never_falls_back_to_normal(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            with self.assertRaises(ValueError): activate_task(Path(tmp)/'deploy',BLOCKS,recap=True)


class ArbitrationTests(unittest.TestCase):
    def test_toggle_edge_and_generation_reject_old_human_publications(self):
        a=Intervention(); self.assertIsNone(a.toggle());a.start()
        self.assertTrue(a.button(True));self.assertFalse(a.button(True));self.assertFalse(a.button(False))
        mode,epoch=a.toggle();self.assertEqual(mode,'human')
        sample=HumanInput(epoch,100,True,np.zeros(6),1,np.r_[np.zeros(3),1.,0,0,0])
        self.assertTrue(a.publish(sample));mode,_=a.toggle();self.assertEqual(mode,'resuming')
        self.assertFalse(a.publish(sample));a.model_generation=3
        self.assertFalse(a.accept_model(2));self.assertTrue(a.accept_model(3))
        self.assertEqual(a.snapshot()[0],'model')
        a.stop();self.assertIsNone(a.toggle())

    def test_published_arrays_are_copied_and_readonly(self):
        a=Intervention();a.start();_,epoch=a.toggle();q=np.zeros(6)
        a.publish(HumanInput(epoch,1,False,q,0,np.zeros(7)));q[:]=4
        self.assertTrue(np.all(a.snapshot()[2].joints==0))
        with self.assertRaises(ValueError):a.snapshot()[2].joints[0]=1

    def test_source_is_not_confused_with_training_advantage(self):
        self.assertEqual(conditioning_metadata(True)['advantage_condition'],'positive')
        self.assertIsNone(conditioning_metadata(False)['advantage_condition'])



class GripperTakeoverTests(unittest.TestCase):
    def test_closed_grasp_survives_released_trigger_until_press_then_release(self):
        gate=GripperTakeover();gate.begin(2,1)
        self.assertEqual([gate.adopt(2,v) for v in (0,0,1,1,0)],[1,1,1,1,0])
        self.assertTrue(gate.synchronized)

    def test_open_gripper_survives_initial_pressed_trigger_until_release_then_press(self):
        gate=GripperTakeover();gate.begin(2,0)
        self.assertEqual([gate.adopt(2,v) for v in (1,1,0,1)],[0,0,0,1])

    def test_matching_trigger_takes_over_immediately_and_new_epoch_rearms(self):
        gate=GripperTakeover();gate.begin(2,1)
        self.assertEqual(gate.adopt(2,1),1);self.assertTrue(gate.synchronized)
        self.assertEqual(gate.adopt(2,0),0)
        gate.begin(4,1);self.assertFalse(gate.synchronized)
        self.assertEqual(gate.adopt(4,0),1)
        with self.assertRaises(ValueError):gate.adopt(2,0)
        with self.assertRaises(ValueError):gate.adopt(4,2)


class ControllerTests(unittest.TestCase):
    @staticmethod
    def attach_pico(c):
        from queue import SimpleQueue
        c._policy_commands=SimpleQueue()
        c._xr_poll_ns=0;c._recap_x_down=False
        class Pico:
            x=False;toggle=False;right_click=False
            def get_button_state_by_name(self,name):
                return self.toggle if name=='A' else self.x if name=='X' else self.right_click if name=='right_axis_click' else False
        c.xr_client=Pico()

    def controller(self):
        from queue import SimpleQueue
        from robot_inference.recap_controller import RecapInferenceController
        from robot_inference.bridge import ActionMailbox
        c=RecapInferenceController.__new__(RecapInferenceController)
        c.intervention=Intervention();c.intervention.start()
        c._gripper_takeover=GripperTakeover();c.enable_gripper=True
        c._source_gripper_button=None;c._source_human_input=None
        c.gripper_pos_target={'right_arm':{C.GRIPPER_JOINT_NAME:C.GRIPPER_TRAVEL_M}}
        c.policy_mailbox=ActionMailbox()
        c._task_start_ns=time.monotonic_ns();c._task_end_ns=None;c._task_requested_ns=c._task_start_ns
        c._task_id='task';c._task_duration=None;c._task_reason=''
        c._hold_target=np.zeros(6);c._manual_anchor=None;c._manual_anchor_pending=False
        c._manual_ik_epoch=-1;c._manual_motor_epoch=-1;c._human_consuming=None
        c._resume_requested=False;c._recap_stop=None;c._recap_source=0
        c._policy_home_active=False;c._home_phase='idle';c._frozen=False;c._policy_active=True
        c._policy_record_commands=SimpleQueue();c._motion_requests=SimpleQueue()
        c._feedback_sequence=10;c._health_error=lambda:''
        class Session:
            phase='running';generation=1;_bootstrap=None;error=''
            starts=0
            def hold(self,reason='',**kwargs):
                self.phase='fault' if kwargs.get('fault') else 'held'
                c.policy_mailbox.publish(None,self.generation,time.monotonic_ns(),reason)
            def start(self):self.starts+=1;self.generation+=1;self.phase='observing'
        c.policy_session=Session()
        return c

    def test_motor_owner_inherits_closed_intent_not_object_limited_measured_angle(self):
        c=self.controller();c.set_gripper_binary(1)
        c._gripper_meas=np.array([C.GRIPPER_OPEN_RAD])
        for raw,expected in ((0,1),(0,1),(1,1),(0,0)):
            c._human_consuming=HumanInput(2,time.monotonic_ns(),True,np.zeros(6),raw,np.zeros(7))
            active,target=c._command_target_input()
            self.assertTrue(active);np.testing.assert_array_equal(target,np.zeros(6))
            self.assertEqual(closed_from_travel(c._current_gripper_travel(),C.GRIPPER_TRAVEL_M),expected)

    def test_gripper_seed_is_taken_when_motor_consumes_first_pico_input(self):
        c=self.controller();c.set_gripper_binary(0)
        c._handle_policy_command(dict(command='toggle_human'))
        c.set_gripper_binary(1)
        c._human_consuming=HumanInput(c.intervention.epoch,time.monotonic_ns(),False,np.zeros(6),0,np.zeros(7))
        c._command_target_input()
        self.assertEqual(closed_from_travel(c._current_gripper_travel(),C.GRIPPER_TRAVEL_M),1)

    def test_model_resume_is_not_blocked_by_manual_gripper_synchronization(self):
        c=self.controller();c.set_gripper_binary(1)
        c._gripper_takeover.begin(2,1)
        c._gripper_takeover.adopt(2,0)
        self.assertFalse(c._gripper_takeover.synchronized)
        c._human_consuming=None;c._policy_active=True;c._frozen=False
        c._policy_consuming=types.SimpleNamespace(action=np.zeros(7),created_ns=time.monotonic_ns(),sequence=1)
        c._fk_ee_pose=lambda *args:(np.zeros(3),np.array([1.,0.,0.,0.]))
        c._command_target_input()
        self.assertEqual(closed_from_travel(c._current_gripper_travel(),C.GRIPPER_TRAVEL_M),0)

    def test_takeover_cancels_model_and_keeps_task_running(self):
        c=self.controller();started=c._task_start_ns
        c.policy_mailbox.publish(np.zeros(7),1,time.monotonic_ns())
        c._handle_policy_command(dict(command='toggle_human'))
        self.assertEqual(c.intervention.snapshot()[0],'human')
        self.assertIsNone(c.policy_mailbox.snapshot().action)
        c._task_tick();self.assertIsNone(c._task_end_ns)
        self.assertEqual(c._task_start_ns,started)
        status=dict(phase='held');c._augment_policy_status(status)
        self.assertEqual(status['phase'],'running')

    def test_resume_waits_for_cancelled_bootstrap_before_starting_fresh_generation(self):
        from concurrent.futures import Future
        c=self.controller();c._handle_policy_command(dict(command='toggle_human'))
        pending=Future();c.policy_session._bootstrap=pending
        c._handle_policy_command(dict(command='toggle_human'));c._task_tick()
        self.assertEqual(c.policy_session.starts,0)
        self.assertEqual(c.intervention.snapshot()[0],'resuming')
        pending.set_result(None);c._task_tick()
        self.assertEqual(c.policy_session.starts,1)
        self.assertEqual(c.intervention.model_generation,2)
        self.assertIsNone(c._task_end_ns)

    def test_human_wait_and_resume_wait_are_handoff_but_fault_is_system(self):
        from rebot_b601_teleop.formal_teleop import FormalTeleopController
        c=self.controller();c._handle_policy_command(dict(command='toggle_human'))
        with patch.object(FormalTeleopController,'_send_command'):
            c._send_command();self.assertEqual(c._recap_source,3)
            c._handle_policy_command(dict(command='toggle_human'))
            c._send_command();self.assertEqual(c._recap_source,3)
            c._health_error=lambda:'feedback fault'
            c._send_command();self.assertEqual(c._recap_source,2)
            self.assertTrue(c._frozen)

    def test_manual_buttons_and_idle_support_label_the_consumed_input(self):
        from rebot_b601_teleop.formal_teleop import FormalTeleopController
        c=self.controller();c._handle_policy_command(dict(command='toggle_human'))
        epoch=c.intervention.epoch
        cases=[(False,0,3),(False,0,3),(True,0,1),(True,0,1),
               (False,0,3),(False,1,1),(False,1,1),(False,0,1),(False,0,3)]
        with patch.object(FormalTeleopController,'_send_command'):
            for active,grip,expected in cases:
                c.intervention.publish(HumanInput(epoch,time.monotonic_ns(),active,np.zeros(6),grip,np.zeros(7)))
                c._send_command()
                self.assertEqual(c._recap_source,expected)
                self.assertIsNotNone(c._human_consuming)
                self.assertFalse(c._frozen)  # Label 3 must not freeze support/control.
                c._send_command()  # Reusing the same release input keeps its label.
                self.assertEqual(c._recap_source,expected)

    def test_new_manual_epoch_does_not_invent_a_gripper_release(self):
        c=self.controller()
        pressed=HumanInput(2,time.monotonic_ns(),False,np.zeros(6),1,np.zeros(7))
        self.assertEqual(c._human_action_source(pressed),1)
        idle=HumanInput(4,time.monotonic_ns(),False,np.zeros(6),0,np.zeros(7))
        self.assertEqual(c._human_action_source(idle),3)
        self.assertEqual(c._human_action_source(idle),3)

    def test_source_change_leaves_adopted_arm_and_gripper_commands_identical(self):
        from rebot_b601_teleop.formal_teleop import FormalTeleopController
        results=[];labels=[]
        for legacy in (True,False):
            c=self.controller();c.set_gripper_binary(1)
            c._handle_policy_command(dict(command='toggle_human'))
            if legacy:c._human_action_source=lambda sample:1
            commands=[];sources=[]
            def send(self):
                active,target=self._command_target_input()
                commands.append((active,target.tolist(),self._current_gripper_travel(),
                                 self._frozen,self._tracking_motion_requested))
            with patch.object(FormalTeleopController,'_send_command',send):
                for active,raw in [(False,0),(True,0),(False,0),(False,1),(False,0),(False,0)]:
                    c.intervention.publish(HumanInput(c.intervention.epoch,time.monotonic_ns(),active,np.ones(6)*.1,raw,np.zeros(7)))
                    c._send_command();sources.append(c._recap_source)
            results.append(commands);labels.append(sources)
        self.assertEqual(results[0],results[1])
        self.assertEqual(labels,[[1,1,1,1,1,1],[3,1,3,1,1,3]])

    def test_old_model_generation_cannot_reclaim_control(self):
        from rebot_b601_teleop.formal_teleop import FormalTeleopController
        c=self.controller();c._handle_policy_command(dict(command='toggle_human'))
        c._handle_policy_command(dict(command='toggle_human'));c._task_tick()
        c.policy_mailbox.publish(np.zeros(7),1,time.monotonic_ns())
        with patch.object(FormalTeleopController,'_send_command'):
            c._send_command()
        self.assertEqual(c.intervention.snapshot()[0],'resuming')
        self.assertEqual(c._recap_source,3)

    def test_sources_switch_on_consumed_input_not_stationary_joints_or_button_time(self):
        from rebot_b601_teleop.formal_teleop import FormalTeleopController
        from robot_inference.controller import InferenceController
        c=self.controller();c._policy_generation=1;c._policy_blocked_generation=-1
        c._policy_last_error='';c._fk_ee_pose=lambda *args:(np.zeros(3),np.array([1.,0.,0.,0.]))
        c._current_gripper_travel=lambda:0.
        captured=[]
        with patch.object(FormalTeleopController,'_send_command'), \
             patch.object(InferenceController,'_recording_tick',lambda self,**kw:captured.append(kw['action']['source'])):
            c._recording_tick(action={'qpos':np.zeros(7)})
            c._handle_policy_command(dict(command='toggle_human'))
            c._send_command();c._recording_tick(action={'qpos':np.zeros(7)})
            epoch=c.intervention.epoch
            # A valid stationary Pico input is still Pico provenance.
            c.intervention.publish(HumanInput(epoch,time.monotonic_ns(),True,np.zeros(6),0,np.zeros(7)))
            c._send_command();c._recording_tick(action={'qpos':np.zeros(7)})
            self.assertIsNotNone(c._human_consuming)
            c._handle_policy_command(dict(command='toggle_human'))
            c.intervention.model_generation=2
            c._send_command();c._recording_tick(action={'qpos':np.zeros(7)})
            c.policy_mailbox.publish(np.zeros(7),1,time.monotonic_ns())
            c._send_command();c._recording_tick(action={'qpos':np.zeros(7)})
            self.assertEqual(c.intervention.snapshot()[0],'resuming')
            c.policy_mailbox.publish(np.zeros(7),2,time.monotonic_ns())
            c._send_command();c._recording_tick(action={'qpos':np.zeros(7)})
            self.assertTrue(c._policy_active);self.assertEqual(c._policy_consuming.generation,2)
            c._health_error=lambda:'feedback fault'
            c._send_command();c._recording_tick(action={'qpos':np.zeros(7)})
        self.assertEqual(captured,[0,3,1,3,3,0,2])

    def test_ready_pico_input_adopted_immediately_does_not_invent_a_handoff_row(self):
        from rebot_b601_teleop.formal_teleop import FormalTeleopController
        c=self.controller();c._handle_policy_command(dict(command='toggle_human'))
        epoch=c.intervention.epoch
        c.intervention.publish(HumanInput(epoch,time.monotonic_ns(),False,np.zeros(6),1,np.zeros(7)))
        with patch.object(FormalTeleopController,'_send_command'):c._send_command()
        self.assertEqual(c._recap_source,1)
        self.assertEqual(c._human_consuming.gripper,1)

    def test_stale_human_action_is_rejected_by_motor_owner(self):
        from rebot_b601_teleop.formal_teleop import FormalTeleopController
        c=self.controller();c._handle_policy_command(dict(command='toggle_human'))
        epoch=c.intervention.epoch
        c.intervention.publish(HumanInput(epoch,time.monotonic_ns()-101_000_000,True,np.zeros(6),0,np.zeros(7)))
        with patch.object(FormalTeleopController,'_send_command'):
            c._send_command()
        self.assertEqual(c._recap_source,2)
        self.assertIsNone(c._human_consuming)
        self.assertIn('stale',c._policy_last_error)

    def test_first_human_anchor_preserves_last_action_until_engagement(self):
        c=self.controller();c._hold_target[:]=.4
        c._handle_policy_command(dict(command='toggle_human'))
        c._hold_target[:]=.1  # A supported hold may have a different reference.
        np.testing.assert_array_equal(c._action_reference(),np.full(6,.4))

    def test_timeout_ends_the_task_even_in_human_mode(self):
        c=self.controller();c._handle_policy_command(dict(command='toggle_human'))
        c._task_duration=.1;c._task_start_ns=time.monotonic_ns()-200_000_000
        c._task_tick()
        self.assertIsNotNone(c._task_end_ns)
        self.assertEqual(c._recap_stop[1],'time_limit')
        self.assertEqual(c.intervention.snapshot()[0],'inactive')

    def test_pico_end_is_early_and_unlabelled_in_all_active_modes(self):
        for mode in ('model','human','resuming'):
            with self.subTest(mode=mode):
                c=self.controller();c.intervention.mode=mode
                c._task_duration=60;c._task_start_ns=time.monotonic_ns()-2_000_000_000
                c._handle_policy_command(dict(command='end_task',task_id=c._task_id))
                self.assertEqual(c._task_reason,'pico_x')
                self.assertLess((c._task_end_ns-c._task_start_ns)/1e9,3.)
                self.assertEqual(c.policy_session.phase,'held')
                self.assertEqual(c.intervention.snapshot()[0],'inactive')
                self.assertEqual(c._recap_stop,(c._task_end_ns,'pico_x',False))
                self.assertTrue(c._policy_record_commands.empty())  # No automatic success/failure label.
                cutoff=c._task_end_ns
                c._handle_policy_command(dict(command='end_task',task_id=c._task_id))
                self.assertEqual(c._task_end_ns,cutoff)

    def test_old_pico_end_cannot_end_another_round(self):
        c=self.controller();c._handle_policy_command(dict(command='end_task',task_id='previous'))
        self.assertIsNone(c._task_end_ns)
        self.assertEqual(c.policy_session.phase,'running')

    def test_right_a_toggles_on_edges_and_right_stick_is_ignored(self):
        c=self.controller();self.attach_pico(c)
        def poll():c._xr_poll_ns=0;c._poll_pico_input()
        c.xr_client.right_click=True;poll()
        self.assertTrue(c._policy_commands.empty())
        c.xr_client.toggle=True;poll()
        first=c._policy_commands.get_nowait()
        self.assertEqual(first,dict(command='toggle_human'))
        poll();self.assertTrue(c._policy_commands.empty())
        c.xr_client.toggle=False;poll();self.assertTrue(c._policy_commands.empty())
        c.xr_client.toggle=True;poll()
        second=c._policy_commands.get_nowait()
        self.assertEqual(second,first)
        c._handle_policy_command(first)
        self.assertEqual(c.intervention.snapshot()[0],'human')
        c._handle_policy_command(second)
        self.assertEqual(c.intervention.snapshot()[0],'resuming')
        self.assertTrue(c._motion_requests.empty())
        self.assertFalse(c._policy_home_active)

    def test_recap_a_cannot_trigger_inherited_home_or_recorder_buttons(self):
        from robot_inference.controller import InferenceController
        c=self.controller()
        def sample(self):
            self._xr_a_val=1.
            self._xr_buttons=dict(B=True,Y=True,right_axis_click=True)
        with patch.object(InferenceController,'_sample_xr_health',sample):
            c._sample_xr_health()
        self.assertEqual(c._xr_a_val,0.)
        self.assertFalse(any(c._xr_buttons.values()))
        c._xr_a_val=1.
        c._poll_return_button();c._pre_ik_update()
        self.assertTrue(c._motion_requests.empty())
        self.assertFalse(c._policy_home_active)

    def test_x_edge_wins_over_takeover_and_does_not_repeat_in_next_round(self):
        c=self.controller();self.attach_pico(c)
        def poll():c._xr_poll_ns=0;c._poll_pico_input()
        c.xr_client.x=c.xr_client.toggle=True;poll()
        command=c._policy_commands.get_nowait()
        self.assertEqual(command,dict(command='end_task',task_id='task'))
        self.assertTrue(c._policy_commands.empty())
        c._handle_policy_command(command)
        c._handle_policy_command(dict(command='start',task_id='next',duration_s=60))
        poll();self.assertTrue(c._policy_commands.empty())
        c.xr_client.x=False;poll();self.assertTrue(c._policy_commands.empty())
        c.xr_client.x=True;poll()
        self.assertEqual(c._policy_commands.get_nowait(),dict(command='end_task',task_id='next'))

    def test_x_before_first_task_keeps_the_hold_and_cancel_home_path(self):
        c=self.controller();self.attach_pico(c)
        c._task_start_ns=c._task_requested_ns=None
        c.xr_client.x=True;c._poll_pico_input()
        self.assertEqual(c._policy_commands.get_nowait(),dict(command='hold'))

    def test_bootstrap_abort_seals_recording_without_inventing_success(self):
        c=self.controller();c._task_start_ns=None
        c._finish_task('fault: bootstrap failure')
        self.assertIsNotNone(c._task_end_ns)
        self.assertTrue(c._recap_stop[2])

    def test_source_is_attached_at_action_capture_and_startup_hold_is_system(self):
        from robot_inference.controller import InferenceController
        c=self.controller();c._policy_active=False
        captured=[]
        with patch.object(InferenceController,'_recording_tick',lambda self,**kw:captured.append(kw['action'])):
            c._recording_tick(action={'qpos':np.zeros(7)})
            c._recap_source=1;c._recording_tick(action={'qpos':np.ones(7)})
        self.assertEqual([v['source'] for v in captured],[2,1])


class PicoThreadTests(unittest.TestCase):
    def run_case(self,fixed,stage='status'):
        import threading
        from robot_inference.controller import InferenceController
        from robot_inference.recap_controller import RecapInferenceController
        from rebot_b601_teleop.formal_teleop import FormalTeleopController
        c=ControllerTests().controller();ControllerTests.attach_pico(c)
        c._handle_policy_command(dict(command='toggle_human'))
        c._management_timing={};c._owned_worker_threads=[]
        stop=threading.Event();entered=threading.Event();release=threading.Event();published=threading.Event()
        owners=set();last=[0];failures=[]
        def producer():
            now=time.monotonic_ns()
            if now-last[0]<20_000_000:return
            last[0]=now;owners.add(threading.current_thread().name)
            epoch=c.intervention.epoch
            c.intervention.publish(HumanInput(epoch,now,False,np.zeros(6),1,np.zeros(7)))
            published.set()
        def block():
            if not entered.is_set():
                if not published.wait(1):raise RuntimeError('No synthetic Pico input')
                entered.set()
                if not release.wait(2):raise RuntimeError('Injected I/O was not released')
        c._capture_policy_images=block if stage=='camera' else lambda:None
        c._read_policy_command=(lambda **kwargs:block()) if stage=='command' else lambda **kwargs:None
        c._write_policy_status=(lambda **kwargs:block()) if stage=='status' else lambda **kwargs:None
        c._policy_clock=lambda event:event.wait()
        if fixed:c._poll_pico_input=producer
        else:c._poll_auxiliary_input=producer
        def manager():
            try:
                fn=RecapInferenceController._ik_thread if fixed else InferenceController._ik_thread
                fn(c,stop)
            except BaseException as e:failures.append(repr(e))
        manager_thread=threading.Thread(target=manager,name='offline-manager',daemon=True)
        manager_thread.start()
        try:
            assert entered.wait(2),'Manager did not reach injected blocking I/O'
            time.sleep(.130)
            with patch.object(FormalTeleopController,'_send_command'):
                c._send_command()
            sample=c.intervention.snapshot()[2]
            result=dict(manager_blocked=True,manager_stage=stage,injected_block_ms=130,
                sample_age_ms=(time.monotonic_ns()-sample.stamp_ns)/1e6,
                stale_fault=getattr(c,'_policy_last_error','')=='Pico action producer is stale',
                source=c._recap_source,frozen=c._frozen,input_owner_threads=sorted(owners),
                hardware_accessed=False)
        finally:
            release.set();stop.set();manager_thread.join(3)
            assert not manager_thread.is_alive() and not any(t.is_alive() for t in c._owned_worker_threads),'Owned worker leaked'
            assert not failures,failures
        return result

    def test_manager_io_stall_reproduces_old_fault_and_isolated_pico_stays_fresh(self):
        for stage in ('status','camera','command'):
            with self.subTest(stage=stage):
                old=self.run_case(False,stage);fixed=self.run_case(True,stage)
                self.assertTrue(old['stale_fault']);self.assertGreater(old['sample_age_ms'],100)
                self.assertEqual(old['source'],2);self.assertTrue(old['frozen'])
                self.assertFalse(fixed['stale_fault']);self.assertLess(fixed['sample_age_ms'],100)
                self.assertEqual(fixed['source'],1);self.assertFalse(fixed['frozen'])
                self.assertEqual(fixed['input_owner_threads'],['recap-pico-input'])

    def test_real_pico_producer_stall_still_holds_and_preserves_diagnostic_stage(self):
        import threading
        from robot_inference.controller import InferenceController
        from rebot_b601_teleop.formal_teleop import FormalTeleopController
        c=ControllerTests().controller();ControllerTests.attach_pico(c)
        c._handle_policy_command(dict(command='toggle_human'))
        c.intervention.publish(HumanInput(c.intervention.epoch,time.monotonic_ns(),False,np.zeros(6),1,np.zeros(7)))
        c._manual_motor_epoch=c.intervention.epoch
        entered=threading.Event();release=threading.Event();stop=threading.Event()
        def blocked_input():
            c._pico_input_stage=('buttons',time.monotonic_ns());entered.set();release.wait(2)
        c._poll_pico_input=blocked_input
        def manager(self,event):event.wait()
        with patch.object(InferenceController,'_ik_thread',manager):
            thread=threading.Thread(target=c._ik_thread,args=(stop,),daemon=True);thread.start()
            try:
                self.assertTrue(entered.wait(1));time.sleep(.130)
                with patch.object(FormalTeleopController,'_send_command'):c._send_command()
                self.assertEqual(c._policy_last_error,'Pico action producer is stale')
                self.assertTrue(c._frozen);self.assertEqual(c._recap_source,2)
                self.assertEqual(c._pico_input_stale['stage'],'buttons')
                self.assertGreater(c._pico_input_stale['sample_age_ms'],100)
                self.assertTrue(c._pico_input_stale['worker_alive'])
            finally:
                stop.set();release.set();thread.join(3)
            self.assertFalse(thread.is_alive())
            self.assertFalse(c._pico_input_worker.is_alive())

    def test_pico_worker_reports_sdk_errors_without_stopping_support_threads(self):
        import threading
        c=ControllerTests().controller();ControllerTests.attach_pico(c)
        stop=threading.Event()
        def fail():raise RuntimeError('Injected Pico SDK failure')
        c._poll_pico_input=fail
        thread=threading.Thread(target=c._pico_input_loop,args=(stop,),daemon=True);thread.start()
        try:
            deadline=time.monotonic()+1
            while c._policy_commands.empty() and time.monotonic()<deadline:time.sleep(.001)
            self.assertEqual(c._policy_commands.get_nowait(),dict(command='_fault',reason='Injected Pico SDK failure'))
            self.assertFalse(stop.is_set())  # Fault requests a hold, never an automatic unload.
        finally:stop.set();thread.join(2)
        self.assertFalse(thread.is_alive())

    def test_manager_auxiliary_hook_does_not_read_sdk(self):
        c=ControllerTests().controller();ControllerTests.attach_pico(c)
        c.xr_client.get_button_state_by_name=lambda name:self.fail('Manager read Pico SDK')
        c._poll_auxiliary_input()
        self.assertTrue(c._policy_commands.empty())


class AdmissionTests(unittest.TestCase):
    def test_exposure_clock_jump_does_not_hide_fresh_host_received_frames(self):
        now=10_000_000_000;health=ReceiveCameraHealth(['base','wrist']);latest={}
        for i in range(6):
            received=now+i*33_333_333
            latest={serial:dict(frame_number=i,jpeg=b'jpeg',host_rx_mono_ns=received,
                t_image_mono_ns=received+offset) for serial,offset in (('base',-2_000_000_000),('wrist',2_000_000_000))}
            health.update(latest,received)
        original={s:dict(f) for s,f in latest.items()}
        cameras=[types.SimpleNamespace(serial=s,get_compressed_frames=lambda s=s:{s:latest[s]}) for s in latest]
        status=camera_admission(cameras,[{},dict(mount='base'),dict(mount='wrist')],health,received)
        self.assertTrue(status['ready'],status)
        self.assertEqual(latest,original)
        self.assertFalse(status['h5_pairing_changed'])

    def test_missing_old_future_or_stopped_camera_is_still_rejected(self):
        now=10_000_000_000
        cases=[dict(host_rx_mono_ns=now-600_000_000),dict(host_rx_mono_ns=now+21_000_000),
               dict(host_rx_mono_ns=0),dict(jpeg=b''),dict(stopped=True)]
        for changes in cases:
            with self.subTest(changes=changes):
                frame=dict(frame_number=1,jpeg=b'jpeg',host_rx_mono_ns=now,t_image_mono_ns=now)
                frame.update({k:v for k,v in changes.items() if k!='stopped'})
                camera=types.SimpleNamespace(serial='base',_proc=types.SimpleNamespace(is_alive=lambda:not changes.get('stopped')),
                    get_compressed_frames=lambda:{'base':frame})
                self.assertFalse(camera_admission([camera],[dict(mount='base')],None,now)['ready'])

    def test_repeated_cached_frame_does_not_meet_stream_progress_gate(self):
        now=10_000_000_000;health=ReceiveCameraHealth(['base','wrist'])
        frames={s:dict(frame_number=1,jpeg=b'jpeg',host_rx_mono_ns=now,t_image_mono_ns=now) for s in ('base','wrist')}
        for i in range(10):health.update(frames,now+i*10_000_000)
        self.assertFalse(health.status(now+100_000_000)['ready'])
        self.assertEqual(health.status(now+100_000_000)['recent_frames'],dict(base=1,wrist=1))

    def test_camera_cache_read_failure_is_reported_as_not_ready(self):
        def failed():raise OSError('disconnected camera')
        camera=types.SimpleNamespace(serial='base',get_compressed_frames=failed)
        result=camera_admission([camera],[dict(mount='base')],None,10_000_000_000)
        self.assertFalse(result['ready']);self.assertIn('base:frame_read_failed:OSError',result['reasons'])

    def test_timeout_then_skip_without_file_then_recovery_saves_using_same_writer(self):
        c=ControllerTests().controller();ready=[False];clock=[time.monotonic_ns()]
        c._recording_ready=lambda:ready[0];c._rec_task_text=TASK
        c._record_camera_status=dict(reasons=['base:host_receive_not_fresh'])
        with tempfile.TemporaryDirectory() as tmp:
            r=RecordingTests().recorder(tmp,RecapAsyncRecorder);c.recorder=r;pid=r._process.pid
            try:
                with patch('robot_inference.recap_controller.time.monotonic_ns',side_effect=lambda:clock[0]):
                    c._handle_policy_command(dict(command='record',id='failed-request'));c._apply_record_buttons()
                    self.assertEqual(c._record_admission['phase'],'waiting');self.assertFalse(r.recording)
                    clock[0]+=ADMISSION_WAIT_NS+1;c._apply_record_buttons()
                    self.assertEqual(c._record_admission['phase'],'failed')
                    self.assertIn('Cameras are not ready',c._record_admission['error'])
                    self.assertIsNone(r.error);self.assertFalse(list(r.out_dir.glob('*.tmp')))
                    c._handle_policy_command(dict(command='skip_recording',id='skip'));c._apply_record_buttons()
                    self.assertFalse(r._sealed);self.assertEqual(r.episode_index,0)
                    ready[0]=True;c._handle_policy_command(dict(command='record',id='recovered-request'))
                    c._apply_record_buttons()
                    self.assertEqual(c._record_admission,dict(id='recovered-request',phase='recording',error=None))
                    self.assertTrue(r.recording);self.assertIsNone(r.error);self.assertEqual(r._process.pid,pid)
                    base=clock[0];RecordingTests().fill(r,base);r.stop_data(base+2_000_000_000,'time_limit')
                deadline=time.monotonic()+10
                while not (r.last_result and r.last_result.get('pending_label')):
                    r._poll()
                    if r.error:raise RuntimeError(r.error)
                    if time.monotonic()>deadline:raise RuntimeError('Seal timeout')
                    time.sleep(.01)
                r.label(False)
                while not r.last_result.get('success'):
                    r._poll()
                    if r.error:raise RuntimeError(r.error)
                    if time.monotonic()>deadline:raise RuntimeError('Publish timeout')
                    time.sleep(.01)
                self.assertEqual(Path(r.last_result['path']).name,'ep_0000.h5')
                with h5py.File(r.last_result['path']) as f:self.assertEqual(f['success'][()],0)
                self.assertEqual(r._process.pid,pid)
            finally:r.close()

    def test_camera_recovers_during_nonblocking_wait_and_disk_error_is_not_cleared(self):
        c=ControllerTests().controller();ready=[False]
        c._recording_ready=lambda:ready[0];c._rec_task_text=TASK
        class Recorder:
            recording=False;error=None;starts=0
            def start_episode(self,*args):self.recording=True;self.starts+=1;return 0
        r=Recorder();c.recorder=r
        c._handle_policy_command(dict(command='record',id='one'));c._apply_record_buttons()
        self.assertEqual(r.starts,0);ready[0]=True;c._apply_record_buttons()
        self.assertEqual(r.starts,1);self.assertEqual(c._record_admission['phase'],'recording')
        r.recording=False;r.error='disk reserve exhausted'
        c._handle_policy_command(dict(command='record',id='two'));c._apply_record_buttons()
        self.assertEqual(r.error,'disk reserve exhausted');self.assertEqual(r.starts,1)
        self.assertEqual(c._record_admission['error'],'disk reserve exhausted')


class RecordingTests(unittest.TestCase):
    def test_following_arm_keeps_recorded_closed_action_until_trigger_synchronizes(self):
        c=ControllerTests().controller();c.set_gripper_binary(1)
        with tempfile.TemporaryDirectory() as tmp:
            r=self.recorder(tmp);base=10_000_000_000;r.start_episode(TASK,start_mono_ns=base)
            try:
                for i in range(100):
                    raw=(0,0,1,0)[i//25]
                    c._human_consuming=HumanInput(2,time.monotonic_ns(),True,np.full(6,i*.001),raw,np.zeros(7))
                    active,target=c._command_target_input()
                    self.assertTrue(active);np.testing.assert_array_equal(target,np.full(6,i*.001))
                    travel=c._current_gripper_travel()
                    data=sample(i,base);data['action']['qpos'][6]=travel
                    data['action']['gripper']=[travel];data['action']['source']=1
                    r.add(**data)
                result=r.stop_data(base+2_000_000_000,'operator_hold')
                with h5py.File(result['path']) as f:
                    indices=np.rint(f['action/joints/qpos'][:,0]-.1).astype(int)
                    expected=np.where(indices<75,1,0)
                    np.testing.assert_array_equal(f['action/joints/qpos'][:,-1],expected)
                    np.testing.assert_array_equal(f['action/eef'][:,-1],expected)
                    self.assertTrue(np.all(f['action/source'][:]==1))
                    self.assertEqual(set(f['action/joints/qpos'][:,-1]),{0,1})
            finally:r.close()
    def test_button_labels_use_existing_paired_rows_and_do_not_change_other_fields(self):
        c=ControllerTests().controller();base=10_000_000_000
        expected=[]
        for i in range(100):
            follow=25<=i<50;grip=int(75<=i<90)
            value=HumanInput(2,base+i*20_000_000,follow,np.zeros(6),grip,np.zeros(7))
            expected.append(c._human_action_source(value))
        self.assertEqual([expected[i] for i in (0,25,50,75,90,91)],[3,1,3,1,1,3])
        with tempfile.TemporaryDirectory() as tmp:
            saved=[]
            for legacy in (True,False):
                r=self.recorder(Path(tmp)/str(legacy));r.start_episode(TASK,start_mono_ns=base)
                try:
                    for i in range(100):
                        data=sample(i,base);data['action']['source']=1 if legacy else expected[i]
                        r.add(**data)
                    result=r.stop_data(base+2_000_000_000,'operator_hold')
                    saved.append(publish_labeled(result,True)['path'])
                finally:r.close()
            with h5py.File(saved[0]) as old,h5py.File(saved[1]) as new:
                fields=[];new.visititems(lambda n,v:fields.append(n) if isinstance(v,h5py.Dataset) else None)
                self.assertEqual(len(fields),11)
                self.assertLess(len(new['t_mono_ns']),100)
                indices=np.rint(new['action/joints/qpos'][:,0]-.1).astype(int)
                np.testing.assert_array_equal(new['action/source'][:],np.asarray(expected)[indices])
                self.assertEqual(set(new['action/source'][:]),{1,3})
                for name in fields:
                    if name=='action/source':continue
                    if old[name].dtype.kind=='O':
                        for a,b in zip(old[name][:],new[name][:]):np.testing.assert_array_equal(a,b)
                    else:np.testing.assert_array_equal(old[name][()],new[name][()])

    def test_externally_reaped_writer_uses_exit_sentinel(self):
        import subprocess,sys
        with tempfile.TemporaryDirectory() as tmp:
            script=Path(tmp)/'writer_probe.py'
            script.write_text('import sys,signal,tempfile\n'
                +f'sys.path.insert(0,{str(ROOT/"tests")!r})\n'
                +'import test_robot_inference\n'
                +'from robot_inference.recap_recording import RecapAsyncRecorder\n'
                +'from multiprocessing.connection import wait\n'
                +'if __name__=="__main__":\n'
                +'    old=signal.signal(signal.SIGCHLD,signal.SIG_IGN)\n'
                +'    try:\n'
                +'        with tempfile.TemporaryDirectory() as tmp:\n'
                +'            r=RecapAsyncRecorder(tmp,disk_reserve_bytes=0)\n'
                +'            r.close();r.close()\n'
                +'            assert wait([r._process.sentinel],timeout=0)\n'
                +'            assert r._worker_closed\n'
                +'    finally:signal.signal(signal.SIGCHLD,old)\n')
            result=subprocess.run([sys.executable,str(script)],stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,text=True,timeout=35)
            self.assertEqual(result.returncode,0,result.stdout)
            self.assertNotIn('Traceback',result.stdout)

    def recorder(self, tmp, cls=RecapEpisodeRecorder):
        return cls(tmp, simulated=False,camera_expected=True,camera_trigger='wrist',
                   camera_info=[dict(serial='base',fps=30),dict(serial='wrist',fps=30)],
                   **({'disk_reserve_bytes':0} if cls is RecapAsyncRecorder else {}))

    def fill(self, recorder, base):
        for i in range(100):
            data=sample(i,base);data['action']['source']=(i//25)%4
            recorder.add(**data)

    def test_source_matches_the_same_nearest_action_and_failure_is_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.recorder(tmp);base=10_000_000_000
            r.start_episode(TASK,start_mono_ns=base);self.fill(r,base)
            result=r.stop_data(base+2_000_000_000,'time_limit')
            self.assertFalse(list(r.out_dir.glob('*.h5')))
            with h5py.File(result['path']) as f:
                self.assertEqual(int(f['success'][()]),-1)
                indices=np.rint(f['action/joints/qpos'][:,0]-.1).astype(int)
                np.testing.assert_array_equal(f['action/source'][:],(indices//25)%4)
                self.assertEqual(set(f['action/source'][:]),{0,1,2,3})
                self.assertEqual(f['action/source'].attrs['values'],
                    '0=model,1=pico_button_input,2=system_hold_startup_or_protection,3=handoff_or_manual_support')
                self.assertTrue(np.all(f['t_mono_ns'][:]<=base+2_000_000_000))
                self.assertEqual(len(f['obs/images/wrist_camera']),len(indices))
            saved=publish_labeled(result,False)
            with h5py.File(saved['path']) as f:
                self.assertEqual(int(f['success'][()]),0)
                self.assertEqual(f.attrs['end_mono_ns'],base+2_000_000_000)
                self.assertTrue(f.attrs['saved'])
            self.assertFalse(Path(result['path']).exists());r.close()

    def test_logical_cutoff_trims_already_queued_rows_and_does_not_include_label_wait(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.recorder(tmp);base=10_000_000_000
            r.start_episode(TASK,start_mono_ns=base);self.fill(r,base)
            result=r.stop_data(base+1_000_000_000,'operator_hold')
            saved=publish_labeled(result,True)
            with h5py.File(saved['path']) as f:
                self.assertLessEqual(max(f['t_mono_ns'][:]),base+1_000_000_000)
                self.assertEqual(f.attrs['duration_s'],1.)
                self.assertEqual(int(f['success'][()]),1)
            r.close()

    def test_aborted_missing_source_and_duplicate_publish_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.recorder(tmp);base=10_000_000_000
            r.start_episode(TASK,start_mono_ns=base);self.fill(r,base)
            result=r.stop_data(base+2_000_000_000,'feedback_fault',aborted=True)
            with self.assertRaises(ValueError):publish_labeled(result,True)
            r.close()

    def test_unknown_source_is_not_silently_recorded_as_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.recorder(tmp);base=10_000_000_000
            r.start_episode(TASK,start_mono_ns=base)
            with self.assertRaises(ValueError):
                r._commit(dict(action={},t_mono_ns=base),{},base)
            r.stop_data(base,'invalid_source',aborted=True);r.close()

    def test_label_publish_never_overwrites_an_existing_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.recorder(tmp);base=10_000_000_000
            r.start_episode(TASK,start_mono_ns=base);self.fill(r,base)
            result=r.stop_data(base+2_000_000_000,'time_limit')
            final=Path(result['path']).with_suffix('.h5');final.write_bytes(b'prior episode')
            with self.assertRaises(FileExistsError):publish_labeled(result,True)
            self.assertEqual(final.read_bytes(),b'prior episode')
            self.assertTrue(Path(result['path']).exists());r.close()

    def test_async_stop_label_and_second_episode_use_same_spawn_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.recorder(tmp,RecapAsyncRecorder)
            try:
                for success in (True,False):
                    base=time.monotonic_ns();r.start_episode(TASK);self.fill(r,base)
                    r.stop_data(base+2_000_000_000,'operator_hold')
                    deadline=time.monotonic()+15
                    while not (r.last_result and r.last_result.get('pending_label')):
                        r._poll()
                        if r.error:raise RuntimeError(r.error)
                        if time.monotonic()>deadline:raise RuntimeError('Writer seal timeout')
                        time.sleep(.01)
                    self.assertFalse(r.recording);r.label(success)
                    while not r.last_result.get('success'):
                        r._poll()
                        if r.error:raise RuntimeError(r.error)
                        if time.monotonic()>deadline:raise RuntimeError('Writer label timeout')
                        time.sleep(.01)
                    with h5py.File(r.last_result['path']) as f:self.assertEqual(int(f['success'][()]),int(success))
            finally:r.close()
            self.assertFalse(r._process.is_alive())

    def test_quality_rejection_keeps_tmp_and_same_writer_saves_next_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.recorder(tmp,RecapAsyncRecorder);pid=r._process.pid
            def wait_for(predicate):
                deadline=time.monotonic()+10
                while True:
                    r._poll()
                    if r.error:raise RuntimeError(r.error)
                    if predicate():return
                    if time.monotonic()>deadline:raise RuntimeError('Writer result timeout')
                    time.sleep(.01)
            try:
                base=time.monotonic_ns();r.start_episode(TASK)
                for i in range(100):
                    data=sample(i,base);data['action']['source']=0
                    if i>=50:data['frames']['base']['t_image_mono_ns']-=100_000_000
                    r.add(**data)
                r.stop_data(base+2_000_000_000,'time_limit')
                wait_for(lambda:r.last_result and r.last_result.get('pending_label'))
                self.assertFalse(r.last_result['quality']['complete'])
                self.assertIn('non_increasing_frame_time',r.last_result['quality']['reasons'])
                original=Path(r.last_result['path']);before=original.read_bytes()
                r.label(False);wait_for(lambda:r.last_result.get('skipped'))
                self.assertEqual(original.read_bytes(),before)
                self.assertFalse(original.with_suffix('.h5').exists())
                self.assertTrue(r._process.is_alive());self.assertEqual(r._process.pid,pid)
                base=time.monotonic_ns();self.assertEqual(r.start_episode(TASK),1);self.fill(r,base)
                r.stop_data(base+2_000_000_000,'operator_hold')
                wait_for(lambda:r.last_result and r.last_result.get('pending_label'))
                r.label(True);wait_for(lambda:r.last_result.get('success'))
                self.assertEqual(Path(r.last_result['path']).name,'ep_0001.h5')
                with h5py.File(r.last_result['path']) as f:self.assertEqual(f['success'][()],1)
                self.assertEqual(r._process.pid,pid)
            finally:r.close()

    def test_skip_unlabelled_capture_preserves_tmp_and_releases_writer_slot(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.recorder(tmp,RecapAsyncRecorder)
            try:
                base=time.monotonic_ns();r.start_episode(TASK);self.fill(r,base)
                r.stop_data(base+2_000_000_000,'operator_hold')
                r.skip_episode('publication timeout')
                deadline=time.monotonic()+10
                while not (r.last_result and r.last_result.get('skipped')):
                    r._poll()
                    if r.error:raise RuntimeError(r.error)
                    if time.monotonic()>deadline:raise RuntimeError('Skip acknowledgement timeout')
                    time.sleep(.01)
                self.assertTrue(Path(r.last_result['path']).is_file())
                self.assertEqual(r.start_episode(TASK),1)
            finally:r.close()


class WorkflowTests(unittest.TestCase):
    def test_camera_admission_failure_then_recovery_uses_real_request_ack_and_writer(self):
        self._real_backend_workflow(admission_failure_first=True)
    def test_quality_rejection_continues_next_round_with_real_backend_and_writer(self):
        self._real_backend_workflow(bad_first=True)

    def test_real_backend_ack_save_label_and_next_round_without_hardware(self):
        self._real_backend_workflow()

    def test_pico_early_end_saves_both_labels_and_proceeds_to_next_round(self):
        self._real_backend_workflow(early_pico=True)

    def _real_backend_workflow(self,early_pico=False,bad_first=False,admission_failure_first=False):
        import threading
        from queue import Empty
        from robot_inference.controller import atomic_json
        from robot_inference.supervisor import Backend
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'var').mkdir();commands=root/'commands';commands.mkdir()
            c=ControllerTests().controller()
            if early_pico:ControllerTests.attach_pico(c)
            c._policy_control_path=commands;c._policy_session_id='offline-ack-test'
            c._policy_seen_control=None;c._rec_task_text=TASK
            first_admission=[None]
            def recording_ready():
                request=c._record_admission['id']
                if first_admission[0] is None:first_admission[0]=request
                return not admission_failure_first or request!=first_admission[0]
            c._recording_ready=recording_ready
            c.recorder=RecapAsyncRecorder(tmp,disk_reserve_bytes=0,simulated=False,camera_expected=True,
                camera_trigger='wrist',camera_info=[dict(serial='base',fps=30),dict(serial='wrist',fps=30)])
            writer_pid=c.recorder._process.pid
            c._task_start_ns=None;c._task_requested_ns=None
            c.policy_session.phase='held'
            stop=threading.Event();errors=[];homes=[]
            def worker():
                active_file=None;i=0;base=0;next_sample=0
                try:
                    while not stop.is_set():
                        c._read_policy_command()
                        if c.policy_session.phase=='observing':c.policy_session.phase='running'
                        if early_pico:
                            c.xr_client.x=bool(c._task_start_ns is not None and c._task_end_ns is None
                                and time.monotonic_ns()-c._task_start_ns>=120_000_000)
                            c._poll_pico_input()
                            while True:
                                try:command=c._policy_commands.get_nowait()
                                except Empty:break
                                c._handle_policy_command(command)
                        c._task_tick();c._apply_record_buttons()
                        while True:
                            try:request=c._motion_requests.get_nowait()
                            except Empty:break
                            if request=='home':c._home_phase='complete';homes.append(True)
                        r=c.recorder
                        if r.recording:
                            if r.current_path!=active_file:
                                active_file=r.current_path;base=time.monotonic_ns();i=0;next_sample=base
                            if time.monotonic_ns()>=next_sample:
                                data=sample(i,base);data['action']['source']=0
                                if bad_first and Path(r.current_path).name=='ep_0000.tmp' and i>=5:
                                    data['frames']['base']['t_image_mono_ns']-=100_000_000
                                r.add(**data)
                                i+=1;next_sample=base+i*20_000_000
                        elapsed=0 if c._task_start_ns is None else ((c._task_end_ns or time.monotonic_ns())-c._task_start_ns)/1e9
                        atomic_json(root/'var/robot_status.json',dict(pid=os.getpid(),running=True,
                            updated_mono_ns=time.monotonic_ns(),session_id=c._policy_session_id,
                            control_path=str(commands),last_command_id=c._policy_seen_control,
                            phase=c.policy_session.phase,frozen=c.policy_session.phase=='held',stationary=True,
                            control_health='',recording=r.recording,recording_error=r.error,
                            recording_request_id=getattr(c,'_record_admission',{}).get('id'),
                            recording_request_error=getattr(c,'_record_admission',{}).get('error'),
                            recording_current_path=r.current_path,recording_last_result=r.last_result,
                            task=dict(id=c._task_id,elapsed_s=elapsed,ended=c._task_end_ns is not None,reason=c._task_reason),
                            home=dict(phase=c._home_phase)))
                        stop.wait(.005)
                except BaseException as error:errors.append(error)
            # Exercise the real file protocol and Backend.command/wait; only
            # timeouts are shortened so the old missing-ack bug fails promptly.
            class ShortBackend(Backend):
                def wait(self,predicate,timeout=30.):return super().wait(predicate,min(timeout,2.))
            thread=threading.Thread(target=worker);thread.start()
            backend=ShortBackend(root,types.SimpleNamespace(pid=os.getpid(),poll=lambda:None),root/'controller.log')
            try:
                backend.wait(lambda s:bool(s),timeout=2)
                with patch('robot_inference.recap_controller.ADMISSION_WAIT_NS',100_000_000):
                    TaskRunner(backend,FakeConsole([True,False]),count=2,seconds=60 if early_pico else .25,record=True,
                        output=root/'tasks.json',model='rtc',method='trained',recap=True).run()
                tasks=json.loads((root/'tasks.json').read_text())['tasks']
                self.assertEqual([t['status'] for t in tasks],['complete','complete'])
                self.assertEqual(len(homes),2)
                self.assertEqual(c.recorder._process.pid,writer_pid)
                if early_pico:
                    self.assertEqual([t['end_reason'] for t in tasks],['pico_x','pico_x'])
                    self.assertTrue(all(0 < t['elapsed_s'] < 1 for t in tasks))
                for index,(task,label) in enumerate(zip(tasks,(1,0))):
                    if admission_failure_first and index==0:
                        self.assertEqual(task['recording_status'],'skipped')
                        self.assertIn('Cameras are not ready',task['recording_error'])
                        self.assertNotIn('episode_tmp',task)
                        self.assertIsNone(c.recorder.error)
                        continue
                    if bad_first and index==0:
                        self.assertEqual(task['recording_status'],'skipped')
                        self.assertIn('Capture quality failed',task['recording_error'])
                        self.assertTrue(Path(task['episode_tmp']).is_file())
                        self.assertFalse(Path(task['episode_tmp']).with_suffix('.h5').exists())
                        continue
                    with h5py.File(task['episode_file']) as f:self.assertEqual(int(f['success'][()]),label)
                self.assertFalse(errors,errors)
            finally:
                stop.set();thread.join(5);c.recorder.close()

    def test_seal_precedes_label_and_home_and_both_outcomes_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            class Backend(FakeBackend):
                def seal(self,path):self.calls.append('seal')
                def save(self,path,task_success=None):
                    self.calls.append('label_'+str(task_success));return super().save(path)
            b=Backend(tmp)
            class Console(FakeConsole):
                def label(self):
                    self.assert_sealed=b.calls[-1]=='seal'
                    if not self.assert_sealed:raise AssertionError('Data still open at label time')
                    return super().label()
            TaskRunner(b,Console([True,False]),count=2,seconds=2,record=True,
                       output=Path(tmp)/'tasks.json',model='rtc',method='trained',recap=True).run()
            self.assertEqual(b.calls.count('seal'),2)
            self.assertIn('label_True',b.calls);self.assertIn('label_False',b.calls)


if __name__=='__main__':
    result=unittest.main(verbosity=2,exit=False).result
    from robot_inference.preflight import implementation_fingerprint
    (ROOT/'var/recap_unit_validation.json').write_text(json.dumps(dict(passed=result.wasSuccessful(),
        tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),hardware_accessed=False,
        implementation_fingerprint=implementation_fingerprint(ROOT)),indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
