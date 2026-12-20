#!/usr/bin/env python3
"""Fake-files/process tests; never opens buses or sends real owner commands."""
from contextlib import contextmanager
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'tools'))
import switch_prepared_probe_owner as switch


@contextmanager
def rig(*,slow_connect=False,dead_connect=False,old_release_exits_with_cached_timestamp=False,untimed_initial_status=False,timing_stop_on_enable=False,release_fails=False):
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory);old=root/'old';new=root/'new';old.mkdir();new.mkdir()
        clock=[10_000_000_000];actions=[];pending=[None];dead=[False];timing_pending=[False]
        def status(folder,phase,**extra):
            value=dict(phase=phase,pid=1 if folder==old else 2,host_mono_ns=clock[0],**extra)
            (folder/'status.json').write_text(json.dumps(value))
        status(old,'fault_hold',motors_enabled=True,released=False,observation_current=True,gravity_ready=True,
            q_deg=np.degrees([.1,-1.3,-1.2,.1,.1,.1,-1.73]).tolist())
        status(new,'prewarmed_waiting_connect',bus_open=False,controls_motors=False,geometry_ready=True)
        (new/'manifest.json').write_text(json.dumps({'source_sha256':{}}))
        original=switch.atomic
        def write(path,value):
            original(path,value)
            if path.name!='control.json':return
            action=value['action'];actions.append(action)
            if action=='RELEASE':
                if release_fails:
                    status(old,'release_failed',released=False,motors_enabled=None,release_failed=True,release_error='Broken pipe')
                else:status(old,'released',released=True,motors_enabled=False)
                if old_release_exits_with_cached_timestamp:clock[0]+=1_000_000_000
            elif action=='CONNECT':
                assert json.loads((old/'status.json').read_text())['released']
                if dead_connect:dead[0]=True
                elif slow_connect:pending[0]=clock[0]
                elif untimed_initial_status:
                    (new/'status.json').write_text(json.dumps({'pid':2,'phase':'awaiting_enable','motors_enabled':False}))
                    pending[0]=clock[0]
                else:status(new,'awaiting_enable',motors_enabled=False)
            elif action=='ENABLE':
                if timing_stop_on_enable:
                    status(new,'fault_hold',motors_enabled=True,gravity_ready=True,observation_current=False,
                        timing_only_feedback_stops=1,fatal_recovery_reasons=[]);timing_pending[0]=True
                else:status(new,'awaiting_start',motors_enabled=True,gravity_ready=True)
            else:raise AssertionError('No motion or unexpected command allowed')
        def sleep(seconds):
            clock[0]+=int(seconds*1e9)
            if timing_pending[0]:
                status(new,'fault_hold',motors_enabled=True,gravity_ready=True,observation_current=True,
                    timing_only_feedback_stops=1,fatal_recovery_reasons=[]);timing_pending[0]=False
            if pending[0] is not None and clock[0]-pending[0]>=800_000_000:
                status(new,'awaiting_enable',motors_enabled=False);pending[0]=None
        live=dict(pid=1,output=str(old));prepared=dict(pid=2,output=str(new))
        with patch.object(switch,'atomic',side_effect=write):
            yield live,prepared,dict(clock_ns=lambda:clock[0],sleep=sleep,
                process_alive=lambda pid:not(pid==2 and dead[0]) and not(
                    old_release_exits_with_cached_timestamp and pid==1 and 'RELEASE' in actions),notify=lambda *_:None),actions,clock


class Tests(unittest.TestCase):
    def test_disable_failure_is_reported_immediately_without_connect_or_enable(self):
        with rig(release_fails=True) as (live,prepared,kw,actions,clock):
            start=clock[0]
            with self.assertRaisesRegex(switch.TransitionError,'motor state is unknown'):
                switch.transition(live,prepared,operator_support_confirmed=True,**kw)
            self.assertEqual(actions,['RELEASE']);self.assertEqual(clock[0],start)

    def test_support_confirmation_is_required_before_any_command(self):
        with rig() as (live,prepared,kw,actions,clock):
            with self.assertRaises(switch.TransitionError):switch.transition(live,prepared,**kw)
            self.assertEqual(actions,[])

    def test_supported_transition_never_starts_motion(self):
        with rig() as (live,prepared,kw,actions,clock):
            result=switch.transition(live,prepared,operator_support_confirmed=True,**kw)
            self.assertEqual(actions,['RELEASE','CONNECT','ENABLE'])
            self.assertTrue(result['complete']);self.assertFalse(result['motion_started'])

    def test_stale_preflight_never_releases_old_owner(self):
        with rig() as (live,prepared,kw,actions,clock):
            clock[0]+=1_000_000_000
            with self.assertRaises(switch.TransitionError):switch.transition(live,prepared,operator_support_confirmed=True,**kw)
            self.assertEqual(actions,[])

    def test_source_change_never_releases_old_owner(self):
        with rig() as (live,prepared,kw,actions,clock):
            (Path(prepared['output'])/'manifest.json').write_text(json.dumps({'source_sha256':{'rebot_b601_teleop/joint_probe_owner.py':'bad'}}))
            with self.assertRaises(switch.TransitionError):switch.transition(live,prepared,operator_support_confirmed=True,**kw)
            self.assertEqual(actions,[])

    def test_temporarily_stale_connect_status_waits_for_same_process(self):
        with rig(slow_connect=True) as (live,prepared,kw,actions,clock):
            result=switch.transition(live,prepared,operator_support_confirmed=True,**kw)
            self.assertTrue(result['complete']);self.assertEqual(actions,['RELEASE','CONNECT','ENABLE'])

    def test_terminal_new_process_does_not_trigger_retry_or_enable(self):
        with rig(dead_connect=True) as (live,prepared,kw,actions,clock):
            with self.assertRaises(switch.TransitionError):switch.transition(live,prepared,operator_support_confirmed=True,**kw)
            self.assertEqual(actions,['RELEASE','CONNECT'])
            result=json.loads((Path(prepared['output'])/'switch_journal.json').read_text())
            self.assertFalse(result['complete']);self.assertIn('Owner exited',result['error'])

    def test_verified_terminal_release_remains_authoritative_after_process_exit(self):
        with rig(old_release_exits_with_cached_timestamp=True) as (live,prepared,kw,actions,clock):
            result=switch.transition(live,prepared,operator_support_confirmed=True,**kw)
            self.assertTrue(result['complete']);self.assertEqual(actions,['RELEASE','CONNECT','ENABLE'])

    def test_initial_identity_snapshot_without_control_timestamp_is_not_a_terminal_error(self):
        with rig(untimed_initial_status=True) as (live,prepared,kw,actions,clock):
            result=switch.transition(live,prepared,operator_support_confirmed=True,**kw)
            self.assertTrue(result['complete']);self.assertEqual(actions,['RELEASE','CONNECT','ENABLE'])

    def test_recovered_timing_hold_can_finish_supported_enable_without_starting_motion(self):
        with rig(timing_stop_on_enable=True) as (live,prepared,kw,actions,clock):
            result=switch.transition(live,prepared,operator_support_confirmed=True,**kw)
            self.assertTrue(result['complete']);self.assertFalse(result['motion_started'])
            self.assertEqual(actions,['RELEASE','CONNECT','ENABLE'])


if __name__=='__main__':unittest.main(verbosity=2)
