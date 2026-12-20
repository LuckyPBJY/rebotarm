#!/usr/bin/env python3
"""Offline lifecycle ownership checks; fake motors, cameras, XR and threads."""
import sys,threading,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.hardware_lifecycle import run_owned_workers,close_xr_after_workers
from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC


class Tests(unittest.TestCase):
    def test_capture_boundary_is_sealed_before_unload_without_disk_wait(self):
        calls=[]
        h=NS(recorder=NS(seal_submission=lambda stamp:calls.append(('seal',stamp))),
            robot=NS(hold=lambda q:None,close=lambda:calls.append(('motor_close',))),_started=True,
            _q_meas=np.zeros(6),_finish_recording_resources=lambda:calls.append(('disk_flush',)))
        with patch('rebot_b601_teleop.hardware_controller.time.sleep'),patch('rebot_b601_teleop.hardware_controller.time.monotonic_ns',return_value=123):HC._shutdown_robot(h)
        self.assertEqual(calls,[('seal',123),('motor_close',),('disk_flush',)])

    def test_motor_close_precedes_writer_and_camera_wait(self):
        calls=[]
        h=NS(robot=NS(hold=lambda q:calls.append('hold'),close=lambda:calls.append('motor_close')),
            _started=True,_q_meas=np.zeros(6),_finish_recording_resources=lambda:calls.append('recording_resources'))
        with patch('rebot_b601_teleop.hardware_controller.time.sleep'):HC._shutdown_robot(h)
        self.assertEqual(calls[-2:],['motor_close','recording_resources']);self.assertFalse(h._started)

    def test_hold_error_still_unloads_and_releases_other_resources(self):
        calls=[]
        def bad_hold(q):raise OSError('bus read failure')
        h=NS(robot=NS(hold=bad_hold,close=lambda:calls.append('motor_close')),
            _started=True,_q_meas=np.zeros(6),_finish_recording_resources=lambda:calls.append('resources'))
        HC._shutdown_robot(h);self.assertEqual(calls,['motor_close','resources'])

    def test_disconnect_failure_does_not_claim_disabled_and_still_releases_recording(self):
        calls=[]
        def bad_close():raise OSError('disconnect failed')
        h=NS(robot=NS(hold=lambda q:None,close=bad_close),_started=True,_q_meas=np.zeros(6),
            _finish_recording_resources=lambda:calls.append('resources'))
        with patch('rebot_b601_teleop.hardware_controller.time.sleep'):
            with self.assertRaises(OSError):HC._shutdown_robot(h)
        self.assertTrue(h._started);self.assertEqual(calls,['resources'])

    def test_sdk_close_waits_for_worker_completion_and_is_idempotent(self):
        calls=[];event=threading.Event()
        worker=threading.Thread(target=lambda:event.wait(2.));worker.start()
        h=NS(xr_client=NS(close=lambda:calls.append('xr_close')),_owned_worker_threads=[worker])
        with self.assertRaisesRegex(RuntimeError,'while workers'):close_xr_after_workers(h)
        self.assertFalse(calls);event.set();worker.join()
        close_xr_after_workers(h);close_xr_after_workers(h);self.assertEqual(calls,['xr_close'])

    def test_process_camera_has_one_shutdown_owner_and_sdk_is_closed_last(self):
        calls=[]
        def ik(stop):stop.wait(1.);calls.append('ik_done')
        def control(stop):stop.set();calls.append('control_done')
        h=NS(_ik_thread=ik,_control_thread=control,enable_log_data=False,enable_camera=True,
            camera_interface=object(),camera_mode='process',_camera_thread=lambda stop:calls.append('unexpected_camera'),
            xr_client=NS(close=lambda:calls.append('xr_closed')))
        run_owned_workers(h);close_xr_after_workers(h)
        self.assertNotIn('unexpected_camera',calls);self.assertEqual(calls[-1],'xr_closed')
        self.assertFalse(any(x.is_alive() for x in h._owned_worker_threads))

    def test_stuck_worker_is_reported_and_sdk_remains_owned(self):
        release=threading.Event()
        def ik(stop):release.wait(2.)
        h=NS(_ik_thread=ik,_control_thread=lambda stop:stop.set(),enable_log_data=False,
            enable_camera=False,camera_interface=None,camera_mode='process',xr_client=NS(close=lambda:self.fail('SDK closed too early')))
        try:
            with self.assertRaisesRegex(RuntimeError,'Workers did not stop'):run_owned_workers(h,join_timeout=.01)
            with self.assertRaisesRegex(RuntimeError,'while workers'):close_xr_after_workers(h)
        finally:
            release.set()
            for worker in h._owned_worker_threads:worker.join()


if __name__=='__main__':unittest.main(verbosity=2)
