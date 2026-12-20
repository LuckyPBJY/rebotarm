#!/usr/bin/env python3
"""Disk-full fault injection across console, telemetry, recording and unload."""
from pathlib import Path
import sys,errno,io,tempfile,threading,time,unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.diagnostic_io import (ResilientTextStream,safe_print,protect_standard_streams,
    diagnostic_io_status,WriterDiskReserve,require_recording_capacity)
from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC


def no_space(*args,**kwargs):raise OSError(errno.ENOSPC,'simulated full diagnostic filesystem')


class Tests(unittest.TestCase):
    def test_console_write_and_flush_failure_are_memory_diagnostics(self):
        before=diagnostic_io_status()['failure_count'];stream=ResilientTextStream(NS(write=no_space,flush=no_space))
        self.assertEqual(stream.write('message'),7);stream.flush()
        self.assertEqual(diagnostic_io_status()['failure_count'],before+2)

    def test_console_success_and_standard_print_semantics_are_preserved(self):
        raw=io.StringIO();stream=ResilientTextStream(raw)
        with patch.object(sys,'stdout',stream):print('a','b',sep=':',end='!',flush=True)
        self.assertEqual(raw.getvalue(),'a:b!')

    def test_real_stream_protection_is_idempotent_and_catches_inherited_prints(self):
        broken=NS(write=no_space,flush=no_space)
        with patch.object(sys,'stdout',broken),patch.object(sys,'stderr',broken):
            protect_standard_streams();first=sys.stdout;protect_standard_streams()
            self.assertIs(first,sys.stdout);print('inherited diagnostic',flush=True)
        self.assertIsNotNone(sys.stdout)

    def test_safe_print_does_not_hide_programming_errors(self):
        with patch('builtins.print',side_effect=TypeError('invalid formatting')):
            with self.assertRaises(TypeError):safe_print('x')

    def test_disk_full_in_control_and_console_still_reaches_motor_close(self):
        calls=[];h=NS(robot=NS(close=lambda:calls.append('motor_close')),_started=True,_q_meas=None,
            _finish_recording_resources=lambda:calls.append('resources'),_control_tick=lambda _:no_space())
        h._shutdown_robot=lambda:HC._shutdown_robot(h)
        with patch('builtins.print',side_effect=no_space),patch('rebot_b601_teleop.hardware_controller.time.sleep'):
            HC._control_thread(h,threading.Event())
        self.assertEqual(calls,['motor_close','resources']);self.assertFalse(h._started)

    def test_failed_capture_boundary_and_console_cannot_skip_unload(self):
        calls=[];h=NS(robot=NS(close=lambda:calls.append('motor_close')),_started=True,_q_meas=None,
            recorder=NS(seal_submission=no_space),_finish_recording_resources=lambda:calls.append('resources'))
        with patch('builtins.print',side_effect=no_space),patch('rebot_b601_teleop.hardware_controller.time.sleep'):
            HC._shutdown_robot(h)
        self.assertEqual(calls,['motor_close','resources'])

    def test_bus_close_failure_remains_an_error_and_does_not_claim_unloaded(self):
        calls=[]
        def bus_failure():raise RuntimeError('actual motor transport failed')
        h=NS(robot=NS(close=bus_failure),_started=True,_q_meas=None,_finish_recording_resources=lambda:calls.append('resources'))
        with patch('builtins.print',side_effect=no_space),patch('rebot_b601_teleop.hardware_controller.time.sleep'):
            with self.assertRaisesRegex(RuntimeError,'actual motor transport failed'):HC._shutdown_robot(h)
        self.assertTrue(h._started);self.assertEqual(calls,['resources'])

    def test_interface_disables_and_disconnects_when_all_console_output_fails(self):
        from rebot_b601_teleop.interface import RebotB601DMInterface as Interface
        calls=[];h=object.__new__(Interface);h._connected=True;h._enabled=True
        h._arm=NS(disable_all=lambda:calls.append('disable_all'),disconnect=lambda:calls.append('disconnect'))
        with patch('builtins.print',side_effect=no_space):h.close()
        self.assertEqual(calls,['disable_all','disconnect']);self.assertFalse(h._connected);self.assertFalse(h._enabled)

    def test_telemetry_write_failure_latches_file_error_and_does_not_reopen(self):
        h=NS(_tele_fh=NS(write=no_space,close=no_space),_tele_n=5,telemetry_path='failed.csv')
        with patch('builtins.print',side_effect=no_space):self.assertFalse(HC._write_telemetry_row(h,[1.,2.]))
        self.assertEqual(h._tele_n,5);self.assertIsNone(h._tele_fh);self.assertIn('simulated full',h._tele_io_error)
        with patch('builtins.open',side_effect=AssertionError('must not reopen')):HC._telemetry_open(h)

    def test_successful_telemetry_payload_keeps_original_format(self):
        raw=io.StringIO();h=NS(_tele_fh=raw,_tele_n=0)
        self.assertTrue(HC._write_telemetry_row(h,[1.,'9007199254740993',.125]))
        self.assertEqual(raw.getvalue(),'1,9007199254740993,0.125\n');self.assertEqual(h._tele_n,1)

    def test_recording_capacity_failure_precedes_camera_and_motor_enable(self):
        h=NS(enable_record=True,record_dir='unused')
        with patch('rebot_b601_teleop.diagnostic_io.recording_disk_free',return_value=1024):
            with self.assertRaises(OSError):HC._run_hardware_session(h)

    def test_preflight_probes_existing_parent_without_creating_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            child=Path(tmp)/'new'/'recordings'
            with patch('rebot_b601_teleop.diagnostic_io.shutil.disk_usage',return_value=NS(free=3*1024**3)) as probe:
                self.assertEqual(require_recording_capacity(child),3*1024**3)
            probe.assert_called_once_with(Path(tmp));self.assertFalse(child.exists())

    def test_writer_reserve_accounts_for_pending_payload_and_time_interval(self):
        clock=NS(now=0.);probes=[];free=iter([1000,100])
        guard=WriterDiskReserve('unused',512,1.,probe=lambda _:probes.append(1) or next(free),clock=lambda:clock.now)
        guard.check(64);clock.now=.5;guard.check(64);self.assertEqual(len(probes),1)
        clock.now=1.1
        with self.assertRaises(OSError):guard.check(64)
        self.assertEqual(len(probes),2)
        guard=WriterDiskReserve('unused',150,1.,probe=lambda _:200)
        with self.assertRaises(OSError):guard.check(51,force=True)

    def test_writer_low_space_failure_does_not_publish_h5_or_raise_into_control(self):
        from rebot_b601_teleop.async_recorder import AsyncEpisodeRecorder
        with tempfile.TemporaryDirectory() as tmp:
            r=AsyncEpisodeRecorder(tmp,simulated=True,camera_expected=False,disk_reserve_bytes=2**60)
            try:
                r.start_episode('offline capacity fault');deadline=time.monotonic()+10
                with patch('builtins.print',side_effect=no_space):
                    while time.monotonic()<deadline and not r.error:
                        _=r.recording;time.sleep(.01)
                self.assertIsNotNone(r.error);self.assertIn('disk reserve',r.error);self.assertFalse(r.recording)
            finally:r.close()
            self.assertEqual(list(r.out_dir.glob('*.h5')),[])


if __name__=='__main__':unittest.main(verbosity=2)
