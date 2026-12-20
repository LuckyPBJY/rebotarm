"""Actual inference SDK ABI against PTYs only; never opens the robot serial port."""
import contextlib
import ctypes as ct
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import select
import tempfile
import time
import tty
from types import SimpleNamespace
import unittest

import test_robot_inference as setup
from robot_inference.native_sdk import selected_sdk, inference_baseline, SDK_SHA256
from robot_inference.feedback_runtime import InferenceFeedbackReader
from robot_inference.feedback_timing import protect_feedback_call
from rebot_b601_teleop.feedback_acquisition import NativeFeedbackReader


def emulator(master, slave, stop, output, omitted):
    os.close(slave)
    buf=bytearray();queries=0;unexpected=[]
    try:
        while not stop.is_set():
            if not select.select([master],[],[],.02)[0]:continue
            try:data=os.read(master,4096)
            except OSError:break
            if not data:break
            buf.extend(data)
            while len(buf)>=30:
                packet=bytes(buf[:30]);del buf[:30]
                if packet[:4]!=b'\x55\xaa\x1e\x03':
                    unexpected.append('invalid TX envelope');continue
                ident=int.from_bytes(packet[13:17],'little');command=packet[21:29]
                axis=int.from_bytes(command[:2],'little')
                if ident!=0x7ff or command[2:]!=b'\xcc\x00\x00\x00\x00\x00' or not 1<=axis<=7:
                    unexpected.append(packet.hex());continue
                queries+=1
                if axis==omitted.value:continue
                payload=bytes([axis,0x80,0,0x80,8,0,30,31])
                os.write(master,b'\xaa\x11\x08'+(0x10+axis).to_bytes(4,'little')+payload+b'\x55')
    finally:
        output.send(dict(queries=queries,unexpected=unexpected));output.close();os.close(master)


@contextlib.contextmanager
def native_fixture(omitted=None):
    master,slave=os.openpty();tty.setraw(slave)
    path=os.ttyname(slave)
    assert path.startswith('/dev/pts/') and os.path.realpath(path)==path
    ctx=mp.get_context('fork');stop=ctx.Event();incoming,outgoing=ctx.Pipe(False)
    omitted_axis=ctx.Value('i',omitted or 0)
    child=ctx.Process(target=emulator,args=(master,slave,stop,outgoing,omitted_axis))
    child.start();outgoing.close();os.close(master)
    lib=ct.CDLL(selected_sdk(setup.ROOT)['path'])
    lib.motor_controller_new_dm_serial.argtypes=[ct.c_char_p,ct.c_uint32]
    lib.motor_controller_new_dm_serial.restype=ct.c_void_p
    lib.motor_controller_add_damiao_motor.argtypes=[ct.c_void_p,ct.c_uint16,ct.c_uint16,ct.c_char_p]
    lib.motor_controller_add_damiao_motor.restype=ct.c_void_p
    lib.motor_controller_close_bus.argtypes=[ct.c_void_p]
    lib.motor_controller_close_bus.restype=ct.c_int32
    lib.motor_handle_free.argtypes=[ct.c_void_p]
    lib.motor_controller_free.argtypes=[ct.c_void_p]
    controller=None;motors=[];result={'omit_axis':lambda value:setattr(omitted_axis,'value',value)}
    try:
        controller=lib.motor_controller_new_dm_serial(path.encode(),921600)
        assert controller,'Virtual serial creation failed'
        for axis in range(1,8):
            ptr=lib.motor_controller_add_damiao_motor(controller,axis,0x10+axis,b'4310')
            assert ptr;motors.append(ptr)
        reader=NativeFeedbackReader(timeout_s=.008,total_timeout_s=.012,maximum_skew_s=.004,
                                   expected_library_hash=SDK_SHA256,_lib=lib)
        protect_feedback_call(reader)
        yield InferenceFeedbackReader(reader),SimpleNamespace(_require_open=lambda:controller),result
    finally:
        if controller:lib.motor_controller_close_bus(controller)
        for ptr in motors:lib.motor_handle_free(ptr)
        if controller:lib.motor_controller_free(controller)
        stop.set();child.join(3)
        if child.is_alive():child.terminate();child.join();raise AssertionError('PTY emulator failed to exit')
        if incoming.poll(1):result.update(incoming.recv())
        incoming.close();os.close(slave)
        assert child.exitcode==0
        assert not result.get('unexpected'),result


class SelectionTests(unittest.TestCase):
    def test_selected_binary_and_parent_parameters_are_isolated(self):
        baseline=setup.BASELINE;old=json.dumps(baseline,sort_keys=True)
        selected=inference_baseline(baseline,setup.ROOT)
        self.assertEqual(json.dumps(baseline,sort_keys=True),old)
        self.assertNotEqual(selected['sdk_library'],baseline['sdk_library'])
        args=selected['entry_args'].copy();args[args.index('--feedback-sdk-hash')+1]=baseline['entry_args'][baseline['entry_args'].index('--feedback-sdk-hash')+1]
        self.assertEqual(args,baseline['entry_args'])
        self.assertEqual(hashlib.sha256(Path(selected['sdk_library']).read_bytes()).hexdigest(),SDK_SHA256)

    def test_tampered_or_missing_sdk_never_falls_back(self):
        from robot_inference.native_sdk import DIRECTORY
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):selected_sdk(tmp)
            d=Path(tmp)/DIRECTORY;d.mkdir(parents=True)
            (d/'manifest.json').write_text((setup.ROOT/DIRECTORY/'manifest.json').read_text())
            (d/'libmotor_abi.so').write_bytes(b'wrong')
            with self.assertRaises(ValueError):selected_sdk(tmp)

    def test_unexpected_parent_hash_is_rejected(self):
        import copy
        baseline=copy.deepcopy(setup.BASELINE)
        baseline['entry_args'][baseline['entry_args'].index('--feedback-sdk-hash')+1]='wrong'
        with self.assertRaises(ValueError):inference_baseline(baseline,setup.ROOT)

    def test_mit_preparation_refuses_the_wrong_sdk_before_opening(self):
        from unittest.mock import patch
        from robot_inference.startup import prepare_mit
        with patch.dict(os.environ,{'MOTORBRIDGE_LIB':setup.BASELINE['sdk_library']}):
            with self.assertRaisesRegex(RuntimeError,'verified inference SDK'):prepare_mit()


class ActualABITests(unittest.TestCase):
    def test_seven_axis_fresh_feedback_and_readonly_states(self):
        with native_fixture() as (reader,controller,result):
            frames=[]
            for _ in range(30):
                frame=reader.read(controller,list(range(1,8)))
                self.assertTrue(frame.complete,frame.issues)
                self.assertTrue(frame.valid.all() and frame.fresh.all())
                self.assertFalse(frame.position.flags.writeable)
                if frames:self.assertTrue((frame.sequence>frames[-1].sequence).all())
                frames.append(frame);time.sleep(.02)
        self.assertGreaterEqual(result['queries'],210)

    def test_real_native_missing_gripper_still_rejects_under_original_limits(self):
        with native_fixture(omitted=7) as (reader,controller,result):
            frame=reader.read(controller,list(range(1,8)))
            self.assertFalse(frame.complete);self.assertFalse(frame.fresh[6])
            self.assertIn('not_all_axes_fresh',frame.issues)
            self.assertEqual((reader.timeout_us,reader.total_timeout_us,reader.skew_us),(8000,12000,4000))

    def test_old_cached_gripper_cannot_substitute_for_missing_new_response(self):
        with native_fixture() as (reader,controller,result):
            good=reader.read(controller,list(range(1,8)))
            self.assertTrue(good.complete,good.issues)
            result['omit_axis'](7)
            missing=reader.read(controller,list(range(1,8)))
            self.assertTrue(missing.valid.all())
            self.assertFalse(missing.complete);self.assertFalse(missing.fresh[6])
            self.assertEqual(missing.sequence[6],good.sequence[6])


if __name__=='__main__':
    result=unittest.main(verbosity=2,exit=False).result
    from robot_inference.preflight import implementation_fingerprint
    report=dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),
        errors=len(result.errors),library_sha256=SDK_SHA256,
        implementation_fingerprint=implementation_fingerprint(setup.ROOT),hardware_accessed=False,
        native_library_tested=True,virtual_serial_only=True,missing_response_rejected=True)
    (setup.ROOT/'var/native_sdk_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
