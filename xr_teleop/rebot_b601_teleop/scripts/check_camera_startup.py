#!/usr/bin/env python3
"""Offline camera lifecycle failure tests; fake SDK, never opens devices."""
import sys,time,unittest,weakref
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.camera_process import CameraProcess,camera_process_main,STATE_RUNNING,STATE_FAILED,STATE_STOPPED
from rebot_b601_teleop.camera_startup import verify_camera_streams
from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
import rebot_b601_teleop.camera as camera_module
from rebot_b601_teleop.recorder import RecordingMixin


class StartupTests(unittest.TestCase):
    def test_startup_backlog_is_separate_from_recording_loss(self):
        cam=CameraProcess('fake',2,2)
        cam._reader=NS(published=lambda:300,consumed=250,lost=71,torn=0)
        cam._latest={'jpeg':b'old'};cam._pending.append(cam._latest)
        cam.prepare_stream()
        self.assertEqual(cam._reader.consumed,300);self.assertEqual(cam._reader.lost,0)
        self.assertEqual(cam.status['startup_ring_overwrites'],71)
        self.assertFalse(cam._pending);self.assertIsNone(cam._latest)

    def test_b_cannot_start_recording_with_stale_camera(self):
        calls=[]
        shim=NS(recorder=NS(recording=False,start_episode=lambda *a,**kw:calls.append('start')),
                _xr_buttons={'B':True},_prev_b_button=False,_prev_rclick=False,_prev_y_button=False,
                _recording_ready=lambda:False)
        RecordingMixin._apply_record_buttons(shim)
        self.assertEqual(calls,[]);self.assertTrue(shim._prev_b_button)

    def test_partial_camera_startup_is_rejected_and_cleaned(self):
        calls=[]
        good=NS(start=lambda:None,stop=lambda:calls.append('stop-first'))
        bad=NS(start=lambda:(_ for _ in ()).throw(RuntimeError('no frames')))
        shim=NS(camera_interface=None,enable_camera=True,camera_mode='process',camera_jpg_quality=85,
                camera_interfaces=[],camera_specs=[{'serial':'a'},{'serial':'b'}])
        with patch('rebot_b601_teleop.hardware_controller.CameraProcess',side_effect=[good,bad]):
            with self.assertRaisesRegex(RuntimeError,'未全部就绪'):HC._initialize_camera(shim)
        self.assertEqual(calls,['stop-first']);self.assertEqual(shim.camera_interfaces,[])
        self.assertIsNone(shim.camera_interface)

    def test_retry_bounded_and_reset_only_after_failure(self):
        cam=CameraProcess('fake',2,2);attempts=[]
        def start_once(**kw):
            attempts.append(kw['reset_device'])
            if len(attempts)<3:raise RuntimeError('no frames')
        with patch.object(cam,'_start_once',side_effect=start_once),patch.object(cam,'_cleanup_failed_start') as cleanup,patch('rebot_b601_teleop.camera_process.time.sleep'):
            cam.start()
        self.assertEqual(attempts,[False,True,True]);self.assertEqual(cleanup.call_count,2)
        self.assertEqual(cam.status['startup_attempts'],3)

    def test_all_failures_are_reported_instead_of_ready(self):
        cam=CameraProcess('fake',2,2)
        with patch.object(cam,'_start_once',side_effect=RuntimeError('failed')) as start,patch.object(cam,'_cleanup_failed_start'),patch('rebot_b601_teleop.camera_process.time.sleep'):
            with self.assertRaisesRegex(RuntimeError,'三次'):cam.start()
        self.assertEqual(start.call_count,3)

    def run_worker(self,fail):
        pipe=NS(count=0,stopped=False,frames=[])
        state=NS(value=0);published=[];ready_states=[]
        class Stop:
            def is_set(self):return not fail and pipe.count>=5
            def wait(self,t):return False
        class Frame:
            def __init__(self,number):self.number=number
            def get_data(self):return np.zeros((2,2,3),np.uint8)
            def get_timestamp(self):return time.time_ns()/1e6
            def get_frame_number(self):return self.number
        class Frames:
            def __init__(self,color):self.color=color
            def get_color_frame(self):return self.color
        def wait_for_frames(**kw):
            pipe.count+=1
            if fail:raise RuntimeError('wait_for_frames cannot be called before start()')
            color=Frame(pipe.count);frames=Frames(color);pipe.frames.extend([weakref.ref(color),weakref.ref(frames)])
            return frames
        pipe.start=lambda cfg:None;pipe.wait_for_frames=wait_for_frames
        def stop_pipeline():
            pipe.stopped=True;pipe.frame_leases_at_stop=sum(ref() is not None for ref in pipe.frames)
        pipe.stop=stop_pipeline
        config=NS(enable_device=lambda s:None,enable_stream=lambda *a:None,
                  resolve=lambda p:NS(get_device=lambda:NS(sensors=[])))
        rs=NS(pipeline=lambda:pipe,config=lambda:config,stream=NS(color=1),format=NS(bgr8=1))
        cv=NS(imencode=lambda *args:(True,np.array([1,2,3],np.uint8)),IMWRITE_JPEG_QUALITY=1)
        writer=NS(set_pid=lambda p:None,publish=lambda **kw:published.append(kw),close=lambda:None)
        with patch.dict(sys.modules,{'pyrealsense2':rs,'cv2':cv}),patch.object(camera_module,'_domain_name',new=lambda frame:'global_time'),patch('rebot_b601_teleop.camera_process._attach',return_value=NS(close=lambda:None)),patch('rebot_b601_teleop.camera_process.RingWriter',return_value=writer):
            code=camera_process_main(shm_name='fake',serial='fake',width=2,height=2,fps=30,jpg_quality=85,
                 ready=NS(set=lambda:ready_states.append((state.value,len(published)))),stop=Stop(),state=state,
                 clock_offset_ns=time.time_ns()-time.monotonic_ns())
        self.assertTrue(pipe.stopped)
        return code,pipe,state,ready_states

    def test_immediate_runtime_error_cannot_spin_forever(self):
        code,pipe,state,ready=self.run_worker(True)
        self.assertEqual(code,1);self.assertEqual(pipe.count,3)
        self.assertEqual(state.value,STATE_FAILED)
        self.assertEqual(ready,[(STATE_FAILED,0)])

    def test_ready_requires_five_real_frames(self):
        code,pipe,state,ready=self.run_worker(False)
        self.assertEqual(code,0);self.assertEqual(ready,[(STATE_RUNNING,5)])
        self.assertEqual(pipe.frame_leases_at_stop,0);self.assertEqual(state.value,STATE_STOPPED)

    def test_stale_camera_fails_group_acceptance(self):
        class Cam:
            serial='fake';status={}
            def tick(self):pass
            def get_compressed_frames(self):return {'fake':{'jpeg':b'j','frame_number':0,'t_image_mono_ns':1}}
        with self.assertRaisesRegex(RuntimeError,'验收失败'):
            verify_camera_streams([Cam()],timeout_s=.03,stable_s=.01)

    def test_fresh_images_alone_cannot_pass_b_start_gate(self):
        from rebot_b601_teleop.camera_pairing import PairingHealth
        now=time.monotonic_ns()
        cams=[NS(serial=s,get_compressed_frames=lambda s=s:{s:dict(jpeg=b'j',t_image_mono_ns=now)})
              for s in ('a','b')]
        shim=NS(enable_camera=True,camera_interfaces=cams,camera_specs=[{'serial':'a'},{'serial':'b'}],
                _camera_pair_health=PairingHealth(['a','b']))
        self.assertFalse(HC._recording_ready(shim))

    def test_camera_failure_never_enables_robot(self):
        calls=[]
        shim=NS(enable_record=False,xr_client=NS(get_pose_by_name=lambda n:np.ones(7)),
                robot=NS(close=lambda:calls.append('close')),
                _initialize_camera=lambda:(_ for _ in ()).throw(RuntimeError('camera failed')),
                _start_hardware=lambda:calls.append('enable'))
        with self.assertRaisesRegex(RuntimeError,'camera failed'):HC.run(shim)
        self.assertEqual(calls,['close'])


if __name__=='__main__':unittest.main(verbosity=2)
