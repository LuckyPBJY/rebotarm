#!/usr/bin/env python3
"""Offline mesh, FK, IK, frame selection and recorder TCP checks. No devices."""
import hashlib
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import numpy as np
import placo
import pinocchio as pin
import h5py
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config
from rebot_b601_teleop.recorder import EpisodeRecorder
from calibrate_tcp_geometry import measure

URDF=Path(config.DEFAULT_URDF_PATH)
TCP=np.array([.028544,0.,-.000671])


class TcpTests(unittest.TestCase):
    def test_mesh_distal_midpoint(self):
        center,sides,_=measure(URDF)
        np.testing.assert_allclose(center,TCP,atol=1e-6)
        self.assertLess(abs(center[1]),1e-6)
        for band in [.5,1.,2.]:
            p,_,_=measure(URDF,band)
            # Changing the tip-band width samples different STL facets; the
            # observed few-micron variation is separate from URDF rounding.
            np.testing.assert_allclose(p,TCP,atol=1e-5)
        self.assertGreater(sides['left']['tip_center_m'][1],0)
        self.assertLess(sides['right']['tip_center_m'][1],0)

    def test_single_model_and_separate_frame_selection(self):
        self.assertEqual(config.DEFAULT_REAL_URDF_PATH,config.DEFAULT_URDF_PATH)
        self.assertEqual(config.resolve_ee_link(str(URDF)),'end_link')
        self.assertEqual(config.ee_manipulator_config(str(URDF))['right_arm']['link_name'],'end_link')
        self.assertEqual(config.ee_manipulator_config(str(URDF),ee_frame='gripper_tcp')['right_arm']['link_name'],'gripper_tcp')
        with self.assertRaises(ValueError):config.ee_manipulator_config(str(URDF),ee_frame='missing_tcp')
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController
        params=inspect.signature(RebotB601DMHardwareController.__init__).parameters
        self.assertEqual(params['ee_frame'].default,'gripper_tcp')
        self.assertEqual(params['robot_urdf_path'].default,str(URDF))

    def test_fixed_base_and_mounts_preserved(self):
        root=ET.parse(URDF).getroot()
        end=root.find("joint[@name='end_joint']")
        self.assertEqual(end.find('parent').get('link'),'link6')
        self.assertEqual(end.find('child').get('link'),'end_link')
        np.testing.assert_allclose(np.fromstring(end.find('origin').get('xyz'),sep=' '),[0,0,.15539])
        for side in ['left','right']:
            link=root.find(f"link[@name='finger_{side}_link']")
            self.assertIsNotNone(link.find(f"visual[@name='finger_{side}_soft_mount']"))
        for mesh in root.findall('.//mesh'):
            self.assertTrue((URDF.parent/mesh.get('filename')).resolve().is_file(),mesh.get('filename'))

    def test_local_transform_independent_of_posture_and_opening(self):
        robot=placo.RobotWrapper(str(URDF))
        model=pin.buildModelFromUrdf(str(URDF));data=model.createData()
        poses=[[0,0,0,0,0,0],[.5,-.6,-.7,.2,.3,-.4],[-.8,-1.8,-1.2,-.5,.5,.7]]
        for arm in poses:
            for opening in [0.,.025,.05]:
                q=np.r_[arm,opening,-opening]
                robot.state.q[:7]=[0,0,0,0,0,0,1]
                robot.state.q[7:]=q
                robot.update_kinematics()
                end=robot.get_T_world_frame('end_link');tcp=robot.get_T_world_frame('gripper_tcp')
                local=np.linalg.inv(end)@tcp
                np.testing.assert_allclose(local[:3,3],TCP,atol=1e-10)
                np.testing.assert_allclose(local[:3,:3],np.eye(3),atol=1e-10)
                pin.framesForwardKinematics(model,data,q)
                p_end=data.oMf[model.getFrameId('end_link')]
                p_tcp=data.oMf[model.getFrameId('gripper_tcp')]
                np.testing.assert_allclose((p_end.inverse()*p_tcp).translation,TCP,atol=1e-10)

    def test_ik_task_uses_tcp(self):
        robot=placo.RobotWrapper(str(URDF));robot.state.q[:7]=[0,0,0,0,0,0,1]
        robot.state.q[7:13]=[.1,-.8,-.7,.1,.3,-.2];robot.update_kinematics()
        solver=placo.KinematicsSolver(robot);solver.dt=.02;solver.mask_fbase(True)
        solver.enable_joint_limits(True)
        target=robot.get_T_world_frame('gripper_tcp').copy();target[0,3]+=.001
        task=solver.add_frame_task('gripper_tcp',target);task.configure('gripper_tcp','soft',1.)
        for _ in range(60):solver.solve(True);robot.update_kinematics()
        self.assertLess(np.linalg.norm(robot.get_T_world_frame('gripper_tcp')[:3,3]-target[:3,3]),1e-5)

    def test_recorded_frame_and_offset_are_actual_tcp(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=EpisodeRecorder(tmp,robot='offline TCP test',urdf_path=str(URDF),ee_frame='gripper_tcp',
                              save_diagnostics=True,save_configuration=True,save_runtime_flags=True)
            r.start_episode('metadata check');r.end_episode(success=True)
            with h5py.File(next(Path(tmp).rglob('*.h5'))) as f:
                self.assertEqual(f.attrs['ee_frame'],'gripper_tcp')
                np.testing.assert_allclose(json.loads(f.attrs['ee_offset_m']),TCP,atol=1e-12)
                self.assertEqual(f.attrs['urdf_sha256'],hashlib.sha256(URDF.read_bytes()).hexdigest())


if __name__=='__main__':unittest.main(verbosity=2)
