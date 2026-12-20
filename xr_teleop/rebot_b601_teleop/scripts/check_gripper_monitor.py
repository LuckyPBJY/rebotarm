#!/usr/bin/env python3
"""Offline regressions for diagnostic monitoring; no hardware construction."""
import csv
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.gripper_monitor import GripperMonitor
from rebot_b601_teleop import config as C


def monitor():
    return GripperMonitor(C.GRIPPER_OPEN_RAD,C.GRIPPER_CLOSED_RAD)


class MonitorTests(unittest.TestCase):
    def test_single_peak_and_contact_rebase(self):
        m=monitor()
        self.assertIsNone(m.update(0.,1.76,2.20,.65))
        self.assertIsNone(m.update(.02,1.85,1.85,.842491))
        self.assertIsNone(m.update(.04,1.90,1.90,.608059))
        self.assertIsNone(m.update(.2,1.90,1.90,.61))

    def test_sustained_torque_and_recovery(self):
        m=monitor()
        for i in range(5):self.assertIsNone(m.update(i*.02,0.,0.,.8))
        self.assertIn('100 ms',m.update(.1,0.,0.,.8))
        self.assertIsNone(m.update(.12,0.,0.,.6))
        self.assertIsNone(m.update(.14,0.,0.,.8))

    def test_missing_samples_do_not_prove_sustained_torque(self):
        m=monitor()
        self.assertIsNone(m.update(0.,0.,0.,.8))
        self.assertIsNone(m.update(1.,0.,0.,.8))

    def test_invalid_and_out_of_range_warn(self):
        self.assertIsNotNone(monitor().update(0.,float('nan'),0.,0.))
        self.assertIsNotNone(monitor().update(0.,C.GRIPPER_OPEN_RAD-.1,0.,0.))
        self.assertIsNotNone(monitor().update(0.,0.,C.GRIPPER_CLOSED_RAD+.1,0.))

    def test_replay_interrupted_sessions(self):
        logs=Path(__file__).resolve().parents[1]/'logs'
        for name in ('tcp_20261106_175013_463560.csv','tcp_20261106_175322_481648.csv'):
            with self.subTest(name=name), (logs/name).open() as f:
                next(f);m=monitor();warnings=[]
                for r in csv.DictReader(f):
                    msg=m.update(int(r['t_mono_ns'])/1e9,float(r['g_meas']),float(r['g_cmd']),float(r['g_tau']))
                    if msg:warnings.append(msg)
                self.assertEqual(warnings,[])


if __name__=='__main__':unittest.main(verbosity=2)
