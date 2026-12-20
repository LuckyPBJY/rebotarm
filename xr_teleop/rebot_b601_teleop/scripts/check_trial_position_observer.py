#!/usr/bin/env python3
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from threading import Event
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.trial_position_observer import PositionObserver


class Checks(unittest.TestCase):
    def fixture(self):
        time = NS(ns=1_000_000_000); calls=[]; rows=[]
        def read(rid, timeout):
            calls.append((rid, timeout)); time.ns += 2_000_000; return -.5
        writer=NS(error=None, submit=lambda row: rows.append(row) or True)
        motor=NS(get_register_f32=read)
        owner=NS(released=False, release_failed=False, release_requested=Event(), phase='sampling',
            probe=NS(index=2), frame=NS(read_end_ns=999, decoded_time_lower_ns=np.arange(7), decoded_time_upper_ns=np.arange(7)+10,
                position=np.zeros(7), velocity=np.zeros(7), torque=np.zeros(7)))
        return PositionObserver(motor, writer, lambda:time.ns), owner, time, calls, rows

    def test_original_individual_intervals_and_alternation(self):
        logger, owner, time, calls, rows=self.fixture()
        for _ in range(2): logger.observe(owner, time.ns)
        self.assertEqual(calls, [(80,4),(81,4)])
        self.assertEqual(rows[0][1:3], [1_000_000_000,1_002_000_000])
        self.assertEqual(rows[1][1:3], [1_002_000_000,1_004_000_000])
        self.assertEqual(rows[0][9:12], [999,2,12])
    def test_release_and_insufficient_time_never_query(self):
        logger, owner, time, calls, rows=self.fixture()
        owner.release_requested.set();logger.observe(owner,time.ns)
        owner.release_requested.clear();logger.observe(owner,time.ns-15_000_000)
        owner.released=True;logger.observe(owner,time.ns)
        self.assertEqual(calls,[]);self.assertEqual(rows,[]);self.assertEqual(logger.skipped,1)
    def test_unknown_reply_retained_without_cached_substitution(self):
        logger, owner, time, calls, rows=self.fixture()
        def fail(*args): raise RuntimeError('timeout')
        logger.motor.get_register_f32=fail;logger.observe(owner,time.ns)
        self.assertEqual(rows[0][7],'nan');self.assertIn('timeout',rows[0][8])
        self.assertEqual(logger.failures,1)
    def test_writer_fault_exposed(self):
        logger, owner, time, calls, rows=self.fixture()
        logger.writer.submit=lambda row:False;logger.observe(owner,time.ns)
        self.assertTrue(logger.poll_error())


if __name__=='__main__':unittest.main(verbosity=2)
