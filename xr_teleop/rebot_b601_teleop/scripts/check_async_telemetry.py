#!/usr/bin/env python3
"""Diagnostic process fault isolation; never opens hardware."""
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.async_telemetry import AsyncTelemetry
from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC


class Tests(unittest.TestCase):
    def test_order_precision_snapshot_and_complete_close(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'telemetry.csv'
            writer=AsyncTelemetry(path,'index,exact,rounded\n',capacity=1024,comment='# test\n')
            try:
                for i in range(500):
                    row=[i,'9007199254740993',.125]
                    self.assertTrue(writer.submit(row));row[0]=-1
            finally:
                writer.close()
            lines=path.read_text().splitlines()
            self.assertEqual(lines[:2],['# test','index,exact,rounded'])
            self.assertEqual(lines[2:],[f'{i},9007199254740993,0.125' for i in range(500)])
            self.assertEqual(writer.written,500);self.assertIsNone(writer.error)
            self.assertFalse(writer._process.is_alive())
            writer.close();self.assertFalse(writer.submit([501,0,0]))

    def test_open_or_disk_failure_happens_before_producer_runs(self):
        with self.assertRaises(OSError):AsyncTelemetry('/dev/full','a\n')

    def test_dead_worker_refuses_without_raising_into_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer=AsyncTelemetry(Path(tmp)/'out.csv','a\n')
            writer._process.terminate();writer._process.join(1.)
            try:
                begin=time.monotonic();self.assertFalse(writer.submit([1]))
                self.assertLess(time.monotonic()-begin,.05);self.assertIsNotNone(writer.error)
            finally:writer.close(timeout=.1)

    def test_full_queue_latches_diagnostic_fault_without_waiting_for_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer=AsyncTelemetry(Path(tmp)/'out.csv','a\n',capacity=2)
            os.kill(writer._process.pid,signal.SIGSTOP)
            try:
                begin=time.monotonic();results=[writer.submit([i]) for i in range(12)]
                self.assertLess(time.monotonic()-begin,.05)
                self.assertIn(False,results);self.assertIn('queue full',writer.error)
                self.assertFalse(writer.submit([100]))
            finally:
                os.kill(writer._process.pid,signal.SIGCONT);writer.close()

    def test_control_submission_fault_does_not_close_or_flush_on_control_thread(self):
        writer=SimpleNamespace(submit=lambda _:False,error='disk failed',
            close=lambda:(_ for _ in ()).throw(AssertionError('must close after unload')))
        controller=SimpleNamespace(_tele_fh=writer,_tele_n=12)
        self.assertFalse(HC._write_telemetry_row(controller,[1]))
        self.assertEqual(controller._tele_n,12);self.assertIs(controller._tele_fh,writer)
        self.assertEqual(controller._tele_io_error,'disk failed')

    def test_monitor_runs_on_worker_without_changing_saved_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'out.csv';header='t_mono_ns,'+','.join([f'qm{i}' for i in range(1,7)]+[f'taum{i}' for i in range(1,7)])+'\n'
            writer=AsyncTelemetry(path,header,monitor=True)
            try:
                for i in range(80):self.assertTrue(writer.submit([10**15+i*20_000_000]+[0.]*12))
            finally:writer.close()
            self.assertIsNone(writer.error);self.assertEqual(writer.written,80)
            self.assertEqual(len(path.read_text().splitlines()),81)


if __name__=='__main__':unittest.main(verbosity=2)
