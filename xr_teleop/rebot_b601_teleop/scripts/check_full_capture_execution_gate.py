#!/usr/bin/env python3
"""Run wrapper subprocesses without any device access or valid SDK library."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

PACKAGE = Path(__file__).resolve().parents[1]
PLAN = PACKAGE / 'logs/joint_identification_preparation_20261109_v5/plan.json'
TRACE = PACKAGE / 'logs/offline_damping_verification_20261109/sdk_call_trace_review/source_review.json'


class Checks(unittest.TestCase):
    def test_execute_abbreviations_rejected_before_execution_gate(self):
        for flag in ('--e', '--ex', '--exec', '--execut', '--e=true'):
            with self.subTest(flag=flag):
                result = subprocess.run([sys.executable, str(PACKAGE / 'scripts/run_full_capture_probe.py'),
                    '--plan', str(PLAN), '--trace-review', str(TRACE), '--full-review', '/nonexistent',
                    '--output', '/nonexistent', flag], capture_output=True, text=True,
                    env={**os.environ, 'MOTORBRIDGE_LIB': '/invalid_do_not_open'})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('Use the exact --execute flag', result.stderr)

    def test_exact_execute_still_requires_authorization(self):
        with TemporaryDirectory() as folder:
            review = Path(folder) / 'review.json'
            review.write_text(json.dumps(dict(schema='full_capture_probe_review_v1',
                source_sha256={}, baseline_plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(),
                live_trial_allowed=False, user_authorized_complete_data_trial=False)))
            output = Path(folder) / 'must_not_be_created'
            result = subprocess.run([sys.executable, str(PACKAGE / 'scripts/run_full_capture_probe.py'),
                '--plan', str(PLAN), '--trace-review', str(TRACE), '--full-review', str(review),
                '--output', str(output), '--execute'], capture_output=True, text=True,
                env={**os.environ, 'MOTORBRIDGE_LIB': '/invalid_do_not_open'})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Explicit user-authorized complete data trial review required', result.stderr)
            self.assertFalse(output.exists())


if __name__ == '__main__': unittest.main(verbosity=2)
