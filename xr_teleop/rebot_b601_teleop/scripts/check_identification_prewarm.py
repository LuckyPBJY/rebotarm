#!/usr/bin/env python3
"""Check bus-free prewarming and exclusive CONNECT gates, with fake events."""
import json
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest.mock import Mock,patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_joint_identification as runner


class Event:
    def __init__(self,advance):self.cancelled=False;self.advance=advance
    def is_set(self):return self.cancelled
    def set(self):self.cancelled=True
    def wait(self,period):self.advance()


class Tests(unittest.TestCase):
    def run_gate(self,initial,next_action,exclusive):
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary);path=output/'control.json'
            path.write_text(json.dumps({'id':1,'action':initial}))
            event=Event(lambda:path.write_text(json.dumps({'id':2,'action':next_action})))
            with patch.object(runner.signal,'signal'),patch.object(runner.threading,'Event',return_value=event):
                result=runner.wait_for_exclusive_connect(output,'fake-port',exclusive)
            status=json.loads((output/'status.json').read_text()) if (output/'status.json').exists() else None
            return result,status

    def test_existing_bus_owner_refuses_connect_and_remains_prewarmed(self):
        exclusive=Mock(side_effect=RuntimeError('Serial owned by existing controller'))
        result,status=self.run_gate('CONNECT','CANCEL',exclusive)
        self.assertFalse(result);exclusive.assert_called_once_with('fake-port')
        self.assertFalse(status['bus_open']);self.assertFalse(status['controls_motors'])
        self.assertIn('Serial owned',status['connect_error'])

    def test_exclusive_connect_is_explicit(self):
        exclusive=Mock();result,status=self.run_gate('CONNECT','CANCEL',exclusive)
        self.assertTrue(result);exclusive.assert_called_once_with('fake-port')
        self.assertEqual(status['phase'],'connecting_exclusive_bus')

    def test_enable_cannot_open_a_bus_in_the_prewarmed_state(self):
        exclusive=Mock();result,status=self.run_gate('ENABLE','CANCEL',exclusive)
        self.assertFalse(result);exclusive.assert_not_called()
        self.assertFalse(status['bus_open'])

    def test_signal_cancels_without_connecting(self):
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary);handlers={};exclusive=Mock()
            event=Event(lambda:handlers[signal.SIGTERM](signal.SIGTERM,None))
            with patch.object(runner.signal,'signal',side_effect=lambda sig,callback:handlers.update({sig:callback})),patch.object(runner.threading,'Event',return_value=event):
                self.assertFalse(runner.wait_for_exclusive_connect(output,'fake-port',exclusive))
            exclusive.assert_not_called()

    def test_consumed_connect_is_not_forwarded_to_motor_owner(self):
        self.assertIsNone(runner.owner_action({'action':'CONNECT'},prewarm_mode=True))
        self.assertEqual(runner.owner_action({'action':'CONNECT'},prewarm_mode=False),'CONNECT')
        self.assertEqual(runner.owner_action({'action':'ENABLE','operator_support_confirmed':True},prewarm_mode=True),'ENABLE')
        self.assertEqual(runner.owner_action({'action':'START','hands_off_confirmed':True},prewarm_mode=True),'START')
        for message in ({'action':'ENABLE'},{'action':'START'}):
            with self.assertRaises(ValueError):runner.owner_action(message,prewarm_mode=True)


if __name__=='__main__':unittest.main(verbosity=2)
