#!/usr/bin/env python3
"""Future disabled-start probe owner with explicit checked recovery.

Same CLI and original V4 gains/support/friction as run_joint_identification.py.
No automatic takeover or enable; no candidate compensation is installed.
RECHECK is a protocol operation after stable hold, not an implicit START.
"""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_joint_identification import main
from rebot_b601_teleop.recoverable_probe_owner import RecoverableProbeOwner


if __name__=='__main__':
    main(owner_factory=RecoverableProbeOwner)
