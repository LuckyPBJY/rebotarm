#!/usr/bin/env python3
"""Dedicated supervised-test process; reuses the existing typed CLI unchanged."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tyro
import teleop_real
from rebot_b601_teleop.supervised_sync_test import SupervisedSyncTestController


if __name__ == '__main__':
    # Dependency injection is confined to this explicit process. The ordinary
    # teleop entry and its default profiles never select the test controller.
    teleop_real.RebotB601DMHardwareController = SupervisedSyncTestController
    tyro.cli(teleop_real.main)
