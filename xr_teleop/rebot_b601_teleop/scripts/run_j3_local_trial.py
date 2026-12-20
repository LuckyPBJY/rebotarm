#!/usr/bin/env python3
"""Opt-in local J3 candidate test; same baseline gains and independent guards."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_joint_identification import main
from rebot_b601_teleop.j3_local_trial import configure_trial,J3LocalTrialOwner


def prepare(controller):return configure_trial(controller,CALIBRATION,initial_profile=INITIAL_PROFILE)


if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--calibration-dir',type=Path,required=True)
    parser.add_argument('--initial-profile',choices=('J3_C085','J3_KINETIC','J3_KINETIC_D2','J3_KINETIC_D5'),default='J3_KINETIC_D2')
    parsed,remaining=parser.parse_known_args();CALIBRATION=parsed.calibration_dir;INITIAL_PROFILE=parsed.initial_profile
    sys.argv=[sys.argv[0],*remaining]
    main(owner_factory=J3LocalTrialOwner,controller_prepare=prepare)
