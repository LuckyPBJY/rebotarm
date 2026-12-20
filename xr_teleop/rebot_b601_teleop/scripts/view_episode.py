#!/usr/bin/env python3
"""Start the local offline episode viewer; never opens robot or camera devices."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.episode_viewer import main

if __name__=='__main__':main()
