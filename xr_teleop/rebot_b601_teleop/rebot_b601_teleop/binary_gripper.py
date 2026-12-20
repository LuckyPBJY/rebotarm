"""Shared real-arm binary convention:0=open,1=close; no motor I/O."""
import math


def closed_from_travel(travel, open_travel):
    travel, open_travel = float(travel), float(open_travel)
    if not math.isfinite(travel) or not math.isfinite(open_travel) or open_travel <= 0:
        raise ValueError('Finite gripper travel and positive open travel required')
    return int(travel <= open_travel / 2)


def travel_from_closed(command, open_travel):
    command, open_travel = float(command), float(open_travel)
    if command not in (0., 1.) or not math.isfinite(open_travel) or open_travel <= 0:
        raise ValueError('Gripper command must be0=open or1=close')
    return 0. if command == 1. else open_travel
