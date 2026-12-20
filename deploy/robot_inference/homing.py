"""Classify a stopped home without changing its trajectory or motor gains."""
import math

STRICT_HOME_DEG = 1.5
NEAR_HOME_DEG = 5.0
STOP_SPEED_RAD_S = .05
GRIPPER_HOME_RAD = .10
GRIPPER_STOP_RAD_S = .10


def gripper_home_result(position, velocity, reference_position, reference_velocity, target):
    """Check measured opening at the existing guarded motor endpoint."""
    values = (position, velocity, reference_position, reference_velocity, target)
    try: values = tuple(map(float, values))
    except (TypeError, ValueError): values = ()
    if len(values) != 5 or not all(map(math.isfinite, values)):
        return dict(complete=False, error='夹爪回零反馈或参考无效')
    position, velocity, reference_position, reference_velocity, target = values
    reference_arrived = abs(reference_position-target) < .01 and abs(reference_velocity) < .05
    complete = reference_arrived and abs(position-target) < GRIPPER_HOME_RAD and abs(velocity) < GRIPPER_STOP_RAD_S
    return dict(complete=complete, target_motor_rad=target, measured_motor_rad=position,
        position_error_rad=position-target, speed_rad_s=abs(velocity), reference_arrived=reference_arrived,
        position_tolerance_rad=GRIPPER_HOME_RAD, stop_speed_rad_s=GRIPPER_STOP_RAD_S,
        error='' if complete else '夹爪尚未到达标定张开位置并停稳')


def home_result(q, velocity, reference_q, reference_velocity, health_error=''):
    arrays = [list(map(float, values)) for values in (q, velocity, reference_q, reference_velocity)]
    if any(len(values) != 6 or not all(map(math.isfinite, values)) for values in arrays):
        return dict(phase='failed', error='Homing feedback/reference is invalid')
    q, velocity, reference_q, reference_velocity = arrays
    errors = [math.degrees(value) for value in q]
    maximum = max(map(abs, errors));speed = max(map(abs, velocity))
    reference_arrived = (max(map(abs, reference_q)) < math.radians(.05)
                         and max(map(abs, reference_velocity)) < .01)
    result = dict(joint_error_deg=errors, max_error_deg=maximum, max_speed_rad_s=speed,
                  reference_arrived=reference_arrived, strict_tolerance_deg=STRICT_HOME_DEG,
                  confirmation_tolerance_deg=NEAR_HOME_DEG, operator_confirmed=False)
    if health_error:error = health_error
    elif not reference_arrived:error = 'Homing reference has not reached zero'
    elif speed >= STOP_SPEED_RAD_S:error = 'Arm has not stopped after homing'
    elif maximum > NEAR_HOME_DEG:error = f'Homing residual {maximum:.2f} deg exceeds {NEAR_HOME_DEG:g} deg confirmation limit'
    else:
        return dict(result, phase='complete' if maximum < STRICT_HOME_DEG else 'near_zero', error='')
    return dict(result, phase='failed', error=error)
