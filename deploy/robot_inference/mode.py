"""Model selection and runtime RTC are independent; no device imports."""
import math
import os
from pathlib import Path
MODELS = {'baseline': 130000, 'rtc': 67500}


def resolve_method(model='rtc', rtc=True, method='auto'):
    if model not in MODELS or method not in ('auto', 'trained', 'inference'):
        raise ValueError('Unknown model or RTC method')
    if not rtc:
        return 'none'
    chosen = ('trained' if model == 'rtc' else 'inference') if method == 'auto' else method
    if chosen == 'trained' and model != 'rtc':
        raise ValueError('Training-time prefix execution requires the trained RTC checkpoint')
    return chosen


def max_delay(method):
    return 10 if method == 'trained' else 24 if method == 'inference' else 0


def measured_coverage_steps(p95_ms, maximum_ms, method):
    if not all(math.isfinite(value) and value > 0 for value in (p95_ms, maximum_ms)) or maximum_ms < p95_ms:
        raise ValueError('Finite positive latency measurements with maximum>=p95 required')
    period_ms = 1000/30
    required = max(math.ceil(p95_ms/period_ms)+1, math.floor(maximum_ms/period_ms)+1)
    if method != 'none' and required > max_delay(method):
        raise RuntimeError(f'{method} RTC p95={p95_ms:.1f}ms, maximum={maximum_ms:.1f}ms '
            f'require {required} steps, exceeding {max_delay(method)}-step budget with p95 margin retained')
    return required


def validate_metadata(meta, rtc=True, model='rtc', method='auto'):
    chosen = resolve_method(model, rtc, method)
    expected_step = MODELS[model]
    selected = None
    if os.environ.get('REBOT_INFERENCE_TASK'):
        from .tasks import load_deployment, task_fingerprint
        root = Path(__file__).resolve().parents[1]
        selected = load_deployment(root)
        expected_step = selected['profiles'][model]['step']
        if (meta.get('task_name') != selected['task_name']
                or meta.get('prompt') != selected['prompt']
                or meta.get('task_fingerprint') != task_fingerprint(root)
                or meta.get('normalization_sha256') != selected['profiles'][model]['normalization_sha256']):
            raise ValueError('Server task/language/checkpoint normalization differs from selected task')
    if (meta.get('profile') != model or meta.get('checkpoint_step') != expected_step
            or meta.get('action_dim') != 7 or meta.get('action_horizon') != 50
            or meta.get('control_hz') != 30 or meta.get('action_space') != 'absolute_joint_positions'
            or meta.get('state_key') != 'obs/joints/qpos'
            or set(meta.get('camera_keys', ())) != {'obs/images/base_camera', 'obs/images/wrist_camera'}):
        raise ValueError(f'Expected packaged {model}{expected_step} seven-action30Hz model')
    from .tasks import recap_enabled
    from .recap import conditioning_metadata
    if recap_enabled() and selected is None:
        from .tasks import load_deployment
        selected = load_deployment(Path(__file__).resolve().parents[1])
    condition = selected['advantage_condition'] if recap_enabled() else None
    expected_conditioning = conditioning_metadata(recap_enabled(), condition)
    if recap_enabled() or meta.get('recap_enabled'):
        if any(meta.get(k) != v for k, v in expected_conditioning.items()):
            raise ValueError('Server RECAP mode or Advantage encoding differs from selected mode')
    execution = meta.get('execution', {})
    if execution.get('rtc_method') != chosen or execution.get('rtc_enabled') != (chosen != 'none'):
        raise ValueError('Server model and runtime RTC mode do not match the controller')
    rtc_meta = meta.get('rtc', {})
    if chosen == 'none':
        if rtc_meta:
            raise ValueError('RTC-disabled server must not advertise active conditioning')
    elif rtc_meta.get('mode') != chosen or rtc_meta.get('max_delay') != max_delay(chosen):
        raise ValueError('Server RTC method or delay budget is incompatible')
