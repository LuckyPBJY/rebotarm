"""Resolve task data without importing models, cameras, Pico, or the motor SDK."""
import hashlib
import json
import os
from pathlib import Path

TASK_ENV = 'REBOT_INFERENCE_TASK'
RECAP_ENV = 'REBOT_INFERENCE_RECAP'
DEFAULT_TASK = 'pick fruits and put them in the basket'


def recap_enabled():
    return os.environ.get(RECAP_ENV, '0') == '1'


def task_name(root, requested=None):
    name = requested if requested is not None else os.environ.get(TASK_ENV, DEFAULT_TASK)
    if (not isinstance(name, str) or not name or name in ('.', '..')
            or Path(name).name != name or '/' in name or '\\' in name):
        raise ValueError('Task must be the exact name of one checkpoint directory')
    return name


def _inside(base, value):
    path = (base / value).resolve()
    path.relative_to(base.resolve())
    return path


def load_deployment(root, task=None):
    root = Path(root).resolve()
    name = task_name(root, task)
    checkpoint_root = root.parent / 'checkpoints'
    if recap_enabled():
        checkpoint_root /= 'RECAP'
        if checkpoint_root.is_symlink():
            raise ValueError('RECAP root must not be a symlink')
    directory = checkpoint_root / name
    if directory.is_symlink():
        raise ValueError('Task checkpoint directory must not be a symlink')
    if (directory / 'manifest.json').is_file():
        data_root = directory
        manifest_path = directory / 'manifest.json'
        legacy = False
    elif name == DEFAULT_TASK and not recap_enabled():
        # Preserve the established fruit layout and all original weights.
        data_root = root
        manifest_path = root / 'manifest.json'
        legacy = True
    else:
        raise ValueError(f'Unconfigured task: {name}; expected {directory}/manifest.json')
    deployment = json.loads(manifest_path.read_text())
    deployment['profiles'] = {key: dict(value) for key, value in deployment['profiles'].items()}
    for profile in deployment['profiles'].values():
        if type(profile.get('step')) is not int or profile['step'] < 1:
            raise ValueError('Checkpoint step must be a positive integer')
        if legacy:
            checkpoint = (data_root / profile['checkpoint']).resolve()
            checkpoint.relative_to(directory.resolve())
        else:
            checkpoint = _inside(directory, profile['checkpoint'])
        profile['checkpoint'] = str(checkpoint)
        profile['model_config'] = str(_inside(data_root, profile['model_config']))
    prompt = deployment.get('prompt') if recap_enabled() else name
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('Task prompt must be a nonempty string')
    if recap_enabled() and deployment.get('advantage_condition') not in ('positive', 'negative'):
        raise ValueError('RECAP requires an explicit positive or negative advantage condition')
    deployment.update(task_name=name, prompt=prompt, task_directory=str(directory),
                      task_manifest=str(manifest_path),
                      robot_config=str(_inside(data_root, deployment['robot_config'])),
                      sample_observation=str(_inside(data_root, 'assets/sample_observation.npz')))
    return deployment


def activate_task(root, requested=None, *, recap=None):
    if recap is not None:
        os.environ[RECAP_ENV] = '1' if recap else '0'
    deployment = load_deployment(root, requested)
    if requested is not None or os.environ.get(TASK_ENV):
        os.environ[TASK_ENV] = deployment['task_name']
    return deployment


def available_tasks(root):
    root = Path(root).resolve()
    rows = []
    base = root.parent / 'checkpoints'
    if recap_enabled(): base /= 'RECAP'
    if not base.is_dir(): return rows
    for path in sorted(base.iterdir()):
        if path.name.startswith('.') or not path.is_dir() or path.is_symlink():
            continue
        if path.name != DEFAULT_TASK and not (path / 'manifest.json').is_file():
            continue
        value = load_deployment(root, path.name)
        rows.append(dict(task=path.name, language=value['prompt'],
                         models={key: profile['step'] for key, profile in value['profiles'].items()}))
    return rows


def validation_directory(root, task=None):
    root = Path(root)
    name = task_name(root, task)
    if name == DEFAULT_TASK and not recap_enabled():
        return root / 'var'
    if recap_enabled(): name = 'RECAP/' + name
    key = hashlib.sha256(name.encode()).hexdigest()[:16]
    directory = root / 'var' / 'tasks' / key
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def task_fingerprint(root, task=None):
    value = load_deployment(root, task)
    data = hashlib.sha256(value['task_name'].encode())
    spec = json.loads(Path(value['robot_config']).read_text())
    paths = {Path(value['task_manifest']), Path(value['robot_config']),
             Path(value['sample_observation'])}
    for profile in value['profiles'].values():
        paths.add(Path(profile['model_config']))
        checkpoint = Path(profile['checkpoint'])
        # Immutable parameter shards are large; include their identity/size/
        # modification times so changed weights invalidate earlier GPU gates.
        for shard in sorted((checkpoint / 'params').rglob('*')):
            if shard.is_file():
                info = shard.stat()
                data.update(str(shard).encode() + b'\0' +
                            str((info.st_size, info.st_mtime_ns)).encode() + b'\0')
        paths.add(checkpoint / 'assets' / spec['name'] / 'norm_stats.json')
        rtc = checkpoint / 'assets/rtc.json'
        if rtc.exists():
            paths.add(rtc)
        checkpoint_metadata = checkpoint / '_CHECKPOINT_METADATA'
        if checkpoint_metadata.exists():
            paths.add(checkpoint_metadata)
    checksums = Path(value['task_directory']) / 'SHA256SUMS'
    if checksums.exists():
        paths.add(checksums)
    for path in sorted(paths):
        data.update(str(path).encode() + b'\0' + path.read_bytes() + b'\0')
    return data.hexdigest()
