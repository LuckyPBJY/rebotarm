"""Inference-only SDK selection; never opens a controller or changes the demo SDK."""
import copy
import hashlib
import json
from pathlib import Path

BASE_SHA256 = '986f8c5ce730ac9d0f71bdd4c84851c65699daea67e3571b299eab9143a81f01'
SDK_SHA256 = 'e23df3b618fcbefe0df47be1a4f948910ea95f5241e07d78e7036f1f412ff77f'
DIRECTORY = 'native/dm_serial_immediate_v1'


def selected_sdk(root):
    directory = Path(root)/DIRECTORY
    manifest = json.loads((directory/'manifest.json').read_text())
    path = directory/'libmotor_abi.so'
    if (directory.is_symlink() or path.is_symlink() or manifest.get('library') != path.name
            or manifest.get('base_sha256') != BASE_SHA256
            or manifest.get('sha256') != SDK_SHA256
            or hashlib.sha256(path.read_bytes()).hexdigest() != SDK_SHA256):
        raise ValueError('Inference feedback SDK identity changed; offline validation required')
    return dict(path=str(path.resolve()), sha256=SDK_SHA256,
                version=manifest['version'], scope='inference_only')


def inference_baseline(baseline, root):
    sdk = selected_sdk(root)
    values = copy.deepcopy(baseline)
    args = values['entry_args']
    index = args.index('--feedback-sdk-hash')+1
    if args[index] != BASE_SHA256:
        raise ValueError('Unexpected parent feedback SDK')
    args[index] = sdk['sha256']
    values['sdk_library'] = sdk['path']
    values['inference_sdk'] = sdk
    return values
