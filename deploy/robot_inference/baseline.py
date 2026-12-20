"""Parse the accepted launcher arguments without opening a device."""
import argparse


def controller_arguments(manifest, task_text, telemetry_path):
    values = list(manifest['entry_args'])
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--load-model', required=True)
    parser.add_argument('--expected-load-model-hash', required=True)
    for name in ('supervised-model-validation', 'progress-candidate', 'finish-action-on-release',
                 'tracking-response', 'coordinated-execution', 'a-return-to-zero'):
        parser.add_argument('--'+name, action='store_true')
    parser.add_argument('--friction-model')
    parser.add_argument('--expected-friction-model-hash')
    load, values = parser.parse_known_args(values)
    kwargs = vars(load)
    kwargs.pop('a_return_to_zero')
    kwargs['load_model_path'] = kwargs.pop('load_model')
    kwargs['expected_model_hash'] = kwargs.pop('expected_load_model_hash')
    kwargs['friction_model_path'] = kwargs.pop('friction_model')
    for flag, value in (('--task-text', task_text), ('--telemetry-path', str(telemetry_path))):
        values[values.index(flag)+1] = value
    return kwargs, values
