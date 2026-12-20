"""Stable camera names for real recordings; names never depend on arrival order."""
def camera_names(camera_info):
    known = {'233722070853':'base_camera', '412622270826':'wrist_camera',
             'base':'base_camera', 'wrist':'wrist_camera'}
    result = {}
    for spec in camera_info or []:
        serial = str(spec['serial'])
        name = known.get(serial)
        if name is None:
            role = spec.get('mount', spec.get('name'))
            if role not in ('base', 'wrist'):
                raise ValueError(f'Camera {serial} needs an explicit base/wrist role')
            name = role + '_camera'
        if name in result.values():
            raise ValueError(f'Duplicate camera role: {name}')
        result[serial] = name
    return result
