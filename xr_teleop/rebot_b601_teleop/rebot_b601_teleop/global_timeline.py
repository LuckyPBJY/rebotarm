"""Lossless received-stream archive and chronological index; no interpolation.

Capture timestamps are host-monotonic estimates of camera exposure, not a
hardware synchronization guarantee. A missing/invalid stream remains explicit.
"""
import json
import numpy as np


class GlobalTimeline:
    def __init__(self, file, writer, frame_key, image_time, *, delivery_fields=False,
                 save_configuration=True, save_runtime_flags=True, structured_state=False,
                 camera_names=None):
        self.file, self.writer = file, writer
        self.save_configuration = save_configuration
        self.save_runtime_flags = save_runtime_flags
        self.structured_state = structured_state
        self.camera_names = dict(camera_names or {})
        self.image_times, self.image_sources = {}, {}
        self.frame_key, self.image_time = frame_key, image_time
        self.root = file.create_group('streams')
        if save_configuration:
            self.root.attrs['clock'] = 'host_monotonic_ns'
            self.root.attrs['policy'] = 'archive_received_streams_before_pair_filter_no_interpolation'
        self.states = self.root.create_group('state')
        self.cameras = self.root.create_group('images' if structured_state else 'cameras')
        self.sw, self.cw = {}, {}
        self.events, self.state_times, self.pairs = [], [], []
        self.camera_indices = {}
        self.last_snapshot = None
        self.last_state_index = None
        if structured_state:
            for serial, name in self.camera_names.items():
                self.cw[serial] = {'jpeg':writer(self.cameras,name,(),np.uint8,vlen=True)}
                self.image_times[serial], self.image_sources[serial] = [], []
        self._field('t_mono_ns', (), np.int64)
        self._field('t_record_mono_ns', (), np.int64)
        self._field('t_read_start_mono_ns', (), np.int64)
        self._field('feedback_sequence', (), np.int64)
        self._field('time_source', (), str, True)
        self._field('dt', ())
        spec = {'obs': {'qpos':7,'qvel':7,'qtau':7,'ee_pos':3,'ee_quat':4,
                        'gripper':1,'gripper_motor_rad':1,'gripper_motor_vel':1,'gripper_motor_tau':1},
                'action': {'qpos':7,'ee_pos':3,'ee_quat':4,'gripper':1,'gripper_motor_rad':1},
                'cmd': {'qpos':7,'tau_ff':6,'vel_ff':6},
                'target': {'ee_pos':3,'ee_quat':4}}
        self.spec = spec
        if structured_state:
            from .recording_layout import STATE_FIELDS
            for name, (size, dtype) in STATE_FIELDS.items():
                self._field(name, (size,) if size else (), dtype)
        else:
            for group, fields in spec.items():
                for name, size in fields.items():self._field(f'{group}/{name}', (size,))
        if save_runtime_flags:
            for name in ('clutch_active','frozen','returning','slip'):
                self._field(f'flags/{name}', (), np.uint8)
        if not structured_state:
            self._field('target/valid', (), np.uint8)
        self.delivery_fields = delivery_fields
        if delivery_fields:
            from .mit_delivery import DELIVERY_SPEC, DELIVERY_DEFINITION
            if save_configuration:
                self.states['cmd'].attrs['submission_definition'] = DELIVERY_DEFINITION
            for name,(shape,dtype) in DELIVERY_SPEC.items():
                self._field(f'cmd/{name}',shape,dtype)
            from .feedback_record import FEEDBACK_SPEC,FEEDBACK_DEFINITION
            group=self.states.require_group('feedback_acquisition')
            if save_configuration:
                group.attrs['definition']=FEEDBACK_DEFINITION
            for name,(shape,dtype) in FEEDBACK_SPEC.items():self._field(f'feedback_acquisition/{name}',shape,dtype)

    def _field(self, path, shape, dtype=np.float32, vlen=False):
        parts = path.split('/')
        parent = self.states.require_group('/'.join(parts[:-1])) if len(parts)>1 else self.states
        self.sw[path] = self.writer(parent,parts[-1],shape,dtype,vlen=vlen)

    def add(self, sample):
        record_ns = sample['t_mono_ns']
        if record_ns != self.last_snapshot:
            i = len(self.state_times)
            state_ns = sample['t_state_mono_ns']
            values = {'t_mono_ns':state_ns,'t_record_mono_ns':record_ns,
                      't_read_start_mono_ns':sample['state_read_start_ns'],
                      'time_source':sample['state_time_source'],'dt':sample['dt_ctrl']}
            values['feedback_sequence'] = sample.get('feedback_sequence',-1)
            if self.structured_state:
                from .recording_layout import state_values
                values.update(state_values(sample))
            else:
                for group, fields in self.spec.items():
                    for name, size in fields.items():
                        values[f'{group}/{name}'] = sample[group].get(name,np.full(size,np.nan))
            if self.save_runtime_flags:
                for name in ('clutch_active','frozen','returning','slip'):
                    values[f'flags/{name}'] = bool(sample['flags'].get(name,False))
            if not self.structured_state:
                values['target/valid'] = bool(sample['target'].get('valid',False))
            if self.delivery_fields:
                from .mit_delivery import delivery_values
                values.update({f'cmd/{name}':value for name,value in delivery_values(sample['cmd']).items()})
                from .feedback_record import feedback_values
                values.update({f'feedback_acquisition/{name}':value for name,value in
                    feedback_values(sample['obs'].get('feedback_acquisition')).items()})
            for name, value in values.items():self.sw[name].append(value)
            self.state_times.append(state_ns)
            self.events.append((state_ns,0,'',i))
            self.last_snapshot, self.last_state_index = record_ns, i
        sample['_stream_state_index'] = self.last_state_index
        for serial, current in sample['frames'].items():
            for frame in current.get('_batch',[current]):
                identity = (serial,self.frame_key(frame),int(frame.get('t_image_mono_ns') or 0),
                            int(frame.get('host_rx_mono_ns') or 0))
                if identity in self.camera_indices:continue
                if self.structured_state and serial not in self.camera_names:
                    raise ValueError(f'Unconfigured camera {serial}; refusing an ambiguous image name')
                if serial not in self.cw:
                    g = self.cameras.create_group(serial)
                    specs = {'jpeg':(np.uint8,True),'t_capture_mono_ns':(np.int64,False),
                             'host_rx_mono_ns':(np.int64,False),'t_stamp_ms':(np.float64,False),
                             'frame_number':(np.int64,False),'image_time_source':(str,True),
                             'timestamp_domain':(str,True),'exposure':(np.int32,False),'gain':(np.int32,False)}
                    self.cw[serial] = {n:self.writer(g,n,(),typ,vlen=vlen) for n,(typ,vlen) in specs.items()}
                w = self.cw[serial];idx = w['jpeg'].n
                exposure, source = self.image_time(frame)
                if self.structured_state:
                    values = dict(jpeg=np.frombuffer(frame.get('jpeg') or b'',dtype=np.uint8))
                    self.image_times[serial].append(exposure)
                    self.image_sources[serial].append(source)
                else:
                    values = dict(jpeg=np.frombuffer(frame.get('jpeg') or b'',dtype=np.uint8),
                              t_capture_mono_ns=exposure,host_rx_mono_ns=int(frame.get('host_rx_mono_ns') or 0),
                              t_stamp_ms=float(frame.get('t_stamp_ms',0)),frame_number=int(frame.get('frame_number',-1)),
                              image_time_source=source,timestamp_domain=str(frame.get('timestamp_domain','unknown')),
                              exposure=int(frame.get('actual_exposure') or 0),gain=int(frame.get('actual_gain') or 0))
                for name,value in values.items():w[name].append(value)
                self.camera_indices[identity] = idx
                event_time = exposure if source=='camera_stamp' else int(frame.get('host_rx_mono_ns') or record_ns)
                self.events.append((event_time,1,self.camera_names[serial] if self.structured_state else serial,idx))
        if len(self.state_times) % 50 == 0:
            self.file.flush()  # Also flush when the optional paired view is empty.

    def pair(self, sample, frames):
        # Pairing is an optional derived view. Its rejection never drops raw data.
        indices = {}
        for serial, fr in frames.items():
            identity = (serial,self.frame_key(fr),int(fr.get('t_image_mono_ns') or 0),
                        int(fr.get('host_rx_mono_ns') or 0))
            indices[serial] = self.camera_indices[identity]
        self.pairs.append((sample['_stream_state_index'],indices))

    def finalize(self):
        for w in self.sw.values():w.finalize()
        for ws in self.cw.values():
            for w in ws.values():w.finalize()
        timeline = self.file.create_group('timeline')
        if self.save_configuration:
            timeline.attrs['kind_definition'] = '0=state snapshot, 1=camera frame'
            timeline.attrs['ordering'] = 'sorted by event host-monotonic time; stream index resolves source row'
        origin = int(self.file.attrs['start_mono_ns'])
        timeline.attrs['origin_mono_ns'] = origin
        events = sorted(self.events,key=lambda e:e[0])
        timeline.create_dataset('t_mono_ns',data=np.array([e[0] for e in events],np.int64))
        timeline.create_dataset('t_episode_ns',data=np.array([e[0]-origin for e in events],np.int64))
        timeline.create_dataset('kind',data=np.array([e[1] for e in events],np.uint8))
        import h5py
        timeline.create_dataset('camera_name' if self.structured_state else 'camera_serial',
                                data=np.array([e[2] for e in events],object),dtype=h5py.string_dtype())
        timeline.create_dataset('stream_index',data=np.array([e[3] for e in events],np.int64))
        paired = timeline.create_group('paired_view')
        paired.create_dataset('state_index',data=np.array([p[0] for p in self.pairs],np.int64))
        for serial in sorted(self.cw):
            name = self.camera_names[serial] if self.structured_state else serial
            paired.create_dataset(name,data=np.array([p[1].get(serial,-1) for p in self.pairs],np.int64))
            if self.structured_state:
                cam = timeline.require_group('images').create_group(name)
                cap = np.asarray(self.image_times[serial],np.int64)
                source = np.asarray(self.image_sources[serial],object)
                cam.create_dataset('t_capture_mono_ns',data=cap)
                cam.create_dataset('image_time_source',data=source,dtype=h5py.string_dtype())
            else:
                cam = self.cameras[serial]
                cap = cam['t_capture_mono_ns'][:]
                source = cam['image_time_source'].asstr()[:]
            times = np.array(self.state_times,np.int64)
            order = np.argsort(times,kind='stable');ordered = times[order]
            if len(times):
                right = np.searchsorted(ordered,cap).clip(0,len(times)-1)
                left = (right-1).clip(0,len(times)-1)
                chosen = np.where(abs(ordered[left]-cap)<=abs(ordered[right]-cap),left,right)
                indices = order[chosen].astype(np.int64)
                valid = (source=='camera_stamp') & (cap>0)
                indices[~valid] = -1
                delta = np.where(valid,times[np.maximum(indices,0)]-cap,0)
            else:indices=np.full(len(cap),-1,np.int64);delta=np.zeros(len(cap),np.int64)
            cam.create_dataset('nearest_state_index',data=indices)
            cam.create_dataset('state_minus_exposure_ns',data=delta)
        result = {'state_snapshots':len(self.state_times),
                  'camera_frames':{self.camera_names[s] if self.structured_state else s:w['jpeg'].n for s,w in self.cw.items()},
                  'derived_paired_rows':len(self.pairs),'events':len(events)}
        if self.save_configuration:
            self.root.attrs['summary'] = json.dumps(result)
        return result
