"""Opt-in per-motor SDK call tracing; no device construction or motor policy.

Intervals bound host calls, not CAN transmission or motor application time.
Arguments are the original scalar inputs, before the SDK's f32/bit encoding.
SDK success never means motor acknowledgment. Writer faults are latched for
the existing motor owner to handle with its normal supported-hold policy.
"""
import hashlib
import inspect
import json
from pathlib import Path
import time

from .joint_probe_owner import ProbeOwner


TRACE_FIELDS = (
    'event_id', 'host_call_start_ns', 'host_call_end_ns', 'group', 'joint',
    'motor_id', 'motor_model', 'arguments_known', 'host_call_time_known',
    'position', 'velocity', 'kp', 'kd', 'torque',
    'sdk_returned_success', 'exception_type',
)
TRACE_HEADER = ','.join(TRACE_FIELDS) + '\n'


class TracedMotor:
    """Forward all operations; observe only explicit SDK send_mit calls."""
    def __init__(self, motor, trace, group, joint, motor_id, model):
        self._original_motor = motor
        self._trace = trace
        self._identity = (str(group), int(joint), int(motor_id), str(model))

    def __getattr__(self, name):
        return getattr(self._original_motor, name)

    def send_mit(self, *args, **kwargs):
        # JointGroup uses five positional Python floats. An unexpected call
        # signature is forwarded unchanged and explicitly recorded as unknown.
        values = ('nan',) * 5
        known = len(args) == 5 and not kwargs
        if known:
            try:
                values = tuple(format(float(value), '.17g') for value in args)
            except Exception:
                known = False
                values = ('nan',) * 5
        trace = self._trace
        event_id = trace.next_id()
        start, start_known = trace.read_clock()
        success = False
        exception_type = ''
        try:
            result = self._original_motor.send_mit(*args, **kwargs)
            success = True
            return result
        except BaseException as error:
            exception_type = type(error).__name__
            raise
        finally:
            end, end_known = trace.read_clock()
            trace.append((event_id, start, end, *self._identity, int(known),
                          int(start_known and end_known), *values, int(success), exception_type))


class SDKSubmissionTrace:
    def __init__(self, writer, *, clock_ns=time.monotonic_ns):
        self.writer = writer
        self.clock_ns = clock_ns
        self.observed = 0
        self.enqueued = 0
        self.error = None
        self._installed = []

    def next_id(self):
        self.observed += 1
        return self.observed

    def read_clock(self):
        try:
            stamp = int(self.clock_ns())
            if stamp < 0:
                raise ValueError('Negative monotonic timestamp')
            return stamp, True
        except Exception as error:
            self.error = self.error or 'SDK trace clock: ' + type(error).__name__ + ':' + str(error)
            return 0, False

    def append(self, row):
        # No diagnostic failure may mask the SDK return or exception. Queue
        # failures are exposed to the motor owner, never handled with device I/O.
        if row[2] < row[1]:
            self.error = self.error or 'Host call clock moved backwards'
        if not row[7]:
            self.error = self.error or 'Unknown SDK MIT argument signature'
        if not row[8]:
            self.error = self.error or 'Unknown SDK call time interval'
        try:
            if self.writer.submit(row):
                self.enqueued += 1
            else:
                self.error = self.error or str(self.writer.error or 'SDK trace queue rejected row')
        except Exception as error:
            self.error = self.error or 'SDK trace writer: ' + type(error).__name__ + ':' + str(error)

    def poll_error(self):
        try:
            poll = getattr(self.writer, '_poll', None)
            if poll is not None:
                poll()
            self.error = self.error or self.writer.error
        except Exception as error:
            self.error = self.error or 'SDK trace status: ' + type(error).__name__ + ':' + str(error)
        return self.error

    def install(self, groups):
        if self._installed:
            raise ValueError('SDK trace is already installed')
        pending = []
        for name, group in groups:
            for index, joint in enumerate(group._jcfgs):
                original = group._mm[joint.name]
                if isinstance(original, TracedMotor):
                    raise ValueError('Refuse nested SDK trace wrappers')
                pending.append((group._mm, joint.name, original,
                                TracedMotor(original, self, name, index + 1, joint.motor_id, joint.model)))
        # Validate the full layout before replacing any references. This does
        # not call enable, read, send, close or another motor operation.
        for mapping, name, original, wrapped in pending:
            mapping[name] = wrapped
        self._installed = pending

    def detach(self):
        for mapping, name, original, wrapped in self._installed:
            if mapping.get(name) is wrapped:
                mapping[name] = original
        self._installed = []


class TraceProbeOwner(ProbeOwner):
    """Existing baseline owner plus optional diagnostics; no gain changes."""
    extra_csv_columns = ('sdk_trace_events_observed', 'sdk_trace_events_enqueued',
                         'sdk_trace_fault')

    def __init__(self, device, controller, writer, geometry, settings, *, trace_path,
                 dispatch=None, clock_ns=time.monotonic_ns, trace_writer_factory=None,
                 review_path=None):
        if trace_writer_factory is None:
            from .async_telemetry import AsyncTelemetry
            trace_writer_factory = AsyncTelemetry
        trace_path = Path(trace_path)
        metadata_path = trace_path.with_suffix('.manifest.json')
        if trace_path.exists() or metadata_path.exists():
            raise ValueError('Refuse to overwrite an existing SDK submission trace')
        sink = trace_writer_factory(trace_path, TRACE_HEADER, capacity=4096)
        self.sdk_trace = SDKSubmissionTrace(sink, clock_ns=clock_ns)
        self._trace_fault_reported = False
        try:
            super().__init__(device, controller, writer, geometry, settings,
                             dispatch=dispatch, clock_ns=clock_ns)
            groups = [('arm', device._arm.arm), ('gripper', device._arm.gripper)]
            self.sdk_trace.install(groups)
            group_sources = [Path(inspect.getfile(type(group))).resolve() for _, group in groups]
            paths = list(dict.fromkeys([Path(__file__).resolve(), *group_sources]))
            metadata = dict(
                schema='host_sdk_submission_trace_v1', hardware_commands_added=0,
                controller_parameters_changed=False, calls_are_forwarded_once=True,
                time_definition='Host monotonic before/after original motor SDK send_mit call',
                sdk_success_is_motor_ack=False, on_wire_bytes_recorded=False,
                parameters_are_pre_encoding_python_scalars=True,
                unknown_argument_policy='Forward unchanged, mark unknown and latch recording fault',
                recording_fault_policy='Existing owner supported hold; no automatic disable',
                precision='Five scalar arguments preserved as .17g text, not CSV float6g',
                source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
                trace_review=None if review_path is None else dict(
                    path=str(Path(review_path).resolve()),
                    sha256=hashlib.sha256(Path(review_path).read_bytes()).hexdigest()),
                motors=[dict(group=name, joint=i + 1, motor_id=joint.motor_id, model=joint.model)
                        for name, group in groups for i, joint in enumerate(group._jcfgs)],
            )
            with metadata_path.open('x') as stream:
                stream.write(json.dumps(metadata, indent=2) + '\n')
        except BaseException:
            self.sdk_trace.detach()
            sink.close()
            raise

    def tick(self):
        # Preserve the base owner's explicit RELEASE priority over logging.
        if not self.released and not self.release_failed and not self.release_requested.is_set():
            error = self.sdk_trace.poll_error()
            if error and not self._trace_fault_reported:
                self._trace_fault_reported = True
                self.fault('sdk_trace_recording_fault:' + str(error))
        super().tick()

    def _extra_record_values(self):
        return (self.sdk_trace.observed, self.sdk_trace.enqueued, int(bool(self.sdk_trace.error)))

    def _release(self):
        # Disable is submitted before any potentially blocking writer cleanup.
        # If disable failed, the base owner remains terminal/unknown as before.
        super()._release()
        self.sdk_trace.detach()
        try:
            self.sdk_trace.writer.close()
        except Exception as error:
            self.sdk_trace.error = self.sdk_trace.error or 'Trace close: ' + str(error)
