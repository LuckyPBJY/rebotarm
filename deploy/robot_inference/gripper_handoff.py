"""Motor-owner binary takeover, inheriting the last accepted gripper command.

Absolute trigger control starts only after matching the inherited command.
Measured angle, force settings and device I/O are intentionally absent.
"""


class GripperTakeover:
    def __init__(self):
        self.epoch = None
        self.command = None
        self.synchronized = False

    def begin(self, epoch, retained_command):
        if retained_command not in (0, 1):raise ValueError('Retained gripper command must be binary')
        self.epoch = epoch
        self.command = int(retained_command)
        self.synchronized = False

    def adopt(self, epoch, trigger_command):
        if self.epoch is None or epoch != self.epoch:raise ValueError('Wrong gripper takeover epoch')
        if trigger_command not in (0, 1):raise ValueError('Pico gripper command must be binary')
        trigger_command = int(trigger_command)
        if not self.synchronized:
            if trigger_command == self.command:self.synchronized = True
            return self.command
        self.command = trigger_command
        return self.command

    def status(self):
        return dict(epoch=self.epoch, command=self.command, synchronized=self.synchronized)
