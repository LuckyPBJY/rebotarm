"""Keep automatic cyclic collection outside the enabled control lifecycle.

Reference-count cleanup remains active. Collection is done before entering the
hardware run; settings are restored only after its owned workers have closed.
The model/RPC subprocesses have their own independent garbage collectors.
"""
import gc

import numpy as np


class ControlRuntime:
    def __enter__(self):
        self._gc_was_enabled = gc.isenabled()
        core = getattr(np, '_core', None)
        self._multiarray = (core if core is not None else np.core).multiarray
        self._hugepages = self._multiarray._get_madvise_hugepage()
        self.active = False
        try:
            self._multiarray._set_madvise_hugepage(False)
            if self._gc_was_enabled:
                gc.collect()
                gc.disable()
            self.active = True
        except BaseException:
            self._multiarray._set_madvise_hugepage(self._hugepages)
            if self._gc_was_enabled:
                gc.enable()
            raise
        return self

    def __exit__(self, *args):
        self.active = False
        self._multiarray._set_madvise_hugepage(self._hugepages)
        if self._gc_was_enabled:
            gc.enable()

    def describe(self):
        return dict(active=self.active, automatic_gc_enabled=gc.isenabled(),
                    numpy_hugepage_madvise=bool(self._multiarray._get_madvise_hugepage()),
                    observation_interpolation=False)
