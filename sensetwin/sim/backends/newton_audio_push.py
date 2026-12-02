"""Control-interval contact peaks for pushing (tasks section 21)."""

import numpy as np
import warp as wp
from sensetwin.sim.backends.newton_audio_tap import TapContactMeter, sum_pair, clear_interval


@wp.kernel
def accumulate_peaks(robot: wp.array(dtype=float), table: wp.array(dtype=float),
                     peaks: wp.array(dtype=float)):
    peaks[0] = wp.max(peaks[0], robot[0])
    peaks[1] = wp.max(peaks[1], table[0])


class PushContactMeter(TapContactMeter):
    """Reuse the isolated solved-contact hook; do not lose brief contacts."""

    def bind(self, model):
        self.device = model.device
        self._body(model, "PushBlock")  # The accumulator is for one world.
        def mask(word):
            values = np.asarray([word in p for p in model.shape_label], dtype=np.int32)
            if not values.any():
                raise ValueError(f"pushing meter needs {word} shapes")
            return wp.array(values, device=self.device)
        self.block, self.robot, self.table = (mask(p) for p in ("PushBlock", "/Robot/", "/Table/"))
        self.robot_load = wp.zeros(1, device=self.device)
        self.table_load = wp.zeros(1, device=self.device)
        self.stats = wp.zeros(2, device=self.device)
        self.ready = True
        wp.load_module(module=__name__, device=self.device)

    def before(self, state):
        pass

    def after(self, contacts, dt):
        if contacts is None or contacts.force is None:
            raise RuntimeError("pushing meter needs solved external contact forces")
        for second, load in ((self.robot, self.robot_load), (self.table, self.table_load)):
            load.zero_()
            wp.launch(sum_pair, dim=contacts.rigid_contact_max, inputs=[contacts.rigid_contact_count,
                self.block, second, contacts.rigid_contact_shape0, contacts.rigid_contact_shape1,
                contacts.rigid_contact_normal, contacts.force, load], device=self.device)
        wp.launch(accumulate_peaks, dim=1, inputs=[self.robot_load, self.table_load, self.stats], device=self.device)

    def read(self):
        values = wp.to_torch(self.stats).clone()
        wp.launch(clear_interval, dim=2, inputs=[self.stats], device=self.device)
        return values

    def reset(self):
        self.stats.zero_()
        self.robot_load.zero_()
        self.table_load.zero_()
