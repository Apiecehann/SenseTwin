"""Stiffness of the preloaded closure seal before it breaks away."""
import warp as wp
from sensetwin.sim.backends.newton_builder import current_builder
from sensetwin.sim.upstream import resolve_symbol


def set_seal_compliance(bank, names, small_parts=(), threaded_pair=False):
    manager = resolve_symbol("NewtonManager")[0]
    event = resolve_symbol("PhysicsEvent")[0]
    def configure(payload=None):
        handle.deregister()
        builder = current_builder()
        if threaded_pair:
            # Use MJWarp's convex manifold on the small mating thread flanks.
            # This is the configuration of this simulation instance only.
            from isaaclab.sim import SimulationContext
            cfg = SimulationContext.instance().cfg.physics
            cfg.solver_cfg.use_mujoco_contacts = True
            cfg.collision_cfg = None
        def set_attribute(key, index, value):
            attr = builder.custom_attributes["mujoco:"+key]
            if attr.values is None:
                attr.values = {}
            if isinstance(attr.values,list):
                while len(attr.values)<=index:
                    attr.values.append(attr.default)
            attr.values[index] = value
        if threaded_pair:
            for pad,label in enumerate(builder.shape_label):
                if "_finger_grip_pad_col" not in label:
                    continue
                set_attribute("solref_mode",pad,1)
                set_attribute("solref",pad,wp.vec2(.006,1.))
                set_attribute("geom_solimp",pad,(.96,.995,.0008,.5,2.))
        for i,label in enumerate(builder.shape_label):
            if any(part in label for part in small_parts):
                builder.shape_gap[i] = .00009
            if threaded_pair and ("/SaltBottle/" in label or "/WhiteClosure/" in label):
                builder.shape_margin[i] = 0.
                set_attribute("solref_mode", i, 1)
                set_attribute("solref", i, wp.vec2(.003, 1.))
                set_attribute("geom_solimp", i, (.995,.999,.00012,.5,2.))
        for key, value in (("eq_solref",wp.vec2(.003,1.0)),
                           ("eq_solimp",(.990,.999,.0005,.5,2.))):
            for name in names:
                for row in bank.rows[name]:
                    set_attribute(key,row,value)
    handle = manager.register_callback(configure,event=event.MODEL_INIT)
    return handle
