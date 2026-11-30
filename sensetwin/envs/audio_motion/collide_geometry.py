"""Matched chamfered blocks for released collision (tasks section 20)."""

from sensetwin.envs.audio_physical.tap_geometry import bevelled_box, mass_properties

BLOCKS = {
    "specimen": dict(size=(0.06, 0.06, 0.04), density=2700.0, surface="Metal027", name="MetalBlock"),
    "support": dict(size=(0.05, 0.05, 0.04), density=650.0, surface="Wood001", name="WoodBlock"),
}


def block_geometry(name):
    values = BLOCKS[name]
    mesh = bevelled_box(values["size"], 0.001)
    return mesh, mass_properties(*mesh, values["density"])
