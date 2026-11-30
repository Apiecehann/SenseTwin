# 02 Tasks - indoor office presentation

## 53. Indoor office presentation

`deps.indoor_scenery.indoor_office` adds the copied ambientCG
`IndoorEnvironmentHDRI003.exr` to a USD dome light and uses copied Wood002 maps
on a visual workbench. The panorama was selected from the existing indoor
background previews and depicts an office with desks.

The background is a panorama, not collision geometry. The task retains its real
table collision and ChargerSocket insertion geometry. A visual table mesh follows
that collision surface; robot motion does not interact with furniture in the HDRI.
No object is placed by treating a photographed desk as a physical support.

Source assets remain intact. Copies live under `assets/models/indoor-office` and
`assets/models/audio-tabletops/Wood002`; required files are checked before scene
construction. Stage rendering uses OVRTX. A rendered frame and a physically
successful expert rollout are required before demonstration collection.
