"""Material-specific workpiece finishes for the audio gallery (tasks §22)."""

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
from sensetwin.assets.cache import cache_root
from sensetwin.sim.deps.audio_tap_assets import material, require_maps
from sensetwin.sim.deps.stage_decor import _material
from sensetwin.sim.deps.stage_audio_geometry import box_surface, fastener, vessel_shell, sphere_mark

SOFT = {'wipe', 'sheet_rub', 'sheet_fold', 'sheet_crumple', 'sheet_drag',
        'soft_compress', 'soft_stretch', 'soft_twist', 'latch', 'peel', 'tear'}
CONTENTS = {'pour', 'fill', 'stir', 'slosh', 'shake', 'granular_pour'}


def clear_glass(stage, path):
    """Solid optical glass for the existing closed vessel-wall mesh."""
    mat = _material(stage, path, (1., 1., 1.), .035, 0.)
    preview = UsdShade.Shader.Get(stage, path + '/Surface')
    preview.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(.08)
    preview.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(1.45)
    shader = UsdShade.Shader.Define(stage, path + '/Glass')
    shader.SetSourceAsset(Sdf.AssetPath('OmniGlass.mdl'), 'mdl')
    shader.SetSourceAssetSubIdentifier('OmniGlass', 'mdl')
    shader.CreateInput('glass_color', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.))
    shader.CreateInput('glass_ior', Sdf.ValueTypeNames.Float).Set(1.45)
    shader.CreateInput('frosting_roughness', Sdf.ValueTypeNames.Float).Set(.035)
    shader.CreateInput('thin_walled', Sdf.ValueTypeNames.Bool).Set(False)
    output = shader.CreateOutput('out', Sdf.ValueTypeNames.Token)
    for terminal in ('surface', 'volume', 'displacement'):
        mat.CreateOutput('mdl:' + terminal, Sdf.ValueTypeNames.Token).ConnectToSource(output)
    return mat


def materials(stage, root):
    result = {}
    for name in ('Wood001', 'Metal027'):
        result[name] = material(stage, root + '/' + name, name)
        for prim in Usd.PrimRange(result[name].GetPrim()):
            attr = prim.GetAttribute('inputs:file')
            if attr and attr.Get():
                filename = attr.Get().path.split('/')[-1]
                attr.Set(Sdf.AssetPath(str(cache_root() / 'models/audio-materials' / filename)))
    for name, colour, roughness, metallic in (
        ('Graphite', (.055, .070, .082), .48, .25),
        ('Steel', (.43, .48, .52), .27, .85),
        ('Brass', (.62, .38, .07), .30, .85),
        ('Enamel', (.72, .78, .76), .24, .08),
        ('Rubber', (.07, .16, .21), .76, 0),
        ('Red', (.65, .045, .025), .34, 0),
        ('Ivory', (.82, .78, .63), .62, 0),
        ('Amber', (.66, .28, .045), .40, 0),
    ):
        result[name] = _material(stage, root + '/' + name, colour, roughness, metallic)
    return result


def finish_for(path, interaction):
    """Explicit material roles; the arm and room never enter this dispatch."""
    p = path.lower()
    if '/audiobead_' in p:
        return 'Amber'
    if '/audiospecimen/' in p:
        if interaction in ('slide', 'spin', 'stir'):
            return 'Wood001'
        if interaction == 'bounce':
            return 'Rubber'
        return 'Metal027'
    if '/audiosupport/' in p:
        if interaction in SOFT:
            return 'Graphite'
        if interaction in ('roll', 'roll_ramp', 'bounce'):
            return 'Wood001'
        return 'Metal027'
    if '/hinge/' in p and p.endswith('/door'):
        return 'Wood001'
    if '/drawer/cabinet/' in p:
        return 'Graphite'
    if '/drawer/tray/' in p and not any(s in p for s in ('handle', 'mount')):
        return 'Steel'
    if '/button/' in p:
        return 'Red' if '/cap' in p else 'Graphite' if '/housing' in p else 'Steel'
    if '/board/' in p:
        return 'Wood001'
    if '/leg_' in p:
        if '/factory_nut_' in p and p.endswith('/visuals'):
            return 'Brass'
        return 'Metal027' if 'thread' in p or 'screw' in p else 'Wood001'
    return 'Steel'


def decorate_stage(stage, root, interaction):
    """USD-only decoration after physics build; useful independently in tests."""
    mats = materials(stage, root + '/Scenery/WorkpieceMaterials')
    if interaction in ('shake', 'granular_pour'):
        mats['Glass'] = clear_glass(stage, root + '/Scenery/WorkpieceMaterials/Glass')
        stage.GetPrimAtPath('/World').CreateAttribute(
            'osl:rtx:transmissionBounces', Sdf.ValueTypeNames.Int).Set(12)
    prefixes = ('AudioSpecimen', 'AudioSupport', 'AudioBead_', 'AudioRidge_',
                'SheetClamp_', 'Latch_', 'Funnel_', 'ButtonFixture', 'Button',
                'Drawer', 'Hinge', 'Board', 'KnifeRest_', 'Leg_')
    targets = [p for p in stage.GetPrimAtPath(root).GetChildren()
               if any(p.GetName().startswith(n) for n in prefixes)]
    for body in targets:
        body_path = str(body.GetPath())
        if interaction in CONTENTS and body.GetName() in ('AudioSpecimen', 'AudioSupport'):
            is_source = body.GetName() == 'AudioSpecimen'
            if is_source and interaction == 'stir':
                pass
            else:
                role = 'Glass' if interaction in ('shake', 'granular_pour') else (
                    'Enamel' if is_source else 'Steel')
                vessel_shell(stage, body_path, .028 if is_source else .093,
                             mats[role], mats['Steel'])
                continue
        # Freeze traversal before adding siblings, and retain authored colliders.
        for prim in list(Usd.PrimRange(body)):
            if not prim.IsA(UsdGeom.Gprim) or prim.GetTypeName() not in ('Cube', 'Mesh', 'Sphere', 'Cylinder'):
                continue
            imageable = UsdGeom.Imageable(prim)
            if imageable.ComputeVisibility() == 'invisible' or imageable.ComputePurpose() in ('guide', 'proxy'):
                continue
            role = finish_for(str(prim.GetPath()), interaction)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mats[role])
            box_surface(prim, mats[role], role)
            if prim.IsA(UsdGeom.Sphere) and body.GetName() == 'AudioSpecimen':
                sphere_mark(stage, prim, mats['Ivory'])
    # Fasteners sit on the original support's top, following its rigid pose.
    support = stage.GetPrimAtPath(root + '/AudioSupport')
    if support and interaction not in CONTENTS:
        cfg = {'roll': (.36, .44, .01), 'roll_ramp': (.22, .30, .012)}
        size = cfg.get(interaction, (.36, .52 if interaction in
                      ('sheet_fold', 'sheet_drag', 'soft_stretch', 'soft_twist', 'peel', 'tear') else .36, .02)
                      if interaction in SOFT else (.28, .28, .02))
        for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
            fastener(stage, str(support.GetPath()) + f'/FinishScrew_{i}',
                     (sx*(size[0]/2-.012), sy*(size[1]/2-.012), size[2]/2+.00065),
                     mats['Steel'], mats['Graphite'])
    mechanism_details(stage, root, interaction, mats)
    return targets


def mechanism_details(stage, root, interaction, mats):
    from sensetwin.sim.deps.stage_furniture import _cylinder
    from sensetwin.sim.deps.audio_tap_assets import surface_mesh
    from sensetwin.envs.audio_physical.tap_geometry import bevelled_box
    if interaction == 'roll_ramp':
        # The kinematic ramp is fixed to the bench; these feet show that fixture.
        import math
        base = root + '/Scenery/RampStand'
        UsdGeom.Xform.Define(stage, base)
        for i, (x, y) in enumerate(((-.085, -.12), (.085, -.12), (-.085, .12), (.085, .12))):
            height = .065 - y * math.sin(math.radians(20)) - .006 * math.cos(math.radians(20))
            leg = _cylinder(stage, base + f'/Leg_{i}', .006, height, segments=24)
            leg.AddTranslateOp().Set(Gf.Vec3d(.5+x, .08+y*math.cos(math.radians(20)), height/2))
            UsdShade.MaterialBindingAPI.Apply(leg.GetPrim()).Bind(mats['Graphite'])
    elif interaction == 'fill':
        # Posts clear the 192 mm receiver and meet the fixed outlet's rim.
        base = root + '/Scenery/FillStand'
        UsdGeom.Xform.Define(stage, base)
        for i, (x, y) in enumerate(((.397, -.003), (.603, -.003), (.397, .203), (.603, .203))):
            for part, radius, height, z, role in (
                ('Post', .005, .241, .1205, 'Graphite'),
                ('Foot', .009, .004, .002, 'Graphite'),
                ('Collar', .010, .010, .246, 'Steel'),
            ):
                leg = _cylinder(stage, base + f'/{part}_{i}', radius, height, segments=24)
                leg.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
                UsdShade.MaterialBindingAPI.Apply(leg.GetPrim()).Bind(mats[role])
    elif interaction == 'hinge':
        base = root + '/Hinge/base'
        for i, z in enumerate((.015, .060, .105)):
            pin = _cylinder(stage, base + f'/HingeCollar_{i}', .0055, .012, segments=32)
            pin.AddTranslateOp().Set(Gf.Vec3d(0, 0, z))
            UsdShade.MaterialBindingAPI.Apply(pin.GetPrim()).Bind(mats['Steel'])
    elif interaction == 'drawer':
        base = root + '/Drawer/cabinet'
        for i, y in enumerate((-.091, .091)):
            rail = surface_mesh(stage, base + f'/GuideFinish_{i}',
                                bevelled_box((.22, .003, .004), .0003), 'Metal027')
            rail.AddTranslateOp().Set(Gf.Vec3d(.10, y, .012))
            UsdShade.MaterialBindingAPI.Apply(rail.GetPrim()).Bind(mats['Steel'])
        for i, (x, y) in enumerate(((.0, -.11), (.2, -.11), (.0, .11), (.2, .11))):
            fastener(stage, base + f'/CabinetScrew_{i}', (x, y, .11565), mats['Steel'], mats['Graphite'])
    elif interaction == 'button':
        for i, (x, y) in enumerate(((-.043, -.043), (.043, -.043), (-.043, .043), (.043, .043))):
            fastener(stage, root + f'/Button/base/HousingScrew_{i}',
                     (x, y, .04065), mats['Steel'], mats['Graphite'])
    elif interaction == 'latch':
        for i, x in enumerate((-.020, .020)):
            fastener(stage, root + f'/Latch_clamp/ClampScrew_{i}',
                     (x, 0, .02365), mats['Steel'], mats['Graphite'])


def refine_workpiece(env):
    from isaaclab.sim.utils import get_current_stage
    from sensetwin.sim.deps.stage_tap import _area, light_workpiece
    require_maps()
    interaction = getattr(env.cfg, 'interaction', '')
    if not interaction:
        interaction = {'OSL-DrawerCycle-Warp-v0': 'drawer', 'OSL-AudioHinge-Warp-v0': 'hinge',
                       'OSL-SpringButton-Warp-v0': 'button', 'OSL-ThreadCycle-Warp-v0': 'screw',
                       'OSL-SliceFruit-Warp-v0': 'cut'}[env.cfg.meta.task_id]
    stage = get_current_stage()
    for world in range(env.num_envs):
        decorate_stage(stage, f'/World/envs/env_{world}', interaction)
        if any(view.kind == 'camera' and view.name == 'contents' and view.bind == 'AudioSpecimen'
               for view in env.cfg.sensors.entries):
            _area(stage, f'/World/envs/env_{world}/AudioSpecimen/ContentsInspection',
                  (0, 0, .038), (0, 0, -.03), (.025, .025), 1200., (1., 1., 1.))
    light_workpiece(env)
