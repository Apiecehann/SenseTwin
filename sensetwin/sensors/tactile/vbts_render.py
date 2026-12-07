"""The renderer: the coat's own mesh, the ray grid cast at it once per frame, and the picture the network draws.

The half of :mod:`sensetwin.sensors.vbts` that owns the device state a pad is drawn with — the mesh refitted to
each state's vertices, the uploaded ray grid, the pose and the two output buffers — and the reads a study makes
of one: :meth:`VbtsRenderer.depth`, :meth:`VbtsRenderer.normals`, :meth:`VbtsRenderer.render` and
:meth:`VbtsRenderer.markers`. The cast it launches and the geometry it hands it live in
:mod:`sensetwin.sensors.vbts_cast`; the network it paints with lives in :mod:`sensetwin.sensors.vbts_mlp`; and the
*other* surface the same grid can be cast at — the model's own shapes, which is what a camera inside the gel sees —
is :mod:`sensetwin.sensors.vbts_scene`, which a renderer built with a ``sight`` uses instead of its coat.
"""

from __future__ import annotations

import numpy as np
import torch
import warp as wp

from sensetwin.sensors.tactile.pad import PadRig, marker_points
from sensetwin.sensors.tactile.vbts_cast import PadState, depth_to_normal, raycast_depth_kernel, vertex_normals
from sensetwin.sensors.tactile.vbts_scene import ShapesSight


class VbtsRenderer:
    """Draws one pad: casts the ray grid at its coat and colours the depth plane it gets back.

    Built once per pad from its rig and its network, and handed a :class:`PadState` per frame. It owns the ``wp.Mesh``
    over the coat — a *shape* the tracer cannot be told about, because the coat is a soft body's surface and the tracer's
    BVH is built over rigid shapes — and it refits that mesh, rather than rebuilding it, by assigning the gathered
    points back to it, which is what makes a frame cost a gather instead of a BVH build.

    Attributes:
        rig: The pad.
        grid: How it is photographed.
        mlp: The colour network.
        reference: The rest-state picture the network's answer is a residual against [-], float32 ``(h, w, 3)``.
        device: The warp device the rays are cast on.
        sight: The scene's own shapes, when this pad's rays are cast at them instead of at its coat, or ``None`` for
            the coat (:mod:`sensetwin.sensors.vbts_scene`).
    """

    def __init__(
        self,
        rig: PadRig,
        *,
        mlp: VbtsMlp | None = None,
        reference: np.ndarray | None = None,
        sight: ShapesSight | None = None,
        device: str = "cuda:0",
    ) -> None:
        """Builds the renderer, its ray grid and its coat mesh.

        The network and the reference picture are optional together, and a renderer without them still casts: the depth
        plane is the sensor's own output — Taccel returns it beside the colour — and the ray cast is the part that has to
        be right before anything is painted. :meth:`render` is what needs both.

        A renderer that is handed a ``sight`` casts at the scene's shapes and never at its own coat, so its mesh is
        built and left at rest: the object's surface is in the model's BVH and not in this renderer's, and the coat's
        vertices would only be a second answer to a question nobody asked.

        Args:
            rig: The pad.
            mlp: The colour network, already on the device's torch counterpart, or ``None`` for a depth-only renderer.
            reference: The rest-state picture, ``(height, width, 3)`` in ``[0, 1]``, or ``None`` likewise.
            sight: The scene's shapes to cast at, or ``None`` to cast at this pad's own coat.
            device: The warp device to cast on.

        Raises:
            ValueError: If exactly one of the network and the reference picture was given, or the picture is not the
                grid's shape — neither of which any later check would catch.
        """
        if (mlp is None) != (reference is None):
            raise ValueError(
                "a pad renderer is given both the colour network and the picture its answer is a residual against, or "
                "neither; one of the two on its own has nothing to add a residual to"
            )
        if reference is not None:
            reference = np.asarray(reference, dtype=np.float32)
            if reference.shape != (rig.grid.height, rig.grid.width, 3):
                raise ValueError(
                    f"a pad's reference picture is the grid's shape ({rig.grid.height}, {rig.grid.width}, 3) and this "
                    f"one is {reference.shape}"
                )
        self.rig = rig
        self.grid = rig.grid
        self.mlp = mlp
        self.reference = reference
        self.sight = sight
        self.device = wp.get_device(device)
        self._used, triangles = rig.coat_topology()
        self._triangles = np.asarray(triangles, dtype=np.int64)
        self._torch = torch.device("cpu") if mlp is None else next(mlp.parameters()).device
        if mlp is not None:
            # The encoding's denominators are the image the weights were trained at, and the reference picture *is*
            # that image — so the grid the two are read at is the one the network is told about, not its own default.
            mlp.image_height = rig.grid.height
            mlp.image_width = rig.grid.width
        origins, directions = rig.grid.rays()
        self.mesh = wp.Mesh(
            points=wp.array(rig.rest_vertices()[self._used], dtype=wp.vec3, device=self.device),
            indices=wp.array(triangles.reshape(-1), dtype=wp.int32, device=self.device),
        )
        # The grid is asset state and is uploaded once; only the pose is written per frame.
        self._origins = wp.array(origins, dtype=wp.vec3, device=self.device)
        self._directions = wp.array(directions, dtype=wp.vec3, device=self.device)
        self._rotation = wp.zeros(1, dtype=wp.mat33, device=self.device)
        self._translation = wp.zeros(1, dtype=wp.vec3, device=self.device)
        self._hit = wp.zeros(self.grid.n_pixels, dtype=wp.float32, device=self.device)
        # The coat's triangles are asset state like the grid, so they are uploaded once; only the normals at their
        # vertices change per frame, which is a gather over a few dozen points.
        self._triangles_device = wp.array(triangles.reshape(-1), dtype=wp.int32, device=self.device)
        self._vertex_normals = wp.zeros(self._used.size, dtype=wp.vec3, device=self.device)
        self._normals = wp.zeros(self.grid.n_pixels, dtype=wp.vec3, device=self.device)
        self._coordinates = torch.from_numpy(rig.grid.pixel_coordinates()).to(self._torch)
        self._reference = None if reference is None else torch.from_numpy(reference).to(self._torch)

    def pose(self, pad_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns a pad transform's rotation and translation [-], the two things a ray is turned by.

        Split out because a warp kernel takes its arguments by value and a pose therefore travels as two buffers; this
        is the host half of :meth:`depth`'s one small upload.

        Args:
            pad_frame: ``(4, 4)`` the pad's transform [-].

        Returns:
            ``(rotation, translation)``: ``(3, 3)`` float32 [-] and ``(3,)`` float32 [m].
        """
        frame = np.asarray(pad_frame, dtype=np.float32)
        return frame[:3, :3].copy(), frame[:3, 3].copy()

    def rays(self, pad_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns the ray grid turned into the world by a pad's own transform [-], ``(origins, directions)``.

        The same arithmetic :meth:`depth` does on the device, for a caller outside the render loop — a diagram of where
        the rays are, or a check against :meth:`sensetwin.sensors.pad.PadGrid.rays`. It is **not** on the per-frame path,
        because a host-side transform of 160,000 rays costs 6.87 ms (measured) and the kernel's own costs 0.05.

        Args:
            pad_frame: ``(4, 4)`` the pad's transform [-].

        Returns:
            ``(origins, directions)``, each ``(n_pixels, 3)`` float32 [m] and [-].
        """
        rotation, translation = self.pose(pad_frame)
        origins, directions = self.grid.rays()
        return (origins @ rotation.T + translation).astype(np.float32), (directions @ rotation.T).astype(np.float32)

    def _cast(self, state: PadState, world: int = 0) -> tuple[np.ndarray, wp.array | None]:
        """Casts one state's ray grid and returns both of the answers a hit carries: the plane [m] and the normal [-].

        The coat's vertices are gathered out of the state, turned into the pad's own frame, refitted to the mesh, and
        their normals are taken there (:func:`vertex_normals`); then one ray per pixel is cast, and each hit writes its
        drop and its blended normal. One cast and not two, because the two answers come off the same hit.

        **A renderer with a ``sight`` casts at the scene's shapes and answers no normal of its own**, which is the one
        branch this method has. Everything else about the two casts is the same — the grid, the lens, the pixel
        convention and the units of the plane — and the two differ in what the rays meet and therefore in what there is
        to blend a normal from: the coat is a mesh this renderer owns, so its normal is taken at that mesh's vertices,
        and the object is a shape in the model's BVH, so there is no mesh here to blend over and the plane's own reading
        is what a caller gets (:func:`depth_to_normal`, which is Taccel's own route).

        **The vertices are turned back into the pad's frame because the normal is staked there.** A state's vertices are
        *world* positions and the ray grid is the pad's own, so the normal a pixel reports has to be in the pad's frame
        for the network to read it as the sensor does. Blending commutes with a rigid transform, so doing it on the local
        vertices and doing it on the world ones and rotating after are the same normal.

        **The normal comes back on the device and the plane on the host, and that is the cost that decided it.** The
        network is a *torch* module on the same device, so it can read the normals where the kernel left them
        (``wp.to_torch``, no copy); bringing them back to numpy first cost **0.9 ms** a frame for 160,000 unit vectors
        nothing on the host wanted — a study reads the depth plane, and a caller that wants the normals asks
        (:meth:`normals`). The plane is downloaded because the packet is what a frame's own cost is stated against, and
        it is one float rather than three.

        **And the plane is the gel's deformation, not the arm's, which is a subtraction taken here.** A pad is carried
        by its frame once per **sub-step** and read after that step's sub-steps, so the whole gel stands one sub-step of
        the frame's own travel behind the frame its rays are stated in — a *rigid* offset of every vertex, and not a
        deformation of any of them. ``pad_flow`` takes that transport off the markers, off the vertices that are glued,
        because nothing integrates them and their mean is therefore the pad's rigid motion and none of the elastomer's
        (``sensetwin.sensors.tactile``). The plane is the same read of the same gel and it used to keep it, which is not
        a rounding: measured over ``tests/integration/test_tactile_pad.py``'s own approach, the transport spans
        **-0.0694 .. +0.0087 mm** on one jaw, whose normal points along the travel, and **-0.0687 .. 0.0000 mm** on the
        other, whose normal points the other way — and a plane is an *indentation*, so the negative half was silently clipped.
        The pair therefore read **0.0983 mm and 0.0000 mm** while nothing was touching either of them, which is a
        symmetric grasp drawn as two different pictures, and a grazing contact of 0.07 mm had to be read through it.
        **The span is ten times smaller than it was, and the carry is why**: one write per physics step used to move the
        gel once for a step whose ten sub-steps each re-snapshot it, so the gel stood a whole physics step of the frame's
        travel behind (**-0.71 .. +0.10 mm** and **-0.69 .. 0.00 mm**) instead of one sub-step (§14.7).

        Args:
            state: The pad's state.
            world: Which world's shapes the rays are tested against [-], read only for a sight
                (:meth:`sensetwin.sensors.vbts_scene.ShapesSight.heights`).

        Returns:
            ``(depth, normals)``: the ``(height, width)`` float32 plane [m] in ``[0, depth_clip]`` on the host, and the
            ``(n_pixels,)`` ``wp.vec3`` normals [-] in the pad's own frame, still on the cast's device — or ``None`` for
            a sight, whose normals are the plane's own and are taken where the plane is.
        """
        if self.sight is not None:
            return self.sight.heights(state.pad_frame, self.grid, self.rig.mesh.thickness, world=world), None
        points = np.asarray(state.vertices, dtype=np.float32)[self._used]
        self.mesh.points = wp.array(points, dtype=wp.vec3, device=self.device)
        rotation, translation = self.pose(state.pad_frame)
        # The pad's own rigid transport, taken the way `pad_flow` takes it: the glued vertices are written on the frame
        # and nothing integrates them, so their mean displacement *is* the transport and holds none of the elastomer's.
        # In the pad's own frame, and its ``z`` is the component the rays measure — a lateral one moves the picture's
        # markers and not its height, which is why the plane needs one number and `pad_flow` needs three.
        glued = np.asarray(self.rig.fabrication.stick)
        rest = np.asarray(self.rig.rest_vertices(), dtype=np.float64)
        local = (np.asarray(state.vertices, dtype=np.float64) - translation) @ rotation
        transport = float((local[glued].mean(axis=0) - rest[glued].mean(axis=0))[2])
        self._rotation.assign(rotation)
        self._translation.assign(translation)
        self._vertex_normals.assign(vertex_normals((points - translation) @ rotation, self._triangles))
        wp.launch(
            kernel=raycast_depth_kernel,
            dim=self.grid.n_pixels,
            inputs=[
                self.mesh.id,
                self._origins,
                self._directions,
                self._rotation,
                self._translation,
                self._triangles_device,
                self._vertex_normals,
                self._hit,
                self._normals,
            ],
            device=self.device,
        )
        travelled = self._hit.numpy().reshape(self.grid.height, self.grid.width)
        depth = np.clip(self.grid.ray_start_level - travelled - transport, 0.0, self.grid.depth_clip)
        return depth.astype(np.float32), self._normals

    def depth(self, state: PadState, world: int = 0) -> np.ndarray:
        """Returns the depth plane one state casts [m], ``(height, width)`` float32.

        The one read that costs a ray cast (see :meth:`_cast`, which also answers the normal off the same hit), and the
        signal a study reads: the coat's vertices are gathered out of the state, the mesh is refitted to them, one ray
        per pixel is cast, and the drops it returns become an indentation and are clipped.

        **The cast answers a drop and not a distance** (:func:`raycast_depth_kernel`), and at rest every ray drops
        exactly ``ray_start_level`` whatever the grid's camera is, so the plane reads zero. A ray that hits nothing
        reports :data:`RAY_MAX_DISTANCE`, whose drop is longer than the start level, so a miss is a pad at rest rather
        than a stale plate.

        **A pad carried by a moving frame reads zero too, and that is the subtraction :meth:`_cast` takes.** What the
        rays land on is the gel as the *physics* left it, and a gel glued to a jaw stands one physics step behind the
        frame its rays are stated in: a rigid offset of the whole body, which is the glue's discretisation and not the
        elastomer's shape. Left in, it is a reading of how the arm is moving — **0.103 mm** on one jaw of a symmetric
        pair and **0.000 mm** on the other, because an indentation is one-signed and the two jaws' normals are not — so
        the plane is the deformation alone, on the same reasoning that made
        :func:`sensetwin.sensors.tactile.pad_flow` take the same transport off the markers.

        **A renderer with a sight answers the object's height instead, in the same units and on the same grid.** Its
        plane is where the first shape along each ray stands in the pad's own frame, so zero means the same thing on
        both — nothing has come inside the gel here — and the two planes are read the same way; what differs is what is
        in them (§14.9).

        Args:
            state: The pad's state.
            world: Which world's shapes the rays are tested against [-], read only for a sight.

        Returns:
            The depth plane [m], float32, in ``[0, depth_clip]``.
        """
        return self._cast(state, world)[0]

    def normals(self, state: PadState, world: int = 0) -> np.ndarray:
        """Returns the normal per pixel [-], ``(height, width, 3)`` float32, in the pad's own frame.

        What the colour network is handed, and where it comes from is what separates the two casts. For the **coat** it
        is the mesh's own, blended across the triangle a ray hit, and the difference between that and
        :func:`depth_to_normal` is the point of it: this one is smooth across the mesh, so a coarse coat photographs
        smoothly, while the plane's own reading is constant over each flat triangle. For a **sight** there is no mesh
        here at all, so the plane's own reading is the only one there is.

        One cast, the same one :meth:`depth` costs, and this read is the one that pays for bringing the normals back to
        the host.

        Args:
            state: The pad's state.
            world: Which world's shapes the rays are tested against [-], read only for a sight.

        Returns:
            The normal per pixel [-], each a unit vector whose first two components are slopes in metres per metre.
        """
        depth, device_normals = self._cast(state, world)
        if device_normals is None:
            return self._plane_normals(depth).reshape(self.grid.height, self.grid.width, 3).cpu().numpy().astype(
                np.float32
            )
        return device_normals.numpy().reshape(self.grid.height, self.grid.width, 3).astype(np.float32)

    def _plane_normals(self, depth: np.ndarray) -> torch.Tensor:
        """Returns the normals a depth plane implies, ``(n_pixels, 3)`` on this renderer's torch device [-].

        The second of the two ways a normal is taken here, and the one a sight uses: a shape in the model's BVH is not a
        mesh this renderer owns, so there are no vertices to blend at and the plane's own gradient is the surface
        (:func:`depth_to_normal`).
        """
        return depth_to_normal(torch.from_numpy(depth).to(self._torch), self.grid.pixel_size).reshape(-1, 3)

    def render(self, state: PadState, world: int = 0) -> np.ndarray:
        """Returns the pad's colour image for one state: ``(height, width, 3)`` uint8.

        The forward pass is an **inference**, so it is run without autograd. That is not a detail: with the graph built,
        the same forward costs **15.6 ms** for one 400 x 400 pad against **1.9 ms** without it (measured), because a
        policy is never trained through a tactile image and the graph is pure cost.

        Args:
            state: The pad's state.
            world: Which world's shapes the rays are tested against [-], read only for a sight.

        Returns:
            The image, uint8, the same shape and dtype a camera's frame is.

        Raises:
            ValueError: If this renderer was built without a network and a reference picture, so there is no colour.
        """
        if self.mlp is None or self._reference is None:
            raise ValueError(
                "this renderer has no colour network, so it draws a depth plane and nothing else; a network and the "
                "picture its answer is a residual against are what a `render` needs"
            )
        depth, device_normals = self._cast(state, world)
        with torch.no_grad():
            normals = (
                self._plane_normals(depth)
                if device_normals is None
                else wp.to_torch(device_normals).reshape(-1, 3).to(self._torch)
            )
            answer = self.mlp(
                normals,
                self._coordinates,
                torch.from_numpy(depth).to(self._torch).reshape(-1),
            ).reshape(self.grid.height, self.grid.width, 3)
            image = self._reference + answer
            return (torch.clip(image, 0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()

    def markers(self, state: PadState) -> np.ndarray:
        """Returns the pad's marker positions [m] in the pad's own frame, which is where a marker overlay is drawn.

        Not a pixel quantity: a marker is a point on the coat, and turning it into a pixel is the same projection the
        ray grid is, stated by :meth:`sensetwin.sensors.pad.PadGrid.pixel_axes` — so it is done where a caller knows
        which grid it is drawing on rather than here.

        Args:
            state: The pad's state.

        Returns:
            ``(k, 3)`` marker positions in the pad's frame [m].
        """
        frame = np.asarray(state.pad_frame, dtype=np.float64)
        world = marker_points(
            state.vertices,
            self.rig.fabrication.marker_faces,
            self.rig.fabrication.marker_barycentric,
        )
        return ((world - frame[:3, 3]) @ frame[:3, :3]).astype(np.float64)
