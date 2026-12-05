"""The boundary of a tet mesh, and which way each of its triangles faces.

A pad's coat is *computed* from the body's tets and a vertex mask rather than stored, so the triangles a renderer
rays at are the ones :func:`boundary_faces` names — and the orientation a culling consumer needs is stated beside
them, because the winding a tetrahedralisation generates is outward for only half of the four faces each tet
contributes.
"""

from __future__ import annotations

import numpy as np


def _boundary(tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns a tet mesh's boundary triangles and, beside each one, the vertex opposite the tet that owns it.

    The owning tet is what says which way a boundary face's outside is, so the two travel together: a caller that has
    only the triangles cannot tell an outward face from an inward one.

    Args:
        tets: ``(m, 4)`` tet vertex indices [-].

    Returns:
        ``(faces, opposite)``: ``(f, 3)`` triangle vertex indices [-], in the order the faces were generated, and
        ``(f,)`` the body vertex each face's own tet holds opposite it [-].
    """
    tets = np.asarray(tets, dtype=np.int64).reshape(-1, 4)
    faces = np.concatenate(
        [tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]],
        axis=0,
    )
    opposite = np.concatenate([tets[:, 3], tets[:, 2], tets[:, 1], tets[:, 0]], axis=0)
    order = np.lexsort(np.sort(faces, axis=1).T[::-1])
    sorted_faces = np.sort(faces, axis=1)[order]
    starts = np.flatnonzero(
        np.concatenate([[True], np.any(sorted_faces[1:] != sorted_faces[:-1], axis=1)])
    )
    sizes = np.diff(np.append(starts, len(sorted_faces)))
    group = np.repeat(np.arange(starts.size), sizes)
    unique = sizes[group] == 1
    return faces[order][unique], opposite[order][unique]


def boundary_faces(tets: np.ndarray) -> np.ndarray:
    """Returns the triangles of a tet mesh's boundary, in the winding of the tet that owns each one.

    **A boundary's topology, and not an oriented surface.** A triangle of a tetrahedralisation is on the boundary exactly
    when no second tet shares it, so the test is a count over the four faces of every tet — and the four are generated in
    the tet's own vertex order, which is outward for only two of them. Measured on the shipped pad, whose 232 tets are
    **all** positively oriented: the ``(0, 1, 2)`` slot contributes **68** boundary faces and the ``(0, 2, 3)`` slot
    **45**, and every one of those 113 points *into* the body, while the ``(0, 1, 3)`` slot's **38** and the
    ``(1, 2, 3)`` slot's **41** all point away from it. The closed surface they make therefore encloses nothing: its
    divergence-theorem volume is **-3325.65 mm^3** against the **8795.82 mm^3** the 232 tets add up to, and a consumer
    that culls on the winding sees over half the body from the inside (:func:`outward_faces`).

    The coat is read this way deliberately — ``sensetwin.sensors.vbts`` records the same disagreement on its 59 faces and
    flips each one to the side its lens is on — so this function states *which triangles are on the boundary* and leaves
    the orientation to the caller that needs one.

    **Not ``np.unique(..., axis=0, return_inverse=True)``.** The grouping is done by sorting the rows and comparing
    neighbours, because the inverse index that call returns is the one thing this function would need and the one thing
    its shape is not promised to be; the sort is also the only step whose cost matters, and it is the same sort.

    Args:
        tets: ``(m, 4)`` tet vertex indices [-].

    Returns:
        ``(f, 3)`` triangle vertex indices [-], in the order the faces were generated.
    """
    return _boundary(tets)[0]


def outward_faces(tets: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """Returns a tet mesh's boundary triangles wound **away from the body**, which is what a culling consumer needs.

    A face is outward exactly when its normal points away from the vertex its own tet holds opposite it, and that test
    needs the body's positions — so this is the oriented companion of :func:`boundary_faces`, whose winding is the
    owning tet's and comes out inward for two of the four generated faces. Measured on the shipped pad, the drawn body
    differs on **113 of its 192** faces, and over half of the gel was culled away with it
    (``tests/tools/test_render_video_pads.py``).

    **``vertices`` is the body the tets were meshed as, not a deformed one.** Orientation is asset state: a tet that has
    inverted under a press would flip its own faces here while its neighbours did not, which is the mixed winding this
    function exists to remove. A solver that wants the *boundary* of a deformed body has no use for it and calls
    :func:`boundary_faces`.

    Args:
        tets: ``(m, 4)`` tet vertex indices [-].
        vertices: ``(n, 3)`` the body's own vertex positions [m], in the frame the tets are stated in.

    Returns:
        ``(f, 3)`` triangle vertex indices [-], wound so that each face's normal points out of the body.
    """
    faces, opposite = _boundary(tets)
    points = np.asarray(vertices, dtype=np.float64)
    normal = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    inward = np.einsum("ij,ij->i", normal, points[opposite] - points[faces].mean(axis=1)) > 0.0
    faces = faces.copy()
    faces[inward] = faces[inward][:, [0, 2, 1]]
    return faces
