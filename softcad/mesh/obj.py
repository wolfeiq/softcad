"""Geometry-only triangular OBJ with explicit, escaped provenance comments."""
from __future__ import annotations

import json
import numpy as np


def validate_mesh(mesh):
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not np.isfinite(vertices).all()):
        raise ValueError("OBJ needs nonempty finite XYZ vertices")
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.dtype.kind not in "iu" or np.any(faces < 0)
            or np.any(faces >= len(vertices))):
        raise ValueError("OBJ needs nonempty triangular faces with valid vertex indices")
    return vertices, faces


def geometry_obj(mesh, provenance):
    """Serialize coordinates without rounding tiny values to fixed-decimal zero.

    Only vertices and one-based triangular faces are emitted. Mesh names, colors,
    textures and material-library references are deliberately outside this format.
    JSON escaping keeps arbitrary provenance text inside a single comment line.
    """
    vertices, faces = validate_mesh(mesh)
    lines = ["# Softcad nominal geometry; coordinates in millimetres; Z-up",
             "# softcad_provenance " + json.dumps(provenance, sort_keys=True,
                separators=(",", ":"), ensure_ascii=True, allow_nan=False)]
    lines.extend("v " + " ".join(format(float(value), ".17g") for value in point)
                 for point in vertices)
    lines.extend("f " + " ".join(str(int(index) + 1) for index in face) for face in faces)
    return ("\n".join(lines) + "\n").encode("ascii")
