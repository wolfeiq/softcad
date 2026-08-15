"""Manifold repair before STL export. Trimesh does the actual repair work —
don't hand-roll mesh repair; this is a thin, opinionated wrapper around it."""

from __future__ import annotations

import trimesh


def clean(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    mesh.merge_vertices()
    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fix_winding(mesh)
    trimesh.repair.fill_holes(mesh)
    return mesh
