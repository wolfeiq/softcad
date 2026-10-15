"""Compact, request-local evidence about the meshes a calculation used.

This records observed tetrahedral component selection, not complete authored
geometry coverage. Unknown/manual/external mesh selections remain unknown.
The existing job executor copies context variables into its worker thread.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import copy
import weakref


_current = ContextVar("softcad_mesh_scope", default=None)


class MeshScope:
    def __init__(self):
        self._identities = {}
        self._records = []

    def observe(self, mesh):
        key = id(mesh)
        previous = self._identities.get(key)
        if previous is not None and previous() is mesh:
            return
        # Weak references avoid retaining every large mesh of a sweep. An id
        # reused after collection is a new observation, not an old mesh.
        try:
            self._identities[key] = weakref.ref(mesh)
        except TypeError:
            # Non-weakrefable third-party objects cannot be deduplicated safely.
            # Record their unknown scope without retaining the object itself.
            pass
        selection = getattr(mesh, "component_selection", None)
        self._records.append(copy.deepcopy(selection.to_dict()) if selection is not None else None)

    def to_dict(self):
        records = copy.deepcopy(self._records)
        return {
            "schema_version": 1,
            "meshes": records,
            "any_components_removed": any(record is not None and record["discarded_tet_count"] > 0
                                          for record in records),
            "unknown_mesh_count": sum(record is None for record in records),
        }


@contextmanager
def capture_mesh_scope():
    collector = MeshScope()
    token = _current.set(collector)
    try:
        yield collector
    finally:
        _current.reset(token)


def observe_mesh(mesh):
    collector = _current.get()
    if collector is not None:
        collector.observe(mesh)


def current_mesh_diagnostics():
    collector = _current.get()
    return None if collector is None else collector.to_dict()


def scope_notes(diagnostics):
    """Per-mesh disclosure; never sum different remeshes into one design."""
    if not diagnostics or not diagnostics["meshes"]:
        return []
    notes = []
    for index, selection in enumerate(diagnostics["meshes"], 1):
        prefix = f"Mesh observation {index}: "
        if selection is None:
            notes.append(prefix + "component selection was not recorded; omitted geometry is unknown.")
            continue
        discarded = selection["discarded_tet_count"]
        notes.append(
            prefix + ("COMPONENTS OMITTED. " if discarded else "")
            + f"{selection['component_count']} face-connected components observed before filtering; "
            + f"retained {selection['retained_tet_count']} of {selection['candidate_tet_count']} tetrahedra "
            + f"({selection['retained_volume_mm3']:.12g} of {selection['candidate_volume_mm3']:.12g} mm^3); "
            + f"discarded {discarded} tetrahedra ({selection['discarded_volume_mm3']:.12g} mm^3). "
            + "These are geometric mesh volumes in the rest configuration. "
            + ("Results describe the automatically retained component; whole-design qualification is withheld. "
               if discarded else "No observed tetrahedra were removed by this component filter. ")
            + "This does not establish complete authored-geometry coverage or distinguish debris from intended bodies.")
    return notes
