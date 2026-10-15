"""Authored pattern envelopes must reach the real HTTP STL export.

Both fixtures deliberately contain a complete component near the origin and
another beyond the old automatic search's first successful radius. A watertight
STL of only the first component is therefore a failure, not a usable export.
No geometry, mesh, export builder or worker is replaced in these tests.
"""

import io

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from softcad.api import batches, export, routes, store as storage, ws
from softcad.api.app import app
from softcad.tree import Document
from softcad.tree.nodes import BoxNode, CircularPatternNode, LinearPatternNode, MaterialAssignNode


@pytest.fixture
def project_store(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path / "projects")
    for module in (storage, routes, export, ws, batches):
        monkeypatch.setattr(module, "store", fresh)
    with TestClient(app) as client:
        yield client, fresh


def _export_stl(client, fresh, document):
    record = fresh.create("Separated pattern export", document)
    identity = record.revision_id
    revision = record.revision
    source_path = fresh.directory / f"{record.id}.json"
    saved = source_path.read_bytes()
    response = client.get(f"/export/{record.id}/stl", headers={
        "X-Request-ID": f"bounds-{record.id}",
        "X-Project-Revision": str(revision),
        "X-Design-Revision": identity,
    })
    assert response.status_code == 200, response.text
    assert response.headers["X-Design-Revision"] == identity
    assert response.headers["X-Project-Revision"] == str(revision)
    assert response.headers.get("X-Job-ID"), "actual export must pass through shared job admission"
    assert record.active_job is None
    assert record.revision_id == identity and record.revision == revision
    assert source_path.read_bytes() == saved, "export must not alter saved authored inputs"
    mesh = trimesh.load(io.BytesIO(response.content), file_type="stl", force="mesh", process=True)
    assert isinstance(mesh, trimesh.Trimesh)
    assert len(mesh.vertices) and len(mesh.faces)
    assert np.isfinite(mesh.vertices).all()
    assert mesh.is_watertight and mesh.is_winding_consistent
    return mesh


def _winding(mesh, point):
    """Occupancy from exported triangles, without optional rtree or the Field."""
    vertices = np.asarray(mesh.triangles, dtype=float) - np.asarray(point)
    a, b, c = vertices[:, 0], vertices[:, 1], vertices[:, 2]
    la, lb, lc = (np.linalg.norm(vertices[:, index], axis=1) for index in range(3))
    numerator = np.einsum("ij,ij->i", a, np.cross(b, c))
    denominator = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc
                   + np.einsum("ij,ij->i", b, c) * la + np.einsum("ij,ij->i", c, a) * lb)
    return float(np.sum(2 * np.arctan2(numerator, denominator)) / (4 * np.pi))


def _assert_boxes(mesh, centers, gaps):
    components = sorted(mesh.split(only_watertight=False), key=lambda part: part.bounds[:, 0].mean())
    assert len(components) == len(centers), (
        f"STL lost authored copies: expected {len(centers)} separate components at {centers}, "
        f"received {len(components)} with bounds {mesh.bounds.tolist()}"
    )
    half = np.array([3.0, 4.0, 5.0])
    for component, center in zip(components, centers):
        expected = np.array([center - half, center + half])
        assert component.is_watertight and component.is_winding_consistent
        np.testing.assert_allclose(component.bounds, expected, rtol=0, atol=0.45,
                                   err_msg="authored copy placement or dimensions changed in export")
        # Analytic box volume; the shipped grid can round edges but must retain
        # the solid, rather than emit a thin remnant or join separate copies.
        assert component.volume == pytest.approx(6 * 8 * 10, rel=0.1)
        assert abs(_winding(mesh, center)) == pytest.approx(1.0, abs=1e-4)
    np.testing.assert_allclose(mesh.bounds, [centers[0] - half, centers[-1] + half], rtol=0, atol=0.45)
    for point in gaps:
        assert _winding(mesh, point) == pytest.approx(0.0, abs=1e-4), "separate authored copies became connected material"


def test_stl_keeps_every_separated_linear_copy_through_material_assignment(project_store):
    client, fresh = project_store
    document = Document()
    box = BoxNode(name="Repeated 6 x 8 x 10 mm box", params={"size": [6, 8, 10]})
    document.add(box)
    pattern = LinearPatternNode(name="Three separated copies", params={
        "direction": [1, 0, 0], "spacing": 14, "count": 3,
    }, inputs=[box])
    document.add(pattern)
    document.add(MaterialAssignNode(params={"preset": "ecoflex_00_30"}, inputs=[pattern]))

    mesh = _export_stl(client, fresh, document)

    _assert_boxes(mesh, np.array([[0.0, 0, 0], [14.0, 0, 0], [28.0, 0, 0]]),
                  [[7.0, 0, 0], [21.0, 0, 0]])


def test_stl_keeps_distant_circular_copy_about_an_off_origin_axis(project_store):
    client, fresh = project_store
    document = Document()
    box = BoxNode(name="Source at origin", params={"size": [6, 8, 10], "center": [0, 0, 0]})
    document.add(box)
    document.add(CircularPatternNode(name="Half-turn around x=14 mm", params={
        "center": [14, 0, 0], "axis": "z", "count": 2,
    }, inputs=[box]))

    mesh = _export_stl(client, fresh, document)

    # A half-turn about (14,0,0) maps the origin to (28,0,0). The rectangular
    # box's dimensions are unchanged by 180 degrees; no kernel-derived bounds
    # or transform helper supplies these expectations.
    _assert_boxes(mesh, np.array([[0.0, 0, 0], [28.0, 0, 0]]), [[14.0, 0, 0]])
