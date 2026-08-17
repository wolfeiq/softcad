"""M4 export endpoints: STL, mold halves, and volume slice stacks."""

import io
import zipfile

from fastapi.testclient import TestClient

from softcad.api.app import app


def _fresh_store(tmp_path, monkeypatch):
    from softcad.api import store as store_module

    fresh = store_module.ProjectStore(tmp_path)
    monkeypatch.setattr(store_module, "store", fresh)
    for module in ("softcad.api.routes.store", "softcad.api.ws.store", "softcad.api.export.store"):
        monkeypatch.setattr(module, fresh)
    return fresh


def _project(client, seed="graded_finger"):
    return client.post("/projects", json={"name": "t", "seed": seed}).json()["id"]


def test_stl_export_returns_a_real_mesh(tmp_path, monkeypatch):
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _project(client)

    resp = client.get(f"/export/{pid}/stl")
    assert resp.status_code == 200
    assert len(resp.content) > 1000
    assert pid in resp.headers["content-disposition"]

    import trimesh

    mesh = trimesh.load(io.BytesIO(resp.content), file_type="stl")
    assert mesh.is_watertight


def test_mold_export_ships_both_halves_and_the_undercut_report(tmp_path, monkeypatch):
    """The report travels with the files on purpose: an unmoldable geometry
    still produces perfectly valid-looking STLs, and handing those over
    silently is how a user finds out at the casting bench."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _project(client)

    resp = client.post(f"/export/{pid}/mold", json={"axis": "x", "value": 0.0, "wall": 8.0, "resolution": 48})
    assert resp.status_code == 200
    archive = zipfile.ZipFile(io.BytesIO(resp.content))
    names = archive.namelist()
    assert any(n.endswith("_core.stl") for n in names)
    assert any(n.endswith("_cavity.stl") for n in names)
    assert "undercut_report.txt" in names
    assert archive.read("undercut_report.txt").decode().strip()
    assert resp.headers["x-moldable"] in ("true", "false")


def test_undercut_endpoint_reports_moldability(tmp_path, monkeypatch):
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _project(client)

    resp = client.post(f"/export/{pid}/undercuts", json={"axis": "z", "value": 0.0})
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) >= {"fraction", "isMoldable", "summary", "worstDepth"}
    assert 0.0 <= body["fraction"] <= 1.0


def test_label_volume_carries_its_palette_and_grid_placement(tmp_path, monkeypatch):
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _project(client)

    resp = client.post(f"/export/{pid}/volume", json={"mode": "labels", "resolution": 16})
    assert resp.status_code == 200
    archive = zipfile.ZipFile(io.BytesIO(resp.content))
    slices = [n for n in archive.namelist() if n.startswith("slice_")]
    assert len(slices) > 1

    meta = archive.read("volume.txt").decode()
    # a consumer needs origin and spacing to place the grid on the machine
    assert "origin_mm" in meta and "spacing_mm" in meta
    assert "palette" in meta and "Ecoflex" in meta


def test_grayscale_export_refuses_to_guess_a_calibration(tmp_path, monkeypatch):
    """A generic dose ramp prints to the wrong stiffness on every real
    machine and the mistake only surfaces after curing, so there is no
    default curve."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _project(client)

    resp = client.post(f"/export/{pid}/volume", json={"mode": "grayscale", "resolution": 12})
    assert resp.status_code == 400
    assert "calibration" in resp.json()["detail"]

    resp = client.post(
        f"/export/{pid}/volume",
        json={
            "mode": "grayscale",
            "resolution": 12,
            "calibration_moduli": [6.9e4, 3.5e9],
            "calibration_levels": [40, 255],
        },
    )
    assert resp.status_code == 200
    assert len([n for n in zipfile.ZipFile(io.BytesIO(resp.content)).namelist() if n.startswith("slice_")]) > 1


def test_volume_export_requires_a_material(tmp_path, monkeypatch):
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _project(client, seed="gripper_finger")  # geometry only, no material

    resp = client.post(f"/export/{pid}/volume", json={"mode": "labels", "resolution": 12})
    assert resp.status_code == 400
    assert "material" in resp.json()["detail"]


def test_export_of_a_missing_project_is_a_404(tmp_path, monkeypatch):
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    assert client.get("/export/does-not-exist/stl").status_code == 404
