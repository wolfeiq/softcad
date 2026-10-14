"""M4 export endpoints: STL, mold halves, and volume slice stacks."""

import io
import zipfile

import pytest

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


def _project_with_insert(fresh, buried: bool):
    """A project whose document actually declares a rigid inclusion.

    Built here because NO seed and no saved project in this repo declares one.
    `Document.inclusions()` returns [] for every one of them — `graded_finger`'s
    PLA base is a MaterialAssign smooth-unioned to the tip, which is a material
    contrast and not a declaration. That distinction is the feature: inferring
    an insert from stiffness is the guessing `sim/inclusion.py` refuses.

    `buried` picks which of the two cases the route has to tell apart — an
    insert enclosed by the cast volume, whose seat is an island, against one
    that breaks the surface and can be pre-seated.
    """
    from softcad.tree.document import Document
    from softcad.tree.nodes import (BoxNode, MaterialAssignNode,
                                    RigidInclusionNode, SphereNode)

    doc = Document()
    body = doc.add(SphereNode(name="Body", params={"radius": 10.0}), set_root=False)
    soft = doc.add(MaterialAssignNode(name="Soft", params={"preset": "ecoflex_00_30"},
                                      inputs=[doc.get_node(body)]), set_root=False)
    centre = (0.0, 0.0, 0.0) if buried else (0.0, 0.0, -8.0)
    insert = doc.add(BoxNode(name="Insert", params={"size": [6.0, 6.0, 6.0],
                                                    "center": list(centre)}), set_root=False)
    doc.add(RigidInclusionNode(name="Mount",
                               params={"preset": "pla", "kind": "pcb" if buried else "endcap"},
                               inputs=[doc.get_node(soft), doc.get_node(insert)]))
    return fresh.create("insert", doc).id


def test_a_declared_insert_reaches_the_mold_export(tmp_path, monkeypatch):
    """The assertion the plan exists for: a capability that stops at the API
    boundary is the bug. `two_part_mold` grew an `inclusions` argument, but the
    route compiled the document to a Field and threw the document away — so
    nothing a user could click would ever pass one.
    """
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _project_with_insert(fresh, buried=False)

    resp = client.post(f"/export/{pid}/mold",
                       json={"axis": "z", "value": 0.0, "wall": 8.0, "resolution": 48})
    assert resp.status_code == 200
    assert resp.headers["x-inserts-seated"] == "1", (
        "the route did not see the declared inclusion")
    assert resp.headers["x-seats-reachable"] == "true"

    archive = zipfile.ZipFile(io.BytesIO(resp.content))
    report = archive.read("undercut_report.txt").decode()
    assert "endcap" in report, f"the report must name the insert: {report!r}"
    assert "before the pour" in report


def test_a_buried_insert_is_reported_as_needing_a_mid_pour_placement(tmp_path, monkeypatch):
    """An insert enclosed by the cast volume leaves a seat with no path to the
    block. The STLs are valid and the mold is not wrong — the insert simply
    cannot be pre-seated, which is how an embedded PCB normally goes in.

    Reported rather than refused, following `export_mold`'s own principle that
    the danger is the silent valid-looking STL. The export must still succeed:
    refusing would forbid the case PRODUCT.md:110 names.
    """
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _project_with_insert(fresh, buried=True)

    resp = client.post(f"/export/{pid}/mold",
                       json={"axis": "z", "value": 0.0, "wall": 8.0, "resolution": 48})
    assert resp.status_code == 200, "a floating seat is reported, never refused"
    assert resp.headers["x-inserts-seated"] == "1"
    assert resp.headers["x-seats-reachable"] == "false"
    # and NOT conflated with moldability: the halves still release
    assert resp.headers["x-moldable"] == "true", (
        "a floating seat is not an undercut; telling the user their mold is "
        "unmoldable would send them to fix the wrong thing")

    report = zipfile.ZipFile(io.BytesIO(resp.content)).read("undercut_report.txt").decode()
    assert "pcb" in report
    assert "enclosed" in report and "pour" in report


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


# --- Stage 4 / Stage 9 · wall and shrinkage over HTTP -------------------------


@pytest.mark.solve
def test_the_minimum_wall_route_carries_its_own_blind_spot(tmp_path, monkeypatch):
    """`fab/wall.py` has been Python-only. It is a property of the geometry, so
    it is a route rather than an analysis -- no solve is involved.

    The caveat is not decoration. The module documents reporting 11.7 mm on a
    part containing a 0.25 mm fin: 47x thicker than reality, smooth, plausible,
    and stable across two refinements before collapsing. A bare number here
    would be exactly that failure delivered over HTTP.
    """
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _project(client, seed="gripper_finger")

    r = client.post(f"/export/{pid}/wall", json={"resolution": 48})
    assert r.status_code == 200, r.text
    body = r.json()

    assert body["minWall"] > 0
    assert body["resolvableBelow"] > 0
    assert body["ridgeSamples"] > 0
    assert "A failure here is conclusive; a pass is not" in body["caveat"]
    # no verdict was asked for, so none is offered
    assert "certifies" not in body


@pytest.mark.solve
def test_a_process_minimum_under_the_sampling_floor_cannot_certify(tmp_path, monkeypatch):
    """The second condition in `certifies`, and the one that is easy to forget.

    A check that cannot see a feature at the limit it is checking against has
    not performed the check -- it has only confirmed that it found nothing,
    which a coarse grid does very reliably. Measured here: a gripper finger at
    resolution 48 samples at 1.03 mm and so resolves nothing below 2.06 mm, and
    its thinnest found wall is 5.5 mm. Against a 2.0 mm process minimum that is
    comfortably thick and still must NOT certify, because 2.0 sits below the
    floor.

    A test that only checked `minWall > process_minimum` would pass while the
    product shipped the wrong answer.
    """
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _project(client, seed="gripper_finger")

    r = client.post(f"/export/{pid}/wall",
                    json={"resolution": 48, "process_minimum": 2.0})
    body = r.json()
    assert body["minWall"] > body["processMinimum"], "premise: the part is thick enough"
    assert body["processMinimum"] < body["resolvableBelow"], (
        "premise: the process minimum is below what this sampling can see")
    assert body["certifies"] is False, (
        "certified a process minimum finer than the grid could resolve")


def test_the_wall_route_refuses_a_resolution_that_cannot_see_a_ridge(tmp_path, monkeypatch):
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _project(client, seed="gripper_finger")

    r = client.post(f"/export/{pid}/wall", json={"resolution": 4})
    assert r.status_code == 400
    assert "medial ridge" in r.json()["detail"]


def test_the_wall_route_serializes_an_unmeasurable_location_as_null(tmp_path, monkeypatch):
    """No medial sample is a legitimate result, not invalid JSON or (0,0,0).

    Exercise the HTTP adapter with the exact sentinel report returned by the
    numerical sampler's no-ridge branch. Its geometry search is covered in
    test_wall; this regression targets strict JSON serialization of that result.
    """
    import numpy as np
    from softcad.fab.wall import MinWallReport

    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _project(client, seed="gripper_finger")
    report = MinWallReport(min_wall=float("nan"), spacing=1.0,
                           location=np.full(3, np.nan), ridge_samples=0,
                           resolution=8)
    monkeypatch.setattr("softcad.api.export.minimum_wall", lambda *args, **kwargs: report)

    response = client.post(f"/export/{pid}/wall",
                           json={"resolution": 8, "process_minimum": 2.0})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["minWall"] is None
    assert body["location"] is None, "an unmeasured location must not become the origin"
    assert body["measurable"] is False
    assert body["certifies"] is False
    assert body["ridgeSamples"] == 0
    assert body["resolvableBelow"] == 2.0
    assert body["caveat"], "unknown measurements still need the sampling limitation"


@pytest.mark.solve
def test_shrinkage_compensation_is_exportable_and_says_which_kind(tmp_path, monkeypatch):
    """Stage 9. `fab/__init__` says plainly to pass the compensated part to
    `two_part_mold` rather than the drawn one -- and until now the mold route
    was reachable from the app while the compensation was not, so there was no
    way to follow that instruction.

    **Linear against volumetric is the trap.** They differ by roughly 3x: 3%
    volumetric is about 1.01% linear. A datasheet quotes one or the other, and
    reading one as the other over-compensates by about 2% in every dimension.
    The factor rides on the response so it can be checked against the datasheet
    it came from rather than trusted.
    """
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _project(client, seed="gripper_finger")

    vol = client.post(f"/export/{pid}/shrinkage",
                      json={"shrinkage": 0.03, "kind": "volumetric", "resolution": 48})
    assert vol.status_code == 200, vol.text
    assert vol.headers["content-type"] == "model/stl"
    assert len(vol.content) > 1000
    assert vol.headers["x-shrinkage-kind"] == "volumetric"

    lin = client.post(f"/export/{pid}/shrinkage",
                      json={"shrinkage": 0.03, "kind": "linear", "resolution": 48})
    assert lin.status_code == 200

    volumetric_linear = float(vol.headers["x-linear-shrinkage"])
    linear_linear = float(lin.headers["x-linear-shrinkage"])
    # the same 3% means very different things, and the headers must show it
    assert linear_linear == pytest.approx(0.03)
    assert volumetric_linear == pytest.approx(0.03 / 3, rel=0.05)
    assert float(vol.headers["x-scale-factor"]) < float(lin.headers["x-scale-factor"])


def test_shrinkage_refuses_a_kind_it_does_not_know(tmp_path, monkeypatch):
    """Defaulting an unknown kind to one of the two would silently pick a
    compensation 3x off, and the STL would look entirely correct."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _project(client, seed="gripper_finger")

    r = client.post(f"/export/{pid}/shrinkage",
                    json={"shrinkage": 0.03, "kind": "areal", "resolution": 32})
    assert r.status_code == 400
