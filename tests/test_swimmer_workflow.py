"""The swimmer starter must reach all six UI analyses through the real wire."""

import pytest
from fastapi.testclient import TestClient

from softcad.api import export, routes, store as storage, ws
from softcad.api.app import app
from softcad.api.seeds import swimmer
from softcad.describe import Intent, starting_point


def test_swimmer_starter_has_an_editable_sealed_material_body():
    import numpy as np

    doc = swimmer()
    field = doc.compile()
    assert starting_point(Intent(morphology="swimmer"))[0] == "swimmer"
    assert field.material is not None
    # The middle is air, the side wall and overlapping fin root are solid.
    values = np.asarray(field(np.array([[0, 0, 0], [0, 20, 0], [-39, 0, -8]])))
    assert values[0] > 0 and values[1] < 0 and values[2] < 0
    hull = next(doc.get_node(n) for n in doc.node_ids if doc.get_node(n).name == "Hull exterior (mm)")
    doc.set_param(hull.id, "size", [90, 44, 32])
    assert float(doc.compile()(np.array([[43, 0, 0]]))[0]) < 0


@pytest.mark.parametrize("kind,resolutions,has_quantities", [
    *[(kind,[24,32],True) for kind in ("mass_properties","buoyancy","ballast_trim","waterline","cavity_load")],
    ("level_trim",[24,32],False),  # fine offset is smaller than the two-grid gap
    ("level_trim",[32,64],True),
])
def test_swimmer_analysis_is_reachable_and_exportable(kind, resolutions, has_quantities, tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path)
    for module in (storage, routes, export, ws):
        monkeypatch.setattr(module, "store", fresh)
    monkeypatch.setattr(ws, "LIVE_RESOLUTION", (16, 16, 16))
    client = TestClient(app)
    created = client.post("/projects", json={"name": "swimmer workflow", "seed": "swimmer"})
    assert created.status_code == 200
    pid = created.json()["id"]
    with client.websocket_connect(f"/ws/{pid}") as socket:
        assert socket.receive_json()["type"] == "document"
        assert socket.receive_json()["type"] == "mesh"
        socket.send_json({"type": "run_analysis", "kind": kind, "request_id": kind,
                          "params": {"water": "sea", "depth_m": 1.0, "resolutions": resolutions,
                                     "cavities_flooded": False, "up": [0, 0, 1],
                                     "target_separation_mm": 1.0}})
        result = None
        for _ in range(12):
            message = socket.receive_json()
            assert message["type"] != "error", message
            if message["type"] == "analysis":
                result = message
                break
        assert result is not None
        assert result["kind"] == result["request_id"] == kind
        assert result["revision"] == 0
        assert bool(result["quantities"]) == has_quantities
        if not has_quantities:
            assert not result['certifiable'] and 'resolution' in ' '.join(result['notes'])
        assert kind in result["retained"]
        assert result["notes"]
        for quantity in result["quantities"]:
            assert quantity["basis"]
        # Retrieval happens while the socket stays connected and immediately
        # after receiving the result: retention must precede publication.
        report = client.get(f"/export/{pid}/report.html?kind={kind}")
        assert report.status_code == 200, report.text
