"""Rod UI inputs must describe an anchored, loaded, explicitly materialled part."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from softcad.api.app import app
from softcad.sim import AppliedLoad, FixedSupport, Selector
from softcad.sim.rod import RodProperties, solve_rod
from softcad.tree.document import Document
from softcad.tree.nodes import AppliedLoadNode, BoxNode, FixedSupportNode, MaterialAssignNode


def _project(tmp_path, monkeypatch, *, material=True, support_value=12.0, load_value=110.0):
    from softcad.api import store as store_module

    fresh = store_module.ProjectStore(tmp_path)
    monkeypatch.setattr(store_module, "store", fresh)
    monkeypatch.setattr("softcad.api.routes.store", fresh)
    monkeypatch.setattr("softcad.api.ws.store", fresh)
    document = Document()
    root = document.add(BoxNode(name="Rod", params={"size": [10, 10, 120], "center": [0, 0, 60]}))
    if material:
        root = document.add(MaterialAssignNode(name="Material", params={"preset": "ecoflex_00_30"},
                                               inputs=[document.get_node(root)]))
    root = document.add(FixedSupportNode(name="Clamp", params={
        "selector_kind": "half_space", "selector_params": {"axis": "z", "value": support_value, "side": "below"},
    }, inputs=[document.get_node(root)]))
    document.add(AppliedLoadNode(name="Tip load", params={
        "selector_kind": "half_space", "selector_params": {"axis": "z", "value": load_value, "side": "above"},
        "force": [0.01, 0, 0],
    }, inputs=[document.get_node(root)]))
    return fresh.create("rod applicability", document).id


def _run(pid):
    with TestClient(app).websocket_connect(f"/ws/{pid}") as socket:
        socket.receive_json()  # document
        socket.receive_json()  # display mesh
        socket.send_json({"type": "run_analysis", "kind": "rod", "request_id": "rod-check",
                          "params": {"axis": "z", "segments": 12, "max_steps": 1}})
        message = socket.receive_json()
        while message["type"] == "analysis_progress":
            message = socket.receive_json()
        return message


@pytest.mark.parametrize("kwargs, expected", [
    ({"support_value": -1000.0}, "FixedSupport selects no rod nodes"),
    ({"load_value": 1000.0}, "AppliedLoad 'Tip load' selects no rod nodes"),
])
def test_rod_empty_selectors_are_refused_over_the_wire(tmp_path, monkeypatch, kwargs, expected):
    message = _run(_project(tmp_path, monkeypatch, **kwargs))
    assert message["type"] == "error", message
    assert expected in message["message"]
    assert "centreline" in message["message"]
    assert message["request_id"] == "rod-check"


def test_rod_does_not_invent_a_material_over_the_wire(tmp_path, monkeypatch):
    pid = _project(tmp_path, monkeypatch, material=False)

    def should_not_solve(*args, **kwargs):
        raise ValueError("solver reached before missing-material refusal")

    monkeypatch.setattr("softcad.sim.rod.solve_as_rod", should_not_solve)
    message = _run(pid)
    assert message["type"] == "error", message
    assert "needs an assigned material" in message["message"]
    assert "no stiffness or density is assumed" in message["message"]
    assert message["request_id"] == "rod-check"


def test_a_valid_load_does_not_hide_another_empty_load():
    # The model has a real drive. Each declared load must still be represented,
    # rather than certifying a result after quietly dropping just one of them.
    centreline = np.column_stack([np.arange(5.0), np.zeros((5, 2))])
    properties = RodProperties.from_section(E=1e5, area_mm2=1, inertia_mm4=1, density=1000)
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "x", "value": 1.1, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "x", "value": 3.9, "side": "above"}), force=(0, 0, -0.001)),
        AppliedLoad(Selector("half_space", {"axis": "x", "value": 100, "side": "above"}), force=(0, 0, -0.001), name="Missed load"),
    ]
    with pytest.raises(ValueError, match="AppliedLoad 'Missed load' selects no rod nodes"):
        solve_rod(centreline, properties, bcs, max_steps=1)
