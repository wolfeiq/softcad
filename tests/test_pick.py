"""Click-to-select: which feature a picked point belongs to.

The resolution is kernel-side — it compares the leaf geometry fields, which
the browser does not have — so this is one point in, one node id out. The
check that matters is that the HTTP path and the kernel function never
disagree: if they did, the boundary condition the user sees selected and the
one the solver applies would be different features.
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from softcad.api.app import app
from softcad.sim.tetmesh import tetrahedralize
from softcad.tree import Document
from softcad.tree.nodes import BoxNode, SmoothUnionNode
from softcad.tree.provenance import nearest_source


@pytest.fixture()
def project(tmp_path, monkeypatch):
    from softcad.api import routes as routes_module
    from softcad.api import store as store_module

    fresh = store_module.ProjectStore(tmp_path)
    monkeypatch.setattr(store_module, "store", fresh)
    monkeypatch.setattr(routes_module, "store", fresh)

    doc = Document()
    a = doc.add(BoxNode(params={"size": [20, 20, 20], "center": [-8, 0, 0]}), set_root=False)
    b = doc.add(BoxNode(params={"size": [20, 20, 20], "center": [8, 0, 0]}), set_root=False)
    doc.add(SmoothUnionNode(params={"k": 2.0}, inputs=[doc.get_node(a), doc.get_node(b)]))
    record = fresh.create("pick", doc)
    return TestClient(app), record.id, doc, a, b


def test_the_http_pick_agrees_with_the_kernel_everywhere(project):
    """A disagreement would mean the selection shown and the selection solved
    are different features, which nothing downstream would notice."""
    client, pid, doc, _, _ = project
    points = tetrahedralize(doc.compile(), resolution=10).vertices[::37]
    assert len(points) > 5, "too few sample points to be a check"

    for point in points:
        got = client.post(f"/projects/{pid}/pick",
                          json={"point": [float(x) for x in point]}).json()
        assert got["node_id"] == nearest_source(doc, np.asarray([point]))[0]


def test_a_pick_names_the_box_it_landed_in(project):
    client, pid, _, a, b = project
    assert client.post(f"/projects/{pid}/pick", json={"point": [-8.0, 0, 0]}).json()["node_id"] == a
    assert client.post(f"/projects/{pid}/pick", json={"point": [8.0, 0, 0]}).json()["node_id"] == b


def test_a_miss_is_reported_rather_than_refused(project):
    """A ray that misses still produces a point, and the nearest-surface
    fallback answers confidently about it.

    Reported rather than refused because the query is legitimate — the caller
    knows whether it was a hit. The client ignores `inside: false`, which is
    what stops a click on empty space silently re-anchoring a boundary
    condition to whichever feature happened to be closest.
    """
    client, pid, _, _, _ = project
    far = client.post(f"/projects/{pid}/pick", json={"point": [0.0, 0.0, 60.0]}).json()
    assert far["inside"] is False
    assert far["node_id"], "it still names the nearest feature"

    hit = client.post(f"/projects/{pid}/pick", json={"point": [-8.0, 0, 0]}).json()
    assert hit["inside"] is True


def test_a_malformed_point_is_refused(project):
    client, pid, _, _, _ = project
    assert client.post(f"/projects/{pid}/pick", json={"point": [1.0, 2.0]}).status_code == 400


def test_picking_an_empty_document_is_refused(tmp_path, monkeypatch):
    from softcad.api import routes as routes_module
    from softcad.api import store as store_module

    fresh = store_module.ProjectStore(tmp_path)
    monkeypatch.setattr(store_module, "store", fresh)
    monkeypatch.setattr(routes_module, "store", fresh)
    record = fresh.create("empty", Document())

    response = TestClient(app).post(f"/projects/{record.id}/pick", json={"point": [0.0, 0, 0]})
    assert response.status_code == 409
    assert "nothing to pick" in response.json()["detail"]


def test_the_client_only_arms_picking_for_a_provenance_selector():
    """A stray click must not re-anchor whatever node is highlighted.

    That would be an edit the user did not ask for and cannot see they made —
    the boundary condition would simply start holding a different feature.
    """
    from pathlib import Path

    viewport = Path(__file__).resolve().parents[1] / "frontend" / "src" / "components" / "Viewport.tsx"
    if not viewport.exists():
        pytest.skip("frontend not present")
    text = viewport.read_text(encoding="utf-8")
    assert "selector_kind" in text and "'provenance'" in text
    assert "if (!picking" in text, "the click handler is not gated"


def test_the_client_ignores_a_miss():
    import re
    from pathlib import Path

    store_ts = Path(__file__).resolve().parents[1] / "frontend" / "src" / "store.ts"
    if not store_ts.exists():
        pytest.skip("frontend not present")
    # anchor on the implementation, not the interface declaration — the
    # declaration is immediately followed by `cancelAnalysis`, so splitting
    # on the first occurrence yields a one-line slice that proves nothing
    body = (store_ts.read_text(encoding="utf-8")
            .split("pickFeatureInto: (bcNodeId, point) =>")[1]
            .split("cancelAnalysis:")[0])
    assert "pickFeature(pid, point, revisionId)" in body, "the wrong slice was taken"
    assert "hit.revision_id !== revisionId" in body, "modern picks must match their requested design"
    # The miss guard may share its condition with stale-response guards.
    # The real store's miss AND hit behavior is checked by store.check.mjs.
    guard = re.search(r"if\s*\([^\n]*!hit\.inside[^\n]*\)\s*return\b", body)
    assert guard, "a missed point must return before changing the selector"
    assert guard.start() < body.index("get().setParam(")
