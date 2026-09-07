"""The last solve is retained, and dropped the moment it stops matching.

`_send_solve` computed a mesh and a result, serialised them and dropped both.
`strain_report` needs exactly `mesh.vertices`, `mesh.tets` and
`result.positions` — and `tets` never goes on the wire, so it cannot be
rebuilt from the surface faces the client received. Every analysis that
follows a solve therefore had to re-solve.

The risk in keeping one is staleness, and that is what most of this file
checks. A solve held past an edit is a deformation of a shape that no longer
exists; a strain report computed from it would pair new geometry with old
displacements and produce a plausible field on the wrong part.
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from softcad.api import ws as ws_module
from softcad.api.app import app
from softcad.api.store import SolveSnapshot


@pytest.fixture()
def project(tmp_path, monkeypatch):
    from softcad.api import routes as routes_module
    from softcad.api import store as store_module

    fresh = store_module.ProjectStore(tmp_path)
    monkeypatch.setattr(store_module, "store", fresh)
    monkeypatch.setattr(ws_module, "store", fresh)
    monkeypatch.setattr(routes_module, "store", fresh)
    client = TestClient(app)
    made = client.post("/projects", json={"name": "solve", "seed": "loaded_finger"})
    return client, made.json()["id"], fresh


def _drain_until(sock, wanted, limit=30):
    for _ in range(limit):
        msg = sock.receive_json()
        if msg.get("type") in wanted:
            return msg
    raise AssertionError(f"none of {wanted} arrived")


@pytest.mark.solve
def test_a_solve_leaves_behind_what_the_next_analysis_needs(project):
    """Specifically `mesh.tets`, which is the piece the wire cannot carry."""
    client, pid, store = project
    record = store.get(pid)
    assert record.last_solve is None          # nothing retained before a solve

    with client.websocket_connect(f"/ws/{pid}") as sock:
        sock.receive_json()
        sock.receive_json()
        sock.send_json({"type": "solve", "quality": "preview", "max_steps": 20})
        _drain_until(sock, {"solve", "error"}, limit=40)

    snap = store.get(pid).last_solve
    assert isinstance(snap, SolveSnapshot)
    assert snap.mesh.tets.shape[1] == 4
    assert snap.mesh.vertices.shape[1] == 3
    assert snap.result.positions.shape == snap.mesh.vertices.shape
    assert np.isfinite(snap.result.positions).all()
    assert snap.quality == "preview"


@pytest.mark.solve
@pytest.mark.parametrize("mutation", ["set_param", "undo", "add_node"])
def test_every_document_mutation_drops_the_retained_solve(project, mutation):
    """The invariance: no edit may leave a solve of the previous shape.

    Checked per mutation rather than once, because the failure is silent —
    a stale solve produces a plausible strain field on the wrong geometry
    rather than an error, so a missed invalidation site would never announce
    itself.
    """
    client, pid, store = project

    with client.websocket_connect(f"/ws/{pid}") as sock:
        sock.receive_json()
        sock.receive_json()

        if mutation == "undo":
            # A fresh project has no undo point, so `record.undo()` returns
            # False and the handler sends nothing at all. Make one first, or
            # the test waits forever for a reply that is never coming.
            record = store.get(pid)
            node_id = record.document.node_ids[0]
            key, value = next(iter(record.document.get_node(node_id).params.items()))
            sock.send_json({"type": "set_param", "node_id": node_id,
                            "key": key, "value": value, "commit": True})
            _drain_until(sock, {"mesh", "error"})

        sock.send_json({"type": "solve", "quality": "preview", "max_steps": 20})
        _drain_until(sock, {"solve", "error"}, limit=40)
        assert store.get(pid).last_solve is not None, "nothing was retained to drop"

        if mutation == "set_param":
            record = store.get(pid)
            node_id = record.document.node_ids[0]
            key, value = next(iter(record.document.get_node(node_id).params.items()))
            sock.send_json({"type": "set_param", "node_id": node_id,
                            "key": key, "value": value, "commit": True})
            _drain_until(sock, {"mesh", "error"})
        elif mutation == "undo":
            sock.send_json({"type": "undo"})
            _drain_until(sock, {"document", "error"})
        else:
            sock.send_json({"type": "add_node", "node_type": "Box",
                            "params": {"size": [10, 10, 10]}, "set_root": True})
            assert _drain_until(sock, {"document", "error"})["type"] == "document"

        assert store.get(pid).last_solve is None, f"{mutation} left a stale solve"


def test_the_snapshot_records_which_document_produced_it(project):
    """Freshness is checkable, not merely promised.

    Invalidation is unconditional at every mutation site, which is the
    primary defence — but a consumer that wants to be sure can compare the
    stamped document against the current one rather than trusting that every
    future mutation site remembers to call `invalidate_solve`.
    """
    from softcad.api.store import ProjectRecord
    from softcad.tree import Document
    from softcad.tree.nodes import BoxNode

    doc = Document()
    doc.add(BoxNode(params={"size": [10, 10, 10]}))
    record = ProjectRecord("id", "name", doc)

    record.last_solve = SolveSnapshot(mesh=None, result=None, quality="preview",
                                      document_json=doc.to_json())
    assert record.last_solve.document_json == record.document.to_json()

    record.document.set_param(doc.node_ids[0], "size", [20, 20, 20])
    # the stamp now disagrees, which is detectable even if nothing dropped it
    assert record.last_solve.document_json != record.document.to_json()

    record.invalidate_solve()
    assert record.last_solve is None


def test_invalidate_is_safe_to_call_when_nothing_is_retained(project):
    """It runs on every mutation, most of which follow no solve at all."""
    from softcad.api.store import ProjectRecord
    from softcad.tree import Document

    record = ProjectRecord("id", "name", Document())
    assert record.last_solve is None
    record.invalidate_solve()
    record.invalidate_solve()
    assert record.last_solve is None
