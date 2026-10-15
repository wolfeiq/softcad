"""Centered shell authoring: analytical field samples and lightweight wire paths.

No tetrahedralization, surface extraction or structural solve runs here. Export
tests replace surface extraction while checking the actual compiled input field.
"""

import json
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fastapi.testclient import TestClient

import softcad as sc
from softcad.api import export, routes, store as storage, ws
from softcad.api.app import app
from softcad.materials import field as materials
from softcad.materials.model import preset
from softcad.tree import Document
from softcad.tree.nodes import (BooleanNode, BoxNode, FixedSupportNode, MaterialAssignNode,
                                MaterialGradientNode, ShellNode, SphereNode)
from softcad.tree.provenance import geometry_nodes, nearest_source, provenance_mask


def sphere_document(thickness=2):
    document = Document()
    source = SphereNode(id="source", name="Original sphere", params={"radius": 10})
    document.add(source)
    shell = ShellNode(id="shell", name="Centered wall", params={"thickness": thickness}, inputs=[source])
    document.add(shell)
    return document, source, shell


def test_sphere_shell_has_independent_inner_outer_surfaces_and_can_lose_its_cavity():
    document, _, shell = sphere_document()
    points = np.array([[9, 0, 0], [11, 0, 0], [10, 0, 0], [0, 0, 0], [12, 0, 0]])
    np.testing.assert_allclose(document.compile()(points), [0, 0, -1, 9, 1], atol=1e-6)
    document.set_param(shell.id, "thickness", 24)
    assert float(document.compile()([0, 0, 0])) == pytest.approx(-2)
    assert float(document.compile()([22, 0, 0])) == pytest.approx(0)


def test_box_shell_preserves_centered_face_offsets_and_rounded_outer_corners():
    document = Document()
    box = BoxNode(params={"size": [20, 20, 20]})
    document.add(box)
    document.add(ShellNode(params={"thickness": 2}, inputs=[box]))
    corner = 10 + 1 / math.sqrt(3)
    points = np.array([[9, 0, 0], [11, 0, 0], [10, 0, 0], [0, 0, 0],
                       [corner, corner, corner], [11, 11, 11]])
    np.testing.assert_allclose(document.compile()(points), [0, 0, -1, 9, 0, math.sqrt(3) - 1], atol=2e-6)
    assert document.compile(box.id).hydrostatic_model is not None
    assert document.compile().hydrostatic_model is None


def test_rescaled_implicit_field_does_not_promise_nominal_metric_wall_thickness():
    field = sc.Field(lambda p: 2 * (jnp.linalg.norm(p, axis=-1) - 10))
    shell = sc.shell(field, 2)
    # Analytically |2(r-10)|=1 at r=9.5 and 10.5: a 1 mm radial wall,
    # despite the requested nominal field-band width of 2.
    points = [[9.5, 0, 0], [10.5, 0, 0], [9, 0, 0], [11, 0, 0]]
    np.testing.assert_allclose(shell(points), [0, 0, 1, 1], atol=1e-6)


def test_shell_preserves_spatial_material_in_source_world_coordinates_and_core_gradients():
    material = materials.gradient(preset("ecoflex_00_30"), preset("dragon_skin_10"),
                                  start=-12, end=12, axis="x", mixing="reuss")
    source = sc.sphere(10).with_material(material)
    shell = source.shell(2)
    points = np.array([[-10, 0, 0], [9, 0, 0], [10, 0, 0], [11, 0, 0]])
    assert shell.material is source.material
    assert shell.material.mixing == "reuss"
    np.testing.assert_allclose(shell.material.weights(points), source.material.weights(points))
    assert not np.allclose(shell.material.weights(points)[0], shell.material.weights(points)[-1])
    derivative = jax.grad(lambda thickness: sc.shell(source, thickness)([10, 0, 0]))(2.0)
    assert float(derivative) == pytest.approx(-0.5)


def test_upstream_and_shell_edits_recompile_dependants_but_keep_unrelated_cache():
    document, source, shell = sphere_document()
    material = MaterialAssignNode(id="material", params={"preset": "ecoflex_00_30"}, inputs=[shell])
    document.add(material)
    unused = BoxNode(id="unused", params={"size": [1, 2, 3]})
    document.add(unused, set_root=False)
    old = document.compile()
    unrelated = document.compile(unused.id)
    document.set_param(source.id, "radius", 12)
    changed = document.compile()
    assert changed is not old
    assert float(changed([11, 0, 0])) == pytest.approx(0)
    assert float(changed([13, 0, 0])) == pytest.approx(0)
    document.set_param(shell.id, "thickness", 4)
    assert float(document.compile()([10, 0, 0])) == pytest.approx(0)
    assert document.compile(unused.id) is unrelated
    assert document.compile().material is not None


INVALID_THICKNESSES = [None, False, True, 0, -2, float("nan"), float("inf"), -float("inf"),
                       "2", [], 10 ** 400, 1e300, 1e-300]


@pytest.mark.parametrize("thickness", INVALID_THICKNESSES)
def test_invalid_shell_parameters_are_rejected_before_document_changes(thickness):
    document, source, shell = sphere_document()
    before, cached = document.to_json(), document.compile()
    with pytest.raises(ValueError, match="Shell"):
        document.set_param(shell.id, "thickness", thickness)
    assert document.to_json() == before
    assert document.compile() is cached
    candidate = ShellNode(params={"thickness": thickness}, inputs=[source])
    with pytest.raises(ValueError, match="Shell"):
        document.add(candidate)
    assert candidate.id not in document.node_ids
    assert document.to_json() == before


@pytest.mark.parametrize("count", [0, 2])
def test_shell_requires_one_source_before_add_compile_or_reload(count):
    document = Document()
    source = BoxNode(id="body", params={"size": [20, 20, 20]})
    document.add(source)
    invalid = ShellNode(params={"thickness": 2}, inputs=[source] * count)
    with pytest.raises(ValueError, match="exactly one geometry input"):
        document.add(invalid)
    with pytest.raises(ValueError, match="exactly one geometry input"):
        invalid.compile([document.compile(source.id)] * count)
    source_json = json.loads(document.to_json())
    source_json["nodes"].append(invalid.to_dict())
    source_json["order"].append(invalid.id)
    source_json["root"] = invalid.id
    with pytest.raises(ValueError, match="exactly one geometry input"):
        Document.from_json(json.dumps(source_json))


def test_shell_document_roundtrip_keeps_authored_values_material_and_source_ids():
    document, source, shell = sphere_document(3.25)
    shell.params["authored_note"] = "Do not silently discard parameters"
    original = document.to_json()
    restored = Document.from_json(original)
    assert json.loads(restored.to_json()) == json.loads(original)
    assert restored.get_node(shell.id).inputs[0].id == source.id
    assert restored.get_node(shell.id).name == "Centered wall"
    np.testing.assert_allclose(restored.compile()([[8.375, 0, 0], [11.625, 0, 0]]), 0, atol=1e-6)


def test_direct_node_compile_refuses_invalid_mutated_thickness():
    document, source, shell = sphere_document()
    shell.params["thickness"] = -2  # A Python caller can bypass Document.set_param.
    with pytest.raises(ValueError, match="finite positive"):
        shell.compile([document.compile(source.id)])


def test_explicit_boundary_branch_and_captured_default_keep_their_source_after_root_change():
    document, source, shell = sphere_document()
    support = FixedSupportNode(params={"selector_kind": "provenance", "selector_params": {"node_id": source.id}},
                               inputs=[shell])
    document.add(support)
    captured = document.boundary_conditions()[0].selector
    inactive = SphereNode(id="different", params={"radius": 20})
    document.add(inactive)  # A different branch is now the visible root.
    assert list(geometry_nodes(document)) == [inactive.id]
    assert list(geometry_nodes(document, root_id=support.id)) == [source.id]
    assert document.boundary_conditions() == []
    explicit = document.boundary_conditions(support.id)[0].selector
    for selector in (captured, explicit):
        assert selector.context_root_id == support.id
        assert selector.mask(np.array([[9, 0, 0], [11, 0, 0]])).tolist() == [True, True]
        assert selector.to_dict() == {"kind": "provenance", "params": {"node_id": source.id}}
    assert document.root_id == inactive.id
    assert geometry_nodes(Document()) == {}


def test_shell_provenance_keeps_reachable_composite_leaves_and_refuses_inactive_sources():
    document = Document()
    a = SphereNode(id="a", params={"radius": 10, "center": [-8, 0, 0]})
    b = SphereNode(id="b", params={"radius": 10, "center": [8, 0, 0]})
    inactive = SphereNode(id="inactive", params={"radius": 100})
    for node in (a, inactive, b):
        document.add(node, set_root=False)
    union = BooleanNode(params={"op": "union"}, inputs=[a, b])
    document.add(union)
    shell = ShellNode(params={"thickness": 2}, inputs=[union])
    document.add(shell)
    support = FixedSupportNode(params={"selector_kind": "provenance", "selector_params": {"node_id": a.id}},
                               inputs=[shell])
    document.add(support)
    assert list(geometry_nodes(document)) == ["a", "b"]
    points = [[-19, 0, 0], [-17, 0, 0], [17, 0, 0], [19, 0, 0]]
    assert list(nearest_source(document, points)) == ["a", "a", "b", "b"]
    assert list(provenance_mask(document, "a", points)) == [True, True, False, False]
    for identity in (inactive.id, shell.id, "missing"):
        with pytest.raises(ValueError, match="active shape"):
            provenance_mask(document, identity, points)


@pytest.fixture
def project(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path / "projects")
    for module in (storage, routes, export, ws):
        monkeypatch.setattr(module, "store", fresh)
    document = Document()
    source = SphereNode(id="source", params={"radius": 10})
    document.add(source)
    graded = MaterialGradientNode(id="graded", params={"from_preset": "ecoflex_00_30",
                                 "to_preset": "dragon_skin_10", "start": -12, "end": 12,
                                 "axis": "x", "mixing": "reuss"}, inputs=[source])
    document.add(graded)
    document.add(SphereNode(id="unused", params={"radius": 20}), set_root=False)
    record = fresh.create("shell fixture", document)

    async def mesh(socket, record):
        # Exercise field compilation and regeneration, without extracting a mesh.
        samples = np.asarray(record.document.compile()([[0, 0, 0], [9, 0, 0], [10, 0, 0], [11, 0, 0]])).tolist()
        await socket.send_json({"type": "mesh", "vertices": [], "faces": [], "stiffness": [], "samples": samples})

    monkeypatch.setattr(ws, "_send_mesh", mesh)
    monkeypatch.setattr(ws, "_node_notes", lambda record: {})
    with TestClient(app) as client:
        yield client, record, fresh


def receive(socket, kind):
    for _ in range(40):
        message = socket.receive_json()
        if message["type"] == kind:
            return message
        if kind == "error":
            assert message["type"] not in {"document", "mesh"}, message
        assert message["type"] != "error", message
    raise AssertionError(f"no {kind} reply")


def reply(socket):
    document, mesh = receive(socket, "document"), receive(socket, "mesh")
    assert document["revision_id"] == mesh["revision_id"]
    return document, mesh


def command(socket, record, kind, **values):
    socket.send_json({"type": kind, "request_id": kind,
                      "expected_variant_activation_id": record.variant_activation_id, **values})
    return reply(socket)


def add_shell(socket, record, thickness=2):
    document, mesh = command(socket, record, "add_node", node_type="Shell", name="My wall",
                            params={"thickness": thickness}, input_ids=["graded"])
    return document["root"], mesh


def test_actual_ws_shell_edits_undo_checkpoints_variants_and_restart_keep_inputs(project):
    client, record, fresh = project
    main = record.active_variant_id
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        identity, mesh = add_shell(socket, record)
        assert mesh["samples"] == pytest.approx([9, 0, -1, 0])
        checkpoint = fresh.save_revision(record.id, "Shell two", record.revision_id)
        command(socket, record, "set_param", node_id=identity, key="thickness", value=4)
        _, undone = command(socket, record, "undo")
        assert undone["samples"] == pytest.approx([9, 0, -1, 0])
        command(socket, record, "redo")
        assert record.document.get_node(identity).params["thickness"] == 4
        command(socket, record, "create_variant", name="Thicker wall", source="current", expected_revision_id=record.revision_id)
        other = record.active_variant_id
        command(socket, record, "set_param", node_id=identity, key="thickness", value=6)
        target = fresh.list_variants(record.id)["variants"][0]
        command(socket, record, "switch_variant", variant_id=main, expected_revision_id=record.revision_id,
                expected_target_revision_id=target["head_revision_id"])
        assert record.document.get_node(identity).params["thickness"] == 4
        command(socket, record, "restore_revision", revision_id=checkpoint["id"], expected_revision_id=record.revision_id)
        assert record.document.get_node(identity).params["thickness"] == 2
        command(socket, record, "undo")
        assert record.document.get_node(identity).params["thickness"] == 4
    reopened = storage.ProjectStore(fresh.directory).get(record.id)
    assert reopened.document.to_json() == record.document.to_json()
    assert reopened.document.get_node(identity).inputs[0].id == "graded"
    assert reopened.document.compile().material.mixing == "reuss"
    sibling = next(item for item in reopened.variants if item.id == other)
    assert Document.from_json(sibling.document_json).get_node(identity).params["thickness"] == 6
    assert len(reopened.named_revisions) == 2


@pytest.mark.parametrize("operation", ["add", "edit"])
@pytest.mark.parametrize("invalid", [False, 0, -1, "2", 1e300, 1e-300])
def test_ws_invalid_shell_commands_preserve_inputs_results_history_and_persisted_bytes(project, operation, invalid):
    client, record, fresh = project
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        identity, _ = add_shell(socket, record)
        retained = object()
        record.last_solve = record.last_report = retained
        record.reports["waterline"] = retained
        before = (record.document.to_json(), record.revision_id, list(record._history), record._index,
                  fresh.source(record.id), record.variants)
        values = ({"type": "add_node", "node_type": "Shell", "params": {"thickness": invalid}, "input_ids": ["graded"]}
                  if operation == "add" else {"type": "set_param", "node_id": identity, "key": "thickness", "value": invalid})
        socket.send_json({**values, "request_id": "bad", "expected_variant_activation_id": record.variant_activation_id})
        assert "Shell" in receive(socket, "error")["message"]
        assert (record.document.to_json(), record.revision_id, list(record._history), record._index,
                fresh.source(record.id), record.variants) == before
        assert record.last_solve is record.last_report is retained
        assert record.reports["waterline"] is retained


@pytest.mark.parametrize("inputs", [[], ["source", "graded"]])
def test_ws_wrong_shell_arity_does_not_register_or_save_a_feature(project, inputs):
    client, record, fresh = project
    before = record.document.to_json(), record.revision_id, fresh.source(record.id)
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        socket.send_json({"type": "add_node", "node_type": "Shell", "params": {"thickness": 2},
                          "input_ids": inputs, "request_id": "bad-inputs"})
        assert "exactly one geometry input" in receive(socket, "error")["message"]
    assert (record.document.to_json(), record.revision_id, fresh.source(record.id)) == before


def test_http_pick_resolves_both_shell_surfaces_without_an_inactive_leaf_stealing_them(project):
    client, record, fresh = project
    source = record.document.get_node("graded")
    shell = ShellNode(params={"thickness": 2}, inputs=[source])
    record.document.add(shell)
    record.invalidate_solve()
    fresh.save(record.id)
    for radius in (9, 11):
        response = client.post(f"/projects/{record.id}/pick", json={"point": [radius, 0, 0]})
        assert response.status_code == 200
        assert response.json()["node_id"] == "source"
        assert response.json()["inside"] is True
    assert client.post(f"/projects/{record.id}/pick", json={"point": [0, 0, 0]}).json()["inside"] is False
    record.document.set_root("unused")
    assert list(geometry_nodes(record.document)) == ["unused"]
    assert client.post(f"/projects/{record.id}/pick", json={"point": [20, 0, 0]}).json()["node_id"] == "unused"
    with pytest.raises(ValueError, match="active shape"):
        provenance_mask(record.document, "source", [[20, 0, 0]])


def test_http_export_compiles_shell_snapshot_with_current_identity_and_source_material(project, monkeypatch):
    client, record, _ = project
    seen = []

    def surface(field, resolution):
        values = np.asarray(field([[9, 0, 0], [10, 0, 0], [11, 0, 0]])).tolist()
        seen.append(values)
        assert values == pytest.approx([0, -1, 0])
        assert field.material.mixing == "reuss"
        assert field.hydrostatic_model is None
        return b"mock surface extraction after checked shell compilation"

    monkeypatch.setattr(export, "_stl_bytes", surface)
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        add_shell(socket, record)
    response = client.get(f"/export/{record.id}/stl", headers={"X-Design-Revision": record.revision_id})
    assert response.status_code == 200
    assert response.content == b"mock surface extraction after checked shell compilation"
    assert response.headers["X-Design-Revision"] == record.revision_id
    assert len(seen) == 1


@pytest.mark.parametrize("damage", ["thickness", "arity"])
def test_invalid_persisted_shell_is_recoverable_before_project_cache_admission(project, damage):
    client, record, fresh = project
    record.document.add(ShellNode(params={"thickness": 2}, inputs=[record.document.get_node("graded")]))
    fresh.save(record.id)
    envelope = json.loads(fresh.source(record.id))
    raw_shell = envelope["document"]["nodes"][-1]
    if damage == "thickness":
        raw_shell["params"]["thickness"] = -1
    else:
        raw_shell["inputs"] = []
    original = json.dumps(envelope).encode()
    fresh._path(record.id).write_bytes(original)
    fresh._records.pop(record.id)
    response = client.get(f"/projects/{record.id}")
    assert response.status_code == 409
    assert "Shell" in response.json()["detail"]
    assert client.get(response.json()["recovery_url"]).content == original
    assert record.id not in fresh._records
    assert fresh.source(record.id) == original
