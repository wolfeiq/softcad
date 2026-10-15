"""Authored metadata and real WS revision behavior, without numerical work."""

import json
from types import SimpleNamespace

import pytest

from softcad.api import store as storage
from softcad.sim.xpbd import TIER1_STIFFNESS_CEILING
from softcad.simulation_preflight import simulation_preflight
from softcad.tree import Document
from test_mold_recipe_workflow import project, command, reply


def authored(*materials, inclusions=()):
    def forbidden(*args, **kwargs):
        raise AssertionError("preflight must not sample fields or material weights")
    field = SimpleNamespace(material=SimpleNamespace(palette=list(materials), youngs_modulus=forbidden),
                            __call__=forbidden)
    return SimpleNamespace(is_empty=False, compile=lambda: field, inclusions=lambda: list(inclusions))


def material(name, modulus):
    return SimpleNamespace(name=name, E=modulus)


def test_threshold_is_candidate_metadata_not_sampled_maximum_or_qualification():
    doc = authored(material("at ceiling", 1e6), material("above", 1e6+1),
                   material("stiff", 3.5e9), material("above", 1e6+1), inclusions=[object()])
    result = simulation_preflight(doc, "a"*32)
    assert result["status"] == "available" and result["reason"] is None
    assert result["tier1_ceiling_pa"] == TIER1_STIFFNESS_CEILING == 1e6
    assert result["high_stiffness_materials"] == [
        {"name": "above", "youngs_modulus_pa": 1000001.},
        {"name": "stiff", "youngs_modulus_pa": 3.5e9}]
    assert result["declared_insert_count"] == 1
    assert result["revision_id"] == "a"*32
    assert "no spatial sampling" in result["basis"]
    assert "not a sampled soft-region maximum or physical qualification" in result["basis"]
    assert not ({"certifiable", "trustworthy", "passed", "sampled_maximum_pa"} & set(result))


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True, None])
def test_bad_modulus_is_unknown_not_a_clear_candidate_list(value):
    result = simulation_preflight(authored(material("bad", value)), "b"*32)
    assert result["status"] == "unknown" and result["reason"]
    assert result["high_stiffness_materials"] == []
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("name", ["", "  ", None])
def test_unnamed_candidate_is_unknown(name):
    result = simulation_preflight(authored(material(name, 3.5e9)), "b"*32)
    assert result["status"] == "unknown" and result["reason"]


def test_empty_unassigned_and_failed_inputs_remain_unknown():
    empty = simulation_preflight(Document(), "c"*32)
    assert empty["status"] == "unknown" and empty["declared_insert_count"] is None
    no_material = authored()
    assert simulation_preflight(no_material, "c"*32)["status"] == "unknown"

    def failed():
        raise ValueError("controlled invalid feature")

    broken = SimpleNamespace(is_empty=False, compile=failed)
    result = simulation_preflight(broken, "c"*32)
    assert result["status"] == "unknown" and result["declared_insert_count"] is None
    assert result["high_stiffness_materials"] == [] and result["reason"]


def test_small_palette_available_does_not_become_a_qualified_pass():
    result = simulation_preflight(authored(material("soft", 68900.)), "d"*32)
    assert result["status"] == "available" and result["high_stiffness_materials"] == []
    assert result["declared_insert_count"] == 0 and "qualification" in result["basis"]


def advisory(message):
    result = message["simulation_preflight"]
    assert result["revision_id"] == message["revision_id"]
    return result


def test_wire_advisory_tracks_edit_undo_active_root_inserts_and_restart(project):
    client, record, fresh, _ = project
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        initial = advisory(reply(socket))
        assert initial["status"] == "unknown"  # Box has no authored material.
        high = command(socket, record, "add_node", node_type="MaterialAssign",
                       params={"preset": "pla"}, input_ids=["box"])
        material_id = high["root"]
        assert advisory(high)["high_stiffness_materials"] == [{"name": "PLA", "youngs_modulus_pa": 3.5e9}]
        low = command(socket, record, "set_param", node_id=material_id, key="preset", value="ecoflex_00_30")
        assert advisory(low)["status"] == "available" and advisory(low)["high_stiffness_materials"] == []
        undone = advisory(command(socket, record, "undo"))
        assert undone["high_stiffness_materials"] and undone["revision_id"] != advisory(high)["revision_id"]
        assert advisory(command(socket, record, "redo"))["high_stiffness_materials"] == []
        added = command(socket, record, "add_node", node_type="Box", params={"size": [2, 2, 2]},
                        input_ids=[], set_root=False)
        insert_id = added["order"][-1]
        assert advisory(added)["high_stiffness_materials"] == []
        inserted = command(socket, record, "add_node", node_type="RigidInclusion", params={"preset": "pla"},
                           input_ids=[material_id, insert_id])
        assert advisory(inserted)["declared_insert_count"] == 1
        assert advisory(inserted)["high_stiffness_materials"] == [{"name": "PLA", "youngs_modulus_pa": 3.5e9}]
        earlier = command(socket, record, "set_root", node_id=material_id)
        assert advisory(earlier)["declared_insert_count"] == 0
        assert advisory(earlier)["high_stiffness_materials"] == []
        restored = advisory(command(socket, record, "undo"))
        assert restored["declared_insert_count"] == 1
    restarted = storage.ProjectStore(fresh.directory).get(record.id)
    before = restarted.document.to_json()
    assert simulation_preflight(restarted.document, restarted.revision_id) == restored
    assert restarted.document.to_json() == before
    assert "simulation_preflight" not in json.loads(before)


def test_wire_two_viewers_and_variants_receive_current_root_advisory(project):
    client, record, fresh, _ = project
    main = record.active_variant_id
    with client.websocket_connect(f"/ws/{record.id}") as first, client.websocket_connect(f"/ws/{record.id}") as second:
        reply(first)
        reply(second)
        high = command(first, record, "add_node", node_type="MaterialAssign",
                       params={"preset": "pla"}, input_ids=["box"])
        assert advisory(reply(second)) == advisory(high)
        variant = command(first, record, "create_variant", name="Soft variant", source="current")
        reply(second)
        low = command(first, record, "set_param", node_id=variant["root"], key="preset", value="ecoflex_00_30")
        assert advisory(reply(second)) == advisory(low)
        assert advisory(low)["high_stiffness_materials"] == []
        target = next(v for v in fresh.list_variants(record.id)["variants"] if v["id"] == main)
        back = command(first, record, "switch_variant", variant_id=main,
                       expected_target_revision_id=target["head_revision_id"])
        assert advisory(reply(second)) == advisory(back)
        assert advisory(back)["high_stiffness_materials"] == advisory(high)["high_stiffness_materials"]
        assert advisory(back)["revision_id"] != advisory(high)["revision_id"]
