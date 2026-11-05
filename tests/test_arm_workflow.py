"""A pressure assignment is only useful if it survives edits and lands on a real wall."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from softcad.api import routes, store as storage, ws
from softcad.api.app import app
from softcad.api.seeds import pneumatic_arm
from softcad.sim.boundary import AppliedLoad, AppliedPressure
from softcad.sim.tetmesh import tetrahedralize
from softcad.sim.tier2 import load_contributions
from softcad.tree.nodes import ShellNode


def pressures(doc):
    return [bc for bc in doc.boundary_conditions() if isinstance(bc, AppliedPressure)]


def test_describe_edit_restart_and_invalid_edit(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path)
    for module in (storage, routes, ws):
        monkeypatch.setattr(module, 'store', fresh)
    monkeypatch.setattr(ws, 'LIVE_RESOLUTION', (18, 18, 18))
    client = TestClient(app)
    response = client.post('/describe/project', json={'name': 'bench arm', 'morphology': 'arm'})
    assert response.status_code == 200, response.text
    pid = response.json()['id']
    with client.websocket_connect(f'/ws/{pid}') as socket:
        message = socket.receive_json()
        nodes = {n['type']: n['id'] for n in message['nodes']}
        assert socket.receive_json()['type'] == 'mesh'
        for kind, key, value in [('ArmSetup', 'pressure_2', 7), ('ArmSetup', 'payload_g', 20),
                                 ('PneumaticArm', 'length', 110), ('PneumaticArm', 'chamber_offset', 9)]:
            socket.send_json(dict(type='set_param', node_id=nodes[kind], key=key, value=value, commit=True))
            assert socket.receive_json()['type'] == 'mesh'
        before = (tmp_path / f'{pid}.json').read_bytes()
        socket.send_json(dict(type='set_param', node_id=nodes['PneumaticArm'], key='radius', value=5, commit=True))
        assert 'outer wall' in socket.receive_json()['message']
        assert (tmp_path / f'{pid}.json').read_bytes() == before
    restored = storage.ProjectStore(tmp_path).get(pid).document
    assert restored.brief['morphology'] == 'arm'
    loads = pressures(restored)
    assert [bc.kilopascals for bc in loads] == [0, 7, 0]
    assert [bc.name for bc in loads] == [f"{nodes['PneumaticArm']}:chamber_{i}" for i in (1, 2, 3)]
    field = restored.compile()
    centers = np.array([bc.selector.params['center'] for bc in loads])
    np.testing.assert_allclose(centers[0], [9, 0, 55])
    assert np.all(np.asarray(field(centers)) > 0)
    assert np.all(np.asarray(field([[0., 0., 55.], [9., 0., 2.]])) < 0)
    for i, bc in enumerate(loads):
        np.testing.assert_array_equal(bc.selector.mask(centers), np.arange(3) == i)
    payload, = [bc for bc in restored.boundary_conditions() if isinstance(bc, AppliedLoad)]
    assert payload.force[2] == pytest.approx(-.1962)
    assert payload.selector.mask([[0, 0, 110], [0, 0, 90]]).tolist() == [True, False]
    restored.add(ShellNode(params={'thickness': 1}, inputs=[restored.get_node(restored.root_id)]))
    with pytest.raises(ValueError, match='unchanged arm geometry'):
        restored.boundary_conditions()


def test_independent_pressure_forces_on_resolved_mesh_and_refusal_on_coarse_mesh():
    doc = pneumatic_arm()
    doc.set_param(doc.root_id, 'pressure_2', 1.)
    field = doc.compile()
    bcs = pressures(doc)
    coarse = tetrahedralize(field, resolution=16)
    with pytest.raises(ValueError, match='closed chamber wall'):
        load_contributions(coarse, bcs)
    mesh = tetrahedralize(field, resolution=36)
    masks = [bc.mesh_mask(mesh.vertices, mesh.tets) for bc in bcs]
    assert all(mask.sum() > 3 for mask in masks)
    assert np.max(np.sum(masks, axis=0)) == 1
    f1, f2, f3 = [v.forces for v in load_contributions(mesh, bcs)]
    assert not f1.any() and not f3.any() and not f2[~masks[1]].any()
    assert np.linalg.norm(f2) > 0
    np.testing.assert_allclose(f2.sum(axis=0), 0, atol=1e-10)
    # Positive pressure must do positive work on expansion about the chamber center.
    assert np.sum(f2 * (mesh.vertices - bcs[1].selector.params['center'])) > 0


def test_arm_pressure_preview_over_wire(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path)
    for module in (storage, routes, ws):
        monkeypatch.setattr(module, 'store', fresh)
    monkeypatch.setattr(ws, 'LIVE_RESOLUTION', (18, 18, 18))
    client = TestClient(app)
    pid = client.post('/projects', json={'name': 'preview', 'seed': 'pneumatic_arm'}).json()['id']
    with client.websocket_connect(f'/ws/{pid}') as socket:
        root = socket.receive_json()['root']
        socket.receive_json()
        for key, value in [('pressure_2', 1.), ('gravity', 0.)]:
            socket.send_json(dict(type='set_param', node_id=root, key=key, value=value, commit=True))
            assert socket.receive_json()['type'] == 'mesh'
        socket.send_json(dict(type='solve', quality='preview', max_steps=1))
        assert socket.receive_json()['resolution'] == 36
        result = socket.receive_json()
        assert result['type'] == 'solve', result.get('message')
        assert result['maxDisplacement'] > 0
        assert np.isfinite(result['vertices']).all()
