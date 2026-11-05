"""Software fixtures only. No fixture observations are physical evidence."""
import csv
import hashlib
import io
import itertools
import json
import zipfile

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from softcad.api import routes, store as storage, export
from softcad.api.app import app
from softcad.arm_bench import MEASUREMENT_COLUMNS
from softcad.arm_model import mechanics, predict


@pytest.fixture
def lab(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path)
    for module in (routes, storage, export):
        monkeypatch.setattr(module,'store',fresh)
    client = TestClient(app)
    pid = client.post('/projects',json={'name':'software fixture','seed':'pneumatic_arm'}).json()['id']
    return client, fresh.get(pid), tmp_path


def test_tooling_roundtrip_with_open_ports_and_three_keyed_cores(lab):
    client, record, _ = lab
    url = f'/export/{record.id}/arm-tooling.zip'
    assert client.post(url,json={'port_radius_mm':5}).status_code==422
    response = client.post(url,json={})
    assert response.status_code==200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        manifest = json.loads(z.read('tooling.json'))
        assert manifest['design_revision']==record.revision_id
        assert len(manifest['parts'])==6
        meshes = {}
        for name, info in manifest['parts'].items():
            data = z.read(name+'.stl')
            assert hashlib.sha256(data).hexdigest()==info['sha256']
            mesh = trimesh.load_mesh(io.BytesIO(data),file_type='stl')
            assert mesh.is_volume and mesh.body_count==1
            meshes[name] = mesh
        # Cross-sections distinguish actual ported base, three bores and solid tip.
        arm = meshes['nominal-ported-arm']
        assert [len(arm.section(plane_normal=[0,0,1],plane_origin=[0,0,h]).discrete)
                for h in (2.,45.,88.)]==[4,4,1]
        section = meshes['three-core-carrier'].section(plane_normal=[0,0,1],plane_origin=[0,0,40])
        assert len(section.discrete)==3


def test_frozen_plan_to_offline_control_archive_and_cold_reload(lab, monkeypatch):
    client,record,path = lab
    base = f'/export/{record.id}'
    headers = {'X-Design-Revision':record.revision_id}
    def save(action, parent='', inputs=None, raw=''):
        return client.post(base+'/arm-experiment',headers=headers,
                           json={'action':action,'inputs':inputs or {},'csv':raw,'parent_id':parent})
    settings = {'owner':'fixture only','fixture_id':'rig','material_batch':'test','calibration_specimens':['a'],
                'held_out_specimens':['b'],'max_gauge_kpa':[5]*3,'max_payload_g':1,'settle_window_s':1,
                'max_pressure_drift_kpa':.1,'max_tip_drift_mm':.2,'max_held_out_rms_tip_error_mm':1,
                'max_held_out_worst_tip_error_mm':2}
    assert save('freeze',inputs={**settings,'held_out_specimens':['a']}).status_code==422
    created = save('freeze',inputs=settings)
    assert created.status_code==200,created.text
    plan = created.json()
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(MEASUREMENT_COLUMNS.split(','))
    for i,ps in enumerate([*itertools.product([0.,5.],repeat=3),(2.,3.,1.)]):
        tip = mechanics(plan['entry']['context'],np.array([[*ps,0.]]))[0]
        for t in [0.,.5,1.]:
            writer.writerow([record.revision_id,'b' if i==8 else 'a','test','rig',str(i),
                             'held_out' if i==8 else 'calibration',t,0.,*ps,*ps,*tip,.2,.1])
    raw = buffer.getvalue()
    assert save('import',plan['id'],raw=raw.replace(',held_out,',',calibration,')).status_code==422
    response = save('import',plan['id'],raw=raw)
    assert response.status_code==200,response.text
    obs = response.json()
    assert len(obs['entry']['settled'])==9
    # An identifiable reference double isolates fitting and reserved-specimen
    # evaluation. The separate pilot exercises the real structural solver.
    from softcad import arm_reference
    from softcad.arm_bench import active_setup
    def reference_double(doc, refinement, scale):
        setup = active_setup(doc)
        inputs = [setup.params[f'pressure_{i}'] for i in (1,2,3)] + [setup.params['payload_g']]
        nominal = plan['entry']['context']
        context = {**nominal, 'E_pa':nominal['E_pa'] * scale / .75}
        tip = mechanics(context, np.asarray([inputs]))[0]
        return {'converged':True, 'tip':{'status':'computed','predicted_mm':tip.tolist()}}
    monkeypatch.setattr(arm_reference, 'solve_case', reference_double)
    cal = save('calibrate', obs['id'])
    assert cal.status_code == 200, cal.text
    assert cal.json()['entry']['stiffness_scale'] == .75
    assert set(r['specimen'] for row in cal.json()['entry']['candidates'] for r in row['trials']) == {'a'}
    assert [r['specimen'] for r in cal.json()['entry']['held_out_fitted']] == ['b']
    assert save('train',obs['id'],{'calibration_id': plan['id']}).status_code == 422
    model_response = save('train',obs['id'],{'calibration_id':cal.json()['id']})
    assert model_response.status_code==200,model_response.text
    model = model_response.json()
    assert model['entry']['held_out_trial_ids']==[['b','8']]
    assert model['entry']['derivative_check_max_abs'] < 1e-5
    assert model['entry']['evidence_source'] == 'imported_specimen_measurements'
    assert model['entry']['stiffness_scale'] == .75
    with pytest.raises(ValueError,match='outside measured'):
        predict(model['entry'],[6,1,1,0])
    target = predict(model['entry'],[2.,1.,3.,0])
    predicted = save('predict', model['id'], {'loads':[2.,1.,3.,0]})
    assert predicted.json()['entry']['predicted_tip_mm'] == target
    line = predicted.json()['entry']['centerline_mm']
    assert line[0] == [0.,0.,0.] and line[-1] == target
    assert line[1][0:2] == [0.,0.] and line[1][2] > 0.
    workspace = save('workspace', model['id'], {'payload_g':0})
    assert workspace.status_code == 200, workspace.text
    assert len(workspace.json()['entry']['points']) == 125
    assert save('workspace',model['id'],{'payload_g':.5}).status_code == 422
    assert client.get(base+'/arm-studies/'+model['id']).json()['entry']['evaluation'][0]['trial']=='8'
    result = save('position',model['id'],{'target_mm':target,'payload_g':0,'duration_s':10,'steps':5})
    assert save('position',model['id'],{'target_mm':target,'payload_g':0,'duration_s':10,'steps':2.5}).status_code == 422
    assert result.status_code==200,result.text
    schedule = result.json()['entry']
    assert schedule['target_error_mm']<.01 and len(schedule['samples'])==5
    np.testing.assert_allclose(schedule['samples'][0]['pressure_kpa'],0)
    trajectory = io.StringIO()
    writer = csv.writer(trajectory)
    writer.writerow(MEASUREMENT_COLUMNS.split(','))
    for sample in schedule['samples']:
        ps = sample['pressure_kpa']
        writer.writerow([record.revision_id,'b','test','rig','track','held_out',sample['time_s'],0.,
                         *ps,*ps,*sample['predicted_tip_mm'],.2,.1])
    tracking = save('tracking', result.json()['id'], raw=trajectory.getvalue())
    assert tracking.status_code == 200, tracking.text
    assert tracking.json()['entry']['rms_mm'] < 1e-9
    assert save('tracking', result.json()['id'], raw=trajectory.getvalue().replace(',b,test', ',a,test')).status_code == 422
    saved = storage.ProjectStore(path).get(record.id)
    assert saved.arm_studies[obs['id']]['csv']==raw
    with zipfile.ZipFile(io.BytesIO(client.get(base+'/arm-studies.zip').content)) as z:
        assert len(json.loads(z.read('archive.json'))['records'])==8
        assert len(z.read(result.json()['id']+'-offline-schedule.csv').splitlines())==6
    # A revision may change pressures; changing the actual robot invalidates model reuse.
    record.document.set_param(record.document.node_ids[0],'length',100.)
    assert save('position',model['id'],{'target_mm':target,'payload_g':0,'duration_s':10,'steps':5}).status_code==422
