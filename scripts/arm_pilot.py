"""Exercise the numerical arm workflow through HTTP routes in an isolated directory."""
import argparse
import json
from pathlib import Path

from fastapi.testclient import TestClient

from softcad.api import export, routes, store as storage
from softcad.api.app import app


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    fresh = storage.ProjectStore(output / 'projects')
    routes.store = export.store = storage.store = fresh
    with TestClient(app) as client:
        project = client.post('/projects', json={'name': 'Numerical arm pilot', 'seed': 'pneumatic_arm'})
        project.raise_for_status()
        pid = project.json()['id']
        base = f'/export/{pid}/'
        headers = {'X-Design-Revision': fresh.get(pid).revision_id}

        def study(action, inputs, parent=''):
            response = client.post(base+'arm-experiment', headers=headers,
                                   json={'action': action, 'inputs': inputs, 'parent_id': parent})
            if response.is_error:
                raise RuntimeError(f'{action}: {response.text}')
            print(f'Completed {action}', flush=True)
            return response.json()

        model = study('simulate-study', {'max_kpa': 1, 'payload_g': 0})
        entry = model['entry']
        target = entry['reference_cases'][-1]['result']['tip']['predicted_mm']
        schedule = study('position', {'target_mm': target, 'payload_g': 0, 'steps': 11,
                                      'duration_s': 10}, model['id'])
        check = study('reference', {}, schedule['id'])
        for name in ('arm-studies.zip', 'arm-bench.zip'):
            response = client.get(base+name, headers=headers)
            response.raise_for_status()
            (output / name).write_bytes(response.content)
        summary = {'project': pid, 'model': model['id'], 'reference_cases': len(entry['reference_cases']),
                   'rms_tip_error_mm': {k: entry[k]['rms_mm'] for k in ('pinn','data_only','reduced_beam')},
                   'refined_converged': check['entry']['converged'],
                   'refined_endpoint_gap_mm': check['entry'].get('comparison_error_mm'),
                   'evidence': entry['evidence_source']}
        (output / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output)
