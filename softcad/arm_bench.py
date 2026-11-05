"""Revision-bound arm observables and bench paperwork. Never invent experimental data."""
from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from importlib.resources import files

import numpy as np

from .tree.nodes import ArmSetupNode


def active_setup(doc):
    """Follow only the supported, unchanged output geometry."""
    if not doc.root_id:
        return None
    node = doc.get_node(doc.root_id)
    while node.node_type in ('MaterialAssign', 'MaterialGradient') and len(node.inputs) == 1:
        node = node.inputs[0]
    return node if isinstance(node, ArmSetupNode) else None


def tip_observable(vertices, faces, deformed, length, radius):
    """Track the material center of the distal face, weighted by rest area.

    Uses just corner nodes in both linear and quadratic solves. This is a
    surface-marker observable, not the most displaced vertex in the body.
    """
    vertices, faces, deformed = np.asarray(vertices), np.asarray(faces), np.asarray(deformed)
    tol = max(1e-4, length * 2e-6)
    cap = faces[(np.abs(vertices[faces, 2] - length) <= tol).all(axis=1)]
    tri = vertices[cap]
    area = .5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    fraction = float(area.sum() / (math.pi * radius ** 2))
    base = {'basis': 'Distal face, rest-area-weighted triangle corner positions in the fixed-base frame; mm. Quadratic midside displacement is not used.',
            'cap_face_count': len(cap), 'cap_area_fraction': fraction}
    if not .85 <= fraction <= 1.15:
        return {**base, 'status': 'unavailable', 'reason': 'Mesh distal face area differs from nominal by more than 15%.'}
    rest = np.average(tri.mean(axis=1), axis=0, weights=area)
    if np.linalg.norm(rest[:2]) > .1 * radius:
        return {**base, 'status': 'unavailable', 'reason': 'Mesh distal face center is offset more than 10% of the body radius.'}
    end = np.average(deformed[cap].mean(axis=1), axis=0, weights=area)
    return {**base, 'status': 'computed', 'rest_mm': rest.tolist(), 'predicted_mm': end.tolist(),
            'displacement_mm': (end - rest).tolist()}


MEASUREMENT_COLUMNS = ('project_revision,specimen_id,material_batch,fixture_id,trial_id,split,'
    'time_s,payload_g,command_1_kpa,command_2_kpa,command_3_kpa,measured_1_kpa,measured_2_kpa,'
    'measured_3_kpa,tip_x_mm,tip_y_mm,tip_z_mm,position_uncertainty_mm,pressure_uncertainty_kpa')

def bench_packet(record):
    doc = record.document
    setup = active_setup(doc)
    if setup is None:
        raise ValueError('Select the arm setup as the active output before exporting a bench packet.')
    source = doc.to_json()
    arm = setup.arm()
    loads = {**setup.defaults, **setup.params}
    sample = record.last_solve
    prediction = None
    if (sample and sample.revision_id == record.revision_id and sample.document_json == source):
        prediction = sample.arm_prediction
    case = {'schema_version': 1, 'project_id': record.id, 'project_name': record.name,
            'design_revision': record.revision_id, 'variant_id': record.active_variant_id,
            'source_sha256': hashlib.sha256(source.encode('utf-8')).hexdigest(),
            'arm_id': arm.id, 'dimensions_mm': arm.dimensions(), 'loads': loads,
            'chambers': [{'id': f'{arm.id}:chamber_{i}', 'center_mm': list(center),
                          'command_kpa': loads[f'pressure_{i}']} for i, center in enumerate(arm.chamber_centers(), 1)],
            'frame': '+Z from fixed base to tip, +X toward chamber 1. Gravity along -Z.',
            'qualification': 'Uncalibrated model; no measured performance or qualified operating envelope.',
            'prediction': prediction, 'physical_measurements_in_packet': 0}
    plan = {'status': 'unfilled_plan_not_measurements', 'design_revision': record.revision_id,
            'owner': None, 'calibration_specimens': [], 'held_out_specimens': [],
            'per_chamber_approved_gauge_kpa': None, 'payloads_g': [], 'fixture_id': None,
            'settle_window_s': None, 'max_pressure_drift_kpa': None, 'max_tip_drift_mm': None,
            'repeat_count': None, 'trial_order_and_reserved_combinations': [],
            'max_held_out_rms_tip_error_mm': None, 'max_held_out_worst_tip_error_mm': None,
            'frozen_at': None}
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('project.json', source)
        z.writestr('case.json', json.dumps(case, indent=2, allow_nan=False))
        z.writestr('measurements.csv', MEASUREMENT_COLUMNS + '\n')
        z.writestr('test-plan.json', json.dumps(plan, indent=2))
        z.writestr('specimens.csv', 'specimen_id,split,design_revision,material_batch,mold_revision,fixture_id,'
                   'length_mm,body_diameter_mm,mass_g,port_and_reinforcement_notes,cure_record,raw_evidence_location\n')
        z.writestr('PROTOCOL.md', files('softcad').joinpath('protocols/new_arm_specimen.md').read_bytes())
    return output.getvalue()
