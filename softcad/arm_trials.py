"""Immutable experiment plans and settled, specimen-separated arm observations."""
import csv
import hashlib
import io
import json
import math

import numpy as np

from .arm_bench import MEASUREMENT_COLUMNS, active_setup


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(',', ':')).encode()).hexdigest()


def positive(value, name, allow_zero=False):
    if isinstance(value, bool):
        raise ValueError(f'Enter a number for {name}.')
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'Enter a number for {name}.') from None
    if not math.isfinite(number) or number < 0 or (number == 0 and not allow_zero):
        raise ValueError(f'{name} is outside its supported range.')
    return number


def specimen_ids(values):
    if not isinstance(values, list) or not 1 <= len(values) <= 100:
        raise ValueError('Supply one or more distinct specimen IDs for each split.')
    if not all(isinstance(s, str) and 0 < len(s.strip()) <= 100 for s in values):
        raise ValueError('Specimen IDs must be nonempty text.')
    cleaned = [s.strip() for s in values]
    if len(cleaned) != len(set(cleaned)):
        raise ValueError('Specimen IDs must be unique within each split.')
    return cleaned


def arm_context(record):
    setup = active_setup(record.document)
    if setup is None:
        raise ValueError('Select the arm setup as the active output.')
    arm = setup.arm()
    node = setup.inputs[0]
    if node.node_type != 'MaterialAssign' or node.inputs != [arm] or setup.id != record.document.root_id:
        raise ValueError('This experiment requires the single uniform-material arm and its setup as output.')
    from .materials.model import preset
    material = preset(node.params['preset'])
    tooling = setup.tooling_settings()
    if tooling['port_radius_mm'] >= arm.dimensions()['chamber_radius']:
        raise ValueError('Save an inlet radius smaller than the chamber radius before freezing this specimen.')
    return {'arm_id': arm.id, 'dimensions': arm.dimensions(), 'tooling':tooling, 'material': node.params['preset'],
            'E_pa': material.E, 'density_kg_m3': material.rho, 'gravity': setup.params.get('gravity', 9.81),
            'construction': 'unreinforced-bonded-arm-v1'}


def freeze_plan(record, inputs):
    def name(key):
        value = inputs.get(key)
        if not isinstance(value, str) or not 0 < len(value.strip()) <= 150:
            raise ValueError(f'Supply {key}.')
        return value.strip()
    plan = {key: name(key) for key in ('owner', 'fixture_id', 'material_batch')}
    plan.update({key: specimen_ids(inputs.get(key)) for key in ('calibration_specimens','held_out_specimens')})
    if set(plan['calibration_specimens']) & set(plan['held_out_specimens']):
        raise ValueError('Reserve different physical specimens for calibration and evaluation.')
    for key in ('settle_window_s','max_pressure_drift_kpa','max_tip_drift_mm',
                'max_held_out_rms_tip_error_mm','max_held_out_worst_tip_error_mm'):
        plan[key] = positive(inputs.get(key), key)
    limits = inputs.get('max_gauge_kpa')
    if not isinstance(limits, list) or len(limits) != 3:
        raise ValueError('Specify an approved maximum gauge pressure for each chamber.')
    plan['max_gauge_kpa'] = [positive(v,'pressure limit') for v in limits]
    plan['max_payload_g'] = positive(inputs.get('max_payload_g'), 'payload limit', True)
    from .arm_reference import STIFFNESS_CANDIDATES
    plan['reference_stiffness_candidates'] = list(STIFFNESS_CANDIDATES)
    return {'kind': 'plan', 'design_revision': record.revision_id, 'context': arm_context(record),
            'plan': plan, 'source': json.loads(record.document.to_json())}


def import_trials(plan_entry, plan_id, raw):
    if not isinstance(raw, str) or len(raw.encode('utf-8')) > 1_000_000:
        raise ValueError('Measurement CSV limit is 1 MB.')
    plan = plan_entry['plan']
    reader = csv.DictReader(io.StringIO(raw.lstrip('\ufeff')))
    if reader.fieldnames != MEASUREMENT_COLUMNS.split(','):
        raise ValueError('Use the measurements.csv header from the arm bench packet.')
    trials = {}
    numeric = MEASUREMENT_COLUMNS.split(',')[6:]
    for line, row in enumerate(reader, 2):
        if line > 10002 or None in row or None in row.values():
            raise ValueError(f'Invalid CSV width or row limit at line {line}.')
        specimen, split, trial = (row[k].strip() for k in ('specimen_id','split','trial_id'))
        if split not in ('calibration', 'held_out') or specimen not in plan[split+'_specimens']:
            raise ValueError(f'Line {line} conflicts with the frozen specimen split.')
        if (row['project_revision'] != plan_entry['design_revision'] or row['material_batch'] != plan['material_batch']
                or row['fixture_id'] != plan['fixture_id'] or not 0 < len(trial) <= 100):
            raise ValueError(f'Line {line} has a different revision, batch, fixture or missing trial ID.')
        try:
            v = np.array([float(row[k]) for k in numeric])
        except (ValueError, OverflowError):
            raise ValueError(f'Invalid numeric measurement at line {line}.') from None
        if (not np.isfinite(v).all() or min(v[:8]) < 0 or min(v[-2:]) <= 0 or v[1] > plan['max_payload_g']
                or (v[2:5] > plan['max_gauge_kpa']).any() or (v[5:8] > plan['max_gauge_kpa']).any()):
            raise ValueError(f'Line {line} exceeds the frozen envelope or lacks positive uncertainties.')
        trials.setdefault((specimen, split, trial), []).append(v)
    if not trials or len(trials) > 1000:
        raise ValueError('Supply observations from 1–1000 trials.')
    accepted, excluded = [], []
    for (specimen, split, trial), samples in trials.items():
        a = np.array(samples)
        meta = {'specimen': specimen, 'trial': trial, 'split': split}
        if not np.all(np.diff(a[:,0]) > 0) or np.ptp(a[:,1:5], axis=0).any():
            raise ValueError(f'{trial} needs increasing times and a single payload and command triplet.')
        # Include the last sample at or before the window boundary. A lone
        # frame inside a long gap cannot establish a settled interval.
        start = np.searchsorted(a[:,0], a[-1,0]-plan['settle_window_s'], side='right')-1
        window = a[max(start, 0):]
        if (start < 0 or len(window) < 3 or np.diff(window[:,0]).max() > plan['settle_window_s']*.6
                or np.ptp(window[:,5:8],axis=0).max() > plan['max_pressure_drift_kpa']
                or np.linalg.norm(np.ptp(window[:,8:11],axis=0)) > plan['max_tip_drift_mm']):
            excluded.append({**meta, 'reason': 'Insufficient settled coverage or drift above the frozen limit.'})
            continue
        accepted.append({**meta, 'command_kpa': a[-1,2:5].tolist(),
                         'inputs': [*window[:,5:8].mean(axis=0).tolist(), a[-1,1]],
                         'tip_mm': window[:,8:11].mean(axis=0).tolist(),
                         'uncertainty_mm': float(window[:,11].max()), 'uncertainty_kpa': float(window[:,12].max())})
    conditions = {}
    for row in accepted:
        key = (row['specimen'], row['split'], tuple(row['command_kpa']), row['inputs'][-1])
        conditions.setdefault(key, []).append(row)
    repeatability = []
    for (specimen, split, pressure, payload), rows in conditions.items():
        if len(rows) > 1:
            tips = np.array([r['tip_mm'] for r in rows])
            repeatability.append({'specimen':specimen, 'split':split, 'command_kpa':pressure,
                                  'payload_g':payload, 'trials':[r['trial'] for r in rows],
                                  'axis_sample_sd_mm':tips.std(axis=0,ddof=1).tolist()})
    return {'kind':'observations', 'plan_id':plan_id, 'csv':raw,
            'settled':accepted, 'excluded':excluded, 'within_specimen_repeats':repeatability}


def compare_tracking(plan_entry, schedule, schedule_id, raw):
    """Compare one independent bench trajectory with the time-stamped offline schedule."""
    if len(raw.encode('utf-8')) > 1_000_000:
        raise ValueError('Tracking CSV limit is 1 MB.')
    reader = csv.DictReader(io.StringIO(raw.lstrip('\ufeff')))
    columns = MEASUREMENT_COLUMNS.split(',')
    if reader.fieldnames != columns:
        raise ValueError('Use the measurements.csv header from the arm bench packet.')
    plan = plan_entry['plan']
    times = [s['time_s'] for s in schedule['samples']]
    commands = np.array([s['pressure_kpa'] for s in schedule['samples']])
    tips = np.array([s['predicted_tip_mm'] for s in schedule['samples']])
    samples, trial_ids = [], set()
    for row in reader:
        if None in row or None in row.values() or len(samples) >= 10000:
            raise ValueError('Invalid tracking CSV width or row count.')
        if (row['project_revision'] != plan_entry['design_revision'] or row['split'] != 'held_out'
                or row['specimen_id'] not in plan['held_out_specimens'] or row['fixture_id'] != plan['fixture_id']
                or row['material_batch'] != plan['material_batch'] or not row['trial_id'].strip()):
            raise ValueError('Tracking requires one held-out trial with the frozen revision, batch and fixture.')
        trial_ids.add((row['specimen_id'], row['trial_id']))
        values = np.asarray([float(row[k]) for k in columns[6:]])
        t = values[0]
        if (not np.isfinite(values).all() or not times[0] <= t <= times[-1]
                or (samples and t <= samples[-1]['time_s']) or values[1] != schedule['payload_g']
                or min(values[2:8]) < 0 or min(values[11:]) <= 0
                or np.any(values[2:5] > plan['max_gauge_kpa']) or np.any(values[5:8] > plan['max_gauge_kpa'])):
            raise ValueError('Check tracking timestamps, payload, uncertainties and pressure envelope.')
        expected = np.array([np.interp(t, times, axis) for axis in commands.T])
        if not np.allclose(values[2:5], expected, atol=1e-5, rtol=1e-5):
            raise ValueError('Logged commands differ from the selected schedule.')
        predicted = np.array([np.interp(t, times, axis) for axis in tips.T])
        samples.append({'time_s':t, 'tip_error_mm':float(np.linalg.norm(values[8:11]-predicted)),
                        'pressure_error_kpa':(values[5:8]-expected).tolist(), 'tip_mm':values[8:11].tolist()})
    if (len(trial_ids) != 1 or len(samples) < 3 or samples[0]['time_s'] != times[0]
            or samples[-1]['time_s'] != times[-1]):
        raise ValueError('Include one complete trial from time zero through the final scheduled time.')
    # Time-weighted error prevents a burst of samples at one time dominating the result.
    e = np.array([s['tip_error_mm'] for s in samples])
    t = np.array([s['time_s'] for s in samples])
    ms = np.sum(np.diff(t)*(e[:-1]**2+e[1:]**2)/2) / (t[-1]-t[0])
    return {'kind':'tracking','schedule_id':schedule_id,'specimen_trial':list(next(iter(trial_ids))),
            'csv':raw,'samples':samples,'rms_mm':float(np.sqrt(ms)),'worst_mm':float(e.max()),
            'final_target_error_mm':float(np.linalg.norm(np.array(samples[-1]['tip_mm'])-schedule['target_mm'])),
            'maximum_sample_gap_s':float(np.diff(t).max()), 'status':'measured_tracking_comparison'}
